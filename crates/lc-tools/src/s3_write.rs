//! Object-store write tools (D4): S3 SigV4 PUT and GCS media upload.
//!
//! Credentials come from the environment (`AWS_ACCESS_KEY_ID`,
//! `AWS_SECRET_ACCESS_KEY`, optional `AWS_SESSION_TOKEN`;
//! `GOOGLE_OAUTH_ACCESS_TOKEN`). Requests go through the shared SSRF guard and
//! redirects are not followed.

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use hmac::{Hmac, Mac};
use schemars::JsonSchema;
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::saas::resolve_trusted_endpoint;
use crate::ssrf::{
    guarded_post_bytes_with_headers, guarded_put_bytes_with_headers, read_body_bounded,
};
use lc_core::tools::{BaseTool, Tool, ToolError};

// ── SigV4 ──────────────────────────────────────────────────────────────────

fn sha256_hex(data: &[u8]) -> String {
    let digest = Sha256::digest(data);
    hex_lower(&digest)
}

/// Lowercase hex without building one `String` per byte.
fn hex_lower(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(output, "{byte:02x}");
    }
    output
}

fn hmac_sha256(key: &[u8], data: &str) -> Vec<u8> {
    let mut mac = Hmac::<Sha256>::new_from_slice(key).expect("HMAC accepts any key length");
    mac.update(data.as_bytes());
    mac.finalize().into_bytes().to_vec()
}

/// RFC 3986 unreserved characters stay literal; everything else is `%XX`.
fn uri_encode(value: &str) -> String {
    let mut encoded = String::with_capacity(value.len());
    for byte in value.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                encoded.push(byte as char)
            }
            other => encoded.push_str(&format!("%{other:02X}")),
        }
    }
    encoded
}

/// Percent-encodes an object key exactly once and roots it with `/`.
///
/// Slashes are path separators and stay literal; every other non-unreserved byte is
/// `%XX`. The root separator is always prepended and the key's own leading/trailing
/// slashes are preserved, so keys such as `/a/b/` keep the exact object name the caller
/// asked for instead of having them trimmed (FA-126).
fn encode_path(key: &str) -> String {
    let encoded = key.split('/').map(uri_encode).collect::<Vec<_>>().join("/");
    format!("/{encoded}")
}

/// Ensures a canonical URI is rooted with `/` without changing its encoding.
///
/// The path handed to [`sign_v4`] is already the percent-encoded path that will be sent
/// (e.g. [`url::Url::path`]). Re-encoding it here would turn `%20` into `%2520` and sign
/// a different URI than the request (FA-126).
fn canonical_uri(path: &str) -> String {
    if path.starts_with('/') {
        path.to_string()
    } else {
        format!("/{path}")
    }
}

/// Inputs for one SigV4 signature.
pub struct SigV4Request<'a> {
    /// HTTP method (uppercased by the signer).
    pub method: &'a str,
    /// Request host, e.g. `bucket.s3.amazonaws.com`.
    pub host: &'a str,
    /// Canonical path exactly as sent, percent-encoded once by the caller.
    ///
    /// The signer does not encode it again; a leading `/` is added when missing.
    pub path: &'a str,
    /// Query string without `?` (empty for S3 PUT).
    pub query: &'a str,
    /// Request body.
    pub payload: &'a [u8],
    /// AWS region.
    pub region: &'a str,
    /// AWS service (`s3`).
    pub service: &'a str,
    /// Access key id.
    pub access_key: &'a str,
    /// Secret access key.
    pub secret_key: &'a str,
    /// Optional session token.
    pub session_token: Option<&'a str>,
    /// Extra headers to sign (lowercase names expected).
    pub extra_headers: Vec<(&'a str, String)>,
    /// Request time.
    pub timestamp: DateTime<Utc>,
}

/// Returns the headers to send: `host`, `x-amz-content-sha256`,
/// `x-amz-date`, optional `x-amz-security-token`, and `authorization`.
pub fn sign_v4(request: &SigV4Request<'_>) -> Vec<(String, String)> {
    let amz_date = request.timestamp.format("%Y%m%dT%H%M%SZ").to_string();
    let date = request.timestamp.format("%Y%m%d").to_string();
    let payload_hash = sha256_hex(request.payload);

    let mut headers: Vec<(String, String)> = vec![
        ("host".to_string(), request.host.to_string()),
        ("x-amz-content-sha256".to_string(), payload_hash.clone()),
        ("x-amz-date".to_string(), amz_date.clone()),
    ];
    if let Some(token) = request.session_token {
        headers.push(("x-amz-security-token".to_string(), token.to_string()));
    }
    for (name, value) in &request.extra_headers {
        headers.push((name.to_ascii_lowercase(), value.trim().to_string()));
    }
    headers.sort_by(|left, right| left.0.cmp(&right.0));

    let mut canonical_headers = String::new();
    {
        use std::fmt::Write as _;
        for (name, value) in &headers {
            let _ = writeln!(canonical_headers, "{name}:{value}");
        }
    }
    let signed_headers = headers
        .iter()
        .map(|(name, _)| name.as_str())
        .collect::<Vec<_>>()
        .join(";");

    let canonical_request = format!(
        "{}\n{}\n{}\n{}\n{}\n{}",
        request.method.to_ascii_uppercase(),
        canonical_uri(request.path),
        request.query,
        canonical_headers,
        signed_headers,
        payload_hash
    );

    let scope = format!("{date}/{}/{}/aws4_request", request.region, request.service);
    let string_to_sign = format!(
        "AWS4-HMAC-SHA256\n{}\n{}\n{}",
        amz_date,
        scope,
        sha256_hex(canonical_request.as_bytes())
    );

    let mut key = hmac_sha256(format!("AWS4{}", request.secret_key).as_bytes(), &date);
    key = hmac_sha256(&key, request.region);
    key = hmac_sha256(&key, request.service);
    key = hmac_sha256(&key, "aws4_request");
    let signature = hex_lower(&hmac_sha256(&key, &string_to_sign));

    let authorization = format!(
        "AWS4-HMAC-SHA256 Credential={}/{}, SignedHeaders={}, Signature={}",
        request.access_key, scope, signed_headers, signature
    );

    let mut out: Vec<(String, String)> = headers
        .into_iter()
        .filter(|(name, _)| name != "host")
        .collect();
    out.push(("authorization".to_string(), authorization));
    out
}

// ── S3 PUT ─────────────────────────────────────────────────────────────────

/// Input for [`S3PutTool`].
#[derive(Debug, Deserialize, JsonSchema)]
pub struct S3PutInput {
    /// Bucket name.
    pub bucket: String,
    /// Object key (path inside the bucket).
    pub key: String,
    /// Object body (UTF-8 text).
    pub body: String,
    /// Content type (default `text/plain`).
    pub content_type: Option<String>,
    /// Region override (default: tool region).
    pub region: Option<String>,
    /// Custom endpoint for S3-compatible servers (path-style URL).
    pub endpoint: Option<String>,
}

/// Writes an object with a SigV4-signed PUT.
#[derive(Debug)]
pub struct S3PutTool {
    region: String,
}

impl S3PutTool {
    /// Uses `us-east-1`.
    pub fn new() -> Self {
        Self {
            region: "us-east-1".to_string(),
        }
    }

    /// Sets the default region.
    pub fn with_region(mut self, region: impl Into<String>) -> Self {
        self.region = region.into();
        self
    }

    fn object_url(&self, input: &S3PutInput, region: &str) -> String {
        let key = encode_path(&input.key);
        match &input.endpoint {
            Some(endpoint) => format!("{}/{}{}", endpoint.trim_end_matches('/'), input.bucket, key),
            None if region == "us-east-1" => {
                format!("https://{}.s3.amazonaws.com{}", input.bucket, key)
            }
            None => format!(
                "https://{}.s3.{}.amazonaws.com{}",
                input.bucket, region, key
            ),
        }
    }
}

impl Default for S3PutTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for S3PutTool {
    type Input = S3PutInput;
    type Output = String;

    async fn invoke(&self, input: Self::Input) -> Result<Self::Output, ToolError> {
        let access_key = std::env::var("AWS_ACCESS_KEY_ID")
            .map_err(|_| ToolError::InvalidInput("AWS_ACCESS_KEY_ID is not set".to_string()))?;
        let secret_key = std::env::var("AWS_SECRET_ACCESS_KEY")
            .map_err(|_| ToolError::InvalidInput("AWS_SECRET_ACCESS_KEY is not set".to_string()))?;
        let session_token = std::env::var("AWS_SESSION_TOKEN").ok();
        let region = input.region.clone().unwrap_or_else(|| self.region.clone());
        let url = self.object_url(&input, &region);
        let parsed = url::Url::parse(&url)
            .map_err(|e| ToolError::InvalidInput(format!("invalid S3 URL: {e}")))?;
        let host = parsed
            .host_str()
            .ok_or_else(|| ToolError::InvalidInput("S3 URL has no host".to_string()))?;
        let path = parsed.path().to_string();
        let timestamp = Utc::now();

        let signed = sign_v4(&SigV4Request {
            method: "PUT",
            host,
            path: &path,
            query: "",
            payload: input.body.as_bytes(),
            region: &region,
            service: "s3",
            access_key: &access_key,
            secret_key: &secret_key,
            session_token: session_token.as_deref(),
            extra_headers: Vec::new(),
            timestamp,
        });
        let headers: Vec<(&str, &str)> = signed
            .iter()
            .map(|(name, value)| (name.as_str(), value.as_str()))
            .collect();
        let content_type = input
            .content_type
            .as_deref()
            .unwrap_or("text/plain; charset=utf-8");
        let response = guarded_put_bytes_with_headers(
            &url,
            input.body.as_bytes(),
            Some(content_type),
            &headers,
            true,
            Some(std::time::Duration::from_secs(30)),
        )
        .await?;
        let status = response.status();
        if !status.is_success() {
            let (body, _) = read_body_bounded(response, 4_096).await.unwrap_or_default();
            return Err(ToolError::ExecutionFailed(format!(
                "S3 PUT returned {status}: {body}"
            )));
        }
        Ok(format!(
            "s3://{}/{} written ({} bytes)",
            input.bucket,
            input.key,
            input.body.len()
        ))
    }
}

#[async_trait]
impl BaseTool for S3PutTool {
    fn name(&self) -> &str {
        "s3_put"
    }

    fn description(&self) -> &str {
        "Write a text object to S3 with SigV4. Credentials from AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY / AWS_SESSION_TOKEN. Input: {\"bucket\":\"...\",\"key\":\"path/file.txt\",\"body\":\"...\"}."
    }

    async fn run(&self, input: String) -> Result<String, ToolError> {
        let parsed: S3PutInput = serde_json::from_str(&input)
            .map_err(|e| ToolError::InvalidInput(format!("JSON parse failed: {e}")))?;
        self.invoke(parsed).await
    }
}

// ── GCS media upload ───────────────────────────────────────────────────────

/// Input for [`GcsPutTool`].
#[derive(Debug, Deserialize, JsonSchema)]
pub struct GcsPutInput {
    /// Bucket name.
    pub bucket: String,
    /// Object name.
    pub object: String,
    /// Object body (UTF-8 text).
    pub body: String,
    /// Content type (default `text/plain`).
    pub content_type: Option<String>,
    /// Endpoint override (emulators/tests).
    ///
    /// Only accepted when its origin matches the endpoint bound at tool
    /// construction; the bearer token is never sent to another origin (FA-146).
    pub endpoint: Option<String>,
}

/// Uploads an object to GCS with a bearer token.
///
/// The endpoint is bound at construction (`https://storage.googleapis.com` by
/// default). A tool-input `endpoint` override is accepted only when it has the
/// same origin, so a model cannot redirect the OAuth token to an arbitrary
/// public host (FA-146).
#[derive(Debug, Default)]
pub struct GcsPutTool {
    endpoint: Option<String>,
}

impl GcsPutTool {
    /// Binds a different upload endpoint at construction (emulators/tests).
    ///
    /// The bearer token is only ever sent to this bound origin; tool input
    /// cannot redirect it elsewhere (FA-146).
    pub fn with_endpoint(mut self, endpoint: impl Into<String>) -> Self {
        self.endpoint = Some(endpoint.into());
        self
    }
}

/// Builds the GCS media-upload URL.
pub fn gcs_upload_url(bucket: &str, object: &str, endpoint: Option<&str>) -> String {
    let base = endpoint
        .unwrap_or("https://storage.googleapis.com")
        .trim_end_matches('/');
    format!(
        "{base}/upload/storage/v1/b/{bucket}/o?uploadType=media&name={}",
        uri_encode(object)
    )
}

#[async_trait]
impl Tool for GcsPutTool {
    type Input = GcsPutInput;
    type Output = String;

    async fn invoke(&self, input: Self::Input) -> Result<Self::Output, ToolError> {
        // Resolve the endpoint before reading the token so an untrusted
        // override is rejected without touching credentials (FA-146).
        let trusted = self
            .endpoint
            .as_deref()
            .unwrap_or("https://storage.googleapis.com");
        let endpoint = resolve_trusted_endpoint(trusted, input.endpoint.as_deref(), "GCS upload")?;
        let token = std::env::var("GOOGLE_OAUTH_ACCESS_TOKEN").map_err(|_| {
            ToolError::InvalidInput("GOOGLE_OAUTH_ACCESS_TOKEN is not set".to_string())
        })?;
        let url = gcs_upload_url(&input.bucket, &input.object, Some(endpoint.as_str()));
        let authorization = format!("Bearer {token}");
        let content_type = input
            .content_type
            .as_deref()
            .unwrap_or("text/plain; charset=utf-8");
        // The JSON API `uploadType=media` endpoint requires POST; a PUT is
        // rejected by a conforming GCS endpoint (FA-144).
        let response = guarded_post_bytes_with_headers(
            &url,
            input.body.as_bytes(),
            Some(content_type),
            &[("authorization", authorization.as_str())],
            true,
            Some(std::time::Duration::from_secs(30)),
        )
        .await?;
        let status = response.status();
        if !status.is_success() {
            let (body, _) = read_body_bounded(response, 4_096).await.unwrap_or_default();
            return Err(ToolError::ExecutionFailed(format!(
                "GCS upload returned {status}: {body}"
            )));
        }
        Ok(format!(
            "gs://{}/{} written ({} bytes)",
            input.bucket,
            input.object,
            input.body.len()
        ))
    }
}

#[async_trait]
impl BaseTool for GcsPutTool {
    fn name(&self) -> &str {
        "gcs_put"
    }

    fn description(&self) -> &str {
        "Upload a text object to GCS (media upload) with GOOGLE_OAUTH_ACCESS_TOKEN. Input: {\"bucket\":\"...\",\"object\":\"path/file.txt\",\"body\":\"...\"}."
    }

    async fn run(&self, input: String) -> Result<String, ToolError> {
        let parsed: GcsPutInput = serde_json::from_str(&input)
            .map_err(|e| ToolError::InvalidInput(format!("JSON parse failed: {e}")))?;
        self.invoke(parsed).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;

    /// AWS documentation SigV4 "GET Object" example (Range header variant).
    #[test]
    fn sigv4_matches_the_aws_documented_example() {
        let timestamp = Utc.with_ymd_and_hms(2013, 5, 24, 0, 0, 0).unwrap();
        let headers = sign_v4(&SigV4Request {
            method: "GET",
            host: "examplebucket.s3.amazonaws.com",
            path: "/test.txt",
            query: "",
            payload: b"",
            region: "us-east-1",
            service: "s3",
            access_key: "AKIAIOSFODNN7EXAMPLE",
            secret_key: "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
            session_token: None,
            extra_headers: vec![("range", "bytes=0-9".to_string())],
            timestamp,
        });
        let authorization = headers
            .iter()
            .find(|(name, _)| name == "authorization")
            .map(|(_, value)| value.as_str())
            .unwrap();
        assert!(authorization
            .contains("Credential=AKIAIOSFODNN7EXAMPLE/20130524/us-east-1/s3/aws4_request"));
        assert!(authorization.contains("SignedHeaders=host;range;x-amz-content-sha256;x-amz-date"));
        assert!(
            authorization.ends_with(
                "Signature=f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41"
            ),
            "{authorization}"
        );
    }

    #[test]
    fn paths_are_percent_encoded_once() {
        assert_eq!(
            encode_path("folder/report one.txt"),
            "/folder/report%20one.txt"
        );
    }

    #[test]
    fn paths_keep_their_slashes_and_encode_non_ascii_once() {
        // FA-126: leading/trailing slashes are part of the object key, not noise to trim.
        assert_eq!(encode_path("/a/b/"), "//a/b/");
        assert_eq!(encode_path("a//b"), "/a//b");
        assert_eq!(
            encode_path("目录/报告 1.txt"),
            "/%E7%9B%AE%E5%BD%95/%E6%8A%A5%E5%91%8A%201.txt"
        );
        // A literal `%` is itself encoded, so an incoming escape is not mistaken for one.
        assert_eq!(encode_path("a%20b"), "/a%2520b");
    }

    /// Signature vector for a key containing a space. `object_url` encodes the key once,
    /// `Url::path` returns that encoded path, and `sign_v4` must sign it verbatim; signing
    /// `%2520` instead of `%20` produces a different signature (FA-126).
    #[test]
    fn s3_signature_covers_the_encoded_key_exactly_once() {
        let tool = S3PutTool::new();
        let input = S3PutInput {
            bucket: "bucket".into(),
            key: "folder/report one.txt".into(),
            body: "hello".into(),
            content_type: None,
            region: None,
            endpoint: None,
        };
        let url = tool.object_url(&input, "us-east-1");
        let parsed = url::Url::parse(&url).unwrap();
        assert_eq!(parsed.path(), "/folder/report%20one.txt");

        let timestamp = Utc.with_ymd_and_hms(2024, 1, 15, 12, 0, 0).unwrap();
        let headers = sign_v4(&SigV4Request {
            method: "PUT",
            host: parsed.host_str().unwrap(),
            path: parsed.path(),
            query: "",
            payload: b"hello",
            region: "us-east-1",
            service: "s3",
            access_key: "AKIDEXAMPLE",
            secret_key: "SECRETEXAMPLE",
            session_token: None,
            extra_headers: Vec::new(),
            timestamp,
        });
        let authorization = headers
            .iter()
            .find(|(name, _)| name == "authorization")
            .map(|(_, value)| value.as_str())
            .unwrap();
        assert!(
            authorization.ends_with(
                "Signature=5c309874084b3ad010204e5fc11d081131609e246145a1deb6e1fd01d97d8819"
            ),
            "signature must cover /folder/report%20one.txt exactly once: {authorization}"
        );
    }

    #[test]
    fn s3_urls_cover_virtual_host_and_custom_endpoints() {
        let tool = S3PutTool::new();
        let input = S3PutInput {
            bucket: "bucket".into(),
            key: "a/b.txt".into(),
            body: String::new(),
            content_type: None,
            region: None,
            endpoint: None,
        };
        assert_eq!(
            tool.object_url(&input, "eu-west-1"),
            "https://bucket.s3.eu-west-1.amazonaws.com/a/b.txt"
        );
        let custom = S3PutInput {
            endpoint: Some("http://127.0.0.1:9000".into()),
            ..input
        };
        assert_eq!(
            tool.object_url(&custom, "eu-west-1"),
            "http://127.0.0.1:9000/bucket/a/b.txt"
        );
    }

    #[test]
    fn gcs_upload_url_encodes_the_object() {
        assert_eq!(
            gcs_upload_url("bucket", "folder/report one.txt", None),
            "https://storage.googleapis.com/upload/storage/v1/b/bucket/o?uploadType=media&name=folder%2Freport%20one.txt"
        );
    }

    #[tokio::test]
    async fn gcs_tool_rejects_untrusted_endpoint_before_reading_credentials() {
        // FA-146: the token must never be attached to a model-supplied origin.
        // Endpoint validation runs first, so this does not depend on the env.
        let error = GcsPutTool::default()
            .invoke(GcsPutInput {
                bucket: "bucket".into(),
                object: "o.txt".into(),
                body: "hello".into(),
                content_type: None,
                endpoint: Some("https://evil.example".into()),
            })
            .await
            .unwrap_err();
        let text = error.to_string();
        assert!(text.contains("origin"), "{text}");
        assert!(text.contains("evil.example"), "{text}");
    }

    #[test]
    fn gcs_endpoint_binding_is_per_tool_instance() {
        let tool = GcsPutTool::default().with_endpoint("http://127.0.0.1:4443/");
        assert_eq!(tool.endpoint.as_deref(), Some("http://127.0.0.1:4443/"));
        // The test/emulator binding is the trusted origin; a tool-input
        // override of the same origin is accepted, a different host is not.
        assert!(resolve_trusted_endpoint(
            tool.endpoint.as_deref().unwrap(),
            Some("http://127.0.0.1:4443"),
            "GCS upload"
        )
        .is_ok());
        assert!(resolve_trusted_endpoint(
            tool.endpoint.as_deref().unwrap(),
            Some("https://storage.googleapis.com"),
            "GCS upload"
        )
        .is_err());
    }
}
