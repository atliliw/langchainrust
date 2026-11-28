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

use crate::ssrf::{guarded_put_bytes_with_headers, read_body_bounded};
use lc_core::tools::{BaseTool, Tool, ToolError};

// ── SigV4 ──────────────────────────────────────────────────────────────────

fn sha256_hex(data: &[u8]) -> String {
    let digest = Sha256::digest(data);
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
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

fn encode_path(path: &str) -> String {
    let joined = path
        .trim_matches('/')
        .split('/')
        .map(uri_encode)
        .collect::<Vec<_>>()
        .join("/");
    format!("/{joined}")
}

/// Inputs for one SigV4 signature.
pub struct SigV4Request<'a> {
    /// HTTP method (uppercased by the signer).
    pub method: &'a str,
    /// Request host, e.g. `bucket.s3.amazonaws.com`.
    pub host: &'a str,
    /// Path (percent-encoded once by the signer).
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

    let canonical_headers: String = headers
        .iter()
        .map(|(name, value)| format!("{name}:{value}\n"))
        .collect();
    let signed_headers = headers
        .iter()
        .map(|(name, _)| name.as_str())
        .collect::<Vec<_>>()
        .join(";");

    let canonical_request = format!(
        "{}\n{}\n{}\n{}\n{}\n{}",
        request.method.to_ascii_uppercase(),
        encode_path(request.path),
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
    let signature = hmac_sha256(&key, &string_to_sign)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();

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

// ── GCS PUT ────────────────────────────────────────────────────────────────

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
    pub endpoint: Option<String>,
}

/// Uploads an object to GCS with a bearer token.
#[derive(Debug, Default)]
pub struct GcsPutTool;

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
        let token = std::env::var("GOOGLE_OAUTH_ACCESS_TOKEN").map_err(|_| {
            ToolError::InvalidInput("GOOGLE_OAUTH_ACCESS_TOKEN is not set".to_string())
        })?;
        let url = gcs_upload_url(&input.bucket, &input.object, input.endpoint.as_deref());
        let authorization = format!("Bearer {token}");
        let content_type = input
            .content_type
            .as_deref()
            .unwrap_or("text/plain; charset=utf-8");
        let response = guarded_put_bytes_with_headers(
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
}
