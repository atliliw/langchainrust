//! Email tool (D4): read `.eml` messages and `.mbox` archives.
//!
//! Handles header unfolding, `quoted-printable` / `base64` bodies, and
//! `multipart/*` parts (preferring `text/plain`, falling back to stripped HTML).
//! Encoded-words in headers and non-UTF-8 charsets are returned as-is.

use std::collections::HashMap;
use std::path::Path;

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use lc_core::tools::{BaseTool, Tool, ToolError};

/// Input for [`EmailTool`].
#[derive(Debug, Deserialize, JsonSchema)]
pub struct EmailToolInput {
    /// `.eml` file or `.mbox` archive path.
    pub path: String,
    /// Maximum messages returned from an mbox (default 100, max 1000).
    pub max_messages: Option<usize>,
}

/// One parsed message.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct EmailMessage {
    /// Subject header.
    pub subject: String,
    /// From header.
    pub from: String,
    /// To header.
    pub to: String,
    /// Date header.
    pub date: String,
    /// Plain-text body.
    pub body: String,
}

/// Output of [`EmailTool`].
#[derive(Debug, Serialize)]
pub struct EmailToolOutput {
    /// Source path.
    pub source: String,
    /// Parsed messages.
    pub messages: Vec<EmailMessage>,
}

/// Reads email files.
#[derive(Debug, Default)]
pub struct EmailTool;

fn split_message(text: &str) -> (String, String) {
    let normalized = text.replace("\r\n", "\n");
    match normalized.split_once("\n\n") {
        Some((headers, body)) => (headers.to_string(), body.to_string()),
        None => (normalized, String::new()),
    }
}

fn parse_headers(raw: &str) -> HashMap<String, String> {
    let unfolded = raw.replace("\n ", " ").replace("\n\t", " ");
    let mut headers = HashMap::new();
    for line in unfolded.lines() {
        if let Some((name, value)) = line.split_once(':') {
            headers
                .entry(name.trim().to_ascii_lowercase())
                .or_insert_with(|| value.trim().to_string());
        }
    }
    headers
}

fn quoted_printable(input: &str) -> Vec<u8> {
    let bytes = input.as_bytes();
    let mut output = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'='
            && index + 2 < bytes.len()
            && bytes[index + 1].is_ascii_hexdigit()
            && bytes[index + 2].is_ascii_hexdigit()
        {
            if let Ok(hex) = std::str::from_utf8(&bytes[index + 1..index + 3]) {
                if let Ok(byte) = u8::from_str_radix(hex, 16) {
                    output.push(byte);
                    index += 3;
                    continue;
                }
            }
        }
        if bytes[index] == b'=' && matches!(bytes.get(index + 1), Some(b'\n') | Some(b'\r')) {
            index += if bytes.get(index + 1) == Some(&b'\r') {
                3
            } else {
                2
            };
            continue;
        }
        output.push(bytes[index]);
        index += 1;
    }
    output
}

fn base64(input: &str) -> Option<Vec<u8>> {
    let mut output = Vec::new();
    let mut buffer = 0u32;
    let mut bits = 0u32;
    for byte in input.bytes() {
        let value = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            b'\r' | b'\n' | b' ' | b'\t' => continue,
            _ => return None,
        };
        buffer = (buffer << 6) | u32::from(value);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            output.push((buffer >> bits) as u8);
            buffer &= (1 << bits) - 1;
        }
    }
    Some(output)
}

fn decode_body(body: &str, encoding: Option<&str>) -> String {
    match encoding.map(str::to_ascii_lowercase).as_deref() {
        Some("base64") => base64(body)
            .and_then(|bytes| String::from_utf8(bytes).ok())
            .unwrap_or_else(|| body.to_string()),
        Some("quoted-printable") => {
            String::from_utf8(quoted_printable(body)).unwrap_or_else(|_| body.to_string())
        }
        _ => body.to_string(),
    }
}

fn strip_html(html: &str) -> String {
    let mut text = String::with_capacity(html.len());
    let mut in_tag = false;
    for ch in html.chars() {
        match ch {
            '<' => {
                in_tag = true;
                text.push(' ');
            }
            '>' => in_tag = false,
            _ if !in_tag => text.push(ch),
            _ => {}
        }
    }
    text.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&nbsp;", " ")
}

fn boundary(content_type: &str) -> Option<String> {
    let start = content_type.find("boundary=")? + "boundary=".len();
    let rest = &content_type[start..];
    let value = if let Some(rest) = rest.strip_prefix('"') {
        rest.split('"').next().unwrap_or("")
    } else {
        rest.split(';').next().unwrap_or("").trim()
    };
    (!value.is_empty()).then(|| value.to_string())
}

fn body_text(headers: &HashMap<String, String>, body: &str) -> String {
    let content_type = headers
        .get("content-type")
        .cloned()
        .unwrap_or_else(|| "text/plain".to_string());
    let encoding = headers.get("content-transfer-encoding").map(String::as_str);

    if content_type.to_ascii_lowercase().starts_with("multipart/") {
        if let Some(boundary) = boundary(&content_type) {
            let delimiter = format!("--{boundary}");
            let mut plain = None;
            let mut html = None;
            for part in body.split(&delimiter).skip(1) {
                let part = part.trim_start_matches(['\r', '\n']);
                if part.starts_with("--") {
                    break;
                }
                let (part_headers, part_body) = split_message(part);
                let part_headers = parse_headers(&part_headers);
                let part_type = part_headers
                    .get("content-type")
                    .map(|value| value.to_ascii_lowercase())
                    .unwrap_or_default();
                let decoded = decode_body(
                    &part_body,
                    part_headers
                        .get("content-transfer-encoding")
                        .map(String::as_str),
                );
                if part_type.starts_with("text/plain") && plain.is_none() {
                    plain = Some(decoded);
                } else if part_type.starts_with("text/html") && html.is_none() {
                    html = Some(decoded);
                }
            }
            if let Some(plain) = plain {
                return plain.trim().to_string();
            }
            if let Some(html) = html {
                return strip_html(&html)
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ");
            }
        }
        return String::new();
    }

    let decoded = decode_body(body, encoding);
    if content_type.to_ascii_lowercase().starts_with("text/html") {
        strip_html(&decoded)
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    } else {
        decoded.trim().to_string()
    }
}

/// Parses one RFC 822 message.
pub fn parse_email(message: &str) -> EmailMessage {
    let (header_block, body) = split_message(message);
    let headers = parse_headers(&header_block);
    EmailMessage {
        subject: headers.get("subject").cloned().unwrap_or_default(),
        from: headers.get("from").cloned().unwrap_or_default(),
        to: headers.get("to").cloned().unwrap_or_default(),
        date: headers.get("date").cloned().unwrap_or_default(),
        body: body_text(&headers, &body),
    }
}

/// Splits an mbox archive into messages.
pub fn split_mbox(text: &str) -> Vec<String> {
    let mut messages = Vec::new();
    let mut current = String::new();
    let mut previous_blank = true;
    for line in text.replace("\r\n", "\n").split('\n') {
        if line.starts_with("From ") && (current.is_empty() || previous_blank) {
            if !current.trim().is_empty() {
                messages.push(std::mem::take(&mut current));
            }
            previous_blank = false;
            continue;
        }
        current.push_str(line);
        current.push('\n');
        previous_blank = line.trim().is_empty();
    }
    if !current.trim().is_empty() {
        messages.push(current);
    }
    messages
}

#[async_trait]
impl Tool for EmailTool {
    type Input = EmailToolInput;
    type Output = EmailToolOutput;

    async fn invoke(&self, input: Self::Input) -> Result<Self::Output, ToolError> {
        let path = Path::new(&input.path);
        let bytes = tokio::fs::read(path).await.map_err(|error| {
            ToolError::InvalidInput(format!("cannot read {}: {error}", input.path))
        })?;
        let text = String::from_utf8_lossy(&bytes).into_owned();
        let extension = path
            .extension()
            .map(|extension| extension.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        let messages = if extension == "mbox" {
            split_mbox(&text)
                .into_iter()
                .take(input.max_messages.unwrap_or(100).min(1_000))
                .map(|message| parse_email(&message))
                .collect()
        } else {
            vec![parse_email(&text)]
        };
        Ok(EmailToolOutput {
            source: input.path,
            messages,
        })
    }
}

#[async_trait]
impl BaseTool for EmailTool {
    fn name(&self) -> &str {
        "email_read"
    }

    fn description(&self) -> &str {
        "Read a .eml message or .mbox archive as JSON messages. Input: {\"path\": \"mail.eml\", \"max_messages\": 100}."
    }

    async fn run(&self, input: String) -> Result<String, ToolError> {
        let parsed: EmailToolInput = serde_json::from_str(&input)
            .map_err(|e| ToolError::InvalidInput(format!("JSON parse failed: {e}")))?;
        let output = self.invoke(parsed).await?;
        serde_json::to_string_pretty(&output)
            .map_err(|e| ToolError::ExecutionFailed(format!("serialization failed: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_plain_and_quoted_printable_messages() {
        let plain = "Subject: Hi\nFrom: a@example.com\n\nHello world\n";
        let message = parse_email(plain);
        assert_eq!(message.subject, "Hi");
        assert_eq!(message.body, "Hello world");

        let qp = "Subject: Multi\nContent-Type: multipart/alternative; boundary=\"b\"\n\n\
                  --b\nContent-Type: text/plain\nContent-Transfer-Encoding: quoted-printable\n\n\
                  caf=C3=A9\n--b\nContent-Type: text/html\n\n<p>nope</p>\n--b--\n";
        let message = parse_email(qp);
        assert_eq!(message.body, "café");
    }

    #[tokio::test]
    async fn reads_mbox_archives() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("archive.mbox");
        std::fs::write(
            &path,
            "From a@example.com Mon Jan  1 00:00:00 2026\nSubject: one\n\nalpha\n\n\
             From b@example.com Tue Jan  2 00:00:00 2026\nSubject: two\n\nbeta\n",
        )
        .unwrap();
        let output = EmailTool
            .invoke(EmailToolInput {
                path: path.to_string_lossy().to_string(),
                max_messages: None,
            })
            .await
            .unwrap();
        assert_eq!(output.messages.len(), 2);
        assert_eq!(output.messages[0].body, "alpha");
        assert_eq!(output.messages[1].subject, "two");
    }

    #[tokio::test]
    async fn missing_file_is_an_invalid_input() {
        let error = EmailTool
            .invoke(EmailToolInput {
                path: "/definitely/missing.eml".into(),
                max_messages: None,
            })
            .await
            .unwrap_err();
        assert!(error.to_string().contains("cannot read"), "{error}");
    }
}
