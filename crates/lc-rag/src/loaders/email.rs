//! Email loader (B3): `.eml` messages and `.mbox` archives.
//!
//! Handles the parts that matter for retrieval without a MIME crate: header
//! unfolding, `quoted-printable` / `base64` transfer encodings, the common
//! `multipart/alternative` layout (preferring `text/plain`, falling back to
//! HTML stripped to text), and one document per message. Encoded-words in
//! headers (`=?utf-8?...?=`) and non-UTF-8 charsets are left as-is.

use std::collections::HashMap;
use std::sync::LazyLock;

use async_trait::async_trait;
use regex::Regex;

use super::{bounded_read_bytes, html_to_text, DocumentLoader, LoaderError};
use lc_vector_stores::Document;

static HEADER_FOLD_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\r?\n[ \t]+").expect("header fold regex"));

/// Which container the loader reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmailFormat {
    /// A single RFC 822 message.
    Eml,
    /// An mbox archive (messages separated by `From ` lines).
    Mbox,
}

/// EML / MBOX loader.
pub struct EmailLoader {
    path: String,
    format: EmailFormat,
}

impl EmailLoader {
    /// Loads a single `.eml` file.
    pub fn eml(path: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            format: EmailFormat::Eml,
        }
    }

    /// Loads an mbox archive.
    pub fn mbox(path: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            format: EmailFormat::Mbox,
        }
    }
}

fn split_message(text: &str) -> (String, String) {
    let normalized = text.replace("\r\n", "\n");
    match normalized.split_once("\n\n") {
        Some((headers, body)) => (headers.to_string(), body.to_string()),
        None => (normalized, String::new()),
    }
}

fn parse_headers(raw: &str) -> HashMap<String, String> {
    let unfolded = HEADER_FOLD_RE.replace_all(raw, " ");
    let mut map = HashMap::new();
    for line in unfolded.lines() {
        if let Some((name, value)) = line.split_once(':') {
            map.entry(name.trim().to_ascii_lowercase())
                .or_insert_with(|| value.trim().to_string());
        }
    }
    map
}

fn quoted_printable_decode(input: &str) -> Vec<u8> {
    let bytes = input.as_bytes();
    let mut output = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'=' {
            if index + 2 < bytes.len()
                && bytes[index + 1].is_ascii_hexdigit()
                && bytes[index + 2].is_ascii_hexdigit()
            {
                let hex = std::str::from_utf8(&bytes[index + 1..index + 3])
                    .ok()
                    .and_then(|hex| u8::from_str_radix(hex, 16).ok());
                if let Some(byte) = hex {
                    output.push(byte);
                    index += 3;
                    continue;
                }
            }
            // Soft line break (`=\n` / `=\r\n`) or a stray `=`.
            if matches!(bytes.get(index + 1), Some(b'\n') | Some(b'\r')) {
                index += if bytes.get(index + 1) == Some(&b'\r') {
                    3
                } else {
                    2
                };
                continue;
            }
        }
        output.push(bytes[index]);
        index += 1;
    }
    output
}

fn base64_decode(input: &str) -> Option<Vec<u8>> {
    let mut output = Vec::new();
    let mut buffer: u32 = 0;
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

fn decode_part(body: &str, encoding: Option<&str>) -> String {
    match encoding.map(str::to_ascii_lowercase).as_deref() {
        Some("base64") => base64_decode(body)
            .and_then(|bytes| String::from_utf8(bytes).ok())
            .unwrap_or_else(|| body.to_string()),
        Some("quoted-printable") => {
            String::from_utf8(quoted_printable_decode(body)).unwrap_or_else(|_| body.to_string())
        }
        _ => body.to_string(),
    }
}

fn boundary(content_type: &str) -> Option<String> {
    let marker = "boundary=";
    let start = content_type.find(marker)? + marker.len();
    let rest = &content_type[start..];
    let value = if let Some(rest) = rest.strip_prefix('"') {
        rest.split('"').next().unwrap_or("")
    } else {
        rest.split(';').next().unwrap_or("").trim()
    };
    (!value.is_empty()).then(|| value.to_string())
}

/// Picks the readable body: text/plain when present, else HTML stripped, else
/// the raw body.
fn body_text(headers: &HashMap<String, String>, body: &str) -> String {
    let content_type = headers
        .get("content-type")
        .cloned()
        .unwrap_or_else(|| "text/plain".to_string());
    let encoding = headers.get("content-transfer-encoding").map(String::as_str);

    if content_type.to_ascii_lowercase().starts_with("multipart/") {
        if let Some(boundary) = boundary(&content_type) {
            let delimiter = format!("--{boundary}");
            let mut plain: Option<String> = None;
            let mut html: Option<String> = None;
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
                let decoded = decode_part(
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
                return html_to_text(&html);
            }
        }
        return String::new();
    }

    let decoded = decode_part(body, encoding);
    if content_type.to_ascii_lowercase().starts_with("text/html") {
        html_to_text(&decoded)
    } else {
        decoded.trim().to_string()
    }
}

fn message_document(message: &str, source: &str, index: Option<usize>) -> Option<Document> {
    let (header_block, body) = split_message(message);
    let headers = parse_headers(&header_block);
    let text = body_text(&headers, &body);
    if text.is_empty() {
        return None;
    }
    let mut document = Document::new(text)
        .with_metadata("source", source.to_string())
        .with_metadata(
            "subject",
            headers.get("subject").cloned().unwrap_or_default(),
        )
        .with_metadata("from", headers.get("from").cloned().unwrap_or_default())
        .with_metadata("to", headers.get("to").cloned().unwrap_or_default())
        .with_metadata("date", headers.get("date").cloned().unwrap_or_default());
    if let Some(index) = index {
        document = document
            // FA-100: mbox messages are identified by archive + position so
            // two archives with the same message sequence stay distinct.
            .with_id(super::source_document_id(
                "email",
                source,
                &(index + 1).to_string(),
            ))
            .with_metadata("message", index + 1);
    } else if let Some(message_id) = headers.get("message-id") {
        document = document.with_id(message_id.clone());
    }
    Some(document)
}

fn split_mbox(text: &str) -> Vec<String> {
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
impl DocumentLoader for EmailLoader {
    async fn load(&self) -> Result<Vec<Document>, LoaderError> {
        let path = std::path::PathBuf::from(&self.path);
        let bytes = bounded_read_bytes(&path, super::MAX_LOCAL_FILE_BYTES).await?;
        let text = String::from_utf8_lossy(&bytes).into_owned();
        let documents = match self.format {
            EmailFormat::Eml => message_document(&text, &self.path, None)
                .into_iter()
                .collect(),
            EmailFormat::Mbox => split_mbox(&text)
                .iter()
                .enumerate()
                .filter_map(|(index, message)| message_document(message, &self.path, Some(index)))
                .collect(),
        };
        Ok(documents)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn loads_a_plain_eml() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("note.eml");
        std::fs::write(
            &path,
            "Subject: Release plan\nFrom: a@example.com\nTo: b@example.com\n\
             Content-Type: text/plain\n\nRAPTOR ships in 0.32.\n",
        )
        .unwrap();

        let documents = EmailLoader::eml(path.to_string_lossy().to_string())
            .load()
            .await
            .unwrap();
        assert_eq!(documents.len(), 1);
        assert_eq!(documents[0].content, "RAPTOR ships in 0.32.");
        assert_eq!(documents[0].metadata["subject"], "Release plan");
    }

    #[tokio::test]
    async fn prefers_plain_part_over_html_and_decodes_quoted_printable() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("multi.eml");
        std::fs::write(
            &path,
            "Subject: Multi\nContent-Type: multipart/alternative; boundary=\"b1\"\n\n\
             --b1\nContent-Type: text/plain\nContent-Transfer-Encoding: quoted-printable\n\n\
             caf=C3=A9 time\n--b1\nContent-Type: text/html\n\n<p>html wins?</p>\n--b1--\n",
        )
        .unwrap();

        let documents = EmailLoader::eml(path.to_string_lossy().to_string())
            .load()
            .await
            .unwrap();
        assert_eq!(documents[0].content, "café time");
    }

    #[tokio::test]
    async fn loads_each_mbox_message() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("archive.mbox");
        std::fs::write(
            &path,
            "From a@example.com Mon Jan  1 00:00:00 2026\nSubject: one\n\nalpha\n\n\
             From b@example.com Tue Jan  2 00:00:00 2026\nSubject: two\n\nbeta\n",
        )
        .unwrap();

        let documents = EmailLoader::mbox(path.to_string_lossy().to_string())
            .load()
            .await
            .unwrap();
        assert_eq!(documents.len(), 2);
        assert_eq!(documents[0].content, "alpha");
        assert_eq!(documents[1].content, "beta");
        assert_eq!(documents[1].metadata["message"], 2);
        // FA-100: the archive path is part of the deterministic id.
        assert!(
            documents[0]
                .id
                .as_deref()
                .is_some_and(|id| id.contains("archive.mbox")),
            "id should include the source: {:?}",
            documents[0].id
        );
    }

    #[test]
    fn base64_decodes() {
        assert_eq!(base64_decode("aGVsbG8=").unwrap(), b"hello");
        assert!(base64_decode("!!!").is_none());
    }
}
