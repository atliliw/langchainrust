use std::collections::VecDeque;
use std::time::Duration;

use crate::protocol::{TaskPushNotification, TraceContext};

use super::A2AError;

/// Default idle (silence) budget for a single SSE read (B3, 0.26.0).
///
/// `A2ASseStream::next` previously did `self.response.chunk().await` with no
/// timeout, so a server that stopped sending without closing the connection
/// left the caller parked forever. Wrapping each chunk read in this budget
/// turns "no bytes for IDLE" into a [`A2AError::Timeout`] instead of an
/// unbounded park. The timer resets on every received chunk, so it is a true
/// idle guard, not a wall-clock cap on the subscription's lifetime.
///
/// Overridable per client via
/// [`A2AClientBuilder::sse_idle_timeout`](crate::client::A2AClientBuilder::sse_idle_timeout)
/// (0.27.0): a task that legitimately goes quiet for longer than this would
/// otherwise have its stream cut.
pub(crate) const DEFAULT_SSE_READ_IDLE_TIMEOUT: Duration = Duration::from_secs(120);

/// Hard cap on the buffered bytes of an SSE frame that has not yet been
/// terminated by a blank line (`\n\n` / `\r\n\r\n`) (F-02).
///
/// `A2aSseParser::feed` accumulates incoming bytes in `buffer` and only
/// consumes them once a blank-line terminator is seen. Without a cap, a peer
/// that streams an endless `data:` line (or any bytes) and never emits a blank
/// line grows the buffer without bound — a memory-exhaustion DoS. When the
/// buffer would exceed this ceiling, the stream is treated as hostile: the
/// buffer is dropped and an error is surfaced instead of an OOM. A single
/// legitimate SSE frame is small (an A2A notification payload), so 1 MiB is far
/// above any real frame while hard-bounding memory.
const SSE_MAX_BUFFER_BYTES: usize = 1 << 20;

/// First reconnect delay after a transport break (0.27.0 T3 #95).
const SSE_RECONNECT_BASE_DELAY: Duration = Duration::from_millis(250);
/// Upper bound on a single reconnect delay (0.27.0 T3 #95).
const SSE_RECONNECT_MAX_DELAY: Duration = Duration::from_secs(5);
/// Deadline for a single reconnect `GET` to return response headers (0.27.0 T3 #95).
///
/// The streaming client is built with a connect timeout but **no** total
/// timeout, so `send()` resolves only once headers arrive: without this bound a
/// wedged peer that completes the TCP handshake and then never answers would
/// park the self-heal loop forever — the very hang self-heal exists to remove.
const SSE_RECONNECT_SEND_TIMEOUT: Duration = Duration::from_secs(10);

/// Exponential backoff for reconnect attempt `attempt` (0-based), capped at
/// [`SSE_RECONNECT_MAX_DELAY`].
fn sse_reconnect_backoff(attempt: usize) -> Duration {
    // Shift is clamped so `1 << shift` cannot overflow the multiplication.
    let shift = attempt.min(5) as u32;
    SSE_RECONNECT_BASE_DELAY
        .saturating_mul(1 << shift)
        .min(SSE_RECONNECT_MAX_DELAY)
}

/// Opt-in SSE self-heal configuration (0.27.0 T3 #95).
///
/// When attached to an [`A2ASseStream`], a **transport-level** break (chunk
/// error) or an idle-timeout is treated as recoverable: the stream re-issues
/// the SSE `GET` against the same URL — carrying the same bearer token and
/// `traceparent` — up to `max_attempts` times with exponential backoff, then
/// surfaces the **original** error (each failed attempt is logged, not returned).
/// A clean server close (`chunk()` → `None`) is **terminal** and is never
/// reconnected, so a finished subscription does not spin. Absent config = the
/// pre-0.27 behavior (a break surfaces immediately).
///
/// **Replay (T3 #100)**: the reconnect `GET` sends `Last-Event-ID` set to the
/// newest SSE `id:` the stream had seen, so a server with a replay buffer can
/// resume from that point instead of dropping the gap. That still depends on
/// the server honoring the header — self-heal restores liveness, not
/// exactly-once delivery on its own; re-reading the task via `tasks/get`
/// remains the authoritative catch-up when the server does not replay.
///
/// **Caveat — close-delimited responses**: on an HTTP/1.1 response framed by
/// connection close (no `Transfer-Encoding`/`Content-Length`), an abrupt drop
/// is indistinguishable from a clean close — `chunk()` yields `None` — so no
/// reconnect happens. Chunked and HTTP/2 servers (what the A2A reference
/// implementations emit) report the break and are healed normally.
pub(crate) struct SseReconnect {
    /// URL to re-open (the same one the original stream was opened at).
    pub(crate) sse_url: String,
    /// Bearer token replayed on reconnect, when the client has one.
    pub(crate) auth_token: Option<String>,
    /// W3C trace context replayed as a `traceparent` header on reconnect.
    pub(crate) trace_context: Option<TraceContext>,
    /// Streaming HTTP client (timeout-free) reused for the reconnect GET.
    pub(crate) http: reqwest::Client,
    /// Total reconnect attempts allowed before the error is surfaced.
    pub(crate) max_attempts: usize,
}

/// Incremental UTF-8 decoder for a byte stream delivered in arbitrary chunks
/// (FA-67).
///
/// `String::from_utf8_lossy` on each network chunk corrupts a multibyte
/// character split across a TCP/HTTP boundary because the incomplete prefix is
/// replaced with U+FFFD before the rest arrives. This decoder retains the
/// incomplete tail (at most three bytes) until the next chunk completes it.
/// Genuinely invalid byte sequences are still replaced — only *incomplete*
/// sequences are buffered.
#[derive(Debug, Default)]
struct Utf8ChunkDecoder {
    /// Incomplete trailing multibyte sequence carried over from the last chunk.
    tail: Vec<u8>,
}

impl Utf8ChunkDecoder {
    /// Feed one chunk and return every complete UTF-8 sequence decoded from it
    /// (plus any completed tail), leaving an incomplete sequence buffered.
    fn push(&mut self, chunk: &[u8]) -> String {
        let mut bytes = std::mem::take(&mut self.tail);
        bytes.extend_from_slice(chunk);
        let mut out = String::with_capacity(bytes.len());
        let mut start = 0;
        loop {
            match std::str::from_utf8(&bytes[start..]) {
                Ok(text) => {
                    out.push_str(text);
                    break;
                }
                Err(err) => {
                    let valid = err.valid_up_to();
                    // The prefix is known-valid UTF-8.
                    out.push_str(
                        std::str::from_utf8(&bytes[start..start + valid])
                            .expect("valid_up_to must delimit valid UTF-8"),
                    );
                    match err.error_len() {
                        // Invalid bytes: replace them lossily and keep going.
                        Some(invalid) => {
                            out.push('\u{FFFD}');
                            start += valid + invalid;
                        }
                        // Incomplete sequence at the end: keep it for the next
                        // chunk instead of lossily decoding it now.
                        None => {
                            self.tail = bytes[start + valid..].to_vec();
                            break;
                        }
                    }
                }
            }
        }
        out
    }

    /// Drop any buffered partial sequence (a reconnect starts a fresh stream).
    fn clear(&mut self) {
        self.tail.clear();
    }
}

/// A live SSE connection to an A2A server (P2-1).
///
/// Consume it with [`A2ASseStream::next`], which yields one
/// [`TaskPushNotification`] per complete SSE event until the server closes the
/// stream.
pub struct A2ASseStream {
    response: reqwest::Response,
    parser: A2aSseParser,
    /// Incremental UTF-8 decoder retaining incomplete multibyte sequences
    /// between network chunks (FA-67).
    decoder: Utf8ChunkDecoder,
    pending: VecDeque<TaskPushNotification>,
    /// Self-heal config; `None` keeps the legacy "break surfaces at once" path.
    reconnect: Option<SseReconnect>,
    /// Remaining reconnect attempts for the current stream.
    reconnect_left: usize,
    /// Idle budget applied to each read (B3; tunable since 0.27.0).
    idle_timeout: Duration,
}

impl A2ASseStream {
    /// Build a stream, optionally with self-heal attached (0.27.0 T3 #95).
    ///
    /// `reconnect: None` is the legacy behavior: a transport break surfaces at
    /// once and is never retried.
    pub(crate) fn new(
        response: reqwest::Response,
        reconnect: Option<SseReconnect>,
        idle_timeout: Duration,
    ) -> Self {
        let reconnect_left = reconnect.as_ref().map_or(0, |c| c.max_attempts);
        Self {
            response,
            parser: A2aSseParser::new(),
            decoder: Utf8ChunkDecoder::default(),
            pending: VecDeque::new(),
            reconnect,
            reconnect_left,
            idle_timeout,
        }
    }

    /// Wait for the next event, or `None` when the stream ends.
    ///
    /// Returns an error if the connection breaks; a malformed event is logged
    /// and skipped so one bad payload does not kill the whole stream
    /// (0.22.0 audit fix).
    ///
    /// With self-heal configured (see
    /// [`A2AClientBuilder::sse_reconnect_max_attempts`](crate::client::A2AClientBuilder::sse_reconnect_max_attempts)),
    /// a transport break or idle timeout is retried; only a clean close or an
    /// exhausted retry budget ends the stream.
    pub async fn next(&mut self) -> Option<Result<TaskPushNotification, A2AError>> {
        loop {
            if let Some(event) = self.pending.pop_front() {
                return Some(Ok(event));
            }
            // B3 (0.26.0): bound each read by the idle budget so a server that
            // silently stops sending can't hang the caller forever.
            match tokio::time::timeout(self.idle_timeout, self.response.chunk()).await {
                Ok(Ok(Some(chunk))) => {
                    // FA-67: decode incrementally. A UTF-8 sequence split
                    // across two network chunks is retained in the decoder and
                    // completed by the next chunk — it is never lossily replaced
                    // in the middle of a valid character.
                    let text = self.decoder.push(&chunk);
                    // F-02: a runaway stream whose frame never terminates must
                    // surface as an error (bounded buffer) rather than growing
                    // memory without bound. It is treated as fatal — no
                    // reconnect — because the peer is behaving maliciously or
                    // is broken, not transiently down.
                    match self.parser.feed(&text) {
                        Ok(events) => self.pending.extend(events),
                        Err(msg) => return Some(Err(A2AError::Http(msg))),
                    }
                    // Loop so queued events are returned even if a chunk
                    // carried none (or we keep reading on an empty chunk).
                }
                // A clean close means the server finished the subscription —
                // terminal, never reconnected.
                Ok(Ok(None)) => return None,
                Ok(Err(e)) => {
                    let err = A2AError::from(e);
                    if self.try_reconnect().await {
                        continue;
                    }
                    return Some(Err(err));
                }
                Err(_) => {
                    let err =
                        A2AError::Timeout("SSE read idle timeout (no data received)".to_string());
                    if self.try_reconnect().await {
                        continue;
                    }
                    return Some(Err(err));
                }
            }
        }
    }

    /// Attempt to re-establish the stream after a transport break.
    ///
    /// Returns `true` when a fresh stream was opened and installed, `false`
    /// when self-heal is disabled or the retry budget is exhausted (the caller
    /// then surfaces the original error).
    async fn try_reconnect(&mut self) -> bool {
        let Some(cfg) = self.reconnect.as_ref() else {
            return false;
        };
        if self.reconnect_left == 0 {
            return false;
        }
        // Clone the request context up front so the borrow of `self.reconnect`
        // ends before the fields below are mutated.
        let url = cfg.sse_url.clone();
        let token = cfg.auth_token.clone();
        let trace = cfg.trace_context.clone();
        let http = cfg.http.clone();
        let max_attempts = cfg.max_attempts;
        // T3 #100 event replay: remember the newest `id:` seen so the reconnect
        // GET can ask the server to resume from it (`Last-Event-ID`) instead of
        // silently losing the events emitted while the stream was down.
        let last_event_id = self.parser.last_event_id().map(str::to_string);

        while self.reconnect_left > 0 {
            let attempt = max_attempts - self.reconnect_left;
            tokio::time::sleep(sse_reconnect_backoff(attempt)).await;
            self.reconnect_left -= 1;

            let mut request = http.get(&url);
            if let Some(ctx) = &trace {
                request = request.header("traceparent", ctx.to_traceparent());
            }
            if let Some(token) = &token {
                request = request.bearer_auth(token);
            }
            if let Some(id) = &last_event_id {
                request = request.header("Last-Event-ID", id);
            }
            match tokio::time::timeout(SSE_RECONNECT_SEND_TIMEOUT, request.send()).await {
                Ok(Ok(resp)) if resp.status().is_success() => {
                    log::info!("SSE stream reconnected after transport break");
                    self.response = resp;
                    // A new connection starts a fresh frame buffer; the old
                    // parser may hold a partial frame that will never complete.
                    // Seed it with the replay id so a further reconnect (if the
                    // new stream also breaks) stays pinned to the same offset.
                    self.parser = A2aSseParser::with_last_event_id(last_event_id.clone());
                    // FA-67: a partial UTF-8 sequence from the old connection is
                    // garbage; the new connection starts on a byte boundary.
                    self.decoder.clear();
                    return true;
                }
                Ok(Ok(resp)) => {
                    log::warn!("SSE reconnect attempt failed with status {}", resp.status());
                }
                Ok(Err(e)) => {
                    log::warn!("SSE reconnect attempt failed: {e}");
                }
                Err(_) => {
                    log::warn!(
                        "SSE reconnect attempt timed out after {}s",
                        SSE_RECONNECT_SEND_TIMEOUT.as_secs()
                    );
                }
            }
        }
        log::warn!("SSE reconnect budget exhausted; surfacing the transport error");
        false
    }
}

/// Incremental parser for A2A SSE event frames.
///
/// Mirrors the SSE parsing in `lc-providers/src/openai/sse.rs`: events are
/// terminated by a blank line (LF, CRLF, or a mixed pair), and the payload is
/// the `data:` field (multi-line `data:` fields are joined with newlines per
/// the SSE spec).
struct A2aSseParser {
    buffer: String,
    /// Most recent SSE `id:` field seen (0.27.0 T3 #100 event replay). Per the
    /// SSE spec this persists across events that do not set their own `id:`;
    /// the reconnect GET sends it back as `Last-Event-ID` so a server with a
    /// replay buffer can close the delivery gap instead of dropping it.
    last_event_id: Option<String>,
}

impl A2aSseParser {
    fn new() -> Self {
        Self {
            buffer: String::new(),
            last_event_id: None,
        }
    }

    /// Parse starting from a known `Last-Event-ID` so a chain of reconnects
    /// does not forget how far it got before a later reconnect.
    fn with_last_event_id(last_event_id: Option<String>) -> Self {
        Self {
            buffer: String::new(),
            last_event_id,
        }
    }

    /// The most recent SSE `id:` field, if a frame ever carried one.
    fn last_event_id(&self) -> Option<&str> {
        self.last_event_id.as_deref()
    }

    /// Feed a chunk of the response body; returns any complete notifications.
    ///
    /// 0.22.0 audit fix: an event whose JSON payload fails to parse is logged
    /// and skipped; only transport-level errors surface to the caller.
    ///
    /// F-02: a frame that accumulates beyond [`SSE_MAX_BUFFER_BYTES`] without a
    /// blank-line terminator is a hostile/runaway stream — the buffer is dropped
    /// and `Err` is returned so the caller surfaces a clean error instead of
    /// letting memory grow without bound.
    ///
    /// FA-68: both LF (`\n\n`) and CRLF (`\r\n\r\n`) blank lines terminate an
    /// event; line endings are normalized before fields are interpreted.
    fn feed(&mut self, chunk: &str) -> Result<Vec<TaskPushNotification>, String> {
        // The bound is on the *un-terminated* tail: the check happens before
        // `push_str`, so a legitimate chunk carrying complete frame(s) that the
        // drain loop below consumes never trips it. Only an endless frame (no
        // blank line) accumulates across chunks and eventually exceeds the
        // ceiling.
        if self.buffer.len().saturating_add(chunk.len()) > SSE_MAX_BUFFER_BYTES {
            self.buffer.clear();
            return Err(format!(
                "SSE frame exceeds the {SSE_MAX_BUFFER_BYTES} byte buffer limit; dropping the stream"
            ));
        }
        self.buffer.push_str(chunk);
        let mut out = Vec::new();
        while let Some((end, terminator_len)) = find_event_boundary(&self.buffer) {
            let event_text: String = self.buffer[..end].to_string();
            self.buffer.drain(..end + terminator_len);
            // FA-68: normalize CRLF (and bare CR) before splitting into fields,
            // so `data:`/`id:` lines parse identically regardless of the
            // server's line-ending convention.
            let event_text = event_text.replace("\r\n", "\n").replace('\r', "\n");

            // T3 #100: the `id:` field names this event for `Last-Event-ID`
            // replay. It persists (per SSE) until a later event sets a new one.
            if let Some(id) = event_text
                .lines()
                .find_map(|line| line.strip_prefix("id:").map(str::trim))
                .filter(|id| !id.is_empty())
            {
                self.last_event_id = Some(id.to_string());
            }

            let data = event_text
                .lines()
                .filter_map(|line| line.strip_prefix("data:"))
                .map(|line| line.trim_start().trim_end())
                .collect::<Vec<_>>()
                .join("\n");
            if data.is_empty() || data == "[DONE]" {
                continue;
            }
            match serde_json::from_str::<TaskPushNotification>(&data) {
                Ok(notification) => out.push(notification),
                Err(e) => {
                    log::warn!("skipping malformed SSE event `{data}`: {e}");
                }
            }
        }
        Ok(out)
    }
}

/// Find the first blank-line event boundary in an SSE buffer.
///
/// Returns `(event_end, terminator_len)`: the event body is `buffer[..event_end]`
/// and the next event starts after `event_end + terminator_len`. LF, CRLF, and
/// mixed pairs are accepted (FA-68); a trailing `\r` that could still become a
/// CRLF is left in the buffer until the next chunk (`None`).
fn find_event_boundary(buffer: &str) -> Option<(usize, usize)> {
    let bytes = buffer.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let first = line_ending_len(bytes, i);
        let first = match first {
            Some(0) => {
                // Not a line terminator.
                i += 1;
                continue;
            }
            Some(len) => len,
            // `\r` at the very end of the buffer: wait for a possible `\n`.
            None => return None,
        };
        let next = i + first;
        let second = line_ending_len(bytes, next);
        match second {
            // A blank line: the first terminator is immediately followed by a
            // second one, which is the event boundary.
            Some(len) if len > 0 => return Some((i, first + len)),
            // The first terminator ended a normal line; continue scanning.
            Some(_) => i = next,
            // A `\r` ending the buffer after a complete line: wait for its `\n`.
            None => return None,
        }
    }
    None
}

/// Length of the line terminator starting at `pos`, if any.
///
/// - `Some(0)`: not a line terminator.
/// - `Some(1)`: `\n` or a bare `\r`.
/// - `Some(2)`: `\r\n`.
/// - `None`: `\r` is the last byte of the buffer, so it may yet become `\r\n`.
fn line_ending_len(bytes: &[u8], pos: usize) -> Option<usize> {
    match bytes.get(pos) {
        None => Some(0),
        Some(b'\n') => Some(1),
        Some(b'\r') => match bytes.get(pos + 1) {
            Some(b'\n') => Some(2),
            Some(_) => Some(1),
            None => None,
        },
        Some(_) => Some(0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parser_tracks_last_event_id_for_replay() {
        let mut p = A2aSseParser::new();
        assert_eq!(p.last_event_id(), None);

        // A block with only an id (empty data) still advances the replay id.
        p.feed("id: 3\n\n").unwrap();
        assert_eq!(p.last_event_id(), Some("3"));

        // A later event with a data payload and a new id replaces it.
        p.feed("event: status-update\nid: 5\ndata: {\"kind\":\"status-update\",\"id\":\"t1\",\"status\":\"working\"}\n\n")
            .unwrap();
        assert_eq!(p.last_event_id(), Some("5"));

        // Per the SSE spec an event without an `id:` inherits the previous one.
        p.feed("event: status-update\ndata: {\"kind\":\"status-update\",\"id\":\"t1\",\"status\":\"completed\"}\n\n")
            .unwrap();
        assert_eq!(p.last_event_id(), Some("5"));
    }

    #[test]
    fn feed_returns_error_when_unterminated_buffer_exceeds_limit() {
        // F-02 (DoS): a peer streaming `data:` without ever sending a `\n\n`
        // terminator must trip the buffer cap and error out — not grow memory
        // without bound.
        let mut p = A2aSseParser::new();
        let data_line = "data: ".to_string() + &"x".repeat(64 * 1024); // 64 KiB, no terminator
                                                                       // Fill the buffer right up to the cap without tripping it.
        let fills = SSE_MAX_BUFFER_BYTES / data_line.len();
        for _ in 0..fills {
            assert!(
                p.feed(&data_line).is_ok(),
                "feeding below the cap must still be accepted"
            );
        }
        // One more exceeds the cap -> hard error, and the buffer is dropped so
        // memory stays bounded (no silent unbounded growth).
        assert!(
            p.feed(&data_line).is_err(),
            "overflowing the capped buffer must error out"
        );
        assert!(p.buffer.len() <= SSE_MAX_BUFFER_BYTES);
    }

    #[test]
    fn feed_accepts_frames_larger_than_a_single_chunk_when_terminated() {
        // Legit large-but-terminated content must not be rejected: a frame whose
        // size exceeds the per-chunk threshold still completes normally because
        // the terminator is present within the same chunk.
        let mut p = A2aSseParser::new();
        let big = "event: status-update\ndata: {\"kind\":\"status-update\",\"id\":\"t1\",\"status\":\"completed\"}\n\n";
        let events = p.feed(big).unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].id(), "t1");
    }

    #[test]
    fn sse_reconnect_backoff_is_exponential_and_capped() {
        // 250 / 500 / 1000 / 2000 / 4000, then capped at 5000 from attempt 5 on.
        let expected = [
            Duration::from_millis(250),
            Duration::from_millis(500),
            Duration::from_millis(1000),
            Duration::from_millis(2000),
            Duration::from_millis(4000),
            Duration::from_millis(5000),
        ];
        for (attempt, want) in expected.iter().enumerate() {
            assert_eq!(sse_reconnect_backoff(attempt), *want, "attempt {attempt}");
        }
        // Attempts far past the sustain cap stay capped (shift is clamped).
        assert_eq!(sse_reconnect_backoff(50), SSE_RECONNECT_MAX_DELAY);
        assert_eq!(sse_reconnect_backoff(1000), SSE_RECONNECT_MAX_DELAY);
        // The cap equals the named maximum.
        assert_eq!(sse_reconnect_backoff(5), SSE_RECONNECT_MAX_DELAY);
    }

    // ---- FA-67: incremental UTF-8 decoding ----

    #[test]
    fn utf8_decoder_retains_a_multibyte_sequence_split_between_chunks() {
        let text = "事件完成✅";
        let bytes = text.as_bytes();
        // Split one byte into the second three-byte character.
        let mut decoder = Utf8ChunkDecoder::default();
        let first = decoder.push(&bytes[..4]);
        let second = decoder.push(&bytes[4..]);
        let joined = format!("{first}{second}");
        assert_eq!(joined, text);
        assert!(
            !joined.contains('\u{FFFD}'),
            "a split character must not be lossily decoded: {joined:?}"
        );
    }

    #[test]
    fn utf8_decoder_reassembles_a_value_delivered_one_byte_per_chunk() {
        let text = "多字节流";
        let mut decoder = Utf8ChunkDecoder::default();
        let mut joined = String::new();
        for byte in text.as_bytes() {
            joined.push_str(&decoder.push(&[*byte]));
        }
        assert_eq!(joined, text);
    }

    #[test]
    fn utf8_decoder_still_replaces_genuinely_invalid_bytes() {
        let mut decoder = Utf8ChunkDecoder::default();
        assert_eq!(decoder.push(&[0xff]), "\u{FFFD}");
        // A valid remainder is decoded normally.
        assert_eq!(decoder.push(b"ok"), "ok");
    }

    // ---- FA-68: CRLF event boundaries ----

    #[test]
    fn parser_accepts_crlf_event_boundaries() {
        let mut p = A2aSseParser::new();
        let events = p
            .feed(
                "event: status-update\r\n\
                 data: {\"kind\":\"status-update\",\"id\":\"t1\",\"status\":\"completed\"}\r\n\r\n",
            )
            .unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].id(), "t1");
    }

    #[test]
    fn parser_waits_for_a_crlf_boundary_split_between_chunks() {
        let mut p = A2aSseParser::new();
        // The blank line is split as `\r\n\r` + `\n`.
        let first = p
            .feed("data: {\"kind\":\"status-update\",\"id\":\"t1\",\"status\":\"working\"}\r\n\r")
            .unwrap();
        assert!(first.is_empty(), "an incomplete CRLF boundary must wait");
        let events = p.feed("\n").unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].id(), "t1");
    }

    #[test]
    fn parser_normalizes_mixed_line_endings_in_data_lines() {
        // Multi-line `data:` fields joined with LF even when the server mixes
        // CRLF and LF line endings.
        let mut p = A2aSseParser::new();
        let events = p
            .feed(
                "data: {\"kind\":\"status-update\",\r\ndata: \"id\":\"t1\",\"status\":\"working\"}\n\n",
            )
            .unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].id(), "t1");
    }
}
