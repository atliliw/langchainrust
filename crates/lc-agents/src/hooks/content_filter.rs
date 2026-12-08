// lc-agents/src/hooks/content_filter.rs
//! ContentFilterHook — filters or replaces sensitive words in stream output.
//!
//! Scans each streaming token for sensitive words and either drops the token
//! or replaces the sensitive content with a placeholder.

use async_trait::async_trait;
use regex::{NoExpand, Regex};
use std::collections::HashMap;
use std::sync::Mutex;

use super::{AgentHook, StreamAction, StreamId};

/// A hook that filters sensitive words from streaming output.
///
/// When `on_stream_chunk` is invoked, it checks the token for any of the
/// configured sensitive words. If found, the token is either filtered (dropped)
/// or replaced with a placeholder.
///
/// # Cross-chunk matching (FA-116)
///
/// A sensitive word can be split across model chunks (`sec` then `ret`). The
/// hook therefore keeps a small rolling buffer: it withholds the longest
/// suffix of the accumulated text that could still turn into a sensitive word
/// and prepends it to the next chunk. Ordinary trailing text is forwarded
/// immediately; only a possible word prefix (at most the longest pattern minus
/// one character) is held back.
///
/// Because the trailing buffer is per hook instance, it is keyed by the
/// [`StreamId`] the executor passes to the scoped methods. One hook instance
/// can therefore serve concurrent streams without mixing their withheld
/// suffixes. The unscoped `on_stream_*` methods remain for direct single-stream
/// callers and use [`StreamId::legacy`].
///
/// # Example
///
/// ```rust,ignore
/// use lc_agents::hooks::ContentFilterHook;
///
/// let hook = ContentFilterHook::new(vec!["secret".to_string(), "password".to_string()]);
/// let executor = AgentExecutor::new(agent, tools).hook(hook);
/// ```
pub struct ContentFilterHook {
    /// Case-insensitive literal patterns compiled from the configured words.
    ///
    /// Matching runs on the **original** string, so every produced byte offset is a
    /// valid UTF-8 boundary. The previous implementation lowercased the text and
    /// reused byte offsets from that copy, which panics when lowercasing changes
    /// the byte length (e.g. `İ` → `i` + combining dot).
    patterns: Vec<Regex>,
    /// The configured words (same filter as `patterns`), used to decide which
    /// trailing characters may be the start of a word completed later.
    words: Vec<String>,
    /// Placeholder to replace sensitive words with.
    placeholder: String,
    /// If true, drop the entire token if it contains a sensitive word.
    /// If false, replace the sensitive word with the placeholder.
    drop_token: bool,
    /// Rolling tails withheld from previous chunks, one slot per stream.
    /// A possible prefix of a sensitive word whose remainder may arrive in the
    /// next chunk of the same stream.
    pending: Mutex<HashMap<StreamId, String>>,
}

impl ContentFilterHook {
    /// Creates a new ContentFilterHook with the given sensitive words.
    pub fn new(sensitive_words: Vec<String>) -> Self {
        let words: Vec<String> = sensitive_words
            .iter()
            .filter(|word| !word.is_empty())
            .cloned()
            .collect();
        let patterns = words
            .iter()
            .filter_map(|word| Regex::new(&format!("(?i){}", regex::escape(word))).ok())
            .collect();
        Self {
            patterns,
            words,
            placeholder: "[REDACTED]".to_string(),
            drop_token: false,
            pending: Mutex::new(HashMap::new()),
        }
    }

    /// Sets the placeholder for replaced words.
    pub fn with_placeholder(mut self, placeholder: impl Into<String>) -> Self {
        self.placeholder = placeholder.into();
        self
    }

    /// Sets whether to drop entire tokens containing sensitive words.
    pub fn with_drop_token(mut self, drop: bool) -> Self {
        self.drop_token = drop;
        self
    }

    /// Checks if the text contains any sensitive word.
    fn contains_sensitive(&self, text: &str) -> bool {
        self.patterns.iter().any(|pattern| pattern.is_match(text))
    }

    /// Replaces sensitive words in the text with the placeholder.
    ///
    /// Matching is case-insensitive and runs directly on the original string, so
    /// replacements always land on valid UTF-8 boundaries — no lowercase/byte-offset
    /// drift, and no panic on expansion-case characters such as `İ`. The placeholder
    /// is passed as [`NoExpand`] so a `$` in it is not treated as a capture reference.
    fn replace_sensitive(&self, text: &str) -> String {
        let mut result = text.to_string();
        for pattern in &self.patterns {
            result = pattern
                .replace_all(&result, NoExpand(&self.placeholder))
                .into_owned();
        }
        result
    }

    /// Returns the byte offset at which the safely forwardable prefix of `text`
    /// ends.
    ///
    /// Two constraints decide the split:
    /// 1. The longest suffix that is a *proper* prefix of a sensitive word is
    ///    withheld, so a word completed by the next chunk is not emitted.
    /// 2. Any complete match that would straddle the split moves the split back
    ///    to the match start (defends against an overlapping longer word whose
    ///    prefix begins inside an already-complete match).
    fn split_point(&self, text: &str) -> usize {
        let mut split = text.len() - held_suffix_bytes(text, &self.words);
        // Re-scan until stable: moving the split back to an earlier match start
        // can make another (shorter) word straddle the new split.
        loop {
            let mut adjusted = split;
            for pattern in &self.patterns {
                for matched in pattern.find_iter(text) {
                    if matched.start() < split && matched.end() > split {
                        adjusted = adjusted.min(matched.start());
                    }
                }
            }
            if adjusted == split {
                return split;
            }
            split = adjusted;
        }
    }
}

/// Length in bytes of the longest suffix of `text` that is a proper prefix of
/// one of `words`, compared case-insensitively.
fn held_suffix_bytes(text: &str, words: &[String]) -> usize {
    if text.is_empty() {
        return 0;
    }

    let chars: Vec<char> = text.chars().collect();
    let mut held = 0usize;

    for word in words {
        let word_chars: Vec<char> = word.chars().collect();
        // A complete word is handled by the matcher; only an incomplete prefix
        // needs to be withheld.
        let max = word_chars.len().saturating_sub(1).min(chars.len());
        for len in (held + 1)..=max {
            let suffix = &chars[chars.len() - len..];
            if suffix
                .iter()
                .zip(word_chars.iter())
                .all(|(a, b)| a.to_lowercase().eq(b.to_lowercase()))
            {
                held = len;
            }
        }
    }

    if held == 0 {
        0
    } else {
        let start = text
            .char_indices()
            .nth(chars.len() - held)
            .map(|(offset, _)| offset)
            .unwrap_or(text.len());
        text.len() - start
    }
}

#[async_trait]
impl AgentHook for ContentFilterHook {
    /// Compatibility path for direct single-stream callers.
    fn on_stream_chunk(&self, chunk: &str) -> StreamAction {
        self.on_stream_chunk_scoped(StreamId::legacy(), chunk)
    }

    /// Compatibility path for direct single-stream callers.
    fn on_stream_start(&self) {
        self.on_stream_start_scoped(StreamId::legacy());
    }

    /// Compatibility path for direct single-stream callers.
    fn on_stream_end(&self) -> Option<String> {
        self.on_stream_end_scoped(StreamId::legacy())
    }

    fn on_stream_chunk_scoped(&self, stream: StreamId, chunk: &str) -> StreamAction {
        let mut pending = self
            .pending
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let held = pending.entry(stream).or_default();

        // Combine this stream's withheld tail with the new chunk, then split
        // into the part that can be decided now and the tail that must wait.
        let combined = if held.is_empty() {
            chunk.to_string()
        } else {
            format!("{}{}", held.as_str(), chunk)
        };
        let split = self.split_point(&combined);
        let (decided, withheld) = combined.split_at(split);
        *held = withheld.to_string();

        if decided.is_empty() {
            // Nothing decidable yet; the executor drops empty forwards.
            return StreamAction::Forward(String::new());
        }

        if !self.contains_sensitive(decided) {
            return StreamAction::Forward(decided.to_string());
        }

        if self.drop_token {
            StreamAction::Filter
        } else {
            StreamAction::Replace(self.replace_sensitive(decided))
        }
    }

    /// FA-142/FA-116: start (or reset) this stream's withheld-tail slot.
    fn on_stream_start_scoped(&self, stream: StreamId) {
        self.pending
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(stream, String::new());
    }

    /// FA-142/FA-116: flush this stream's withheld tail at end of stream.
    ///
    /// The tail is normally only a proper prefix of a sensitive word, which is
    /// safe to emit. Overlapping configured words can leave a complete shorter
    /// word inside that tail (for example `"ab"` is both a prefix of `"abcd"` and
    /// a configured word), so the tail is still passed through the same
    /// filter/replace decision as ordinary chunks. The stream's slot is removed
    /// afterwards so concurrent streams never share or retain it.
    fn on_stream_end_scoped(&self, stream: StreamId) -> Option<String> {
        let mut pending = self
            .pending
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let tail = pending.remove(&stream).unwrap_or_default();
        if tail.is_empty() {
            return None;
        }
        if self.contains_sensitive(&tail) {
            if self.drop_token {
                return None;
            }
            return Some(self.replace_sensitive(&tail));
        }
        Some(tail)
    }

    /// Release an abandoned stream's slot (consumer drop, cancellation, error).
    fn on_stream_abandoned_scoped(&self, stream: StreamId) {
        self.pending
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(&stream);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `İ` lowercases to two code points (i + combining dot); reusing byte offsets
    /// from that lowercase copy used to slice past the original and panic.
    #[test]
    fn unicode_lowercase_expansion_does_not_panic() {
        let hook = ContentFilterHook::new(vec!["bad".to_string()]);
        match hook.on_stream_chunk("İbad") {
            StreamAction::Replace(text) => assert_eq!(text, "İ[REDACTED]"),
            other => panic!("expected Replace, got {other:?}"),
        }
    }

    /// The placeholder is inserted literally even when it contains `$`.
    #[test]
    fn placeholder_is_not_a_regex_expansion() {
        let hook = ContentFilterHook::new(vec!["secret".to_string()]).with_placeholder("$X");
        match hook.on_stream_chunk("my SECRET value") {
            StreamAction::Replace(text) => assert_eq!(text, "my $X value"),
            other => panic!("expected Replace, got {other:?}"),
        }
    }

    /// FA-116: a sensitive word split between two chunks must still be redacted.
    #[test]
    fn sensitive_word_split_across_chunks_is_redacted() {
        let hook = ContentFilterHook::new(vec!["secret".to_string()]);

        // The first chunk is only a word prefix: withhold it.
        match hook.on_stream_chunk("sec") {
            StreamAction::Forward(text) => assert_eq!(text, "", "prefix must be withheld"),
            other => panic!("expected Forward of empty hold, got {other:?}"),
        }

        // The next chunk completes the word: the combined text is redacted.
        match hook.on_stream_chunk("ret") {
            StreamAction::Replace(text) => assert_eq!(text, "[REDACTED]"),
            other => panic!("expected Replace, got {other:?}"),
        }
    }

    /// FA-116: the withheld tail must merge with surrounding streaming text.
    #[test]
    fn split_word_inside_surrounding_text_is_redacted() {
        let hook = ContentFilterHook::new(vec!["secret".to_string()]);

        match hook.on_stream_chunk("my sec") {
            StreamAction::Forward(text) => assert_eq!(text, "my "),
            other => panic!("expected Forward(\"my \"), got {other:?}"),
        }
        match hook.on_stream_chunk("ret is out") {
            // "my " was already forwarded by the previous call.
            StreamAction::Replace(text) => assert_eq!(text, "[REDACTED] is out"),
            other => panic!("expected Replace, got {other:?}"),
        }
    }

    /// FA-116: ordinary text that cannot start a sensitive word is forwarded
    /// without withholding its tail (no output loss for unrelated text).
    #[test]
    fn ordinary_text_is_forwarded_immediately() {
        let hook = ContentFilterHook::new(vec!["secret".to_string()]);
        match hook.on_stream_chunk("hello world") {
            StreamAction::Forward(text) => assert_eq!(text, "hello world"),
            other => panic!("expected Forward, got {other:?}"),
        }
    }

    /// FA-116: `drop_token` also works when the word is split across chunks.
    #[test]
    fn drop_token_filters_word_split_across_chunks() {
        let hook = ContentFilterHook::new(vec!["secret".to_string()]).with_drop_token(true);

        assert!(matches!(
            hook.on_stream_chunk("sec"),
            StreamAction::Forward(ref text) if text.is_empty()
        ));
        assert!(matches!(hook.on_stream_chunk("ret"), StreamAction::Filter));
    }

    /// FA-116: the split logic must stay on UTF-8 boundaries for non-ASCII words.
    #[test]
    fn multibyte_word_split_across_chunks_is_redacted() {
        let hook = ContentFilterHook::new(vec!["机密".to_string()]);

        match hook.on_stream_chunk("机") {
            StreamAction::Forward(text) => assert_eq!(text, ""),
            other => panic!("expected Forward of empty hold, got {other:?}"),
        }
        match hook.on_stream_chunk("密") {
            StreamAction::Replace(text) => assert_eq!(text, "[REDACTED]"),
            other => panic!("expected Replace, got {other:?}"),
        }
    }

    /// A complete short word whose prefix could extend into a longer word must
    /// not leak its first character into the forwarded prefix.
    #[test]
    fn overlapping_word_prefix_is_not_leaked() {
        let hook = ContentFilterHook::new(vec!["abc".to_string(), "bcde".to_string()]);
        match hook.on_stream_chunk("xabcd") {
            StreamAction::Forward(text) => assert_eq!(text, "x"),
            other => panic!("expected Forward(\"x\"), got {other:?}"),
        }
    }

    /// FA-142: a withheld suffix is released at end of stream instead of being
    /// dropped, and is cleared so the next run cannot inherit it.
    #[test]
    fn end_of_stream_flushes_and_clears_withheld_suffix() {
        let hook = ContentFilterHook::new(vec!["secret".to_string()]);
        match hook.on_stream_chunk("my sec") {
            StreamAction::Forward(text) => assert_eq!(text, "my "),
            other => panic!("expected Forward(\"my \"), got {other:?}"),
        }
        // "sec" is only a prefix of "secret": legitimate text, released at end.
        assert_eq!(hook.on_stream_end().as_deref(), Some("sec"));
        // The buffer is empty now, so a following run starts clean.
        match hook.on_stream_chunk("ret") {
            StreamAction::Forward(text) => assert_eq!(text, "ret"),
            other => panic!("expected Forward(\"ret\"), got {other:?}"),
        }
        assert_eq!(hook.on_stream_end(), None);
    }

    /// FA-142: an explicit start-of-run reset discards a suffix left behind by a
    /// run that never reached its end path (for example, an errored stream).
    #[test]
    fn on_stream_start_clears_stale_pending() {
        let hook = ContentFilterHook::new(vec!["secret".to_string()]);
        assert!(matches!(
            hook.on_stream_chunk("sec"),
            StreamAction::Forward(ref text) if text.is_empty()
        ));
        hook.on_stream_start();
        // Without the reset, "sec" + "ret" would have been redacted.
        match hook.on_stream_chunk("ret") {
            StreamAction::Forward(text) => assert_eq!(text, "ret"),
            other => panic!("expected Forward(\"ret\"), got {other:?}"),
        }
        assert_eq!(hook.on_stream_end(), None);
    }

    /// FA-116: concurrent streams sharing one hook instance must not mix their
    /// withheld suffixes. Stream A's `sec` must not combine with stream B's
    /// `ret`, and A's own continuation must still be redacted.
    #[test]
    fn concurrent_streams_do_not_share_withheld_suffixes() {
        let hook = ContentFilterHook::new(vec!["secret".to_string()]);
        let a = StreamId::next();
        let b = StreamId::next();
        hook.on_stream_start_scoped(a);
        hook.on_stream_start_scoped(b);

        assert!(matches!(
            hook.on_stream_chunk_scoped(a, "sec"),
            StreamAction::Forward(ref text) if text.is_empty()
        ));
        // B never emitted "sec", so its "ret" is ordinary text.
        match hook.on_stream_chunk_scoped(b, "ret") {
            StreamAction::Forward(text) => assert_eq!(text, "ret"),
            other => panic!("expected Forward(\"ret\"), got {other:?}"),
        }
        // A's own continuation completes its secret and is redacted.
        match hook.on_stream_chunk_scoped(a, "ret") {
            StreamAction::Replace(text) => assert_eq!(text, "[REDACTED]"),
            other => panic!("expected Replace(\"[REDACTED]\"), got {other:?}"),
        }
        assert_eq!(hook.on_stream_end_scoped(a), None);
        assert_eq!(hook.on_stream_end_scoped(b), None);
    }

    /// FA-116: an abandoned stream (consumer drop/cancel/error) releases its
    /// withheld suffix instead of retaining it for another run.
    #[test]
    fn abandoned_stream_releases_its_slot() {
        let hook = ContentFilterHook::new(vec!["secret".to_string()]);
        let stream = StreamId::next();
        hook.on_stream_start_scoped(stream);
        assert!(matches!(
            hook.on_stream_chunk_scoped(stream, "sec"),
            StreamAction::Forward(ref text) if text.is_empty()
        ));
        hook.on_stream_abandoned_scoped(stream);
        // A retained slot would flush "sec" here.
        assert_eq!(hook.on_stream_end_scoped(stream), None);
    }

    /// FA-142: overlapping words can leave a complete shorter word inside the
    /// withheld tail; the end-of-stream flush must still redact it.
    #[test]
    fn end_of_stream_redacts_complete_word_inside_held_prefix() {
        let hook = ContentFilterHook::new(vec!["ab".to_string(), "abcd".to_string()]);
        match hook.on_stream_chunk("xab") {
            StreamAction::Forward(text) => assert_eq!(text, "x"),
            other => panic!("expected Forward(\"x\"), got {other:?}"),
        }
        // "ab" is both a configured word and a proper prefix of "abcd".
        assert_eq!(hook.on_stream_end().as_deref(), Some("[REDACTED]"));
    }
}
