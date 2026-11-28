//! Tiktoken counter (OpenAI tokenizer)

use tiktoken_rs::CoreBPE;

use lc_schema::Message;

use super::counter::TokenCounter;
use super::TokenCounterError;

/// Which BPE vocabulary a [`TiktokenCounter`] encodes with.
///
/// OpenAI uses `cl100k_base` for GPT-3.5/GPT-4 and `o200k_base` for GPT-4o,
/// the GPT-5 family and the o-series reasoning models. The vocabularies
/// differ, so counting GPT-4o text with `cl100k_base` over- or under-estimates
/// the prompt size and misleads routing / context-window truncation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TiktokenEncoding {
    /// `cl100k_base` — GPT-3.5 / GPT-4 and most non-OpenAI models.
    Cl100kBase,
    /// `o200k_base` — GPT-4o / GPT-5 / o-series.
    O200kBase,
}

/// Chooses the encoder vocabulary for an OpenAI model id.
///
/// `gpt-4o*` (including `gpt-4o-mini`), `gpt-5*`, and the `o1`/`o3`/`o4`
/// reasoning families use `o200k_base`; everything else keeps the
/// `cl100k_base` default. Matching is case-insensitive and prefix-based so
/// deployment suffixes (`gpt-4o-2024-08-06`, `o3-mini`) are covered.
pub fn encoding_for_model(model: &str) -> TiktokenEncoding {
    let model = model.trim().to_ascii_lowercase();
    let o200k = model.contains("gpt-4o")
        || model.starts_with("gpt-4.1")
        || model.starts_with("gpt-5")
        || model.starts_with("o1")
        || model.starts_with("o3")
        || model.starts_with("o4");
    if o200k {
        TiktokenEncoding::O200kBase
    } else {
        TiktokenEncoding::Cl100kBase
    }
}

/// Tiktoken counter.
///
/// Defaults to `cl100k_base` (GPT-3.5 / 4). Use [`TiktokenCounter::for_model`]
/// to pick the vocabulary that matches the model actually being called, or
/// [`TiktokenCounter::with_encoding`] to force one explicitly.
pub struct TiktokenCounter {
    encoder: CoreBPE,
    encoding: TiktokenEncoding,
}

impl TiktokenCounter {
    /// Creates a Tiktoken counter with the default `cl100k_base` encoder.
    pub fn new() -> Result<Self, TokenCounterError> {
        Self::with_encoding(TiktokenEncoding::Cl100kBase)
    }

    /// Creates a counter whose vocabulary matches `model`.
    ///
    /// `gpt-4o` / `gpt-5` / o-series models get `o200k_base`; all others get
    /// `cl100k_base`.
    pub fn for_model(model: &str) -> Result<Self, TokenCounterError> {
        Self::with_encoding(encoding_for_model(model))
    }

    /// Creates a counter with an explicitly chosen vocabulary (constructor
    /// override for callers that know better than model-name matching).
    pub fn with_encoding(encoding: TiktokenEncoding) -> Result<Self, TokenCounterError> {
        let encoder = match encoding {
            TiktokenEncoding::Cl100kBase => tiktoken_rs::cl100k_base(),
            TiktokenEncoding::O200kBase => tiktoken_rs::o200k_base(),
        }
        .map_err(|e| TokenCounterError::EncoderLoad(e.to_string()))?;
        Ok(Self { encoder, encoding })
    }

    /// The vocabulary this counter encodes with.
    pub fn encoding(&self) -> TiktokenEncoding {
        self.encoding
    }
}

// H35: Removed Default impl that could panic.
// Use `TiktokenCounter::new()` instead of `TiktokenCounter::default()`.

impl TokenCounter for TiktokenCounter {
    fn count_tokens(&self, text: &str) -> u32 {
        self.encoder.encode_with_special_tokens(text).len() as u32
    }

    fn count_messages(&self, messages: &[Message]) -> u32 {
        let mut total = 0u32;
        for msg in messages {
            total += 4; // OpenAI message-format overhead
            total += self.count_tokens(&msg.content);
            if let Some(name) = &msg.name {
                total += self.count_tokens(name);
            }
            // images count roughly as 1000 tokens each
            for _ in &msg.images {
                total += 1000;
            }
        }
        total += 2; // conversation boundary marker
        total
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_count_tokens_nonempty() {
        let counter = TiktokenCounter::new().unwrap();
        let n = counter.count_tokens("Hello, world!");
        assert!(n > 0);
    }

    #[test]
    fn test_count_tokens_empty() {
        let counter = TiktokenCounter::new().unwrap();
        assert_eq!(counter.count_tokens(""), 0);
    }

    #[test]
    fn test_count_messages_includes_overhead() {
        let counter = TiktokenCounter::new().unwrap();
        let msgs = vec![Message::system("You are helpful."), Message::human("Hi")];
        let n = counter.count_messages(&msgs);
        // at least 2*4 overhead + 2 boundary + per-message tokens
        assert!(n >= 10);
    }

    #[test]
    fn test_count_messages_with_image() {
        let counter = TiktokenCounter::new().unwrap();
        let msg = Message::human_with_image("看图", "https://example.com/x.png");
        let n = counter.count_messages(&[msg]);
        assert!(n >= 1000); // image = 1000 tokens
    }

    #[test]
    fn test_longer_text_more_tokens() {
        let counter = TiktokenCounter::new().unwrap();
        let short = counter.count_tokens("hi");
        let long = counter.count_tokens("This is a much longer sentence with many words.");
        assert!(long > short);
    }

    #[test]
    fn test_encoding_for_model_selects_o200k() {
        for model in [
            "gpt-4o",
            "gpt-4o-mini",
            "gpt-4o-2024-08-06",
            "gpt-5",
            "gpt-5-mini",
            "o1",
            "o1-mini",
            "o3-mini",
            "o4-mini",
            "GPT-4O",
        ] {
            assert_eq!(
                encoding_for_model(model),
                TiktokenEncoding::O200kBase,
                "{model} must use o200k_base"
            );
        }
    }

    #[test]
    fn test_encoding_for_model_keeps_cl100k() {
        for model in [
            "gpt-4",
            "gpt-4-turbo",
            "gpt-3.5-turbo",
            "text-embedding-3-small",
            "",
        ] {
            assert_eq!(
                encoding_for_model(model),
                TiktokenEncoding::Cl100kBase,
                "{model} must use cl100k_base"
            );
        }
    }

    #[test]
    fn test_for_model_matches_explicit_override() {
        let by_model = TiktokenCounter::for_model("gpt-4o").unwrap();
        assert_eq!(by_model.encoding(), TiktokenEncoding::O200kBase);
        let forced = TiktokenCounter::with_encoding(TiktokenEncoding::O200kBase).unwrap();
        assert_eq!(
            by_model.count_tokens("Hello, world!"),
            forced.count_tokens("Hello, world!")
        );
    }

    #[test]
    fn test_default_constructor_is_cl100k() {
        let counter = TiktokenCounter::new().unwrap();
        assert_eq!(counter.encoding(), TiktokenEncoding::Cl100kBase);
    }
}
