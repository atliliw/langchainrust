//! Provider authentication credential hook (0.37.0 F04).
//!
//! Hosts can attach a [`CredentialResolver`] to a provider config so the
//! provider HTTP auth layer resolves a short-lived credential at request time
//! instead of persisting a long-lived secret in configuration. Resolved
//! secrets are held in [`lc_core::SensitiveString`] and never enter prompts,
//! tool arguments, Debug output or persisted records.

use async_trait::async_trait;
use lc_core::SensitiveString;

/// Resolves a short-lived credential for a provider service at request time.
#[async_trait]
pub trait CredentialResolver: Send + Sync {
    /// Returns the credential for `service` (for example `"openai"` or
    /// `"anthropic"`). The returned secret is used only for this request.
    async fn resolve(&self, service: &str) -> Result<SensitiveString, String>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    struct CountingResolver {
        calls: AtomicUsize,
        secret: &'static str,
        fail: bool,
    }

    #[async_trait]
    impl CredentialResolver for CountingResolver {
        async fn resolve(&self, service: &str) -> Result<SensitiveString, String> {
            assert_eq!(service, "openai");
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.fail {
                return Err("resolver unavailable".to_string());
            }
            Ok(SensitiveString::new(self.secret))
        }
    }

    #[tokio::test]
    async fn resolver_is_called_and_secret_never_renders_in_debug() {
        let resolver = Arc::new(CountingResolver {
            calls: AtomicUsize::new(0),
            secret: "sk-short-lived-secret",
            fail: false,
        });
        let secret = resolver.resolve("openai").await.unwrap();
        assert_eq!(resolver.calls.load(Ordering::SeqCst), 1);
        assert!(!format!("{secret:?}").contains("short-lived"));
        assert!(!format!("{secret}").contains("short-lived"));
        let error = CountingResolver {
            calls: AtomicUsize::new(0),
            secret: "sk-short-lived-secret",
            fail: true,
        }
        .resolve("openai")
        .await
        .unwrap_err();
        assert_eq!(error, "resolver unavailable");
    }
}

#[cfg(test)]
mod provider_tests {
    use super::*;
    use crate::openai::{OpenAIChat, OpenAIConfig};
    use std::sync::Arc;

    struct Fixed(&'static str);

    #[async_trait]
    impl CredentialResolver for Fixed {
        async fn resolve(&self, _service: &str) -> Result<SensitiveString, String> {
            Ok(SensitiveString::new(self.0))
        }
    }

    struct Failing;

    #[async_trait]
    impl CredentialResolver for Failing {
        async fn resolve(&self, _service: &str) -> Result<SensitiveString, String> {
            Err("vault unavailable".to_string())
        }
    }

    #[tokio::test]
    async fn openai_resolves_short_lived_credential_at_request_time() {
        let config = OpenAIConfig::new("static-key")
            .with_credential_resolver(Arc::new(Fixed("resolved-openai-secret")));
        let chat = OpenAIChat::new(config);
        let options = chat.request_options().await.unwrap();
        let debug = format!("{options:?}");
        assert!(!debug.contains("resolved-openai-secret"), "got {debug}");
        assert!(!debug.contains("static-key"), "got {debug}");
        assert!(debug.contains("[REDACTED]"), "got {debug}");

        let failing = OpenAIChat::new(
            OpenAIConfig::new("static-key").with_credential_resolver(Arc::new(Failing)),
        );
        let error = failing.request_options().await.unwrap_err();
        assert!(error.to_string().contains("credential resolver"), "{error}");
        assert!(!error.to_string().contains("static-key"));
    }

    #[tokio::test]
    async fn resolver_error_does_not_leak_static_secret() {
        let failing = OpenAIChat::new(
            OpenAIConfig::new("static-key-secret").with_credential_resolver(Arc::new(Failing)),
        );
        let error = failing.request_options().await.unwrap_err();
        let rendered = format!("{error:?} {error}");
        assert!(!rendered.contains("static-key-secret"), "{rendered}");
    }

    #[tokio::test]
    async fn openai_compatible_resolver_only_config_authenticates_at_request_time() {
        let config = crate::openai_compatible::OpenAICompatibleConfig::new(
            "http://127.0.0.1:9",
            "local-model",
        )
        .with_credential_resolver(Arc::new(Fixed("compatible-secret")));
        let converted = config.into_openai_config();
        assert!(converted.send_auth, "resolver-only endpoint must send auth");
        let chat = OpenAIChat::new(converted);
        let options = chat.request_options().await.unwrap();
        let debug = format!("{options:?}");
        assert!(!debug.contains("compatible-secret"), "{debug}");
        assert!(debug.contains("[REDACTED]"), "{debug}");
    }
    #[tokio::test]
    async fn responses_azure_gemini_and_cohere_resolver_only_paths_work() {
        use crate::openai::responses::{ResponsesConfig, ResponsesModel};
        let responses = ResponsesModel::new(
            ResponsesConfig::new("").with_credential_resolver(Arc::new(Fixed("resp-secret"))),
        );
        let opts = responses.request_options().await.unwrap();
        let dbg = format!("{opts:?}");
        assert!(dbg.contains("[REDACTED]"), "{dbg}");
        assert!(!dbg.contains("resp-secret"));
        let failing = ResponsesModel::new(
            ResponsesConfig::new("").with_credential_resolver(Arc::new(Failing)),
        );
        let err = failing.request_options().await.unwrap_err().to_string();
        assert!(err.contains("credential resolver"), "{err}");

        let azure = crate::providers::AzureOpenAIChat::new(
            crate::providers::AzureOpenAIConfig::new(
                "https://example.openai.azure.com",
                "deployment",
                "",
            )
            .with_credential_resolver(Arc::new(Fixed("azure-secret"))),
        );
        let opts = azure.request_options().await.unwrap();
        let dbg = format!("{opts:?}");
        assert!(dbg.contains("[REDACTED]"), "{dbg}");
        assert!(!dbg.contains("azure-secret"));

        let gemini = crate::providers::GeminiChat::new(
            crate::providers::GeminiConfig::new("")
                .with_credential_resolver(Arc::new(Fixed("gemini-secret"))),
        );
        let opts = gemini.request_options().await.unwrap();
        let dbg = format!("{opts:?}");
        assert!(dbg.contains("[REDACTED]"), "{dbg}");
        assert!(!dbg.contains("gemini-secret"));
        let gemini_empty =
            crate::providers::GeminiChat::new(crate::providers::GeminiConfig::new(""));
        let err = gemini_empty
            .request_options()
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("cannot authenticate") || err.contains("GEMINI_API_KEY"),
            "{err}"
        );

        let cohere = crate::providers::CohereChat::new(
            crate::providers::CohereConfig::new("")
                .with_credential_resolver(Arc::new(Fixed("cohere-secret"))),
        );
        let opts = cohere.request_options().await.unwrap();
        let dbg = format!("{opts:?}");
        assert!(dbg.contains("[REDACTED]"), "{dbg}");
        assert!(!dbg.contains("cohere-secret"));
    }
}
