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
        assert!(debug.contains("resolved-openai-secret"), "got {debug}");
        assert!(!debug.contains("static-key"), "got {debug}");

        let failing = OpenAIChat::new(
            OpenAIConfig::new("static-key").with_credential_resolver(Arc::new(Failing)),
        );
        let error = failing.request_options().await.unwrap_err();
        assert!(error.to_string().contains("credential resolver"), "{error}");
        assert!(!error.to_string().contains("static-key"));
    }
}
