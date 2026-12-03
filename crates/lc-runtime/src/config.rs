//! Runtime configuration: TOML file + environment overrides.

use std::env;

use serde::Deserialize;

/// Runtime configuration.
#[derive(Debug, Clone)]
pub struct RuntimeConfig {
    /// Bind address, e.g. `0.0.0.0:8080`.
    pub bind: String,
    /// Accepted Bearer tokens. Empty disables authentication.
    pub api_keys: Vec<String>,
    /// Model id advertised by `/v1/models`.
    pub model: String,
    /// Maximum messages retained per session.
    pub max_messages: usize,
    /// Maximum number of sessions retained in memory.
    pub max_sessions: usize,
    /// Prefix session ids with the API key's scope id, so different keys cannot
    /// read each other's history.
    pub session_scope_by_key: bool,
    /// Per-request timeout in seconds.
    pub request_timeout_secs: u64,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            // Safe default: loopback only, auth disabled for local development.
            bind: "127.0.0.1:8080".to_string(),
            api_keys: Vec::new(),
            model: "default".to_string(),
            max_messages: 200,
            max_sessions: 1024,
            session_scope_by_key: false,
            request_timeout_secs: 120,
        }
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct FileConfig {
    server: ServerSection,
    auth: AuthSection,
    sessions: SessionSection,
    model: ModelSection,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct ServerSection {
    bind: Option<String>,
    request_timeout_secs: Option<u64>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct AuthSection {
    api_keys: Option<Vec<String>>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct SessionSection {
    max_messages: Option<usize>,
    max_sessions: Option<usize>,
    scope_by_key: Option<bool>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct ModelSection {
    name: Option<String>,
}

impl RuntimeConfig {
    /// Loads configuration.
    ///
    /// Precedence: environment > file (`LC_RUNTIME_CONFIG`) > defaults.
    ///
    /// Environment variables:
    /// - `LC_RUNTIME_BIND`
    /// - `LC_RUNTIME_API_KEYS` (comma-separated)
    /// - `LC_RUNTIME_MODEL`
    /// - `LC_RUNTIME_MAX_MESSAGES`
    /// - `LC_RUNTIME_MAX_SESSIONS`
    /// - `LC_RUNTIME_SESSION_SCOPE_BY_KEY` (`true` / `false`)
    /// - `LC_RUNTIME_REQUEST_TIMEOUT_SECS`
    pub fn load() -> Result<Self, String> {
        let mut config = match env::var("LC_RUNTIME_CONFIG") {
            Ok(path) if !path.trim().is_empty() => Self::from_file(&path)?,
            _ => Self::default(),
        };

        if let Ok(bind) = env::var("LC_RUNTIME_BIND") {
            if !bind.trim().is_empty() {
                config.bind = bind;
            }
        }
        if let Ok(keys) = env::var("LC_RUNTIME_API_KEYS") {
            config.api_keys = keys
                .split(',')
                .map(str::trim)
                .filter(|key| !key.is_empty())
                .map(str::to_string)
                .collect();
        }
        if let Ok(model) = env::var("LC_RUNTIME_MODEL") {
            if !model.trim().is_empty() {
                config.model = model;
            }
        }
        if let Ok(value) = env::var("LC_RUNTIME_MAX_MESSAGES") {
            config.max_messages = value
                .parse()
                .map_err(|_| "LC_RUNTIME_MAX_MESSAGES must be an integer".to_string())?;
        }
        if let Ok(value) = env::var("LC_RUNTIME_MAX_SESSIONS") {
            config.max_sessions = value
                .parse()
                .map_err(|_| "LC_RUNTIME_MAX_SESSIONS must be an integer".to_string())?;
        }
        if let Ok(value) = env::var("LC_RUNTIME_SESSION_SCOPE_BY_KEY") {
            config.session_scope_by_key = value
                .parse()
                .map_err(|_| "LC_RUNTIME_SESSION_SCOPE_BY_KEY must be true or false".to_string())?;
        }
        if let Ok(value) = env::var("LC_RUNTIME_REQUEST_TIMEOUT_SECS") {
            config.request_timeout_secs = value
                .parse()
                .map_err(|_| "LC_RUNTIME_REQUEST_TIMEOUT_SECS must be an integer".to_string())?;
        }

        config.validate()?;
        Ok(config)
    }

    /// Loads a TOML file without environment overrides.
    pub fn from_file(path: impl AsRef<std::path::Path>) -> Result<Self, String> {
        let text = std::fs::read_to_string(path.as_ref())
            .map_err(|e| format!("cannot read {}: {e}", path.as_ref().display()))?;
        Self::from_toml(&text)
    }

    /// Parses a TOML document.
    pub fn from_toml(text: &str) -> Result<Self, String> {
        let file: FileConfig =
            toml::from_str(text).map_err(|e| format!("invalid runtime config: {e}"))?;
        let mut config = Self::default();
        if let Some(bind) = file.server.bind {
            config.bind = bind;
        }
        if let Some(timeout) = file.server.request_timeout_secs {
            config.request_timeout_secs = timeout;
        }
        if let Some(keys) = file.auth.api_keys {
            config.api_keys = keys;
        }
        if let Some(max) = file.sessions.max_messages {
            config.max_messages = max;
        }
        if let Some(max) = file.sessions.max_sessions {
            config.max_sessions = max;
        }
        if let Some(scope) = file.sessions.scope_by_key {
            config.session_scope_by_key = scope;
        }
        if let Some(name) = file.model.name {
            config.model = name;
        }
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<(), String> {
        if self.bind.trim().is_empty() {
            return Err("bind address must not be empty".to_string());
        }
        if self.max_messages < 2 {
            return Err("max_messages must be at least 2".to_string());
        }
        if self.max_sessions == 0 {
            return Err("max_sessions must be greater than zero".to_string());
        }

        // Refuse to expose an unauthenticated service on a routable interface.
        if self.api_keys.is_empty() && !bind_is_loopback(&self.bind) {
            return Err(format!(
                "refusing to bind {} without api_keys; set [auth].api_keys or                  LC_RUNTIME_API_KEYS, or bind a loopback address",
                self.bind
            ));
        }
        if self.request_timeout_secs == 0 {
            return Err("request_timeout_secs must be greater than zero".to_string());
        }
        if self.api_keys.iter().any(|key| key.trim().is_empty()) {
            return Err("api_keys must not contain empty entries".to_string());
        }
        Ok(())
    }
}

/// Whether `bind` points at a loopback interface.
fn bind_is_loopback(bind: &str) -> bool {
    let host = if let Some(rest) = bind.strip_prefix('[') {
        rest.split(']').next().unwrap_or("")
    } else {
        bind.rsplit_once(':').map(|(host, _)| host).unwrap_or(bind)
    };
    matches!(host, "localhost" | "::1")
        || host
            .parse::<std::net::IpAddr>()
            .map(|address| address.is_loopback())
            .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_sections_and_validates() {
        let config = RuntimeConfig::from_toml(
            r#"
            [server]
            bind = "0.0.0.0:9090"
            request_timeout_secs = 30

            [auth]
            api_keys = ["k1", "k2"]

            [sessions]
            max_messages = 20

            [model]
            name = "agent-default"
            "#,
        )
        .unwrap();
        assert_eq!(config.bind, "0.0.0.0:9090");
        assert_eq!(config.api_keys, vec!["k1", "k2"]);
        assert_eq!(config.max_messages, 20);
        assert_eq!(config.model, "agent-default");
        assert_eq!(config.request_timeout_secs, 30);
    }

    #[test]
    fn rejects_invalid_limits() {
        assert!(RuntimeConfig::from_toml("[sessions]\nmax_messages = 1").is_err());
        assert!(RuntimeConfig::from_toml("[server]\nrequest_timeout_secs = 0").is_err());
    }

    #[test]
    fn defaults_are_loopback_and_unauthenticated() {
        let config = RuntimeConfig::default();
        assert_eq!(config.bind, "127.0.0.1:8080");
        assert!(config.api_keys.is_empty());
    }

    #[test]
    fn refuses_a_public_bind_without_api_keys() {
        assert!(RuntimeConfig::from_toml(
            "[server]
bind = \"0.0.0.0:8080\""
        )
        .is_err());
        assert!(RuntimeConfig::from_toml(
            "[server]
bind = \"0.0.0.0:8080\"
[auth]
api_keys = [\"key\"]"
        )
        .is_ok());
        assert!(RuntimeConfig::from_toml(
            "[server]
bind = \"127.0.0.1:8080\""
        )
        .is_ok());
    }

    #[test]
    fn parses_the_session_cap() {
        let config = RuntimeConfig::from_toml(
            "[sessions]
max_sessions = 8",
        )
        .unwrap();
        assert_eq!(config.max_sessions, 8);
        assert!(RuntimeConfig::from_toml(
            "[sessions]
max_sessions = 0"
        )
        .is_err());
    }
}
