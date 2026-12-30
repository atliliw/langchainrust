//! Host-side validation of declared deployment prerequisites. The default
//! host uses no network, external tools, credentials, callbacks or model.
//! Check an optional deployment profile with --check-deployment. No profile
//! values are echoed. A check never enables external writes or sends a request.
pub fn preflight() -> Result<(), &'static str> {
    if !cfg!(feature = "managed") {
        return Err("storage.feature: enable the managed feature for durable SQLite storage");
    }
    if std::env::args_os().any(|arg| arg == "--check-deployment") {
        validate(|key| std::env::var(key).ok())?;
    }
    Ok(())
}

fn validate(get: impl Fn(&str) -> Option<String>) -> Result<(), &'static str> {
    if get("HOST_IDENTITY").as_deref() != Some("authenticated") {
        return Err("identity.source: configure authenticated principals and set HOST_IDENTITY=authenticated");
    }
    if get("HOST_MODEL_KEY").is_none_or(|v| v.trim().is_empty()) {
        return Err("model.credential: supply HOST_MODEL_KEY through the host secret store");
    }
    if !get("HOST_CAPABILITIES").is_some_and(|v| v.split(',').any(|name| name.trim() == "tasks")) {
        return Err(
            "service.capabilities: HOST_CAPABILITIES must include tasks from capability discovery",
        );
    }
    if !matches!(
        get("HOST_BUDGET_UNIT").as_deref(),
        Some("tokens" | "micros")
    ) {
        return Err("budget.unit: set HOST_BUDGET_UNIT to tokens or micros");
    }
    if get("HOST_CALLBACK_KEY").is_none_or(|v| v.trim().len() < 32) {
        return Err("callback.signing_key: provision HOST_CALLBACK_KEY with at least 32 bytes");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn errors_identify_missing_fields_and_do_not_echo_secrets() {
        let fields = [
            ("HOST_IDENTITY", "authenticated", "identity.source"),
            ("HOST_MODEL_KEY", "private-credential", "model.credential"),
            ("HOST_CAPABILITIES", "read,tasks", "service.capabilities"),
            ("HOST_BUDGET_UNIT", "micros", "budget.unit"),
            (
                "HOST_CALLBACK_KEY",
                "0123456789abcdef0123456789abcdef",
                "callback.signing_key",
            ),
        ];
        let config = |key: &str| fields.iter().find(|f| f.0 == key).map(|f| f.1.to_string());
        validate(config).unwrap();
        for (missing, _, prefix) in fields {
            let err = validate(|key| if key == missing { None } else { config(key) }).unwrap_err();
            assert!(err.starts_with(prefix));
            assert!(!err.contains("private-credential"));
        }
    }
}
