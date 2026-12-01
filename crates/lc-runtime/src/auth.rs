//! Constant-time Bearer authentication.

use axum::extract::Request;
use axum::http::StatusCode;
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use std::sync::Arc;

use lc_core::crypto::constant_time_eq;

/// Returns true when `headers` carries a Bearer token accepted by `keys`.
///
/// Every configured key is compared with [`constant_time_eq`]; the comparison
/// never short-circuits on a matching prefix. An empty key list disables auth.
pub fn authorized(headers: &axum::http::HeaderMap, keys: &[String]) -> bool {
    if keys.is_empty() {
        return true;
    }
    let Some(value) = headers.get("authorization").and_then(|v| v.to_str().ok()) else {
        return false;
    };
    let Some(token) = value.strip_prefix("Bearer ") else {
        return false;
    };
    // Fold all comparisons so the loop does not reveal which key matched.
    let mut accepted = false;
    for key in keys {
        accepted |= constant_time_eq(token, key);
    }
    accepted
}

/// Axum middleware enforcing Bearer auth when keys are configured.
pub async fn bearer_auth(
    axum::extract::State(keys): axum::extract::State<Arc<Vec<String>>>,
    request: Request,
    next: Next,
) -> Response {
    if authorized(request.headers(), &keys) {
        next.run(request).await
    } else {
        (
            StatusCode::UNAUTHORIZED,
            axum::Json(serde_json::json!({
                "error": {
                    "message": "missing or invalid bearer token",
                    "type": "authentication_error",
                    "code": "invalid_api_key"
                }
            })),
        )
            .into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::{HeaderMap, HeaderValue};

    fn headers(value: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert("authorization", HeaderValue::from_str(value).unwrap());
        headers
    }

    #[test]
    fn accepts_matching_bearer_token() {
        let keys = vec!["secret-a".to_string(), "secret-b".to_string()];
        assert!(authorized(&headers("Bearer secret-a"), &keys));
        assert!(authorized(&headers("Bearer secret-b"), &keys));
    }

    #[test]
    fn rejects_missing_wrong_and_malformed_tokens() {
        let keys = vec!["secret".to_string()];
        assert!(!authorized(&HeaderMap::new(), &keys));
        assert!(!authorized(&headers("Bearer nope"), &keys));
        assert!(!authorized(&headers("secret"), &keys));
        assert!(!authorized(&headers("Bearer secret-extra"), &keys));
    }

    #[test]
    fn empty_key_list_disables_auth() {
        assert!(authorized(&HeaderMap::new(), &[]));
    }
}
