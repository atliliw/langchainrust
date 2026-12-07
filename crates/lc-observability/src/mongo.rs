// lc-observability/src/mongo.rs
//! MongoDB sink (feature `mongodb`).

use lc_core::observability::{MetricsSink, ObsError, ObsEvent};
use mongodb::bson::Document;
use mongodb::options::IndexOptions;
use mongodb::IndexModel;
use std::time::Duration;

/// Inserts each event as one document into the given collection. Records keep the
/// serde tag (`"kind"`), so a single collection can hold token-usage and agent
/// metrics side by side.
///
/// # TTL / index support (T2)
///
/// Unbounded growth was the default: nothing pruned a caller-named collection and
/// no index aided the `trace_id` join. [`MongoSink::with_expire_after_seconds`]
/// enables a TTL: every insert is stamped with a BSON `_recorded_at` date and
/// [`MongoSink::ensure_indexes`] adds a matching TTL index plus a sparse `trace_id`
/// index (join key across a run's cost/agent/error events). `ensure_indexes` is
/// idempotent and caller-invoked so it never blocks the first insert.
#[derive(Clone)]
pub struct MongoSink {
    collection: mongodb::Collection<Document>,
    /// Optional expiry (in seconds) for the TTL index on `_recorded_at`.
    ttl_seconds: Option<i64>,
}

impl MongoSink {
    /// Builds a sink from a MongoDB connection string.
    pub async fn new(uri: &str, database: &str, collection: &str) -> Result<Self, ObsError> {
        let client = mongodb::Client::with_uri_str(uri).await.map_err(|e| {
            // FA-154: the parse/init error is often logged verbatim; never
            // interpolate the URI userinfo or credential-bearing query values.
            let redacted = redact_mongo_uri(uri);
            // The driver's own message may echo the original URI, so scrub it
            // there too (skipped for an empty input, where `replace` would
            // otherwise insert the replacement between every character).
            let driver_error = if uri.is_empty() {
                e.to_string()
            } else {
                e.to_string().replace(uri, &redacted)
            };
            ObsError::Transport(format!("mongo: connect {redacted}: {driver_error}"))
        })?;
        Ok(Self::with_client(&client, database, collection))
    }

    /// Builds a sink from an existing client (shares its connection pool).
    pub fn with_client(client: &mongodb::Client, database: &str, collection: &str) -> Self {
        Self {
            collection: client.database(database).collection::<Document>(collection),
            ttl_seconds: None,
        }
    }

    /// Enables a TTL on this collection: every insert is stamped `_recorded_at`
    /// with the current UTC time and, once [`MongoSink::ensure_indexes`] runs, a
    /// TTL index expires documents older than `expire_after_seconds`. Clamps to
    /// a positive value — a non-positive expiry would be a no-op/error for MongoDB.
    pub fn with_expire_after_seconds(mut self, expire_after_seconds: i64) -> Self {
        self.ttl_seconds = Some(clamp_ttl_seconds(expire_after_seconds));
        self
    }

    /// Applies the backing indexes idempotently:
    ///
    /// - a **sparse** index on `trace_id` (the run-join key shared by the cost,
    ///   agent-metrics, and error docs — `None`-trace records are skipped),
    /// - a **TTL** index on `_recorded_at` when [`MongoSink::with_expire_after_seconds`]
    ///   was configured.
    ///
    /// Call it once after constructing the sink (it is a no-op for a bare sink
    /// with no TTL configured, since the sparse trace index still helps queries).
    pub async fn ensure_indexes(&self) -> Result<(), ObsError> {
        let mut models = vec![IndexModel::builder()
            .keys(mongodb::bson::doc! { "trace_id": 1 })
            .options(
                IndexOptions::builder()
                    .name("idx_trace_id".to_string())
                    .sparse(true)
                    .build(),
            )
            .build()];
        if let Some(secs) = self.ttl_seconds {
            models.push(
                IndexModel::builder()
                    .keys(mongodb::bson::doc! { "_recorded_at": 1 })
                    .options(
                        IndexOptions::builder()
                            .name("ttl_recorded_at".to_string())
                            .expire_after(Some(Duration::from_secs(secs as u64)))
                            .build(),
                    )
                    .build(),
            );
        }
        self.collection
            .create_indexes(models, None)
            .await
            .map_err(|e| ObsError::Transport(format!("mongo: create_indexes: {e}")))?;
        Ok(())
    }
}

/// Clamps a TTL expiry to a positive number of seconds (MongoDB rejects a
/// non-positive TTL; 0/negative is treated as a 1-second floor).
fn clamp_ttl_seconds(seconds: i64) -> i64 {
    seconds.max(1)
}

/// Query parameters whose values are credentials and must not appear in logs.
const SENSITIVE_QUERY_KEYS: &[&str] = &[
    "password",
    "proxyPassword",
    "tlsCertificateKeyFilePassword",
    "authMechanismProperties",
    "awsSessionToken",
    "keyFilePath",
];

/// Redacts credentials from a MongoDB connection string for diagnostics.
///
/// Replaces the whole `user[:password]` userinfo with `<redacted>` and the value
/// of every credential-bearing query parameter (see [`SENSITIVE_QUERY_KEYS`])
/// with `<redacted>`. Scheme, hosts, database, and non-sensitive options stay
/// readable so the message is still useful.
fn redact_mongo_uri(uri: &str) -> String {
    let Some((scheme, rest)) = uri.split_once("://") else {
        return redact_sensitive_query(uri);
    };
    // Authority ends at the first path/query/fragment delimiter.
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    let tail = &rest[authority_end..];
    let redacted_authority = match authority.rfind('@') {
        Some(at) => format!("<redacted>@{}", &authority[at + 1..]),
        None => authority.to_string(),
    };
    format!(
        "{scheme}://{redacted_authority}{}",
        redact_sensitive_query(tail)
    )
}

/// Redacts the values of sensitive query parameters, preserving their names and
/// every non-sensitive parameter. Also handles a `#fragment` suffix.
fn redact_sensitive_query(tail: &str) -> String {
    let Some(query_start) = tail.find('?') else {
        return tail.to_string();
    };
    let (prefix, after_question) = tail.split_at(query_start + 1);
    let (query, fragment) = match after_question.find('#') {
        Some(position) => (&after_question[..position], &after_question[position..]),
        None => (after_question, ""),
    };
    let redacted: Vec<String> = query
        .split('&')
        .map(|pair| match pair.split_once('=') {
            Some((key, _value))
                if SENSITIVE_QUERY_KEYS
                    .iter()
                    .any(|sensitive| sensitive.eq_ignore_ascii_case(key)) =>
            {
                format!("{key}=<redacted>")
            }
            _ => pair.to_string(),
        })
        .collect();
    format!("{prefix}{}{fragment}", redacted.join("&"))
}

#[async_trait::async_trait]
impl MetricsSink for MongoSink {
    async fn export(&self, event: &ObsEvent) -> Result<(), ObsError> {
        let mut doc =
            mongodb::bson::to_document(event).map_err(|e| ObsError::Encode(e.to_string()))?;
        if self.ttl_seconds.is_some() {
            doc.insert("_recorded_at", mongodb::bson::DateTime::now());
        }
        self.collection
            .insert_one(doc, None)
            .await
            .map_err(|e| ObsError::Transport(format!("mongo: insert: {e}")))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lc_core::language_models::TokenUsage;
    use lc_core::observability::TokenUsageEvent;

    #[test]
    fn ttl_seconds_are_clamped_to_positive() {
        assert_eq!(clamp_ttl_seconds(0), 1);
        assert_eq!(clamp_ttl_seconds(-5), 1);
        assert_eq!(clamp_ttl_seconds(3600), 3600);
    }

    /// FA-154: diagnostics must not carry the URI userinfo or credential query
    /// values, while hosts and benign options stay readable.
    #[test]
    fn redacts_mongo_uri_credentials() {
        let uri = "mongodb://alice:s3cret@db.example.com:27017,db2.example.com:27017/app\
                   ?authSource=admin&replicaSet=rs0&tlsCertificateKeyFilePassword=keypass\
                   &proxyPassword=proxysecret#frag";
        let redacted = redact_mongo_uri(uri);

        assert!(!redacted.contains("alice"), "userinfo leaked: {redacted}");
        assert!(!redacted.contains("s3cret"), "password leaked: {redacted}");
        assert!(
            !redacted.contains("keypass"),
            "query secret leaked: {redacted}"
        );
        assert!(
            !redacted.contains("proxysecret"),
            "query secret leaked: {redacted}"
        );
        assert!(redacted.starts_with("mongodb://<redacted>@db.example.com:27017"));
        assert!(redacted.contains("authSource=admin"));
        assert!(redacted.contains("replicaSet=rs0"));
        assert!(redacted.contains("tlsCertificateKeyFilePassword=<redacted>"));
        assert!(redacted.contains("proxyPassword=<redacted>"));
        assert!(redacted.ends_with("#frag"));
    }

    /// A credential-free URI is left intact; sensitive query values on a plain
    /// URI are still redacted.
    #[test]
    fn redaction_preserves_non_secret_uris() {
        let plain = "mongodb://db.example.com:27017/app?replicaSet=rs0";
        assert_eq!(redact_mongo_uri(plain), plain);

        let with_password = "mongodb://db.example.com/app?password=topsecret&appName=lc";
        assert_eq!(
            redact_mongo_uri(with_password),
            "mongodb://db.example.com/app?password=<redacted>&appName=lc"
        );
    }

    #[tokio::test]
    #[ignore = "requires a running MongoDB (set MONGODB_URI)"]
    async fn mongo_inserts_document() {
        let uri =
            std::env::var("MONGODB_URI").unwrap_or_else(|_| "mongodb://localhost:27017".into());
        let sink = MongoSink::new(&uri, "lc_obs_test", "events").await.unwrap();
        sink.export(&ObsEvent::TokenUsage(TokenUsageEvent {
            usage: TokenUsage {
                prompt_tokens: 1,
                completion_tokens: 1,
                total_tokens: 2,
                ..TokenUsage::default()
            },
            trace_id: None,
            provider: None,
            model: None,
        }))
        .await
        .unwrap();
    }

    #[tokio::test]
    #[ignore = "requires a running MongoDB (set MONGODB_URI)"]
    async fn mongo_ttl_sink_stamps_and_indexes() {
        let uri =
            std::env::var("MONGODB_URI").unwrap_or_else(|_| "mongodb://localhost:27017".into());
        let sink = MongoSink::new(&uri, "lc_obs_test", "events_ttl")
            .await
            .unwrap()
            .with_expire_after_seconds(3600);
        sink.ensure_indexes().await.unwrap();
        sink.export(&ObsEvent::TokenUsage(TokenUsageEvent {
            usage: TokenUsage {
                prompt_tokens: 1,
                completion_tokens: 1,
                total_tokens: 2,
                ..TokenUsage::default()
            },
            trace_id: None,
            provider: None,
            model: None,
        }))
        .await
        .unwrap();
    }
}
