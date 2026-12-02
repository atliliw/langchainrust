# A2A Protocol

> **Cargo feature (v0.31+):** opt-in. Enable it with
> `langchainrust = { version = "0.33", features = ["a2a"] }`
> (the `a2a` feature implies `chains`).

The [A2A](https://github.com/google/A2A) (Agent-to-Agent) protocol is Google's open standard for agent interoperability — letting agents built by different teams and vendors discover and call each other. LangChainRust provides both a server and client implementation over JSON-RPC 2.0.

Layering: **A2A handles "Agent ↔ Agent" communication; MCP handles "Agent ↔ tools / data sources."** They compose: MCP supplies tools, agents collaborate over A2A.

## Feature Overview

| Feature | Type | Description |
|---------|------|-------------|
| `A2AServer` | Server | Expose your agent as an A2A service (handler functions, pluggable into any HTTP framework) |
| `A2AClient` | Client | Discover and call remote agents (`send_task` / `get_task` / `cancel_task`) |
| `AgentCard` | Protocol | Agent self-description card; v1.0.1 `supportedInterfaces[]` |
| `AgentInterface` / `A2ATransport` | Protocol | Per-interface `(protocolVersion, transport, url)` + optional tenant tag |
| `negotiate` / `is_v101` | Protocol | Client/server transport + version negotiation |
| `sign_agent_card` / `verify_card_signature` | Security | Card signing (RFC 8785-lite canonicalization, HMAC) stored in `card.signature` |
| `sign_card_jws` / `verify_card_jws` | Security | Compact JWS HS256 card signing (header-friendly) |
| `AgentRegistry` / `RegistryClient` | Discovery | Registry-based multi-agent discovery |
| `FederationGateway` | Gateway | Cross-org federation with call policies and data contracts |
| `ResilientA2AClient` | Client | Retries / timeouts / circuit breaking wrapper |
| `SkillRouter` / `SkillMapRouter` | Client | Route tasks to agents by skill |

## Agent Card (v1.0.1)

A v1.0.1 card declares multiple interfaces instead of a single protocol binding:

```rust
use langchainrust::a2a::protocol::{AgentCard, AgentInterface, A2ATransport, A2A_VERSION_V101};

let card = AgentCard::new("agent-a", "A helpful agent", "https://a.example")
    .with_supported_interface(AgentInterface::new(
        A2A_VERSION_V101,           // "1.0.1", a separate protocolVersion per interface
        A2ATransport::HttpJson,     // JsonRpc | HttpJson | Grpc
        "https://a.example/a2a",
    ))
    .with_supported_interface(
        AgentInterface::new("1.0.1", A2ATransport::JsonRpc, "https://a.example/a2a/jsonrpc")
            .with_tenant("acme"),   // enterprise multi-tenancy (optional)
    );

assert!(card.is_v101());
```

The old v0.3 fields are kept for reader compatibility; new cards should fill `supportedInterfaces` and treat the old fields as fallback.

### Negotiation

The client picks a mutually supported interface given the transport it wants and the versions it speaks; a miss is a clear error:

```rust
let picked = card.negotiate(A2ATransport::HttpJson, &["1.0.1", "1.0"])?;
```

## Card Signing

The Agent Card drives discovery — a tampered card (swapped endpoint, downgraded protocol) is a supply-chain attack. Signing canonicalizes the card JSON (RFC 8785-lite: recursive key ordering) and applies HMAC-SHA256.

```rust
use langchainrust::a2a::client::{sign_agent_card, verify_card_signature, sign_card_jws, verify_card_jws};
use langchainrust::a2a::protocol::AgentCard;

let secret = b"shared-secret-between-registrar-and-clients";

// In-place signing, hex-encoded into card.signature
let mut card = AgentCard::new("agent-a", "A helpful agent", "https://a.example");
sign_agent_card(&mut card, secret)?;

// Verify — tampering with any field fails
verify_card_signature(&card, secret)?;

// Compact JWS token (header-friendly)
let jws = sign_card_jws(&card, secret)?;
verify_card_jws(&card, &jws, secret)?;
```

Boundaries: HS256 symmetric only (ES256 planned 0.22.1); canonicalization is RFC 8785-lite, not full JCS; expiry rides the card's `expiresAt` field.

## A2A Server (Expose Your Agent)

`A2AServer` provides handler functions you plug into any HTTP framework (axum, actix, warp) — it does NOT start its own listener.

```rust
use langchainrust::a2a::A2AServer;
use langchainrust::LLMChain;
use std::sync::Arc;

let chain = Arc::new(LLMChain::new(llm, "You are a helpful assistant"));
let server = A2AServer::new(chain)
    .with_card(card);

// In your HTTP handlers:
// GET  /.well-known/agent-card.json → server.get_agent_card()
// POST /                       → server.handle_a2a_request(body).await
```

Endpoints: `GET /.well-known/agent-card.json` (discovery) and `POST /` (JSON-RPC requests). Tasks from `tasks/send` are stored in an in-memory `RwLock<HashMap>` by default. For durable, multi-process deployments use the built-in `FileTaskStore` (see below) or a database-backed `TaskStore`.

### Task Store: `FileTaskStore` (multi-process safe)

`FileTaskStore` persists one JSON snapshot per task (atomic `tmp` + `rename`) under a root directory. It is **safe for multiple processes** sharing the same directory:

- **Locking granularity:** one advisory lock file per task id, `<root>/.locks/<hex(task_id)>.lock` (`flock` on Unix, `LockFileEx` on Windows, via `fs4`). Unrelated tasks never contend.
- **Atomic CAS:** `upsert`, `upsert_claimed`, `compare_and_update` and `delete` hold that exclusive lock across the whole read-modify-write window. Two processes racing `compare_and_update` on the same task therefore see serialized snapshots — exactly one status transition wins and no update is lost. `upsert_claimed`'s ownership check is atomic in the same way.
- **Lock-free reads:** `get`/`list` do not lock; the final write is a rename, so a reader observes either the old snapshot or the new one.
- **Bounded waits:** a contended lock is retried with a 10-second deadline and then returns `StoreError::Unavailable` instead of hanging. The blocking lock/IO runs on `spawn_blocking`, so the async runtime is never stalled.
- Lock files are retained after `delete` (removing a waited-on lock file would break mutual exclusion); they are empty and ignored by `list`.

```rust
use langchainrust::a2a::store::FileTaskStore;
use std::sync::Arc;

let store = Arc::new(FileTaskStore::new("/var/lib/my-agent/tasks"));
let server = A2AServer::new(chain).with_store(store);
```

Remaining limits: advisory locks require every writer to cooperate (same store type) and a filesystem with working record locks (NFS behavior depends on mount options); readers see snapshots, not a transactionally consistent view across a concurrent `list`.

## Serving an AgentExecutor

`A2AServer` takes a `BaseChain`. Wrap an existing agent executor with
`AgentExecutorChain`:

```rust
use std::sync::Arc;
use langchainrust::a2a::AgentExecutorChain;

let chain = Arc::new(AgentExecutorChain::new(Arc::new(executor)));
let server = langchainrust::a2a::A2AServer::new(chain);
```

The adapter forwards `invoke` to `AgentExecutor::invoke`, so the executor's
tools, budget, approvals, and tracing all apply to A2A calls.

### `ServeConfig`

```rust
use langchainrust::a2a::ServeConfig;

let config = ServeConfig {
    bind: "0.0.0.0".into(),
    port: 3000,
    auth_token: Some("secret".into()),
    cors_origins: vec!["https://app.example".into()],
    ..ServeConfig::default()
};

server.serve_with(config).await?;
```

Security defaults (B7):

- `bind` defaults to `127.0.0.1`; a non-loopback bind **requires** an
  `auth_token` (or `insecure_public = true`, which is explicitly reckless).
- Cross-origin requests are denied unless the exact origin is listed in
  `cors_origins`; loopback development origins are always allowed.
- `ServeConfig::for_port(port)` is the loopback convenience constructor.
- TLS is not built in — terminate it at a proxy.

## A2A Client (Call Remote Agent)

```rust
use langchainrust::a2a::{A2AClient, A2AMessage};

let client = A2AClient::new("http://remote-agent:8080".to_string()).unwrap();

// Discover
let card = client.get_agent_card().await?;

// Dispatch / poll / cancel
let task = client.send_task(A2AMessage::user("hello")).await?;
let task = client.get_task(&task.id).await?;
let task = client.cancel_task(&task.id).await?;
```

## Protocol Flow

| Step | Operation | Role |
|---|---|---|
| 1. Discover | `get_agent_card` fetches the remote Agent Card | Client |
| 2. Dispatch | `send_task` submits a task (`A2AMessage`) | Client → Server |
| 3. Progress | `get_task` queries status and result by task ID | Client |
| 4. Cancel | `cancel_task` cancels an unfinished task | Client |

## Status Matrix

| Capability | Status |
|---|---|
| `tasks/send`, `tasks/get`, `tasks/cancel` | Implemented |
| Official `message/send`, `message/stream`, `task/get`, `task/cancel` | Implemented |
| `tasks/resubscribe` (re-attach to a running task) | Implemented |
| Agent Card discovery | Implemented |
| v1.0.1 `supportedInterfaces` + negotiation | Implemented (0.22.0) |
| Card signing JWS HS256 | Implemented (0.22.0) |
| API key / Static Bearer auth | Implemented |
| Push notifications (`tasks/pushNotificationConfig/*`) | Implemented (config; delivery is caller-driven) |
| Discovery registry / skill search | Implemented |
| Federation gateway + data contracts | Implemented |
| Skill routing / tiered delegation | Implemented |
| Resilient client (retry, reconnect, fallback) | Implemented |
| Rate limiting | Implemented |
| Trust registry / sandbox policy | Implemented |
| gRPC binding | Not implemented |
| OAuth / OIDC for A2A | Not implemented |
| Built-in TLS | Not implemented (terminate at a proxy) |

A deployment walkthrough lives at `docs/internal/deployment/a2a-http-server-deployment.md`; the runnable example is `crates/lc/examples/a2a_http_server.rs`.

## Discovery and Skill Search

`AgentRegistry` is an in-process catalog of known peers; `RegistryClient` talks
to a remote catalog.

```rust
use langchainrust::a2a::discovery::{AgentRegistry, RegistryClient};

let registry = AgentRegistry::new();
registry.register(card)?;                       // or upsert to replace
let peers = registry.search_skill("billing");
let eu_peers = registry.filter_data_class("eu-only");

let client = RegistryClient::new("https://registry.example")?;
let catalog = client.fetch_catalog().await?;
let matches = client.search_skill("summarize").await?;
```

Use the registry for local fan-out; use `RegistryClient` when peers are
published by an external service.

## Skill Routing and Tiered Delegation

Route a skill id to a local chain:

```rust
use std::sync::Arc;
use langchainrust::a2a::router::SkillMapRouter;

let router = SkillMapRouter::new()
    .with_skill("summarize", summarize_chain)
    .with_skill("translate", translate_chain);
```

`SkillAffinityRouter` matches a requested skill against advertised skills with a
minimum score and an optional fallback. For multi-agent fleets,
`HierarchyPolicy` and `DelegationGuard` bound who may delegate to whom and how
many hops a request may take.

```rust
use langchainrust::a2a::scale::{DelegationGuard, HierarchyPolicy};

let hierarchy = HierarchyPolicy::new()
    .with_orchestrator("https://orchestrator.example")
    .with_worker("https://worker.example");

let guard = DelegationGuard::new(3);   // max hops
```

## Federation Gateway

The gateway sits between your organization and peers, enforcing call policy and
data contracts.

```rust
use langchainrust::a2a::gateway::{CallPolicy, DataContract, FederationGateway};

let policy = CallPolicy::new()
    .allow_caller_org("partner.example")
    .allow_skill("summarize")
    .with_max_payload_size(1 << 20);

let contract = DataContract::new("internal", "support", "7d", false);

let gateway = FederationGateway::new("our-org", policy)
    .with_contract(contract)
    .with_route("summarize", peer_client)
    .minimize_metadata(true);
```

- `DataContract::admits` is **fail-closed**: an unadvertised data class never
  admits.
- `minimize_metadata(true)` strips fields the peer does not need.
- `enforce` runs policy/contract checks before dispatch; rejections carry a
  `GatewayError`.

## Resilient Client

```rust
use std::sync::Arc;
use std::time::Duration;
use langchainrust::a2a::resilient::{ResilienceConfig, ResilientA2AClient};

let config = ResilienceConfig {
    max_transport_retries: 3,
    retry_base_delay: Duration::from_millis(200),
    max_reconnect_attempts: 5,
    ..ResilienceConfig::default()
};

let client = ResilientA2AClient::new(primary, config)
    .with_fallback(backup);
```

- Transport retries apply only to transient `Http`/`Timeout` failures.
- SSE disconnects are re-established up to `max_reconnect_attempts`.
- Fallbacks are tried in order after the primary.
- `wait_for_task` honors the overall deadline.

## Rate Limiting

```rust
use langchainrust::a2a::rate_limiter::RateLimiter;

let limiter = RateLimiter::new(8, 120);   // 8 concurrent, 120 req/min
let permit = limiter.try_acquire().await?; // non-blocking; held for the request
```

Saturated callers receive a structured `RateLimitError`; use it on the server
side per tenant or per peer.

## Push Notifications

The server stores per-task webhook configuration; delivery is left to the
caller (the framework does not spawn background webhooks).

```rust
use langchainrust::a2a::PushNotificationConfig;

let cfg = PushNotificationConfig::new("https://client.example/a2a/hook")
    .with_token("shared-secret");
```

| Route | Purpose |
|---|---|
| `tasks/pushNotificationConfig/set` | Register/update a webhook |
| `tasks/pushNotificationConfig/get` | Read one configuration |
| `tasks/pushNotificationConfig/list` | List all configurations |
| `tasks/pushNotificationConfig/delete` | Remove one |

`tasks/resubscribe` re-attaches to an existing task's event stream; the client
side exposes `next()` over `TaskPushNotification` values.

## Trust and Sandbox Policy

```rust
use std::sync::Arc;
use langchainrust::a2a::security::{
    SandboxConfig, TrustConfig, TrustRegistry, TrustRole, TrustedAgent,
};

let registry = TrustRegistry::new(TrustConfig::new(3, 0.8))
    .with_agent(TrustedAgent::new("https://peer.example", "peer", TrustRole::Leaf));

let client = langchainrust::a2a::A2AClient::builder("https://peer.example")
    .trust_registry(Arc::new(registry))
    .require_card_signature(true)
    .sandbox(Arc::new(SandboxConfig::new().with_max_payload(1 << 20)))
    .build()?;
```

- `TrustConfig::new(max_delegation_depth, trust_decay)` models trust decay per
  hop.
- `TrustRole` separates orchestrators from workers.
- `SandboxConfig` limits file/network access a remote agent can request.
- `revoke(url)` removes trust immediately.

## Official SDK Interop

The server accepts the official method names (`message/send`, `message/stream`,
`task/get`, `task/cancel`). The interop test is gated behind
`--features official-sdk` because `a2a-rs` requires rustc ≥ 1.96 while the
workspace MSRV is 1.85.

```bash
cargo test -p lc-a2a --features official-sdk --test official_sdk_interop
```

