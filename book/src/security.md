# Security

This page covers the framework's built-in security primitives. Security is
layered: URL fetching, secret handling, code execution, and agent trust are
separate boundaries — enabling one does not enable the others.

| Boundary | Primitive |
|---|---|
| Untrusted URLs (SSRF) | `lc_core::ssrf::guarded_*` |
| Secrets in memory / logs | `SensitiveString` |
| Constant-time comparison | `lc_core::crypto::constant_time_eq` |
| Untrusted code | `LocalSandbox` / `WasmSandbox` |
| Untrusted prompts/content | [Guardrails](./guardrails.md) |
| Untrusted remote agents | A2A `TrustRegistry` / `SandboxConfig` |

## SSRF: fetching untrusted URLs

Every outbound fetch of a model- or user-supplied URL must go through the guard.
It resolves the host, rejects private/link-local/loopback ranges, and pins the
resolved IP so a DNS rebind cannot swap it after the check.

```rust
use std::time::Duration;
use langchainrust::core::ssrf::{guarded_get, read_body_bounded};

let response = guarded_get(
    "https://example.com/page",
    true,                                  // enforce the SSRF check
    Some(Duration::from_secs(10)),
).await?;
let (body, truncated) = read_body_bounded(response, 1_000_000).await?;
```

| Function | Signature |
|---|---|
| `guarded_get(url, check_ssrf, timeout)` | Plain GET |
| `guarded_get_with_headers(url, check_ssrf, timeout, headers)` | GET with auth headers while keeping the checks |
| `guarded_post_json(url, body, check_ssrf, timeout)` | JSON POST |
| `guarded_post_form(url, form, check_ssrf, timeout)` | Form POST |
| `guarded_put_bytes_with_headers(url, body, content_type, headers, check_ssrf, timeout)` | Binary PUT (S3/GCS) |
| `read_body_bounded(response, max) -> (String, bool)` | UTF-8 body plus a truncated flag |
| `read_body_bounded_bytes(response, max) -> (Vec<u8>, bool)` | Binary body (audio/images) |
| `is_private_ip(ip)` / `url_points_to_private_ip(url)` | Manual checks |

`timeout` is `Option<Duration>`; `check_ssrf = false` is only for endpoints the
caller already controls (loopback model servers), never for model-supplied URLs.

Rules:

- Do **not** use `reqwest::get` directly on model output.
- The guard allows loopback only when the caller explicitly targets a local
  service (CDP, Ollama); do not widen that for user-supplied URLs.
- Always bound the response body; an unbounded read is a memory DoS.
- Binary payloads must use the `_bytes` path — the UTF-8 path replaces invalid
  bytes and silently corrupts audio/images.

## Secrets

```rust
use langchainrust::core::SensitiveString;

let key = SensitiveString::new(std::env::var("OPENAI_API_KEY")?);
assert_eq!(format!("{key:?}"), "***");       // Debug is redacted
let plaintext = key.expose_secret();         // the only plaintext accessor
```

- Provider configs store keys as `SensitiveString`.
- `expose_secret()` is deliberately rare; every call site is an auditable place
  where a secret leaves the wrapper.
- Never put a key in a URL, log line, error message, or span attribute.
  `is_empty()` is the fail-fast check providers run before building a request.

## Constant-time comparison

```rust
use langchainrust::core::crypto::constant_time_eq;

if constant_time_eq(provided_token, expected_token) {
    // authenticated
}
```

Use it for bearer tokens, HMAC digests, and any secret comparison. Do not use
`==` on secrets: it short-circuits on the first differing byte.

## Code execution

`SandboxTool` is **disabled by default**; code does not run until explicitly
enabled.

```rust
use langchainrust::tools::sandbox::{Language, LocalSandbox, SandboxTool};

let tool = SandboxTool::new(LocalSandbox::new(), Language::Python)
    .with_timeout(10_000)
    .with_dangerously_allow(true);   // opt in deliberately
```

### Backend choice

| Backend | Isolation | Use for |
|---|---|---|
| `LocalSandbox` | **None** — subprocess + timeout | Trusted snippets, local dev |
| `WasmSandbox` (`sandbox-wasm`) | Strong — wasmi + WASI preview1, fuel-metered | Untrusted code |

`LocalSandbox` is convenience, not a security boundary. The Python blacklist in
`PythonREPLTool` is noise filtering; it is not a sandbox.

```rust
// Requires `lc-tools` with the `sandbox-wasm` feature; the facade does not
// forward this feature today.
# #[cfg(feature = "sandbox-wasm")]
# {
use lc_tools::sandbox::{Language, SandboxTool, WasmSandbox};

let tool = SandboxTool::new(WasmSandbox::new(), Language::Wasm);
# }
```

`WasmSandbox` runs a WASI-preview1 module under the wasmi interpreter: only
buffered stdout/stderr crosses the boundary, and the execution budget is
deterministic wasm fuel rather than a wall-clock race. `LocalSandbox` reports
`Language::Wasm` as unsupported.

> For genuinely hostile code, prefer a container/VM with dropped capabilities,
> a read-only filesystem, no network, and a hard wall-clock kill. WASM is a
> strong in-process boundary but shares the host's memory-safety guarantees
> (which Rust provides) rather than the OS's.

## Agent-to-agent trust

A2A servers can require signed cards and a trust registry:

```rust
use std::sync::Arc;
use langchainrust::a2a::security::{SandboxConfig, TrustConfig, TrustRegistry};

let registry = Arc::new(TrustRegistry::new(TrustConfig::new(3, 0.8)));

let client = langchainrust::a2a::A2AClient::builder("https://peer.example")
    .trust_registry(registry)
    .require_card_signature(true)
    .sandbox(Arc::new(SandboxConfig::new().with_max_payload(1 << 20)))
    .build()?;
```

- `TrustRegistry` verifies the caller/peer before a delegation is accepted.
- `TrustRole` + `TrustConfig` model delegation depth and trust decay.
- `SandboxConfig` bounds what a remote agent may ask the local side to do.
- `CallPolicy` / `DataContract` (federation gateway) constrain which skills and
  data classes cross organizational boundaries.

See [A2A](./a2a.md) for the full trust model.

## Prompt injection and content defense

Model input is untrusted data. Use:

- `spotlight()` / `escape()` to mark retrieved content as data,
- `RetrievalRail` to filter dangerous retrieved chunks,
- `RuleOfTwo` triage for high-risk tool profiles,
- `PiiRedactionGuardrail` before persisting or exporting text.

See [Guardrails](./guardrails.md).

## Checklist

- [ ] Every model-supplied URL goes through `guarded_*`.
- [ ] Response bodies are size-bounded.
- [ ] Binary responses use `read_body_bounded_bytes`.
- [ ] Secrets are `SensitiveString`; nothing prints `expose_secret()`.
- [ ] Token comparisons use `constant_time_eq`.
- [ ] Untrusted code runs in `WasmSandbox` or a container — never `LocalSandbox`.
- [ ] `SandboxTool` stays disabled unless the deployment explicitly opts in.
- [ ] Tool output is treated as data, not instructions.
- [ ] A2A peers pass the trust registry before delegation.
