# Security Policy

## Supported Versions

LangChainRust is pre-1.0. Security fixes are applied to the latest published
0.x release line and to `main`; older releases are not patched individually.

| Version | Supported |
|---------|-----------|
| 0.32.x (latest) | Yes |
| < 0.32 | No — upgrade to the latest release |

## Reporting a Vulnerability

**Please do not open a public GitHub issue for security vulnerabilities.**

Use GitHub's private vulnerability reporting:

1. Open the repository's **Security** tab.
2. Click **Report a vulnerability**.
3. Describe the issue with enough detail to reproduce it.

If private reporting is unavailable to you, contact the maintainers through the
repository's GitHub organization rather than filing a public issue.

### What to include

- Affected crate and version (e.g. `lc-core 0.32.0`).
- A minimal reproduction or proof of concept.
- The impact you believe the issue has (for example credential exposure,
  sandbox escape, denial of service, or cross-tenant data access).
- Any suggested fix or mitigation, if you have one.

### What to expect

- **Acknowledgement** within 3 business days.
- **Triage and initial assessment** within 7 business days.
- A coordinated disclosure timeline agreed with the reporter; we aim to publish
  a fix and advisory within 90 days of a confirmed report.
- Credit in the advisory unless you ask to remain anonymous.

## Scope

In scope:

- All crates published from this repository (`lc-*` and the `langchainrust`
  facade).
- The Python and TypeScript clients under `sdks/`.
- The CI/release workflows under `.github/`.

Out of scope (please report upstream instead):

- Vulnerabilities in third-party model providers or their APIs.
- Issues that require a compromised local machine or a modified lockfile.
- Denial of service caused solely by a user-supplied unbounded input in an
  example binary.

## Security-relevant defaults

- Library APIs take credentials explicitly or read them from environment
  variables; examples document the environment-variable path.
- Tools that combine untrusted input, sensitive access, and world-state change
  opt into the Rule-of-Two risk profile (see `BaseTool::risk`).
- SSRF-sensitive HTTP paths go through `lc-core`'s URL validation.
- Dependency advisories are tracked with `cargo audit` in CI and with the
  `deny.toml` policy in this repository.
