# langchainrust-cli

The `lc` command-line interface: scaffold, run, serve, and evaluate
langchainrust projects.

```bash
cargo install langchainrust-cli
lc --help
```

## Commands

| Command | Purpose |
|---|---|
| `lc init <path>` | Scaffold `chat` / `agent` / `rag` templates |
| `lc run [args...]` | `cargo run` passthrough for the current project |
| `lc serve` | OpenAI-compatible endpoint (`model` / `agent` / `chain` backends) |
| `lc eval` | Score a JSONL dataset and write a JSON report |

`lc serve` is a development surface; for sessions, metrics, auth, and
deployment use [`lc-runtime`](../lc-runtime/README.md).

## Docs

- [CLI guide](https://atliliw.github.io/langchainrust/cli.html)
- [API docs](https://docs.rs/langchainrust-cli)
