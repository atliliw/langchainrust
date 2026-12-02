# Batch API

Batch endpoints trade latency for price: submit many independent requests, poll
once, collect results later. `BatchClient` covers OpenAI and Anthropic behind
one interface.

```rust
use langchainrust::core::batch::{
    BatchClient, BatchId, BatchProvider, BatchRequest, BatchResult, BatchStatus,
};
```

## Submit and collect

```rust
use langchainrust::core::batch::{BatchClient, BatchProvider, BatchRequest};
use langchainrust::Message;

let client = BatchClient::new(BatchProvider::OpenAI, std::env::var("OPENAI_API_KEY")?);

let requests = vec![
    BatchRequest {
        custom_id: "req-1".into(),
        messages: vec![Message::human("Summarize: ...")],
        model: "gpt-4o-mini".into(),
        temperature: None,
        max_tokens: Some(512),
    },
    BatchRequest {
        custom_id: "req-2".into(),
        messages: vec![Message::human("Classify: ...")],
        model: "gpt-4o-mini".into(),
        temperature: None,
        max_tokens: None,
    },
];

let results: Vec<BatchResult> = client
    .submit_and_wait(requests, 5_000, 3_600_000)   // poll 5s, wait up to 1h
    .await?;

for result in results {
    match result.result {
        Ok(response) => println!("{}: {}", result.custom_id, response.content),
        Err(error) => eprintln!("{} failed: {error}", result.custom_id),
    }
}
```

## Manual lifecycle

```rust
use langchainrust::core::batch::{BatchClient, BatchProvider};

let client = BatchClient::new(BatchProvider::Anthropic, std::env::var("ANTHROPIC_API_KEY")?)
    .with_base_url("https://api.anthropic.com/v1");

let id = client.submit(requests).await?;

loop {
    match client.poll(&id).await? {
        BatchStatus::InProgress => tokio::time::sleep(std::time::Duration::from_secs(30)).await,
        BatchStatus::Completed => {
            let results = client.results(&id).await?;
            break results;
        }
        BatchStatus::Failed | BatchStatus::Expired | BatchStatus::Cancelled => {
            return Err("batch did not complete".into());
        }
    }
}
```

Cancel explicitly when a job is no longer needed:

```rust
client.cancel(&id).await?;
```

## Provider differences

| | OpenAI | Anthropic |
|---|---|---|
| Transport | JSONL file upload + batch creation | Inline requests array |
| Result shape | JSONL, one line per `custom_id` | Per-request result objects |
| Partial failures | Per-line errors | Per-request errors |
| Typical SLA | Up to 24h | Up to 24h |

The client normalizes both into `BatchResult { custom_id, result }`, so caller
code is provider-independent.

## Status and errors

```rust
pub enum BatchStatus { InProgress, Completed, Failed, Expired, Cancelled }
```

`submit_and_wait` maps non-completed terminal states to errors:

- `BatchError::Failed` — provider reported failure.
- `BatchError::Expired` — the batch window elapsed.
- `BatchError::Timeout` — `max_wait_ms` exceeded while still in progress.
- `BatchError::Api` / `Http` — transport or API error.

Individual request failures do not fail the whole batch: check each
`BatchResult.result`.

## When to use batch

Good fits:

- Offline classification, extraction, summarization at scale.
- Backfills and re-indexing where latency does not matter.
- Evaluation runs over thousands of examples.

Poor fits:

- Interactive agents or chat.
- Requests that need a tool loop (batch endpoints do not execute tools).
- Workloads with a tight deadline shorter than the provider's batch window.

## Cost and limits

- Batch pricing is typically ~50% of synchronous pricing; consult the provider.
- Limits are per-provider and per-account (request count, payload size, daily
  volume). Split large jobs into multiple batches and track them by `BatchId`.
- `custom_id` must be unique within a batch; it is the only join key back to
  your input.
