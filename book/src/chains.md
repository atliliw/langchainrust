# Chains

> **Cargo feature (v0.31+):** opt-in. Enable it with
> `langchainrust = { version = "0.33", features = ["chains"] }`.

Chains compose operations into pipelines. LangChainRust provides LLMChain, SequentialChain, ConversationChain, RouterChain, RetrievalQA, and document chains.

## Chain Types

| Chain | Struct | Description |
|-------|--------|-------------|
| LLMChain | `LLMChain<M>` | Prompt + LLM (simplest chain) |
| SequentialChain | `SequentialChain` | Execute chains in sequence |
| ConversationChain | `ConversationChain<M>` | LLM with conversation memory |
| RouterChain | `RouterChain` | Keyword-based routing |
| LLMRouterChain | `LLMRouterChain<M>` | LLM-based routing |
| RetrievalQA | `RetrievalQA<M>` | RAG question answering |
| ConversationRetrievalChain | `ConversationRetrievalChain<M>` | RAG with memory |
| StuffDocumentsChain | `StuffDocumentsChain<M>` | All docs in one prompt |
| RefineDocumentsChain | `RefineDocumentsChain<M>` | Iterative refinement |
| MapReduceDocumentsChain | `MapReduceDocumentsChain<M>` | Parallel map + reduce |
| MapRerankDocumentsChain | `MapRerankDocumentsChain<M>` | Parallel map + rank |

## LLMChain

```rust
use langchainrust::{LLMChain, LLMChainBuilder};
use std::collections::HashMap;
use serde_json::Value;

let chain = LLMChain::new(llm, "Explain this topic: {topic}")
    .with_input_key("topic")
    .with_output_key("text");

let mut inputs = HashMap::new();
inputs.insert("topic".to_string(), Value::String("Rust ownership".to_string()));
let result = chain.invoke(inputs).await?;

// Builder pattern
let chain = LLMChainBuilder::new(llm, "Summarize: {text}")
    .input_key("text")
    .output_key("summary")
    .build();
```

## SequentialChain

```rust
use langchainrust::SequentialChain;

let pipeline = SequentialChain::new()
    .add_chain(Arc::new(chain1), vec!["topic"], vec!["features"])
    .add_chain(Arc::new(chain2), vec!["features"], vec!["summary"]);

let result = pipeline.invoke(inputs).await?;
```

## ConversationChain

```rust
use langchainrust::{ConversationChain, ConversationBufferMemory};

let chain = ConversationChain::builder(llm)
    .memory(ConversationBufferMemory::new())
    .system_prompt("You are a helpful assistant.")
    .build();

let reply = chain.predict("What is Rust?").await?;
let reply2 = chain.predict("Tell me more about ownership.").await?; // remembers context
```

## RetrievalQA

```rust
use langchainrust::RetrievalQA;

let qa = RetrievalQA::new(llm, retriever)
    .with_k(4)
    .with_return_source_documents(true);

let answer = qa.query("What is LangChain?").await?;
let (answer, sources) = qa.query_with_sources("What is LangChain?").await?;
```

## Document Chains

```rust
use langchainrust::{StuffDocumentsChain, RefineDocumentsChain, MapReduceDocumentsChain};

// Stuff -- all documents in one prompt
let chain = StuffDocumentsChain::new(llm)
    .with_prompt_template("Summarize: {context}\nQuestion: {input}");
let result = chain.invoke_with_documents(docs, "What is the main idea?").await?;

// Refine -- iterative refinement
let chain = RefineDocumentsChain::new(llm)
    .with_initial_prompt("Answer based on: {context}\nQuestion: {input}")
    .with_refine_prompt("Refine this answer: {existing_answer}\nNew context: {context}");

// MapReduce -- parallel map then reduce
let chain = MapReduceDocumentsChain::new(llm)
    .with_map_prompt("Summarize: {context}")
    .with_reduce_prompt("Combine summaries: {context}");
```

## Router chains

Route an input to one of several chains. Keyword routing needs no model;
`LLMRouterChain` asks the model to choose.

```rust
use std::sync::Arc;
use langchainrust::chains::{BaseChain, RouterChain};

let router = RouterChain::new()
    .add_route_with_keywords(
        "billing",
        "invoice, charge, refund questions",
        billing_chain,
        vec!["invoice", "charge", "refund"],
    )
    .add_route("technical", "API and runtime questions", technical_chain)
    .with_default(general_chain);

let mut inputs = std::collections::HashMap::new();
inputs.insert("input".into(), serde_json::json!("I was charged twice"));
let output = router.invoke(inputs).await?;
```

Keyword routing is **longest-match-first**, not first-match-wins, so
`"refund policy"` beats `"refund"`. Unknown input goes to the default chain;
with no default it is an error.

Model-driven routing:

```rust
use langchainrust::chains::LLMRouterChain;

let router = LLMRouterChain::new(llm)
    .add_route("billing", "billing questions", billing_chain)
    .add_route("technical", "technical questions", technical_chain)
    .with_default(general_chain);
```

The model receives the destination descriptions and returns a route name;
an invalid name falls back to the default (or errors if none).

## Combinators

```rust
use langchainrust::chains::combinators::{batch, map, parallel};

let step = map(inner, |mut out| {
    out.insert("tagged".into(), serde_json::json!(true));
    Ok(out)
});

let fan_out = batch(inner);          // Vec<ChainMap> in, order preserved
let fan_in = parallel(left, right);  // same input, merged output maps
```

- `map` transforms the output map after one step.
- `batch` runs a list of inputs through one step, preserving order.
- `parallel` runs two steps concurrently and merges their maps
  (last-write-wins on colliding keys).

For heterogeneous work, prefer LCEL (`RunnableParallel`, `RunnableBranch`) over
the combinator wrappers.

## Conversation-aware retrieval

`ConversationRetrievalChain` condenses the chat history into a standalone query,
retrieves, answers, and saves the turn back to memory.

```rust
use std::sync::Arc;
use langchainrust::chains::ConversationRetrievalChain;
use langchainrust::memory::ConversationBufferMemory;

let chain = ConversationRetrievalChain::new(
    llm,
    retriever,
    ConversationBufferMemory::new(),
)
.with_k(4)
.with_system_prompt("Answer from the retrieved context only.")
.with_return_source_documents(true);

let answer = chain.query("And what changed last week?").await?;
```

`from_memory` accepts any `BaseMemory` (window, summary, vector-store,
persistent), so history strategy is independent of the retrieval chain.

## Structured output chain

Prompt an LLM and parse JSON in one chain, with an optional directive that
forces JSON-only replies.

```rust
use langchainrust::chains::StructuredOutputChain;

let chain = StructuredOutputChain::new(llm, "Extract a person from: {input}")
    .with_json_directive(true);

let mut inputs = std::collections::HashMap::new();
inputs.insert("input".into(), serde_json::json!("Alice is 30"));
let output = chain.invoke(inputs).await?;
```

For typed `T`, prefer [Structured Output](./structured-output.md) — it parses
into a Rust struct and adds a repair round.

## Document chain selection

| Chain | Calls | Best for |
|---|---|---|
| `StuffDocumentsChain` | 1 | Fits in context; cheapest and most faithful |
| `RefineDocumentsChain` | N sequential | Long documents, incremental refinement |
| `MapReduceDocumentsChain` | N + reduce | Very large corpora, parallel map |
| `MapRerankDocumentsChain` | N + rank | Pick the best answer among per-doc answers |

All four implement `BaseChain`, so they compose with routers and LCEL. Watch
`with_max_doc_length` and `with_reduce_batch_size` to bound cost.
