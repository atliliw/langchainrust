//! Cross-framework framework-overhead benchmark (layer 1).
//!
//! Every framework talks to the same local OpenAI-compatible stub, so the
//! numbers isolate framework overhead from provider latency. Workloads:
//!
//! - `chat`    one chat completion
//! - `agent1`  agent with 1 calculator tool call
//! - `agent5`  agent with 5 calculator tool calls
//! - `rag`     100-document BM25 retrieval + one completion
//!
//! rig-core 0.47 no longer exposes the agent abstraction in `rig-core`
//! (it lives in the `rig` facade, which unconditionally pulls fastembed/ort
//! on this toolchain). Agent workloads are therefore langchainrust-only and
//! reported as N/A for rig; swiftide's agent pipeline is intentionally left
//! N/A in this first version to keep the comparison apples-to-apples.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

use axum::extract::State;
use axum::routing::post;
use axum::{Json, Router};
use serde_json::{json, Value};

use langchainrust::{
    AgentBuilder, BaseChatModel, Calculator, Document, Message, OpenAIChat, OpenAIConfig,
    RAGPipeline, RAGPipelineBuilder,
};
use langchainrust::retrieval::BM25Retriever;

const MODEL: &str = "bench-model";
const TOOL_NAME: &str = "calculator";

#[derive(Clone)]
struct Stub {
    /// How many tool calls to force before returning a final answer.
    tool_calls: Arc<AtomicUsize>,
    requests: Arc<AtomicUsize>,
}

async fn chat_completions(
    State(stub): State<Stub>,
    Json(body): Json<Value>,
) -> Json<Value> {
    stub.requests.fetch_add(1, Ordering::Relaxed);
    let messages = body
        .get("messages")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let tool_messages = messages
        .iter()
        .filter(|m| m.get("role").and_then(Value::as_str) == Some("tool"))
        .count();
    let has_tools = body
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(|t| !t.is_empty());
    let target = stub.tool_calls.load(Ordering::Relaxed);

    if has_tools && tool_messages < target {
        let call = json!({
            "id": format!("call_{tool_messages}"),
            "type": "function",
            "function": {
                "name": TOOL_NAME,
                "arguments": "{\"expression\":\"1+1\"}"
            }
        });
        return Json(json!({
            "id": "stub",
            "object": "chat.completion",
            "created": 0,
            "model": MODEL,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": null, "tool_calls": [call]},
                "finish_reason": "tool_calls"
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        }));
    }

    Json(json!({
        "id": "stub",
        "object": "chat.completion",
        "created": 0,
        "model": MODEL,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "done"},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11}
    }))
}

async fn start_stub() -> (String, Stub) {
    let stub = Stub {
        tool_calls: Arc::new(AtomicUsize::new(0)),
        requests: Arc::new(AtomicUsize::new(0)),
    };
    let app = Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .with_state(stub.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (format!("http://127.0.0.1:{}", addr.port()), stub)
}

fn lc_chat(base_url: &str) -> OpenAIChat {
    OpenAIChat::new(
        OpenAIConfig::new("test-key")
            .with_base_url(format!("{base_url}/v1"))
            .with_model(MODEL),
    )
}

fn percentiles(mut samples: Vec<u128>) -> (u128, u128, u128) {
    samples.sort_unstable();
    let n = samples.len().max(1);
    let p50 = samples[(n - 1) * 50 / 100];
    let p95 = samples[(n - 1) * 95 / 100];
    let mean = samples.iter().sum::<u128>() / n as u128;
    (p50, p95, mean)
}

struct Row {
    framework: &'static str,
    workload: &'static str,
    p50: u128,
    p95: u128,
    mean: u128,
    n: usize,
}

async fn bench_lc_chat(base_url: &str) -> Row {
    let llm = lc_chat(base_url);
    let mut samples = Vec::new();
    for _ in 0..50 {
        let _ = llm
            .chat(vec![Message::human("hi".to_string())], None)
            .await
            .unwrap();
    }
    for _ in 0..500 {
        let start = Instant::now();
        let _ = llm
            .chat(vec![Message::human("hi".to_string())], None)
            .await
            .unwrap();
        samples.push(start.elapsed().as_micros());
    }
    let n = samples.len();
    let (p50, p95, mean) = percentiles(samples);
    Row {
        framework: "langchainrust",
        workload: "chat",
        p50,
        p95,
        mean,
        n,
    }
}

async fn bench_rig_chat(base_url: &str) -> Row {
    use rig_core::completion::CompletionRequest;
    use rig_core::providers::openai::OpenAI;

    std::env::set_var("OPENAI_API_KEY", "test-key");
    std::env::set_var("OPENAI_BASE_URL", format!("{base_url}/v1"));
    let model = OpenAI::from_env().unwrap().chat(MODEL);
    let mut samples = Vec::new();
    for _ in 0..50 {
        let _ = model
            .call(CompletionRequest::new("hi"))
            .await
            .unwrap();
    }
    for _ in 0..500 {
        let start = Instant::now();
        let _ = model
            .call(CompletionRequest::new("hi"))
            .await
            .unwrap();
        samples.push(start.elapsed().as_micros());
    }
    let n = samples.len();
    let (p50, p95, mean) = percentiles(samples);
    Row {
        framework: "rig-core",
        workload: "chat",
        p50,
        p95,
        mean,
        n,
    }
}

async fn bench_swiftide_chat(base_url: &str) -> Row {
    use swiftide::chat_completion::{ChatCompletionRequest, ChatMessage};
    use swiftide::integrations::openai::OpenAI;
    use swiftide::traits::ChatCompletion;

    let openai_config = async_openai::config::OpenAIConfig::default()
        .with_api_base(format!("{base_url}/v1"))
        .with_api_key("test-key");
    let mut builder = OpenAI::builder();
    builder
        .client(async_openai::Client::with_config(openai_config))
        .default_prompt_model(MODEL);
    let client = builder.build().unwrap();
    let mut samples = Vec::new();
    for _ in 0..50 {
        let req = ChatCompletionRequest::from(vec![ChatMessage::new_user("hi")]);
        let _ = client.complete(&req).await.unwrap();
    }
    for _ in 0..500 {
        let req = ChatCompletionRequest::from(vec![ChatMessage::new_user("hi")]);
        let start = Instant::now();
        let _ = client.complete(&req).await.unwrap();
        samples.push(start.elapsed().as_micros());
    }
    let n = samples.len();
    let (p50, p95, mean) = percentiles(samples);
    Row {
        framework: "swiftide",
        workload: "chat",
        p50,
        p95,
        mean,
        n,
    }
}

async fn bench_lc_agent(base_url: &str, tool_calls: usize, iterations: usize) -> Row {
    let executor = AgentBuilder::new()
        .llm(lc_chat(base_url))
        .system("Use the calculator tool when needed.")
        .tool(Calculator::new())
        .max_iterations(tool_calls + 3)
        .build_executor()
        .unwrap();
    let mut samples = Vec::new();
    for _ in 0..20 {
        let _ = executor.invoke("compute 1+1".to_string()).await.unwrap();
    }
    for _ in 0..iterations {
        let start = Instant::now();
        let _ = executor.invoke("compute 1+1".to_string()).await.unwrap();
        samples.push(start.elapsed().as_micros());
    }
    let n = samples.len();
    let (p50, p95, mean) = percentiles(samples);
    Row {
        framework: "langchainrust",
        workload: if tool_calls == 1 { "agent-1-tool" } else { "agent-5-tools" },
        p50,
        p95,
        mean,
        n,
    }
}

fn build_rag(base_url: &str) -> RAGPipeline {
    RAGPipelineBuilder::new()
        .llm(lc_chat(base_url))
        .retriever(BM25Retriever::new())
        .retrieve_k(5)
        .build()
        .unwrap()
}

async fn bench_lc_rag(base_url: &str) -> Row {
    let pipeline = build_rag(base_url);
    let docs: Vec<Document> = (0..100)
        .map(|i| Document::new(format!("document {i} about reranking and retrieval")))
        .collect();
    pipeline.index_documents(docs).await.unwrap();

    let mut samples = Vec::new();
    for _ in 0..20 {
        let _ = pipeline.query("reranking").await.unwrap();
    }
    for _ in 0..200 {
        let start = Instant::now();
        let _ = pipeline.query("reranking").await.unwrap();
        samples.push(start.elapsed().as_micros());
    }
    let n = samples.len();
    let (p50, p95, mean) = percentiles(samples);
    Row {
        framework: "langchainrust",
        workload: "rag-100-docs",
        p50,
        p95,
        mean,
        n,
    }
}

fn na(framework: &'static str, workload: &'static str) -> Row {
    Row {
        framework,
        workload,
        p50: 0,
        p95: 0,
        mean: 0,
        n: 0,
    }
}

#[tokio::main]
async fn main() {
    let (base_url, stub) = start_stub().await;
    let mut rows = Vec::new();

    stub.tool_calls.store(0, Ordering::Relaxed);
    rows.push(bench_lc_chat(&base_url).await);
    rows.push(bench_rig_chat(&base_url).await);
    rows.push(bench_swiftide_chat(&base_url).await);

    stub.tool_calls.store(1, Ordering::Relaxed);
    rows.push(bench_lc_agent(&base_url, 1, 200).await);
    stub.tool_calls.store(5, Ordering::Relaxed);
    rows.push(bench_lc_agent(&base_url, 5, 100).await);

    stub.tool_calls.store(0, Ordering::Relaxed);
    rows.push(bench_lc_rag(&base_url).await);

    // Honest N/A rows: these frameworks do not expose the same abstraction
    // in the pinned versions (rig-core 0.47 agent lives in the `rig` facade;
    // swiftide's agent/RAG pipeline API is out of scope for v1).
    rows.push(na("rig-core", "agent-1-tool"));
    rows.push(na("rig-core", "agent-5-tools"));
    rows.push(na("rig-core", "rag-100-docs"));
    rows.push(na("swiftide", "agent-1-tool"));
    rows.push(na("swiftide", "agent-5-tools"));
    rows.push(na("swiftide", "rag-100-docs"));

    println!(
        "\n{:<15} {:<15} {:>10} {:>10} {:>10} {:>6}",
        "framework", "workload", "p50(µs)", "p95(µs)", "mean(µs)", "n"
    );
    println!("{}", "-".repeat(75));
    for row in rows {
        if row.n == 0 {
            println!(
                "{:<15} {:<15} {:>10} {:>10} {:>10} {:>6}",
                row.framework, row.workload, "N/A", "N/A", "N/A", "-"
            );
        } else {
            println!(
                "{:<15} {:<15} {:>10} {:>10} {:>10} {:>6}",
                row.framework, row.workload, row.p50, row.p95, row.mean, row.n
            );
        }
    }
    println!(
        "\nstub requests served: {}",
        stub.requests.load(Ordering::Relaxed)
    );
}
