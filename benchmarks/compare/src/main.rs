//! Cross-framework loopback benchmark with validated tool proposals.
//!
//! Every framework talks to the same local OpenAI-compatible stub, so the
//! numbers isolate framework overhead from provider latency. Workloads:
//!
//! - `chat`    one chat completion
//! - `agent1`  agent with 1 calculator tool call
//! - `agent5`  agent with 5 calculator tool calls
//! - `rag`     100-document BM25 retrieval + one completion
//!
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

use axum::extract::State;
use axum::routing::post;
use axum::{Json, Router};
use serde_json::{json, Value};

use langchainrust::retrieval::BM25Retriever;
use langchainrust::{
    AgentBuilder, BaseChatModel, Calculator, Document, Message, OpenAIChat, OpenAIConfig,
    RAGPipelineBuilder,
};

const MODEL: &str = "bench-model";
const TOOL_NAME: &str = "calculator";

#[derive(Clone)]
struct Stub {
    /// How many tool calls to force before returning a final answer.
    tool_calls: Arc<AtomicUsize>,
    requests: Arc<AtomicUsize>,
}

async fn chat_completions(State(stub): State<Stub>, Json(body): Json<Value>) -> Json<Value> {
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

fn schema() -> Value {
    json!({"type":"object","properties":{"expression":{"type":"string"}},"required":["expression"], "additionalProperties":false})
}

fn required_count(name: &str, fallback: usize) -> usize {
    match std::env::var(name) {
        Ok(text) => text
            .parse::<usize>()
            .ok()
            .filter(|v| (1..=100_000).contains(v))
            .unwrap_or_else(|| panic!("{name} must be in 1..=100000")),
        Err(_) => fallback,
    }
}

fn report(framework: &str, workload: &str, mut samples: Vec<u128>, requests: usize) {
    samples.sort_unstable();
    let n = samples.len();
    let pct = |p: usize| samples[(p * n).div_ceil(100) - 1];
    let mean = samples.iter().sum::<u128>() / n as u128;
    println!(
        "{framework},{workload},{},{},{},{mean},{n},{requests}",
        pct(50),
        pct(95),
        pct(99)
    );
}

// Build requests inside each sample. Construct clients and index documents
// outside measurement. Assert response shape and end-to-end request counts.
macro_rules! measure {
    ($stub:expr, $framework:expr, $work:expr, $warm:expr, $count:expr, $requests:expr, $body:block) => {{
        let count = required_count("LC_BENCH_SAMPLES", $count);
        let warm = required_count("LC_BENCH_WARMUP", $warm);
        let mut samples = Vec::with_capacity(count);
        for index in 0..warm + count {
            let before = $stub.requests.load(Ordering::Relaxed);
            let start = Instant::now();
            $body
            let elapsed = start.elapsed().as_micros();
            assert_eq!($stub.requests.load(Ordering::Relaxed) - before, $requests, "unexpected request count");
            if index >= warm {
                samples.push(elapsed);
            }
        }
        report($framework, $work, samples, count * $requests);
    }};
}

async fn compare(base_url: &str, stub: &Stub, tool: bool) {
    use rig_core::completion::CompletionRequest;
    use swiftide::chat_completion::{ChatCompletionRequest, ChatMessage, ToolSpec};
    use swiftide::integrations::openai::OpenAI;
    use swiftide::traits::ChatCompletion;
    const DESCRIPTION: &str = "Evaluate an arithmetic expression";
    let workload = if tool { "tool-proposal" } else { "chat" };
    let prompt = if tool { "compute 1+1" } else { "hi" };
    stub.tool_calls.store(usize::from(tool), Ordering::Relaxed);
    let mut llm = lc_chat(base_url);
    if tool {
        llm = llm.bind_tools(vec![langchainrust::ToolDefinition::new(
            TOOL_NAME,
            DESCRIPTION,
        )
        .with_parameters(schema())]);
    }
    let model = rig_core::providers::openai::OpenAIConfig::new("test-key")
        .with_base_url(format!("{base_url}/v1"))
        .client()
        .chat(MODEL);
    let rig_spec = rig_core::completion::ToolDefinition::new(
        rig_core::message::ToolName::new(TOOL_NAME).unwrap(),
        DESCRIPTION,
        schema(),
    );
    let config = async_openai::config::OpenAIConfig::default()
        .with_api_base(format!("{base_url}/v1"))
        .with_api_key("test-key");
    let mut builder = OpenAI::builder();
    builder
        .client(async_openai::Client::with_config(config))
        .default_prompt_model(MODEL);
    let client = builder.build().unwrap();
    let spec = ToolSpec {
        name: TOOL_NAME.into(),
        description: DESCRIPTION.into(),
        parameters_schema: Some(serde_json::from_value(schema()).unwrap()),
    };
    measure!(stub, "langchainrust", workload, 50, 500, 1, {
        let result = llm
            .chat(vec![Message::human(prompt.to_string())], None)
            .await
            .unwrap();
        if tool {
            let calls = result.tool_calls.unwrap();
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].name(), TOOL_NAME);
            assert_eq!(
                serde_json::from_str::<Value>(calls[0].arguments()).unwrap()["expression"],
                "1+1"
            );
        } else {
            assert_eq!(result.content, "done");
        }
    });
    measure!(stub, "rig-core", workload, 50, 500, 1, {
        let mut request = CompletionRequest::new(prompt);
        if tool {
            request.tools.push(rig_spec.clone());
        }
        let result = model.call(request).await.unwrap();
        if tool {
            let mut calls = result.tool_calls();
            let call = calls.next().unwrap();
            assert_eq!(call.function.name.as_str(), TOOL_NAME);
            assert_eq!(call.function.arguments["expression"], "1+1");
            assert!(calls.next().is_none());
        } else {
            assert_eq!(result.text(), "done");
        }
    });
    measure!(stub, "swiftide", workload, 50, 500, 1, {
        let mut req = ChatCompletionRequest::from(vec![ChatMessage::new_user(prompt)]);
        if tool {
            req.tools_spec.insert(spec.clone());
        }
        let result = client.complete(&req).await.unwrap();
        if tool {
            let calls = result.tool_calls().unwrap();
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].name(), TOOL_NAME);
            assert_eq!(
                serde_json::from_str::<Value>(calls[0].args().unwrap()).unwrap()["expression"],
                "1+1"
            );
        } else {
            assert_eq!(result.message(), Some("done"));
        }
    });
}

async fn bench_lc_agent(base_url: &str, stub: &Stub, tool_calls: usize, iterations: usize) {
    stub.tool_calls.store(tool_calls, Ordering::Relaxed);
    let executor = AgentBuilder::new()
        .llm(lc_chat(base_url))
        .system("Use the calculator tool when needed.")
        .tool(Calculator::new())
        .max_iterations(tool_calls + 3)
        .build_executor()
        .unwrap();
    let workload = if tool_calls == 1 {
        "agent-1-tool"
    } else {
        "agent-5-tools"
    };
    measure!(
        stub,
        "langchainrust",
        workload,
        20,
        iterations,
        (tool_calls + 1),
        {
            assert_eq!(
                executor.invoke("compute 1+1".to_string()).await.unwrap(),
                "done"
            );
        }
    );
}

async fn bench_lc_rag(base_url: &str, stub: &Stub) {
    stub.tool_calls.store(0, Ordering::Relaxed);
    let pipeline = RAGPipelineBuilder::new()
        .llm(lc_chat(base_url))
        .retriever(BM25Retriever::new())
        .retrieve_k(5)
        .build()
        .unwrap();
    let docs: Vec<Document> = (0..100)
        .map(|i| Document::new(format!("document {i} about reranking and retrieval")))
        .collect();
    pipeline.index_documents(docs).await.unwrap();
    measure!(stub, "langchainrust", "rag-100-docs", 20, 200, 1, {
        let _ = pipeline.query("reranking").await.unwrap();
    });
}

#[tokio::main]
async fn main() {
    let compiler =
        std::process::Command::new(std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into()))
            .arg("--version")
            .output()
            .expect("probe rustc");
    assert!(compiler.status.success());
    eprintln!(
        "runtime rustc probe: {} os={} arch={} cpus={} debug_assertions={}",
        String::from_utf8_lossy(&compiler.stdout).trim(),
        std::env::consts::OS,
        std::env::consts::ARCH,
        std::thread::available_parallelism().map_or(0, usize::from),
        cfg!(debug_assertions)
    );
    for package in include_str!("../Cargo.lock").split("[[package]]").skip(1) {
        let name = package
            .lines()
            .find_map(|s| s.strip_prefix("name = "))
            .unwrap_or("")
            .trim_matches('"');
        if matches!(name, "langchainrust" | "rig-core" | "swiftide") {
            let version = package
                .lines()
                .find_map(|s| s.strip_prefix("version = "))
                .expect("package version");
            eprintln!("{name} {version}");
        }
    }
    let (base_url, stub) = start_stub().await;
    println!("framework,workload,p50_us,p95_us,p99_us,mean_us,n,requests");
    compare(&base_url, &stub, false).await;
    compare(&base_url, &stub, true).await;
    bench_lc_agent(&base_url, &stub, 1, 200).await;
    bench_lc_agent(&base_url, &stub, 5, 100).await;
    bench_lc_rag(&base_url, &stub).await;
}
