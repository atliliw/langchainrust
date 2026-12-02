//! Integration tests for the `lc` binary. These are tracked by git (unlike
//! `crates/lc/tests/`, which is gitignored).

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

/// A unique scratch directory under the system temp dir.
fn scratch(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!("lc-cli-test-{tag}-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_lc"))
}

#[test]
fn help_lists_all_subcommands() {
    let out = bin().arg("--help").output().unwrap();
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    for sub in ["init", "run", "serve", "eval"] {
        assert!(text.contains(sub), "--help should mention `{sub}`");
    }
}

#[test]
fn init_creates_project_files() {
    let dir = scratch("init");
    let out = bin()
        .args(["init", dir.to_str().unwrap(), "--template", "agent"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "init failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    for f in ["Cargo.toml", "src/main.rs", ".env.example", "README.md"] {
        assert!(dir.join(f).exists(), "missing {f}");
    }
}

#[test]
fn init_chat_template_uses_openai_chat() {
    let dir = scratch("chat");
    let out = bin()
        .args(["init", dir.to_str().unwrap(), "--template", "chat"])
        .output()
        .unwrap();
    assert!(out.status.success());
    let main = std::fs::read_to_string(dir.join("src/main.rs")).unwrap();
    assert!(
        main.contains("OpenAIChat"),
        "chat template body should reference OpenAIChat"
    );
}

#[test]
fn init_rejects_non_empty_directory() {
    let dir = scratch("nonempty");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("keep.txt"), "x").unwrap();

    let out = bin()
        .args(["init", dir.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        !out.status.success(),
        "init must refuse to overwrite a non-empty directory"
    );
    assert!(
        dir.join("keep.txt").exists(),
        "existing file must not be removed"
    );
}

#[test]
fn eval_writes_report() {
    let dir = scratch("eval");
    std::fs::create_dir_all(&dir).unwrap();
    let ds = dir.join("dataset.jsonl");
    std::fs::write(
        &ds,
        "{\"input\":\"q\",\"expected\":\"42\",\"actual\":\"42\"}\n\
         {\"input\":\"q2\",\"expected\":\"42\",\"actual\":\"43\"}\n",
    )
    .unwrap();

    let out = bin()
        .env_remove("OPENAI_API_KEY")
        .args([
            "eval",
            "--dataset",
            ds.to_str().unwrap(),
            "--output",
            dir.join("report.json").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "eval failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let report = std::fs::read_to_string(dir.join("report.json")).unwrap();
    assert!(report.contains("\"total\": 2"));
    assert!(report.contains("\"passed\": 1"), "report: {report}");
    assert!(report.contains("\"input\": \"q\""));
}

#[test]
fn eval_validates_and_reports_the_actual_scorer() {
    let dir = scratch("scorer");
    std::fs::create_dir_all(&dir).unwrap();
    let dataset = dir.join("dataset.jsonl");
    let report = dir.join("report.json");
    std::fs::write(
        &dataset,
        "{\"input\":\"q\",\"expected\":\"hello\",\"actual\":\"hallo\"}\n",
    )
    .unwrap();
    let mut scores = Vec::new();
    for scorer in ["exact", "distance"] {
        let out = bin()
            .env("OPENAI_API_KEY", "test")
            .args([
                "eval",
                "--dataset",
                dataset.to_str().unwrap(),
                "--output",
                report.to_str().unwrap(),
                "--scorer",
                scorer,
            ])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let value: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&report).unwrap()).unwrap();
        assert_eq!(value["scorer"], scorer);
        scores.push(value["rows"][0]["score"].as_f64().unwrap());
    }
    assert_ne!(scores[0], scores[1]);
    std::fs::write(&report, "keep").unwrap();
    let out = bin()
        .env_remove("OPENAI_API_KEY")
        .args([
            "eval",
            "--dataset",
            dataset.to_str().unwrap(),
            "--output",
            report.to_str().unwrap(),
            "--scorer",
            "distnace",
        ])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let error = String::from_utf8_lossy(&out.stderr);
    assert!(error.contains("exact") && error.contains("distance"));
    assert_eq!(std::fs::read_to_string(report).unwrap(), "keep");
}

#[test]
fn eval_missing_prediction_reports_dataset_line_and_remedies() {
    let dir = scratch("missing-prediction");
    std::fs::create_dir_all(&dir).unwrap();
    let dataset = dir.join("dataset.jsonl");
    std::fs::write(&dataset, "{\"input\":\"q\",\"expected\":\"a\",\"actual\":\"a\"}\n\n{\"input\":\"q2\",\"expected\":\"b\"}\n").unwrap();
    let out = bin()
        .env_remove("OPENAI_API_KEY")
        .args([
            "eval",
            "--dataset",
            dataset.to_str().unwrap(),
            "--output",
            dir.join("report.json").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let error = String::from_utf8_lossy(&out.stderr);
    assert!(
        error.contains("line 3") && error.contains("actual") && error.contains("credentials"),
        "{error}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn eval_mixed_dataset_calls_model_only_for_missing_predictions() {
    use axum::{routing::post, Json, Router};
    use std::sync::Arc;
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = calls.clone();
    let app = Router::new().route("/v1/chat/completions", post(move || {
        let counter = counter.clone();
        async move {
            counter.fetch_add(1, Ordering::SeqCst);
            Json(serde_json::json!({"id":"test", "object":"chat.completion", "created":0, "model":"test", "choices":[{"index":0,"message":{"role":"assistant","content":"b"},"finish_reason":"stop"}]}))
        }
    }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let dir = scratch("mixed");
    std::fs::create_dir_all(&dir).unwrap();
    let dataset = dir.join("dataset.jsonl");
    std::fs::write(&dataset, "{\"input\":\"q\",\"expected\":\"a\",\"actual\":\"a\"}\n{\"input\":\"q2\",\"expected\":\"b\"}\n{\"input\":\"q3\",\"expected\":\"b\"}\n").unwrap();
    let output = bin()
        .env("OPENAI_API_KEY", "test")
        .env("OPENAI_BASE_URL", format!("http://{addr}/v1"))
        .args([
            "eval",
            "--dataset",
            dataset.to_str().unwrap(),
            "--output",
            dir.join("report.json").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    server.abort();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    let report: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("report.json")).unwrap()).unwrap();
    assert_eq!(report["passed"], 3);
}

#[test]
fn init_validates_options_and_scaffolds_all_templates() {
    for template in ["chat", "agent", "rag"] {
        let dir = scratch(template);
        let out = bin()
            .args(["init", dir.to_str().unwrap(), "--template", template])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains(template) && stdout.contains("openai"));
        let main = std::fs::read_to_string(dir.join("src/main.rs")).unwrap();
        assert!(main.contains("OpenAIChat"));
        assert!(std::fs::read_to_string(dir.join(".env.example"))
            .unwrap()
            .contains("OPENAI_API_KEY"));
        assert!(main.contains(match template {
            "chat" => "Minimal chat",
            "agent" => "AgentBuilder",
            _ => "RAGPipelineBuilder",
        }));
    }
    for (option, value, valid) in [
        ("--template", "agnet", "agent"),
        ("--provider", "ollama", "openai"),
    ] {
        let dir = scratch(value);
        let out = bin()
            .args(["init", dir.to_str().unwrap(), option, value])
            .output()
            .unwrap();
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stderr).contains(valid));
        assert!(!dir.exists());
    }
    let dir = scratch("default");
    let out = bin()
        .args(["init", dir.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(out.status.success());
    assert!(std::fs::read_to_string(dir.join("src/main.rs"))
        .unwrap()
        .contains("AgentBuilder"));
}
