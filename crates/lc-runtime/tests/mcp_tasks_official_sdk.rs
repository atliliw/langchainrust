//! Interoperability with the real MCP TypeScript 2026-07-28 Tasks extension.
#![cfg(feature = "managed")]

use lc_runtime::{
    managed::{open, Action, Command},
    managed_mcp::ManagedMcpTask,
    mcp_tasks::{FileMcpTaskStore, HttpMcpTaskClient, McpTaskCoordinator},
    runs::RunService,
};
use serde_json::{json, Value};
use std::{path::Path, process::Stdio, sync::Arc, time::Duration};
use tokio::io::{AsyncBufReadExt, BufReader};

fn reopen(database: &Path, bindings: &Path, endpoint: &str) -> (RunService, String) {
    let store = Arc::new(FileMcpTaskStore::new(bindings.to_path_buf()).unwrap());
    let client = Arc::new(HttpMcpTaskClient::new(endpoint).with_create_tool("review", json!({})));
    let coordinator = Arc::new(McpTaskCoordinator::new(store, client));
    let task = ManagedMcpTask::new(coordinator, "fixture-tenant", "fixture-sdk", 20);
    let binding = task.task_key("review-run");
    (open(database, task).unwrap(), binding)
}

#[tokio::test]
#[ignore = "requires Node.js and the independently installed official MCP server SDK"]
async fn official_mcp_task_waits_for_an_answer_across_worker_restart() {
    if let Ok(phase) = std::env::var("LC_OFFICIAL_MCP_PHASE") {
        let endpoint = std::env::var("LC_OFFICIAL_MCP_ENDPOINT").unwrap();
        let storage = std::env::var_os("LC_OFFICIAL_MCP_STORAGE").unwrap();
        run_worker_phase(Path::new(&storage), &endpoint, &phase).await;
        return;
    }
    let server_fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/official_sdk/mcp_tasks_server.mjs");
    let sdk_home = std::env::var_os("MCP_TASKS_SDK_HOME")
        .expect("set MCP_TASKS_SDK_HOME to the npm installation prefix");
    let mut sdk = tokio::process::Command::new("node");
    sdk.arg(server_fixture)
        .env("MCP_TASKS_SDK_HOME", sdk_home)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .kill_on_drop(true);
    let mut sdk = sdk.spawn().expect("start official MCP SDK server");
    let output = sdk.stdout.take().unwrap();
    let mut lines = BufReader::new(output).lines();
    let base = tokio::time::timeout(Duration::from_secs(15), lines.next_line())
        .await
        .expect("SDK startup timeout")
        .unwrap()
        .expect("SDK server exited before printing port");
    assert!(base.starts_with("http://127.0.0.1:"));
    let endpoint = format!("{base}/mcp");
    let storage = tempfile::tempdir().unwrap();
    for phase in ["admit", "answer"] {
        let mut worker = tokio::process::Command::new(std::env::current_exe().unwrap());
        worker
            .args([
                "--ignored",
                "--exact",
                "official_mcp_task_waits_for_an_answer_across_worker_restart",
            ])
            .env("LC_OFFICIAL_MCP_PHASE", phase)
            .env("LC_OFFICIAL_MCP_ENDPOINT", &endpoint)
            .env("LC_OFFICIAL_MCP_STORAGE", storage.path())
            .kill_on_drop(true);
        let result = tokio::time::timeout(Duration::from_secs(20), worker.output())
            .await
            .expect("worker process timed out")
            .expect("spawn worker process");
        assert!(
            result.status.success(),
            "worker {phase} failed:\n{}\n{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr),
        );
    }

    let stats: Value = reqwest::get(format!("{base}/counts"))
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(stats, json!({"toolCalls": 1, "answersObserved": 1}));
}

async fn run_worker_phase(storage: &Path, endpoint: &str, phase: &str) {
    let database = storage.join("queue.sqlite");
    let bindings = storage.join("bindings");
    let run = "review-run";
    let (worker, binding_key) = reopen(&database, &bindings, endpoint);
    let marker = storage.join("approval.json");
    if phase == "admit" {
        worker
            .submit_with_id(run.into(), "review".into())
            .await
            .unwrap();

        let question = tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                worker
                    .process_one()
                    .await
                    .expect("run can poll official SDK");
                let view = worker.managed_view(run, None).await.unwrap();
                if view.awaiting_answer {
                    break view;
                }
                assert_ne!(
                    view.status,
                    "completed",
                    "unexpected terminal run: {:?}",
                    worker.inspect(run).await.unwrap()
                );
                tokio::time::sleep(Duration::from_millis(15)).await;
            }
        })
        .await
        .expect("official SDK task never requested input");
        assert_eq!(question.key.as_deref(), Some("approval"));
        std::fs::write(
            marker,
            serde_json::to_vec(&(binding_key, question.generation)).unwrap(),
        )
        .unwrap();
        return;
    }

    assert_eq!(phase, "answer");
    let (saved_binding, saved_generation): (String, u64) =
        serde_json::from_slice(&std::fs::read(marker).unwrap()).unwrap();
    assert_eq!(binding_key, saved_binding);
    let recovered = worker.managed_view(run, None).await.unwrap();
    assert_eq!(recovered.generation, saved_generation);
    assert!(recovered.awaiting_answer);
    worker.command(run, None, Command {
        id: "approve-after-restart".into(),
        expected: recovered.version,
        action: Action::Answer {
            generation: recovered.generation,
            key: "approval".into(),
            value: json!({"action":"accept","content":{"code":"approved-via-official-sdk"}}),
        },
    }).await.unwrap();
    let final_view = tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            worker
                .process_one()
                .await
                .expect("reopened worker can observe SDK task");
            let result = worker.inspect(run).await.unwrap().unwrap();
            if result["status"] != "paused" && result["status"] != "running" {
                break result;
            }
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
    })
    .await
    .expect("official SDK task didn't complete");
    assert_eq!(final_view["status"], "succeeded", "{final_view:#}");
    let output: Value = serde_json::from_str(final_view["output"].as_str().unwrap()).unwrap();
    assert_eq!(output["content"][0]["text"], "approved-via-official-sdk");
}
