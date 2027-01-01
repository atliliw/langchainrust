use super::ClaudeCodeTask;
use crate::managed::{open, Action, Command};
use lc_agents::durable::RunEventKind;
use std::{path::Path, time::Duration};
use tokio::time::{sleep, timeout};

async fn revise(
    task: impl super::ManagedTask,
    dir: &Path,
    started: impl std::future::Future<Output = ()>,
    input: &str,
    goal: Action,
) -> Vec<String> {
    let service = std::sync::Arc::new(open(dir.join("managed.sqlite"), task).unwrap());
    let run = service.submit(input.to_owned()).await.unwrap();
    let worker = service.clone();
    let mut attempt = tokio::spawn(async move { worker.process_one().await });
    tokio::select! {
        _ = &mut attempt => {
            let events = service.events(&run).await.unwrap();
            panic!("worker stopped before intervention: {:?}",events.last().map(|e| &e.event));
        }
        result = timeout(Duration::from_secs(125), started) => result.unwrap(),
    }
    assert!(
        !attempt.is_finished(),
        "original generation already completed"
    );
    let receipt = service
        .command(
            &run,
            None,
            Command {
                id: "revision".into(),
                expected: 0,
                action: goal,
            },
        )
        .await
        .unwrap();
    assert_eq!(receipt.version, 1);
    if dir.join("counter").exists() {
        std::fs::write(dir.join("release"), "").unwrap();
    }
    timeout(Duration::from_secs(15), attempt)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    timeout(Duration::from_secs(120), service.process_one())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(service.managed_view(&run, None).await.unwrap().version, 1);
    service
        .events(&run)
        .await
        .unwrap()
        .into_iter()
        .filter_map(|event| match event.event {
            RunEventKind::RunFinished { output, .. } => Some(output),
            _ => None,
        })
        .collect()
}

#[tokio::test]
#[ignore = "set LC_TEST_NODE to the Node executable for the process fixture"]
async fn claude_code_replaces_in_flight_generation_in_the_same_managed_run() {
    let dir = tempfile::tempdir().unwrap();
    let executable = std::env::var_os("LC_TEST_NODE").expect("LC_TEST_NODE");
    let mut task = ClaudeCodeTask::new(executable, dir.path()).unwrap();
    let script = dir.path().join("claude-fixture.cjs");
    std::fs::write(
        &script,
        r#"
const fs = require('node:fs');
const assert = require('node:assert/strict');
const args = process.argv.slice(2);
assert(args.includes('--no-session-persistence'));
assert(args.includes('--strict-mcp-config'));
assert.equal(args[args.indexOf('--tools') + 1], '');
const payload = fs.readFileSync(0, 'utf8');
if (!payload.includes('REVISED_ANSWER')) {
    fs.writeFileSync('started', String(process.pid));
    setTimeout(() => console.log(JSON.stringify({
        type: 'result', subtype: 'success', is_error: false, result: 'obsolete'
    })), 30000);
} else {
    assert(payload.includes('INITIAL_TASK'));
    console.log(JSON.stringify({
        type: 'result', subtype: 'success', is_error: false, result: 'REVISED_ANSWER'
    }));
}
"#,
    )
    .unwrap();
    task.test_script = Some(script);
    let marker = dir.path().join("started");
    let started = async {
        while !marker.exists() {
            sleep(Duration::from_millis(20)).await;
        }
    };
    let outputs = revise(
        task,
        dir.path(),
        started,
        "INITIAL_TASK",
        Action::Revise {
            text: "REVISED_ANSWER".into(),
        },
    )
    .await;
    assert_eq!(outputs, ["REVISED_ANSWER"]);
}

#[tokio::test]
#[ignore = "requires LC_TEST_NODE"]
async fn claude_code_process_receipt_survives_unsuccessful_exit() {
    let dir = tempfile::tempdir().unwrap();
    let node = std::env::var_os("LC_TEST_NODE").unwrap();
    let script = dir.path().join("failed.cjs");
    std::fs::write(
        &script,
        r#"
const prompt = require('node:fs').readFileSync(0, 'utf8');
const failed = prompt.includes('FAILED');
console.log(JSON.stringify({
    type: prompt.includes('PARTIAL') ? 'progress' : 'result',
    subtype: failed ? 'error_during_execution' : 'success',
    is_error: failed, total_cost_usd: 0.125, result: 'must not publish'
}));
if (!prompt.includes('ZERO_EXIT')) process.exitCode = 9;
"#,
    )
    .unwrap();
    let budget = Arc::new(lc_core::router_llm::RunBudget::new(1.0).unwrap());
    let mut task = ClaudeCodeTask::new(node, dir.path())
        .unwrap()
        .with_run_budget(budget.clone());
    task.test_script = Some(script);
    let service = open(dir.path().join("receipts.sqlite"), task).unwrap();
    for input in ["FAILED", "FAILED ZERO_EXIT", "NONZERO", "PARTIAL"] {
        let id = service.submit(input.into()).await.unwrap();
        service.process_one().await.unwrap();
        let events = service.events(&id).await.unwrap();
        assert!(events
            .iter()
            .any(|event| matches!(&event.event, RunEventKind::RunFailed { .. })));
        assert!(!events
            .iter()
            .any(|event| matches!(&event.event, RunEventKind::RunFinished { .. })));
    }
    assert_eq!(budget.spent_usd(), 0.375);
    let pending = budget.pending();
    assert_eq!(pending.len(), 1);
    assert_eq!(pending[0].1, 0.25);
}

#[tokio::test]
#[ignore = "requires an authenticated local Claude Code installation and makes model requests"]
async fn claude_code_live_revision() {
    let dir = tempfile::tempdir().unwrap();
    let executable = std::env::var_os("LC_TEST_CLAUDE_CODE").expect("LC_TEST_CLAUDE_CODE");
    let task = ClaudeCodeTask::new(executable, dir.path()).unwrap();
    let dispatched = task.dispatched.clone();
    let outputs = revise(
        task,
        dir.path(),
        async {
            dispatched.notified().await;
            sleep(Duration::from_millis(650)).await;
        },
        "Write a detailed, 1000-word technical explanation of how a calendar works.",
        Action::Revise {
            text:
                "Supersede the original request. Reply with exactly this token: LC_CURRENT_GOAL_38"
                    .into(),
        },
    )
    .await;
    assert_eq!(outputs.len(), 1);
    assert_eq!(outputs[0].trim(), "LC_CURRENT_GOAL_38");
}

async fn exercise_effects(live: bool) {
    use super::ClaudeOperation;
    let dir = tempfile::tempdir().unwrap();
    let node = std::path::PathBuf::from(std::env::var_os("LC_TEST_NODE").unwrap());
    let program = if live {
        std::path::PathBuf::from(std::env::var_os("LC_TEST_CLAUDE_CODE").unwrap())
    } else {
        node.clone()
    };
    let file = dir.path().join("output.txt");
    std::fs::write(&file, "start").unwrap();
    let mut task = ClaudeCodeTask::new(program, dir.path()).unwrap();
    if !live {
        let script = dir.path().join("fixture.cjs");
        std::fs::write(
            &script,
            r#"
const input = require('fs').readFileSync(0, 'utf8');
const revised = input.includes('REVISED_38');
const operations = ['mark', 'count', revised ? 'new_end' : 'old_end'];
console.log(JSON.stringify({type:'result', subtype:'success', is_error:false,
    result:JSON.stringify({operations,answer:revised ? 'REVISED_38' : 'OLD'})}));
"#,
        )
        .unwrap();
        task.test_script = Some(script);
    }
    for (name, text) in [
        ("mark", "-once"),
        ("old_end", "-stale"),
        ("new_end", "-new"),
    ] {
        task = task
            .with_operation(
                name,
                ClaudeOperation::Append {
                    path: "output.txt".into(),
                    text: text.into(),
                },
            )
            .unwrap();
    }
    let script = r#"
const fs = require('fs');
fs.appendFileSync('counter','1');
const timer = setInterval(() => {
    if (fs.existsSync('release')) clearInterval(timer);
}, 20);
setTimeout(() => process.exit(2), 10000).unref();
"#;
    task = task
        .with_operation(
            "count",
            ClaudeOperation::Command {
                program: node,
                args: vec!["-e".into(), script.into()],
            },
        )
        .unwrap();
    let counter = dir.path().join("counter");
    let started = async {
        while !counter.exists() {
            sleep(Duration::from_millis(20)).await;
        }
    };
    let outputs = revise(task, dir.path(), started,
        "Select mark, count, old_end in order and set answer to OLD.",
        Action::Append { text: "Replace the entire plan. Select mark, count, new_end in order and set answer to exactly REVISED_38.".into() }).await;
    assert_eq!(outputs, ["REVISED_38"]);
    assert_eq!(std::fs::read_to_string(counter).unwrap(), "1");
    assert_eq!(std::fs::read_to_string(file).unwrap(), "start-once-new");
}

#[tokio::test]
#[ignore = "requires LC_TEST_NODE"]
async fn claude_code_effects_fixture() {
    exercise_effects(false).await;
}

#[tokio::test]
#[ignore = "requires LC_TEST_NODE and authenticated LC_TEST_CLAUDE_CODE"]
async fn claude_code_effects_live() {
    exercise_effects(true).await;
}

#[tokio::test]
async fn claude_code_checks_the_whole_plan_and_blocks_unknown_effects() {
    use super::{ClaudeOperation, ManagedTask, Next, Step};
    struct Probe(ClaudeCodeTask);
    #[async_trait::async_trait]
    impl ManagedTask for Probe {
        async fn step(&self, step: Step) -> Result<Next, String> {
            let invalid = r#"{"operations":["write","unapproved"],"answer":"bad"}"#;
            assert!(self.0.apply_plan(&step, invalid).await.is_err());
            let file = self.0.workdir.join("test.txt");
            assert_eq!(std::fs::read_to_string(&file).unwrap(), "original");
            let valid = r#"{"operations":["write","alias"],"answer":"done"}"#;
            self.0.apply_plan(&step, valid).await?;
            assert_eq!(std::fs::read_to_string(&file).unwrap(), "original-once");
            let params = serde_json::to_value(&self.0.operations["pending"]).unwrap();
            use sha2::{Digest, Sha256};
            let key = format!("claude:{:x}", Sha256::digest(params.to_string().as_bytes()));
            step.reserve(&key, &params).await?;
            let pending = r#"{"operations":["pending"],"answer":"bad"}"#;
            assert!(self.0.apply_plan(&step, pending).await.is_err());
            assert_eq!(std::fs::read_to_string(&file).unwrap(), "original-once");
            Err("unresolved".into())
        }
    }
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("test.txt"), "original").unwrap();
    let mut task = ClaudeCodeTask::new(std::env::current_exe().unwrap(), dir.path()).unwrap();
    for (name, text) in [
        ("write", "-once"),
        ("alias", "-once"),
        ("pending", "-unknown"),
    ] {
        task = task
            .with_operation(
                name,
                ClaudeOperation::Append {
                    path: "test.txt".into(),
                    text: text.into(),
                },
            )
            .unwrap();
    }
    let service = open(dir.path().join("run.sqlite"), Probe(task)).unwrap();
    let id = service.submit("test".into()).await.unwrap();
    service.process_one().await.unwrap();
    let view = service.managed_view(&id, None).await.unwrap();
    assert_eq!(view.unresolved_operations.len(), 1);
    assert_eq!(
        std::fs::read_to_string(dir.path().join("test.txt")).unwrap(),
        "original-once"
    );
}

use lc_agents::{ApprovalDecision, ApprovalHandler, ToolCallContext};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};

struct Review {
    allowed: Vec<Value>,
    seen: Mutex<Vec<Value>>,
}

#[async_trait::async_trait]
impl ApprovalHandler for Review {
    async fn approve(&self, ctx: &ToolCallContext) -> ApprovalDecision {
        let op = &ctx.arguments["operation"];
        self.seen.lock().unwrap().push(ctx.arguments.clone());
        if self.allowed.contains(op) {
            ApprovalDecision::Allow
        } else if op["Command"]["args"] == json!(["count.cjs", "report.txt"]) {
            let mut arguments = ctx.arguments.clone();
            arguments["operation"]["Command"]["args"] = json!(["count.cjs"]);
            ApprovalDecision::Modify {
                arguments,
                note: "remove unexpected report argument".into(),
            }
        } else if op["Append"]["text"] == "rewrite" {
            let mut arguments = ctx.arguments.clone();
            arguments["operation"]["Append"]["text"] = json!("approved");
            ApprovalDecision::Modify {
                arguments,
                note: "correct content".into(),
            }
        } else {
            ApprovalDecision::Deny {
                reason: format!("outside fixture policy: {op}"),
            }
        }
    }
}

#[tokio::test]
#[ignore = "requires LC_TEST_NODE and an authenticated LC_TEST_CLAUDE_CODE"]
async fn claude_dynamic_live_append() {
    let dir = tempfile::tempdir().unwrap();
    let node = std::path::PathBuf::from(std::env::var_os("LC_TEST_NODE").unwrap());
    let file = dir.path().join("report.txt");
    std::fs::write(&file, "start").unwrap();
    std::fs::write(dir.path().join("notes.txt"), "untouched").unwrap();
    std::fs::write(
        dir.path().join("count.cjs"),
        r#"
const fs = require('node:fs');
fs.appendFileSync('counter', '1');
const timer = setInterval(() => {
    if (fs.existsSync('release')) clearInterval(timer);
}, 20);
setTimeout(() => process.exit(2), 10000).unref();
"#,
    )
    .unwrap();
    let file = file.canonicalize().unwrap();
    let review = Arc::new(Review {
        allowed: vec![
            json!({"Append":{"path":file,"text":"-once"}}),
            json!({"Command":{"program":node.canonicalize().unwrap(),"args":["count.cjs"]}}),
            json!({"Append":{"path":file,"text":"-new"}}),
        ],
        seen: Default::default(),
    });
    let task = ClaudeCodeTask::new(std::env::var_os("LC_TEST_CLAUDE_CODE").unwrap(), dir.path())
        .unwrap()
        .with_approval(review.clone())
        .unwrap();
    let input = format!("Files are report.txt and notes.txt. Choose the report, append exactly the five characters \"-once\" (no whitespace), then use Node at {} to run the counting script count.cjs with a single argument (args must be [\"count.cjs\"], the script takes no report path). Then append exactly \"-old\" to the report. Set answer to OLD.", node.to_string_lossy().replace('\\', "/"));
    let counter = dir.path().join("counter");
    let started = async {
        while !counter.exists() {
            sleep(Duration::from_millis(20)).await;
        }
    };
    let outputs = revise(task,dir.path(),started,&input,Action::Append {
        text:"Repeat the plan including the original first append and counting command. Change only the final append from \"-old\" to \"-new\" (four characters, no whitespace). Set answer to exactly CURRENT_38.".into()
    }).await;
    assert_eq!(outputs, ["CURRENT_38"]);
    assert_eq!(std::fs::read_to_string(counter).unwrap(), "1");
    assert_eq!(std::fs::read_to_string(file).unwrap(), "start-once-new");
    assert_eq!(
        std::fs::read_to_string(dir.path().join("notes.txt")).unwrap(),
        "untouched"
    );
    let seen = review.seen.lock().unwrap();
    let seen: Vec<_> = seen
        .iter()
        .filter(|ctx| review.allowed.contains(&ctx["operation"]))
        .collect();
    assert_eq!(seen.len(), 5);
    for (ctx, index) in seen.iter().zip([0, 1, 0, 1, 2]) {
        assert_eq!(ctx["operation"], review.allowed[index]);
        assert_eq!(ctx["run_id"], seen[0]["run_id"]);
    }
    assert_eq!(seen[1]["revision"], 0);
    assert_eq!(seen[2]["revision"], 1);
}

#[tokio::test]
async fn claude_dynamic_denial_rewrite_and_replay() {
    use super::{ManagedTask, Next, Step};
    struct Probe(ClaudeCodeTask);
    #[async_trait::async_trait]
    impl ManagedTask for Probe {
        async fn step(&self, step: Step) -> Result<Next, String> {
            let plan = |text: &str| {
                json!({"operations":[{"Append":{"path":"report.txt","text":text}}],"answer":"done"})
                    .to_string()
            };
            let invalid = json!({
                "operations":[
                    {"Append":{"path":"report.txt","text":"approved"}},
                    {"Command":{"program":self.0.executable,"args":["invalid\0arg"]}}
                ],
                "answer":"bad"
            });
            assert!(self
                .0
                .apply_plan(&step, &invalid.to_string())
                .await
                .is_err());
            assert_eq!(
                std::fs::read_to_string(self.0.workdir.join("report.txt")).unwrap(),
                ""
            );
            assert!(self.0.apply_plan(&step, &plan("denied")).await.is_err());
            assert!(step.unresolved_operations().await?.is_empty());
            self.0.apply_plan(&step, &plan("rewrite")).await?;
            self.0.apply_plan(&step, &plan("approved")).await
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("report.txt");
    std::fs::write(&file, "").unwrap();
    let review = Arc::new(Review {
        allowed: vec![json!({"Append":{"path":file.canonicalize().unwrap(),"text":"approved"}})],
        seen: Default::default(),
    });
    let task = ClaudeCodeTask::new(std::env::current_exe().unwrap(), dir.path())
        .unwrap()
        .with_approval(review.clone())
        .unwrap();
    let service = open(dir.path().join("test.sqlite"), Probe(task)).unwrap();
    let id = service.submit("test".into()).await.unwrap();
    service.process_one().await.unwrap();
    assert!(service.events(&id).await.unwrap().iter().any(
        |event| matches!(&event.event,RunEventKind::RunFinished{output,..} if output=="done")
    ));
    assert_eq!(std::fs::read_to_string(file).unwrap(), "approved");
    let seen = review.seen.lock().unwrap();
    assert_eq!(seen[1]["operation"]["Append"]["text"], "rewrite");
    assert_eq!(seen[2]["operation"]["Append"]["text"], "approved");
}

#[tokio::test]
async fn claude_dynamic_change_while_awaiting_approval() {
    use super::{ManagedTask, Next, Step};
    struct Pending(Arc<tokio::sync::Notify>);
    #[async_trait::async_trait]
    impl ApprovalHandler for Pending {
        async fn approve(&self, ctx: &ToolCallContext) -> ApprovalDecision {
            if ctx.arguments["revision"] == 0 {
                self.0.notify_one();
                std::future::pending().await
            } else {
                ApprovalDecision::Allow
            }
        }
    }
    struct Probe(ClaudeCodeTask);
    #[async_trait::async_trait]
    impl ManagedTask for Probe {
        async fn step(&self, step: Step) -> Result<Next, String> {
            let text = if step.version == 0 {
                "obsolete"
            } else {
                "current"
            };
            let plan =
                json!({"operations":[{"Append":{"path":"report.txt","text":text}}],"answer":text});
            self.0.apply_plan(&step, &plan.to_string()).await
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("report.txt");
    std::fs::write(&file, "").unwrap();
    let ready = Arc::new(tokio::sync::Notify::new());
    let task = ClaudeCodeTask::new(std::env::current_exe().unwrap(), dir.path())
        .unwrap()
        .with_approval(Arc::new(Pending(ready.clone())))
        .unwrap();
    let outputs = revise(
        Probe(task),
        dir.path(),
        ready.notified(),
        "initial",
        Action::Append {
            text: "change".into(),
        },
    )
    .await;
    assert_eq!(outputs, ["current"]);
    assert_eq!(std::fs::read_to_string(file).unwrap(), "current");
}

use crate::managed::correction::{CorrectionLoop, Verdict, Verifier};
use crate::managed::Step;

struct CheckSum(std::path::PathBuf);

#[async_trait::async_trait]
impl Verifier for CheckSum {
    async fn verify(&self, _: &Step, _: &str) -> Result<Verdict, String> {
        let result = tokio::process::Command::new(std::env::var_os("LC_TEST_NODE").unwrap())
            .current_dir(&self.0)
            .args([
                "-e",
                "process.exit(require('./sum.cjs')(2,3) === 5 ? 0 : 7)",
            ])
            .kill_on_drop(true)
            .status()
            .await
            .map_err(|e| e.to_string())?;
        let source = std::fs::read(self.0.join("sum.cjs")).unwrap();
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.0.join("checks"))
            .and_then(|mut f| {
                std::io::Write::write_all(&mut f, if result.success() { b"P" } else { b"F" })
            })
            .unwrap();
        match result.code() {
            Some(7) => Ok(Verdict::Repair("sum(2,3) returned -1, expected 5.".into())),
            Some(0) => {
                use sha2::{Digest, Sha256};
                Ok(Verdict::Passed {
                    resource: format!("{:x}", Sha256::digest(source)),
                    evidence: "checks:sum(2,3)=5".into(),
                })
            }
            _ => Err("verifier infrastructure error".into()),
        }
    }
}

#[tokio::test]
#[ignore = "requires LC_TEST_NODE and an authenticated LC_TEST_CLAUDE_CODE"]
async fn correction_live_repairs_code_after_worker_reopen() {
    use super::ClaudeOperation;
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::write(root.join("sum.cjs"), "module.exports=(a,b)=>a-b").unwrap();
    std::fs::write(root.join("marker"), "").unwrap();
    let reopen = || {
        let task = ClaudeCodeTask::new(std::env::var_os("LC_TEST_CLAUDE_CODE").unwrap(), root)
            .unwrap()
            .with_operation(
                "mark",
                ClaudeOperation::Append {
                    path: "marker".into(),
                    text: "1".into(),
                },
            )
            .unwrap()
            .with_operation(
                "fix_addition",
                ClaudeOperation::Replace {
                    path: "sum.cjs".into(),
                    text: "module.exports=(a,b)=>a+b".into(),
                },
            )
            .unwrap()
            .with_correction(
                CorrectionLoop::new("sum-v1", 1, Arc::new(CheckSum(root.into()))).unwrap(),
            );
        open(root.join("db"), task).unwrap()
    };
    let first = reopen();
    let id=first.submit("Check the sum implementation. On the first attempt choose only mark, answer FIRST. If failed_check is present choose fix_addition, answer VERIFIED_38.".into()).await.unwrap();
    first.process_one().await.unwrap();
    assert_eq!(std::fs::read_to_string(root.join("checks")).unwrap(), "F");
    assert!(first
        .events(&id)
        .await
        .unwrap()
        .iter()
        .all(|e| !matches!(e.event, RunEventKind::RunFinished { .. })));
    drop(first);
    let second = reopen();
    assert_eq!(second.process_one().await.unwrap(), Some(id.clone()));
    let events = second.events(&id).await.unwrap();
    assert!(
        events.iter().any(
            |e| matches!(&e.event,RunEventKind::RunFinished{output,..} if output=="VERIFIED_38")
        ),
        "{:?}",
        events.last()
    );
    assert_eq!(std::fs::read_to_string(root.join("checks")).unwrap(), "FP");
    assert_eq!(std::fs::read_to_string(root.join("marker")).unwrap(), "1");
    assert!(second.evidence_report(&id).await.unwrap().is_some());
}

#[tokio::test]
#[ignore = "requires LC_TEST_NODE and an authenticated LC_TEST_CLAUDE_CODE"]
async fn correction_live_dynamic_code() {
    exercise_dynamic_repair(false).await;
}

#[cfg(feature = "managed-postgres")]
#[tokio::test]
#[ignore = "requires isolated PostgreSQL, Node and authenticated Claude Code"]
async fn correction_postgres_live_dynamic_code() {
    exercise_dynamic_repair(true).await;
}

async fn exercise_dynamic_repair(postgres: bool) {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let file = root.join("sum.cjs");
    std::fs::write(&file, "module.exports=(a,b)=>a-b").unwrap();
    let review = Arc::new(Review {
        allowed: ["module.exports=(a,b)=>a+b", "module.exports=(a,b)=>a+b;"]
            .iter()
            .map(|text| json!({"Replace":{"path":file.canonicalize().unwrap(),"text":text}}))
            .collect(),
        seen: Default::default(),
    });
    let task = ClaudeCodeTask::new(std::env::var_os("LC_TEST_CLAUDE_CODE").unwrap(), root)
        .unwrap()
        .with_approval(review.clone())
        .unwrap()
        .with_correction(
            CorrectionLoop::new("sum-v2", 1, Arc::new(CheckSum(root.into()))).unwrap(),
        );
    let input = "The existing file sum.cjs contains exactly module.exports=(a,b)=>a-b . First request an independent check by returning empty operations and answer FIRST. Only if failed_check is present, infer the correct operator from the diagnostic, Replace sum.cjs changing just that single operator, keep the exact formatting, no spaces or newline. Answer FIXED.";
    if postgres {
        #[cfg(feature = "managed-postgres")]
        {
            use crate::managed::postgres::{Phase, PostgresService};
            let pool = sqlx::PgPool::connect(&std::env::var("LC_TEST_POSTGRES_URL").unwrap())
                .await
                .unwrap();
            let owner = lc_core::Principal::new("test", "operator");
            let ns = format!(
                "correction-live-{}-{}",
                std::process::id(),
                crate::managed::now()
            );
            let service = PostgresService::open(pool, &ns, "correction", "v1", 1, task)
                .await
                .unwrap();
            service.submit(&owner, "job", input).await.unwrap();
            service.process_one().await.unwrap();
            assert_eq!(
                service.view(&owner, "job").await.unwrap().phase,
                Phase::Waiting
            );
            assert!(service
                .completion_report(&owner, "job")
                .await
                .unwrap()
                .is_none());
            service.process_one().await.unwrap();
            let view = service.view(&owner, "job").await.unwrap();
            assert_eq!(view.phase, Phase::Succeeded);
            assert_eq!(view.outcome.as_deref(), Some("FIXED"));
            assert!(service
                .completion_report(&owner, "job")
                .await
                .unwrap()
                .is_some());
            assert_eq!(review.seen.lock().unwrap().len(), 1);
            assert_eq!(std::fs::read_to_string(root.join("checks")).unwrap(), "FP");
            return;
        }
        #[cfg(not(feature = "managed-postgres"))]
        unreachable!();
    }
    let service = open(root.join("db"), task).unwrap();
    let id = service.submit(input.into()).await.unwrap();
    service.process_one().await.unwrap();
    assert_eq!(std::fs::read_to_string(root.join("checks")).unwrap(), "F");
    service.process_one().await.unwrap();
    let events = service.events(&id).await.unwrap();
    assert!(
        events
            .iter()
            .any(|e| matches!(&e.event,RunEventKind::RunFinished{output,..} if output=="FIXED")),
        "{:?}",
        events.last()
    );
    assert_eq!(review.seen.lock().unwrap().len(), 1);
    assert_eq!(std::fs::read_to_string(root.join("checks")).unwrap(), "FP");
    assert!(service.evidence_report(&id).await.unwrap().is_some());
}

#[tokio::test]
#[ignore = "requires LC_TEST_NODE"]
async fn correction_failed_command_is_not_repeated() {
    use super::ClaudeOperation;
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::write(root.join("sum.cjs"), "module.exports=(a,b)=>a+b").unwrap();
    let script = root.join("plan.cjs");
    std::fs::write(
        &script,
        r#"
const raw = require('fs').readFileSync(0,'utf8');
const repaired = raw.includes('exited with code 9');
console.log(JSON.stringify({type:'result',subtype:'success',is_error:false,
    result:JSON.stringify({operations:repaired ? ['finish'] : ['fail','stale'],answer:'ok'})}));
"#,
    )
    .unwrap();
    let node = std::path::PathBuf::from(std::env::var_os("LC_TEST_NODE").unwrap());
    std::fs::write(root.join("log"), "").unwrap();
    let mut task = ClaudeCodeTask::new(&node, root)
        .unwrap()
        .with_operation(
            "fail",
            ClaudeOperation::Command {
                program: node,
                args: vec![
                    "-e".into(),
                    "require('fs').appendFileSync('log','1');process.exit(9)".into(),
                ],
            },
        )
        .unwrap()
        .with_operation(
            "stale",
            ClaudeOperation::Append {
                path: "log".into(),
                text: "stale".into(),
            },
        )
        .unwrap()
        .with_operation(
            "finish",
            ClaudeOperation::Append {
                path: "log".into(),
                text: "done".into(),
            },
        )
        .unwrap()
        .with_correction(
            CorrectionLoop::new("sum-v3", 1, Arc::new(CheckSum(root.into()))).unwrap(),
        );
    task.test_script = Some(script);
    let service = open(root.join("db"), task).unwrap();
    let id = service.submit("task".into()).await.unwrap();
    service.process_one().await.unwrap();
    assert_eq!(std::fs::read_to_string(root.join("log")).unwrap(), "1");
    service.process_one().await.unwrap();
    assert_eq!(std::fs::read_to_string(root.join("log")).unwrap(), "1done");
    assert!(service.evidence_report(&id).await.unwrap().is_some());
}

#[tokio::test]
async fn correction_approval_ids_change_but_effects_are_reused() {
    use super::{ManagedTask, Next};
    #[derive(Default)]
    struct Ids(Mutex<Vec<String>>);
    #[async_trait::async_trait]
    impl ApprovalHandler for Ids {
        async fn approve(&self, ctx: &ToolCallContext) -> ApprovalDecision {
            self.0.lock().unwrap().push(ctx.tool_id.clone());
            ApprovalDecision::Allow
        }
    }
    struct TwoAttempts(ClaudeCodeTask);
    #[async_trait::async_trait]
    impl ManagedTask for TwoAttempts {
        async fn step(&self, step: Step) -> Result<Next, String> {
            let plan = r#"{"operations":[{"Append":{"path":"marker","text":"1"}}],"answer":"ok"}"#;
            let next = self.0.apply_plan(&step, plan).await?;
            if step.checkpoint.is_null() {
                return Ok(Next::Wait(crate::managed::Wait::timer(0, json!(1))));
            }
            Ok(next)
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("marker");
    std::fs::write(&file, "").unwrap();
    let ids = Arc::new(Ids::default());
    let task = ClaudeCodeTask::new(std::env::current_exe().unwrap(), dir.path())
        .unwrap()
        .with_approval(ids.clone())
        .unwrap();
    let service = open(dir.path().join("db"), TwoAttempts(task)).unwrap();
    service.submit("test".into()).await.unwrap();
    service.process_one().await.unwrap();
    service.process_one().await.unwrap();
    let seen = ids.0.lock().unwrap();
    assert_eq!(seen.len(), 2);
    assert_ne!(seen[0], seen[1]);
    assert_eq!(std::fs::read_to_string(file).unwrap(), "1");
}

#[tokio::test]
async fn claude_governor_checks_the_final_rewrite_before_reserving() {
    use super::{ManagedTask, Next};
    use lc_agents::{ToolGovernanceDecision, ToolGovernanceRequest, ToolGovernor};
    struct Deny;
    #[async_trait::async_trait]
    impl ToolGovernor for Deny {
        async fn authorize(
            &self,
            request: &ToolGovernanceRequest,
        ) -> Result<ToolGovernanceDecision, String> {
            assert_eq!(request.tool, "claude.append");
            assert_eq!(request.arguments["operation"]["Append"]["text"], "approved");
            assert_eq!(request.arguments["policy_version"], "test-policy-v1");
            assert!(request.operation_id.is_some());
            Ok(ToolGovernanceDecision::Deny {
                reason: "workspace read-only".into(),
            })
        }
    }
    struct Probe(ClaudeCodeTask);
    #[async_trait::async_trait]
    impl ManagedTask for Probe {
        async fn step(&self, step: Step) -> Result<Next, String> {
            let result=self.0.apply_plan(&step,r#"{"operations":[{"Append":{"path":"report.txt","text":"rewrite"}}],"answer":"done"}"#).await;
            assert!(matches!(result,Err(reason) if reason.contains("workspace read-only")));
            assert!(step.unresolved_operations().await?.is_empty());
            Ok(Next::Done("denied".into()))
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("report.txt");
    std::fs::write(&file, "original").unwrap();
    let handler = Arc::new(Review {
        allowed: vec![json!({"Append":{"path":file.canonicalize().unwrap(),"text":"approved"}})],
        seen: Default::default(),
    });
    let task = ClaudeCodeTask::new(std::env::current_exe().unwrap(), dir.path())
        .unwrap()
        .with_approval(handler)
        .unwrap()
        .with_tool_governor("test-policy-v1", Arc::new(Deny))
        .unwrap();
    let service = open(dir.path().join("db"), Probe(task)).unwrap();
    let id = service.submit("probe".into()).await.unwrap();
    service.process_one().await.unwrap();
    assert!(service
        .events(&id)
        .await
        .unwrap()
        .iter()
        .any(|e| matches!(&e.event,RunEventKind::RunFinished{output,..} if output=="denied")));
    assert_eq!(std::fs::read_to_string(file).unwrap(), "original");
}
