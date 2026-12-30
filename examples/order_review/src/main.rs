//! Offline order review. The local MCP peer, model, ledger and human replies are
//! fixtures. Scheduling, control, planning, routing and learning are real.
use async_trait::async_trait;
use langchainrust::{
    learning::{capture, dispatch, screen, Correction, Dispatch, ReplayInput, Trial},
    ExperienceAccess, ExperienceRuntime, ExperienceScope, ExperienceStore, FeedbackKind,
    FeedbackRecord, FeedbackTarget, MemoryExperienceStore, MemoryRegressionCaseStore,
    RegressionAssertion, RegressionCase, RegressionCaseStore,
};
use lc_agents::adaptive_run::{
    AdaptiveRun, Call, ContextItem, Decision, Failure, Limits, Model, Step as Job,
};
use lc_runtime::{
    evidence::{CheckStatus, EvidenceCheck, EvidenceConclusion, ExecutionState},
    managed::{open, Action, Command, Hint, ManagedTask, Next, Step, Wait},
    quality::{Criterion, EvidenceWindow, Observation},
};
use serde_json::{json, Value};
use std::{error::Error, fs, path::PathBuf, sync::Arc};

const CORRECTION: &str = "Exclude pending refunds";
const TENANT: &str = "store-A";
type ResultBox<T> = Result<T, Box<dyn Error + Send + Sync>>;

struct Orders {
    runtime: Arc<ExperienceRuntime>,
    ledger: PathBuf,
    child: PathBuf,
}

// The delegated worker has its own queue and can finish after the parent
// narrowed the goal. The event only wakes the worker, never supplies rows.
struct Export;
#[async_trait]
impl ManagedTask for Export {
    async fn step(&self, ctx: Step) -> Result<Next, String> {
        if ctx.checkpoint.is_null() {
            return Ok(Next::Wait(Wait::event(
                "export",
                "ready",
                60_000,
                json!({"scope":ctx.input,"revision":ctx.version,"snapshot":1,
                       "rows":mcp_fixture("backup")}),
            )));
        }
        Ok(Next::Done(ctx.checkpoint.to_string()))
    }
}

fn usable(export: &Value, scope: &str, revision: u64, snapshot: u64) -> bool {
    export["scope"] == scope
        && export["revision"] == revision
        && export["snapshot"] == snapshot
        && export["rows"]
            .as_array()
            .is_some_and(|rows| !rows.is_empty() && rows.iter().all(|row| row["store"] == scope))
}

fn ledger_snapshot(path: &std::path::Path) -> ResultBox<Value> {
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}

// Independent ledger. The model substitute below is deliberately wrong on
// pending refunds until the approved correction is supplied.
fn mcp_fixture(source: &str) -> Value {
    match source {
        "primary" => json!([{"id":"A1"}]),
        "backup" => json!([
            {"id":"A1","store":"store-A","state":"refunded"},
            {"id":"A2","store":"store-A","state":"pending"},
            {"id":"B3","store":"store-B","state":"refunded"}
        ]),
        _ => Value::Null,
    }
}

// Exercise the public MCP transport against a loopback-only order service.
// The service fixture, not the model, applies the tenant filter.
async fn fetch(run: &str, source: &str, snapshot: &Value) -> ResultBox<Value> {
    use axum::{routing::post, Json, Router};
    use lc_runtime::mcp_tasks::{
        HttpMcpTaskClient, McpTaskCoordinator, McpTaskState, MemoryMcpTaskStore,
    };
    let version = snapshot["version"].as_u64().ok_or("missing version")?;
    let snapshot = snapshot.clone();
    let app = Router::new().route(
        "/",
        post(move |Json(req): Json<Value>| {
            let stored = snapshot.clone();
            async move {
                let args = &req["params"]["arguments"];
                let ok = req["method"] == "tools/call"
                    && req["params"]["name"] == "orders.read"
                    && args["store"] == TENANT
                    && args["version"] == stored["version"];
                let rows = match args["source"].as_str() {
                    Some("primary") if ok => Some(mcp_fixture("primary")),
                    Some("backup") if ok => stored["rows"].as_array().map(|v| {
                        Value::Array(
                            v.iter()
                                .filter(|row| row["store"] == TENANT)
                                .cloned()
                                .collect(),
                        )
                    }),
                    _ => None,
                };
                Json(json!({"jsonrpc":"2.0","id":req["id"],"result":{
                    "resultType":"complete","isError":rows.is_none(),"content":[],
                    "structuredContent":{"rows":rows,"version":stored["version"]}
                }}))
            }
        }),
    );
    let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let endpoint = format!("http://{}", socket.local_addr()?);
    let server = tokio::spawn(async move { axum::serve(socket, app).await });
    let client = HttpMcpTaskClient::new(endpoint).with_create_tool(
        "orders.read",
        json!({"store":TENANT,"source":source,"version":version}),
    );
    let coordinator =
        McpTaskCoordinator::new(Arc::new(MemoryMcpTaskStore::new()), Arc::new(client));
    let binding = coordinator
        .start(&format!("{run}-{source}"), TENANT, "orders", run, 0)
        .await;
    server.abort();
    let response = binding?;
    if response.state != McpTaskState::Completed {
        return Err("order read failed".into());
    }
    let envelope: Value = serde_json::from_str(&response.result.ok_or("missing order response")?)?;
    let data = &envelope["structuredContent"];
    if data["version"] != version || !data["rows"].is_array() {
        return Err("unexpected ledger snapshot".into());
    }
    Ok(data["rows"].clone())
}
fn classify(state: &str, prompt: &str) -> &'static str {
    if state == "refunded" || (state == "pending" && !prompt.contains(CORRECTION)) {
        "refund"
    } else {
        "hold"
    }
}

async fn review(ctx: &Step, runtime: &ExperienceRuntime, snapshot: &Value) -> ResultBox<Value> {
    let run = AdaptiveRun::memory(
        TENANT,
        &ctx.run_id,
        Limits {
            cost: 1,
            ..Default::default()
        },
        vec![
            Job::new("fetch", "primary").alternative("backup"),
            Job::new("orders", "classify")
                .after("fetch")
                .reads("ledger"),
            Job::new("scope", "check").after("fetch").reads("ledger"),
        ],
    )?;
    let rows = fetch(&ctx.run_id, "primary", snapshot).await?;
    if rows[0]["state"].is_null() {
        let decision = run.replan(
            run.revision()?,
            "fetch",
            Failure::InvalidEvidence,
            "missing status",
            Some("backup"),
        )?;
        assert!(matches!(decision, Decision::Replanned { .. }));
    }
    let rev = run.revision()?;
    let source = &run.plan_wave(1)?[0].method;
    assert_eq!(source, "backup");
    let snapshot = fetch(&ctx.run_id, source, snapshot).await?;
    let scoped: Vec<_> = snapshot
        .as_array()
        .ok_or("no backup")?
        .iter()
        .filter(|row| row["store"] == TENANT)
        .collect();
    run.complete(rev, "fetch", "ledger-v2")?;
    let branches = run.claim_wave(rev, 2)?;
    assert_eq!(branches.len(), 2);
    let call = |id: &str| {
        let mut request = Call::new(
            id,
            id,
            32,
            vec![
                ContextItem::required(TENANT, "authorized", &json!(scoped).to_string(), 128),
                ContextItem::required(TENANT, "long-log", "irrelevant history", 4096).optional(1),
            ],
            vec![Model::priced("fixture", 1024, 1, "v1")],
        );
        request.branch = branches.iter().find(|b| b.step.id == id).cloned();
        request
    };
    let route = run.reserve(rev, &call("orders"))?;
    assert_eq!(route.sources, ["authorized"]);
    assert!(matches!(
        run.reserve(rev, &call("scope")),
        Err(lc_agents::adaptive_run::Error::Budget)
    ));
    // The scope check is deterministic and needs no second model.
    let input: Vec<Value> = serde_json::from_str(&route.input[0])?;
    if !input.iter().all(|row| row["store"] == TENANT) {
        return Err("cross-store data".into());
    }
    let mut selected = Vec::new();
    let receipt = dispatch(runtime, &ctx.run_id, "refund", |prompt| {
        selected.extend(
            input
                .iter()
                .filter(|row| classify(row["state"].as_str().unwrap(), &prompt) == "refund")
                .map(|r| r["id"].clone()),
        );
        let correct = selected == [json!("A1")];
        async move {
            if correct {
                Dispatch::Verified
            } else {
                Dispatch::Failed
            }
        }
    })
    .await?;
    run.settle("orders", route.held)?;
    ctx.record_model_cost(run.usage()?.cost).await?;
    // This read-only example has no external writes.
    ctx.record_ledger(0, 0, Some(1)).await?;
    for branch in &branches {
        run.merge(
            branch,
            if branch.step.id == "scope" {
                "store-A-only"
            } else {
                "classification-v2"
            },
        )?;
    }
    let criterion = Criterion {
        id: "ledger".into(),
        resource: "ledger-v2".into(),
        source: "independent-audit".into(),
        verifier: "v1".into(),
        required: true,
        ttl_ms: 60,
    };
    let mut evidence = EvidenceWindow::new(&ctx.run_id, ctx.version, 100, vec![criterion.clone()])?;
    let mut check =
        EvidenceCheck::passed("ledger", "v1", "ledger-v2").with_evidence("ledger/current");
    if selected != [json!("A1")] {
        check.status = CheckStatus::Failed;
    }
    evidence.record(
        &ctx.run_id,
        Observation {
            revision: ctx.version,
            at_ms: 10,
            criterion,
            check,
        },
        10,
    )?;
    let report = evidence
        .assess(ctx.version, 11, ExecutionState::Confirmed)?
        .report;
    let passed = report.conclusion == EvidenceConclusion::Verified;
    // A failed trial returns diagnostics, never a published order list.
    Ok(
        json!({"passed":passed,"refunds":if passed{selected}else{vec![]},
        "source":source,"branches":branches.len(),"model_calls":1,"cost":run.usage()?.cost,
        "rules":receipt.versions.len(),"verification":report.conclusion}),
    )
}

#[async_trait]
impl ManagedTask for Orders {
    async fn recover_context(
        &self,
        step: &Step,
    ) -> Result<Option<lc_runtime::quality::RecoveredContext>, String> {
        let bytes = fs::read(self.ledger.with_extension("handoff")).map_err(|e| e.to_string())?;
        let saved: lc_runtime::progress::HandoffRecord =
            serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        let unresolved = step.unresolved_operations().await?;
        let recovered = step
            .recover(
                lc_runtime::quality::RecoveryInput {
                    run_id: &step.run_id,
                    handoff_version: saved.version,
                    journal_seq: step.journal_seq,
                    goal: "review store-A only",
                    revision: step.version,
                    constraints: &["read only".into()],
                    unresolved: &unresolved,
                    required: &[],
                    max_bytes: 2048,
                },
                &saved,
                |_| None,
                str::to_owned,
            )
            .map_err(|e| e.to_string())?;
        if recovered.context.contains("review all stores")
            || !recovered.context.contains("review store-A only")
        {
            return Err("recovered scope mismatch".into());
        }
        Ok(Some(recovered))
    }

    async fn step(&self, ctx: Step) -> Result<Next, String> {
        if ctx.checkpoint.is_null() {
            // Only an opaque audit reference survives a scope reduction.
            return Ok(Next::Wait(Wait::question(
                "approve-v1",
                json!({"snapshot":1,"old_export_ref":"audit/previous"}),
            )));
        }
        if ctx.instructions.last().map(String::as_str) != Some(TENANT) {
            return Err("missing revised scope".into());
        }
        if ctx.checkpoint["offline"] == true {
            let child = open(&self.child, Export)?;
            let output = child
                .progress("old-export")
                .await
                .map_err(|e| e.to_string())?
                .and_then(|p| p.output)
                .ok_or("delegated export not yet delivered")?;
            let late_result: Value = serde_json::from_str(&output).map_err(|e| e.to_string())?;
            let current = ledger_snapshot(&self.ledger).map_err(|e| e.to_string())?;
            let current_snapshot = current["version"]
                .as_u64()
                .ok_or("missing source version")?;
            if ctx.checkpoint["audit_ref"] != "audit/previous"
                || usable(&late_result, TENANT, ctx.version, current_snapshot)
            {
                return Err("unexpected delegated result".into());
            }
            // Never carry superseded rows into the next step.
            return Ok(Next::Wait(Wait::question(
                "approve-v2",
                json!({"snapshot":current_snapshot,"discarded":"old-export"}),
            )));
        }
        let snapshot = ctx.checkpoint["snapshot"]
            .as_u64()
            .ok_or("missing version")?;
        if ctx.answer != Some(json!({"approved":snapshot,"store":TENANT})) {
            return Err("invalid approval".into());
        }
        if snapshot == 1 {
            return Ok(Next::Wait(Wait::event(
                "ledger",
                "recheck-after-disconnect",
                60_000,
                json!({"offline":true,"audit_ref":ctx.checkpoint["old_export_ref"]}),
            )));
        }
        let fresh = ledger_snapshot(&self.ledger).map_err(|e| e.to_string())?;
        if fresh["version"] != snapshot
            || ctx.checkpoint["discarded"] != "old-export"
            || !ctx.current().await?
        {
            return Err("stale approval".into());
        }
        let result = review(&ctx, &self.runtime, &fresh)
            .await
            .map_err(|e| e.to_string())?;
        Ok(Next::Done(result.to_string()))
    }
}

async fn execute(runtime: Arc<ExperienceRuntime>) -> ResultBox<(String, u64, Value)> {
    let dir = tempfile::tempdir()?;
    let db = dir.path().join("orders.sqlite");
    let child_db = dir.path().join("worker.sqlite");
    let ledger = dir.path().join("ledger.json");
    fs::write(
        &ledger,
        serde_json::to_vec(&json!({"version":1,"rows":mcp_fixture("primary")}))?,
    )?;
    let child = open(&child_db, Export)?;
    child
        .submit_with_id("old-export".into(), "all".into())
        .await?;
    child.process_one().await?;
    let make = || {
        open(
            &db,
            Orders {
                runtime: runtime.clone(),
                ledger: ledger.clone(),
                child: child_db.clone(),
            },
        )
    };
    let service = make()?;
    let run = service.submit("review all stores".into()).await?;
    service.process_one().await?;
    service
        .command(
            &run,
            None,
            Command {
                id: "scope".into(),
                expected: 0,
                action: Action::Revise {
                    text: TENANT.into(),
                },
            },
        )
        .await?;
    drop(service);
    let mut service = make()?;
    let save = |record: lc_runtime::progress::HandoffRecord| -> ResultBox<()> {
        fs::write(
            ledger.with_extension("handoff"),
            serde_json::to_vec(&record)?,
        )?;
        Ok(())
    };
    for snapshot in [1, 2] {
        if snapshot == 2 {
            // The parent disconnects after the first approval. The old child
            // finishes while it is offline, and the authoritative ledger changes.
            save(
                service
                    .handoff(&run, vec!["ledger disconnected".into()])
                    .await?
                    .ok_or("missing handoff")?,
            )?;
            drop(service);
            let old = child.managed_view("old-export", None).await?;
            assert!(
                child
                    .notify_hint(
                        None,
                        Hint {
                            run: "old-export".into(),
                            source: "export".into(),
                            key: "ready".into(),
                            id: "delayed-export".into(),
                            generation: old.generation,
                            at_ms: 0
                        }
                    )
                    .await?
            );
            assert_eq!(child.process_one().await?.as_deref(), Some("old-export"));
            fs::write(
                &ledger,
                serde_json::to_vec(&json!({"version":2,"rows":mcp_fixture("backup")}))?,
            )?;
            service = make()?;
            service.recover_unfinished().await?;
            let waiting = service.managed_view(&run, None).await?;
            assert_eq!(waiting.key.as_deref(), Some("recheck-after-disconnect"));
            let hint = Hint {
                run: run.clone(),
                source: "ledger".into(),
                id: "online".into(),
                key: waiting.key.unwrap(),
                generation: waiting.generation,
                at_ms: 0,
            };
            assert!(service.notify_hint(None, hint.clone()).await?);
            assert!(!service.notify_hint(None, hint).await?);
            service.process_one().await?;
        }
        let key = format!("approve-v{snapshot}");
        let view = service.managed_view(&run, None).await?;
        assert_eq!(view.key.as_ref(), Some(&key));
        service
            .command(
                &run,
                None,
                Command {
                    id: key.clone(),
                    expected: view.version,
                    action: Action::Answer {
                        generation: view.generation,
                        key,
                        value: json!({"approved":snapshot,"store":TENANT}),
                    },
                },
            )
            .await?;
        save(
            service
                .handoff(&run, vec!["approval received".into()])
                .await?
                .ok_or("missing handoff")?,
        )?;
        drop(service);
        service = make()?;
        service.process_one().await?;
    }
    let progress = service.progress(&run).await?.ok_or("missing task")?;
    let result: Value = serde_json::from_str(
        &progress
            .output
            .ok_or_else(|| progress.error.unwrap_or("missing report".into()))?,
    )?;
    println!("{result}");
    Ok((run, progress.last_seq.ok_or("missing event")?, result))
}

fn fixture(base: &RegressionCase, input: &str, expected: &str) -> RegressionCase {
    RegressionCase {
        case_id: format!("case-{input}"),
        input: input.into(),
        assertions: vec![RegressionAssertion::Exact {
            text: expected.into(),
        }],
        ..base.clone()
    }
}

#[tokio::main]
async fn main() -> ResultBox<()> {
    let store = Arc::new(MemoryExperienceStore::new());
    let scope = ExperienceScope {
        tenant: Some(TENANT.into()),
        ..Default::default()
    };
    let runtime = Arc::new(ExperienceRuntime::new(
        store.clone(),
        ExperienceAccess::new(scope.clone(), 1)?,
    ));
    let (run_id, seq, before) = execute(runtime.clone()).await?;
    assert_eq!(before["passed"], false);
    let feedback = FeedbackRecord::new(
        "human-1",
        FeedbackTarget::Event { run_id, seq },
        FeedbackKind::Modify,
        json!({"correction":CORRECTION}),
        "host",
    );
    let (candidate, original) = capture(
        store.as_ref(),
        Correction {
            feedback: &feedback,
            scope: &scope,
            actor: "reviewer",
            evidence: "ledger/current",
            input: "pending",
            expected: "hold",
            goal_revision: 3,
        },
        |s| s.to_owned(),
    )
    .await?;
    let cases = MemoryRegressionCaseStore::new();
    cases.put(original.clone()).await?;
    let suite = ReplayInput {
        model: "fixture".into(),
        budget: 1,
        counterexamples: vec![fixture(&original, "refunded", "refund")],
        holdouts: vec![fixture(&original, "denied", "hold")],
        original,
    };
    let review = screen(&candidate, &suite, |_, _, input, rule| {
        Ok(Trial {
            result: classify(input, rule.unwrap_or("")).into(),
            cost: 1,
            policy_passed: true,
        })
    })?;
    assert!(review.passed());
    assert_eq!(execute(runtime.clone()).await?.2, before);
    let active = review
        .approve(store.as_ref(), |_, _| Some("authorized-reviewer".into()))
        .await?;
    let (a, b) = tokio::join!(execute(runtime.clone()), execute(runtime.clone()));
    let after = a?.2;
    assert_eq!(after, b?.2);
    assert_eq!(after["cost"], 1);
    assert_eq!(after["branches"], 2);
    assert_eq!(after["model_calls"], 1);
    assert_eq!(after["refunds"], json!(["A1"]));
    assert_eq!(after["rules"], 1);
    let other = ExperienceScope {
        tenant: Some("store-B".into()),
        ..Default::default()
    };
    assert!(store.query_active(&other, 1).await?.is_empty());
    store
        .revoke(
            &active.id,
            active.version,
            "policy changed",
            active.revision,
        )
        .await?;
    assert_eq!(execute(runtime).await?.2, before);
    Ok(())
}
