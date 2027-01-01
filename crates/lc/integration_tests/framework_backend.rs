//! Minimal single-claim consumer. Unsupported capabilities fail before dispatch.
use super::app;
use async_trait::async_trait;
use langchainrust::managed::{
    backend::{Attempt, BackendWorker, Claim, ManagedBackend, Transition},
    Command, Permit, Principal, Receipt, WaitEvent,
};
use serde_json::Value;
use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

#[derive(Default, Clone)]
struct Consumer(Arc<Mutex<Record>>);
#[derive(Default)]
struct Record {
    claim: Option<Claim>,
    renewal_gate: Option<Arc<tokio::sync::Notify>>,
    generation: u64,
    result: Option<String>,
}
struct Lease(Consumer, u64);

#[async_trait]
impl Attempt for Lease {
    async fn now_ms(&self) -> Result<u64, String> {
        Ok(0)
    }
    async fn current(&self) -> Result<bool, String> {
        let row = self.0 .0.lock().unwrap();
        Ok(row.generation == self.1 && row.result.is_none())
    }
    async fn renew(&self) -> Result<(), String> {
        if self.current().await? {
            if let Some(gate) = &self.0 .0.lock().unwrap().renewal_gate {
                gate.notify_waiters();
            }
            Ok(())
        } else {
            Err("stale".into())
        }
    }
    async fn reserve(&self, _: &str, _: &str) -> Result<Permit, String> {
        Err("unsupported tool".into())
    }
    async fn confirm(&self, _: &str, _: Value) -> Result<(), String> {
        Err("unsupported tool".into())
    }
    async fn unresolved(&self) -> Result<Vec<String>, String> {
        let gate = self.0 .0.lock().unwrap().renewal_gate.clone();
        if let Some(gate) = gate {
            gate.notified().await;
        }
        Ok(vec![])
    }
    async fn account(&self, _: WaitEvent) -> Result<(), String> {
        Err("unsupported accounting".into())
    }
    async fn finish(&self, decision: Transition) -> Result<(), String> {
        let mut row = self.0 .0.lock().unwrap();
        if row.generation != self.1 || row.result.is_some() {
            return Err("stale".into());
        }
        match decision {
            Transition::Complete(answer, None) => {
                row.result = Some(answer);
                Ok(())
            }
            Transition::Failed(reason) => Err(reason),
            _ => Err("unsupported transition".into()),
        }
    }
}

#[async_trait]
impl ManagedBackend for Consumer {
    async fn bind(&self, identity: Option<&str>, required: &[&str]) -> Result<(), String> {
        if identity.is_none() || !required.is_empty() {
            return Err("unsupported contract".into());
        }
        Ok(())
    }
    async fn submit(&self, who: &Principal, id: &str, input: &str) -> Result<(), String> {
        let mut row = self.0.lock().unwrap();
        if row.generation != 0 {
            return Err("occupied".into());
        }
        row.generation = 1;
        row.claim = Some(Claim {
            run_id: id.to_owned(),
            tenant: Some(who.tenant_id.clone()),
            input: input.to_owned(),
            generation: 1,
            ..Default::default()
        });
        Ok(())
    }
    async fn command(&self, _: &Principal, _: &str, _: Command) -> Result<Receipt, String> {
        Err("unsupported control".into())
    }
    async fn claim(&self) -> Result<Option<(Claim, Arc<dyn Attempt>, Duration)>, String> {
        let mut row = self.0.lock().unwrap();
        let Some(claim) = row.claim.take() else {
            return Ok(None);
        };
        Ok(Some((
            claim,
            Arc::new(Lease(self.clone(), row.generation)),
            if row.renewal_gate.is_some() {
                Duration::from_millis(10)
            } else {
                Duration::from_secs(1)
            },
        )))
    }
}

#[tokio::test]
async fn framework_external_consumer_uses_same_typed_agent() {
    let app = app(r#"{"passed":true}"#);
    let store = Consumer::default();
    let task = || app.managed_task("contract").unwrap();
    assert!(BackendWorker::open(store.clone(), task(), &["schedule"])
        .await
        .is_err());
    let worker = BackendWorker::open(store.clone(), task(), &[])
        .await
        .unwrap();
    worker
        .submit(&Principal::new("tenant", "actor"), "job", "evaluate")
        .await
        .unwrap();
    assert_eq!(worker.process_one().await.unwrap().as_deref(), Some("job"));
    assert!(worker.process_one().await.unwrap().is_none());
    assert!(Lease(store.clone(), 0)
        .finish(Transition::Complete("bad".into(), None))
        .await
        .is_err());
    let result = store.0.lock().unwrap().result.clone().unwrap();
    assert!(app.decode_output(&result).unwrap().passed);
}

#[tokio::test]
async fn framework_redacted_case_roundtrip_and_comparison() {
    use langchainrust::managed_experiment::RegressionCase;
    let dir = tempfile::tempdir().unwrap();
    let service = app("invalid")
        .open_managed(dir.path().join("db"), "fixture")
        .unwrap();
    let id = service.submit("hidden-content".into()).await.unwrap();
    service.process_one().await.unwrap();
    let case = RegressionCase::capture(&service, None, &id, "case-v1", |_| {
        Ok(langchainrust::evaluation::Example::new("redacted", "pass"))
    })
    .await
    .unwrap();
    let serialized = serde_json::to_string(&case).unwrap();
    assert!(!serialized.contains("hidden-content"));
    let mut restored: RegressionCase = serde_json::from_str(&serialized).unwrap();
    let pair = restored.compare_recordings("fail", "pass").await.unwrap();
    assert_eq!(pair.candidate.per_example.len(), 1);
    assert!(
        pair.candidate.summary.values().next().unwrap().mean
            > pair.baseline.summary.values().next().unwrap().mean
    );
    let metric = pair.candidate.summary.keys().next().unwrap();
    let annotation = pair.annotate(metric, 0.9, true).unwrap();
    assert!(annotation.judge_passed);
    assert!(pair.annotate("missing", 0.9, true).is_err());
    use langchainrust::managed_experiment::ReplaySource;
    let model =
        super::AgentApplication::build(super::AgentBuilder::new().llm(super::Fixture("pass")))
            .unwrap();
    let scored = restored
        .evaluate(
            &langchainrust::evaluation::EvalRunner::new(vec![Box::new(
                langchainrust::evaluation::ExactMatch,
            )])
            .with_run_id("paired"),
            ReplaySource::Recorded("fail"),
            ReplaySource::Application(&model),
        )
        .await
        .unwrap();
    assert_eq!(scored.baseline.run_id, "paired-baseline");
    assert_eq!(scored.candidate.run_id, "paired-candidate");
    assert!(scored.candidate.failures.is_empty());
    assert_eq!(scored.candidate.per_example[0].prediction, "pass");
    let metered = super::AgentApplication::build(
        super::AgentBuilder::new().llm(super::Fixture("metered-answer")),
    )
    .unwrap();
    let (measured, usage) = restored
        .evaluate_metered(
            &langchainrust::evaluation::EvalRunner::new(vec![Box::new(
                langchainrust::evaluation::ExactMatch,
            )]),
            ReplaySource::Application(&model),
            ReplaySource::Application(&metered),
        )
        .await
        .unwrap();
    let base = usage.baseline.unwrap();
    let candidate = usage.candidate.unwrap();
    assert_eq!((base.plans, base.unmetered), (1, 1));
    assert_eq!((candidate.plans, candidate.unmetered), (1, 0));
    assert_eq!(measured.candidate.cost.total_tokens, 16);
    let direct = langchainrust::evaluation::EvalRunner::new(vec![Box::new(
        langchainrust::evaluation::ExactMatch,
    )])
    .run(
        &lc_evaluation::Dataset::new(vec![restored.example.clone()]),
        &ReplaySource::Application(&metered),
    )
    .await
    .unwrap();
    assert_eq!(direct.cost.total_tokens, 16);
    assert_eq!(measured.candidate.cost.cost_usd, None);
    restored.example.reference = "changed".into();
    assert!(restored.compare_recordings("fail", "pass").await.is_err());
}

#[tokio::test]
async fn framework_router_accepts_shared_budget_at_application_entry() {
    use langchainrust::{
        ModelInfo, ModelPrice, ModelRegistry, RouterLLM, RoutingStrategy, RunBudget,
    };
    let budget = Arc::new(RunBudget::new(1.0).unwrap());
    let catalog = ModelRegistry::new().with(
        ModelInfo::new("test", "fixture", 4096, ModelPrice::new(0.001, 0.001)).with_max_output(32),
    );
    let router = RouterLLM::new(RoutingStrategy::Fallback)
        .with_registry(Arc::new(catalog))
        .with_model_as(super::Fixture("ok"), "test/fixture")
        .with_run_budget(budget.clone());
    let application =
        super::AgentApplication::build(super::AgentBuilder::new().llm(router)).unwrap();
    assert_eq!(application.invoke("go").await.unwrap(), "ok");
    assert_eq!(budget.pending().len(), 1);
    assert!(application.invoke("again").await.is_err());
}

#[tokio::test]
async fn managed_backend_rejects_invalid_commands_before_dispatch() {
    use langchainrust::managed::Action;
    let task = app(r#"{"passed":true}"#).managed_task("v1").unwrap();
    let worker = BackendWorker::open(Consumer::default(), task, &[])
        .await
        .unwrap();
    let owner = Principal::new("tenant", "actor");
    for (id, text) in [("internal-user", "changed"), ("user", "  ")] {
        let command = Command {
            id: id.into(),
            expected: 0,
            action: Action::Append { text: text.into() },
        };
        assert_eq!(
            worker.command(&owner, "job", command).await.unwrap_err(),
            "invalid managed command"
        );
    }
}

#[tokio::test]
async fn managed_backend_validates_wait_before_delivery() {
    use langchainrust::managed::{ManagedTask, Next, Step, Wait};
    struct BadWait;
    #[async_trait]
    impl ManagedTask for BadWait {
        fn dispatch_identity(&self) -> Result<Option<String>, String> {
            Ok(Some("bad-wait".into()))
        }
        async fn step(&self, _: Step) -> Result<Next, String> {
            Ok(Next::Wait(Wait::question("", Value::Null)))
        }
    }
    let worker = BackendWorker::open(Consumer::default(), BadWait, &[])
        .await
        .unwrap();
    worker
        .submit(&Principal::new("tenant", "actor"), "job", "evaluate")
        .await
        .unwrap();
    assert_eq!(
        worker.process_one().await.unwrap_err(),
        "invalid or oversize wait"
    );
}

#[tokio::test]
async fn managed_backend_commands_bind_displayed_revision_and_question() {
    use langchainrust::managed::{self, Action, ManagedTask, Next, RunService, Step, Wait};
    struct Questions;
    #[async_trait]
    impl ManagedTask for Questions {
        async fn step(&self, step: Step) -> Result<Next, String> {
            if let Some(key) = step.answer_key {
                return Ok(Next::Done(key));
            }
            let mut wait = Wait::question("first", Value::Null);
            wait.alternate_keys.push("other".into());
            Ok(Next::Wait(wait))
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let service: RunService = managed::open(dir.path().join("questions.db"), Questions).unwrap();
    let run = service.submit("choose".into()).await.unwrap();
    service.process_one().await.unwrap();
    let view = service.managed_view(&run, None).await.unwrap();
    assert!(view.answer("wrong", "missing", Value::Null).is_err());
    let stale = view.answer("stale", "first", Value::Null).unwrap();
    let edit = view.command(
        "edit",
        Action::Append {
            text: "context".into(),
        },
    );
    service.command(&run, None, edit).await.unwrap();
    assert!(service.command(&run, None, stale).await.is_err());
    let current = service.managed_view(&run, None).await.unwrap();
    let answer = current.answer("reply", "other", Value::Null).unwrap();
    assert_eq!(answer.expected, 1);
    service.command(&run, None, answer).await.unwrap();
    service.process_one().await.unwrap();
    let done = service.managed_view(&run, None).await.unwrap();
    assert_eq!(done.status, "completed");
    assert!(done.answer("late", "other", Value::Null).is_err());
}

#[cfg(feature = "managed-postgres")]
#[test]
fn managed_backend_postgres_view_uses_the_same_question_contract() {
    use langchainrust::managed::{postgres::RunView, Action};
    let view: RunView = serde_json::from_value(serde_json::json!({
        "run_id":"run", "definition_version":"v1", "phase":"waiting",
        "revision":7, "applied_revision":4, "generation":9, "wait_key":"first",
        "alternate_keys":["other"], "awaiting_answer":true, "verifying":false
    }))
    .unwrap();
    assert_eq!(view.command("stop", Action::Cancel).expected, 7);
    let answer = view.answer("reply", "other", Value::Null).unwrap();
    assert_eq!(answer.expected, 7);
    assert!(matches!(answer.action, Action::Answer { generation:9, key, .. } if key == "other"));
    assert!(view.answer("wrong", "missing", Value::Null).is_err());
}

#[tokio::test]
async fn framework_worker_reopens_with_session_and_correction_in_either_order() {
    use langchainrust::{
        managed::{self, ManagedTask, Step},
        prelude::{
            CorrectionLoop, EventSessionManager, ManagedSession, MemoryEventStore, Verdict,
            Verifier,
        },
    };

    struct Accept;
    #[async_trait]
    impl Verifier for Accept {
        async fn verify(&self, _: &Step, _: &str) -> Result<Verdict, String> {
            Ok(Verdict::Passed {
                resource: "artifact-v1".into(),
                evidence: "check-v1".into(),
            })
        }
    }
    let check = |attempts| CorrectionLoop::new("accept-v1", attempts, Arc::new(Accept)).unwrap();
    let sessions = Arc::new(EventSessionManager::new(Arc::new(MemoryEventStore::new())));
    let id = sessions.create_session().await.unwrap();
    let binding = ManagedSession::new(
        sessions.clone(),
        "tenant".into(),
        id.clone(),
        "source".into(),
        4096,
    )
    .unwrap();
    let application = app(r#"{"passed":true}"#);
    let task = || application.managed_task("v1").unwrap();
    let first = task()
        .with_session(binding.clone())
        .unwrap()
        .with_correction(check(1))
        .unwrap();
    let second = task()
        .with_correction(check(1))
        .unwrap()
        .with_session(binding.clone())
        .unwrap();
    let changed = task()
        .with_session(binding.clone())
        .unwrap()
        .with_correction(check(2))
        .unwrap();
    assert_eq!(
        first.dispatch_identity().unwrap(),
        second.dispatch_identity().unwrap()
    );
    assert_ne!(
        first.dispatch_identity().unwrap(),
        changed.dispatch_identity().unwrap()
    );
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("session.db");
    let owner = Principal::new("tenant", "alice");
    let run = {
        let service = managed::open(&db, first).unwrap().with_multi_tenant(true);
        service.submit_as(&owner, "review".into()).await.unwrap()
    };
    let reopened = managed::open(&db, second).unwrap().with_multi_tenant(true);
    assert_eq!(
        binding
            .process_and_project(&reopened, &owner)
            .await
            .unwrap(),
        Some(run)
    );
    assert_eq!(sessions.history(&id).await.unwrap().len(), 2);
}

#[tokio::test]
async fn framework_session_rejects_incompatible_memory_at_binding_time() {
    use langchainrust::{
        memory::layered::{LayeredMemory, MemoryScope},
        prelude::{
            AgentApplication, AgentBuilder, EventSessionManager, ManagedSession, MemoryEventStore,
        },
    };
    let sessions = Arc::new(EventSessionManager::new(Arc::new(MemoryEventStore::new())));
    let id = sessions.create_session().await.unwrap();
    let session = |tenant: &str| {
        ManagedSession::new(
            sessions.clone(),
            tenant.into(),
            id.clone(),
            "source".into(),
            4096,
        )
        .unwrap()
    };
    let application = Arc::new(
        AgentApplication::build(AgentBuilder::new().llm(super::Fixture("ok")))
            .unwrap()
            .with_layered_recall(
                Arc::new(tokio::sync::Mutex::new(LayeredMemory::new())),
                MemoryScope::tenant("tenant"),
                1024,
            ),
    );
    let task = || application.managed_task("v1").unwrap();
    assert!(task().with_session(session("other")).is_err());
    assert!(task().with_session(session("tenant")).is_ok());
}

#[tokio::test]
async fn managed_backend_renews_while_checking_unresolved_operations() {
    let store = Consumer::default();
    store.0.lock().unwrap().renewal_gate = Some(Arc::new(tokio::sync::Notify::new()));
    let task = app(r#"{"passed":true}"#).managed_task("contract").unwrap();
    let worker = BackendWorker::open(store, task, &[]).await.unwrap();
    worker
        .submit(&Principal::new("tenant", "actor"), "job", "evaluate")
        .await
        .unwrap();
    let outcome = tokio::time::timeout(Duration::from_secs(3), worker.process_one())
        .await
        .expect("lease renewal must continue during the final storage read")
        .unwrap();
    assert_eq!(outcome.as_deref(), Some("job"));
}

#[tokio::test]
async fn managed_backend_checks_stale_claim_before_recovering_context() {
    use langchainrust::managed::{ManagedTask, Next, RecoveredContext, Step};
    struct Stale;
    #[async_trait]
    impl ManagedTask for Stale {
        fn dispatch_identity(&self) -> Result<Option<String>, String> {
            Ok(Some("stale".into()))
        }
        async fn recover_context(&self, _: &Step) -> Result<Option<RecoveredContext>, String> {
            panic!("a superseded worker must not retrieve private context")
        }
        async fn step(&self, _: Step) -> Result<Next, String> {
            panic!("a superseded worker must not dispatch")
        }
    }
    let store = Consumer::default();
    let worker = BackendWorker::open(store.clone(), Stale, &[])
        .await
        .unwrap();
    worker
        .submit(&Principal::new("tenant", "actor"), "job", "evaluate")
        .await
        .unwrap();
    {
        let mut row = store.0.lock().unwrap();
        row.claim.as_mut().unwrap().continuation = true;
        row.result = Some("already finished".into());
    }
    assert_eq!(
        worker.process_one().await.unwrap_err(),
        "stale claim before recovery"
    );
}
