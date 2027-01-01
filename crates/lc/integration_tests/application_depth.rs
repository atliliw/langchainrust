//! End-to-end regression checks through public application entry points.
use super::*;
use langchainrust::{
    application::{CandidateVerdict, CandidateVerifier},
    testing::ScriptedChat,
};
use lc_core::tools::{BaseTool, ToolError, ToolRiskProfile};
use std::sync::Arc;

struct Check;

#[tokio::test]
async fn application_depth_rejects_premature_memory_writes_before_dispatch() {
    use lc_memory::{
        ConversationBufferMemory, MemoryError, MemoryExtractor, MemoryItem, TwoTierMemory,
    };
    use lc_runtime::managed::{
        correction::{CorrectionLoop, Verdict, Verifier},
        Step,
    };
    struct Never;
    #[async_trait::async_trait]
    impl MemoryExtractor for Never {
        async fn extract(&self, _: &str, _: &str, _: &str) -> Result<Vec<MemoryItem>, MemoryError> {
            panic!("draft extraction must not start")
        }
    }
    #[async_trait::async_trait]
    impl Verifier for Never {
        async fn verify(&self, _: &Step, _: &str) -> Result<Verdict, String> {
            panic!("verification must not start")
        }
    }
    let model = ScriptedChat::new(["accepted"]);
    let memory = Arc::new(tokio::sync::Mutex::new(ConversationBufferMemory::new()));
    let app = || {
        AgentApplication::from_executor(
            AgentBuilder::new()
                .llm(model.clone())
                .build_executor()
                .unwrap()
                .with_memory(memory.clone()),
        )
    };
    let checked = Arc::new(app().with_verifier("check", 1, Arc::new(Check)).unwrap());
    let sessions =
        lc_sessions::EventSessionManager::new(Arc::new(lc_sessions::MemoryEventStore::new()));
    let session = sessions.create_session().await.unwrap();
    assert!(
        matches!(checked.invoke("draft").await, Err(ApplicationError::Verification(e)) if e.contains("invoke_session"))
    );
    assert!(matches!(
        checked.invoke_session(&sessions, &session, "draft").await,
        Err(ApplicationError::Verification(_))
    ));
    assert!(sessions.history(&session).await.unwrap().is_empty());
    assert!(checked.managed_task("draft").is_err());
    let mut stream = checked.stream("draft").await;
    assert!(matches!(
        stream.next().await,
        Some(Err(ApplicationError::Verification(_)))
    ));
    assert!(stream.next().await.is_none());
    drop(checked.stream("disconnect").await);
    let standalone = Arc::new(app());
    let task = standalone.managed_task("manual").unwrap();
    assert!(task
        .with_correction(CorrectionLoop::new("check", 1, Arc::new(Never)).unwrap())
        .is_err());
    let typed = AgentApplication::from_executor(
        AgentBuilder::new()
            .llm(model.clone())
            .build_executor()
            .unwrap()
            .with_semantic_memory(Arc::new(TwoTierMemory::new(8)), "private", Arc::new(Never)),
    )
    .json::<u32>();
    assert!(
        matches!(typed.invoke("draft").await, Err(ApplicationError::Verification(e)) if e.contains("with_semantic_memory"))
    );
    assert_eq!(model.remaining(), 1);
    // Plain text callers retain their existing executor writeback behavior.
    assert_eq!(standalone.invoke("plain").await.unwrap(), "accepted");
    assert_eq!(model.remaining(), 0);
}

#[tokio::test]
async fn application_depth_session_has_one_writer_and_allows_read_only_recall() {
    use langchainrust::managed_session::ManagedSession;
    use lc_memory::{
        layered::{LayeredMemory, MemoryScope},
        ConversationBufferMemory,
    };
    let sessions = Arc::new(lc_sessions::EventSessionManager::new(Arc::new(
        lc_sessions::MemoryEventStore::new(),
    )));
    let id = sessions.create_session().await.unwrap();
    let binding = ManagedSession::new(
        sessions.clone(),
        "team".into(),
        id.clone(),
        "source".into(),
        4096,
    )
    .unwrap();
    let script = ScriptedChat::new(["single writer"]);
    let executor = || {
        AgentBuilder::new()
            .llm(script.clone())
            .build_executor()
            .unwrap()
    };
    let double = Arc::new(AgentApplication::from_executor(executor().with_memory(
        Arc::new(tokio::sync::Mutex::new(ConversationBufferMemory::new())),
    )));
    assert!(
        matches!(double.invoke_session(&sessions, &id, "input").await,
        Err(ApplicationError::Verification(e)) if e.contains("sole turn writer"))
    );
    assert!(double
        .managed_task("v1")
        .unwrap()
        .with_session(binding.clone())
        .is_err());
    assert_eq!(script.remaining(), 1);
    assert!(sessions.history(&id).await.unwrap().is_empty());
    let read_only = Arc::new(
        AgentApplication::from_executor(executor()).with_layered_recall(
            Arc::new(tokio::sync::Mutex::new(LayeredMemory::new())),
            MemoryScope::tenant("team"),
            4096,
        ),
    );
    assert!(read_only
        .managed_task("v1")
        .unwrap()
        .with_session(binding)
        .is_ok());
    assert_eq!(
        read_only
            .invoke_session(&sessions, &id, "input")
            .await
            .unwrap(),
        "single writer"
    );
    assert_eq!(sessions.history(&id).await.unwrap().len(), 2);
    assert_eq!(script.remaining(), 0);
}

#[tokio::test]
async fn application_depth_stale_evidence_blocks_publication_without_double_verification() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    #[derive(Default)]
    struct Mutable(AtomicUsize, AtomicUsize);
    #[async_trait::async_trait]
    impl CandidateVerifier for Mutable {
        async fn verify(&self, _: &str, _: &str) -> Result<CandidateVerdict, String> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(CandidateVerdict::Passed {
                resource: "invoice-v1".into(),
                evidence: "receipt".into(),
            })
        }
        async fn evidence_current(
            &self,
            query: &str,
            resource: &str,
            evidence: &str,
        ) -> Result<bool, String> {
            self.1.fetch_add(1, Ordering::SeqCst);
            assert_eq!(
                (query, resource, evidence),
                ("review", "invoice-v1", "receipt")
            );
            Ok(false)
        }
    }
    let check = Arc::new(Mutable::default());
    let app = Arc::new(
        AgentApplication::build(AgentBuilder::new().llm(Fixture("old")))
            .unwrap()
            .with_verifier("invoice", 5, check.clone())
            .unwrap(),
    );
    let sessions =
        lc_sessions::EventSessionManager::new(Arc::new(lc_sessions::MemoryEventStore::new()));
    let session = sessions.create_session().await.unwrap();
    assert!(
        matches!(app.invoke_session(&sessions,&session,"review").await, Err(ApplicationError::Verification(e)) if e.contains("stale"))
    );
    assert!(sessions.history(&session).await.unwrap().is_empty());
    let dir = tempfile::tempdir().unwrap();
    let worker = app.open_managed(dir.path().join("runs"), "v1").unwrap();
    let run = worker.submit("review".into()).await.unwrap();
    worker.process_one().await.unwrap();
    assert!(worker.process_one().await.unwrap().is_none());
    assert!(worker
        .events(&run)
        .await
        .unwrap()
        .iter()
        .any(|event| matches!(
            &event.event, RunEventKind::RunFailed {error} if error.contains("stale")
        )));
    assert_eq!(check.0.load(Ordering::SeqCst), 2);
    assert_eq!(check.1.load(Ordering::SeqCst), 2);
}
#[async_trait::async_trait]
impl CandidateVerifier for Check {
    async fn verify(&self, _: &str, answer: &str) -> Result<CandidateVerdict, String> {
        if answer == "accepted" {
            return Ok(CandidateVerdict::Passed {
                resource: "invoice-v1".into(),
                evidence: "receipt-1".into(),
            });
        }
        Ok(CandidateVerdict::Repair(
            "invalid invoice, evidence v1".into(),
        ))
    }
}

fn verified(model: &ScriptedChat) -> Arc<AgentApplication> {
    Arc::new(
        AgentApplication::build(AgentBuilder::new().llm(model.clone()))
            .unwrap()
            .with_verifier("invoice", 5, Arc::new(Check))
            .unwrap(),
    )
}

#[tokio::test]
async fn application_depth_stalled_repairs_stop_on_all_entries_even_after_restart() {
    let replay = || ScriptedChat::new(["rejected", "rejected", "accepted"]);
    let model = replay();
    assert!(
        matches!(verified(&model).invoke("review").await, Err(ApplicationError::Verification(e)) if e.contains("no progress"))
    );
    assert_eq!(model.remaining(), 1);
    let model = replay();
    let events = verified(&model)
        .stream("review")
        .await
        .collect::<Vec<_>>()
        .await;
    assert!(
        matches!(events.last(), Some(Err(ApplicationError::Verification(e))) if e.contains("no progress"))
    );
    assert_eq!(model.remaining(), 1);
    let model = replay();
    let sessions =
        lc_sessions::EventSessionManager::new(Arc::new(lc_sessions::MemoryEventStore::new()));
    let session = sessions.create_session().await.unwrap();
    assert!(
        matches!(verified(&model).invoke_session(&sessions,&session,"review").await, Err(ApplicationError::Verification(e)) if e.contains("no progress"))
    );
    assert_eq!(model.remaining(), 1);
    assert!(sessions.history(&session).await.unwrap().is_empty());
    let model = replay();
    let dir = tempfile::tempdir().unwrap();
    let open = || {
        verified(&model)
            .open_managed(dir.path().join("runs"), "app")
            .unwrap()
    };
    let service = open();
    let run = service.submit("review".into()).await.unwrap();
    service.process_one().await.unwrap();
    drop(service);
    let service = open();
    service.process_one().await.unwrap();
    assert!(service.process_one().await.unwrap().is_none());
    assert_eq!(model.remaining(), 1);
    assert!(service
        .events(&run)
        .await
        .unwrap()
        .iter()
        .any(|event| matches!(
            &event.event,RunEventKind::RunFailed{error} if error.contains("no progress")
        )));
}

#[tokio::test]
async fn application_depth_only_verified_text_reaches_the_consumer() {
    let model = ScriptedChat::new(["rejected", "accepted", "rejected", "accepted"]);
    let app = verified(&model);
    let mut stream = app.stream("review").await;
    let mut answers = Vec::new();
    while let Some(event) = stream.next().await {
        match event.unwrap() {
            ApplicationEvent::Finished(text) => answers.push(text),
            ApplicationEvent::Agent(lc_agents::AgentStreamEvent::Text { .. }) => {
                panic!("unverified text escaped")
            }
            _ => {}
        }
    }
    assert_eq!(answers, ["accepted"]);
    let sessions =
        lc_sessions::EventSessionManager::new(Arc::new(lc_sessions::MemoryEventStore::new()));
    let session = sessions.create_session().await.unwrap();
    assert_eq!(
        app.invoke_session(&sessions, &session, "review")
            .await
            .unwrap(),
        "accepted"
    );
    let history = sessions.history(&session).await.unwrap();
    assert_eq!(history.len(), 2);
    assert_eq!(history[1].content, "accepted");
    assert_eq!(model.remaining(), 0);
}

#[tokio::test]
async fn application_depth_managed_reopen_rejects_static_schema_risk_and_identity_changes() {
    struct Tool(&'static str, bool);
    #[async_trait::async_trait]
    impl BaseTool for Tool {
        fn name(&self) -> &str {
            "invoice"
        }
        fn description(&self) -> &str {
            "Review invoice"
        }
        fn args_schema(&self) -> Option<serde_json::Value> {
            Some(serde_json::json!({"type":"object","required":[self.0]}))
        }
        fn risk(&self) -> ToolRiskProfile {
            ToolRiskProfile {
                state_changing: self.1,
                ..Default::default()
            }
        }
        async fn run(&self, _: String) -> Result<String, ToolError> {
            panic!("no dispatch permitted")
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let open = |field: &'static str, write, bind| {
        let mut executor = AgentBuilder::new()
            .llm(Fixture("unused"))
            .tool(Tool(field, write))
            .build_executor()
            .unwrap();
        if bind {
            executor = executor
                .with_business_operation_field("invoice", field)
                .unwrap();
        }
        Arc::new(AgentApplication::from_executor(executor))
            .open_managed(dir.path().join("runs"), "app")
    };
    let original = open("id", true, false).unwrap();
    original.submit("review".into()).await.unwrap();
    drop(original);
    assert!(open("new", true, false).is_err());
    assert!(open("id", false, false).is_err());
    assert!(open("id", true, true).is_err());
    assert!(open("id", true, false).is_ok());
}

#[tokio::test]
async fn application_depth_changed_evidence_allows_retry_but_missing_proof_stops() {
    struct NewEvidence(std::sync::atomic::AtomicUsize);
    #[async_trait::async_trait]
    impl CandidateVerifier for NewEvidence {
        async fn verify(&self, _: &str, _: &str) -> Result<CandidateVerdict, String> {
            let version = self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if version < 2 {
                return Ok(CandidateVerdict::Repair(format!(
                    "missing invoice on snapshot {version}"
                )));
            }
            Ok(CandidateVerdict::Passed {
                resource: "snapshot-2".into(),
                evidence: " ".into(),
            })
        }
    }
    let model = ScriptedChat::new(["same", "same", "same", "unused"]);
    let app = AgentApplication::build(AgentBuilder::new().llm(model.clone()))
        .unwrap()
        .with_verifier(
            "invoice",
            5,
            Arc::new(NewEvidence(std::sync::atomic::AtomicUsize::new(0))),
        )
        .unwrap();
    assert!(
        matches!(app.invoke("review").await, Err(ApplicationError::Verification(e)) if e.contains("missing verification evidence"))
    );
    assert_eq!(model.remaining(), 1);
}
