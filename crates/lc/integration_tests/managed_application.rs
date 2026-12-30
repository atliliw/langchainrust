#![cfg(feature = "managed-agent")]

use futures_util::{Stream, StreamExt};
use langchainrust::application::{AgentApplication, ApplicationEvent};
use lc_agents::{durable::RunEventKind, AgentBuilder};
use lc_core::language_models::{BaseChatModel, BaseLanguageModel, LLMResult, StreamChunk};
use lc_core::runnables::Runnable;
use lc_core::RunnableConfig;
use lc_providers::ProviderError;
use lc_schema::Message;
use serde::Deserialize;
use std::pin::Pin;

struct Fixture(&'static str);

#[async_trait::async_trait]
impl Runnable<Vec<Message>, LLMResult> for Fixture {
    type Error = ProviderError;

    async fn invoke(
        &self,
        input: Vec<Message>,
        config: Option<RunnableConfig>,
    ) -> Result<LLMResult, Self::Error> {
        self.chat(input, config).await
    }
}

impl BaseLanguageModel<Vec<Message>, LLMResult> for Fixture {
    fn model_name(&self) -> &str {
        "application-fixture"
    }
    fn get_num_tokens(&self, text: &str) -> usize {
        text.len()
    }
    fn temperature(&self) -> Option<f32> {
        None
    }
    fn max_tokens(&self) -> Option<usize> {
        None
    }
    fn with_temperature(self, _: f32) -> Self {
        self
    }
    fn with_max_tokens(self, _: usize) -> Self {
        self
    }
}

#[async_trait::async_trait]
impl BaseChatModel for Fixture {
    async fn chat(
        &self,
        _: Vec<Message>,
        _: Option<RunnableConfig>,
    ) -> Result<LLMResult, Self::Error> {
        Ok(LLMResult {
            content: self.0.into(),
            model: self.model_name().into(),
            token_usage: None,
            tool_calls: None,
            thinking_content: None,
            finish_reason: Some("stop".into()),
        })
    }

    async fn stream_chat(
        &self,
        _: Vec<Message>,
        _: Option<RunnableConfig>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, Self::Error>> + Send>>, Self::Error>
    {
        let mut chunk = StreamChunk::new(self.0);
        chunk.finish_reason = Some("stop".into());
        Ok(Box::pin(futures_util::stream::iter([Ok(chunk)])))
    }
}

#[derive(Debug, Deserialize, schemars::JsonSchema, PartialEq, Eq)]
struct Answer {
    passed: bool,
}

fn app(reply: &'static str) -> std::sync::Arc<AgentApplication<Answer>> {
    std::sync::Arc::new(
        AgentApplication::build(AgentBuilder::new().llm(Fixture(reply)))
            .unwrap()
            .json::<Answer>(),
    )
}

#[tokio::test]
async fn same_definition_enforces_typed_final_output_in_every_mode() {
    let directory = tempfile::tempdir().unwrap();
    for (reply, valid) in [("{\"passed\":true}", true), ("unstructured", false)] {
        let app = app(reply);
        assert_eq!(app.invoke("check status").await.is_ok(), valid);
        let events = app.stream("check status").await.collect::<Vec<_>>().await;
        if valid {
            assert!(events.iter().any(|event| matches!(
                event,
                Ok(ApplicationEvent::Finished(Answer { passed: true }))
            )));
        } else {
            assert!(events.iter().any(Result::is_err));
        }

        let path = directory.path().join(format!("{valid}.sqlite"));
        let service = app.open_managed(path, "fixture-v1").unwrap();
        let run = service.submit("check status".into()).await.unwrap();
        let _ = service.process_one().await;
        let events = service.events(&run).await.unwrap();
        assert_eq!(
            events
                .iter()
                .any(|event| matches!(event.event, RunEventKind::RunFinished { .. })),
            valid
        );
        assert_eq!(
            events
                .iter()
                .any(|event| matches!(event.event, RunEventKind::RunFailed { .. })),
            !valid
        );
    }
}

#[tokio::test]
async fn event_session_commits_valid_answers_atomically() {
    use lc_sessions::{EventSessionManager, FileEventStore};
    use std::sync::Arc;

    let directory = tempfile::tempdir().unwrap();
    let open = || EventSessionManager::new(Arc::new(FileEventStore::new(directory.path())));
    let before_restart = open();
    let session = before_restart.create_session().await.unwrap();
    let valid = app("{\"passed\":true}");
    let invalid = app("unstructured");
    assert_eq!(
        valid
            .invoke_session(&before_restart, &session, "first message")
            .await
            .unwrap(),
        Answer { passed: true }
    );
    assert!(invalid
        .invoke_session(&before_restart, &session, "failed message")
        .await
        .is_err());
    drop(before_restart);

    let after_restart = open();
    let history = after_restart.history(&session).await.unwrap();
    assert_eq!(history.len(), 2);
    assert_eq!(history[0].content, "first message");
    assert_eq!(history[1].content, "{\"passed\":true}");
}

#[tokio::test]
async fn application_recall_observes_scope_and_source_revocation() {
    use lc_memory::layered::{LayeredMemory, MemoryScope, RunRecord};
    use std::sync::Arc;
    use tokio::sync::Mutex;

    let private = MemoryScope::project("tenant", "project");
    let outsider = MemoryScope::project("other", "project");
    let mut memory = LayeredMemory::new();
    let source = RunRecord {
        run_id: "source".into(),
        scope: private.clone(),
        topic: Some("build".into()),
        version: 1,
        content: "toolchain must remain on Rust 1.85".into(),
        authorized: true,
        updated_at_ms: 0,
    };
    memory.try_put_run(source.clone()).unwrap();
    assert_eq!(memory.consolidate("batch", &[source]).created, 1);
    let id = memory.entries().next().unwrap().id.clone();
    memory.activate(&id, "verified").unwrap();
    let memory = Arc::new(Mutex::new(memory));

    let application = |scope| {
        AgentApplication::build(AgentBuilder::new().llm(Fixture("ok")))
            .unwrap()
            .with_layered_recall(memory.clone(), scope, 1024)
    };
    let own = application(private);
    let foreign = application(outsider);
    let initial = own.recall("Rust").await.unwrap();
    assert_eq!(initial.items.len(), 1);
    assert_eq!(initial.items[0].citations[0].source_id, "source");
    assert!(foreign.recall("Rust").await.unwrap().items.is_empty());
    assert_eq!(
        memory
            .lock()
            .await
            .expire_runs(&MemoryScope::tenant("other"), 1000, 1),
        0
    );
    let scope = MemoryScope::project("tenant", "project");
    assert_eq!(memory.lock().await.expire_runs(&scope, 1000, 1), 1);
    assert_eq!(memory.lock().await.expire_runs(&scope, 1000, 1), 0);
    assert!(own.recall("Rust").await.unwrap().items.is_empty());
}

#[tokio::test]
async fn versioned_application_workers_keep_their_original_runs() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("versioned.sqlite");
    let app = app("{\"passed\":true}");
    let old = app
        .open_managed_versioned(&path, "fixture", "v1", 16)
        .unwrap();
    let old_run = old.submit("old task".into()).await.unwrap();
    let new = app
        .open_managed_versioned(&path, "fixture", "v2", 16)
        .unwrap();
    let new_run = new.submit("new task".into()).await.unwrap();
    assert_eq!(
        new.process_one().await.unwrap().as_deref(),
        Some(new_run.as_str())
    );
    assert!(new.process_one().await.unwrap().is_none());
    assert_eq!(
        old.process_one().await.unwrap().as_deref(),
        Some(old_run.as_str())
    );
}

#[cfg(feature = "graph")]
#[tokio::test]
async fn graph_approval_reopens_and_resumes_the_exact_run() {
    use langchainrust::managed_graph::{wait_for_graph, ManagedGraph, ManagedGraphTrigger};
    use lc_langgraph::{
        AgentState, FileCheckpointer, GraphBuilder, GraphError, InterruptibleNode, NodeResult,
        StateUpdate, END, START,
    };
    use lc_runtime::managed::{self, Action, Command};
    use serde_json::{json, Value};
    use std::{
        future::Future,
        sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        },
    };

    let directory = tempfile::tempdir().unwrap();
    let executions = Arc::new(AtomicUsize::new(0));
    let factory = || {
        let checkpoints = directory.path().join("graphs");
        let calls = executions.clone();
        ManagedGraph::new(
            "approval-graph-v1",
            move |namespace, _step| {
                let calls = calls.clone();
                let graph = GraphBuilder::new()
                    .add_node(InterruptibleNode::new(
                        "approval",
                        move |state: &AgentState, answer: Option<&Value>| {
                            let answer = answer.cloned();
                            let mut state = state.clone();
                            let calls = calls.clone();
                            Box::pin(async move {
                                let Some(answer) = answer else {
                                    calls.fetch_add(1, Ordering::SeqCst);
                                    if state.input == "timer" {
                                        return wait_for_graph(
                                            ManagedGraphTrigger::Timer { delay_ms: 1 },
                                            json!("wait for child fixture"),
                                        );
                                    }
                                    return Err(GraphError::InterruptRequest {
                                        payload: json!({"question":"Approve this change?"}),
                                    });
                                };
                                state.set_output(format!("{}:{answer}", state.input));
                                Ok(StateUpdate::full(state))
                            })
                                as Pin<Box<dyn Future<Output = NodeResult<AgentState>> + Send>>
                        },
                    ))
                    .add_edge(START, "approval")
                    .add_edge("approval", END)
                    .compile()
                    .map_err(|error| error.to_string())?;
                let store = FileCheckpointer::new(checkpoints.join(namespace))
                    .map_err(|error| error.to_string())?;
                Ok(graph.with_checkpointer(store))
            },
            |step| Ok(AgentState::new(step.input.clone())),
            |state| state.output.ok_or("graph output missing".into()),
        )
        .unwrap()
    };
    let path = directory.path().join("managed.sqlite");
    let before_restart = managed::open(&path, factory()).unwrap();
    let first = before_restart.submit("first".into()).await.unwrap();
    let second = before_restart.submit("second".into()).await.unwrap();
    before_restart.process_one().await.unwrap();
    before_restart.process_one().await.unwrap();
    let waiting = before_restart.managed_view(&first, None).await.unwrap();
    assert_eq!(waiting.key.as_deref(), Some("graph-interrupt"));
    assert_eq!(executions.load(Ordering::SeqCst), 2);
    drop(before_restart);

    let service = managed::open(&path, factory()).unwrap();
    service
        .command(
            &first,
            None,
            Command {
                id: "approve".into(),
                expected: waiting.version,
                action: Action::Answer {
                    generation: waiting.generation,
                    key: waiting.key.unwrap(),
                    value: json!(true),
                },
            },
        )
        .await
        .unwrap();
    assert_eq!(
        service.process_one().await.unwrap().as_deref(),
        Some(first.as_str())
    );
    assert_eq!(executions.load(Ordering::SeqCst), 2);
    let events = service.events(&first).await.unwrap();
    assert!(events.iter().any(|event| matches!(&event.event, RunEventKind::RunFinished { output, .. } if output == "first:true")));
    assert_eq!(
        service
            .managed_view(&second, None)
            .await
            .unwrap()
            .key
            .as_deref(),
        Some("graph-interrupt")
    );
    let timed = service.submit("timer".into()).await.unwrap();
    assert_eq!(
        service.process_one().await.unwrap().as_deref(),
        Some(timed.as_str())
    );
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    assert_eq!(
        service.process_one().await.unwrap().as_deref(),
        Some(timed.as_str())
    );
    assert_eq!(executions.load(Ordering::SeqCst), 3);
    assert!(service.events(&timed).await.unwrap().iter().any(|event| matches!(
        &event.event, RunEventKind::RunFinished { output, .. } if output.contains("\"kind\":\"wake\"")
    )));
}

#[cfg(feature = "a2a")]
#[tokio::test]
async fn managed_a2a_child_uses_one_create_across_worker_reopen() {
    use axum::{extract::State, routing::post, Json, Router};
    use langchainrust::managed_a2a::ManagedA2aChild;
    use lc_a2a::{client::delegation::Branch, A2AClient, A2AMessage};
    use lc_runtime::managed::{self, ManagedTask, Next, Step, Wait};
    use serde_json::{json, Value};
    use std::sync::{Arc, Mutex};

    type Calls = Arc<Mutex<Vec<String>>>;
    async fn rpc(State(calls): State<Calls>, Json(request): Json<Value>) -> Json<Value> {
        let method = request["method"].as_str().unwrap();
        calls.lock().unwrap().push(method.into());
        if method == "SendMessage" {
            assert!(request["params"]["message"]["messageId"]
                .as_str()
                .unwrap()
                .starts_with("a2a-child-"));
        } else {
            assert_eq!(method, "GetTask");
            assert_eq!(request["params"]["id"], "child-task");
        }
        let state = if method == "SendMessage" {
            "working"
        } else {
            "completed"
        };
        Json(json!({"jsonrpc":"2.0", "id":request["id"], "result":{
            "task":{"id":"child-task","contextId":"child-context","status":{"state":state}}
        }}))
    }

    struct Parent(String);
    #[async_trait::async_trait]
    impl ManagedTask for Parent {
        async fn step(&self, step: Step) -> Result<Next, String> {
            let client = A2AClient::new(&self.0).map_err(|error| error.to_string())?;
            let helper = ManagedA2aChild::new(&client, "localhost-fixture-v1")?;
            let branch = Branch {
                tenant: step.tenant.clone().ok_or("missing tenant")?,
                parent: step.run_id.clone(),
                branch: "review".into(),
                attempt: 1,
                goal: step.version,
            };
            let mut binding = helper
                .start_or_recover(&step, branch.clone(), A2AMessage::user("review the result"))
                .await?;
            if step.checkpoint.is_null() {
                return Ok(Next::Wait(Wait::timer(0, json!({"await":"review"}))));
            }
            let report = helper.observe(&step, &branch, &mut binding).await?;
            if report.eligible {
                Ok(Next::Done("remote review completed".into()))
            } else {
                Err("review is not complete".into())
            }
        }
    }

    let calls = Calls::default();
    let router = Router::new()
        .route("/", post(rpc))
        .with_state(calls.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("managed.sqlite");
    let principal = lc_core::Principal::new("tenant", "alice");
    let open = || {
        managed::open(&path, Parent(endpoint.clone()))
            .unwrap()
            .with_multi_tenant(true)
    };
    let first = open();
    let id = first
        .submit_as(&principal, "parent task".into())
        .await
        .unwrap();
    let _ = first.process_one().await.unwrap();
    assert_eq!(*calls.lock().unwrap(), ["SendMessage"]);
    drop(first);
    let reopened = open();
    let _ = reopened.process_one().await.unwrap();
    assert_eq!(*calls.lock().unwrap(), ["SendMessage", "GetTask"]);
    let events = reopened.events_as(&id, Some(&principal)).await.unwrap();
    assert!(events.iter().any(|event| matches!(&event.event, RunEventKind::RunFinished { output, .. } if output == "remote review completed")));
    server.abort();
}

#[tokio::test]
async fn managed_local_child_reopens_and_keeps_admission_receipt() {
    use langchainrust::managed_child::{ManagedChildRun, ManagedChildService};
    use lc_runtime::{
        managed::{self, ManagedTask, Next, Step, Wait},
        runs::RunService,
    };
    use std::sync::Arc;

    struct Child;
    #[async_trait::async_trait]
    impl ManagedTask for Child {
        async fn step(&self, step: Step) -> Result<Next, String> {
            Ok(Next::Done(format!("child result for {}", step.input)))
        }
    }
    struct Parent {
        destination: Arc<RunService>,
        owner: lc_core::Principal,
        confirmed: Arc<tokio::sync::Mutex<Option<ManagedChildRun>>>,
    }
    #[async_trait::async_trait]
    impl ManagedTask for Parent {
        async fn step(&self, step: Step) -> Result<Next, String> {
            let destination = ManagedChildService::new(&self.destination, &self.owner, "worker")?;
            let child = destination
                .start_or_recover(&step, "validate", 1, step.input.clone())
                .await?;
            *self.confirmed.lock().await = Some(child.clone());
            if step.checkpoint.is_null() {
                return Ok(Next::Wait(Wait::timer(
                    0,
                    serde_json::json!({"child":child.run_id}),
                )));
            }
            let result = destination
                .inspect(&step, &child)
                .await?
                .ok_or("child is missing")?;
            Ok(Next::Done(
                result["output"]
                    .as_str()
                    .ok_or("child output missing")?
                    .to_string(),
            ))
        }
    }

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("parent.sqlite");
    let destination = Arc::new(
        managed::open(directory.path().join("child.sqlite"), Child)
            .unwrap()
            .with_multi_tenant(true),
    );
    let owner = lc_core::Principal::new("tenant", "operator");
    let confirmed = Arc::new(tokio::sync::Mutex::new(None));
    let open = || {
        managed::open(
            &path,
            Parent {
                destination: destination.clone(),
                owner: owner.clone(),
                confirmed: confirmed.clone(),
            },
        )
        .unwrap()
        .with_multi_tenant(true)
    };
    let before_restart = open();
    let run = before_restart
        .submit_as(&owner, "check status".into())
        .await
        .unwrap();
    before_restart.process_one().await.unwrap();
    drop(before_restart);
    let child = destination
        .process_one()
        .await
        .unwrap()
        .expect("child should be independently queued");
    let after_restart = open();
    after_restart.process_one().await.unwrap();
    assert!(
        destination.process_one().await.unwrap().is_none(),
        "parent replay duplicated child admission"
    );
    let child_events = destination.events_as(&child, Some(&owner)).await.unwrap();
    assert_eq!(
        child_events
            .iter()
            .filter(|e| matches!(&e.event, RunEventKind::RunStarted { .. }))
            .count(),
        1
    );
    let parent_events = after_restart.events_as(&run, Some(&owner)).await.unwrap();
    assert!(parent_events.iter().any(|event| matches!(&event.event, RunEventKind::RunFinished { output, .. } if output == "child result for check status")));
    let cancelled = after_restart
        .submit_as(&owner, "unstarted child".into())
        .await
        .unwrap();
    after_restart.process_one().await.unwrap();
    let receipt = confirmed.lock().await.clone().unwrap();
    let children = ManagedChildService::new(&destination, &owner, "worker").unwrap();
    assert!(children
        .cancel_after_parent(&after_restart, &owner, &receipt)
        .await
        .is_err());
    after_restart
        .cancel_as(&cancelled, Some(&owner))
        .await
        .unwrap();
    assert_eq!(
        children
            .cancel_after_parent(&after_restart, &owner, &receipt)
            .await
            .unwrap(),
        lc_runtime::progress::TaskPhase::Cancelled
    );
    assert!(destination.process_one().await.unwrap().is_none());
}

#[tokio::test]
async fn offline_experiment_pairs_only_authorized_terminal_runs() {
    use langchainrust::managed_experiment::{ExperimentError, ExperimentManifest, ExperimentPair};
    use lc_core::Principal;

    let directory = tempfile::tempdir().unwrap();
    let runtime = app(r#"{"passed":true}"#)
        .open_managed(directory.path().join("runs.db"), "evaluation-v1")
        .unwrap()
        .with_multi_tenant(true);
    let alice = Principal::new("tenant", "alice");
    let bob = Principal::new("tenant", "bob");
    let one = runtime
        .submit_as(&alice, "case prompt".into())
        .await
        .unwrap();
    let two = runtime
        .submit_as(&alice, "case prompt".into())
        .await
        .unwrap();
    let manifest = ExperimentManifest {
        schema_version: 1,
        dataset: "case-set/v1".into(),
        baseline: "baseline/model".into(),
        candidate: "candidate/model".into(),
        pairs: vec![ExperimentPair {
            case: "representative".into(),
            repetition: 0,
            baseline_run: one,
            candidate_run: two,
        }],
    };
    assert!(matches!(
        manifest.clone().compare(&runtime, Some(&alice)).await,
        Err(ExperimentError::NotTerminal { .. })
    ));
    runtime.process_one().await.unwrap();
    runtime.process_one().await.unwrap();
    assert!(matches!(
        manifest.clone().compare(&runtime, Some(&bob)).await,
        Err(ExperimentError::Export { .. })
    ));
    let mut duplicate = manifest.clone();
    duplicate.pairs.push(duplicate.pairs[0].clone());
    assert!(matches!(
        duplicate.validate(),
        Err(ExperimentError::Manifest(_))
    ));
    let report = manifest.compare(&runtime, Some(&alice)).await.unwrap();
    assert_eq!(report.observations.len(), 1);
    assert_eq!(report.observations[0].comparison.baseline_tool_starts, 0);
    assert!(!serde_json::to_string(&report)
        .unwrap()
        .contains("case prompt"));
}

#[cfg(feature = "graph")]
#[tokio::test]
async fn nested_managed_graph_restores_each_enclosing_checkpoint_after_reopen() {
    use langchainrust::managed_graph::{wait_for_graph, ManagedGraph, ManagedGraphTrigger};
    use lc_langgraph::{
        AgentState, FileCheckpointer, GraphBuilder, InterruptibleNode, NodeResult, StateUpdate,
        END, START,
    };
    use lc_runtime::managed::{self, Action, Command};
    use serde_json::{json, Value};
    use std::{
        future::Future,
        sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        },
    };

    let directory = tempfile::tempdir().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let factory = || {
        let root = directory.path().join("graphs");
        let calls = calls.clone();
        ManagedGraph::new(
            "nested-test",
            move |namespace, _| {
                let root = root.join(namespace);
                let calls = calls.clone();
                let leaf = GraphBuilder::new()
                    .add_node_fn("prepare", move |s: &AgentState| {
                        calls.fetch_add(1, Ordering::SeqCst);
                        Ok(StateUpdate::full(s.clone()))
                    })
                    .add_node(InterruptibleNode::new(
                        "ask",
                        |s: &AgentState, answer: Option<&Value>| {
                            let mut state = s.clone();
                            let answer = answer.cloned();
                            Box::pin(async move {
                                let Some(answer) = answer else {
                                    return wait_for_graph(
                                        ManagedGraphTrigger::Human,
                                        json!({"question":"allow?"}),
                                    );
                                };
                                state.set_output(format!("{}:{answer}", state.input));
                                Ok(StateUpdate::full(state))
                            })
                                as Pin<Box<dyn Future<Output = NodeResult<AgentState>> + Send>>
                        },
                    ))
                    .add_edge(START, "prepare")
                    .add_edge("prepare", "ask")
                    .add_edge("ask", END)
                    .compile()
                    .map_err(|e| e.to_string())?
                    .with_checkpointer(
                        FileCheckpointer::new(root.join("leaf")).map_err(|e| e.to_string())?,
                    );
                let middle = GraphBuilder::new()
                    .add_subgraph_same_state("leaf", leaf)
                    .add_edge(START, "leaf")
                    .add_edge("leaf", END)
                    .compile()
                    .map_err(|e| e.to_string())?
                    .with_checkpointer(
                        FileCheckpointer::new(root.join("middle")).map_err(|e| e.to_string())?,
                    );
                let graph = GraphBuilder::new()
                    .add_subgraph_same_state("middle", middle)
                    .add_edge(START, "middle")
                    .add_edge("middle", END)
                    .compile()
                    .map_err(|e| e.to_string())?
                    .with_checkpointer(
                        FileCheckpointer::new(root.join("outer")).map_err(|e| e.to_string())?,
                    );
                Ok(graph)
            },
            |step| Ok(AgentState::new(step.input.clone())),
            |state| state.output.ok_or_else(|| "nested output missing".into()),
        )
        .unwrap()
        .with_goal_replan(|state, step| {
            assert_eq!(state.input, "original");
            let mut state = state;
            state.input = step.instructions.last().ok_or("revision missing")?.clone();
            Ok(state)
        })
    };
    let path = directory.path().join("nested.db");
    let runtime = managed::open(&path, factory()).unwrap();
    let run = runtime.submit("source".into()).await.unwrap();
    assert_eq!(runtime.process_one().await.unwrap(), Some(run.clone()));
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    let pending = runtime.managed_view(&run, None).await.unwrap();
    assert!(pending.awaiting_answer);
    drop(runtime);
    let runtime = managed::open(&path, factory()).unwrap();
    runtime
        .command(
            &run,
            None,
            Command {
                id: "confirm".into(),
                expected: pending.version,
                action: Action::Answer {
                    generation: pending.generation,
                    key: pending.key.unwrap(),
                    value: json!(true),
                },
            },
        )
        .await
        .unwrap();
    assert_eq!(runtime.process_one().await.unwrap(), Some(run.clone()));
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    let events = runtime.events(&run).await.unwrap();
    assert!(events.iter().any(|e| matches!(&e.event,
        RunEventKind::RunFinished { output, .. } if output == "source:true")));
    let revised = runtime.submit("original".into()).await.unwrap();
    assert_eq!(runtime.process_one().await.unwrap(), Some(revised.clone()));
    let old_wait = runtime.managed_view(&revised, None).await.unwrap();
    let revision = runtime
        .command(
            &revised,
            None,
            Command {
                id: "revise".into(),
                expected: old_wait.version,
                action: Action::Revise {
                    text: "new-goal".into(),
                },
            },
        )
        .await
        .unwrap();
    runtime
        .command(
            &revised,
            None,
            Command {
                id: "old-answer".into(),
                expected: revision.version,
                action: Action::Answer {
                    generation: old_wait.generation,
                    key: old_wait.key.unwrap(),
                    value: json!("must-not-complete-the-new-goal"),
                },
            },
        )
        .await
        .unwrap();
    assert_eq!(runtime.process_one().await.unwrap(), Some(revised.clone()));
    let after_replan = runtime.managed_view(&revised, None).await.unwrap();
    assert!(after_replan.awaiting_answer);
    assert_ne!(after_replan.generation, old_wait.generation);
    assert_eq!(calls.load(Ordering::SeqCst), 3);
    runtime
        .command(
            &revised,
            None,
            Command {
                id: "answer-new-generation".into(),
                expected: after_replan.version,
                action: Action::Answer {
                    generation: after_replan.generation,
                    key: after_replan.key.unwrap(),
                    value: json!(true),
                },
            },
        )
        .await
        .unwrap();
    assert_eq!(runtime.process_one().await.unwrap(), Some(revised.clone()));
    let events = runtime.events(&revised).await.unwrap();
    assert!(events.iter().any(|e| matches!(&e.event,
        RunEventKind::RunFinished { output, .. } if output == "new-goal:true")));
}

#[tokio::test]
async fn managed_entry_keeps_completion_hook_order_and_releases_a_denied_admission() {
    use lc_agents::hooks::{AgentHook, CompletionAction, CompletionContext, CompletionId};
    use std::sync::{Arc, Mutex};

    struct Hook {
        name: &'static str,
        deny: bool,
        seen: Arc<Mutex<Vec<&'static str>>>,
    }
    impl AgentHook for Hook {
        fn on_before_completion(&self, _: &mut CompletionContext) -> CompletionAction {
            self.seen.lock().unwrap().push(self.name);
            if self.deny {
                CompletionAction::Reject {
                    reason: "request policy denied".into(),
                }
            } else {
                CompletionAction::Continue
            }
        }
        fn on_completion_cancelled(&self, _: CompletionId) {
            self.seen.lock().unwrap().push("cancelled");
        }
    }

    let order = Arc::new(Mutex::new(Vec::new()));
    let executor = AgentBuilder::new()
        .llm(Fixture("the model must remain undispatched"))
        .build_executor()
        .unwrap()
        .hook(Hook {
            name: "quota",
            deny: false,
            seen: order.clone(),
        })
        .hook(Hook {
            name: "policy",
            deny: true,
            seen: order.clone(),
        });
    let application = Arc::new(AgentApplication::from_executor(executor));
    assert!(application.invoke("input").await.is_err());
    assert_eq!(
        order.lock().unwrap().as_slice(),
        ["quota", "policy", "cancelled", "cancelled"]
    );
    order.lock().unwrap().clear();
    let stream = application
        .stream("stream input")
        .await
        .collect::<Vec<_>>()
        .await;
    assert!(stream.iter().any(Result::is_err));
    assert_eq!(
        order.lock().unwrap().as_slice(),
        ["quota", "policy", "cancelled", "cancelled"]
    );
    order.lock().unwrap().clear();

    let directory = tempfile::tempdir().unwrap();
    let managed = application
        .open_managed(directory.path().join("blocked.db"), "ordered-policy")
        .unwrap();
    let id = managed.submit("input".into()).await.unwrap();
    assert_eq!(managed.process_one().await.unwrap(), Some(id.clone()));
    let events = managed.events(&id).await.unwrap();
    assert!(events
        .iter()
        .any(|e| matches!(&e.event, RunEventKind::RunFailed { .. })));
    assert_eq!(
        order.lock().unwrap().as_slice(),
        ["quota", "policy", "cancelled", "cancelled"]
    );
}

#[tokio::test]
async fn managed_session_projects_only_successful_authorized_runs_once_after_compaction() {
    use langchainrust::managed_session::ManagedSession;
    use lc_agents::hooks::{AgentHook, CompletionAction, CompletionContext};
    use lc_core::Principal;
    use lc_sessions::{
        events::{AutoCompaction, EventPayload, EventStore, FileEventStore},
        EventSessionManager,
    };
    use std::sync::{Arc, Mutex};

    struct Capture(Arc<Mutex<Vec<String>>>);
    impl AgentHook for Capture {
        fn on_before_completion(&self, ctx: &mut CompletionContext) -> CompletionAction {
            self.0
                .lock()
                .unwrap()
                .extend(ctx.messages.iter().map(|m| m.content.clone()));
            CompletionAction::Continue
        }
    }
    let directory = tempfile::tempdir().unwrap();
    let sessions_path = directory.path().join("sessions");
    let sessions = || {
        Arc::new(
            EventSessionManager::new(Arc::new(FileEventStore::new(&sessions_path)))
                .with_auto_compaction(AutoCompaction::new(1).unwrap()),
        )
    };
    let first_sessions = sessions();
    let session_id = first_sessions.create_session().await.unwrap();
    let binding = |manager| {
        ManagedSession::new(
            manager,
            "tenant".into(),
            session_id.clone(),
            "managed-transcript-test".into(),
            4_096,
        )
        .unwrap()
    };
    let seen = Arc::new(Mutex::new(Vec::new()));
    let executor = AgentBuilder::new()
        .llm(Fixture("confirmed output"))
        .build_executor()
        .unwrap()
        .hook(Capture(seen.clone()));
    let app = Arc::new(AgentApplication::from_executor(executor));
    let owner = Principal::new("tenant", "owner");
    let foreign = Principal::new("tenant", "foreign");
    let path = directory.path().join("runs.db");
    let first = app
        .open_managed_session(&path, "session-fixture", binding(first_sessions))
        .unwrap();
    let id = first
        .submit_as(&owner, "earlier question".into())
        .await
        .unwrap();
    assert!(binding(sessions())
        .project_completed(&first, &owner, &id)
        .await
        .is_err());
    first.process_one().await.unwrap();
    assert!(binding(sessions())
        .project_completed(&first, &foreign, &id)
        .await
        .is_err());
    assert!(binding(sessions())
        .project_completed(&first, &owner, &id)
        .await
        .unwrap());
    drop(first);

    let reopened = app
        .open_managed_session(&path, "session-fixture", binding(sessions()))
        .unwrap();
    let follow_up = reopened
        .submit_as(&owner, "follow-up question".into())
        .await
        .unwrap();
    reopened.process_one().await.unwrap();
    assert!(seen
        .lock()
        .unwrap()
        .iter()
        .any(|input| input.contains("Prior session turns")
            && input.contains("earlier question")
            && input.contains("follow-up question")));
    assert!(binding(sessions())
        .project_completed(&reopened, &owner, &follow_up)
        .await
        .unwrap());
    let store = FileEventStore::new(&sessions_path);
    let records = store.read(&session_id, "main", None).await.unwrap();
    let retained_turn = records
        .iter()
        .find(|event| {
            matches!(&event.payload,
        EventPayload::UserMessage { content } if content == "follow-up question")
        })
        .unwrap();
    store
        .delete_before(&session_id, "main", retained_turn.id)
        .await
        .unwrap();
    assert!(!sessions()
        .history(&session_id)
        .await
        .unwrap()
        .iter()
        .any(|msg| msg.message_type == lc_schema::MessageType::Human
            && msg.content == "earlier question"));
    assert!(!binding(sessions())
        .project_completed(&reopened, &owner, &id)
        .await
        .unwrap());
    assert!(sessions()
        .history(&session_id)
        .await
        .unwrap()
        .iter()
        .any(|msg| msg.content == "follow-up question"));
}

#[tokio::test]
async fn independently_opened_managed_services_compete_for_the_same_budget() {
    use langchainrust::managed_budget::{ModelTaskPolicy, SharedManagedBudget};
    use lc_agents::adaptive_run::{
        AdaptiveRun, Call, ContextItem, Endpoints, Limits, Model, Revision, Step as PlanStep, Usage,
    };
    use lc_core::Principal;
    use lc_runtime::{managed, progress::TaskPhase};
    use std::sync::Arc;

    let directory = tempfile::tempdir().unwrap();
    let ledger_path = directory.path().join("ledger");
    let tenant = "tenant";
    let parent = "parent";
    let ledger = AdaptiveRun::create(
        &ledger_path,
        tenant,
        parent,
        Limits {
            calls: 1,
            tokens: 1_000,
            ..Limits::default()
        },
        vec![PlanStep::new("a", "route"), PlanStep::new("b", "route")],
    )
    .unwrap();
    let service = |branch: &'static str, id: &'static str| {
        let store = SharedManagedBudget::open(&ledger_path, tenant.into(), parent.into()).unwrap();
        let mut endpoints = Endpoints::new();
        endpoints.insert("fixture".into(), Arc::new(Fixture(branch)));
        let task = store
            .model_task(
                ModelTaskPolicy {
                    child_run: id.into(),
                    step: branch.into(),
                    profile: "bounded-fixture".into(),
                    revision: Revision::default(),
                },
                Arc::new(endpoints),
                move |step| {
                    Ok(Call::new(
                        "replaced by host binding",
                        branch,
                        20,
                        vec![ContextItem::required(
                            "tenant",
                            "authorized-input",
                            &step.input,
                            10,
                        )],
                        vec![Model::priced("fixture", 100, 1, "v1")],
                    ))
                },
                |_, _| true,
            )
            .unwrap();
        managed::open(directory.path().join(format!("{branch}.db")), task)
            .unwrap()
            .with_multi_tenant(true)
    };
    let a = service("a", "child-a");
    let b = service("b", "child-b");
    let owner = Principal::new(tenant, "operator");
    a.submit_with_id_as(&owner, "unexpected-child".into(), "wrong run".into())
        .await
        .unwrap();
    assert_eq!(
        a.process_one().await.unwrap().as_deref(),
        Some("unexpected-child")
    );
    assert_eq!(
        a.progress_as("unexpected-child", Some(&owner))
            .await
            .unwrap()
            .unwrap()
            .phase,
        TaskPhase::Failed
    );
    assert_eq!(ledger.usage().unwrap(), Usage::default());
    a.submit_with_id_as(&owner, "child-a".into(), "input".into())
        .await
        .unwrap();
    b.submit_with_id_as(&owner, "child-b".into(), "input".into())
        .await
        .unwrap();
    let (a_outcome, b_outcome) = tokio::join!(a.process_one(), b.process_one());
    assert_eq!(a_outcome.unwrap().as_deref(), Some("child-a"));
    assert_eq!(b_outcome.unwrap().as_deref(), Some("child-b"));
    let x = a
        .progress_as("child-a", Some(&owner))
        .await
        .unwrap()
        .unwrap();
    let y = b
        .progress_as("child-b", Some(&owner))
        .await
        .unwrap()
        .unwrap();
    assert!(matches!(
        (x.phase, y.phase),
        (TaskPhase::Succeeded, TaskPhase::Failed) | (TaskPhase::Failed, TaskPhase::Succeeded)
    ));
    assert_eq!(
        ledger.usage().unwrap(),
        Usage {
            cost: 1,
            tokens: 30
        }
    );
    SharedManagedBudget::open(&ledger_path, tenant.into(), parent.into())
        .unwrap()
        .cancel()
        .await
        .unwrap();
    assert!(ledger.is_cancelled().unwrap());
}
