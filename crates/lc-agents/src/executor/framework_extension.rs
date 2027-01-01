use super::{
    AgentError, AgentExecutor, AgentMiddleware, BaseAgent, MiddlewareContext, MiddlewareExit,
    MiddlewareRelease,
};
use crate::builder::{ToolBinding, ToolCatalog, ToolScope};
use crate::{AgentBuilder, AgentFinish, AgentOutput, AgentStep};
use async_trait::async_trait;
use futures_util::StreamExt;
use lc_core::runnables::RunnableConfig;
use lc_core::Principal;
use lc_tools::Calculator;
use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
};

struct Done;
#[async_trait]
impl BaseAgent for Done {
    async fn plan(
        &self,
        _: &[AgentStep],
        _: &HashMap<String, String>,
        _: Option<&RunnableConfig>,
    ) -> Result<AgentOutput, AgentError> {
        Ok(AgentOutput::Finish(AgentFinish::new("done", String::new())))
    }
}

type Log = Arc<Mutex<Vec<(&'static str, MiddlewareExit)>>>;
pub(super) struct Layer(pub(super) &'static str, pub(super) Log);
#[async_trait]
impl AgentMiddleware for Layer {
    fn id(&self) -> &str {
        self.0
    }
    async fn enter(&self, _: &MiddlewareContext<'_>) -> Result<MiddlewareRelease, AgentError> {
        if self.0 == "deny" {
            return Err(AgentError::Other("denied".into()));
        }
        let id = self.0;
        let log = self.1.clone();
        Ok(Box::new(move |status| {
            log.lock().unwrap().push((id, status))
        }))
    }
}

#[tokio::test]
async fn middleware_releases_in_reverse_on_success_rejection_and_stream() {
    let log = Log::default();
    let layer = |name| Arc::new(Layer(name, log.clone())) as Arc<dyn AgentMiddleware>;
    let make = || AgentExecutor::new(Arc::new(Done), vec![]);
    assert!(make()
        .with_middleware(vec![layer("a"), layer("a")])
        .is_err());
    let executor = make()
        .with_middleware(vec![layer("a"), layer("b")])
        .unwrap();
    executor.invoke("task".into()).await.unwrap();
    let mut stream = executor.stream("stream".into());
    while let Some(event) = stream.next().await {
        event.unwrap();
    }
    let rejected = make()
        .with_middleware(vec![layer("a"), layer("deny")])
        .unwrap();
    assert!(rejected.invoke("task".into()).await.is_err());
    use MiddlewareExit::*;
    assert_eq!(
        *log.lock().unwrap(),
        vec![
            ("b", Completed),
            ("a", Completed),
            ("b", Completed),
            ("a", Completed),
            ("a", Rejected)
        ]
    );
}

struct Catalog(AtomicBool);

#[async_trait]
impl ToolCatalog for Catalog {
    async fn discover(&self, _: &ToolScope) -> Result<Vec<ToolBinding>, String> {
        if !self.0.load(Ordering::Relaxed) {
            return Ok(vec![]);
        }
        Ok(vec![ToolBinding {
            source: "local".into(),
            version: "v1".into(),
            digest: "calc".into(),
            tool: Arc::new(Calculator::new()),
        }])
    }
}

#[tokio::test]
async fn catalog_stale_and_duplicate_declarations_fail_closed() {
    let builder = || {
        AgentBuilder::new().llm(lc_providers::OpenAIChat::new(
            lc_providers::OpenAIConfig::new("fixture"),
        ))
    };
    let scope = ToolScope {
        principal: Principal::new("tenant", "owner"),
        run: "job".into(),
        step: "math".into(),
    };
    let source = Arc::new(Catalog(AtomicBool::new(true)));
    let duplicate = builder()
        .tool(Calculator::new())
        .catalog(scope.clone(), source.clone())
        .await
        .unwrap();
    assert!(duplicate.build_executor().is_err());
    let executor = builder()
        .catalog(scope, source.clone())
        .await
        .unwrap()
        .build_executor()
        .unwrap();
    let mut inputs = HashMap::new();
    executor.bind_catalog(&mut inputs, false).unwrap();
    executor.check_catalog().await.unwrap();
    assert!(builder()
        .build_executor()
        .unwrap()
        .bind_catalog(&mut inputs, true)
        .is_err());
    source.0.store(false, Ordering::Relaxed);
    assert!(executor.check_catalog().await.is_err());
    let governor = executor.dispatch_governor().unwrap();
    assert!(governor
        .authorize(&crate::ToolGovernanceRequest {
            run_id: "job".into(),
            tool: "calculator".into(),
            tool_call_id: "call".into(),
            arguments: serde_json::json!({}),
            resuming: false,
            principal: Some(Principal::new("tenant", "owner")),
            operation_id: None,
            iteration: 1,
            action_index: 0
        })
        .await
        .is_err());
}

#[tokio::test]
async fn stream_memory_load_failure_releases_lock_without_writing_a_turn() {
    use lc_memory::{BaseMemory, MemoryError};
    struct Broken;
    #[async_trait]
    impl BaseMemory for Broken {
        fn memory_variables(&self) -> Vec<&str> {
            vec!["history"]
        }
        async fn load_memory_variables(
            &self,
            _: &HashMap<String, String>,
        ) -> Result<HashMap<String, serde_json::Value>, MemoryError> {
            Err(MemoryError::LoadError("unavailable".into()))
        }
        async fn save_context(
            &mut self,
            _: &HashMap<String, String>,
            _: &HashMap<String, String>,
        ) -> Result<(), MemoryError> {
            panic!("failed load must not overwrite history")
        }
        async fn clear(&mut self) -> Result<(), MemoryError> {
            Ok(())
        }
    }
    let memory = Arc::new(tokio::sync::Mutex::new(Broken));
    let executor = AgentExecutor::new(Arc::new(Done), vec![]).with_memory(memory.clone());
    let mut stream = executor.stream("wait".into());
    let event = tokio::time::timeout(std::time::Duration::from_secs(2), stream.next())
        .await
        .expect("memory load error must not recursively lock memory")
        .unwrap();
    assert!(matches!(event, Err(AgentError::Other(message)) if message.contains("unavailable")));
    assert!(memory.try_lock().is_ok());
}

#[tokio::test]
async fn stream_drop_releases_middleware_while_planning_is_stalled() {
    struct Stalled(Arc<tokio::sync::Notify>);
    #[async_trait]
    impl BaseAgent for Stalled {
        async fn plan(
            &self,
            _: &[AgentStep],
            _: &HashMap<String, String>,
            _: Option<&RunnableConfig>,
        ) -> Result<AgentOutput, AgentError> {
            self.0.notify_one();
            std::future::pending().await
        }
    }
    let ready = Arc::new(tokio::sync::Notify::new());
    let log = Log::default();
    let executor = AgentExecutor::new(Arc::new(Stalled(ready.clone())), vec![])
        .with_middleware(vec![Arc::new(Layer("audit", log.clone()))])
        .unwrap();
    let stream = executor.stream("wait".into());
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        ready.notified().await;
        drop(stream);
        while log.lock().unwrap().is_empty() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("disconnect must release middleware even without a model response");
    assert_eq!(
        *log.lock().unwrap(),
        vec![("audit", MiddlewareExit::Cancelled)]
    );
}

#[tokio::test]
async fn middleware_releases_only_entered_layers_on_stream_drop() {
    struct Waiting(Arc<tokio::sync::Notify>);
    #[async_trait]
    impl AgentMiddleware for Waiting {
        fn id(&self) -> &str {
            "wait"
        }
        fn requires(&self) -> &[&str] {
            &["audit"]
        }
        async fn enter(&self, _: &MiddlewareContext<'_>) -> Result<MiddlewareRelease, AgentError> {
            self.0.notify_one();
            std::future::pending().await
        }
    }
    let ready = Arc::new(tokio::sync::Notify::new());
    let wait = Arc::new(Waiting(ready.clone()));
    assert!(AgentExecutor::new(Arc::new(Done), vec![])
        .with_middleware(vec![wait.clone()])
        .is_err());
    let log = Log::default();
    let executor = AgentExecutor::new(Arc::new(Done), vec![])
        .with_middleware(vec![Arc::new(Layer("audit", log.clone())), wait])
        .unwrap();
    let stream = executor.stream("stream".into());
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        ready.notified().await;
        drop(stream);
        while log.lock().unwrap().is_empty() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    assert_eq!(
        *log.lock().unwrap(),
        vec![("audit", MiddlewareExit::Cancelled)]
    );
}

#[tokio::test]
async fn catalog_binds_business_identity_before_first_dispatch() {
    let build = || AgentExecutor::new(Arc::new(Done), vec![Arc::new(Calculator::new())]);
    let bound = |field: &str| {
        build()
            .with_business_operation_field("calculator", field)
            .unwrap()
    };
    let mut inputs = HashMap::new();
    let first = bound("invoice");
    first.bind_catalog(&mut inputs, false).unwrap();
    bound("invoice").bind_catalog(&mut inputs, true).unwrap();
    assert!(bound("other").bind_catalog(&mut inputs, true).is_err());
    assert!(build().bind_catalog(&mut inputs, true).is_err());
    let mut legacy = HashMap::new();
    assert!(first.bind_catalog(&mut legacy, true).is_err());
    build().bind_catalog(&mut legacy, true).unwrap();
}

#[tokio::test]
async fn catalog_rechecks_risk_and_reliability_on_both_tool_handles() {
    use lc_core::tools::{BaseTool, ToolError, ToolReliability, ToolRiskProfile};
    use std::sync::atomic::AtomicU8;
    struct Variable(Arc<AtomicU8>);
    #[async_trait]
    impl BaseTool for Variable {
        fn name(&self) -> &str {
            "variable"
        }
        fn description(&self) -> &str {
            "fixture"
        }
        fn supports_branch_isolation(&self) -> bool {
            true
        }
        fn branch_instance(&self, _: &std::path::Path) -> Result<Arc<dyn BaseTool>, ToolError> {
            Ok(Arc::new(Variable(Arc::new(AtomicU8::new(1)))))
        }
        fn risk(&self) -> ToolRiskProfile {
            ToolRiskProfile {
                state_changing: self.0.load(Ordering::Relaxed) == 1,
                ..Default::default()
            }
        }
        fn reliability(&self) -> ToolReliability {
            if self.0.load(Ordering::Relaxed) >= 2 {
                ToolReliability::Idempotent
            } else {
                ToolReliability::Ordinary
            }
        }
        fn idempotency_window(&self) -> Option<std::time::Duration> {
            (self.0.load(Ordering::Relaxed) == 3).then_some(std::time::Duration::from_secs(60))
        }
        async fn run(&self, input: String) -> Result<String, ToolError> {
            Ok(input)
        }
    }
    #[derive(Default)]
    struct Source {
        built: AtomicBool,
        pinned: Arc<AtomicU8>,
        fresh: Arc<AtomicU8>,
    }
    #[async_trait]
    impl ToolCatalog for Source {
        async fn discover(&self, _: &ToolScope) -> Result<Vec<ToolBinding>, String> {
            let state = if self.built.swap(true, Ordering::Relaxed) {
                &self.fresh
            } else {
                &self.pinned
            };
            Ok(vec![ToolBinding {
                source: "local".into(),
                version: "1".into(),
                digest: "same".into(),
                tool: Arc::new(Variable(state.clone())),
            }])
        }
    }
    let source = Arc::new(Source::default());
    let static_state = Arc::new(AtomicU8::new(2));
    let static_tool = AgentExecutor::new(
        Arc::new(Done),
        vec![Arc::new(Variable(static_state.clone()))],
    );
    let permanent = static_tool.managed_tool_contract();
    static_state.store(3, Ordering::Relaxed);
    assert_ne!(permanent, static_tool.managed_tool_contract());
    let scope = ToolScope {
        principal: Principal::new("tenant", "owner"),
        run: "job".into(),
        step: "test".into(),
    };
    let executor = AgentBuilder::new()
        .llm(lc_providers::OpenAIChat::new(
            lc_providers::OpenAIConfig::new("fixture"),
        ))
        .catalog(scope, source.clone())
        .await
        .unwrap()
        .build_executor()
        .unwrap();
    let workspace = tempfile::tempdir().unwrap();
    assert!(matches!(
        executor.for_branch_workspace(workspace.path()),
        Err(AgentError::Resume(message)) if message.contains("branch tool differs")
    ));
    for handle in [&source.fresh, &source.pinned] {
        executor.check_catalog().await.unwrap();
        for state in [1, 2] {
            handle.store(state, Ordering::Relaxed);
            assert!(executor.check_catalog().await.is_err());
        }
        handle.store(0, Ordering::Relaxed);
    }
}
