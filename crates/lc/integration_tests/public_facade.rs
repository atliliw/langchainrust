//! Consumer-side checks. Use only the facade for framework types.
use langchainrust::prelude::*;
use std::sync::Arc;

#[tokio::test]
async fn application_public_facade_typed_output_checks_access_and_terminal_state() {
    let temp = tempfile::tempdir().unwrap();
    let app = Arc::new(
        AgentApplication::build(AgentBuilder::new().llm(super::Fixture(r#"{"passed":true}"#)))
            .unwrap()
            .json::<super::Answer>(),
    );
    let _: ApplicationStream<super::Answer> = app.stream("preview").await;
    let service: RunService = app
        .open_managed(temp.path().join("jobs.db"), "v1")
        .unwrap()
        .with_multi_tenant(true);
    let who = AuthPrincipal::new("tenant", "owner");
    let other = AuthPrincipal::new("tenant", "other");
    let id = service.submit_as(&who, "check".into()).await.unwrap();
    assert_eq!(
        app.managed_output(&service, &id, Some(&who)).await.unwrap(),
        None
    );
    service.process_one().await.unwrap();
    for principal in [None, Some(&other)] {
        assert!(matches!(
            app.managed_output(&service, &id, principal).await,
            Err(ManagedOutputError::Run(_))
        ));
    }
    assert_eq!(
        app.managed_output(&service, &id, Some(&who)).await.unwrap(),
        Some(super::Answer { passed: true })
    );
    let cancelled = service.submit_as(&who, "stop".into()).await.unwrap();
    let view = service.managed_view(&cancelled, Some(&who)).await.unwrap();
    service
        .command(
            &cancelled,
            Some(&who),
            view.command("cancel", langchainrust::managed::Action::Cancel),
        )
        .await
        .unwrap();
    assert!(matches!(
        app.managed_output(&service, &cancelled, Some(&who)).await,
        Err(ManagedOutputError::Cancelled(_))
    ));
    let _: langchainrust::RunBudget = RunBudget::new(1.0).unwrap();
    let _: &langchainrust::runtime::runs::RunService = &service;
}

#[tokio::test]
async fn application_public_facade_reports_worker_failure() {
    let temp = tempfile::tempdir().unwrap();
    let app = super::app("invalid");
    let service = app.open_managed(temp.path().join("jobs.db"), "v1").unwrap();
    let id = service.submit("check".into()).await.unwrap();
    service.process_one().await.unwrap();
    assert!(matches!(
        app.managed_output(&service, &id, None).await,
        Err(ManagedOutputError::Failed(_))
    ));
    assert!(matches!(
        app.managed_output(&service, "missing", None).await,
        Err(ManagedOutputError::Run(RunError::NotFound(_)))
    ));
}

#[tokio::test]
async fn application_first_agent_stream_executes_the_tool_and_decodes_the_final_value() {
    use futures_util::StreamExt;
    use langchainrust::{testing::ScriptedChat, AgentStreamEvent};
    let script = ScriptedChat::new([
        r#"{"tool":"calculator","input":{"expression":"6 * 7"}}"#,
        r#"{"final":42}"#,
    ]);
    let app = AgentApplication::build(
        AgentBuilder::new()
            .llm(script.clone())
            .tool(Calculator::new())
            .tool_mode(ToolCallingMode::Json),
    )
    .unwrap()
    .json::<u32>();
    let mut stream = app.stream("What is 6 * 7?").await;
    let mut observed = Vec::new();
    let mut answers = Vec::new();
    while let Some(event) = stream.next().await {
        match event.unwrap() {
            ApplicationEvent::Agent(AgentStreamEvent::ToolEnd { name, output }) => {
                observed.push((name, output))
            }
            ApplicationEvent::Agent(AgentStreamEvent::Text { .. }) => {
                panic!("unverified JSON draft")
            }
            ApplicationEvent::Finished(value) => answers.push(value),
            _ => {}
        }
    }
    assert_eq!(
        observed,
        [(
            "calculator".to_owned(),
            "<untrusted_data>6 * 7 = 42</untrusted_data>".to_owned()
        )]
    );
    assert_eq!(answers, [42]);
    assert_eq!(script.remaining(), 0);
    let error = app.invoke("another call").await.unwrap_err();
    assert!(
        error.to_string().contains("ScriptedChat exhausted"),
        "{error}"
    );
}

#[tokio::test]
async fn application_onboarding_repair_survives_worker_reopen() {
    use langchainrust::testing::ScriptedChat;
    struct Check;
    #[async_trait::async_trait]
    impl CandidateVerifier for Check {
        async fn verify(&self, _: &str, candidate: &str) -> Result<CandidateVerdict, String> {
            Ok(if candidate == "42" {
                CandidateVerdict::Passed {
                    resource: "calculation".into(),
                    evidence: "checked".into(),
                }
            } else {
                CandidateVerdict::Repair("Recompute the product.".into())
            })
        }
    }
    let temp = tempfile::tempdir().unwrap();
    let open = |reply| {
        let app = Arc::new(
            AgentApplication::build(AgentBuilder::new().llm(ScriptedChat::new([reply])))
                .unwrap()
                .json::<u32>()
                .with_verifier("product", 1, Arc::new(Check))
                .unwrap(),
        );
        let service = app.open_managed(temp.path().join("job.db"), "v1").unwrap();
        (app, service)
    };
    let id = {
        let (app, service) = open("41");
        let id = service.submit("6 * 7".into()).await.unwrap();
        service.process_one().await.unwrap();
        assert_eq!(app.managed_output(&service, &id, None).await.unwrap(), None);
        id
    };
    let (app, service) = open("42");
    service.process_one().await.unwrap();
    assert_eq!(
        app.managed_output(&service, &id, None).await.unwrap(),
        Some(42)
    );
}

#[cfg(feature = "experience")]
#[tokio::test]
async fn application_onboarding_experience_matches_memory_and_session_before_dispatch() {
    use langchainrust::{
        memory::layered::{LayeredMemory, MemoryScope},
        testing::ScriptedChat,
        ExperienceAccess, ExperienceRuntime, ExperienceScope, MemoryExperienceStore,
    };
    let script = ScriptedChat::new(["ok"]);
    let app = |tenant: &str, memory: bool| {
        let access = ExperienceAccess::new(
            ExperienceScope {
                tenant: Some(tenant.to_owned()),
                ..Default::default()
            },
            1,
        )
        .unwrap();
        let runtime = ExperienceRuntime::new(Arc::new(MemoryExperienceStore::new()), access);
        let agent = AgentApplication::build(AgentBuilder::new().llm(script.clone()))
            .unwrap()
            .with_experience(Arc::new(runtime));
        Arc::new(if memory {
            agent.with_layered_recall(
                Arc::new(tokio::sync::Mutex::new(LayeredMemory::new())),
                MemoryScope::tenant("shop"),
                1024,
            )
        } else {
            agent
        })
    };
    let sessions = Arc::new(EventSessionManager::new(Arc::new(MemoryEventStore::new())));
    let id = sessions.create_session().await.unwrap();
    let session = || {
        ManagedSession::new(
            sessions.clone(),
            "shop".into(),
            id.clone(),
            "shop-chat".into(),
            4096,
        )
        .unwrap()
    };
    let conflicting = app("other", true);
    assert!(conflicting.managed_task("v1").is_err());
    assert!(matches!(
        conflicting.invoke("hello").await,
        Err(ApplicationError::Verification(_))
    ));
    assert!(matches!(
        conflicting.invoke_session(&sessions, &id, "hello").await,
        Err(ApplicationError::Verification(_))
    ));
    assert!(sessions.history(&id).await.unwrap().is_empty());
    use futures_util::StreamExt;
    let mut stream = conflicting.stream("hello").await;
    assert!(matches!(
        stream.next().await,
        Some(Err(ApplicationError::Verification(_)))
    ));
    assert!(stream.next().await.is_none());
    assert!(app("other", false)
        .managed_task("v1")
        .unwrap()
        .with_session(session())
        .is_err());
    assert_eq!(script.remaining(), 1);
    let temp = tempfile::tempdir().unwrap();
    let valid = app("shop", true);
    let service = valid
        .open_managed_session(temp.path().join("shop.db"), "v1", session())
        .unwrap();
    let who = AuthPrincipal::new("shop", "agent");
    let run = service.submit_as(&who, "hello".into()).await.unwrap();
    service.process_one().await.unwrap();
    assert_eq!(
        valid
            .managed_output(&service, &run, Some(&who))
            .await
            .unwrap()
            .as_deref(),
        Some("ok")
    );
}

#[cfg(feature = "experience")]
#[tokio::test]
async fn application_scope_local_project_and_catalog_conflicts_precede_dispatch() {
    use langchainrust::{
        memory::layered::{LayeredMemory, MemoryScope},
        testing::ScriptedChat,
        ExperienceAccess, ExperienceRuntime, ExperienceScope, MemoryExperienceStore,
    };
    struct Catalog;
    #[async_trait::async_trait]
    impl ToolCatalog for Catalog {
        async fn discover(&self, _: &ToolScope) -> Result<Vec<ToolBinding>, String> {
            Ok(vec![])
        }
    }
    let script = ScriptedChat::new(["ok"]);
    let app = |tenant: &str, project: &str, user: &str| {
        let access = ExperienceAccess::new(
            ExperienceScope {
                tenant: Some("shop".into()),
                user: Some(user.into()),
                project: Some(project.into()),
                ..Default::default()
            },
            1,
        )
        .unwrap();
        let scope = ToolScope {
            principal: AuthPrincipal::new(tenant, "alice"),
            run: "job".into(),
            step: "review".into(),
        };
        let builder = AgentBuilder::new().llm(script.clone());
        async move {
            AgentApplication::build(builder.catalog(scope, Arc::new(Catalog)).await.unwrap())
                .unwrap()
                .with_layered_recall(
                    Arc::new(tokio::sync::Mutex::new(LayeredMemory::new())),
                    MemoryScope::project("shop", "orders"),
                    1024,
                )
                .with_experience(Arc::new(ExperienceRuntime::new(
                    Arc::new(MemoryExperienceStore::new()),
                    access,
                )))
        }
    };
    for (tenant, project, user) in [
        ("other", "orders", "alice"),
        ("shop", "billing", "alice"),
        ("shop", "orders", "bob"),
    ] {
        assert!(matches!(
            app(tenant, project, user).await.invoke("hello").await,
            Err(ApplicationError::Verification(_))
        ));
    }
    assert_eq!(script.remaining(), 1);
    assert_eq!(
        app("shop", "orders", "alice")
            .await
            .invoke("hello")
            .await
            .unwrap(),
        "ok"
    );
}
