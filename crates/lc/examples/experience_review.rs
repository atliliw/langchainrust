//! Offline, deterministic integration measurement, not a model quality benchmark.
//! cargo run -p langchainrust --features managed-agent,experience --example experience_review
use async_trait::async_trait;
use futures_util::Stream;
use langchainrust::{
    application::AgentApplication,
    evaluation::{Dataset, EvalRunner, ExactMatch, Example, Report},
    language_models::ProviderError,
    managed_experiment::{RegressionCase, ReplaySource},
    schema::Message,
    testing::ScriptedChat,
    AgentBuilder, BaseChatModel, BaseLanguageModel, EvidenceRef, ExperienceAccess, ExperienceDraft,
    ExperienceRuntime, ExperienceScope, ExperienceStore, FileExperienceStore, LLMResult, Runnable,
    RunnableConfig, SourceRef, StreamChunk,
};
use serde_json::json;
use std::{
    path::Path,
    pin::Pin,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};

type ResultBox<T> = Result<T, Box<dyn std::error::Error>>;
const RULE: &str = "Only release settled refunds";
const SOURCE: &str = "Refund A1 status=pending";

// Count actual fixture invocations. The fixture sees only the final messages,
// never the expected output, the stage name or the evaluator's labels.
#[derive(Clone, Default)]
struct RefundModel(Arc<AtomicUsize>);

#[async_trait]
impl Runnable<Vec<Message>, LLMResult> for RefundModel {
    type Error = ProviderError;
    async fn invoke(
        &self,
        messages: Vec<Message>,
        cfg: Option<RunnableConfig>,
    ) -> Result<LLMResult, Self::Error> {
        self.chat(messages, cfg).await
    }
}

impl BaseLanguageModel<Vec<Message>, LLMResult> for RefundModel {
    fn model_name(&self) -> &str {
        "offline-refund"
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

#[async_trait]
impl BaseChatModel for RefundModel {
    async fn chat(
        &self,
        messages: Vec<Message>,
        cfg: Option<RunnableConfig>,
    ) -> Result<LLMResult, Self::Error> {
        self.0.fetch_add(1, Ordering::SeqCst);
        let contains = |term: &str| messages.iter().any(|m| m.content.contains(term));
        let release = contains("status=settled") || (!contains(RULE) && !contains("status=denied"));
        ScriptedChat::new([if release { "release" } else { "hold" }])
            .chat(messages, cfg)
            .await
    }
    async fn stream_chat(
        &self,
        _: Vec<Message>,
        _: Option<RunnableConfig>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<StreamChunk, Self::Error>> + Send>>, Self::Error>
    {
        Err(ProviderError::Config(
            "offline evaluation uses non-streaming calls".into(),
        ))
    }
}

fn scope(tenant: &str) -> ExperienceScope {
    ExperienceScope {
        tenant: Some(tenant.into()),
        ..Default::default()
    }
}

fn application(
    root: &Path,
    tenant: &str,
    model: RefundModel,
) -> ResultBox<AgentApplication<String>> {
    let runtime = ExperienceRuntime::new(
        Arc::new(FileExperienceStore::new(root)?),
        ExperienceAccess::new(scope(tenant), 1)?,
    );
    Ok(AgentApplication::build(AgentBuilder::new().llm(model))?.with_experience(Arc::new(runtime)))
}

async fn measure(root: &Path, stage: &str, tenant: &str, data: &Dataset) -> ResultBox<Vec<bool>> {
    // Each stage opens the store afresh. Persist the evaluation before reporting it.
    let model = RefundModel::default();
    let app = application(&root.join("rules"), tenant, model.clone())?;
    let report = EvalRunner::new(vec![Box::new(ExactMatch)])
        .run(data, &ReplaySource::Application(&app))
        .await?;
    let path = root.join(format!("{stage}.json"));
    std::fs::write(&path, serde_json::to_vec(&report)?)?;
    let report: Report = serde_json::from_slice(&std::fs::read(path)?)?;
    assert!(report.failures.is_empty());
    assert_eq!(report.per_example.len(), data.examples.len());
    let mut passed = vec![false; data.examples.len()];
    for row in &report.per_example {
        assert_eq!(row.scores.len(), 1);
        passed[row.index] = row.scores.values().all(|score| score.value == 1.0);
    }
    let n = passed.len() as f64;
    let calls = model.0.load(Ordering::SeqCst);
    println!(
        "{}",
        json!({
            "stage":stage, "tenant":tenant, "fixture":true,
            "pass_rate":passed.iter().filter(|ok| **ok).count() as f64 / n,
            "original_failure_repeated":!passed[0],
            "counterexample_passed":passed[1], "holdouts_passed":&passed[2..],
            "model_calls":calls, "mean_calls":calls as f64 / n,
            "tokens":null,"cost_usd":null,"usage_status":"provider usage unavailable"
        })
    );
    Ok(passed)
}

#[tokio::main]
async fn main() -> ResultBox<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path();
    let app = Arc::new(AgentApplication::build(
        AgentBuilder::new().llm(RefundModel::default()),
    )?);
    let service = app.open_managed(root.join("review.db"), "refund-v1")?;
    let run = service.submit(SOURCE.into()).await?;
    service.process_one().await?;
    assert_eq!(
        app.managed_output(&service, &run, None).await?.as_deref(),
        Some("release")
    );
    let case = RegressionCase::capture(&service, None, &run, "orders-v1", |_| {
        // Only this public test input and the independently verified label may leave the journal.
        Ok(Example::new(SOURCE, "hold"))
    })
    .await?;
    let path = root.join("original.json");
    std::fs::write(&path, serde_json::to_vec(&case)?)?;
    let case: RegressionCase = serde_json::from_slice(&std::fs::read(&path)?)?;
    let data = Dataset::new(vec![
        case.example.clone(),
        Example::new("Refund A2 status=settled", "release"),
        Example::new("Refund A3 status=review", "hold"),
        Example::new("Refund A4 status=denied", "hold"),
    ]);
    let before = measure(root, "baseline", "store-a", &data).await?;
    assert_eq!(before, [false, true, false, true]);
    let store = FileExperienceStore::new(root.join("rules"))?;
    let draft = store
        .create_candidate(ExperienceDraft {
            content: RULE.into(),
            scope: scope("store-a"),
            sources: vec![SourceRef::Run { run_id: run }],
        })
        .await?;
    assert_eq!(measure(root, "candidate", "store-a", &data).await?, before);
    // The test host supplies a reviewed rule and an independent policy reference.
    let evidence = store
        .attach_evidence(
            &draft.id,
            draft.version,
            EvidenceRef {
                reference: "refund-policy/v1".into(),
                note: Some(case.digest.clone()),
            },
            draft.revision,
        )
        .await?;
    let validated = store
        .validate(&draft.id, draft.version, evidence.revision)
        .await?;
    let active = store
        .activate(&draft.id, draft.version, validated.revision)
        .await?;
    drop(store);
    let after = measure(root, "active", "store-a", &data).await?;
    assert!(after.iter().all(|ok| *ok));
    assert_eq!(
        measure(root, "other-tenant", "store-b", &data).await?,
        before
    );
    FileExperienceStore::new(root.join("rules"))?
        .revoke(
            &active.id,
            active.version,
            "policy expired",
            active.revision,
        )
        .await?;
    assert_eq!(measure(root, "revoked", "store-a", &data).await?, before);
    Ok(())
}
