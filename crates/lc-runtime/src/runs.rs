//! Durable run submission, worker loop and read API for the runtime.
//!
//! The service is transport-independent: [`RunService`] owns a journal, a
//! scheduler and a [`RunRunner`]. [`router`] exposes it over HTTP:
//!
//! - `POST /v1/runs` — enqueue `{"input": "...", "run_id"?: "..."}`
//! - `GET /v1/runs/{id}` — queue state, run status and output
//! - `GET /v1/runs/{id}/events` — the recorded event stream

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::FutureExt;
use serde::Deserialize;
use serde_json::json;

use lc_agents::durable::{
    RunEvent, RunEventKind, RunHandle, RunJournal, RunRequest, RunRequestStatus, RunScheduler,
    RunStatus,
};
use lc_agents::ChatBackend;
use lc_schema::Message;

/// Error returned by the run service.
#[derive(Debug, thiserror::Error)]
pub enum RunError {
    /// Journal backend failure.
    #[error("run journal: {0}")]
    Journal(String),
    /// Scheduler backend failure.
    #[error("run scheduler: {0}")]
    Scheduler(String),
    /// Runner failure.
    #[error("run runner: {0}")]
    Runner(String),
}

/// Executes one claimed run.
#[async_trait]
pub trait RunRunner: Send + Sync {
    /// Runs the task and returns its final answer.
    async fn run(&self, run_id: &str, input: &str) -> Result<String, String>;
}

/// Adapts a [`ChatBackend`] into a single-turn run runner.
pub struct BackendRunner<B: ChatBackend> {
    backend: Arc<B>,
}

impl<B: ChatBackend> BackendRunner<B> {
    /// Wraps a chat backend.
    pub fn new(backend: Arc<B>) -> Self {
        Self { backend }
    }
}

#[async_trait]
impl<B: ChatBackend + 'static> RunRunner for BackendRunner<B> {
    async fn run(&self, _run_id: &str, input: &str) -> Result<String, String> {
        let result = self
            .backend
            .complete(vec![Message::human(input.to_string())])
            .await?;
        Ok(result.content)
    }
}

/// Journal + scheduler + runner.
pub struct RunService {
    journal: Arc<dyn RunJournal>,
    scheduler: Arc<dyn RunScheduler>,
    runner: Arc<dyn RunRunner>,
    worker: String,
    lease: Duration,
}

impl RunService {
    /// Builds a service. `worker` identifies this process in the scheduler.
    pub fn new(
        journal: Arc<dyn RunJournal>,
        scheduler: Arc<dyn RunScheduler>,
        runner: Arc<dyn RunRunner>,
    ) -> Self {
        Self {
            journal,
            scheduler,
            runner,
            worker: format!("worker-{}", uuid_like()),
            lease: Duration::from_secs(60),
        }
    }

    /// Overrides the claim lease.
    pub fn with_lease(mut self, lease: Duration) -> Self {
        self.lease = lease;
        self
    }

    /// Returns the journal.
    pub fn journal(&self) -> Arc<dyn RunJournal> {
        Arc::clone(&self.journal)
    }

    /// Enqueues a run and returns its id.
    pub async fn submit(&self, input: String) -> Result<String, RunError> {
        let run_id = self.journal.new_run_id();
        self.submit_with_id(run_id.clone(), input).await?;
        Ok(run_id)
    }

    /// Enqueues a run with a caller-supplied id.
    pub async fn submit_with_id(&self, run_id: String, input: String) -> Result<(), RunError> {
        if run_id.is_empty()
            || !run_id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        {
            return Err(RunError::Scheduler(format!("invalid run id: {run_id:?}")));
        }
        self.scheduler
            .enqueue(RunRequest::new(run_id, input))
            .await
            .map_err(|error| RunError::Scheduler(error.to_string()))
    }

    /// Claims and executes at most one queued run.
    pub async fn process_one(&self) -> Result<Option<String>, RunError> {
        let Some(request) = self
            .scheduler
            .claim(&self.worker, self.lease)
            .await
            .map_err(|error| RunError::Scheduler(error.to_string()))?
        else {
            return Ok(None);
        };

        let handle = RunHandle::new(Arc::clone(&self.journal), request.run_id.clone());
        let existing = handle
            .events()
            .await
            .map_err(|error| RunError::Journal(error.to_string()))?;
        // The previous worker may have written the terminal event and died
        // before completing the queue entry. Never run a finished run again.
        if existing.iter().any(|event| {
            matches!(
                event.event,
                RunEventKind::RunFinished { .. } | RunEventKind::RunFailed { .. }
            )
        }) {
            if let Err(error) = self
                .scheduler
                .complete_owned(&request.run_id, &self.worker)
                .await
            {
                log::warn!(target: "lc_runtime::runs", "failed to complete an already-finished run: {error}");
            }
            return Ok(None);
        }
        if existing.is_empty() {
            handle
                .append(RunEventKind::RunStarted {
                    input: request.input.clone(),
                    agent: request.agent.clone(),
                    fork_of: None,
                })
                .await
                .map_err(|error| RunError::Journal(error.to_string()))?;
        }

        let run_id = request.run_id.clone();
        let run_input = request.input.clone();
        let run_future = self.runner.run(&run_id, &run_input);
        tokio::pin!(run_future);
        let period = (self.lease / 3).max(Duration::from_millis(10));
        let mut heartbeat = tokio::time::interval(period);
        heartbeat.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        heartbeat.tick().await;
        let result = loop {
            tokio::select! {
                result = &mut run_future => break result,
                _ = heartbeat.tick() => {
                    match self
                        .scheduler
                        .heartbeat(&run_id, &self.worker, self.lease)
                        .await
                    {
                        Ok(true) => {}
                        Ok(false) => {
                            return Err(RunError::Scheduler(format!(
                                "lease for run '{run_id}' was lost; stopping without a terminal write"
                            )));
                        }
                        Err(error) => {
                            return Err(RunError::Scheduler(error.to_string()));
                        }
                    }
                }
            }
        };
        let event = match &result {
            Ok(output) => RunEventKind::RunFinished {
                output: output.clone(),
                tool_calls: 0,
                tokens: None,
            },
            Err(error) => RunEventKind::RunFailed {
                error: error.clone(),
            },
        };
        if let Err(error) = handle.append(event).await {
            // Do not complete the queue entry: with no terminal event, another
            // worker must reconcile the run instead of treating it as done.
            return Err(RunError::Journal(error.to_string()));
        }
        if let Err(error) = self
            .scheduler
            .complete_owned(&request.run_id, &self.worker)
            .await
        {
            log::warn!(target: "lc_runtime::runs", "failed to complete run: {error}");
        }
        Ok(Some(request.run_id))
    }

    /// Re-enqueues every unfinished run from the journal.
    ///
    /// Called once when a worker starts: a process that died mid-run leaves a
    /// non-terminal journal entry, and the queue entry may already be gone.
    pub async fn recover_unfinished(&self) -> Result<usize, RunError> {
        let runs = self
            .journal
            .unfinished_runs()
            .await
            .map_err(|error| RunError::Journal(error.to_string()))?;
        let mut recovered = 0;
        for summary in runs {
            let events = self
                .journal
                .events(&summary.run_id)
                .await
                .map_err(|error| RunError::Journal(error.to_string()))?;
            let input = events
                .iter()
                .find_map(|event| match &event.event {
                    RunEventKind::RunStarted { input, .. } => Some(input.clone()),
                    _ => None,
                })
                .unwrap_or_default();
            self.scheduler
                .enqueue(RunRequest::new(summary.run_id.clone(), input))
                .await
                .map_err(|error| RunError::Scheduler(error.to_string()))?;
            recovered += 1;
        }
        Ok(recovered)
    }

    /// Spawns a background worker that polls the queue.
    pub fn spawn_worker(self: Arc<Self>) -> tokio::task::JoinHandle<()> {
        tokio::spawn(async move {
            match self.recover_unfinished().await {
                Ok(0) => {}
                Ok(count) => {
                    log::info!(target: "lc_runtime::runs", "re-enqueued {count} unfinished run(s)");
                }
                Err(error) => {
                    log::warn!(target: "lc_runtime::runs", "could not recover unfinished runs: {error}");
                }
            }
            loop {
                // A panicking RunRunner must not take the whole worker loop
                // down with it; log it and continue with the next run.
                let outcome = std::panic::AssertUnwindSafe(self.process_one())
                    .catch_unwind()
                    .await;
                match outcome {
                    Ok(Ok(Some(run_id))) => {
                        log::info!(target: "lc_runtime::runs", "completed run {run_id}");
                    }
                    Ok(Ok(None)) => {
                        tokio::time::sleep(Duration::from_millis(100)).await;
                    }
                    Ok(Err(error)) => {
                        log::warn!(target: "lc_runtime::runs", "worker error: {error}");
                        tokio::time::sleep(Duration::from_millis(500)).await;
                    }
                    Err(_) => {
                        log::error!(
                            target: "lc_runtime::runs",
                            "run runner panicked; worker continues"
                        );
                        tokio::time::sleep(Duration::from_millis(500)).await;
                    }
                }
            }
        })
    }

    /// Returns the recorded events for one run.
    pub async fn events(&self, run_id: &str) -> Result<Vec<RunEvent>, RunError> {
        RunHandle::new(Arc::clone(&self.journal), run_id)
            .events()
            .await
            .map_err(|error| RunError::Journal(error.to_string()))
    }

    /// Returns the queue state, run status and output.
    pub async fn inspect(&self, run_id: &str) -> Result<Option<serde_json::Value>, RunError> {
        let queue = self
            .scheduler
            .status(run_id)
            .await
            .map_err(|error| RunError::Scheduler(error.to_string()))?;
        let handle = RunHandle::new(Arc::clone(&self.journal), run_id);
        let events = handle
            .events()
            .await
            .map_err(|error| RunError::Journal(error.to_string()))?;
        if events.is_empty() && queue.is_none() {
            return Ok(None);
        }
        let status = run_status(&events);
        let output = handle
            .output()
            .await
            .map_err(|error| RunError::Journal(error.to_string()))?;
        Ok(Some(json!({
            "run_id": run_id,
            "status": status_name(status),
            "output": output,
            "queue": queue_name(queue),
            "event_count": events.len(),
        })))
    }
}

#[derive(Debug, Deserialize)]
struct SubmitBody {
    input: String,
    #[serde(default)]
    run_id: Option<String>,
}

async fn submit(State(service): State<Arc<RunService>>, Json(body): Json<SubmitBody>) -> Response {
    let result = match body.run_id {
        Some(run_id) => service
            .submit_with_id(run_id.clone(), body.input)
            .await
            .map(|()| run_id),
        None => service.submit(body.input).await,
    };
    match result {
        Ok(run_id) => (
            StatusCode::ACCEPTED,
            Json(json!({"run_id": run_id, "status": "queued"})),
        )
            .into_response(),
        Err(error) => (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": error.to_string()})),
        )
            .into_response(),
    }
}

async fn show(State(service): State<Arc<RunService>>, Path(run_id): Path<String>) -> Response {
    match service.inspect(&run_id).await {
        Ok(Some(value)) => (StatusCode::OK, Json(value)).into_response(),
        Ok(None) => (
            StatusCode::NOT_FOUND,
            Json(json!({"error": "run not found"})),
        )
            .into_response(),
        Err(error) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": error.to_string()})),
        )
            .into_response(),
    }
}

async fn list_events(
    State(service): State<Arc<RunService>>,
    Path(run_id): Path<String>,
) -> Response {
    match service.events(&run_id).await {
        Ok(events) => (StatusCode::OK, Json(events)).into_response(),
        Err(error) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": error.to_string()})),
        )
            .into_response(),
    }
}

/// HTTP routes for the run service.
pub fn router(service: Arc<RunService>) -> Router {
    Router::new()
        .route("/v1/runs", post(submit))
        .route("/v1/runs/{run_id}", get(show))
        .route("/v1/runs/{run_id}/events", get(list_events))
        .with_state(service)
}

fn run_status(events: &[RunEvent]) -> RunStatus {
    match events.last().map(|event| &event.event) {
        Some(RunEventKind::RunFinished { .. }) => RunStatus::Succeeded,
        Some(RunEventKind::RunFailed { .. }) => RunStatus::Failed,
        Some(RunEventKind::RunPaused { .. }) => RunStatus::Paused,
        Some(_) => RunStatus::Running,
        None => RunStatus::Unknown,
    }
}

fn status_name(status: RunStatus) -> &'static str {
    match status {
        RunStatus::Running => "running",
        RunStatus::Succeeded => "succeeded",
        RunStatus::Failed => "failed",
        RunStatus::Paused => "paused",
        RunStatus::Unknown => "unknown",
    }
}

fn queue_name(status: Option<RunRequestStatus>) -> &'static str {
    match status {
        Some(RunRequestStatus::Queued) => "queued",
        Some(RunRequestStatus::Leased { .. }) => "leased",
        Some(RunRequestStatus::Completed) => "completed",
        Some(RunRequestStatus::Cancelled) => "cancelled",
        None => "unknown",
    }
}

fn uuid_like() -> String {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    format!("{now:x}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use lc_agents::durable::{InProcessScheduler, MemoryRunJournal};

    struct EchoRunner;

    #[async_trait]
    impl RunRunner for EchoRunner {
        async fn run(&self, _run_id: &str, input: &str) -> Result<String, String> {
            Ok(format!("echo:{input}"))
        }
    }

    fn service() -> RunService {
        RunService::new(
            Arc::new(MemoryRunJournal::new()),
            Arc::new(InProcessScheduler::new()),
            Arc::new(EchoRunner),
        )
    }

    #[tokio::test]
    async fn submitted_run_is_journaled_and_completed() {
        let service = service();
        let run_id = service.submit("hello".to_string()).await.unwrap();
        assert_eq!(
            service.events(&run_id).await.unwrap().len(),
            0,
            "nothing is recorded before a worker claims the run"
        );

        let processed = service.process_one().await.unwrap();
        assert_eq!(processed.as_deref(), Some(run_id.as_str()));
        let events = service.events(&run_id).await.unwrap();
        assert!(matches!(
            events.first().unwrap().event,
            RunEventKind::RunStarted { .. }
        ));
        assert!(matches!(
            &events.last().unwrap().event,
            RunEventKind::RunFinished { output, .. } if output == "echo:hello"
        ));
        let inspected = service.inspect(&run_id).await.unwrap().unwrap();
        assert_eq!(inspected["status"], "succeeded");
        assert_eq!(inspected["output"], "echo:hello");
    }

    #[tokio::test]
    async fn http_routes_submit_inspect_and_list_events() {
        use axum::body::Body;
        use axum::http::Request;
        use http_body_util::BodyExt;
        use tower::ServiceExt;

        let service = Arc::new(service());
        let app = router(Arc::clone(&service));

        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/runs")
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"input":"hello"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::ACCEPTED);
        let body = response.into_body().collect().await.unwrap().to_bytes();
        let submitted: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let run_id = submitted["run_id"].as_str().unwrap().to_string();

        service.process_one().await.unwrap();

        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri(format!("/v1/runs/{run_id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = response.into_body().collect().await.unwrap().to_bytes();
        let inspected: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(inspected["status"], "succeeded");
        assert_eq!(inspected["output"], "echo:hello");

        let response = app
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri(format!("/v1/runs/{run_id}/events"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = response.into_body().collect().await.unwrap().to_bytes();
        let events: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(events.as_array().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn worker_heartbeats_its_lease() {
        struct SlowRunner;
        #[async_trait]
        impl RunRunner for SlowRunner {
            async fn run(&self, _run_id: &str, _input: &str) -> Result<String, String> {
                tokio::time::sleep(Duration::from_millis(120)).await;
                Ok("slow".to_string())
            }
        }

        let scheduler = Arc::new(InProcessScheduler::new());
        let service = Arc::new(
            RunService::new(
                Arc::new(MemoryRunJournal::new()),
                scheduler.clone(),
                Arc::new(SlowRunner),
            )
            .with_lease(Duration::from_millis(60)),
        );
        let run_id = service.submit("x".to_string()).await.unwrap();
        let processing = tokio::spawn({
            let service = Arc::clone(&service);
            async move { service.process_one().await }
        });
        tokio::time::sleep(Duration::from_millis(90)).await;
        assert!(
            scheduler
                .claim("other-worker", Duration::from_millis(60))
                .await
                .unwrap()
                .is_none(),
            "the lease must stay alive while the runner is executing"
        );
        let processed = processing.await.unwrap().unwrap();
        assert_eq!(processed.as_deref(), Some(run_id.as_str()));
    }

    #[tokio::test]
    async fn worker_requeues_unfinished_runs() {
        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        RunHandle::new(Arc::clone(&journal), "crashed-run")
            .append(RunEventKind::RunStarted {
                input: "resume me".to_string(),
                agent: None,
                fork_of: None,
            })
            .await
            .unwrap();

        let service = RunService::new(
            Arc::clone(&journal),
            Arc::new(InProcessScheduler::new()),
            Arc::new(EchoRunner),
        );
        assert_eq!(service.recover_unfinished().await.unwrap(), 1);
        assert_eq!(
            service.process_one().await.unwrap().as_deref(),
            Some("crashed-run")
        );
        let events = service.events("crashed-run").await.unwrap();
        assert!(matches!(
            events.last().unwrap().event,
            RunEventKind::RunFinished { .. }
        ));
    }

    #[tokio::test]
    async fn a_finished_run_is_not_executed_again() {
        struct CountingRunner(Arc<std::sync::atomic::AtomicUsize>);
        #[async_trait]
        impl RunRunner for CountingRunner {
            async fn run(&self, _run_id: &str, _input: &str) -> Result<String, String> {
                self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Ok("should not run".to_string())
            }
        }

        let journal: Arc<dyn RunJournal> = Arc::new(MemoryRunJournal::new());
        let handle = RunHandle::new(Arc::clone(&journal), "done-run");
        handle
            .append(RunEventKind::RunStarted {
                input: "x".to_string(),
                agent: None,
                fork_of: None,
            })
            .await
            .unwrap();
        handle
            .append(RunEventKind::RunFinished {
                output: "previous".to_string(),
                tool_calls: 0,
                tokens: None,
            })
            .await
            .unwrap();

        let scheduler: Arc<dyn RunScheduler> = Arc::new(InProcessScheduler::new());
        scheduler
            .enqueue(RunRequest::new("done-run", "x"))
            .await
            .unwrap();
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let service = RunService::new(
            journal,
            Arc::clone(&scheduler),
            Arc::new(CountingRunner(Arc::clone(&calls))),
        );

        assert!(service.process_one().await.unwrap().is_none());
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);
        assert_eq!(
            scheduler.status("done-run").await.unwrap(),
            Some(RunRequestStatus::Completed)
        );
    }

    #[tokio::test]
    async fn a_panicking_runner_does_not_kill_the_worker_loop() {
        struct PanicOnce {
            calls: Arc<std::sync::atomic::AtomicUsize>,
            ran_after_panic: Arc<std::sync::atomic::AtomicBool>,
        }
        #[async_trait]
        impl RunRunner for PanicOnce {
            async fn run(&self, _run_id: &str, _input: &str) -> Result<String, String> {
                if self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == 0 {
                    panic!("runner exploded");
                }
                self.ran_after_panic
                    .store(true, std::sync::atomic::Ordering::SeqCst);
                Ok("second".to_string())
            }
        }

        let ran_after_panic = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let service = Arc::new(RunService::new(
            Arc::new(MemoryRunJournal::new()),
            Arc::new(InProcessScheduler::new()),
            Arc::new(PanicOnce {
                calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                ran_after_panic: Arc::clone(&ran_after_panic),
            }),
        ));
        // Queue order is not submission order, so enqueue several and let the
        // runner itself record that a call happened after the panic.
        for input in ["one", "two", "three"] {
            service.submit(input.to_string()).await.unwrap();
        }
        let worker = Arc::clone(&service).spawn_worker();

        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while !ran_after_panic.load(std::sync::atomic::Ordering::SeqCst) {
            assert!(
                tokio::time::Instant::now() < deadline,
                "the worker did not survive the panic"
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        worker.abort();
    }

    #[tokio::test]
    async fn a_failing_runner_records_run_failed() {
        struct Failing;
        #[async_trait]
        impl RunRunner for Failing {
            async fn run(&self, _run_id: &str, _input: &str) -> Result<String, String> {
                Err("boom".to_string())
            }
        }
        let service = RunService::new(
            Arc::new(MemoryRunJournal::new()),
            Arc::new(InProcessScheduler::new()),
            Arc::new(Failing),
        );
        let run_id = service.submit("x".to_string()).await.unwrap();
        service.process_one().await.unwrap();
        let events = service.events(&run_id).await.unwrap();
        assert!(matches!(
            &events.last().unwrap().event,
            RunEventKind::RunFailed { .. }
        ));
    }
}
