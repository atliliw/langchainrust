//! Contract test for an external service with idempotency + lookup.
//!
//! This does not call a real network service; it models the contract a tool
//! must implement. The important properties are:
//! - the same operation id never charges twice;
//! - a lost response is recorded as Unknown, not "definitely not executed";
//! - recovery queries the service and never re-runs the effect.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use lc_agents::reliable::{
    execute_reliable, FileToolOperationStore, ReliableExecutionError, ToolOperationStore,
};
use lc_core::tools::{BaseTool, RecoveryResult, ToolError, ToolOperationContext, ToolReliability};

#[derive(Default)]
struct FakePaymentService {
    charges: Mutex<HashMap<String, usize>>,
    charges_started: AtomicUsize,
}

impl FakePaymentService {
    /// Charges `operation_id` at most once and returns the receipt.
    fn charge(&self, operation_id: &str) -> usize {
        let mut charges = self.charges.lock().unwrap();
        if let Some(receipt) = charges.get(operation_id) {
            return *receipt;
        }
        self.charges_started.fetch_add(1, Ordering::SeqCst);
        charges.insert(operation_id.to_string(), 1);
        1
    }

    fn lookup(&self, operation_id: &str) -> Option<usize> {
        self.charges.lock().unwrap().get(operation_id).copied()
    }
}

struct PaymentTool {
    service: Arc<FakePaymentService>,
    lose_response: AtomicBool,
    fail_before_effect: AtomicBool,
}

#[async_trait]
impl BaseTool for PaymentTool {
    fn name(&self) -> &str {
        "charge_card"
    }

    fn description(&self) -> &str {
        "charges a fake card once per operation id"
    }

    fn reliability(&self) -> ToolReliability {
        ToolReliability::Recoverable
    }

    fn error_means_not_executed(&self, _error: &ToolError) -> bool {
        self.fail_before_effect.load(Ordering::SeqCst)
    }

    async fn run(&self, _input: String) -> Result<String, ToolError> {
        Err(ToolError::ExecutionFailed(
            "operation context required".into(),
        ))
    }

    async fn run_with_operation(
        &self,
        context: &ToolOperationContext,
        _input: String,
    ) -> Result<String, ToolError> {
        if self.fail_before_effect.load(Ordering::SeqCst) {
            return Err(ToolError::PermissionDenied("card declined".into()));
        }
        self.service.charge(&context.operation_id);
        if self.lose_response.load(Ordering::SeqCst) {
            return Err(ToolError::ExecutionFailed("connection reset".into()));
        }
        Ok("receipt-1".into())
    }

    async fn recover_operation(
        &self,
        context: &ToolOperationContext,
        _input: &str,
    ) -> Result<RecoveryResult, ToolError> {
        match self.service.lookup(&context.operation_id) {
            Some(_) => Ok(RecoveryResult::Succeeded("receipt-1".into())),
            None => Ok(RecoveryResult::ConfirmedNotExecuted),
        }
    }
}

fn context(operation_id: &str) -> ToolOperationContext {
    ToolOperationContext {
        operation_id: operation_id.into(),
        run_id: "run-contract".into(),
        tool_name: "charge_card".into(),
        tool_call_id: "call-1".into(),
        attempt: 1,
    }
}

fn tool(service: Arc<FakePaymentService>) -> PaymentTool {
    PaymentTool {
        service,
        lose_response: AtomicBool::new(false),
        fail_before_effect: AtomicBool::new(false),
    }
}

#[tokio::test]
async fn duplicate_operation_id_does_not_charge_twice() {
    let dir = tempfile::tempdir().unwrap();
    let store = FileToolOperationStore::new(dir.path().join("ops")).unwrap();
    let service = Arc::new(FakePaymentService::default());
    let tool = tool(service.clone());
    let ctx = context("op-idempotent-1");

    let first = execute_reliable(&tool, &ctx, "amount=10".into(), &store, "worker-a", None)
        .await
        .unwrap();
    let second = execute_reliable(&tool, &ctx, "amount=10".into(), &store, "worker-b", None)
        .await
        .unwrap();

    assert_eq!(first, "receipt-1");
    assert_eq!(second, "receipt-1");
    assert_eq!(service.charges_started.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn lost_response_is_unknown_then_recovered_without_recharging() {
    let dir = tempfile::tempdir().unwrap();
    let store = FileToolOperationStore::new(dir.path().join("ops")).unwrap();
    let service = Arc::new(FakePaymentService::default());
    let tool = tool(service.clone());
    let ctx = context("op-lost-response-1");
    tool.lose_response.store(true, Ordering::SeqCst);

    let first = execute_reliable(&tool, &ctx, "amount=10".into(), &store, "worker-a", None).await;
    assert!(matches!(first, Err(ReliableExecutionError::Unknown { .. })));
    let recorded = store.load(&ctx.operation_id).await.unwrap().unwrap();
    assert_eq!(
        recorded.state,
        lc_agents::reliable::ToolOperationState::Unknown
    );

    tool.lose_response.store(false, Ordering::SeqCst);
    let recovered = execute_reliable(&tool, &ctx, "amount=10".into(), &store, "worker-b", None)
        .await
        .unwrap();

    assert_eq!(recovered, "receipt-1");
    assert_eq!(service.charges_started.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn pre_execution_failure_is_not_marked_unknown() {
    let dir = tempfile::tempdir().unwrap();
    let store = FileToolOperationStore::new(dir.path().join("ops")).unwrap();
    let service = Arc::new(FakePaymentService::default());
    let tool = tool(service.clone());
    tool.fail_before_effect.store(true, Ordering::SeqCst);
    let ctx = context("op-declined-1");

    let result = execute_reliable(&tool, &ctx, "amount=10".into(), &store, "worker-a", None).await;
    assert!(matches!(
        result,
        Err(ReliableExecutionError::Tool {
            definitely_not_executed: true,
            ..
        })
    ));
    let recorded = store.load(&ctx.operation_id).await.unwrap().unwrap();
    assert_eq!(
        recorded.state,
        lc_agents::reliable::ToolOperationState::Failed
    );
    assert_eq!(service.charges_started.load(Ordering::SeqCst), 0);
}
