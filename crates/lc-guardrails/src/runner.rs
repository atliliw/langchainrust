//! Guardrail runner

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::guardrail::{
    ChunkAction, ChunkContext, GuardrailError, GuardrailsConfig, InputGuardrailResult,
    OutputGuardrailResult,
};

/// Violation log cap: beyond it the oldest record is dropped to prevent unbounded memory growth (P1-2).
const MAX_VIOLATIONS: usize = 1000;

/// A single Guardrail violation (P1-7: serializable, for audit persistence).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GuardrailViolation {
    /// Name of the guardrail that fired
    pub guardrail_name: String,
    /// Violation stage (input / output / stream)
    pub stage: String,
    /// Violation reason
    pub reason: String,
}

/// Three-state output validation result (P1-5)
///
/// With `fail_fast=false`, a Block no longer immediately errors out and discards the current
/// value; the remaining guardrails still run, later `Modify`s are still kept, and the (possibly
/// rewritten) partial output ends up in `Blocked::partial`.
#[derive(Debug)]
pub enum OutputValidation {
    /// All passed; `value` is the final value (possibly rewritten by multiple `Modify`s).
    Passed(String),
    /// Blocked; `partial` is the processed output before blocking.
    Blocked {
        /// Block reason
        reason: String,
        /// The partial output processed before blocking
        partial: String,
    },
}

/// Guardrail runner: runs input / output / streaming guardrails in order per the config.
#[derive(Clone)]
pub struct GuardrailRunner {
    config: GuardrailsConfig,
    /// Violation log: shared via Arc; a runner produced by `Clone` records into the same log as the original.
    ///
    /// Each phase of `invoke_stream` holds its own runner clone, so in-stream violations are
    /// immediately visible via `GuardedAgent::violations()` without a later merge.
    violations: Arc<std::sync::Mutex<Vec<GuardrailViolation>>>,
}

impl GuardrailRunner {
    /// Creates a runner with the given config.
    pub fn new(config: GuardrailsConfig) -> Self {
        Self {
            config,
            violations: Arc::new(std::sync::Mutex::new(Vec::new())),
        }
    }

    /// Builds the runner for one streaming invocation.
    ///
    /// Stateful streaming rails are asked for an independent instance
    /// ([`StreamingOutputGuardrail::fork_stream_state`](crate::guardrail::StreamingOutputGuardrail::fork_stream_state)),
    /// so a concurrent guarded stream cannot share — or reset — another
    /// stream's hold-back buffer. The violation log stays shared, so stream
    /// violations remain visible through the owning `GuardedAgent`.
    pub fn fork_for_stream(&self) -> Self {
        let mut config = self.config.clone();
        config.streaming_guardrails = config
            .streaming_guardrails
            .iter()
            .map(|rail| rail.fork_stream_state().unwrap_or_else(|| Arc::clone(rail)))
            .collect();
        Self {
            config,
            violations: Arc::clone(&self.violations),
        }
    }

    /// Records a violation: writes to the bounded shared log + (optional) async audit persistence (P1-2/P1-7).
    ///
    /// Takes `&self` (not `&mut self`): the mutable endpoint is the `Arc<Mutex>` violation log,
    /// not the runner itself. That lets the validation loops borrow `self.config.<list>`
    /// immutably while recording — no per-list `.clone()` workaround is needed.
    pub(crate) async fn record_violation(&self, violation: GuardrailViolation) {
        {
            let mut violations = self.violations.lock().unwrap_or_else(|e| e.into_inner());
            violations.push(violation.clone());
            // bounded: drop the oldest, keep a fixed cap.
            if violations.len() > MAX_VIOLATIONS {
                violations.remove(0);
            }
        } // guard is released here, not held across an await.
        if let Some(sink) = &self.config.audit_sink {
            sink.record(&violation).await;
        }
    }

    /// Validates input.
    ///
    /// On blocking, returns [`GuardrailError::Blocked`] (the input side has no partial/suggestion).
    pub async fn validate_input(&mut self, input: &str) -> Result<(), GuardrailError> {
        let mut first_block: Option<String> = None;
        for g in &self.config.input_guardrails {
            // the input-side result type has no `Modify`, so a rewritten result cannot be silently dropped here.
            if let InputGuardrailResult::Block { reason } = g.validate(input).await {
                self.record_violation(GuardrailViolation {
                    guardrail_name: g.name().to_string(),
                    stage: "input".to_string(),
                    reason: reason.clone(),
                })
                .await;
                if first_block.is_none() {
                    first_block = Some(reason);
                }
                if self.config.fail_fast {
                    break;
                }
            }
        }
        if let Some(reason) = first_block {
            return Err(GuardrailError::Blocked {
                reason,
                partial: None,
                suggestion: None,
            });
        }
        Ok(())
    }

    /// Validates output (supports Modify). Returns a three-state result instead of erroring directly:
    ///
    /// - `fail_fast=true`: stops at the first Block; `partial` is the currently processed output.
    /// - `fail_fast=false`: continues running the remaining guardrails, keeps later `Modify`s, and
    ///   `Blocked::partial` carries the (possibly rewritten) partial output.
    pub async fn validate_output(&mut self, output: &str) -> OutputValidation {
        let mut current = output.to_string();
        let mut first_block: Option<String> = None;
        for g in &self.config.output_guardrails {
            match g.validate(&current).await {
                OutputGuardrailResult::Pass => {}
                OutputGuardrailResult::Block { reason } => {
                    self.record_violation(GuardrailViolation {
                        guardrail_name: g.name().to_string(),
                        stage: "output".to_string(),
                        reason: reason.clone(),
                    })
                    .await;
                    if first_block.is_none() {
                        first_block = Some(reason);
                    }
                    if self.config.fail_fast {
                        break;
                    }
                }
                OutputGuardrailResult::Modify { new_value } => {
                    // Modify is a guardrail intervention: record the violation for auditing while keeping the rewritten result.
                    self.record_violation(GuardrailViolation {
                        guardrail_name: g.name().to_string(),
                        stage: "output".to_string(),
                        reason: format!("output modified by {}", g.name()),
                    })
                    .await;
                    current = new_value;
                }
            }
        }
        match first_block {
            Some(reason) => OutputValidation::Blocked {
                reason,
                partial: current,
            },
            None => OutputValidation::Passed(current),
        }
    }

    /// Phase one of the two-phase streaming check: validates each incremental token.
    ///
    /// Returns a [`ChunkAction`]: pass / pass after rewrite / block and drop. Every rail sees the
    /// **raw** `token`/`window`/`full` (K3): the `ChunkContext` contract is that all three views
    /// derive from the raw model output, so a stateful rail (hold-back accumulation) always
    /// accumulates the true output regardless of whether an earlier rail rewrote the chunk. The
    /// rewritten form is this chain's *return value*, not another view the next rail should see.
    /// The second re-check of the full output is handled by [`GuardrailRunner::validate_output`] (P1-4).
    ///
    /// # Detect, then rewrite
    ///
    /// A rail's [`ChunkAction::Block`] is a *detection*, not necessarily the end of the chunk:
    /// before the block is returned, the chain is offered a phase-two rewrite
    /// ([`StreamingOutputGuardrail::rewrite`](crate::guardrail::StreamingOutputGuardrail::rewrite))
    /// with the detection in hand. If a rail produces replacement text, that text is emitted,
    /// the intervention is audited with the detection's reason, and the remaining rails keep
    /// running; otherwise the block stands, carrying the reason the detecting rail gave.
    pub async fn validate_stream_chunk(&mut self, ctx: &ChunkContext<'_>) -> ChunkAction {
        let mut rewritten: Option<String> = None;
        for g in &self.config.streaming_guardrails {
            let probe = ChunkContext {
                token: ctx.token,
                window: ctx.window,
                full: ctx.full,
            };
            match g.validate_chunk(&probe).await {
                ChunkAction::Pass => {}
                ChunkAction::Replace(new_value) => {
                    // An empty replacement means the rail is speculatively buffering the token
                    // (hold-back): it fires on every early chunk of a perfectly clean stream, so
                    // logging each as an intervention would flood the audit trail with false
                    // events. Such a release is audited once, from `flush_stream`.
                    if !new_value.is_empty() {
                        self.record_violation(GuardrailViolation {
                            guardrail_name: g.name().to_string(),
                            stage: "stream".to_string(),
                            reason: "chunk replaced".to_string(),
                        })
                        .await;
                    }
                    rewritten = Some(new_value);
                }
                ChunkAction::Block { reason } => {
                    match self.rewrite_blocked(ctx, g.name(), &reason).await {
                        Some(new_value) => {
                            // Detection + repair, both audited: the reason is what makes the
                            // intervention reviewable after the fact.
                            self.record_violation(GuardrailViolation {
                                guardrail_name: g.name().to_string(),
                                stage: "stream".to_string(),
                                reason: format!("chunk rewritten after detection: {reason}"),
                            })
                            .await;
                            rewritten = Some(new_value);
                        }
                        None => {
                            self.record_violation(GuardrailViolation {
                                guardrail_name: g.name().to_string(),
                                stage: "stream".to_string(),
                                reason: reason.clone(),
                            })
                            .await;
                            return ChunkAction::Block { reason };
                        }
                    }
                }
            }
        }
        match rewritten {
            Some(new_value) => ChunkAction::Replace(new_value),
            None => ChunkAction::Pass,
        }
    }

    /// Phase two of the streaming detect-then-rewrite protocol: offers a blocked chunk to every
    /// rail in the chain and returns the first replacement text produced.
    ///
    /// The whole chain is asked, not just the detecting rail, so a dedicated rewriter can repair
    /// what a detector found. `detector` names the rail whose phase-one check blocked the chunk —
    /// it is what a rewriter keys on when it only handles certain violations, and it is *not* the
    /// rail being asked (which may be a different rail entirely).
    async fn rewrite_blocked(
        &self,
        ctx: &ChunkContext<'_>,
        detector: &str,
        reason: &str,
    ) -> Option<String> {
        for g in &self.config.streaming_guardrails {
            let req = crate::guardrail::RewriteRequest {
                guardrail: detector,
                reason,
                token: ctx.token,
                full: ctx.full,
            };
            if let Some(text) = g.rewrite(&req).await {
                return Some(text);
            }
        }
        None
    }

    /// Drains stateful streaming rails at end of stream: hold-back buffers (e.g. PII redaction
    /// that keeps a suffix so identifiers split across chunks cannot leak) release their tail.
    ///
    /// Verbatim tails ([`FlushOutput::Release`](crate::guardrail::FlushOutput::Release)) are
    /// returned without an audit record; a rewritten tail
    /// ([`FlushOutput::Rewritten`](crate::guardrail::FlushOutput::Rewritten)) is also recorded
    /// as an intervention.
    pub async fn flush_stream(&mut self) -> Vec<String> {
        let mut released = Vec::new();
        for g in &self.config.streaming_guardrails {
            let output = g.flush().await;
            if output.is_rewrite() {
                self.record_violation(GuardrailViolation {
                    guardrail_name: g.name().to_string(),
                    stage: "stream".to_string(),
                    reason: "buffered tail released after rewrite".to_string(),
                })
                .await;
            }
            if let Some(text) = output.into_text() {
                if !text.is_empty() {
                    released.push(text);
                }
            }
        }
        released
    }

    /// Resets every stateful streaming rail (K2) so a runner — and the `Arc`d rail instances it
    /// holds, which phase-one/phase-two clones share — can be reused across independent
    /// streams. Stateful rails (hold-back redaction) must not carry one stream's buffer into the
    /// next; call this once per `GuardedAgent::invoke_stream`.
    pub fn reset_streaming(&self) {
        for g in &self.config.streaming_guardrails {
            g.reset();
        }
    }

    /// Returns a snapshot of violation records (a clone of the shared log).
    ///
    /// Returns an owned `Vec` rather than a slice: a Mutex guard cannot outlive the call.
    pub fn violations(&self) -> Vec<GuardrailViolation> {
        self.violations
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Clears violation records (P1-2). All runners sharing the same log are cleared together.
    pub fn clear_violations(&mut self) {
        self.violations
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit::AuditSink;
    use crate::guardrail::{
        InputGuardrail, OutputGuardrail, RewriteRequest, StreamingOutputGuardrail,
    };
    use async_trait::async_trait;
    use std::sync::Arc;

    struct AlwaysBlock;
    #[async_trait]
    impl InputGuardrail for AlwaysBlock {
        fn name(&self) -> &str {
            "AlwaysBlock"
        }
        async fn validate(&self, _input: &str) -> InputGuardrailResult {
            InputGuardrailResult::Block {
                reason: "always".to_string(),
            }
        }
    }

    struct AlwaysPass;
    #[async_trait]
    impl InputGuardrail for AlwaysPass {
        fn name(&self) -> &str {
            "AlwaysPass"
        }
        async fn validate(&self, _input: &str) -> InputGuardrailResult {
            InputGuardrailResult::Pass
        }
    }

    /// Output-side Modify guardrail: replaces emails with [REDACTED].
    struct RedactEmail;
    #[async_trait]
    impl OutputGuardrail for RedactEmail {
        fn name(&self) -> &str {
            "RedactEmail"
        }
        async fn validate(&self, output: &str) -> OutputGuardrailResult {
            let redacted = output.replace("user@example.com", "[REDACTED]");
            if redacted != output {
                OutputGuardrailResult::Modify {
                    new_value: redacted,
                }
            } else {
                OutputGuardrailResult::Pass
            }
        }
    }

    /// Output guardrail that always blocks.
    struct AlwaysBlockOutput;
    #[async_trait]
    impl OutputGuardrail for AlwaysBlockOutput {
        fn name(&self) -> &str {
            "AlwaysBlockOutput"
        }
        async fn validate(&self, _output: &str) -> OutputGuardrailResult {
            OutputGuardrailResult::Block {
                reason: "always output".to_string(),
            }
        }
    }

    /// Streaming guardrail that blocks on a keyword match.
    struct KeywordStreamGuard;
    #[async_trait]
    impl StreamingOutputGuardrail for KeywordStreamGuard {
        fn name(&self) -> &str {
            "KeywordStreamGuard"
        }
        async fn validate_chunk(&self, ctx: &ChunkContext<'_>) -> ChunkAction {
            if ctx.window.contains("SECRET") {
                ChunkAction::Block {
                    reason: "window matched the blocked keyword `SECRET`".to_string(),
                }
            } else {
                ChunkAction::Pass
            }
        }
    }

    /// Detector-only rail: reports a violation and leaves the repair to a phase-two rail.
    struct DetectorOnly;
    #[async_trait]
    impl StreamingOutputGuardrail for DetectorOnly {
        fn name(&self) -> &str {
            "DetectorOnly"
        }
        async fn validate_chunk(&self, ctx: &ChunkContext<'_>) -> ChunkAction {
            if ctx.window.contains("SECRET") {
                ChunkAction::Block {
                    reason: "detected a secret".to_string(),
                }
            } else {
                ChunkAction::Pass
            }
        }
    }

    /// Phase-two rewriter: repairs only what `DetectorOnly` reports, keyed on the detector's
    /// name so the request's provenance fields are exercised.
    struct SecretRewriter;
    #[async_trait]
    impl StreamingOutputGuardrail for SecretRewriter {
        fn name(&self) -> &str {
            "SecretRewriter"
        }
        async fn validate_chunk(&self, _ctx: &ChunkContext<'_>) -> ChunkAction {
            ChunkAction::Pass
        }
        async fn rewrite(&self, req: &RewriteRequest<'_>) -> Option<String> {
            if req.guardrail == "DetectorOnly" && req.reason.contains("secret") {
                Some(req.token.replace("SECRET", "[REDACTED]"))
            } else {
                None
            }
        }
    }

    /// Streaming guardrail that replaces on a keyword match.
    struct RedactStreamGuard;
    #[async_trait]
    impl StreamingOutputGuardrail for RedactStreamGuard {
        fn name(&self) -> &str {
            "RedactStreamGuard"
        }
        async fn validate_chunk(&self, ctx: &ChunkContext<'_>) -> ChunkAction {
            if ctx.token.contains("secret") {
                ChunkAction::Replace(ctx.token.replace("secret", "***"))
            } else {
                ChunkAction::Pass
            }
        }
    }

    /// Counting audit sink.
    struct CountingSink {
        recorded: std::sync::atomic::AtomicUsize,
    }
    #[async_trait]
    impl AuditSink for CountingSink {
        fn name(&self) -> &str {
            "CountingSink"
        }
        async fn record(&self, _violation: &GuardrailViolation) {
            self.recorded
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    }

    #[tokio::test]
    async fn test_runner_pass() {
        let config = GuardrailsConfig::new().with_input(Arc::new(AlwaysPass));
        let mut runner = GuardrailRunner::new(config);
        assert!(runner.validate_input("hi").await.is_ok());
    }

    #[tokio::test]
    async fn test_runner_block() {
        let config = GuardrailsConfig::new().with_input(Arc::new(AlwaysBlock));
        let mut runner = GuardrailRunner::new(config);
        assert!(runner.validate_input("hi").await.is_err());
        assert_eq!(runner.violations().len(), 1);
    }

    #[tokio::test]
    async fn test_runner_fail_fast_collects_one() {
        // fail_fast=true: returns at the first block, records only 1
        let config = GuardrailsConfig::new()
            .with_input(Arc::new(AlwaysBlock))
            .with_input(Arc::new(AlwaysBlock))
            .fail_fast(true);
        let mut runner = GuardrailRunner::new(config);
        let _ = runner.validate_input("hi").await;
        assert_eq!(runner.violations().len(), 1);
    }

    #[tokio::test]
    async fn test_runner_no_fail_fast_collects_all() {
        // fail_fast=false: checks all, records 2
        let config = GuardrailsConfig::new()
            .with_input(Arc::new(AlwaysBlock))
            .with_input(Arc::new(AlwaysBlock))
            .fail_fast(false);
        let mut runner = GuardrailRunner::new(config);
        let _ = runner.validate_input("hi").await;
        assert_eq!(runner.violations().len(), 2);
    }

    #[tokio::test]
    async fn test_runner_output_modify() {
        // the output guardrail returns Modify; validate_output returns the rewritten value (Passed) and records one violation.
        let config = GuardrailsConfig::new().with_output(Arc::new(RedactEmail));
        let mut runner = GuardrailRunner::new(config);
        match runner.validate_output("contact user@example.com").await {
            OutputValidation::Passed(value) => assert_eq!(value, "contact [REDACTED]"),
            other => panic!("应为 Passed, 实际: {:?}", other),
        }
        assert_eq!(runner.violations().len(), 1);
    }

    #[tokio::test]
    async fn test_runner_output_modify_then_block_fail_fast() {
        // fail_fast=true: Modify then Block -> Blocked returned immediately, partial carries the rewritten value.
        let config = GuardrailsConfig::new()
            .with_output(Arc::new(RedactEmail))
            .with_output(Arc::new(AlwaysBlockOutput))
            .fail_fast(true);
        let mut runner = GuardrailRunner::new(config);
        match runner.validate_output("contact user@example.com").await {
            OutputValidation::Blocked { reason, partial } => {
                assert!(reason.contains("always output"));
                assert_eq!(partial, "contact [REDACTED]");
            }
            other => panic!("应为 Blocked, 实际: {:?}", other),
        }
        assert_eq!(runner.violations().len(), 2);
    }

    #[tokio::test]
    async fn test_runner_output_blocked_preserves_later_modify_no_fail_fast() {
        // fail_fast=false (P1-5): guardrails still run after a Block, and later Modify results are kept in partial.
        let config = GuardrailsConfig::new()
            .with_output(Arc::new(AlwaysBlockOutput))
            .with_output(Arc::new(RedactEmail))
            .fail_fast(false);
        let mut runner = GuardrailRunner::new(config);
        match runner.validate_output("contact user@example.com").await {
            OutputValidation::Blocked { reason, partial } => {
                assert!(reason.contains("always output"));
                assert_eq!(partial, "contact [REDACTED]");
            }
            other => panic!("应为 Blocked, 实际: {:?}", other),
        }
        assert_eq!(runner.violations().len(), 2);
    }

    #[tokio::test]
    async fn test_runner_stream_chunk_block() {
        let config = GuardrailsConfig::new().with_streaming(Arc::new(KeywordStreamGuard));
        let mut runner = GuardrailRunner::new(config);
        // sliding-window probe contains SECRET -> Block
        let ctx = ChunkContext {
            token: "y",
            window: "x SECRET y",
            full: "x SECRET y",
        };
        match runner.validate_stream_chunk(&ctx).await {
            // the detecting rail's reason is carried, not replaced by a generic string
            ChunkAction::Block { reason } => assert!(reason.contains("SECRET"), "got: {reason}"),
            other => panic!("应为 Block, 实际: {other:?}"),
        }
        let violations = runner.violations();
        assert_eq!(violations.len(), 1);
        assert!(violations[0].reason.contains("SECRET"));
    }

    #[tokio::test]
    async fn test_runner_stream_block_is_rewritten_by_phase_two_rail() {
        // detect-then-rewrite: a detector-only rail blocks, and a separate rail repairs it.
        let config = GuardrailsConfig::new()
            .with_streaming(Arc::new(DetectorOnly))
            .with_streaming(Arc::new(SecretRewriter));
        let mut runner = GuardrailRunner::new(config);
        let ctx = ChunkContext {
            token: "a SECRET b",
            window: "a SECRET b",
            full: "a SECRET b",
        };
        match runner.validate_stream_chunk(&ctx).await {
            ChunkAction::Replace(v) => assert_eq!(v, "a [REDACTED] b"),
            other => panic!("应为 Replace, 实际: {other:?}"),
        }
        // the intervention is auditable with the detection that triggered it
        let violations = runner.violations();
        assert_eq!(violations.len(), 1);
        assert!(
            violations[0].reason.contains("rewritten after detection")
                && violations[0].reason.contains("detected a secret"),
            "got: {:?}",
            violations[0].reason
        );
    }

    #[tokio::test]
    async fn test_runner_stream_block_stands_when_no_rail_rewrites() {
        // A detector whose name the rewriter does not recognise: no rail claims the rewrite, so
        // the block must stand rather than be silently repaired by an unrelated rail.
        struct OtherDetector;
        #[async_trait]
        impl StreamingOutputGuardrail for OtherDetector {
            fn name(&self) -> &str {
                "OtherDetector"
            }
            async fn validate_chunk(&self, ctx: &ChunkContext<'_>) -> ChunkAction {
                if ctx.window.contains("SECRET") {
                    ChunkAction::Block {
                        reason: "other detector fired".to_string(),
                    }
                } else {
                    ChunkAction::Pass
                }
            }
        }

        let config = GuardrailsConfig::new()
            .with_streaming(Arc::new(OtherDetector))
            .with_streaming(Arc::new(SecretRewriter));
        let mut runner = GuardrailRunner::new(config);
        let ctx = ChunkContext {
            token: "a SECRET b",
            window: "a SECRET b",
            full: "a SECRET b",
        };
        match runner.validate_stream_chunk(&ctx).await {
            ChunkAction::Block { reason } => assert_eq!(reason, "other detector fired"),
            other => panic!("应为 Block, 实际: {other:?}"),
        }
        assert_eq!(runner.violations()[0].reason, "other detector fired");
    }

    #[tokio::test]
    async fn test_runner_stream_chunk_replace() {
        let config = GuardrailsConfig::new().with_streaming(Arc::new(RedactStreamGuard));
        let mut runner = GuardrailRunner::new(config);
        let ctx = ChunkContext {
            token: "a secret b",
            window: "a secret b",
            full: "a secret b",
        };
        match runner.validate_stream_chunk(&ctx).await {
            ChunkAction::Replace(v) => assert_eq!(v, "a *** b"),
            other => panic!("应为 Replace, 实际: {:?}", other),
        }
        assert_eq!(runner.violations().len(), 1);
    }

    #[tokio::test]
    async fn test_runner_violations_bounded() {
        // beyond MAX_VIOLATIONS the oldest is dropped, keeping it bounded (P1-2).
        let config = GuardrailsConfig::new();
        let runner = GuardrailRunner::new(config);
        for i in 0..(MAX_VIOLATIONS + 5) {
            runner
                .record_violation(GuardrailViolation {
                    guardrail_name: format!("g{}", i),
                    stage: "test".to_string(),
                    reason: "x".to_string(),
                })
                .await;
        }
        assert_eq!(runner.violations().len(), MAX_VIOLATIONS);
        // the oldest record has been dropped
        assert_ne!(runner.violations()[0].guardrail_name, "g0");
    }

    #[tokio::test]
    async fn test_runner_clear_violations() {
        let config = GuardrailsConfig::new().with_input(Arc::new(AlwaysBlock));
        let mut runner = GuardrailRunner::new(config);
        let _ = runner.validate_input("hi").await;
        assert_eq!(runner.violations().len(), 1);
        runner.clear_violations();
        assert!(runner.violations().is_empty());
    }

    #[tokio::test]
    async fn test_runner_audit_sink_records() {
        let sink = Arc::new(CountingSink {
            recorded: std::sync::atomic::AtomicUsize::new(0),
        });
        let config = GuardrailsConfig::new()
            .with_input(Arc::new(AlwaysBlock))
            .with_audit_sink(sink.clone());
        let mut runner = GuardrailRunner::new(config);
        let _ = runner.validate_input("hi").await;
        assert_eq!(sink.recorded.load(std::sync::atomic::Ordering::SeqCst), 1);
    }
}
