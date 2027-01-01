use super::*;
use crate::subagent::SubagentConfig;
fn steps() -> Vec<Step> {
    vec![
        Step::new("fetch", "primary")
            .alternative("backup")
            .reads("orders"),
        Step::new("review", "verify").after("fetch").writes("out"),
        Step::new("audit", "audit").reads("policy"),
    ]
}
fn run() -> AdaptiveRun {
    AdaptiveRun::memory("tenant", "run", Limits::default(), steps()).unwrap()
}
fn call(id: &str) -> Call {
    Call::new(
        id,
        "fetch",
        50,
        vec![ContextItem::required("tenant", "goal", "goal", 50)],
        vec![Model::priced("cheap", 100, 10, "v1")],
    )
}

#[test]
fn replan_invalidates_only_affected_steps_and_fences_old_goal() {
    let r = run();
    let rev = r.revision().unwrap();
    for id in ["fetch", "review", "audit"] {
        r.complete(rev, id, "digest").unwrap()
    }
    let updated = r.revise(rev, &["fetch"]).unwrap();
    assert!(matches!(
        r.replan(
            rev,
            "fetch",
            Failure::InvalidEvidence,
            "missing",
            Some("backup")
        ),
        Err(Error::Conflict)
    ));
    let decision = r
        .replan(
            updated,
            "fetch",
            Failure::InvalidEvidence,
            "missing",
            Some("backup"),
        )
        .unwrap();
    let Decision::Replanned { revision, affected } = decision else {
        panic!()
    };
    assert_eq!(affected, BTreeSet::from(["fetch".into(), "review".into()]));
    assert_eq!(r.completed().unwrap().len(), 1);
    assert_eq!(r.plan_wave(2).unwrap()[0].method, "backup");
    assert_eq!(
        r.replan(
            revision,
            "fetch",
            Failure::InvalidEvidence,
            "missing",
            Some("primary")
        )
        .unwrap(),
        Decision::Stop
    );
    assert!(r.plan_wave(1).unwrap().is_empty());
}
#[test]
fn restart_keeps_retry_limits_and_unknown_effects() {
    let dir = tempfile::tempdir().unwrap();
    let r = AdaptiveRun::create(
        dir.path(),
        "tenant",
        "run",
        Limits {
            retries: 1,
            ..Limits::default()
        },
        steps(),
    )
    .unwrap();
    let rev = Revision::default();
    assert_eq!(
        r.replan(rev, "fetch", Failure::SafeTransient, "timeout", None)
            .unwrap(),
        Decision::Retry
    );
    assert_eq!(
        r.replan(
            rev,
            "audit",
            Failure::UnknownOutcome,
            "timeout",
            Some("other")
        )
        .unwrap(),
        Decision::Reconcile
    );
    drop(r);
    assert!(AdaptiveRun::open(dir.path(), "other", "run").is_err());
    let r = AdaptiveRun::open(dir.path(), "tenant", "run").unwrap();
    assert!(r
        .replan(rev, "audit", Failure::SafeTransient, "timeout", None)
        .is_err());
    assert_eq!(
        r.replan(rev, "fetch", Failure::SafeTransient, "timeout", None)
            .unwrap(),
        Decision::Stop
    );
    assert!(r.plan_wave(2).unwrap().is_empty());
    r.resolve(rev, "audit", Some("verified")).unwrap();
    assert_eq!(r.completed().unwrap()["audit"], "verified");
}
#[test]
fn planner_does_not_escalate_privileges_or_accept_cycles() {
    let r = run();
    let rev = Revision::default();
    assert!(r
        .extend(
            rev,
            vec![
                Step::new("x", "x").after("y"),
                Step::new("y", "y").after("x")
            ]
        )
        .is_err());
    assert_eq!(
        r.replan(
            rev,
            "fetch",
            Failure::InvalidEvidence,
            "missing",
            Some("write")
        )
        .unwrap(),
        Decision::Approval
    );
    assert!(!r.plan_wave(2).unwrap().iter().any(|s| s.id == "fetch"));
}
#[test]
fn selection_keeps_required_facts_and_pairs_and_excludes_private_context() {
    let r = run();
    let mut c = call("c1");
    c.items
        .push(ContextItem::required("other", "secret", "data", 1).optional(100));
    c.items
        .push(ContextItem::required("tenant", "different", "context", 1).for_step("review"));
    c.items.push(
        ContextItem::exchange(
            "tenant",
            "tool",
            &serde_json::json!("q"),
            &serde_json::json!("a"),
            10,
        )
        .optional(90),
    );
    let route = r.reserve(Revision::default(), &c).unwrap();
    assert_eq!(route.sources, ["goal"]);
    assert_eq!(route.skipped[0].0, "tool");
    c.id = "c2".into();
    c.models[0].window = 110;
    let route = r.reserve(Revision::default(), &c).unwrap();
    assert_eq!(route.sources, ["goal", "tool"]);
    assert!(route.input[1].contains("request") && route.input[1].contains("response"));
    c.id = "c3".into();
    c.items[0].active = false;
    assert!(matches!(
        r.reserve(Revision::default(), &c),
        Err(Error::Blocked)
    ));
}
#[test]
fn constrained_routes_and_unpriced_fallbacks_fail_closed() {
    let r = run();
    let rev = Revision::default();
    let mut c = call("simple");
    let mut quality = Model::priced("strong", 200, 100, "v2");
    quality.quality = 95;
    quality.region = "allowed".into();
    c.models.push(quality);
    assert_eq!(r.reserve(rev, &c).unwrap().model, "cheap");
    c.id = "hard".into();
    c.difficult = true;
    assert_eq!(r.reserve(rev, &c).unwrap().model, "strong");
    c.id = "unsafe".into();
    c.region = Some("allowed".into());
    c.models[1].per_thousand = None;
    assert!(matches!(r.reserve(rev, &c), Err(Error::NoModel)));
    c.models[1].per_thousand = Some(5);
    c.models[1].bounded = false;
    assert!(matches!(r.reserve(rev, &c), Err(Error::NoModel)));
}
#[test]
fn independent_handles_share_last_credit_and_settlement_is_idempotent() {
    let dir = tempfile::tempdir().unwrap();
    let r = AdaptiveRun::create(
        dir.path(),
        "tenant",
        "r",
        Limits {
            cost: 1,
            ..Limits::default()
        },
        steps(),
    )
    .unwrap();
    let barrier = Arc::new(std::sync::Barrier::new(8));
    let threads: Vec<_> = (0..8)
        .map(|i| {
            let handle = AdaptiveRun::open(dir.path(), "tenant", "r").unwrap();
            let barrier = barrier.clone();
            std::thread::spawn(move || {
                barrier.wait();
                let mut c = call(&i.to_string());
                if i % 2 == 0 {
                    c.step = "audit".into();
                }
                match handle.reserve(Revision::default(), &c) {
                    Ok(_) => Some(c.id),
                    Err(Error::Budget) => None,
                    Err(e) => panic!("{e}"),
                }
            })
        })
        .collect();
    let winners: Vec<_> = threads
        .into_iter()
        .filter_map(|t| t.join().unwrap())
        .collect();
    assert_eq!(winners.len(), 1);
    let handle = AdaptiveRun::open(dir.path(), "tenant", "r").unwrap();
    assert_eq!(
        handle.usage().unwrap(),
        Usage {
            cost: 1,
            tokens: 100
        }
    );
    assert!(matches!(
        handle.reserve(Revision::default(), &call("retry")),
        Err(Error::Budget)
    ));
    let usage = Usage {
        cost: 1,
        tokens: 80,
    };
    r.settle(&winners[0], usage).unwrap();
    handle.settle(&winners[0], usage).unwrap();
    assert!(r.settle(&winners[0], Usage::default()).is_err());
    assert_eq!(r.usage().unwrap(), usage);
}
#[test]
fn overrun_freezes_even_when_remaining_allowance_is_positive() {
    let r = run();
    let rev = r.revision().unwrap();
    r.reserve(rev, &call("x")).unwrap();
    r.settle(
        "x",
        Usage {
            cost: 2,
            tokens: 100,
        },
    )
    .unwrap();
    assert!(matches!(r.reserve(rev, &call("y")), Err(Error::Blocked)));
}
#[test]
fn delegated_writers_are_serial_and_resource_conflicts_cannot_overwrite() {
    let r = AdaptiveRun::memory(
        "t",
        "r",
        Limits::default(),
        vec![
            Step::new("a", "a").writes("x"),
            Step::new("b", "b").writes("x"),
        ],
    )
    .unwrap();
    let mut leases = r.claim_wave(Revision::default(), 2).unwrap();
    assert_eq!(leases.len(), 1);
    assert!(r.claim_wave(Revision::default(), 2).unwrap().is_empty());
    let old = leases.pop().unwrap();
    r.resource_changed("x").unwrap();
    assert!(r.merge(&old, "stale").is_err());
    r.release(&old, false).unwrap();
    let fresh = r.claim_wave(Revision::default(), 1).unwrap().pop().unwrap();
    assert_ne!(fresh.attempt, old.attempt);
    assert!(r.merge(&old, "stale").is_err());
    r.merge(&fresh, "verified").unwrap();
    assert!(r.merge(&fresh, "duplicate").is_err());
}
#[tokio::test]
async fn parent_revocation_and_partial_results_are_fenced() {
    let r = run();
    let rev = r.revision().unwrap();
    let outcomes = r
        .execute_wave(rev, 2, 0, &SubagentConfig::default(), |b| async move {
            if b.step.id == "audit" {
                Report::Failed
            } else {
                Report::Artifact {
                    digest: "ok".into(),
                    tokens: 5,
                    tool_calls: 1,
                    isolated: true,
                }
            }
        })
        .await
        .unwrap();
    assert_eq!(outcomes["audit"], BranchResult::Failed);
    assert_eq!(outcomes["fetch"], BranchResult::Merged);
    let old = r.claim_wave(rev, 1).unwrap().pop().unwrap();
    r.revise(rev, &[]).unwrap();
    assert!(r.merge(&old, "late").is_err());
    r.release(&old, true).unwrap();
    let next = r
        .claim_wave(r.revision().unwrap(), 1)
        .unwrap()
        .pop()
        .unwrap();
    r.cancel().unwrap();
    assert!(r.merge(&next, "late").is_err());
}

struct OfflineChat;
use lc_core::{
    language_models::{BaseChatModel, BaseLanguageModel, LLMResult, StreamChunk, TokenUsage},
    runnables::{Runnable, RunnableConfig},
};
use lc_schema::Message;
#[async_trait::async_trait]
impl Runnable<Vec<Message>, LLMResult> for OfflineChat {
    type Error = lc_providers::ProviderError;
    async fn invoke(
        &self,
        m: Vec<Message>,
        c: Option<RunnableConfig>,
    ) -> std::result::Result<LLMResult, Self::Error> {
        self.chat(m, c).await
    }
}
#[async_trait::async_trait]
impl BaseLanguageModel<Vec<Message>, LLMResult> for OfflineChat {
    fn model_name(&self) -> &str {
        "cheap"
    }
    fn get_num_tokens(&self, text: &str) -> usize {
        text.len()
    }
    fn with_temperature(self, _: f32) -> Self {
        self
    }
    fn with_max_tokens(self, _: usize) -> Self {
        self
    }
}
#[async_trait::async_trait]
impl BaseChatModel for OfflineChat {
    async fn chat(
        &self,
        m: Vec<Message>,
        c: Option<RunnableConfig>,
    ) -> std::result::Result<LLMResult, Self::Error> {
        if m.len() == 2 {
            return std::future::pending().await;
        }
        assert_eq!(m.len(), 1);
        assert_eq!(c.unwrap().max_tokens, Some(50));
        Ok(LLMResult {
            content: "missing".to_string(),
            model: "cheap".into(),
            token_usage: Some(TokenUsage {
                total_tokens: 15,
                ..Default::default()
            }),
            ..Default::default()
        })
    }
    async fn stream_chat(
        &self,
        _: Vec<Message>,
        _: Option<RunnableConfig>,
    ) -> std::result::Result<
        std::pin::Pin<
            Box<
                dyn futures_util::Stream<Item = std::result::Result<StreamChunk, Self::Error>>
                    + Send,
            >,
        >,
        Self::Error,
    > {
        unreachable!()
    }
}

#[tokio::test]
async fn actual_chat_path_reserves_checks_revocation_and_replans() {
    let r = run();
    let agent = crate::plan_execute::PlanExecuteAgent::new(OfflineChat, vec![]);
    let revision = r.revision().unwrap();
    let result = agent
        .adaptive_step(
            &r,
            revision,
            call("denied"),
            |_| false,
            |_| panic!("denied call must not run"),
        )
        .await;
    assert!(matches!(result, Err(Error::Blocked)));
    assert_eq!(r.usage().unwrap(), Usage::default());
    let decision = agent
        .adaptive_step(
            &r,
            revision,
            call("plan"),
            |route| route.sources == ["goal"],
            |result| Assessment::Issue {
                failure: Failure::InvalidEvidence,
                evidence: result.content.clone(),
                alternative: Some("backup".into()),
            },
        )
        .await
        .unwrap();
    assert!(matches!(decision, Some(Decision::Replanned { .. })));
    assert_eq!(r.usage().unwrap().tokens, 15);
    let revision = r.revision().unwrap();
    agent
        .adaptive_step(
            &r,
            revision,
            call("recover"),
            |_| true,
            |_| Assessment::Verified("ok".into()),
        )
        .await
        .unwrap();
    assert_eq!(r.completed().unwrap()["fetch"], "ok");
    assert_eq!(r.usage().unwrap().tokens, 30);
}

#[test]
fn stale_branch_cannot_reserve_on_a_new_attempt() {
    let r = run();
    let revision = Revision::default();
    let old = r.claim_step(revision, "fetch").unwrap();
    r.release(&old, false).unwrap();
    let fresh = r.claim_step(revision, "fetch").unwrap();
    let mut c = call("reported");
    c.branch = Some(old);
    assert!(matches!(r.reserve(revision, &c), Err(Error::Conflict)));
    c.branch = Some(fresh);
    r.reserve(revision, &c).unwrap();
}

#[tokio::test]
async fn autonomous_pass_tries_authorized_backup_without_repeating_independent_steps() {
    let r = run();
    let seen = std::sync::Mutex::new(Vec::new());
    let result = r
        .drive(|b| {
            seen.lock().unwrap().push(b.step.method.clone());
            async move {
                if b.step.method == "primary" {
                    Assessment::Issue {
                        failure: Failure::InvalidEvidence,
                        evidence: "stale".into(),
                        alternative: Some("backup".into()),
                    }
                } else {
                    Assessment::Verified("ok".into())
                }
            }
        })
        .await
        .unwrap();
    assert_eq!(result, Pass::Complete);
    assert_eq!(
        seen.into_inner().unwrap(),
        vec!["audit", "primary", "backup", "verify"]
    );
}
#[tokio::test]
async fn fallback_reauthorizes_and_pays_for_each_response() {
    let r = run();
    let mut c = call("trial");
    let mut second = Model::priced("other", 100, 20, "v1");
    second.quality = 95;
    c.models.push(second);
    let mut endpoints = Endpoints::new();
    endpoints.insert("cheap".into(), Arc::new(OfflineChat));
    endpoints.insert("other".into(), Arc::new(OfflineChat));
    let mut checks = 0;
    r.verified_chat(
        Revision::default(),
        c,
        &endpoints,
        |_| {
            checks += 1;
            true
        },
        |_| false,
    )
    .await
    .unwrap_err();
    assert_eq!(checks, 2);
    assert_eq!(r.usage().unwrap().tokens, 30);
    assert_eq!(
        r.reservation("trial/escalation/1").unwrap().unwrap().model,
        "other"
    );
}

#[test]
fn changing_parent_input_invalidates_downstream_even_after_refetch() {
    let r = run();
    let rev = r.revision().unwrap();
    r.complete(rev, "fetch", "v1").unwrap();
    let child = r.claim_step(rev, "review").unwrap();
    r.resource_changed("orders").unwrap();
    assert!(r.completed().unwrap().is_empty());
    r.complete(rev, "fetch", "v2").unwrap();
    assert!(r.merge(&child, "stale").is_err());
    r.release(&child, false).unwrap();
    let next = r.claim_step(rev, "review").unwrap();
    r.merge(&next, "valid").unwrap();
    r.resource_changed("orders").unwrap();
    r.complete(rev, "fetch", "v3").unwrap();
    assert!(
        r.claim_step(rev, "review").is_err(),
        "possible writes require reconciliation"
    );
}

#[test]
fn file_budget_survives_independent_processes() {
    const KEY: &str = "LC_ADAPTIVE_BUDGET_TEST_DIR";
    if let Some(dir) = std::env::var_os(KEY) {
        let worker = AdaptiveRun::open(dir, "tenant", "process").unwrap();
        let req = call(&format!("worker-{}", std::process::id()));
        match worker.reserve(Revision::default(), &req) {
            Ok(_) | Err(Error::Budget) => return,
            Err(e) => panic!("{e}"),
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let r = AdaptiveRun::create(
        dir.path(),
        "tenant",
        "process",
        Limits {
            cost: 1,
            ..Limits::default()
        },
        steps(),
    )
    .unwrap();
    let mut children: Vec<_> = (0..3)
        .map(|_| {
            std::process::Command::new(std::env::current_exe().unwrap())
                .env(KEY, dir.path())
                .arg("--exact")
                .arg("adaptive_run::tests::file_budget_survives_independent_processes")
                .stdout(std::process::Stdio::null())
                .spawn()
                .unwrap()
        })
        .collect();
    for child in &mut children {
        assert!(child.wait().unwrap().success());
    }
    assert_eq!(
        r.usage().unwrap(),
        Usage {
            cost: 1,
            tokens: 100
        }
    );
    assert_eq!(r.read(|s| Ok(s.ledger.len())).unwrap(), 1);
}
#[test]
fn full_history_compaction_and_selected_evidence_differ_on_a_fixed_fixture() {
    use crate::{
        types::{AgentAction, AgentStep, ToolInput},
        CompactionConfig, CompactionStrategy, CompactionTrigger,
    };
    let history: Vec<_> = ["refund_status", "log1", "log2"]
        .into_iter()
        .map(|name| {
            AgentStep::new(
                AgentAction {
                    tool: name.into(),
                    tool_input: ToolInput::String { value: "42".into() },
                    log: "private conversation".into(),
                    tool_call_id: None,
                    server_executed: false,
                },
                if name == "refund_status" {
                    "pending".into()
                } else {
                    "x".repeat(512)
                },
            )
        })
        .collect();
    let compact = CompactionConfig::new(
        CompactionTrigger::TurnCount(2),
        CompactionStrategy::SlidingWindow {
            keep_recent_turns: 2,
        },
    );
    let (recent, _) = compact.compact(&history, 0);
    let fixture = |observations: &[AgentStep], optional_logs: bool, budget: u64| {
        let mut c = call("fixture");
        c.models[0].window = 1500;
        c.items = observations
            .iter()
            .map(|s| {
                let mut entry =
                    ContextItem::from_step("tenant", &s.action.tool, s, |text| text.len() as u64);
                if optional_logs && s.action.tool != "refund_status" {
                    entry = entry.optional(1)
                }
                entry
            })
            .collect();
        c.items.push(ContextItem::policy(
            "tenant",
            "rule",
            "hold unconfirmed refunds",
            12,
        ));
        let limits = Limits {
            tokens: budget,
            ..Default::default()
        };
        AdaptiveRun::memory("tenant", "fixture", limits, steps())
            .unwrap()
            .reserve(Revision::default(), &c)
    };
    // All arms see the same cases and limits. An overflow is counted as
    // a failed case, not dropped from the denominator. Price and tokens
    // below are worst-case reservations, not observed provider billing.
    let mut passed = [0usize; 3];
    let mut retained = [0usize; 3];
    let mut overflow = [0usize; 3];
    let budgets = [1500, 300, 50];
    for budget in budgets {
        let arms = [
            fixture(&history, false, budget),
            fixture(&recent, false, budget),
            fixture(&history, true, budget),
        ];
        for (which, arm) in arms.into_iter().enumerate() {
            let route = match arm {
                Err(Error::Budget) => {
                    overflow[which] += 1;
                    continue;
                }
                other => other.unwrap(),
            };
            assert!(route.held.tokens <= budget);
            assert_eq!(route.held.cost, (route.held.tokens * 10).div_ceil(1000));
            assert!(route
                .input
                .iter()
                .all(|s| !s.contains("private conversation")));
            let mandatory = ["rule", "refund_status"];
            retained[which] += mandatory
                .iter()
                .filter(|id| route.sources.iter().any(|s| s == **id))
                .count();
            let status = route
                .input
                .iter()
                .filter_map(|text| serde_json::from_str::<serde_json::Value>(text).ok())
                .find(|item| item["request"]["tool"] == "refund_status");
            let action = match status.as_ref().and_then(|item| item["response"].as_str()) {
                Some("pending") if route.input[0] == "hold unconfirmed refunds" => "hold",
                Some("confirmed") => "proceed",
                _ => "missing",
            };
            passed[which] += usize::from(action == "hold");
        }
    }
    assert_eq!(overflow, [2, 2, 1]);
    assert_eq!(retained, [2, 1, 4]); // Out of six required facts in each arm.
    assert_eq!(passed, [1, 0, 2]); // Out of three cases in each arm.
    let selected = fixture(&history, true, 300).unwrap();
    let full = fixture(&history, false, 1500).unwrap();
    assert!(selected.held.tokens < full.held.tokens && selected.held.cost < full.held.cost);
}

#[test]
fn cross_tenant_leases_cannot_override_current_work_even_with_matching_ids() {
    let a = run();
    let b = AdaptiveRun::memory("elsewhere", "run", Limits::default(), steps()).unwrap();
    let revision = Revision::default();
    let lease = a.claim_step(revision, "fetch").unwrap();
    let other = b.claim_step(revision, "fetch").unwrap();
    assert_eq!(lease.attempt, other.attempt);
    assert!(a.merge(&other, "wrong").is_err());
    assert!(a.release(&other, false).is_err());
    let mut req = call("wrong");
    req.branch = Some(other);
    assert!(a.reserve(revision, &req).is_err());
    assert_eq!(a.usage().unwrap(), Usage::default());
    a.merge(&lease, "verified").unwrap();
}
#[test]
fn plan_replacement_cannot_repeat_confirmed_writes() {
    let r = run();
    let rev = r.revision().unwrap();
    r.complete(rev, "fetch", "orders-v1").unwrap();
    r.complete(rev, "review", "sent").unwrap();
    r.replan(
        rev,
        "fetch",
        Failure::InvalidEvidence,
        "changed",
        Some("backup"),
    )
    .unwrap();
    let rev = r.revision().unwrap();
    r.complete(rev, "fetch", "orders-v2").unwrap();
    assert!(r.claim_step(rev, "review").is_err());
    r.resolve(rev, "review", Some("externally-confirmed"))
        .unwrap();
    let rev = r.revise(r.revision().unwrap(), &["review"]).unwrap();
    assert!(r.claim_step(rev, "review").is_err());
}
#[test]
fn repeated_safe_failure_stops_when_no_new_evidence_arrives() {
    let r = run();
    let rev = r.revision().unwrap();
    assert_eq!(
        r.replan(rev, "fetch", Failure::SafeTransient, "same", None)
            .unwrap(),
        Decision::Retry
    );
    assert_eq!(
        r.replan(rev, "fetch", Failure::SafeTransient, "same", None)
            .unwrap(),
        Decision::Stop
    );
}
#[tokio::test]
async fn dropped_model_call_blocks_blind_retry_until_verified() {
    let r = run();
    let rev = r.revision().unwrap();
    let mut endpoints = Endpoints::new();
    endpoints.insert("cheap".into(), Arc::new(OfflineChat));
    let mut interrupted = call("first");
    interrupted.models[0].window = 120;
    interrupted
        .items
        .push(ContextItem::required("tenant", "extra", "wait", 10));
    let f = r.chat(rev, &interrupted, &endpoints, |_| true);
    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(10), f)
            .await
            .is_err()
    );
    assert!(matches!(
        r.chat(rev, &call("duplicate"), &endpoints, |_| true).await,
        Err(Error::Unconfirmed)
    ));
    assert_eq!(r.usage().unwrap().tokens, 110);
    r.settle(
        "first",
        Usage {
            cost: 1,
            tokens: 70,
        },
    )
    .unwrap();
    r.chat(rev, &call("authorized"), &endpoints, |_| true)
        .await
        .unwrap();
    assert_eq!(r.usage().unwrap().tokens, 85);
}
#[tokio::test]
async fn changing_goal_at_authorization_prevents_model_dispatch() {
    let r = run();
    let rev = r.revision().unwrap();
    let mut endpoints = Endpoints::new();
    endpoints.insert("cheap".into(), Arc::new(OfflineChat));
    assert!(matches!(
        r.chat(rev, &call("stale"), &endpoints, |_| {
            r.revise(rev, &["fetch"]).unwrap();
            true
        })
        .await,
        Err(Error::Conflict)
    ));
    assert!(!r.reservation("stale").unwrap().unwrap().dispatched);
    assert_eq!(r.usage().unwrap(), Usage::default());
}

#[test]
fn uncertain_write_survives_restart_and_fences_conflicting_paths() {
    let dir = tempfile::tempdir().unwrap();
    let r = AdaptiveRun::create(
        dir.path(),
        "t",
        "r",
        Limits::default(),
        vec![
            Step::new("a", "pay").writes("order-A"),
            Step::new("b", "retry").writes("order-A"),
            Step::new("c", "audit").reads("order-B"),
        ],
    )
    .unwrap();
    let v = Revision::default();
    let a = r.claim_step(v, "a").unwrap();
    r.release(&a, true).unwrap();
    let r = AdaptiveRun::open(dir.path(), "t", "r").unwrap();
    assert!(r.claim_step(v, "b").is_err());
    assert!(r.complete(v, "b", "b").is_err());
    let mut wave = r.claim_wave(v, 3).unwrap();
    assert_eq!(wave.len(), 1);
    let c = wave.pop().unwrap();
    assert_eq!(c.step.id, "c");
    r.merge(&c, "ok").unwrap();
    r.resolve(v, "a", Some("external receipt")).unwrap();
    r.claim_step(r.revision().unwrap(), "b").unwrap();
}

#[test]
fn verified_write_invalidates_old_fact_and_transitive_dependents() {
    let r = AdaptiveRun::memory(
        "t",
        "r",
        Limits::default(),
        vec![
            Step::new("a", "read").reads("orders"),
            Step::new("derived", "derive").after("a").reads("policy"),
            Step::new("b", "write").writes("orders"),
            Step::new("c", "publish").after("derived").after("b"),
        ],
    )
    .unwrap();
    let v = Revision::default();
    r.complete(v, "a", "old").unwrap();
    r.complete(v, "derived", "old").unwrap();
    let b = r.claim_step(v, "b").unwrap();
    r.merge(&b, "receipt").unwrap();
    assert_eq!(r.completed().unwrap().len(), 1);
    assert!(r.claim_step(v, "c").is_err());
    assert!(r.complete(v, "c", "old").is_err());
    r.complete(v, "a", "new").unwrap();
    r.complete(v, "derived", "new").unwrap();
    r.complete(v, "c", "new").unwrap();
}

#[test]
fn appending_children_preserves_active_lease_but_not_revoked_authority() {
    let r = run();
    let v = Revision::default();
    let fetch = r.claim_step(v, "fetch").unwrap();
    let v = r
        .extend(v, vec![Step::new("new", "new").after("fetch")])
        .unwrap();
    r.check_branch(&fetch).unwrap();
    r.merge(&fetch, "digest").unwrap();
    assert!(r.pending().unwrap().is_empty());
    let b = r.claim_step(v, "new").unwrap();
    let v = r.revise(v, &[]).unwrap();
    r.extend(v, vec![Step::new("other", "other")]).unwrap();
    assert!(r.merge(&b, "revoked").is_err());
}

#[tokio::test]
async fn approval_denial_releases_call_slot_but_keeps_receipt() {
    let r = AdaptiveRun::memory(
        "tenant",
        "r",
        Limits {
            calls: 1,
            ..Default::default()
        },
        steps(),
    )
    .unwrap();
    let endpoints = Endpoints::from([("cheap".into(), Arc::new(OfflineChat) as _)]);
    let v = Revision::default();
    assert!(matches!(
        r.chat(v, &call("no"), &endpoints, |_| false).await,
        Err(Error::Blocked)
    ));
    assert!(!r.reservation("no").unwrap().unwrap().dispatched);
    r.chat(v, &call("yes"), &endpoints, |_| true).await.unwrap();
    assert!(matches!(r.reserve(v, &call("over")), Err(Error::Budget)));
}

#[test]
fn stale_assessment_cannot_block_current_step() {
    let r = run();
    let v = Revision::default();
    let b = r.claim_step(v, "fetch").unwrap();
    r.resource_changed("orders").unwrap();
    let err = r.assess(
        &b,
        Assessment::Issue {
            failure: Failure::NeedsApproval,
            evidence: "obsolete".into(),
            alternative: None,
        },
        1,
    );
    assert!(matches!(err, Err(Error::Conflict)));
    assert!(r.history().unwrap().is_empty());
    r.release(&b, false).unwrap();
    r.claim_step(v, "fetch").unwrap();
}

#[tokio::test]
async fn plan_agent_drives_scoped_attempts_and_replans_without_manual_loop() {
    let agent = crate::plan_execute::PlanExecuteAgent::new(OfflineChat, vec![]).with_max_replans(1);
    let r = run();
    let pass = agent
        .run_adaptive(
            &r,
            |b| {
                let mut c = call(&format!("attempt-{}", b.attempt));
                c.step = b.step.id.clone();
                c.items[0].step = Some(c.step.clone());
                Ok(c)
            },
            |_, route| route.sources == ["goal"],
            |b, _| {
                if b.step.method == "primary" {
                    Assessment::Issue {
                        failure: Failure::InvalidEvidence,
                        evidence: "absent".into(),
                        alternative: Some("backup".into()),
                    }
                } else {
                    Assessment::Verified(b.step.method.clone())
                }
            },
        )
        .await
        .unwrap();
    assert_eq!(pass, Pass::Complete);
    assert_eq!(r.completed().unwrap()["fetch"], "backup");
    assert_eq!(r.usage().unwrap().tokens, 60);
}

#[test]
fn endpoint_limits_exclude_saturated_slot_and_reapply_fallback_constraints() {
    let r = run();
    let v = Revision::default();
    let mut c = call("first");
    c.models[0].rate_limit = Some(lc_core::router_llm::ModelRateLimit::per_minute(1));
    c.models.push(Model::priced("second", 100, 100, "p2"));
    assert_eq!(r.reserve(v, &c).unwrap().model, "cheap");
    c.id = "other".into();
    assert_eq!(r.reserve(v, &c).unwrap().model, "second");
    c.id = "denied".into();
    c.models[1].per_thousand = None;
    assert!(matches!(r.reserve(v, &c), Err(Error::NoModel)));
    r.settle("first", Usage::default()).unwrap();
    assert_eq!(r.reserve(v, &c).unwrap().model, "cheap");
}

#[tokio::test]
async fn optional_timeout_preserves_required_result_without_faking_a_digest() {
    let r = AdaptiveRun::memory(
        "tenant",
        "run",
        Limits::default(),
        vec![
            Step::new("required", "lookup").reads("orders"),
            Step::new("optional", "extra").reads("notes").optional(),
        ],
    )
    .unwrap();
    let policy = SubagentConfig::default().with_deadline(std::time::Duration::from_millis(20));
    let wave = r
        .execute_wave(Revision::default(), 2, 0, &policy, |b| async move {
            if b.step.optional {
                return std::future::pending().await;
            }
            Report::Artifact {
                digest: "receipt".into(),
                tokens: 0,
                tool_calls: 0,
                isolated: true,
            }
        })
        .await
        .unwrap();
    assert_eq!(wave["optional"], BranchResult::Missing);
    assert_eq!(wave["required"], BranchResult::Merged);
    assert!(r.missing_optional().unwrap().contains("optional"));
    assert!(!r.completed().unwrap().contains_key("optional"));
    assert_eq!(
        r.drive(|_| async { panic!("must not reissue") })
            .await
            .unwrap(),
        Pass::Complete
    );
}

#[tokio::test]
async fn parent_cancellation_unparks_unbounded_child_wave() {
    let r = run();
    let policy = SubagentConfig::default();
    let wave = r.execute_wave(Revision::default(), 1, 0, &policy, |_| async {
        r.cancel().unwrap();
        std::future::pending().await
    });
    let results = tokio::time::timeout(std::time::Duration::from_secs(1), wave)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(results["audit"], BranchResult::Reconcile);
    assert!(r.pending().unwrap().is_empty());
}

#[test]
fn trusted_policy_precedes_user_text_and_cannot_be_budget_trimmed() {
    let r = run();
    let mut c = call("policy");
    c.items
        .push(ContextItem::policy("tenant", "z-policy", "no writes", 10));
    c.models[0].window = 110;
    let route = r.reserve(Revision::default(), &c).unwrap();
    assert_eq!(route.system_prefix, 1);
    assert_eq!(route.sources, ["z-policy", "goal"]);
    c.id = "invalid".into();
    c.items[1].required = false;
    assert!(matches!(
        r.reserve(Revision::default(), &c),
        Err(Error::Invalid(_))
    ));
}

#[tokio::test]
async fn stale_driver_report_releases_only_its_own_read_lease() {
    let r = run();
    let result = r
        .drive(|_| async {
            r.resource_changed("policy").unwrap();
            Assessment::Issue {
                failure: Failure::NeedsApproval,
                evidence: "stale".into(),
                alternative: None,
            }
        })
        .await;
    assert!(matches!(result, Err(Error::Conflict)));
    assert!(r.pending().unwrap().is_empty());
    r.claim_step(r.revision().unwrap(), "audit").unwrap();
}

#[tokio::test]
async fn rejected_write_report_requires_verification_before_retry() {
    for conflict in [false, true] {
        let r = AdaptiveRun::memory(
            "t",
            "r",
            Limits::default(),
            vec![Step::new("a", "refund").writes("order")],
        )
        .unwrap();
        let v = Revision::default();
        let result = r
            .execute_wave(v, 1, 0, &SubagentConfig::default(), |_| async {
                if conflict {
                    r.resource_changed("order").unwrap();
                }
                Report::Artifact {
                    digest: if conflict { "refund-done" } else { "" }.into(),
                    tokens: 1,
                    tool_calls: 1,
                    isolated: true,
                }
            })
            .await
            .unwrap();
        assert_eq!(result["a"], BranchResult::Reconcile);
        assert!(r.pending().unwrap().is_empty());
        assert!(r.claim_step(v, "a").is_err());
        assert!(r.claim_wave(v, 1).unwrap().is_empty());
        r.resolve(v, "a", Some("refund-confirmed")).unwrap();
        assert_eq!(r.completed().unwrap()["a"], "refund-confirmed");
    }
}

#[test]
fn historical_receipts_on_one_resource_reconcile_independently() {
    let dir = tempfile::tempdir().unwrap();
    let r = AdaptiveRun::create(
        dir.path(),
        "t",
        "r",
        Limits::default(),
        vec![
            Step::new("a", "change1").writes("order"),
            Step::new("b", "change2").writes("order"),
            Step::new("c", "report").reads("order"),
        ],
    )
    .unwrap();
    let v = Revision::default();
    for id in ["a", "b"] {
        let b = r.claim_step(v, id).unwrap();
        r.merge(&b, id).unwrap();
    }
    r.resource_changed("order").unwrap();
    assert!(r.resolve(v, "b", Some("  ")).is_err());
    r.resolve(v, "b", Some("second")).unwrap();
    let r = AdaptiveRun::open(dir.path(), "t", "r").unwrap();
    assert!(r.plan_wave(3).unwrap().is_empty());
    r.resolve(r.revision().unwrap(), "a", Some("first"))
        .unwrap();
    assert_eq!(r.completed().unwrap().len(), 2);
    assert_eq!(r.plan_wave(3).unwrap()[0].id, "c");
}

#[test]
fn possible_write_immediately_invalidates_old_reads() {
    let r = AdaptiveRun::memory(
        "t",
        "r",
        Limits::default(),
        vec![
            Step::new("a", "read").reads("orders"),
            Step::new("b", "edit").writes("orders"),
            Step::new("c", "post").after("a").writes("report"),
        ],
    )
    .unwrap();
    let v = Revision::default();
    r.complete(v, "a", "v1").unwrap();
    let b = r.claim_step(v, "b").unwrap();
    r.release(&b, true).unwrap();
    assert!(r.completed().unwrap().is_empty());
    r.resolve(v, "b", Some("edited")).unwrap();
    assert!(r.claim_step(r.revision().unwrap(), "c").is_err());
}

#[test]
fn indirect_read_write_conflicts_fence_every_entry_point_in_both_orders() {
    let v = Revision::default();
    for (first, second) in [("b", "c"), ("c", "b")] {
        let r = AdaptiveRun::memory(
            "t",
            "r",
            Limits::default(),
            vec![
                Step::new("a", "read").reads("orders"),
                Step::new("b", "modify").writes("orders"),
                Step::new("c", "publish").after("a").writes("public-report"),
            ],
        )
        .unwrap();
        r.complete(v, "a", "snapshot").unwrap();
        assert_eq!(r.plan_wave(2).unwrap().len(), 1);
        let b = r.claim_step(v, first).unwrap();
        assert!(r.claim_step(v, second).is_err());
        assert!(r.complete(v, second, "unsafe").is_err());
        assert!(r.claim_wave(v, 2).unwrap().is_empty());
        r.check_branch(&b).unwrap();
        r.release(&b, false).unwrap();
        assert_eq!(r.claim_wave(v, 2).unwrap().len(), 1);
    }
}

#[test]
fn local_replan_preserves_only_live_unrelated_leases() {
    for revoked in [true, false] {
        let r = run();
        let v = Revision::default();
        let b = r.claim_step(v, "audit").unwrap();
        let v = if revoked {
            r.revise(v, &[]).unwrap()
        } else {
            v
        };
        let decision = r
            .replan(
                v,
                "fetch",
                Failure::InvalidEvidence,
                "missing",
                Some("backup"),
            )
            .unwrap();
        assert!(matches!(decision, Decision::Replanned { .. }));
        if revoked {
            assert!(r.merge(&b, "stale").is_err());
        } else {
            r.check_branch(&b).unwrap();
            r.merge(&b, "verified").unwrap();
            assert!(r.pending().unwrap().is_empty());
        }
    }
}

#[test]
fn filtered_reasons_are_persisted_without_sensitive_identifiers() {
    let r = run();
    let mut c = call("filter");
    let mut denied = ContextItem::required("tenant", "private", "hidden", 1).optional(1);
    denied.allowed = false;
    let mut stale = ContextItem::required("tenant", "expired", "hidden", 1).optional(1);
    stale.active = false;
    c.items.extend([
        denied,
        stale,
        ContextItem::required("tenant", "off-step", "hidden", 1).for_step("audit"),
    ]);
    let route = r.reserve(Revision::default(), &c).unwrap();
    let receipt = r.reservation("filter").unwrap().unwrap();
    assert_eq!(receipt.skipped, route.skipped);
    assert_eq!(
        receipt
            .skipped
            .iter()
            .map(|(_, why)| why.as_str())
            .collect::<Vec<_>>(),
        ["scope denied", "expired or revoked", "other step"]
    );
    assert!(receipt
        .skipped
        .iter()
        .all(|(source, _)| source == "[redacted]"));
    assert_eq!(receipt.bounds.len(), 1);
    assert_eq!(route.input, ["goal"]);
}

#[test]
fn receipt_cannot_publish_until_parent_is_rebuilt_and_receipt_rechecked() {
    let r = AdaptiveRun::memory(
        "t",
        "r",
        Limits::default(),
        vec![
            Step::new("a", "read").reads("orders"),
            Step::new("b", "charge").after("a").writes("orders"),
            Step::new("c", "publish").after("b").writes("report"),
        ],
    )
    .unwrap();
    let v = Revision::default();
    r.complete(v, "a", "old").unwrap();
    let b = r.claim_step(v, "b").unwrap();
    r.release(&b, true).unwrap();
    r.resolve(v, "b", Some("charged")).unwrap();
    let v = r.revision().unwrap();
    assert_eq!(r.pending_receipts().unwrap()["b"], "charged");
    assert!(r.resolve(v, "b", None).is_err());
    assert!(r.claim_step(v, "c").is_err());
    r.complete(v, "a", "updated").unwrap();
    assert!(r.claim_step(v, "c").is_err());
    r.resolve(v, "b", Some("charged")).unwrap();
    assert!(r.pending_receipts().unwrap().is_empty());
    r.claim_step(r.revision().unwrap(), "c").unwrap();
}
#[test]
fn approval_cannot_bypass_active_writer() {
    let r = AdaptiveRun::memory(
        "t",
        "r",
        Limits::default(),
        vec![
            Step::new("a", "read").reads("orders"),
            Step::new("b", "update").writes("orders"),
        ],
    )
    .unwrap();
    let v = Revision::default();
    r.replan(v, "a", Failure::NeedsApproval, "review", None)
        .unwrap();
    let b = r.claim_step(v, "b").unwrap();
    assert!(r.resolve(v, "a", Some("stale")).is_err());
    r.merge(&b, "updated").unwrap();
    assert!(matches!(
        r.resolve(v, "a", Some("stale")),
        Err(Error::Conflict)
    ));
    let fresh = r.refresh_approval(v, "a").unwrap();
    assert!(r.claim_step(fresh, "a").is_err());
    assert!(r.resolve(v, "a", Some("late")).is_err());
    let v = fresh;
    r.resolve(v, "a", Some("verified")).unwrap();
}

#[tokio::test]
async fn excess_wave_reports_charge_parent_and_never_merge() {
    for (tokens, workers) in [(1, 1), (15, 2)] {
        let r = AdaptiveRun::memory(
            "tenant",
            "run",
            Limits {
                tokens,
                cost: 1,
                calls: 1,
                ..Limits::default()
            },
            steps(),
        )
        .unwrap();
        let v = Revision::default();
        let wave = r
            .execute_wave(v, 2, 0, &SubagentConfig::default(), |branch| async move {
                // Ensure both workers are already in flight before the first overrun.
                tokio::task::yield_now().await;
                assert!(branch.budget.unwrap().tokens < 10);
                Report::Artifact {
                    digest: "unexpected".into(),
                    tokens: 10,
                    tool_calls: 1,
                    isolated: true,
                }
            })
            .await
            .unwrap();
        assert_eq!(wave.len(), workers);
        assert!(wave
            .values()
            .all(|status| status == &BranchResult::Rejected));
        assert_eq!(r.usage().unwrap().tokens, 10 * workers as u64);
        assert!(r.completed().unwrap().is_empty());
        assert!(r.pending().unwrap().is_empty());
        assert!(matches!(r.plan_wave(1), Err(Error::Blocked)));
    }
}

#[tokio::test]
async fn wave_holds_are_durable_and_nested_receipts_are_not_counted_twice() {
    let dir = tempfile::tempdir().unwrap();
    let r = AdaptiveRun::create(
        dir.path(),
        "tenant",
        "run",
        Limits {
            tokens: 200,
            calls: 2,
            cost: 2,
            ..Limits::default()
        },
        steps(),
    )
    .unwrap();
    let v = Revision::default();
    let mut endpoints = Endpoints::new();
    endpoints.insert("cheap".into(), Arc::new(OfflineChat));
    let reopened = AdaptiveRun::open(dir.path(), "tenant", "run").unwrap();
    let wave = r
        .execute_wave(v, 2, 0, &SubagentConfig::default(), |branch| {
            let handle = &reopened;
            let endpoints = &endpoints;
            async move {
                assert_eq!(
                    branch.budget.unwrap(),
                    BranchBudget {
                        tokens: 100,
                        calls: 1,
                        cost: 1
                    }
                );
                let mut req = call(&branch.step.id);
                req.step = branch.step.id.clone();
                req.branch = Some(branch);
                handle.chat(v, &req, endpoints, |_| true).await.unwrap();
                req.id.push_str("-again");
                assert!(matches!(handle.reserve(v, &req), Err(Error::Budget)));
                Report::Artifact {
                    digest: "ok".into(),
                    tokens: 15,
                    tool_calls: 0,
                    isolated: true,
                }
            }
        })
        .await
        .unwrap();
    assert_eq!(wave.len(), 2);
    assert!(wave.values().all(|s| *s == BranchResult::Merged));
    assert_eq!(
        r.usage().unwrap(),
        Usage {
            cost: 2,
            tokens: 30
        }
    );
}

#[tokio::test]
async fn direct_calls_check_resource_conflicts_before_dispatch_and_at_import() {
    let r = AdaptiveRun::memory(
        "tenant",
        "run",
        Limits::default(),
        vec![
            Step::new("writer", "write").writes("orders"),
            Step::new("fetch", "read").reads("orders").reads("profile"),
        ],
    )
    .unwrap();
    let v = Revision::default();
    let mut endpoints = Endpoints::new();
    endpoints.insert("cheap".into(), Arc::new(OfflineChat));
    r.chat(v, &call("previous"), &endpoints, |_| true)
        .await
        .unwrap();
    let a = r.claim_step(v, "writer").unwrap();
    assert!(matches!(r.claim_step(v, "fetch"), Err(Error::Conflict)));
    assert!(matches!(
        r.reserve(v, &call("conflict")),
        Err(Error::Conflict)
    ));
    assert!(matches!(
        r.chat(v, &call("chat"), &endpoints, |_| panic!(
            "authorization should not run"
        ))
        .await,
        Err(Error::Conflict)
    ));
    r.merge(&a, "orders-v2").unwrap();
    assert!(matches!(
        r.complete(v, "fetch", "from-orders-v1"),
        Err(Error::Conflict)
    ));
    assert!(matches!(
        r.chat(v, &call("race"), &endpoints, |_| {
            r.resource_changed("profile").unwrap();
            true
        })
        .await,
        Err(Error::Conflict)
    ));
    assert!(!r.reservation("race").unwrap().unwrap().dispatched);
    assert!(r
        .chat(v, &call("denied-fresh"), &endpoints, |_| false)
        .await
        .is_err());
    assert!(matches!(
        r.complete(v, "fetch", "old-after-denial"),
        Err(Error::Conflict)
    ));
    r.chat(v, &call("fresh"), &endpoints, |_| true)
        .await
        .unwrap();
    r.complete(v, "fetch", "latest").unwrap();
}

#[test]
fn outstanding_direct_work_fences_new_writers() {
    let r = AdaptiveRun::memory(
        "tenant",
        "run",
        Limits::default(),
        vec![
            Step::new("writer", "write").writes("orders"),
            Step::new("fetch", "read").reads("orders"),
        ],
    )
    .unwrap();
    let v = Revision::default();
    r.reserve(v, &call("direct")).unwrap();
    assert!(r.claim_wave(v, 2).unwrap().is_empty());
    assert!(matches!(r.claim_step(v, "writer"), Err(Error::Conflict)));
    r.settle("direct", Usage::default()).unwrap();
    assert!(r.claim_step(v, "writer").is_ok());
}

#[test]
fn unrelated_append_cannot_reset_failure_fingerprint_but_new_inputs_can() {
    for changed in [false, true] {
        let r = run();
        let v = Revision::default();
        assert_eq!(
            r.replan(v, "fetch", Failure::SafeTransient, "same", None)
                .unwrap(),
            Decision::Retry
        );
        let v = r.extend(v, vec![Step::new("new", "unrelated")]).unwrap();
        if changed {
            r.resource_changed("orders").unwrap();
        }
        assert_eq!(
            r.replan(v, "fetch", Failure::SafeTransient, "same", None)
                .unwrap(),
            if changed {
                Decision::Retry
            } else {
                Decision::Stop
            }
        );
    }
}

#[test]
fn terminal_write_receipts_are_durable_and_never_reopen_cancelled_work() {
    let dir = tempfile::tempdir().unwrap();
    let r = AdaptiveRun::create(
        dir.path(),
        "tenant",
        "r",
        Limits::default(),
        vec![Step::new("a", "send").writes("orders")],
    )
    .unwrap();
    let v = Revision::default();
    let a = r.claim_step(v, "a").unwrap();
    r.cancel().unwrap();
    r.release(&a, true).unwrap();
    r.resolve(v, "a", Some("sent")).unwrap();
    let reopened = AdaptiveRun::open(dir.path(), "tenant", "r").unwrap();
    assert_eq!(
        reopened.terminal_receipts().unwrap()["a"].as_deref(),
        Some("sent")
    );
    reopened.resolve(v, "a", Some("sent")).unwrap();
    assert!(reopened.resolve(v, "a", None).is_err());
    assert!(reopened.resolve(v, "a", Some("different")).is_err());
    assert!(reopened.completed().unwrap().is_empty());
    assert!(matches!(reopened.claim_wave(v, 1), Err(Error::Blocked)));
}

#[test]
fn routing_uses_eligible_baseline_expected_calls_and_remaining_time() {
    let r = AdaptiveRun::memory(
        "tenant",
        "run",
        Limits {
            deadline_ms: Some(chrono::Utc::now().timestamp_millis() as u64 + 60_000),
            ..Limits::default()
        },
        steps(),
    )
    .unwrap();
    let v = Revision::default();
    let mut request = call("sparse");
    request.baseline = Some("known".into());
    request.min_samples = 5;
    let mut known = Model::priced("known", 100, 20, "v1");
    known.samples = 10;
    request.models.push(known);
    let route = r.reserve(v, &request).unwrap();
    assert_eq!(route.model, "known");
    let receipt = r.reservation("sparse").unwrap().unwrap();
    assert_eq!(receipt.included["goal"], "mandatory evidence");
    assert_eq!(receipt.token_margin(), None);
    r.settle(
        "sparse",
        Usage {
            cost: 1,
            tokens: 90,
        },
    )
    .unwrap();
    assert_eq!(
        r.reservation("sparse").unwrap().unwrap().token_margin(),
        Some(10)
    );
    request.id = "calibrated".into();
    request.models[0].samples = 10;
    request.models[0].expected_calls_milli = 3_000;
    assert_eq!(r.reserve(v, &request).unwrap().model, "known");
    request.id = "deadline".into();
    request.models[1].latency_ms = 120_000;
    assert_eq!(r.reserve(v, &request).unwrap().model, "cheap");
}

#[tokio::test]
async fn independent_cancel_unparks_durable_wave_and_releases_allocations() {
    let tmp = tempfile::tempdir().unwrap();
    let run = AdaptiveRun::create(
        tmp.path(),
        "tenant",
        "job",
        Limits {
            tokens: 100,
            ..Default::default()
        },
        vec![Step::new("a", "read").reads("orders")],
    )
    .unwrap();
    let control = AdaptiveRun::open(tmp.path(), "tenant", "job").unwrap();
    let cfg = SubagentConfig::default();
    let wave = run.execute_wave(Revision::default(), 1, 0, &cfg, |_| async {
        control.cancel().unwrap();
        std::future::pending::<Report>().await
    });
    let result = tokio::time::timeout(std::time::Duration::from_secs(2), wave)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(result["a"], BranchResult::Reconcile);
    assert!(control.pending().unwrap().is_empty());
    assert_eq!(control.usage().unwrap(), Usage::default());
    assert!(matches!(control.plan_wave(1), Err(Error::Blocked)));
}

#[tokio::test]
async fn independent_cancel_unparks_sequential_worker_and_preserves_write_hold() {
    let tmp = tempfile::tempdir().unwrap();
    let run = AdaptiveRun::create(
        tmp.path(),
        "tenant",
        "job",
        Limits::default(),
        vec![Step::new("send", "write").writes("orders")],
    )
    .unwrap();
    let control = AdaptiveRun::open(tmp.path(), "tenant", "job").unwrap();
    let pass = run.drive(|_| async {
        control.cancel().unwrap();
        std::future::pending::<Assessment>().await
    });
    let result = tokio::time::timeout(std::time::Duration::from_secs(2), pass)
        .await
        .unwrap();
    assert!(matches!(result, Err(Error::Unconfirmed)));
    assert!(control.pending().unwrap().is_empty());
    control
        .resolve(Revision::default(), "send", Some("receipt"))
        .unwrap();
    assert_eq!(
        control.terminal_receipts().unwrap()["send"].as_deref(),
        Some("receipt")
    );
    assert!(control.completed().unwrap().is_empty());
}

#[tokio::test]
async fn confirmed_mutation_cannot_publish_against_a_replaced_ancestor() {
    for mode in ["direct", "branch", "wave"] {
        let tmp = tempfile::tempdir().unwrap();
        let r = AdaptiveRun::create(
            tmp.path(),
            "t",
            "r",
            Limits::default(),
            vec![
                Step::new("a", "read").reads("x"),
                Step::new("b", "write").after("a").writes("x"),
                Step::new("c", "result").after("b").reads("y"),
            ],
        )
        .unwrap();
        let v = Revision::default();
        let first = r.claim_step(v, "a").unwrap();
        r.merge(&first, "original").unwrap();
        match mode {
            "direct" => r.complete(v, "b", "applied").unwrap(),
            "branch" => {
                let w = r.claim_step(v, "b").unwrap();
                r.merge(&w, "applied").unwrap();
            }
            _ => {
                let result = r
                    .execute_wave(v, 1, 0, &SubagentConfig::default(), |_| async {
                        Report::Artifact {
                            digest: "applied".into(),
                            tokens: 0,
                            tool_calls: 0,
                            isolated: true,
                        }
                    })
                    .await
                    .unwrap();
                assert_eq!(result["b"], BranchResult::Reconcile);
            }
        }
        let r = AdaptiveRun::open(tmp.path(), "t", "r").unwrap();
        assert!(r.completed().unwrap().is_empty());
        assert_eq!(r.pending_receipts().unwrap()["b"], "applied");
        assert_eq!(
            r.plan_wave(2)
                .unwrap()
                .iter()
                .map(|s| s.id.as_str())
                .collect::<Vec<_>>(),
            ["a"]
        );
        assert!(r.claim_step(v, "c").is_err());
        assert!(r.claim_step(v, "b").is_err());
        let second = r.claim_step(v, "a").unwrap();
        r.merge(&second, "different").unwrap();
        assert!(r.claim_step(v, "c").is_err());
        assert!(r.resolve(v, "b", None).is_err());
        assert!(r.resolve(v, "b", Some("another")).is_err());
        r.resolve(v, "b", Some("applied")).unwrap();
        r.claim_step(r.revision().unwrap(), "c").unwrap();
    }
}

#[test]
fn stale_approval_is_rejected_across_reopen_and_unrelated_writes_do_not_invalidate() {
    for resource in ["x", "other"] {
        let tmp = tempfile::tempdir().unwrap();
        let r = AdaptiveRun::create(
            tmp.path(),
            "t",
            "approve",
            Limits::default(),
            vec![
                Step::new("a", "approve").reads("x"),
                Step::new("b", "write").writes(resource),
            ],
        )
        .unwrap();
        let v = Revision::default();
        r.replan(v, "a", Failure::NeedsApproval, "review", None)
            .unwrap();
        r.complete(v, "b", "changed").unwrap();
        let r = AdaptiveRun::open(tmp.path(), "t", "approve").unwrap();
        let result = r.resolve(v, "a", Some("original-approval"));
        assert_eq!(result.is_ok(), resource == "other");
        assert_eq!(
            r.completed().unwrap().contains_key("a"),
            resource == "other"
        );
    }
}

#[test]
fn cancelled_orphan_lease_releases_only_unused_allowance() {
    let tmp = tempfile::tempdir().unwrap();
    let run = AdaptiveRun::create(
        tmp.path(),
        "tenant",
        "run",
        Limits {
            tokens: 500,
            cost: 10,
            ..Default::default()
        },
        vec![Step::new("fetch", "read").reads("orders")],
    )
    .unwrap();
    let v = Revision::default();
    let branch = run.claim_allocated_wave(v, 1, Some(500)).unwrap().remove(0);
    let mut request = call("inflight");
    request.branch = Some(branch);
    let route = run.reserve(v, &request).unwrap();
    assert_eq!(run.usage().unwrap().tokens, 500);
    let control = AdaptiveRun::open(tmp.path(), "tenant", "run").unwrap();
    control.cancel().unwrap();
    assert_eq!(run.usage().unwrap(), route.held);
    assert_eq!(run.pending().unwrap().len(), 1);
    run.settle(
        "inflight",
        Usage {
            tokens: 30,
            cost: 1,
        },
    )
    .unwrap();
    assert_eq!(control.usage().unwrap().tokens, 30);
}

#[tokio::test]
async fn revised_sequential_pass_releases_reads_but_fences_unconfirmed_writes() {
    for write in [false, true] {
        let tmp = tempfile::tempdir().unwrap();
        let step = Step::new("fetch", "inspect").reads("orders");
        let step = if write { step.writes("receipt") } else { step };
        let r = AdaptiveRun::create(tmp.path(), "tenant", "run", Limits::default(), vec![step])
            .unwrap();
        let control = AdaptiveRun::open(tmp.path(), "tenant", "run").unwrap();
        let pass = r.drive(|_| async {
            control.revise(Revision::default(), &["fetch"]).unwrap();
            std::future::pending::<Assessment>().await
        });
        let result = tokio::time::timeout(std::time::Duration::from_secs(3), pass)
            .await
            .unwrap();
        assert!(control.pending().unwrap().is_empty());
        let revision = control.revision().unwrap();
        if write {
            assert!(matches!(result, Err(Error::Unconfirmed)));
            assert!(control.plan_wave(1).unwrap().is_empty());
            control
                .resolve(revision, "fetch", Some("confirmed"))
                .unwrap();
        } else {
            assert!(matches!(result, Err(Error::Conflict)));
            control.claim_step(revision, "fetch").unwrap();
        }
    }
}

#[tokio::test]
async fn revised_pending_chat_retains_its_provider_reservation() {
    let r = run();
    let mut endpoints = Endpoints::new();
    endpoints.insert("cheap".into(), Arc::new(OfflineChat));
    let mut request = call("slow");
    request.models[0].window = 120;
    request
        .items
        .push(ContextItem::required("tenant", "extra", "wait", 10));
    let v = Revision::default();
    let chat = r.chat(v, &request, &endpoints, |_| true);
    tokio::pin!(chat);
    assert!(futures_util::poll!(&mut chat).is_pending());
    let revised = r.revise(v, &["fetch"]).unwrap();
    let result = tokio::time::timeout(std::time::Duration::from_secs(2), chat)
        .await
        .unwrap();
    assert!(matches!(result, Err(Error::Unconfirmed)));
    let receipt = r.reservation("slow").unwrap().unwrap();
    assert!(receipt.dispatched && receipt.actual.is_none());
    assert!(matches!(
        r.chat(revised, &call("retry"), &endpoints, |_| true).await,
        Err(Error::Unconfirmed)
    ));
}

#[tokio::test]
async fn adaptive_deadline_stops_unresponsive_sequential_work() {
    let r = run();
    let pass = r.drive(|_| async {
        // Force the clock boundary after dispatch instead of sleeping in the test.
        r.edit(|state| {
            state.limits.deadline_ms = Some(1);
            Ok(())
        })
        .unwrap();
        std::future::pending::<Assessment>().await
    });
    let result = tokio::time::timeout(std::time::Duration::from_secs(2), pass)
        .await
        .unwrap();
    assert!(matches!(result, Err(Error::Unconfirmed)));
    assert!(r.pending().unwrap().is_empty());
}

#[tokio::test]
async fn revised_parallel_wave_stops_stale_workers_and_keeps_writes_pending_review() {
    let dir = tempfile::tempdir().unwrap();
    let run = AdaptiveRun::create(
        dir.path(),
        "tenant",
        "run",
        Limits::default(),
        vec![
            Step::new("read", "read").reads("a"),
            Step::new("write", "write").writes("b"),
        ],
    )
    .unwrap();
    let control = AdaptiveRun::open(dir.path(), "tenant", "run").unwrap();
    let started = std::sync::Arc::new(tokio::sync::Semaphore::new(0));
    let old = Revision::default();
    let cfg = SubagentConfig::default();
    let wave = run.execute_wave(old, 2, 0, &cfg, |_| async {
        started.add_permits(1);
        std::future::pending::<Report>().await
    });
    let revise = async {
        let permits = started.acquire_many(2).await.unwrap();
        permits.forget();
        let stale = control.pending().unwrap();
        let revised = control.revise(old, &["read", "write"]).unwrap();
        assert!(matches!(
            control.merge(&stale[0], "late"),
            Err(Error::Conflict)
        ));
        revised
    };
    let (results, revised) = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        tokio::join!(wave, revise)
    })
    .await
    .unwrap();
    let results = results.unwrap();
    assert_eq!(results["read"], BranchResult::Rejected);
    assert_eq!(results["write"], BranchResult::Reconcile);
    assert!(control.completed().unwrap().is_empty());
    assert!(control.pending().unwrap().is_empty());
    let branch = control.claim_wave(revised, 2).unwrap().pop().unwrap();
    assert_eq!(branch.step.id, "read");
    control.merge(&branch, "new goal").unwrap();
    assert!(control.plan_wave(2).unwrap().is_empty());
    assert_eq!(control.completed().unwrap()["read"], "new goal");
}
