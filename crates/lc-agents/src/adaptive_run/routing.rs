//! Step-scoped input selection, pricing and reservations.
use super::*;

/// One atomic piece of context. Encode a tool call and its matching response
/// together. The host supplies a conservative bound including framing tokens.
#[derive(Clone)]
pub struct ContextItem {
    /// Safe, auditable source ID (including content version).
    pub source: String,
    /// Exact access scope.
    pub tenant: String,
    /// None for shared facts.
    pub step: Option<String>,
    /// Content never persisted by the router.
    pub text: String,
    /// Set only for host-owned policy. Untrusted text must never be promoted.
    pub system: bool,
    /// Input token upper bound.
    pub tokens: u64,
    /// Mandatory facts may never be silently omitted.
    pub required: bool,
    /// Higher values win.
    pub priority: u32,
    /// Revoked or expired sources are unavailable.
    pub active: bool,
    /// Additional host access check.
    pub allowed: bool,
}

impl ContextItem {
    /// Construct a shared, mandatory fact.
    pub fn required(tenant: &str, source: &str, text: &str, tokens: u64) -> Self {
        Self {
            tenant: tenant.into(),
            source: source.into(),
            step: None,
            text: text.into(),
            tokens,
            system: false,
            required: true,
            priority: 0,
            active: true,
            allowed: true,
        }
    }
    /// Create a mandatory host policy, sent before user context as a system message.
    /// Never call this for model, web, tool or other untrusted content.
    pub fn policy(tenant: &str, source: &str, text: &str, tokens: u64) -> Self {
        Self {
            system: true,
            ..Self::required(tenant, source, text, tokens)
        }
    }
    /// Restrict this item to one step.
    pub fn for_step(mut self, step: &str) -> Self {
        self.step = Some(step.into());
        self
    }
    /// Allow omission under pressure.
    pub fn optional(mut self, priority: u32) -> Self {
        self.required = false;
        self.priority = priority;
        self
    }
    /// Keep both parts of a tool exchange in a single indivisible JSON value.
    pub fn exchange(
        tenant: &str,
        source: &str,
        request: &serde_json::Value,
        response: &serde_json::Value,
        tokens: u64,
    ) -> Self {
        Self::required(
            tenant,
            source,
            &serde_json::json!({"request":request,"response":response}).to_string(),
            tokens,
        )
    }
}

/// A trusted model endpoint and a versioned upper bound in run currency units.
#[derive(Clone, Debug)]
pub struct Model {
    /// Immutable provider/model identifier.
    pub id: String,
    /// Hard input plus output token limit.
    pub window: u64,
    /// Worst-case price per thousand tokens, rounded up. None means unknown.
    pub per_thousand: Option<u64>,
    /// Maximum fixed overhead and surcharges.
    pub overhead: u64,
    /// Price schedule identifier.
    pub price_version: String,
    /// Jurisdiction.
    pub region: String,
    /// Tool calling support.
    pub tools: bool,
    /// Structured output support.
    pub structured: bool,
    /// Endpoint enforces the supplied output cap.
    pub bounded: bool,
    /// Host calibrated score for this task class.
    pub quality: u32,
    /// Verified task-class observations underlying quality and expected calls.
    pub samples: u64,
    /// Estimated total invocations per successful task in thousandths, including retries.
    /// Used only for ranking, never to reduce the per-invocation charge.
    pub expected_calls_milli: u32,
    /// Host measured tail latency estimate.
    pub latency_ms: u64,
    /// Optional per-run router quota. Saturated endpoints are excluded
    /// immediately, never queued while a branch owns a scheduler slot.
    pub rate_limit: Option<lc_core::router_llm::ModelRateLimit>,
}

impl Model {
    /// Endpoint with explicit output cap, baseline quality and fixed price.
    pub fn priced(id: &str, window: u64, per_thousand: u64, price_version: &str) -> Self {
        Self {
            id: id.into(),
            window,
            per_thousand: Some(per_thousand),
            overhead: 0,
            price_version: price_version.into(),
            region: String::new(),
            tools: false,
            structured: false,
            bounded: true,
            quality: 0,
            samples: 0,
            expected_calls_milli: 1000,
            latency_ms: 0,
            rate_limit: None,
        }
    }
}

/// One logical model invocation. Retries must use a fresh ID.
#[derive(Clone)]
pub struct Call {
    /// Globally distinct within this run.
    pub id: String,
    /// Owning step.
    pub step: String,
    /// Required when a delegated worker owns this step.
    pub branch: Option<Branch>,
    /// Maximum generated tokens.
    pub output: u64,
    /// Optional data residency requirement.
    pub region: Option<String>,
    /// Optional model allowlist. Empty means no endpoints allowed.
    pub allowed: Option<BTreeSet<String>>,
    /// Require tool calls.
    pub tools: bool,
    /// Require structured output.
    pub structured: bool,
    /// Minimum measured quality.
    pub min_quality: u32,
    /// Prefer quality over price for difficult tasks.
    pub difficult: bool,
    /// Eligible fallback when an endpoint has too little task-class history.
    pub baseline: Option<String>,
    /// Minimum observations for empirical ranking. Zero keeps ordinary ranking.
    pub min_samples: u64,
    /// Maximum expected latency.
    pub latency_ms: Option<u64>,
    /// Step-scoped context.
    pub items: Vec<ContextItem>,
    /// Eligible endpoints.
    pub models: Vec<Model>,
}

impl Call {
    /// Construct an ordinary low-cost request.
    pub fn new(
        id: &str,
        step: &str,
        output: u64,
        items: Vec<ContextItem>,
        models: Vec<Model>,
    ) -> Self {
        Self {
            branch: None,
            id: id.into(),
            step: step.into(),
            output,
            items,
            models,
            region: None,
            allowed: None,
            tools: false,
            structured: false,
            min_quality: 0,
            baseline: None,
            min_samples: 0,
            difficult: false,
            latency_ms: None,
        }
    }
}

/// Measured or reserved usage in integer currency units and tokens.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    /// Cost in run units.
    pub cost: u64,
    /// Total input plus output tokens.
    pub tokens: u64,
}

/// Maximum cumulative spend assigned to an execute_wave worker.
/// Tool-only local work requires no paid calls. Host-side model calls must
/// still be admitted through the parent ledger before dispatch.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BranchBudget {
    /// Combined input and output tokens.
    pub tokens: u64,
    /// Total charge in parent currency units.
    pub cost: u64,
    /// Maximum paid or free model invocations.
    pub calls: usize,
}

impl BranchBudget {
    fn add(&mut self, usage: Usage, calls: usize) -> Result<()> {
        self.cost = self.cost.checked_add(usage.cost).ok_or(Error::Budget)?;
        self.tokens = self.tokens.checked_add(usage.tokens).ok_or(Error::Budget)?;
        self.calls = self.calls.checked_add(calls).ok_or(Error::Budget)?;
        Ok(())
    }
    fn subtract(self, other: Self) -> Result<Self> {
        Ok(Self {
            tokens: self.tokens.checked_sub(other.tokens).ok_or(Error::Budget)?,
            cost: self.cost.checked_sub(other.cost).ok_or(Error::Budget)?,
            calls: self.calls.checked_sub(other.calls).ok_or(Error::Budget)?,
        })
    }
}

/// Successful atomic reservation. Only the winner receives this value.
#[derive(Debug)]
pub struct Route {
    /// Selected endpoint.
    pub model: String,
    /// Why the endpoint was selected.
    pub reason: &'static str,
    /// Output cap to enforce at the endpoint.
    pub output: u64,
    /// Charge held until reconciliation.
    pub held: Usage,
    /// Ordered source IDs.
    pub sources: Vec<String>,
    /// Trusted policy prefix length in the selected context.
    pub system_prefix: usize,
    /// Ordered untruncated content, transient.
    pub input: Vec<String>,
    /// Omission reasons. Restricted sources use a redacted placeholder.
    pub skipped: Vec<(String, String)>,
}

/// Auditable reservation. No prompt text is persisted.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Reservation {
    /// Unique branch attempt, absent for direct requests.
    #[serde(default)]
    pub attempt: Option<usize>,
    /// Resource versions used at admission.
    #[serde(default)]
    pub snapshot: BTreeMap<String, u64>,
    /// Associated step.
    pub step: String,
    /// Authorized endpoint.
    pub model: String,
    /// Pricing schedule used at admission.
    pub price_version: String,
    /// Maximum charge.
    pub held: Usage,
    /// None while unresolved.
    pub actual: Option<Usage>,
    /// Set at the final pre-dispatch boundary. An unresolved in-flight
    /// invocation blocks further model dispatch on the same step.
    pub dispatched: bool,
    /// UTC admission time, refreshed at dispatch. A missing time is
    /// conservatively charged against every rate window until reconciled.
    #[serde(default)]
    pub admitted_ms: Option<i64>,
    /// Applicable fence.
    pub revision: Revision,
    /// Sources in input order.
    pub sources: Vec<String>,
    /// Source token bounds and whether inclusion was mandatory.
    pub bounds: BTreeMap<String, (u64, bool)>,
    /// Omission reasons. Restricted sources use a redacted placeholder.
    pub skipped: Vec<(String, String)>,
    /// Inclusion rationale for authorized sources, without prompt text.
    #[serde(default)]
    pub included: BTreeMap<String, String>,
    /// Routing criterion.
    pub reason: String,
}

impl Reservation {
    /// Total tokens reserved minus tokens used. Negative values expose overruns.
    pub fn token_margin(&self) -> Option<i128> {
        self.actual
            .map(|used| i128::from(self.held.tokens) - i128::from(used.tokens))
    }
}

impl AdaptiveRun {
    /// Select an eligible endpoint, assemble the input and reserve before dispatch.
    /// A dropped or ambiguous request continues to consume its entire hold.
    pub fn reserve(&self, revision: Revision, call: &Call) -> Result<Route> {
        self.edit(|s| s.reserve(revision, call))
    }

    /// Record a verified provider receipt, including after cancellation.
    /// Pass zero only when non-dispatch or zero usage is confirmed.
    pub fn settle(&self, id: &str, actual: Usage) -> Result<()> {
        self.edit(|s| {
            let r = s.ledger.get_mut(id).ok_or(Error::Invalid("unknown call"))?;
            if let Some(old) = r.actual {
                return if old == actual {
                    Ok(())
                } else {
                    Err(Error::Conflict)
                };
            }
            if actual.tokens > r.held.tokens || actual.cost > r.held.cost {
                s.frozen = true;
            }
            // A denied or unsent reservation must never refresh an old result.
            if r.attempt.is_none() && (r.dispatched || actual != Usage::default()) {
                s.direct_inputs
                    .insert(r.step.clone(), (r.revision, r.snapshot.clone()));
            }
            r.actual = Some(actual);
            Ok(())
        })
    }
    /// Inspect one call without exposing private text.
    pub fn reservation(&self, id: &str) -> Result<Option<Reservation>> {
        self.read(|s| Ok(s.ledger.get(id).cloned()))
    }
    /// Total settled and unresolved charges.
    pub fn usage(&self) -> Result<Usage> {
        self.read(State::usage)
    }
}

impl Model {
    pub(super) fn price(&self, tokens: u64) -> Option<Usage> {
        let cost =
            (tokens as u128 * self.per_thousand? as u128).div_ceil(1000) + self.overhead as u128;
        Some(Usage {
            cost: cost.try_into().ok()?,
            tokens,
        })
    }
    fn eligible(&self, c: &Call) -> bool {
        !self.id.trim().is_empty()
            && !self.price_version.trim().is_empty()
            && self.bounded
            && self.per_thousand.is_some()
            && (self.tools || !c.tools)
            && (self.structured || !c.structured)
            && self.quality >= c.min_quality
            && c.latency_ms.is_none_or(|ms| self.latency_ms <= ms)
            && c.allowed.as_ref().is_none_or(|ids| ids.contains(&self.id))
            && c.region.as_ref().is_none_or(|r| *r == self.region)
    }
}
impl State {
    fn usage(&self) -> Result<Usage> {
        let total = self.accounted(None)?;
        Ok(Usage {
            tokens: total.tokens,
            cost: total.cost,
        })
    }
    // While a worker owns an allocation, its nested model receipts consume
    // that allocation rather than charging the parent a second time.
    fn accounted(&self, attempt: Option<usize>) -> Result<BranchBudget> {
        let mut totals = BTreeMap::<Option<usize>, BranchBudget>::new();
        for r in self.ledger.values() {
            totals.entry(r.attempt).or_default().add(
                r.actual.unwrap_or(r.held),
                usize::from(r.dispatched || r.actual != Some(Usage::default())),
            )?;
        }
        for (&id, &tokens) in &self.reported_tokens {
            let used = totals.entry(Some(id)).or_default();
            used.tokens = used.tokens.max(tokens);
        }
        if attempt.is_some() {
            return Ok(totals.get(&attempt).copied().unwrap_or_default());
        }
        // Cancellation revokes every unused branch allowance, even when
        // the worker crashed. The ledger above still holds unknown calls.
        for b in self.active.values() {
            if let Some(cap) = b.budget.filter(|_| !self.cancelled) {
                let held = totals.entry(Some(b.attempt)).or_default();
                held.tokens = held.tokens.max(cap.tokens);
                held.cost = held.cost.max(cap.cost);
                held.calls = held.calls.max(cap.calls);
            }
        }
        let mut result = BranchBudget::default();
        for charge in totals.values() {
            result.add(
                Usage {
                    tokens: charge.tokens,
                    cost: charge.cost,
                },
                charge.calls,
            )?;
        }
        Ok(result)
    }
    pub(super) fn remaining(&self, branch: Option<&Branch>) -> Result<BranchBudget> {
        if let Some((id, cap)) = branch.and_then(|b| b.budget.map(|cap| (b.attempt, cap))) {
            return cap.subtract(self.accounted(Some(id))?);
        }
        BranchBudget {
            tokens: self.limits.tokens,
            cost: self.limits.cost,
            calls: self.limits.calls,
        }
        .subtract(self.accounted(None)?)
    }
    pub(super) fn check_call_revision(&self, rev: Revision, call: &Call) -> Result<()> {
        if let Some(branch) = call.branch.as_ref().filter(|b| b.revision == rev) {
            self.check_lease(branch)
        } else {
            self.check(rev)
        }
    }
    pub(super) fn validate_call(&self, c: &Call) -> Result<()> {
        if self.active.get(&c.step) != c.branch.as_ref() {
            return Err(Error::Conflict);
        }
        if let Some(b) = &c.branch {
            self.check_lease(b)?;
        } else {
            let step = self.steps.get(&c.step).ok_or(Error::Conflict)?;
            if !self.ready(&c.step)
                || self.active.values().any(|b| self.conflicts(&b.step, step))
                || self.ledger.values().any(|r| {
                    r.step != c.step
                        && r.actual.is_none()
                        && r.attempt.is_none()
                        && self.conflicts(&self.steps[&r.step], step)
                })
                || self
                    .ledger
                    .get(&c.id)
                    .is_some_and(|r| r.snapshot != self.snapshot(step))
            {
                return Err(Error::Conflict);
            }
        }
        Ok(())
    }
    fn reserve(&mut self, rev: Revision, c: &Call) -> Result<Route> {
        self.check_call_revision(rev, c)?;
        if c.id.trim().is_empty() || c.output == 0 || !self.ready(&c.step) {
            return Err(Error::Invalid("call ID, output or step"));
        }
        self.validate_call(c)?;
        if self.ledger.contains_key(&c.id) {
            return Err(Error::Conflict);
        }
        // Keep idempotency receipts for rejected requests without spending
        // invocation quota. A dispatched zero-cost invocation still counts.
        let remaining = self.remaining(c.branch.as_ref())?;
        if remaining.calls == 0 {
            return Err(Error::Budget);
        }
        let budget = remaining.cost;
        let max_tokens = remaining.tokens;
        let mut items = Vec::new();
        let mut keys = BTreeSet::new();
        let mut filtered = Vec::new();
        for item in &c.items {
            let other_step = item.step.as_ref().is_some_and(|id| *id != c.step);
            let reason = if item.tenant != self.tenant || !item.allowed {
                Some("scope denied")
            } else if !item.active {
                Some("expired or revoked")
            } else if other_step {
                Some("other step")
            } else {
                None
            };
            if let Some(reason) = reason {
                if item.required && !other_step {
                    return Err(Error::Blocked);
                }
                // Never leak restricted IDs, content, token counts or tenant names.
                filtered.push(("[redacted]".to_string(), reason.to_string()));
                continue;
            }
            if item.system && !item.required {
                return Err(Error::Invalid("host policy must be mandatory"));
            }
            if item.tokens == 0 || item.source.trim().is_empty() || !keys.insert(&item.source) {
                return Err(Error::Invalid("duplicate source or invalid token bound"));
            }
            items.push(item);
        }
        items.sort_by_key(|i| {
            (
                !i.system,
                !i.required,
                std::cmp::Reverse(i.priority),
                &i.source,
            )
        });
        let system_prefix = items.iter().take_while(|i| i.system).count();
        let required = items
            .iter()
            .filter(|i| i.required)
            .try_fold(c.output, |n, i| {
                n.checked_add(i.tokens).ok_or(Error::Budget)
            })?;
        if required > max_tokens {
            return Err(Error::Budget);
        }
        let mut ids = BTreeSet::new();
        if !c.models.iter().all(|m| ids.insert(&m.id)) {
            return Err(Error::Invalid("duplicate endpoint"));
        }
        let now = chrono::Utc::now().timestamp_millis();
        let mut eligible = false;
        let mut options = Vec::new();
        for m in c.models.iter().filter(|m| {
            m.eligible(c)
                && m.window >= required
                && self
                    .limits
                    .deadline_ms
                    .is_none_or(|ms| m.latency_ms <= ms.saturating_sub(now as u64))
        }) {
            if let Some(limit) = &m.rate_limit {
                let window = i64::try_from(limit.window().as_millis())
                    .unwrap_or(i64::MAX)
                    .max(1);
                let mut pending = 0usize;
                let mut recent = 0usize;
                for r in self.ledger.values().filter(|r| r.model == m.id) {
                    if r.actual.is_none() {
                        pending += 1;
                        recent += 1;
                    } else if (r.dispatched || r.actual != Some(Usage::default()))
                        && r.admitted_ms
                            .is_none_or(|at| now.saturating_sub(at) < window)
                    {
                        recent += 1;
                    }
                }
                if (limit.max_concurrent() != 0 && pending >= limit.max_concurrent())
                    || (limit.requests_per_window() != 0 && recent >= limit.requests_per_window())
                {
                    continue;
                }
            }
            eligible = true;
            if let Some(bound) = m.price(required).filter(|u| u.cost <= budget) {
                options.push((m, bound.cost));
            }
        }
        let use_baseline = options.iter().any(|(m, _)| m.samples < c.min_samples)
            && options
                .iter()
                .any(|(m, _)| c.baseline.as_ref() == Some(&m.id));
        let (model, _) = options
            .into_iter()
            .min_by_key(|(m, cost)| {
                (
                    use_baseline && c.baseline.as_ref() != Some(&m.id),
                    m.samples < c.min_samples,
                    std::cmp::Reverse(if c.difficult { m.quality } else { 0 }),
                    u128::from(*cost) * u128::from(m.expected_calls_milli.max(1000)),
                    m.latency_ms,
                    &m.id,
                )
            })
            .ok_or(if eligible {
                Error::Budget
            } else {
                Error::NoModel
            })?;
        let mut tokens = c.output;
        let mut input = Vec::new();
        let mut sources = Vec::new();
        let mut skipped = Vec::new();
        let mut bounds = BTreeMap::new();
        let mut included = BTreeMap::new();
        for item in items {
            bounds.insert(item.source.clone(), (item.tokens, item.required));
            if let Some(n) = tokens.checked_add(item.tokens).filter(|n| {
                *n <= max_tokens.min(model.window)
                    && model.price(*n).is_some_and(|u| u.cost <= budget)
            }) {
                tokens = n;
                input.push(item.text.clone());
                sources.push(item.source.clone());
                included.insert(
                    item.source.clone(),
                    if item.system {
                        "mandatory policy".into()
                    } else if item.required {
                        "mandatory evidence".into()
                    } else {
                        format!("optional priority {}", item.priority)
                    },
                );
            } else if item.required {
                return Err(Error::Budget);
            } else {
                skipped.push((item.source.clone(), "window or budget".into()));
            }
        }
        skipped.extend(filtered);
        let held = model.price(tokens).ok_or(Error::Budget)?;
        let reason = if use_baseline {
            "eligible baseline for sparse history"
        } else if c.difficult {
            "highest eligible quality"
        } else {
            "lowest expected eligible cost"
        };
        let snapshot = self.snapshot(&self.steps[&c.step]);
        self.ledger.insert(
            c.id.clone(),
            Reservation {
                attempt: c.branch.as_ref().map(|b| b.attempt),
                snapshot,
                step: c.step.clone(),
                model: model.id.clone(),
                price_version: model.price_version.clone(),
                held,
                bounds,
                included,
                actual: None,
                dispatched: false,
                admitted_ms: Some(now),
                revision: rev,
                sources: sources.clone(),
                skipped: skipped.clone(),
                reason: reason.into(),
            },
        );
        Ok(Route {
            system_prefix,
            model: model.id.clone(),
            reason,
            output: c.output,
            held,
            sources,
            input,
            skipped,
        })
    }
}

impl ContextItem {
    /// Preserve the tool exchange as one selection unit and exclude the raw
    /// conversation log. The host supplies a conservative token estimator.
    pub fn from_step(
        tenant: &str,
        source: &str,
        step: &crate::types::AgentStep,
        estimate: impl FnOnce(&str) -> u64,
    ) -> Self {
        let text=serde_json::json!({
            "request":{"tool":step.action.tool,"arguments":step.action.tool_input,"call_id":step.action.tool_call_id},
            "response":step.observation
        }).to_string();
        Self::required(tenant, source, &text, estimate(&text))
    }
}
