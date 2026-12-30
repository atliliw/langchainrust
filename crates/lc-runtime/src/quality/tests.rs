use super::*;

#[test]
fn t12_recovery_pins_sources_bounds_text_and_checks_artifacts() {
    let bytes = b"confirmed invoice";
    let mut saved = HandoffRecord {
        run_id: "r".into(),
        version: 7,
        schema_version: 1,
        created_at_ms: 10,
        source_last_seq: Some(4),
        source_event_count: 4,
        goal: Some("obsolete".into()),
        constraints: vec!["obsolete".into()],
        completed: vec!["x".repeat(3000), "success claimed by tool".into()],
        pending: vec!["check token".into()],
        open_questions: vec!["which order?".into()],
        artifacts: vec![ArtifactRef {
            id: "a".into(),
            path: "secret".into(),
            sha256: Some(format!("{:x}", Sha256::digest(bytes))),
            description: None,
        }],
    };
    let mut req = RecoveryInput {
        run_id: "r",
        handoff_version: 7,
        journal_seq: 4,
        revision: 6,
        goal: "check all",
        constraints: &["read only".into()],
        unresolved: &["payment".into()],
        required: &["a".into()],
        max_bytes: 600,
    };
    let restore = |req: &RecoveryInput, saved: &HandoffRecord| {
        req.rebuild(
            saved,
            |_| Some(bytes.to_vec()),
            |s| s.replace("token", "***"),
        )
    };
    let first = restore(&req, &saved).unwrap();
    let restored = serde_json::from_str(&serde_json::to_string(&saved).unwrap()).unwrap();
    assert_eq!(first, restore(&req, &restored).unwrap());
    assert!(first.context.len() <= 600);
    assert!(first.context.contains("read only") && first.context.contains("confirmed invoice"));
    assert!(
        !first.context.contains("obsolete")
            && !first.context.contains("secret")
            && !first.context.contains("token")
    );
    assert_eq!(first.omitted, vec!["history/0"]);
    assert_eq!(
        req.rebuild(&saved, |_| None, |s| s.to_owned()).unwrap_err(),
        RecoveryError::Missing("a".into())
    );
    req.max_bytes = 10;
    assert!(matches!(
        restore(&req, &saved),
        Err(RecoveryError::Budget(_))
    ));
    saved.artifacts[0].sha256 = None;
    assert!(matches!(
        restore(&req, &saved),
        Err(RecoveryError::Missing(_))
    ));
    saved.version += 1;
    assert!(matches!(restore(&req, &saved), Err(RecoveryError::Stale)));
}

fn rule(id: &str) -> Criterion {
    Criterion {
        id: id.into(),
        resource: "release".into(),
        source: "registry".into(),
        verifier: "v1".into(),
        required: true,
        ttl_ms: 50,
    }
}
fn observation(c: &Criterion, revision: u64, at_ms: u64) -> Observation {
    Observation {
        criterion: c.clone(),
        revision,
        at_ms,
        check: EvidenceCheck::passed(&c.id, &c.verifier, &c.resource).with_evidence("ledger/1"),
    }
}

#[test]
fn t13_milestones_reuse_only_matching_observations() {
    let (index, install) = (rule("25-visible"), rule("install"));
    let mut window =
        EvidenceWindow::new("r", 1, 110, vec![index.clone(), install.clone()]).unwrap();
    assert!(window
        .record("another", observation(&index, 1, 10), 10)
        .is_err());
    window.record("r", observation(&index, 1, 10), 10).unwrap();
    let now = window.assess(1, 10, ExecutionState::Confirmed).unwrap();
    assert_eq!(now.milestones, vec!["25-visible"]);
    assert_eq!(now.refresh, vec!["install"]);
    assert_eq!(now.report.conclusion, EvidenceConclusion::Unverifiable);
    let mut failed = observation(&install, 1, 11);
    failed.check.status = CheckStatus::Failed;
    window.record("r", failed, 11).unwrap();
    assert_eq!(
        window
            .assess(1, 11, ExecutionState::Confirmed)
            .unwrap()
            .report
            .conclusion,
        EvidenceConclusion::Failed
    );
    let updated = Criterion {
        verifier: "v2".into(),
        ..install
    };
    window.revise(2, 110, vec![index, updated.clone()]).unwrap();
    assert!(window.assess(1, 13, ExecutionState::Confirmed).is_err());
    assert!(window
        .record("r", observation(&updated, 1, 12), 12)
        .is_err());
    window
        .record("r", observation(&updated, 2, 12), 12)
        .unwrap();
    for (at, state, expected) in [
        (
            13,
            ExecutionState::Unknown,
            EvidenceConclusion::Unverifiable,
        ),
        (59, ExecutionState::Confirmed, EvidenceConclusion::Verified),
        (
            60,
            ExecutionState::Confirmed,
            EvidenceConclusion::Unverifiable,
        ),
    ] {
        assert_eq!(
            window.assess(2, at, state).unwrap().report.conclusion,
            expected
        );
    }
    let end = window.assess(2, 110, ExecutionState::Confirmed).unwrap();
    assert!(end.expired && end.refresh.is_empty());
}

#[test]
fn t16_replay_waits_with_clock_skew_and_independent_ledger() {
    use WaitEvent::*;
    let mut row = WaitTimeline {
        key: ("r".into(), "s".into(), "w".into(), 1),
        events: vec![
            (0, None, Waiting),
            (1, None, Poll),
            (2, Some(9999), Notification),
            (3, None, DuplicateNotification),
            (8, None, Pause),
            (10, None, Ready),
            (15, None, Resume),
            (22, None, Claim),
            (23, None, Model(4)),
            (24, None, Advance),
        ],
    };
    let m = row.measure(1, 1, Some(4)).unwrap();
    assert_eq!(
        (m.external_ms, m.pause_ms, m.queue_ms, m.dispatch_ms),
        (10, 5, 7, 2)
    );
    assert_eq!(
        (m.polls, m.duplicate_notifications, m.idle_calls),
        (1, 1, 0)
    );
    assert!(m.blockers.is_empty());
    assert_eq!(queue_latency(&[m]), Some((1, 7, 7)));
    row.events.extend([(25, None, Cancel), (26, None, Advance)]);
    let m = row.measure(1, 2, Some(3)).unwrap();
    assert_eq!(
        (
            m.duplicate_operations,
            m.duplicate_advances,
            m.blockers.len()
        ),
        (1, 1, 4)
    );
    row.events.truncate(5);
    assert!(row.measure(0, 0, None).is_err());
}

#[test]
fn timeline_preserves_version_and_prometheus_has_no_run_labels() {
    use WaitEvent::*;
    let row = WaitTimeline {
        key: ("private".into(), "step1".into(), "wait1".into(), 1),
        events: vec![
            (0, None, Waiting),
            (1, None, Poll),
            (2, None, Ready),
            (4, None, Claim),
            (7, None, Advance),
        ],
    };
    let mut trace = crate::trace::build_trace("private", &[], &Default::default());
    let version = trace.version;
    row.append_to(&mut trace).unwrap();
    assert!(trace.render_text().contains("step=step1"));
    assert_eq!(trace.version, version);
    trace.run_id = "elsewhere".into();
    assert!(row.append_to(&mut trace).is_err());
    let metrics = crate::metrics::Metrics::default();
    metrics.record_wait(&row.measure(0, 0, None).unwrap());
    let text = metrics.render(1);
    assert!(text.contains("lc_wait_queue_milliseconds_total 2"));
    assert!(!text.contains("private"));
}

#[test]
fn corrupt_saved_observation_must_be_reverified() {
    let c = rule("index");
    let mut window = EvidenceWindow::new("r", 1, 100, vec![c.clone()]).unwrap();
    window.record("r", observation(&c, 1, 1), 1).unwrap();
    let mut json = serde_json::to_value(&window).unwrap();
    json["latest"]["index"]["check"]["target_version"] = "wrong".into();
    let loaded: EvidenceWindow = serde_json::from_value(json).unwrap();
    let result = loaded.assess(1, 5, ExecutionState::Confirmed).unwrap();
    assert_eq!(result.report.conclusion, EvidenceConclusion::Unverifiable);
    assert_eq!(result.refresh, ["index"]);
}
