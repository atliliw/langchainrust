//! Identical user commands and recovery expectations for the native stores.
use lc_runtime::managed::{Action, Command, ManagedTask, Next, RecoveryAction, Step, View};

pub struct Revision;

#[async_trait::async_trait]
impl ManagedTask for Revision {
    async fn step(&self, step: Step) -> Result<Next, String> {
        assert_eq!(step.instructions, ["C"]);
        Ok(Next::Done("accepted C".into()))
    }
}

pub fn controls() -> Vec<Command> {
    [
        ("hold", Action::Pause),
        ("a", Action::Append { text: "A".into() }),
        ("b", Action::Append { text: "B".into() }),
        ("c", Action::Revise { text: "C".into() }),
        ("resume", Action::Continue),
    ]
    .into_iter()
    .enumerate()
    .map(|(i, (id, action))| Command {
        id: id.into(),
        expected: i as u64,
        action,
    })
    .collect()
}

pub fn check(view: &View, replay: &[String]) {
    let expected = ["applied", "superseded", "superseded", "observed", "applied"];
    assert_eq!(replay, expected);
    let statuses: Vec<_> = view
        .receipts
        .iter()
        .rev()
        .map(|r| r.status.as_str())
        .collect();
    assert_eq!(statuses, expected);
    assert_eq!((view.applied, view.version), (5, 5));
    assert_eq!(view.recovery_action(), RecoveryAction::Terminal);
}
