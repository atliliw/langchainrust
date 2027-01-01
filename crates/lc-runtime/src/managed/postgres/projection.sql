CREATE TABLE IF NOT EXISTS lc_managed_pending_turns (
    namespace TEXT NOT NULL,
    family TEXT NOT NULL,
    run_id TEXT NOT NULL,
    target TEXT NOT NULL,
    completed_at BIGINT NOT NULL,
    request TEXT NOT NULL,
    PRIMARY KEY (namespace, family, run_id),
    FOREIGN KEY (namespace, family, run_id) REFERENCES lc_managed_runs ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS lc_managed_pending_turns_delivery ON lc_managed_pending_turns
    (namespace, family, target, completed_at, run_id);
