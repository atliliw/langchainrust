CREATE TABLE IF NOT EXISTS lc_managed_namespaces (
    namespace TEXT NOT NULL,
    family TEXT NOT NULL,
    capacity INTEGER NOT NULL CHECK (capacity > 0),
    PRIMARY KEY (namespace, family)
);
CREATE TABLE IF NOT EXISTS lc_managed_definitions (
    namespace TEXT NOT NULL,
    family TEXT NOT NULL,
    version TEXT NOT NULL,
    contract TEXT NOT NULL,
    PRIMARY KEY (namespace, family, version),
    FOREIGN KEY (namespace, family) REFERENCES lc_managed_namespaces
);
CREATE TABLE IF NOT EXISTS lc_managed_runs (
    namespace TEXT NOT NULL,
    family TEXT NOT NULL,
    run_id TEXT NOT NULL,
    definition TEXT NOT NULL,
    tenant TEXT NOT NULL,
    actor TEXT NOT NULL,
    input TEXT NOT NULL,
    phase TEXT NOT NULL CHECK (phase IN ('queued','leased','waiting','succeeded','failed','cancelled')),
    wake_ms BIGINT,
    lease_until BIGINT,
    worker TEXT,
    fence BIGINT NOT NULL DEFAULT 0,
    next_seq BIGINT NOT NULL DEFAULT 0,
    enqueued_at BIGINT NOT NULL,
    state TEXT NOT NULL,
    outcome TEXT,
    report TEXT,
    PRIMARY KEY (namespace, family, run_id),
    FOREIGN KEY (namespace, family, definition) REFERENCES lc_managed_definitions
);
CREATE INDEX IF NOT EXISTS lc_managed_dispatch ON lc_managed_runs
    (namespace, family, definition, phase, enqueued_at, run_id);
CREATE INDEX IF NOT EXISTS lc_managed_readiness ON lc_managed_runs
    (namespace, family, definition, wake_ms, lease_until)
    WHERE phase IN ('waiting','leased');
CREATE TABLE IF NOT EXISTS lc_managed_events (
    namespace TEXT NOT NULL,
    family TEXT NOT NULL,
    run_id TEXT NOT NULL,
    seq BIGINT NOT NULL,
    scheduling BOOLEAN NOT NULL,
    data TEXT NOT NULL,
    PRIMARY KEY (namespace, family, run_id, seq),
    FOREIGN KEY (namespace, family, run_id) REFERENCES lc_managed_runs ON DELETE CASCADE
);
ALTER TABLE lc_managed_runs ADD COLUMN IF NOT EXISTS created_at BIGINT;
UPDATE lc_managed_runs AS r SET created_at=COALESCE(
    (SELECT (e.data::jsonb #>> '{at_ms}')::BIGINT FROM lc_managed_events AS e
     WHERE (e.namespace,e.family,e.run_id)=(r.namespace,r.family,r.run_id)
     ORDER BY e.seq LIMIT 1),
    r.enqueued_at)
WHERE created_at IS NULL;
ALTER TABLE lc_managed_runs
    ALTER COLUMN created_at SET DEFAULT ((extract(epoch FROM clock_timestamp()) * 1000)::BIGINT),
    ALTER COLUMN created_at SET NOT NULL;
CREATE INDEX IF NOT EXISTS lc_managed_owner_cursor ON lc_managed_runs
    (namespace,family,tenant,actor,created_at,run_id);
CREATE TABLE IF NOT EXISTS lc_managed_commands (
    namespace TEXT NOT NULL,
    family TEXT NOT NULL,
    run_id TEXT NOT NULL,
    id TEXT NOT NULL,
    hash TEXT NOT NULL,
    receipt TEXT NOT NULL,
    PRIMARY KEY (namespace, family, run_id, id),
    FOREIGN KEY (namespace, family, run_id) REFERENCES lc_managed_runs ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS lc_managed_operations (
    namespace TEXT NOT NULL,
    family TEXT NOT NULL,
    run_id TEXT NOT NULL,
    key TEXT NOT NULL,
    hash TEXT NOT NULL,
    receipt TEXT,
    PRIMARY KEY (namespace, family, run_id, key),
    FOREIGN KEY (namespace, family, run_id) REFERENCES lc_managed_runs ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS lc_managed_hints (
    namespace TEXT NOT NULL,
    family TEXT NOT NULL,
    run_id TEXT NOT NULL,
    source TEXT NOT NULL,
    hint TEXT NOT NULL,
    generation BIGINT NOT NULL,
    key TEXT NOT NULL,
    expires_ms BIGINT NOT NULL,
    PRIMARY KEY (namespace, family, run_id, source, hint),
    FOREIGN KEY (namespace, family, run_id) REFERENCES lc_managed_runs ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS lc_managed_hint_match ON lc_managed_hints
    (namespace, family, run_id, generation, source, key, expires_ms);

CREATE TABLE IF NOT EXISTS lc_managed_cancels (
    namespace TEXT NOT NULL, family TEXT NOT NULL, run_id TEXT NOT NULL,
    state TEXT NOT NULL, due_ms BIGINT, attempt INTEGER NOT NULL,
    PRIMARY KEY (namespace, family, run_id),
    FOREIGN KEY (namespace, family, run_id) REFERENCES lc_managed_runs ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS lc_managed_cancel_ready ON lc_managed_cancels
    (namespace, family, due_ms) WHERE due_ms IS NOT NULL;
