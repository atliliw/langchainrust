CREATE TABLE IF NOT EXISTS lc_managed_schedules (
    namespace TEXT NOT NULL,
    family TEXT NOT NULL,
    tenant TEXT NOT NULL,
    actor TEXT NOT NULL,
    id TEXT NOT NULL,
    definition TEXT NOT NULL,
    due_ms BIGINT,
    body TEXT NOT NULL,
    PRIMARY KEY (namespace, family, tenant, actor, id),
    FOREIGN KEY (namespace, family, definition) REFERENCES lc_managed_definitions
);
CREATE INDEX IF NOT EXISTS lc_managed_due ON lc_managed_schedules
    (namespace, family, definition, due_ms) WHERE due_ms IS NOT NULL;
CREATE TABLE IF NOT EXISTS lc_managed_schedule_runs (
    namespace TEXT NOT NULL,
    family TEXT NOT NULL,
    tenant TEXT NOT NULL,
    actor TEXT NOT NULL,
    schedule TEXT NOT NULL,
    occurrence BIGINT NOT NULL,
    run_id TEXT NOT NULL,
    PRIMARY KEY (namespace, family, tenant, actor, schedule, occurrence),
    FOREIGN KEY (namespace, family, tenant, actor, schedule) REFERENCES lc_managed_schedules,
    FOREIGN KEY (namespace, family, run_id) REFERENCES lc_managed_runs
);
