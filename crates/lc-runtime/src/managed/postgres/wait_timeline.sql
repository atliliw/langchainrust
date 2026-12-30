CREATE TABLE IF NOT EXISTS lc_managed_timelines (
    namespace TEXT NOT NULL,
    family TEXT NOT NULL,
    run_id TEXT NOT NULL,
    generation BIGINT NOT NULL,
    data TEXT NOT NULL,
    PRIMARY KEY (namespace, family, run_id, generation),
    FOREIGN KEY (namespace, family, run_id) REFERENCES lc_managed_runs ON DELETE CASCADE
);
