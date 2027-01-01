//! Persistent schedule admission for the single-host managed SQLite runtime.
use super::{event, valid, Db, Event, RunError, RunService};
use crate::identity::{ownership_payload, RUN_OWNERSHIP_EVENT};
use jiff::{
    civil::{Date, DateTime, Time},
    tz::{TimeZone, TimeZoneDatabase},
    Timestamp,
};
use lc_core::Principal;
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;
use std::sync::OnceLock;

const MAX_TIME: u64 = i64::MAX as u64;
const MIN_PERIOD_MS: u64 = 1_000;

/// Policy for occurrences that are already overdue when the service checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MissedRuns {
    /// Skip occurrences outside this grace period.
    Skip {
        /// Maximum lateness at which an occurrence may be admitted.
        grace_ms: u64,
    },
    /// Submit only the most recent occurrence.
    Latest,
    /// Submit one overdue occurrence per worker pass until caught up.
    CatchUp,
}

/// A one-shot or fixed-interval schedule anchored to an absolute UTC instant.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScheduleSpec {
    /// ID unique within the principal namespace.
    pub id: String,
    /// Input for each newly created managed run.
    pub input: String,
    /// First nominal UTC timestamp in Unix milliseconds.
    pub first_at_ms: u64,
    /// Time between occurrences, or None for a one-shot.
    pub period_ms: Option<u64>,
    /// How overdue occurrences are handled.
    pub missed: MissedRuns,
}

/// A recurring wall-clock time using a bundled IANA time zone.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DailyRecurrence {
    /// First local date, written as YYYY-MM-DD.
    pub first_day: String,
    /// Local time, with optional millisecond precision.
    pub local_time: String,
    /// IANA name such as America/New_York.
    pub time_zone: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct StoredScheduleSpec {
    #[serde(flatten)]
    spec: ScheduleSpec,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    calendar: Option<DailyRecurrence>,
}

struct DailyCalendar {
    first_day: Date,
    time: Time,
    zone: TimeZone,
}

impl DailyCalendar {
    fn resolve(calendar: &DailyRecurrence) -> Result<Self, RunError> {
        static DATABASE: OnceLock<TimeZoneDatabase> = OnceLock::new();
        let fail = || RunError::Configuration("invalid managed daily schedule".into());
        let first_day: Date = calendar.first_day.parse().map_err(|_| fail())?;
        let time: Time = calendar.local_time.parse().map_err(|_| fail())?;
        if time.subsec_nanosecond() % 1_000_000 != 0 {
            return Err(fail());
        }
        let zone = DATABASE
            .get_or_init(TimeZoneDatabase::bundled)
            .get(&calendar.time_zone)
            .map_err(|_| fail())?;
        Ok(Self {
            first_day,
            time,
            zone,
        })
    }

    fn on(&self, day: Date) -> Option<u64> {
        let nominal = DateTime::from_parts(day, self.time);
        // The earlier instant round-trips only when this wall-clock time exists.
        // This selects a repeated time once and skips spring-forward gaps.
        let instant = self.zone.to_ambiguous_timestamp(nominal).earlier().ok()?;
        if self.zone.to_datetime(instant) != nominal {
            return None;
        }
        u64::try_from(instant.as_millisecond()).ok()
    }

    fn day_at(&self, ms: u64) -> Option<Date> {
        let instant = Timestamp::from_millisecond(ms.try_into().ok()?).ok()?;
        Some(self.zone.to_datetime(instant).date())
    }

    fn on_or_after(&self, mut day: Date) -> Option<u64> {
        // An IANA civil-time discontinuity may even skip an entire date.
        // This also bounds invalid edge cases at the supported year limits.
        for _ in 0..7 {
            if let Some(instant) = self.on(day) {
                return Some(instant);
            }
            day = day.tomorrow().ok()?;
        }
        None
    }

    fn occurrences(&self, due: u64, at: u64, missed: MissedRuns) -> (Option<u64>, Option<u64>) {
        if at < due {
            return (None, Some(due));
        }
        let Some(due_day) = self.day_at(due) else {
            return (None, None);
        };
        let mut current = due;
        let mut current_day = due_day;
        if !matches!(missed, MissedRuns::CatchUp) {
            if let Some(mut day) = self.day_at(at) {
                for _ in 0..7 {
                    if day < due_day {
                        break;
                    }
                    if let Some(candidate) = self
                        .on(day)
                        .filter(|candidate| *candidate >= due && *candidate <= at)
                    {
                        current = candidate;
                        current_day = day;
                        break;
                    }
                    let Ok(previous) = day.yesterday() else {
                        break;
                    };
                    day = previous;
                }
            }
        }
        let next = current_day
            .tomorrow()
            .ok()
            .and_then(|day| self.on_or_after(day));
        let skip = matches!(missed, MissedRuns::Skip { grace_ms } if at - current > grace_ms);
        ((!skip).then_some(current), next)
    }
}

/// Durable schedule state. Pausing a schedule leaves previously admitted runs alone.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Schedule {
    /// Current schedule configuration.
    pub spec: ScheduleSpec,
    /// Wall-clock recurrence for an IANA daily schedule.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calendar: Option<DailyRecurrence>,
    /// Next nominal timestamp, or None after a one-shot finishes admitting.
    pub next_at_ms: Option<u64>,
    /// Configuration revision for edits and pause/resume commands.
    pub revision: u64,
    /// Whether future occurrences are paused.
    pub paused: bool,
    /// ID of the most recently admitted run, if any.
    pub last_run_id: Option<String>,
    /// Definition version used by future scheduled runs.
    pub definition_version: Option<String>,
}

impl ScheduleSpec {
    // Edits to the input, worker definition or missed-run policy are prospective.
    // In particular, None is a completed cursor and must not rearm a one-shot.
    pub(super) fn cursor_after_edit(
        &self,
        calendar: Option<&DailyRecurrence>,
        old: Option<&Schedule>,
    ) -> Option<u64> {
        match old {
            Some(previous)
                if previous.spec.first_at_ms == self.first_at_ms
                    && previous.spec.period_ms == self.period_ms
                    && previous.calendar.as_ref() == calendar =>
            {
                previous.next_at_ms
            }
            _ => Some(self.first_at_ms),
        }
    }

    /// Schedule a daily occurrence at a local time in a fixed UTC offset.
    /// The offset remains constant for future occurrences.
    pub fn daily_at_utc_offset(
        id: impl Into<String>,
        input: impl Into<String>,
        first_day: chrono::NaiveDate,
        local_time: chrono::NaiveTime,
        offset: chrono::FixedOffset,
        missed: MissedRuns,
    ) -> Result<Self, RunError> {
        use chrono::TimeZone;
        let local = first_day.and_time(local_time);
        let first_at_ms = offset
            .from_local_datetime(&local)
            .single()
            .and_then(|time| u64::try_from(time.timestamp_millis()).ok())
            .ok_or_else(|| RunError::Configuration("invalid local schedule time".into()))?;
        let spec = Self {
            id: id.into(),
            input: input.into(),
            first_at_ms,
            period_ms: Some(86_400_000),
            missed,
        };
        spec.validate()?;
        Ok(spec)
    }

    pub(super) fn validate(&self) -> Result<(), RunError> {
        if !valid(&self.id)
            || self.input.trim().is_empty()
            || self.input.len() > super::COMMAND_BYTES
            || self.first_at_ms > MAX_TIME
            || self
                .period_ms
                .is_some_and(|ms| !(MIN_PERIOD_MS..=MAX_TIME).contains(&ms))
            || matches!(self.missed, MissedRuns::Skip { grace_ms } if grace_ms > MAX_TIME)
        {
            return Err(RunError::Configuration("invalid managed schedule".into()));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Scope {
    tenant: String,
    actor: String,
}

fn scope(service: &RunService, principal: Option<&Principal>) -> Result<Scope, RunError> {
    if let Some(principal) = principal {
        if valid(&principal.tenant_id) && valid(&principal.subject) {
            return Ok(Scope {
                tenant: principal.tenant_id.clone(),
                actor: principal.subject.clone(),
            });
        }
        return Err(RunError::Forbidden("invalid schedule principal".into()));
    }
    if service.is_multi_tenant() {
        return Err(RunError::Forbidden(
            "multi-tenant schedules require an authenticated principal".into(),
        ));
    }
    Ok(Scope {
        tenant: String::new(),
        actor: String::new(),
    })
}

type Row = (
    String,
    Option<u64>,
    u64,
    bool,
    Option<String>,
    Option<String>,
);

fn schedule_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<Row> {
    Ok((
        row.get(0)?,
        row.get(1)?,
        row.get(2)?,
        row.get(3)?,
        row.get(4)?,
        row.get(5)?,
    ))
}

fn decode(row: Row) -> Db<Schedule> {
    let (body, next_at_ms, revision, paused, last_run_id, definition_version) = row;
    let StoredScheduleSpec { spec, calendar } = serde_json::from_str(&body)?;
    Ok(Schedule {
        spec,
        calendar,
        next_at_ms,
        revision,
        paused,
        last_run_id,
        definition_version,
    })
}

fn load(db: &Connection, scope: &Scope, id: &str) -> Db<Option<Schedule>> {
    db.query_row(
        "SELECT spec,coalesce(next_at_ms,calendar_due_ms),revision,paused,last_run_id,definition_version
         FROM managed_schedules WHERE tenant=? AND actor=? AND id=?",
        params![scope.tenant, scope.actor, id],
        schedule_row,
    )
    .optional()?
    .map(decode)
    .transpose()
}

impl RunService {
    /// Create or update a schedule for a trusted principal. Supply no expected
    /// revision on create and the observed revision on update. Updated
    /// schedules are pinned to this worker's definition for future occurrences.
    /// Editing input or missed-run policy preserves progress when timing is unchanged.
    pub async fn put_schedule(
        &self,
        principal: Option<&Principal>,
        spec: ScheduleSpec,
        expected_revision: Option<u64>,
    ) -> Result<Schedule, RunError> {
        self.put_scheduled_spec(
            principal,
            StoredScheduleSpec {
                spec,
                calendar: None,
            },
            expected_revision,
        )
        .await
    }

    /// Create or update a daily schedule anchored to civil time.
    ///
    /// Nonexistent local times are skipped. When clocks repeat a local time,
    /// the earlier occurrence is admitted once. Restarted workers load the same
    /// bundled IANA rules rather than the machine's local time zone.
    pub async fn put_iana_daily_schedule(
        &self,
        principal: Option<&Principal>,
        id: String,
        input: String,
        calendar: DailyRecurrence,
        missed: MissedRuns,
        expected_revision: Option<u64>,
    ) -> Result<Schedule, RunError> {
        let spec = daily_spec(id, input, &calendar, missed)?;
        self.put_scheduled_spec(
            principal,
            StoredScheduleSpec {
                spec,
                calendar: Some(calendar),
            },
            expected_revision,
        )
        .await
    }

    async fn put_scheduled_spec(
        &self,
        principal: Option<&Principal>,
        stored: StoredScheduleSpec,
        expected_revision: Option<u64>,
    ) -> Result<Schedule, RunError> {
        stored.spec.validate()?;
        let scope = scope(self, principal)?;
        let store = self.managed_store()?;
        let version = store.4.clone();
        store
            .tx(move |db| {
                let body = serde_json::to_string(&stored)?;
                let StoredScheduleSpec { spec, calendar } = stored;
                let old = load(db, &scope, &spec.id)?;
                if old.as_ref().map(|s| s.revision) != expected_revision {
                    return Err("schedule revision conflict".into());
                }
                let revision = expected_revision.map_or(Ok(0), |rev| {
                    rev.checked_add(1).filter(|rev| *rev <= MAX_TIME)
                        .ok_or("schedule revision overflow")
                })?;
                let paused = old.as_ref().is_some_and(|s| s.paused);
                let last_run_id = old.as_ref().and_then(|s| s.last_run_id.clone());
                let next_at_ms = spec.cursor_after_edit(calendar.as_ref(), old.as_ref());
                db.execute(
                    "INSERT INTO managed_schedules
                     (tenant,actor,id,spec,next_at_ms,calendar_due_ms,revision,paused,last_run_id,definition_version)
                     VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10)
                     ON CONFLICT(tenant,actor,id) DO UPDATE SET
                       spec=excluded.spec,next_at_ms=excluded.next_at_ms,
                       calendar_due_ms=excluded.calendar_due_ms,
                       revision=excluded.revision,definition_version=excluded.definition_version",
                    params![scope.tenant, scope.actor, spec.id, body,
                        next_at_ms.filter(|_|calendar.is_none()), next_at_ms.filter(|_|calendar.is_some()),
                        revision, paused, last_run_id, version],
                )?;
                Ok(Schedule {
                    spec, calendar, next_at_ms, revision, paused, last_run_id, definition_version: version,
                })
            })
            .await
            .map_err(RunError::Scheduler)
    }

    /// Read a schedule in the caller's namespace.
    pub async fn schedule(
        &self,
        principal: Option<&Principal>,
        id: &str,
    ) -> Result<Option<Schedule>, RunError> {
        let scope = scope(self, principal)?;
        let id = id.to_owned();
        self.managed_store()?
            .tx(move |db| load(db, &scope, &id))
            .await
            .map_err(RunError::Scheduler)
    }

    /// Change whether future occurrences may be admitted.
    pub async fn set_schedule_paused(
        &self,
        principal: Option<&Principal>,
        id: &str,
        expected_revision: u64,
        paused: bool,
    ) -> Result<Schedule, RunError> {
        let scope = scope(self, principal)?;
        let id = id.to_owned();
        self.managed_store()?
            .tx(move |db| {
                let changed = db.execute(
                    "UPDATE managed_schedules SET paused=?,revision=revision+1
                     WHERE tenant=? AND actor=? AND id=? AND revision=? AND revision < ?",
                    params![
                        paused,
                        scope.tenant,
                        scope.actor,
                        id,
                        expected_revision,
                        MAX_TIME
                    ],
                )?;
                if changed != 1 {
                    return Err("schedule revision conflict".into());
                }
                load(db, &scope, &id)?.ok_or_else(|| "schedule lost".into())
            })
            .await
            .map_err(RunError::Scheduler)
    }
}

pub(super) fn initialize(db: &Connection) -> Db<()> {
    db.execute_batch(
        "CREATE TABLE IF NOT EXISTS managed_schedules(
            tenant TEXT NOT NULL, actor TEXT NOT NULL, id TEXT NOT NULL, spec TEXT NOT NULL,
            next_at_ms INTEGER, revision INTEGER NOT NULL, paused INTEGER NOT NULL,
            last_run_id TEXT, definition_version TEXT, PRIMARY KEY(tenant,actor,id));
         CREATE INDEX IF NOT EXISTS managed_schedules_due
         ON managed_schedules(definition_version,next_at_ms) WHERE paused=0 AND next_at_ms IS NOT NULL;
         CREATE TABLE IF NOT EXISTS managed_schedule_runs(
            tenant TEXT NOT NULL, actor TEXT NOT NULL, schedule TEXT NOT NULL,
            occurrence INTEGER NOT NULL, run_id TEXT NOT NULL UNIQUE,
            PRIMARY KEY(tenant,actor,schedule,occurrence));
         CREATE TRIGGER IF NOT EXISTS managed_schedule_definition_insert
         BEFORE INSERT ON managed_schedules
         WHEN ((SELECT name FROM managed_task WHERE slot=1) LIKE 'managed-definition-family#%'
           AND (NEW.definition_version IS NULL OR NOT EXISTS(
             SELECT 1 FROM managed_definitions WHERE version=NEW.definition_version)))
         BEGIN SELECT RAISE(ABORT, 'registered schedule definition required'); END;
         CREATE TRIGGER IF NOT EXISTS managed_schedule_definition_update
         BEFORE UPDATE OF definition_version ON managed_schedules
         WHEN ((SELECT name FROM managed_task WHERE slot=1) LIKE 'managed-definition-family#%'
           AND (NEW.definition_version IS NULL OR NOT EXISTS(
             SELECT 1 FROM managed_definitions WHERE version=NEW.definition_version)))
         BEGIN SELECT RAISE(ABORT, 'registered schedule definition required'); END;",
    )?;
    let has_calendar_due: bool = db.query_row(
        "SELECT EXISTS(SELECT 1 FROM pragma_table_info('managed_schedules') WHERE name='calendar_due_ms')",
        [],
        |row| row.get(0),
    )?;
    if !has_calendar_due {
        db.execute_batch(
            "ALTER TABLE managed_schedules ADD COLUMN calendar_due_ms INTEGER;
             UPDATE managed_schedules SET calendar_due_ms=next_at_ms,next_at_ms=NULL
             WHERE json_type(spec,'$.calendar')='object';",
        )?;
    }
    // Older workers only scan next_at_ms. Keep calendar occurrences in a
    // separate indexed column so an older worker cannot admit one as a
    // one-shot and truncate the calendar.
    db.execute_batch(
        "CREATE INDEX IF NOT EXISTS managed_schedules_calendar_due
         ON managed_schedules(definition_version,calendar_due_ms)
         WHERE paused=0 AND calendar_due_ms IS NOT NULL;
         CREATE TRIGGER IF NOT EXISTS managed_schedule_calendar_legacy_write
         BEFORE UPDATE ON managed_schedules
         WHEN NEW.next_at_ms IS NOT NULL AND NEW.calendar_due_ms IS NOT NULL
         BEGIN SELECT RAISE(ABORT, 'calendar scheduling requires a current worker'); END;",
    )?;
    Ok(())
}

// Returns a nominal instant to admit and the next nominal instant to check.
// All arithmetic is bounded by the timestamp captured for this transaction.
pub(super) fn daily_spec(
    id: String,
    input: String,
    calendar: &DailyRecurrence,
    missed: MissedRuns,
) -> Result<ScheduleSpec, RunError> {
    let daily = DailyCalendar::resolve(calendar)?;
    let spec = ScheduleSpec {
        id,
        input,
        first_at_ms: daily
            .on_or_after(daily.first_day)
            .ok_or_else(|| RunError::Configuration("invalid first calendar occurrence".into()))?,
        period_ms: None,
        missed,
    };
    spec.validate()?;
    Ok(spec)
}

pub(super) fn schedule_occurrences(
    spec: &ScheduleSpec,
    calendar: Option<&DailyRecurrence>,
    due: u64,
    at: u64,
) -> Result<(Option<u64>, Option<u64>), RunError> {
    if at < due {
        return Ok((None, Some(due)));
    }
    if let Some(calendar) = calendar {
        Ok(DailyCalendar::resolve(calendar)?.occurrences(due, at, spec.missed))
    } else {
        Ok(occurrence(spec, due, at))
    }
}

fn occurrence(spec: &ScheduleSpec, due: u64, at: u64) -> (Option<u64>, Option<u64>) {
    let current = match (spec.missed, spec.period_ms) {
        (MissedRuns::CatchUp, _) | (_, None) => due,
        (_, Some(period)) => due + ((at - due) / period) * period,
    };
    let next = spec
        .period_ms
        .and_then(|p| current.checked_add(p))
        .filter(|ms| *ms <= MAX_TIME);
    let skip = matches!(spec.missed, MissedRuns::Skip { grace_ms } if at - current > grace_ms);
    ((!skip).then_some(current), next)
}

pub(super) fn admit(db: &Connection, version: Option<&str>, multi_tenant: bool, at: u64) -> Db<()> {
    let mut query = db.prepare(
        "SELECT tenant,actor,spec,coalesce(next_at_ms,calendar_due_ms) AS due FROM managed_schedules
         WHERE paused=0 AND (next_at_ms <= ?1 OR calendar_due_ms <= ?1) AND definition_version IS ?2
           AND (NOT ?3 OR tenant <> '')
         ORDER BY due,tenant,actor,id LIMIT 16",
    )?;
    let schedules = query
        .query_map(params![at, version, multi_tenant], |row| {
            Ok((
                Scope {
                    tenant: row.get(0)?,
                    actor: row.get(1)?,
                },
                row.get::<_, String>(2)?,
                row.get::<_, u64>(3)?,
            ))
        })?
        .collect::<Result<Vec<_>, _>>()?;
    if schedules.is_empty() {
        return Ok(());
    }
    let mut slots: i64 = db.query_row(
        "SELECT max_pending-(SELECT count(*) FROM managed_run_queue
         WHERE status IN ('queued','paused','leased')) FROM managed_capacity WHERE slot=1",
        [],
        |row| row.get(0),
    )?;
    for (scope, body, due) in schedules {
        let StoredScheduleSpec { spec, calendar } = serde_json::from_str(&body)?;
        let (fire, next) = schedule_occurrences(&spec, calendar.as_ref(), due, at)?;
        let mut last = None;
        if let Some(fire) = fire {
            let existing = db
                .query_row(
                    "SELECT run_id FROM managed_schedule_runs
                 WHERE tenant=? AND actor=? AND schedule=? AND occurrence=?",
                    params![scope.tenant, scope.actor, spec.id, fire],
                    |row| row.get::<_, String>(0),
                )
                .optional()?;
            if let Some(existing) = existing {
                last = Some(existing);
            } else if slots > 0 {
                last = Some(enqueue(db, &scope, &spec, version, fire, at)?);
                slots -= 1;
            } else {
                continue;
            }
        }
        db.execute(
            "UPDATE managed_schedules SET next_at_ms=?,calendar_due_ms=?,last_run_id=coalesce(?,last_run_id)
             WHERE tenant=? AND actor=? AND id=?",
            params![next.filter(|_| calendar.is_none()), next.filter(|_| calendar.is_some()), last, scope.tenant, scope.actor, spec.id],
        )?;
    }
    Ok(())
}

fn enqueue(
    db: &Connection,
    scope: &Scope,
    spec: &ScheduleSpec,
    version: Option<&str>,
    fire: u64,
    at: u64,
) -> Db<String> {
    let mut random = [0u8; 16];
    getrandom::fill(&mut random).map_err(|e| format!("schedule admission identity: {e}"))?;
    let mut id = String::with_capacity(random.len() * 2);
    for byte in random {
        write!(id, "{byte:02x}")?;
    }
    if !scope.tenant.is_empty() {
        let owner = Principal::new(&scope.tenant, &scope.actor).ownership();
        event(
            db,
            &id,
            Event::Custom {
                name: RUN_OWNERSHIP_EVENT.into(),
                payload: ownership_payload(&owner),
            },
        )?;
    }
    event(
        db,
        &id,
        Event::Custom {
            name: "managed_schedule_triggered".into(),
            payload: serde_json::json!({"schedule": spec.id,"scheduled_at_ms":fire}),
        },
    )?;
    super::admit_queue(db, &id, &spec.input, None, version, at)?;
    db.execute(
        "INSERT INTO managed_schedule_runs VALUES (?1,?2,?3,?4,?5)",
        params![scope.tenant, scope.actor, spec.id, fire, id],
    )?;
    Ok(id)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn millis(time: &str) -> u64 {
        time.parse::<Timestamp>()
            .unwrap()
            .as_millisecond()
            .try_into()
            .unwrap()
    }

    fn new_york(first_day: &str, local_time: &str) -> DailyRecurrence {
        DailyRecurrence {
            first_day: first_day.into(),
            local_time: local_time.into(),
            time_zone: "America/New_York".into(),
        }
    }

    #[test]
    fn iana_calendar_skips_spring_gap_and_selects_only_the_earlier_fall_fold() {
        let spring = DailyCalendar::resolve(&new_york("2025-03-08", "02:30:00")).unwrap();
        let first = millis("2025-03-08T07:30:00Z");
        let next = millis("2025-03-10T06:30:00Z");
        assert_eq!(spring.on_or_after(spring.first_day), Some(first));
        assert_eq!(
            spring.occurrences(first, first, MissedRuns::CatchUp),
            (Some(first), Some(next))
        );
        let fold = DailyCalendar::resolve(&new_york("2025-11-02", "01:30:00")).unwrap();
        let first_fold = millis("2025-11-02T05:30:00Z");
        let late_fold = millis("2025-11-02T06:30:00Z");
        let after_fold = millis("2025-11-03T06:30:00Z");
        assert_eq!(fold.on_or_after(fold.first_day), Some(first_fold));
        assert_eq!(
            fold.occurrences(first_fold, late_fold, MissedRuns::Latest),
            (Some(first_fold), Some(after_fold))
        );
        assert_eq!(
            fold.occurrences(first_fold, late_fold, MissedRuns::Skip { grace_ms: 1000 }),
            (None, Some(after_fold))
        );
    }

    struct CalendarTask;

    #[async_trait::async_trait]
    impl super::super::ManagedTask for CalendarTask {
        async fn step(&self, step: super::super::Step) -> Result<super::super::Next, String> {
            Ok(super::super::Next::Done(step.input))
        }
    }

    #[tokio::test]
    async fn schedule_edits_preserve_skips_and_progress_after_restart() {
        let root = tempfile::tempdir().unwrap();
        let db = root.path().join("edits.sqlite");
        let worker = super::super::open(&db, CalendarTask).unwrap();
        let mut spec = ScheduleSpec {
            id: "report".into(),
            input: "before".into(),
            first_at_ms: 1_000,
            period_ms: Some(1_000),
            missed: MissedRuns::Skip { grace_ms: 0 },
        };
        let mut once = ScheduleSpec {
            id: "once".into(),
            period_ms: None,
            ..spec.clone()
        };
        worker.put_schedule(None, spec.clone(), None).await.unwrap();
        worker.put_schedule(None, once.clone(), None).await.unwrap();
        worker
            .managed_store()
            .unwrap()
            .tx(|db| admit(db, None, false, 4_500))
            .await
            .unwrap();
        drop(worker);
        let worker = super::super::open(&db, CalendarTask).unwrap();
        spec.input = "after".into();
        spec.missed = MissedRuns::CatchUp;
        once.missed = MissedRuns::CatchUp;
        let edited = worker
            .put_schedule(None, spec.clone(), Some(0))
            .await
            .unwrap();
        assert_eq!(edited.next_at_ms, Some(5_000));
        let expired = worker.put_schedule(None, once, Some(0)).await.unwrap();
        assert_eq!(expired.next_at_ms, None);
        worker
            .managed_store()
            .unwrap()
            .tx(|db| {
                admit(db, None, false, 4_999)?;
                admit(db, None, false, 5_000)?;
                let fires: Vec<u64> = db
                    .prepare("SELECT occurrence FROM managed_schedule_runs")?
                    .query_map([], |row| row.get(0))?
                    .collect::<rusqlite::Result<_>>()?;
                assert_eq!(fires, [5_000]);
                Ok(())
            })
            .await
            .unwrap();
        spec.first_at_ms = 7_000;
        let shifted = worker.put_schedule(None, spec, Some(1)).await.unwrap();
        assert_eq!(shifted.next_at_ms, Some(7_000));
        assert!(shifted.last_run_id.is_some());
    }

    #[tokio::test]
    async fn iana_calendar_crosses_dst_after_reopening_the_schedule_store() {
        let root = tempfile::tempdir().unwrap();
        let db = root.path().join("calendar.sqlite");
        let worker = super::super::open(&db, CalendarTask).unwrap();
        let calendar = new_york("2025-03-08", "02:30:00");
        let scheduled = worker
            .put_iana_daily_schedule(
                None,
                "nightly".into(),
                "check".into(),
                calendar.clone(),
                MissedRuns::CatchUp,
                None,
            )
            .await
            .unwrap();
        let first = millis("2025-03-08T07:30:00Z");
        let after_gap = millis("2025-03-10T06:30:00Z");
        assert_eq!(scheduled.calendar, Some(calendar.clone()));
        assert_eq!(scheduled.next_at_ms, Some(first));
        worker
            .managed_store()
            .unwrap()
            .tx(move |db| {
                let legacy_due_count: u64 = db.query_row(
                    "SELECT COUNT(*) FROM managed_schedules WHERE paused=0 AND next_at_ms <= ?",
                    [first],
                    |row| row.get(0),
                )?;
                assert_eq!(legacy_due_count, 0);
                assert!(db
                    .execute("UPDATE managed_schedules SET next_at_ms=?", [first])
                    .is_err());
                Ok(())
            })
            .await
            .unwrap();
        worker
            .managed_store()
            .unwrap()
            .tx(move |db| admit(db, None, false, first))
            .await
            .unwrap();
        let first_run = worker
            .schedule(None, "nightly")
            .await
            .unwrap()
            .unwrap()
            .last_run_id
            .unwrap();
        drop(worker);
        let reopened = super::super::open(&db, CalendarTask).unwrap();
        let saved = reopened.schedule(None, "nightly").await.unwrap().unwrap();
        assert_eq!(saved.calendar, Some(calendar.clone()));
        assert_eq!(saved.next_at_ms, Some(after_gap));
        let edited = reopened
            .put_iana_daily_schedule(
                None,
                "nightly".into(),
                "changed".into(),
                calendar,
                MissedRuns::CatchUp,
                Some(saved.revision),
            )
            .await
            .unwrap();
        assert_eq!(edited.next_at_ms, Some(after_gap));
        assert_eq!(edited.last_run_id, saved.last_run_id);
        reopened
            .managed_store()
            .unwrap()
            .tx(move |db| {
                admit(db, None, false, after_gap - 1)?;
                admit(db, None, false, after_gap)?;
                admit(db, None, false, after_gap)?;
                let count: u64 =
                    db.query_row("SELECT COUNT(*) FROM managed_schedule_runs", [], |row| {
                        row.get(0)
                    })?;
                assert_eq!(count, 2);
                Ok(())
            })
            .await
            .unwrap();
        let saved = reopened.schedule(None, "nightly").await.unwrap().unwrap();
        assert_ne!(saved.last_run_id.as_deref(), Some(first_run.as_str()));
        assert_eq!(saved.next_at_ms, Some(millis("2025-03-11T06:30:00Z")));
    }

    #[test]
    fn local_daily_schedule_keeps_its_fixed_offset() {
        let spec = ScheduleSpec::daily_at_utc_offset(
            "daily",
            "run",
            chrono::NaiveDate::from_ymd_opt(1970, 1, 2).unwrap(),
            chrono::NaiveTime::from_hms_opt(8, 0, 0).unwrap(),
            chrono::FixedOffset::east_opt(8 * 3600).unwrap(),
            MissedRuns::Latest,
        )
        .unwrap();
        assert_eq!(spec.first_at_ms, 86_400_000);
        assert_eq!(
            occurrence(&spec, spec.first_at_ms, spec.first_at_ms),
            (Some(86_400_000), Some(172_800_000))
        );
    }

    #[test]
    fn cadence_prioritizes_policy_and_handles_clock_jumps_without_duplicate_times() {
        let mut spec = ScheduleSpec {
            id: "test".into(),
            input: "test".into(),
            first_at_ms: 1_000,
            period_ms: Some(1_000),
            missed: MissedRuns::Latest,
        };
        assert_eq!(
            occurrence(&spec, 1_000, 10_123),
            (Some(10_000), Some(11_000))
        );
        spec.missed = MissedRuns::Skip { grace_ms: 100 };
        assert_eq!(occurrence(&spec, 1_000, 10_123), (None, Some(11_000)));
        spec.missed = MissedRuns::CatchUp;
        assert_eq!(occurrence(&spec, 1_000, 10_123), (Some(1_000), Some(2_000)));
        assert_eq!(
            occurrence(&spec, MAX_TIME, MAX_TIME),
            (Some(MAX_TIME), None)
        );
    }
}
