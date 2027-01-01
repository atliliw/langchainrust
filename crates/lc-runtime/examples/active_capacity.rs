//! Active managed workloads with real SQLite claims, edits and service reopen.
//! cargo run -p lc-runtime --features managed --example active_capacity -- 3 4 2
//! Arguments: simultaneous runs, prior edits per run, live revisions per run.
//! All measurements are local. There are no provider requests or simulated rows.
use async_trait::async_trait;
use futures_util::future::try_join_all;
use lc_runtime::{
    managed::{open_with_capacity, Action, Command, ManagedTask, Next, Step},
    runs::RunService,
};
use serde_json::{json, Value};
use std::{
    collections::{HashMap, HashSet},
    time::{Duration, Instant},
};
use tokio::sync::mpsc;

#[path = "support/capacity_counters.rs"]
mod capacity_counters;
use capacity_counters::counters;

type ResultBox<T> = Result<T, Box<dyn std::error::Error>>;
struct Work {
    ready: mpsc::UnboundedSender<(String, u64, Instant)>,
    stopped: mpsc::UnboundedSender<(String, Instant)>,
    final_version: u64,
}

#[async_trait]
impl ManagedTask for Work {
    async fn step(&self, step: Step) -> Result<Next, String> {
        if step.version > 0 && step.instructions != [format!("goal-{}", step.version)] {
            return Err("revision lost".into());
        }
        if step.version == self.final_version {
            return Ok(Next::Done(format!("done-{}", step.version)));
        }
        self.ready
            .send((step.run_id.clone(), step.version, Instant::now()))
            .map_err(|e| e.to_string())?;
        step.wait_until_invalidated().await?;
        self.stopped
            .send((step.run_id, Instant::now()))
            .map_err(|e| e.to_string())?;
        Ok(Next::Done("stale".into()))
    }
}

fn revision(expected: u64) -> Command {
    Command {
        id: format!("edit-{expected}"),
        expected,
        action: Action::Revise {
            text: format!("goal-{}", expected + 1),
        },
    }
}

fn distribution(mut samples: Vec<u128>) -> Value {
    samples.sort_unstable();
    let at = |p: usize| {
        samples
            .get((samples.len() * p).div_ceil(100).saturating_sub(1))
            .copied()
    };
    json!({"n":samples.len(), "p50":at(50), "p95":at(95), "p99":at(99)})
}

async fn dispatch(service: &RunService, active: usize) -> ResultBox<Vec<(String, u128)>> {
    let requests = (0..active).map(|_| async {
        let start = Instant::now();
        let id = service.process_one().await?.ok_or("missing claim")?;
        Ok::<_, Box<dyn std::error::Error>>((id, start.elapsed().as_micros()))
    });
    try_join_all(requests).await
}

async fn measure(active: usize, history: u64, edits: u64) -> ResultBox<Value> {
    let dir = tempfile::tempdir()?;
    let db = dir.path().join("active.sqlite");
    let (ready, mut ready_rx) = mpsc::unbounded_channel();
    let (stopped, mut stopped_rx) = mpsc::unbounded_channel();
    let open = || {
        open_with_capacity(
            &db,
            Work {
                ready: ready.clone(),
                stopped: stopped.clone(),
                final_version: history + edits,
            },
            active,
        )
    };
    let seed = open()?;
    let ids: Vec<_> = (0..active).map(|i| format!("run-{i}")).collect();
    let setup = Instant::now();
    for id in &ids {
        seed.submit_with_id(id.clone(), "initial".into()).await?;
        for index in 0..history {
            seed.command(id, None, revision(index)).await?;
        }
    }
    drop(seed);
    let seed_us = setup.elapsed().as_micros();
    let cpu_before = counters();
    let start = Instant::now();
    let worker = open()?;
    let controller = open()?;
    let reopen_us = start.elapsed().as_micros();
    let mut starts = Vec::new();
    let mut changes = Vec::new();
    let mut stops = Vec::new();
    for version in history..history + edits {
        let wave = Instant::now();
        let control = async {
            let mut running = HashSet::new();
            for _ in 0..active {
                let (id, observed, at) = ready_rx.recv().await.ok_or("worker disconnected")?;
                if observed != version || !running.insert(id) {
                    return Err("duplicate or stale attempt".into());
                }
                starts.push((at - wave).as_micros());
            }
            // No command is sent until every run has entered its live step.
            let mut submitted = HashMap::new();
            for id in &ids {
                if !running.contains(id) {
                    return Err("wrong task claimed".into());
                }
                let before = Instant::now();
                submitted.insert(id.clone(), before);
                let result = controller.command(id, None, revision(version)).await?;
                if result.version != version + 1 || !result.in_flight {
                    return Err("revision missed live step".into());
                }
                changes.push(before.elapsed().as_micros());
            }
            for _ in 0..active {
                let (id, at) = stopped_rx.recv().await.ok_or("missing worker stop")?;
                let before = submitted.remove(&id).ok_or("duplicate stop")?;
                stops.push(
                    at.checked_duration_since(before)
                        .ok_or("premature stop")?
                        .as_micros(),
                );
            }
            Ok::<_, Box<dyn std::error::Error>>(())
        };
        tokio::try_join!(control, dispatch(&worker, active))?;
    }
    drop(worker);
    drop(controller);
    let restart = Instant::now();
    let final_worker = open()?;
    let restart_us = restart.elapsed().as_micros();
    let final_calls = dispatch(&final_worker, active).await?;
    let elapsed = start.elapsed();
    let cpu_after = counters();
    let expected = format!("done-{}", history + edits);
    let mut completed = HashSet::new();
    let mut latencies = Vec::new();
    for (id, took) in final_calls {
        let progress = final_worker.progress(&id).await?.ok_or("missing status")?;
        if progress.output.as_deref() != Some(expected.as_str()) || !completed.insert(id) {
            return Err("stale or duplicate completion".into());
        }
        latencies.push(took);
    }
    if completed.len() != active || final_worker.process_one().await?.is_some() {
        return Err("unexpected remaining work".into());
    }
    Ok(json!({
        "active":active, "history_edits_per_run":history, "live_edits_per_run":edits,
        "completed":completed.len(), "errors":0, "seed_us":seed_us,
        "open_two_handles_us":reopen_us, "reopen_us":restart_us,
        "wall_us":elapsed.as_micros(),
        "process_cpu_us":cpu_before.zip(cpu_after).and_then(|(a,b)| b.0.checked_sub(a.0)),
        "peak_rss_bytes":cpu_after.map(|(_,b)|b),
        "db_bytes":std::fs::metadata(&db)?.len(),
        "wave_to_step_us":distribution(starts), "command_us":distribution(changes),
        "command_to_invalidation_us":distribution(stops),
        "final_process_one_us":distribution(latencies)
    }))
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> ResultBox<()> {
    let args = std::env::args()
        .skip(1)
        .map(|v| v.parse::<u64>())
        .collect::<Result<Vec<_>, _>>()?;
    let [active, history, edits] = args.as_slice() else {
        return Err("usage: active_capacity <active> <history> <edits>".into());
    };
    if !(1..=100).contains(active)
        || *history > 10000
        || !(1..=100).contains(edits)
        || active * (history + edits) > 100000
    {
        return Err(
            "expected active 1..100, history 0..10000, edits 1..100 and <= 100000 total edits"
                .into(),
        );
    }
    match tokio::time::timeout(
        Duration::from_secs(300),
        measure(*active as usize, *history, *edits),
    )
    .await
    {
        Ok(Ok(report)) => println!("{report}"),
        result => {
            println!("{}", json!({"active":active,"errors":1,"aborted":true}));
            return Err(match result {
                Ok(Err(e)) => e,
                Err(e) => e.into(),
                _ => unreachable!(),
            });
        }
    }
    Ok(())
}
