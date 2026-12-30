//! Load fixture. Separate writer/worker processes. Pass 'fixture' as the fourth argument for cloned waiting rows.
//! cargo run -p lc-runtime --features managed --example managed_capacity -- 1000 10 5
use async_trait::async_trait;
use lc_core::Principal;
use lc_runtime::managed::*;
use rusqlite::Connection;
use serde_json::json;
use std::{
    path::Path,
    process::Command as Child,
    time::{Duration, Instant},
};
type ResultBox<T> = Result<T, Box<dyn std::error::Error>>;
// Sample the worker itself, never the parent or a sum of child processes.
// Unsupported counters are null. Keep platform sampling outside timed sections.
fn counters() -> Option<(u64, u64)> {
    #[cfg(windows)]
    {
        let shell = std::path::PathBuf::from(std::env::var_os("SystemRoot")?)
            .join("System32/WindowsPowerShell/v1.0/powershell.exe");
        let out = Child::new(shell)
            .args([
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                &format!(
                    "$p=Get-Process -Id {}; $p.TotalProcessorTime.Ticks; $p.PeakWorkingSet64",
                    std::process::id()
                ),
            ])
            .output()
            .ok()?;
        let bytes = std::str::from_utf8(&out.stdout).ok()?;
        let mut lines = bytes.lines();
        Some((
            lines.next()?.trim().parse::<u64>().ok()? / 10,
            lines.next()?.trim().parse().ok()?,
        ))
    }
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        let peak = status
            .lines()
            .find(|l| l.starts_with("VmHWM:"))?
            .split_whitespace()
            .nth(1)?
            .parse::<u64>()
            .ok()?
            * 1024;
        let mut ns = 0;
        for entry in std::fs::read_dir("/proc/self/task").ok()? {
            let sched = std::fs::read_to_string(entry.ok()?.path().join("schedstat")).ok()?;
            ns += sched.split_whitespace().next()?.parse::<u64>().ok()?;
        }
        Some((ns / 1000, peak))
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        None
    }
}

struct Probe;
#[async_trait]
impl ManagedTask for Probe {
    async fn step(&self, c: Step) -> Result<Next, String> {
        if c.input == "interrupt" {
            if std::env::args().nth(1).as_deref() == Some("interrupt") {
                std::process::exit(42);
            }
            return Ok(Next::Done("recovered".into()));
        }
        if c.input == "hot" {
            return Ok(Next::Wait(Wait::timer(0, json!("busy"))));
        }
        if c.input == "cold" {
            return Ok(Next::Done("finished".into()));
        }
        if c.checkpoint.is_null() {
            Ok(Next::Wait(Wait::event(
                "fixture",
                "signal",
                3_600_000,
                json!("seed"),
            )))
        } else {
            Ok(Next::Done("ok".into()))
        }
    }
}
// Repeated admission pressure. Hot timer work stays runnable across every
// low-frequency submission, including recovery from the rejected request.
async fn fairness(path: &Path) -> ResultBox<()> {
    let s = open_with_capacity(path, Probe, 2)?.with_multi_tenant(true);
    let hot = Principal::new("hot", "actor");
    let cold = Principal::new("cold", "actor");
    s.submit_with_id_as(&hot, "hot".into(), "hot".into())
        .await?;
    s.process_one().await?;
    let mut delays = Vec::new();
    let mut hot_steps = 0;
    for i in 0..12 {
        tokio::time::sleep(Duration::from_millis(3)).await;
        let id = format!("cold-{i}");
        let start = Instant::now();
        s.submit_with_id_as(&cold, id.clone(), "cold".into())
            .await?;
        assert!(s
            .submit_with_id_as(&hot, format!("reject-{i}"), "hot".into())
            .await
            .is_err());
        // The previous claim went to the hot lane, so cold must win
        // immediately. Complete the pair even when cold goes first.
        assert_eq!(s.process_one().await?.as_deref(), Some(id.as_str()));
        assert_eq!(s.managed_view(&id, Some(&cold)).await?.status, "completed");
        delays.push(start.elapsed().as_micros());
        assert_eq!(s.process_one().await?.as_deref(), Some("hot"));
        hot_steps += 1;
    }
    assert_eq!(hot_steps, 12);
    s.cancel_as("hot", Some(&hot)).await?;
    assert!(s.process_one().await?.is_none());
    println!(
        "{}",
        json!({"hot_steps":hot_steps,"cold_wait_us":delays,"capacity":2,"overload_rejections":12})
    );
    Ok(())
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> ResultBox<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("interrupt") {
        let path = args.get(1).ok_or("missing interruption fixture path")?;
        let s = open(path, Probe)?.with_lease(Duration::from_millis(500));
        s.submit_with_id("crash".into(), "interrupt".into()).await?;
        s.process_one().await?;
        return Err("expected an interrupted lease".into());
    }
    if matches!(args.first().map(String::as_str), Some("seed" | "recover")) {
        if args.len() != 6 {
            return Err("incomplete child worker arguments".into());
        }
        let path = Path::new(&args[1]);
        let count = args[2].parse::<usize>()?;
        let n = args[3].parse::<usize>()?;
        let round = args[4].parse::<usize>()?;
        if count > 100_000 || n > count || !matches!(args[5].as_str(), "fixture" | "live") {
            return Err("invalid child worker arguments".into());
        }
        if args[0] == "seed" {
            let started = Instant::now();
            let s = open_with_capacity(path, Probe, count.max(1))?;
            if args[5] == "live" {
                for i in 0..count {
                    let id = format!("r{i}");
                    s.submit_with_id(id.clone(), "probe".into()).await?;
                    assert_eq!(s.process_one().await?, Some(id));
                }
            } else if count > 0 {
                s.submit_with_id("r0".into(), "probe".into()).await?;
                s.process_one().await?;
                let mut db = Connection::open(path)?;
                let t = db.transaction()?;
                // Clone the paused fixture only. No direct queue writes during measurement.
                for i in 1..count {
                    let id = format!("r{i}");
                    t.execute("INSERT INTO managed_run_queue(run_id,input,enqueued_at_ms,status,fence) SELECT ?1,input,enqueued_at_ms,status,fence FROM managed_run_queue WHERE run_id='r0'",[&id])?;
                    t.execute("INSERT INTO managed_state SELECT ?1,json_set(data,'$.timeline.key[0]',?1),due FROM managed_state WHERE run='r0'",[&id])?;
                    t.execute("INSERT INTO run_events SELECT ?1,seq,at_ms,?1,NULL,replace(data,'\"r0\"','\"'||?1||'\"') FROM run_events WHERE run_id='r0'",[&id])?;
                }
                t.commit()?;
            }

            println!(
                "{}",
                json!({"seed_mode":args[5],"rows":count,"seed_us":started.elapsed().as_micros(),"seed_process":std::process::id()})
            );
            return Ok(());
        }
        let t = Instant::now();
        let s = open_with_capacity(path, Probe, count.max(1))?;
        let reopen_us = t.elapsed().as_micros();
        assert_eq!(s.recover_unfinished().await?, 0);
        let recovery_us = t.elapsed().as_micros();
        let db = Connection::open(path)?;
        let paused = || {
            db.query_row(
                "SELECT count(*) FROM managed_run_queue WHERE status='paused'",
                [],
                |r| r.get::<_, usize>(0),
            )
        };
        assert_eq!(paused()?, count);
        let cpu_start = counters();
        let idle = Instant::now();
        for _ in 0..10 {
            assert!(s.process_one().await?.is_none());
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        let idle_us = idle.elapsed().as_micros();
        let cpu_used = cpu_start
            .zip(counters())
            .and_then(|(a, b)| b.0.checked_sub(a.0));
        let start = Instant::now();
        for i in 0..n {
            let hint = Hint {
                run: format!("r{i}"),
                source: "fixture".into(),
                key: "signal".into(),
                generation: 1,
                id: format!("delivery-{i}"),
                at_ms: 0,
            };
            assert!(s.notify_hint(None, hint.clone()).await?);
            assert!(!s.notify_hint(None, hint).await?);
        }
        let enqueue_us = start.elapsed().as_micros();
        let mut completed = std::collections::HashSet::new();
        let mut samples = Vec::new();
        for _ in 0..n {
            let id = s.process_one().await?.ok_or("lost work")?;
            assert!(completed.insert(id.clone()), "duplicate completion");
            samples.push(start.elapsed().as_micros());
            let timeline = s
                .wait_timeline(&id, None, 1)
                .await?
                .ok_or("missing committed timeline")?;
            assert_eq!(
                timeline.key.0, id,
                "fixture inherited another run's identity"
            );
            assert_eq!(s.managed_view(&id, None).await?.status, "completed");
            assert_eq!(
                s.progress(&id).await?.and_then(|p| p.output).as_deref(),
                Some("ok")
            );
        }
        let elapsed = start.elapsed().max(Duration::from_micros(1));
        assert!(s.process_one().await?.is_none());
        assert_eq!(paused()?, count - n);
        let percentile = |p: usize| {
            samples
                .get((p * n).div_ceil(100).saturating_sub(1))
                .copied()
        };
        println!(
            "{}",
            json!({
                "round":round,
                "worker_process":std::process::id(),
                "workers":1,
                "seed_mode":args[5],
                "rows":count,
                "max_pending":count.max(1),
                "burst":n,
                "completed":completed.len(),
                "duplicates_rejected":n,
                "errors":0,
                "reopen_us":reopen_us,
                "recovery_us":recovery_us,
                "idle_polls":10,
                "idle_wall_us":idle_us,
                "idle_cpu_us":cpu_used,
                "peak_rss_bytes":counters().map(|(_,rss)|rss),
                "enqueue_us":enqueue_us,
                "completed_per_sec":n as f64/elapsed.as_secs_f64(),
                "completion_us_p50":percentile(50),
                "completion_us_p95":percentile(95),
                "completion_us_p99":percentile(99),
                "synchronous":db.query_row("PRAGMA synchronous",[],|r|r.get::<_,u32>(0))?,
                "db_bytes":db.query_row("SELECT page_count*page_size FROM pragma_page_count,pragma_page_size",[],|r|r.get::<_,u64>(0))?
            })
        );
        return Ok(());
    }
    let parse = |i, default| {
        args.get(i)
            .map(|s: &String| s.parse::<usize>())
            .transpose()
            .map(|x| x.unwrap_or(default))
    };
    let (count, burst, rounds) = (parse(0, 1000)?, parse(1, 1)?, parse(2, 5)?);
    let mode = args.get(3).map(String::as_str).unwrap_or("live");
    if count > 100_000
        || burst > 100
        || !(1..=100).contains(&rounds)
        || !matches!(mode, "fixture" | "live")
    {
        return Err("usage: rows 0..100000, percent 0..100, rounds 1..100, live|fixture".into());
    }
    let shared = tempfile::tempdir()?;
    fairness(&shared.path().join("tenants.sqlite")).await?;
    let crash_db = shared.path().join("interrupt.sqlite");
    let interrupted = Child::new(std::env::current_exe()?)
        .arg("interrupt")
        .arg(&crash_db)
        .status()?;
    assert_eq!(interrupted.code(), Some(42));
    let crash_start = Instant::now();
    tokio::time::sleep(Duration::from_millis(750)).await;
    let recovered = open(&crash_db, Probe)?;
    recovered.recover_unfinished().await?;
    assert_eq!(recovered.process_one().await?.as_deref(), Some("crash"));
    assert_eq!(
        recovered
            .progress("crash")
            .await?
            .and_then(|p| p.output)
            .as_deref(),
        Some("recovered")
    );
    assert!(recovered.process_one().await?.is_none());
    println!(
        "{}",
        json!({"interrupted_lease_ms":500,"recovered_after_us":crash_start.elapsed().as_micros(),"pending_after_recovery":0})
    );
    for round in 0..rounds {
        let d = tempfile::tempdir()?;
        let path = d.path().join("capacity.sqlite");
        for phase in ["seed", "recover"] {
            let status = Child::new(std::env::current_exe()?)
                .arg(phase)
                .arg(&path)
                .arg(count.to_string())
                .arg((count * burst / 100).to_string())
                .arg(round.to_string())
                .arg(mode)
                .status()?;
            if !status.success() {
                return Err(format!("{phase} failed: {status}").into());
            }
        }
    }
    Ok(())
}
