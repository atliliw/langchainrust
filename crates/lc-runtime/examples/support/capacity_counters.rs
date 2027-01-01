// Sample the worker itself, never the parent or a sum of child processes.
// Unsupported counters are null. Keep platform sampling outside timed sections.
pub(super) fn counters() -> Option<(u64, u64)> {
    #[cfg(windows)]
    {
        let shell = std::path::PathBuf::from(std::env::var_os("SystemRoot")?)
            .join("System32/WindowsPowerShell/v1.0/powershell.exe");
        let out = std::process::Command::new(shell)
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
