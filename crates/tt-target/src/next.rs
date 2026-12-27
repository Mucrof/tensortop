//! Finds the engine to trace next when the current one is idle or has exited. Programs such as
//! Ollama and llama.cpp's router start an engine for every model and stop it when it has been idle
//! for a while.

use std::{
    collections::HashMap,
    path::PathBuf,
    time::{Duration, Instant},
};

use crate::{
    Engine,
    find::{Entry, among},
    memory::Process,
    system,
};

/// Why an engine is idle.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Rest {
    /// It never had a model, or has unloaded it.
    NoModel,
    /// No pass has started or ended for a second.
    Idle,
}

const SECOND: Duration = Duration::from_secs(1);
/// Interval between two scans of the processes.
const PAUSE: Duration = Duration::from_millis(500);
/// Interval for one second after any process was started. An engine begins to load its model 130 ms
/// after its start.
const SOON: Duration = Duration::from_millis(50);
/// Scans use at most 1/20 of one CPU, even if there are thousands of processes.
const PART: u32 = 20;

/// Returns the start time of a process in clock ticks, or `None` if it has exited.
fn started(process: Process) -> Option<u64> {
    let stat = process.stat().filter(|stat| !stat.is_over);
    stat.map(|stat| stat.started_ticks)
}

/// Whether a process that used this many clock ticks in this time is computing, which means more
/// than 2% of one CPU. A waiting engine uses no CPU time at all. A single tick isn't enough,
/// because most of it may have been used earlier.
fn is_busy(ticks: u64, time: Duration) -> bool {
    ticks > 1 && system::time_of(ticks).saturating_mul(50) > time
}

/// Looks for the engine that is currently in use, among the processes that the user selected.
pub struct Next {
    which: Option<String>,
    models: Vec<PathBuf>,
    /// The process that was selected by PID, and its start time, because the PID can be reused. The
    /// time is `None` if the process had already exited.
    numbered: Option<(Process, Option<u64>)>,
    /// CPU time of each process in clock ticks, by PID, and when it was measured.
    used: Option<(Instant, HashMap<u32, u64>)>,
    /// PID of the most recently started process on this machine, and when we first saw it.
    latest: (Option<u32>, Instant),
    /// Time of the last call to `look`.
    asked: Instant,
    /// When the last scan ended, and how long it took.
    looked: Option<(Instant, Duration)>,
    /// Whether any of the selected processes was running at the last scan.
    is_any: bool,
}

impl Next {
    /// Selects the same processes as [`find`](crate::find).
    pub fn new(which: Option<&str>, models: &[PathBuf]) -> Next {
        let number = which.and_then(|which| which.parse().ok());
        let process = number.map(Process);
        let now = Instant::now();
        Next {
            which: which.map(str::to_owned),
            models: models.to_vec(),
            numbered: process.map(|process| (process, started(process))),
            used: None,
            latest: (None, now),
            asked: now,
            looked: None,
            is_any: true,
        }
    }

    /// Whether the user selected exactly this process by PID, so that it's never replaced by
    /// another.
    pub fn is_only(&self, pid: u32) -> bool {
        let numbered = self.numbered.as_ref();
        numbered.is_some_and(|(process, _)| u32::try_from(process.0) == Ok(pid))
    }

    /// Whether the search has ended because the process that was selected by PID has exited. Its
    /// children can no longer be identified then.
    pub fn is_over(&self) -> bool {
        let numbered = self.numbered.as_ref();
        numbered.is_some_and(|(process, then)| then.is_none() || started(*process) != *then)
    }

    /// Whether none of the selected processes was running at the last scan. A new one with the same
    /// name may still be started.
    pub fn are_gone(&self) -> bool {
        self.is_over() || !self.is_any
    }

    /// Returns an engine that should be traced instead of the current one, which is idle for the
    /// given reason. Candidates are engines that are loading a model, that have a model and are
    /// computing, or that were just started with a model. If there are several, the one that was
    /// started last is returned. All other engines are ignored: they have nothing to show, and the
    /// right one may not have been started yet.
    ///
    /// An engine that has a model is only replaced if the user selected several processes, by name
    /// or by their parent process.
    ///
    /// The error is the time to wait before the next call.
    pub fn look(&mut self, followed: Option<(u32, Rest)>) -> Result<(u32, Engine), Duration> {
        let now = Instant::now();
        let idle = followed.filter(|(_, rest)| *rest == Rest::Idle);
        let idle = idle.map(|(pid, _)| pid);
        if idle.is_some_and(|pid| self.which.is_none() || self.is_only(pid)) {
            return Err(SECOND);
        }
        // After a longer pause, the old CPU times are no longer meaningful.
        if now - self.asked > SECOND {
            self.used = None;
        }
        self.asked = now;
        let latest = system::latest_process();
        if self.latest.0 != latest {
            self.latest = (latest, now);
        }
        let pause = match now - self.latest.1 < SECOND {
            true => SOON,
            false => PAUSE,
        };
        let due = |(then, took): (Instant, Duration)| then + pause.max(took * PART);
        let early = self.looked.map(due).filter(|due| now < *due);
        if let Some(due) = early {
            return Err(SOON.min(due - now));
        }

        let all = among(self.which.as_deref());
        self.is_any = all.iter().any(|entry| !entry.stat.is_over);
        let used = |entry: &Entry| {
            let (_, used) = self.used.as_ref()?;
            entry.stat.used_ticks.checked_sub(*used.get(&entry.pid)?)
        };
        let since = self.used.as_ref().map(|(then, _)| now - *then);
        let followed = followed.and_then(|(pid, _)| all.iter().find(|entry| entry.pid == pid));
        let order = |entry: &Entry| (entry.stat.started_ticks, entry.pid);
        let is_it = |entry: &Entry| {
            // Only switch to a later process. Otherwise two new ones would replace each other
            // forever.
            let is_later = followed.is_none_or(|then| order(entry) > order(then));
            let is_new = is_later && entry.stat.is_new();
            // This skips nearly all processes. Opening them would take most of the time.
            if !is_new && used(entry) == Some(0) {
                return None;
            }
            let engine = Engine::open(entry.pid, &self.models).ok()?;
            let computes = used(entry).zip(since);
            let computes = computes.is_some_and(|(ticks, since)| is_busy(ticks, since));
            let is_it = is_new && engine.models().next().is_some()
                || engine.loads_a_model()
                || computes && engine.has_a_model();
            is_it.then_some((order(entry), engine))
        };
        // The current engine may be busy with a single very long pass.
        let works = idle.is_some() && followed.is_some_and(|entry| used(entry) != Some(0));
        let others = all.iter().filter(|entry| {
            let is_followed = followed.is_some_and(|then| then.pid == entry.pid);
            !works && !is_followed
        });
        let found = others.filter_map(is_it).max_by_key(|(order, _)| *order);

        if since.is_none_or(|since| since >= PAUSE) {
            let used = all.iter().map(|entry| (entry.pid, entry.stat.used_ticks));
            self.used = Some((now, used.collect()));
        }
        self.looked = Some((Instant::now(), now.elapsed()));
        let found = found.map(|((_, pid), engine)| (pid, engine));
        found.ok_or(SOON)
    }
}

#[cfg(test)]
mod tests {
    use std::process::{Command, Stdio};

    use super::*;

    #[test]
    fn search_by_pid_ends_when_the_process_exits() {
        let mut sleeper = Command::new("sleep").arg("60").spawn().unwrap();
        let number = sleeper.id().to_string();
        let next = Next::new(Some(&number), &[]);
        assert!(!next.is_over() && !next.are_gone());
        assert!(next.is_only(sleeper.id()) && !next.is_only(std::process::id()));
        sleeper.kill().unwrap();
        // The process is a zombie until we wait for it.
        while !next.is_over() {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(next.are_gone() && Next::new(Some(&number), &[]).is_over());
        sleeper.wait().unwrap();
        assert!(next.is_over());

        // Change the start time to simulate another process that has the same PID.
        let mut next = Next::new(Some(&std::process::id().to_string()), &[]);
        assert!(!next.is_over());
        next.numbered = next
            .numbered
            .map(|(process, then)| (process, then.map(|then| then + 1)));
        assert!(next.is_over());
    }

    #[test]
    fn search_by_name_continues_after_the_process_exits() {
        let name = format!("a{}", std::process::id());
        let sleeper = || {
            // A zombie has no command line, but it keeps this name.
            let script = format!("printf {name} > /proc/$$/comm; read line");
            let mut shell = Command::new("sh");
            shell.args(["-c", &script]).stdin(Stdio::piped());
            shell.spawn().unwrap()
        };
        let mut next = Next::new(Some(&name), &[]);
        let mut look = || {
            std::thread::sleep(next.look(None).err().unwrap());
            (next.is_over(), next.are_gone())
        };
        let mut first = sleeper();
        while look() != (false, false) {}
        first.kill().unwrap();
        // The process is a zombie until we wait for it.
        while look() != (false, true) {}
        first.wait().unwrap();
        let mut second = sleeper();
        while look() != (false, false) {}
        second.kill().unwrap();
        second.wait().unwrap();
    }

    /// The limit applies no matter how often `look` is called and how many processes are started.
    #[test]
    fn scans_are_rate_limited() {
        let mut next = Next::new(Some("no such process"), &[]);
        let (mut last, mut looks) = (None, 0);
        let begin = Instant::now();
        while begin.elapsed() < SECOND {
            // Thread IDs come from the same counter as PIDs, so this looks like a new process.
            std::thread::spawn(|| {}).join().unwrap();
            let before = Instant::now();
            assert!(next.look(None).err().unwrap() <= SOON);
            let Some((looked, took)) = next.looked.filter(|_| next.looked != last) else {
                continue;
            };
            if let Some((then, took)) = last {
                assert!(before - then >= SOON.max(took * PART));
            }
            (last, looks) = (Some((looked, took)), looks + 1);
        }
        assert!(looks > 1 && next.are_gone());
    }

    /// A clock tick is 10 ms.
    #[test]
    fn process_is_busy_above_two_percent_of_a_cpu() {
        for (ticks, milliseconds, expected) in [
            (0, 50, false),
            (1, 50, false),
            (2, 50, true),
            (2, 999, true),
            (2, 1000, false),
            (3, 1000, true),
            (u64::MAX, 1000, true),
        ] {
            let time = Duration::from_millis(milliseconds);
            assert_eq!(is_busy(ticks, time), expected, "{ticks} in {time:?}");
        }
    }
}
