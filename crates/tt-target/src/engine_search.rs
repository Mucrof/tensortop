//! Finds the engine to trace next when the current one is idle or has exited. Programs such as
//! Ollama and llama.cpp's router start an engine for every model and stop it when it has been idle
//! for a while.

use std::{
    collections::HashMap,
    mem,
    path::PathBuf,
    time::{Duration, Instant},
};

use crate::{
    Engine,
    find::{ProcessEntry, select_processes},
    memory::{Mapping, Process},
    system,
};

/// Why an engine may be replaced by another one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum IdleReason {
    /// It never had a model, or has unloaded it.
    NoModel,
    /// No pass has started or ended for a second.
    Idle,
    /// Its passes can't be traced, so it's unknown whether it's idle.
    NoPasses {
        /// Whether it has a model or is loading one.
        has_model: bool,
    },
}

const SECOND: Duration = Duration::from_secs(1);
/// Interval between two scans of the processes.
const SCAN_INTERVAL: Duration = Duration::from_millis(500);
/// Interval for one second after any process was started. An engine begins to load its model 130 ms
/// after its start.
const FAST_SCAN_INTERVAL: Duration = Duration::from_millis(50);
/// Scans use at most 1/20 of one CPU, even if there are thousands of processes. Waiting for the
/// disk doesn't count, because an engine that is loading a model can keep it busy for seconds.
const MAX_CPU_SHARE: u32 = 20;
/// A burst of scans can use this much more. The first scan of a llamafile is slow, because it reads
/// the symbols, and the next one still has to find the model before the first pass begins.
const MAX_EXCESS: Duration = Duration::from_millis(100);
/// How long a process counts as new after its start, which suggests that it's about to be used.
const NEW_TIME: Duration = Duration::from_secs(2);

/// Returns the start time of a process in clock ticks, or `None` if it has exited.
fn start_time(process: Process) -> Option<u64> {
    let stat = process.stat().filter(|stat| !stat.has_exited);
    stat.map(|stat| stat.started_ticks)
}

/// Whether a process that used this many clock ticks in this time is computing, which means more
/// than 2% of one CPU. A waiting engine uses no CPU time at all. A single tick isn't enough,
/// because most of it may have been used earlier.
fn is_busy(ticks: u64, time: Duration) -> bool {
    ticks > 1 && system::ticks_to_duration(ticks).saturating_mul(50) > time
}

/// Whether a process of this age is new. After a slow scan, the next one can be due more than
/// [`NEW_TIME`] later, and an engine can start and load its model in between. So a process that
/// was new at the start of this time without a scan, or didn't exist yet, is still new.
fn is_new(age: Duration, without_scan: Duration) -> bool {
    age < NEW_TIME + without_scan
}

/// Looks for the engine that is currently in use, among the processes that the user selected.
pub struct EngineSearch {
    selector: Option<String>,
    models: Vec<PathBuf>,
    /// The process that was selected by PID, and its start time, because the PID can be reused. The
    /// time is `None` if the process had already exited.
    selected_process: Option<(Process, Option<u64>)>,
    /// CPU time of each process in clock ticks, by PID, and when it was measured.
    cpu_times: Option<(Instant, HashMap<u32, u64>)>,
    /// PID of the most recently started process on this machine, and when we first saw it.
    newest_process: (Option<u32>, Instant),
    /// When the last call of `poll` ended.
    last_call: Instant,
    /// When the calls of `poll` began, or resumed after a pause of more than a second. There is a
    /// pause while the traced engine is in use.
    called_since: Instant,
    /// When the last scan ended, and the CPU time that all scans had used beyond their share until
    /// then.
    last_scan: Option<(Instant, Duration)>,
    /// An engine that was new at this time or was started later still counts as new at the next scan.
    /// This is the start of the last scan. But a scan skips all other engines while the current one
    /// is computing. Then it's the time when the CPU times were recorded, because the current one may
    /// have become idle right after that.
    unchecked_since: Instant,
    /// Whether any of the selected processes was running at the last scan.
    any_running: bool,
    /// The traced process if its passes can't be traced, with the code that it had mapped at the
    /// last check.
    untraceable: Option<(u32, Vec<Mapping>)>,
    /// Whether ggml was already searched in this code.
    is_code_searched: bool,
}

impl EngineSearch {
    /// Selects the same processes as [`find_engines`](crate::find_engines).
    pub fn new(which: Option<&str>, models: &[PathBuf]) -> EngineSearch {
        let number = which.and_then(|which| which.parse().ok());
        let process = number.map(Process);
        let now = Instant::now();
        EngineSearch {
            selector: which.map(str::to_owned),
            models: models.to_vec(),
            selected_process: process.map(|process| (process, start_time(process))),
            cpu_times: None,
            newest_process: (None, now),
            last_call: now,
            called_since: now,
            last_scan: None,
            unchecked_since: now,
            any_running: true,
            untraceable: None,
            is_code_searched: false,
        }
    }

    /// Whether the user selected exactly this process by PID. As long as its passes can be traced,
    /// it's never replaced by another one.
    fn is_selected_pid(&self, pid: u32) -> bool {
        let numbered = self.selected_process.as_ref();
        numbered.is_some_and(|(process, _)| u32::try_from(process.0) == Ok(pid))
    }

    /// Whether the search has ended because the process that was selected by PID has exited. Its
    /// children can no longer be identified then.
    pub fn has_ended(&self) -> bool {
        let numbered = self.selected_process.as_ref();
        numbered
            .is_some_and(|(process, started)| started.is_none() || start_time(*process) != *started)
    }

    /// Whether none of the selected processes was running at the last scan. A new one with the same
    /// name may still be started.
    pub fn none_running(&self) -> bool {
        self.has_ended() || !self.any_running
    }

    /// Returns an engine that should be traced instead of the current one, which is idle for the
    /// given reason. Candidates are engines that are loading a model, that have a model and are
    /// computing, or that were just started with a model. If there are several, the one that was
    /// started last is returned. All other engines are ignored: they have nothing to show, and the
    /// right one may not have been started yet.
    ///
    /// An engine that has a model is only replaced if the user selected several processes, by name
    /// or by their parent process. An engine whose passes can't be traced never replaces another
    /// one. If the current engine is of this kind, every other selected one is better, even a child
    /// of the only selected process, which may be a program that starts engines. The same process
    /// is returned again if its passes can be traced now, because it has loaded ggml.
    ///
    /// The error is the time to wait before the next call.
    pub fn poll(&mut self, traced: Option<(u32, IdleReason)>) -> Result<(u32, Engine), Duration> {
        let (now, cpu_time) = (Instant::now(), system::cpu_time());
        let has_selector = self.selector.is_some();
        let (mut idle, mut untraceable) = (None, None);
        match traced {
            Some((pid, IdleReason::Idle)) if !has_selector || self.is_selected_pid(pid) => {
                return Err(SECOND);
            }
            Some((pid, IdleReason::NoPasses { has_model: true })) if !has_selector => {
                return self.reopen(pid).ok_or(SECOND);
            }
            Some((pid, IdleReason::Idle)) => idle = Some(pid),
            Some((pid, IdleReason::NoPasses { .. })) => untraceable = Some(pid),
            Some((_, IdleReason::NoModel)) | None => {}
        }
        // After a longer pause, the old CPU times are no longer meaningful.
        if now - self.last_call > SECOND {
            self.cpu_times = None;
            self.called_since = now;
        }
        self.last_call = now;
        let latest = system::latest_process();
        if self.newest_process.0 != latest {
            self.newest_process = (latest, now);
        }
        let pause = match now - self.newest_process.1 < SECOND {
            true => FAST_SCAN_INTERVAL,
            false => SCAN_INTERVAL,
        };
        let due_time = |(time, excess): (Instant, Duration)| {
            time + pause.max(excess.saturating_sub(MAX_EXCESS) * MAX_CPU_SHARE)
        };
        let early = self
            .last_scan
            .map(due_time)
            .filter(|next_scan| now < *next_scan);
        if let Some(next_scan) = early {
            return Err(FAST_SCAN_INTERVAL.min(next_scan - now));
        }
        if let Some(found) = untraceable.and_then(|pid| self.reopen(pid)) {
            return Ok(found);
        }

        let all = select_processes(self.selector.as_deref());
        self.any_running = all.iter().any(|entry| !entry.stat.has_exited);
        let used = |entry: &ProcessEntry| {
            let (_, used) = self.cpu_times.as_ref()?;
            entry.stat.used_ticks.checked_sub(*used.get(&entry.pid)?)
        };
        let since = self.cpu_times.as_ref().map(|(time, _)| now - *time);
        // An engine that was started long before a pause ended isn't about to be used anymore. But
        // the first scan after the pause can be late as well, because the last one was slow.
        let without_scan = now - self.unchecked_since.max(self.called_since);
        let current = traced.and_then(|(pid, _)| all.iter().find(|entry| entry.pid == pid));
        let order = |entry: &ProcessEntry| (entry.stat.started_ticks, entry.pid);
        let is_it = |entry: &ProcessEntry| {
            // Only switch to a later process. Otherwise two new ones would replace each other
            // forever.
            let is_later = current.is_none_or(|current| order(entry) > order(current));
            let is_new = is_later && is_new(entry.stat.age(), without_scan);
            // This skips nearly all processes. Opening them would take most of the time.
            if !is_new && used(entry) == Some(0) {
                return None;
            }
            let opened = Engine::open(entry.pid, &self.models, self.selector.is_some());
            let mut engine = opened.ok()?;
            let has_passes = engine.passes_error().is_none();
            if traced.is_some() && !has_passes {
                return None;
            }
            let computes = used(entry).zip(since);
            let computes = computes.is_some_and(|(ticks, since)| is_busy(ticks, since));
            if computes {
                engine.search_model();
            }
            let is_it = is_new && engine.models().next().is_some()
                || engine.is_loading_model()
                || computes && engine.has_model();
            is_it.then_some(((has_passes, order(entry)), engine))
        };
        // The current engine may be busy with a single very long pass. If most of its model isn't in
        // RAM, it waits for page faults and uses hardly any CPU time.
        let is_working =
            |entry: &ProcessEntry| used(entry) != Some(0) || entry.process.waits_for_disk();
        let works = idle.is_some() && current.is_some_and(is_working);
        let others = all.iter().filter(|entry| {
            let is_current = current.is_some_and(|current| current.pid == entry.pid);
            !works && !is_current
        });
        let found = others.filter_map(is_it).max_by_key(|(order, _)| *order);

        if !works {
            self.unchecked_since = now;
        } else if let Some((recorded, _)) = &self.cpu_times {
            self.unchecked_since = *recorded;
        }
        if since.is_none_or(|since| since >= SCAN_INTERVAL) {
            let used = all.iter().map(|entry| (entry.pid, entry.stat.used_ticks));
            self.cpu_times = Some((now, used.collect()));
        }
        let end = Instant::now();
        let excess = self.last_scan.map_or(Duration::ZERO, |(last, excess)| {
            excess.saturating_sub((now - last) / MAX_CPU_SHARE)
        });
        let used_time = system::cpu_time().saturating_sub(cpu_time);
        self.last_scan = Some((end, excess + used_time));
        self.last_call = end;
        let found = found.map(|((_, (_, pid)), engine)| (pid, engine));
        found.ok_or(FAST_SCAN_INTERVAL)
    }

    /// Opens a process again whose passes couldn't be traced, if it has loaded other libraries since
    /// then. Returns it if its passes can be traced now.
    fn reopen(&mut self, pid: u32) -> Option<(u32, Engine)> {
        let process = Process(i32::try_from(pid).ok()?);
        let now = Some((pid, process.mappings().ok()?.code()));
        if self.untraceable != now {
            // It may still be loading libraries, so wait until the next check.
            (self.untraceable, self.is_code_searched) = (now, false);
            return None;
        }
        if mem::replace(&mut self.is_code_searched, true) {
            return None;
        }
        let engine = Engine::open(pid, &self.models, true).ok()?;
        engine.passes_error().is_none().then_some((pid, engine))
    }
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        process::{Command, Stdio},
        thread,
    };

    use tt_fixtures::{Server, routed};

    use super::*;

    #[test]
    fn search_by_pid_ends_when_the_process_exits() {
        let mut start_process = Command::new("sleep").arg("60").spawn().unwrap();
        let number = start_process.id().to_string();
        let next = EngineSearch::new(Some(&number), &[]);
        assert!(!next.has_ended() && !next.none_running());
        assert!(
            next.is_selected_pid(start_process.id()) && !next.is_selected_pid(std::process::id())
        );
        start_process.kill().unwrap();
        // The process is a zombie until we wait for it.
        while !next.has_ended() {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(next.none_running() && EngineSearch::new(Some(&number), &[]).has_ended());
        start_process.wait().unwrap();
        assert!(next.has_ended());

        // Change the start time to simulate another process that has the same PID.
        let mut next = EngineSearch::new(Some(&std::process::id().to_string()), &[]);
        assert!(!next.has_ended());
        next.selected_process = next
            .selected_process
            .map(|(process, started)| (process, started.map(|started| started + 1)));
        assert!(next.has_ended());
    }

    #[test]
    fn search_by_name_continues_after_the_process_exits() {
        let name = format!("a{}", std::process::id());
        let process = || {
            // A zombie has no command line, but it keeps this name.
            let script = format!("printf {name} > /proc/$$/comm; read line");
            let mut shell = Command::new("sh");
            shell.args(["-c", &script]).stdin(Stdio::piped());
            shell.spawn().unwrap()
        };
        let mut next = EngineSearch::new(Some(&name), &[]);
        let mut poll = || {
            std::thread::sleep(next.poll(None).err().unwrap());
            (next.has_ended(), next.none_running())
        };
        let mut first = process();
        while poll() != (false, false) {}
        first.kill().unwrap();
        // The process is a zombie until we wait for it.
        while poll() != (false, true) {}
        first.wait().unwrap();
        let mut second = process();
        while poll() != (false, false) {}
        second.kill().unwrap();
        second.wait().unwrap();
    }

    /// The limit applies no matter how often `poll` is called and how many processes are started.
    #[test]
    fn scans_are_rate_limited() {
        let mut next = EngineSearch::new(Some("no such process"), &[]);
        let begin = Instant::now();
        let (mut last, mut used, mut scans) = ((begin, MAX_EXCESS), Duration::ZERO, 0);
        next.last_scan = Some(last);
        while scans < 5 {
            assert!(begin.elapsed() < Duration::from_secs(30), "{scans} scans");
            // Thread IDs come from the same counter as PIDs, so this looks like a new process.
            std::thread::spawn(|| {}).join().unwrap();
            let cpu_time = system::cpu_time();
            assert!(next.poll(None).err().unwrap() <= FAST_SCAN_INTERVAL);
            let used_time = system::cpu_time() - cpu_time;
            let scan = next.last_scan.unwrap();
            if scan == last {
                continue;
            }
            let start = next.unchecked_since;
            assert!(start - last.0 >= FAST_SCAN_INTERVAL);
            assert!(used <= (start - begin) / MAX_CPU_SHARE);
            (last, used, scans) = (scan, used + used_time, scans + 1);
        }
        assert!(next.none_running());
    }

    /// Starts an engine with a tiny model. The file is deleted as soon as the engine has loaded it.
    fn start_engine(name: &str) -> Server {
        let dir = std::env::temp_dir().join(format!("tensortop-{name}"));
        fs::create_dir_all(&dir).unwrap();
        let model = routed(&dir, 2).unwrap();
        let options = ["-m", model.file.to_str().unwrap()];
        let server = Server::start_called(name, &options).unwrap();
        fs::remove_dir_all(&dir).unwrap();
        server
    }

    fn find(
        next: &mut EngineSearch,
        traced: Option<(u32, IdleReason)>,
        timeout: Duration,
    ) -> Option<u32> {
        let begin = Instant::now();
        while begin.elapsed() < timeout {
            match next.poll(traced) {
                Ok((pid, _)) => return Some(pid),
                Err(pause) => thread::sleep(pause),
            }
        }
        None
    }

    /// The last scan took so long that the next one is only due three seconds after the engine is
    /// started. By then the engine is idle and older than two seconds. `pause` is the time since
    /// the last call, during which another engine was in use.
    fn find_after_slow_scan(name: &str, pause: Duration) {
        let name = format!("llama-server-{name}-{}", std::process::id());
        let mut next = EngineSearch::new(Some(&name), &[]);
        assert!(next.poll(None).is_err());
        let last_call = Instant::now() - pause;
        let excess = MAX_EXCESS + (pause + Duration::from_secs(3)) / MAX_CPU_SHARE;
        (next.last_call, next.last_scan) = (last_call, Some((last_call, excess)));
        let (server, found) = thread::scope(|scope| {
            let server = scope.spawn(|| start_engine(&name));
            let found = find(&mut next, None, Duration::from_secs(6));
            (server.join().unwrap(), found)
        });
        assert_eq!(found, Some(server.pid()));
    }

    #[test]
    #[ignore = "needs root and the engine"]
    fn root_engine_is_found_after_a_slow_scan() {
        find_after_slow_scan("slow-scan", Duration::ZERO);
    }

    #[test]
    #[ignore = "needs root and the engine"]
    fn root_engine_is_found_after_a_slow_scan_and_a_pause() {
        find_after_slow_scan("slow-scan-pause", Duration::from_millis(1100));
    }

    /// The first scan skips the other engine, because the current one has used CPU time since the
    /// CPU times were recorded. At the next scan, the other one only counts as new if it was started
    /// after that record.
    #[test]
    #[ignore = "needs root and the engine"]
    fn root_new_engine_is_found_after_the_current_one_was_busy() {
        let name = format!("llama-server-was-busy-{}", std::process::id());
        let current = start_engine(&name);
        let before = Instant::now();
        let other = start_engine(&name);
        thread::sleep(NEW_TIME);
        let after = Instant::now();
        for (recorded, expected, seconds) in [(before, Some(other.pid()), 30), (after, None, 3)] {
            let mut next = EngineSearch::new(Some(&name), &[]);
            (next.called_since, next.unchecked_since) = (before, before);
            next.cpu_times = Some((recorded, HashMap::from([(current.pid(), 0)])));
            let idle = Some((current.pid(), IdleReason::Idle));
            let found = find(&mut next, idle, Duration::from_secs(seconds));
            assert_eq!(found, expected);
        }
    }

    #[test]
    fn process_that_was_new_at_the_last_scan_is_still_new() {
        for (age, since_last_scan, expected) in [
            (1.9, 0.0, true),
            (2.1, 0.0, false),
            (2.1, 0.5, true),
            (2.6, 0.5, false),
            // It was started while the search waited for the next scan.
            (6.0, 7.0, true),
        ] {
            let [age, since] = [age, since_last_scan].map(Duration::from_secs_f64);
            assert_eq!(is_new(age, since), expected, "{age:?}, {since:?}");
        }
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
