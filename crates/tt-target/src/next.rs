//! Finds the engine that works beside another one or after it. Some programs start an engine for every
//! model and end it when nobody has asked for some time, such as Ollama and the router of llama.cpp.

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

/// Why an engine does nothing.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Rest {
    /// It never had a model, or it has given it back.
    NoModel,
    /// For a second no pass has begun or ended.
    Idle,
}

const SECOND: Duration = Duration::from_secs(1);
/// So much time lies between two looks.
const PAUSE: Duration = Duration::from_millis(500);
/// Between two looks in the second after some process was started. An engine begins to load its model
/// 130 ms after its start.
const SOON: Duration = Duration::from_millis(50);
/// Looking takes at most this part of the time of one processor, also when there are very many processes.
const PART: u32 = 20;

/// When this process was started. None when it has ended.
fn started(process: Process) -> Option<u64> {
    let stat = process.stat().filter(|stat| !stat.is_over);
    stat.map(|stat| stat.started_ticks)
}

/// Whether a process computes that has used so many ticks in this time: more than a fiftieth of one
/// processor. An engine that waits uses nothing at all. One tick alone can have been full but for a
/// moment before.
fn is_busy(ticks: u64, time: Duration) -> bool {
    ticks > 1 && system::time_of(ticks).saturating_mul(50) > time
}

/// Looks for the engine that works now, among the processes that the user has asked for.
pub struct Next {
    which: Option<String>,
    models: Vec<PathBuf>,
    /// The process that was asked for by its number, and when it was started: another one can get the
    /// same number later. The time is missing when it had ended already.
    numbered: Option<(Process, Option<u64>)>,
    /// How much processor time every process had used, and when that was.
    used: Option<(Instant, HashMap<u32, u64>)>,
    /// The process that was started last on this machine, and since when that is known.
    latest: (Option<u32>, Instant),
    /// When somebody last wanted a look.
    asked: Instant,
    /// When the last look ended, and how long it took.
    looked: Option<(Instant, Duration)>,
    /// Whether any of the processes was still there at the last look.
    is_any: bool,
}

impl Next {
    /// The same processes as in [`find`](crate::find).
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

    /// Whether this process was asked for by its number. Then no other one comes when it has ended.
    pub fn is_only(&self, pid: u32) -> bool {
        let numbered = self.numbered.as_ref();
        numbered.is_some_and(|(process, _)| u32::try_from(process.0) == Ok(pid))
    }

    /// Whether no other one can come any more, because the process has ended that was asked for by its
    /// number. Those that it had started are not known then.
    pub fn is_over(&self) -> bool {
        let numbered = self.numbered.as_ref();
        numbered.is_some_and(|(process, then)| then.is_none() || started(*process) != *then)
    }

    /// Whether none of the processes was there any more at the last look. Others with the same name can
    /// still come.
    pub fn are_gone(&self) -> bool {
        self.is_over() || !self.is_any
    }

    /// The engine that is worth more than the one that is followed, which does nothing for this reason.
    /// It loads a model, or has one and computes, or it is new and was given one. A new one has not
    /// loaded it yet, so all of that is still to be seen. Of several engines it is the one that was
    /// started last. Any other one is left alone: it has nothing to show, and the one that is meant may
    /// still have to come. An engine that has a model is left only when several were asked for, by their
    /// name or by the process that has started them.
    ///
    /// The error is the time after which it is worth asking again.
    pub fn look(&mut self, followed: Option<(u32, Rest)>) -> Result<(u32, Engine), Duration> {
        let now = Instant::now();
        let idle = followed.filter(|(_, rest)| *rest == Rest::Idle);
        let idle = idle.map(|(pid, _)| pid);
        if idle.is_some_and(|pid| self.which.is_none() || self.is_only(pid)) {
            return Err(SECOND);
        }
        // What was used while nobody looked can be long ago.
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
            // Of two new ones neither may take the place of the other again and again.
            let is_later = followed.is_none_or(|then| order(entry) > order(then));
            let is_new = is_later && entry.stat.is_new();
            // So it is with nearly all processes, and most of the time would go into opening them.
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
        // The one that is followed can work without anybody seeing it, as in a very long pass.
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
    fn a_process_that_was_named_by_its_number_is_over_when_it_has_ended() {
        let mut sleeper = Command::new("sleep").arg("60").spawn().unwrap();
        let number = sleeper.id().to_string();
        let next = Next::new(Some(&number), &[]);
        assert!(!next.is_over() && !next.are_gone());
        assert!(next.is_only(sleeper.id()) && !next.is_only(std::process::id()));
        sleeper.kill().unwrap();
        // It stays in the list until somebody asks how it has ended.
        while !next.is_over() {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(next.are_gone() && Next::new(Some(&number), &[]).is_over());
        sleeper.wait().unwrap();
        assert!(next.is_over());

        // Another one has the number now. Nobody can make the kernel do that, so the time is changed.
        let mut next = Next::new(Some(&std::process::id().to_string()), &[]);
        assert!(!next.is_over());
        next.numbered = next
            .numbered
            .map(|(process, then)| (process, then.map(|then| then + 1)));
        assert!(next.is_over());
    }

    #[test]
    fn a_name_can_come_back() {
        let name = format!("a{}", std::process::id());
        let sleeper = || {
            // Of one that has ended the kernel still knows this name.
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
        // It stays in the list until somebody asks how it has ended.
        while look() != (false, true) {}
        first.wait().unwrap();
        let mut second = sleeper();
        while look() != (false, false) {}
        second.kill().unwrap();
        second.wait().unwrap();
    }

    /// However often somebody asks, and however many processes are started meanwhile.
    #[test]
    fn looking_takes_only_a_part_of_the_time() {
        let mut next = Next::new(Some("nobody has this name"), &[]);
        let (mut last, mut looks) = (None, 0);
        let begin = Instant::now();
        while begin.elapsed() < SECOND {
            // It starts a thread, and that has a number as a process has.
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

    /// A tick of the kernel is a hundredth of a second.
    #[test]
    fn a_process_is_busy_with_a_fiftieth_of_a_processor() {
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
