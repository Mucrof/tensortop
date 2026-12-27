//! Derives the engine's state (idle, loading, working, ...) from its passes and process counters.

use crate::loaded::{Loaded, Sign};
use crate::passes::Record;
use crate::{Alive, EngineState, Presence, Time};

/// Timeout for all activity checks. An engine that hasn't started a pass for this long counts as
/// idle.
pub(crate) const SOME_SECONDS: u64 = 3_000_000_000;

/// CPU and disk activity of the target process, derived from its counters.
#[derive(Default, Debug)]
pub(crate) struct Pulse {
    last: Option<Alive>,
    /// Time of the latest sample.
    looked: u64,
    /// Start of the current stretch of uninterrupted CPU use. `None` if the process was idle at the
    /// latest sample.
    computing: Option<u64>,
    /// Latest time at which the process used the CPU or read from disk.
    last_active: u64,
    /// The process has exited.
    pub is_gone: bool,
}

impl Pulse {
    pub(crate) fn beat(&mut self, now: Alive) {
        self.looked = self.looked.max(now.at.0);
        let Some(before) = self.last.replace(now).filter(|before| before.at < now.at) else {
            return;
        };
        let (from, to) = (before.at.0, now.at.0);
        // A process that only waits for requests uses far less than 10% of one CPU.
        let computes = now.cpu_ns.saturating_sub(before.cpu_ns) >= (to - from) / 10;
        let reads = now.read_bytes > before.read_bytes;
        self.computing = computes.then(|| self.computing.unwrap_or(from));
        if computes || reads {
            self.last_active = self.last_active.max(to);
        }
    }

    /// How much of the process is swapped out. `None` before the first sample.
    pub(crate) fn swap_bytes(&self) -> Option<u64> {
        self.last.map(|last| last.swap_bytes)
    }

    /// Whether a pass must be over even though its end was never reported.
    pub(crate) fn is_over(&self, pass: &Record, of: &Loaded) -> bool {
        let began = pass.pass.began;
        if self.is_gone || of.presence == Presence::Gone || !of.is_of_now(began) {
            return true;
        }
        // CPU time doesn't show whether a GPU is still working.
        let list = of.lists.get(pass.list);
        let uses_gpu = list.is_some_and(|list| list.uses_gpu);
        let since = began.0.max(self.last_active);
        !uses_gpu && self.looked.saturating_sub(since) >= SOME_SECONDS
    }

    /// Returns the start of the current stretch of CPU use if it has lasted for the timeout. Any
    /// time before `quiet` is ignored, because the last pass or the load accounts for it.
    fn busy_since(&self, quiet: u64) -> Option<u64> {
        let from = self.computing?.max(quiet);
        (self.looked.saturating_sub(from) >= SOME_SECONDS).then_some(from)
    }
}

impl Sign {
    /// Updates the activity for a pass that began at `at`.
    pub(crate) fn began(sign: Option<Sign>, at: Time) -> Sign {
        match sign {
            Some(sign) if at.0.saturating_sub(sign.last) < SOME_SECONDS => Sign {
                last: sign.last.max(at.0),
                since: sign.since,
            },
            _ => Sign {
                last: at.0,
                since: at.0,
            },
        }
    }
}

/// Returns the state of a running engine and when that state began.
pub(crate) fn state<'a>(
    models: impl Iterator<Item = &'a Loaded> + Clone,
    pulse: &Pulse,
    now: Time,
) -> (EngineState, u64) {
    let that_are = |presence| {
        let models = models.clone();
        models.filter(move |model| model.presence == presence)
    };
    let loaded = || that_are(Presence::Loaded);
    let signs = || loaded().filter_map(|model| model.sign);
    let is_late = |sign: &Sign| now.0.saturating_sub(sign.last) < SOME_SECONDS;
    if let Some(since) = signs().filter(is_late).map(|sign| sign.since).min() {
        return (EngineState::Live, since);
    }
    let open = || {
        loaded().flat_map(|model| {
            let streams = model.streams.iter();
            let last = streams.filter_map(|stream| stream.passes.last());
            let open = last.filter(|pass| pass.end.is_none() && model.is_of_now(pass.pass.began));
            open.map(move |pass| (model, pass))
        })
    };
    let running = open().filter(|(model, pass)| !pulse.is_over(pass, model));
    if let Some(began) = running.map(|(_, pass)| pass.pass.began.0).max() {
        return (EngineState::Working, began);
    }
    // Loading uses the CPU and the disk as well, so check for it before looking at the counters.
    if let Some(since) = that_are(Presence::Loading).map(|model| model.since.0).min() {
        return (EngineState::Loading, since);
    }
    let last = signs().map(|sign| sign.last).max();
    if let Some(last) = last.filter(|_| open().next().is_some()) {
        return (EngineState::Idle, last.max(pulse.last_active));
    }
    let first_load = loaded().map(|model| model.since.0).min();
    let last_gone = that_are(Presence::Gone).map(|model| model.since.0).max();
    let (quiet, since) = match (last, first_load) {
        (Some(last), _) => (EngineState::Idle, last),
        (None, Some(loaded)) => (EngineState::Waiting, loaded),
        (None, None) => (EngineState::NoModel, last_gone.unwrap_or(0)),
    };
    match pulse.busy_since(since) {
        Some(from) => (EngineState::NoPasses, from),
        None => (quiet, since),
    }
}
