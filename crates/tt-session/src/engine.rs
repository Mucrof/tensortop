//! What the engine does.

use crate::loaded::{Loaded, Sign};
use crate::passes::Record;
use crate::{Alive, EngineState, Presence, Time};

/// After so long a pause the engine is said to idle. Every rule that speaks of some seconds means
/// this time.
pub(crate) const SOME_SECONDS: u64 = 3_000_000_000;

/// What the counters of the target tell.
#[derive(Default, Debug)]
pub(crate) struct Pulse {
    last: Option<Alive>,
    /// The time of the last look at the counters.
    looked: u64,
    /// Since when it computes without a break up to the last look.
    computing: Option<u64>,
    /// The last time at which it was seen to compute or to read.
    last_active: u64,
    /// The target has ended.
    pub is_gone: bool,
}

impl Pulse {
    pub(crate) fn beat(&mut self, now: Alive) {
        self.looked = self.looked.max(now.at.0);
        let Some(before) = self.last.replace(now).filter(|before| before.at < now.at) else {
            return;
        };
        let (from, to) = (before.at.0, now.at.0);
        // A tenth of the time of one processor is more than an engine needs that only waits.
        let computes = now.cpu_ns.saturating_sub(before.cpu_ns) >= (to - from) / 10;
        let reads = now.read_bytes > before.read_bytes;
        self.computing = computes.then(|| self.computing.unwrap_or(from));
        if computes || reads {
            self.last_active = self.last_active.max(to);
        }
    }

    /// How much of the target is swapped out. None before anybody has looked.
    pub(crate) fn swap_bytes(&self) -> Option<u64> {
        self.last.map(|last| last.swap_bytes)
    }

    /// Whether a pass cannot be running any more, although nobody saw its end.
    pub(crate) fn is_over(&self, pass: &Record, of: &Loaded) -> bool {
        let began = pass.pass.began;
        if self.is_gone || of.presence == Presence::Gone || !of.is_of_now(began) {
            return true;
        }
        // The counters say nothing about the work of a GPU.
        let list = of.lists.get(pass.list);
        let uses_gpu = list.is_some_and(|list| list.uses_gpu);
        let since = began.0.max(self.last_active);
        !uses_gpu && self.looked.saturating_sub(since) >= SOME_SECONDS
    }

    /// Since when the target has computed for some seconds, when nothing since this time explains it.
    fn busy_since(&self, quiet: u64) -> Option<u64> {
        let from = self.computing?.max(quiet);
        (self.looked.saturating_sub(from) >= SOME_SECONDS).then_some(from)
    }
}

impl Sign {
    /// After one more pass that began.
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

/// The state while the target runs, and since when.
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
    // While it loads, it computes and reads, so this comes before what the counters tell.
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
