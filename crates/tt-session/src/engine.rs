//! What the engine does.

use crate::loaded::{Loaded, Sign};
use crate::passes::Record;
use crate::{Alive, EngineState, Time};

/// After so long a pause the engine is said to idle. Every rule that speaks of some seconds means
/// this time.
pub(crate) const SOME_SECONDS: u64 = 3_000_000_000;

/// What the counters of the target tell.
#[derive(Default, Debug)]
pub(crate) struct Pulse {
    last: Option<Alive>,
    /// The time of the last look at the counters.
    looked: u64,
    /// Since when it computes, or computes or reads, without a break up to the last look.
    computing: Option<u64>,
    active: Option<u64>,
    /// When the time began that the last two looks tell about.
    from: Option<u64>,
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
        self.from = Some(from);
        self.computing = computes.then(|| self.computing.unwrap_or(from));
        self.active = (computes || reads).then(|| self.active.unwrap_or(from));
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
        if self.is_gone || of.gone.is_some() {
            return true;
        }
        // The counters say nothing about the work of a GPU.
        let list = of.lists.get(pass.list);
        let uses_gpu = list.is_some_and(|list| list.uses_gpu);
        let since = pass.pass.began.0.max(self.last_active);
        !uses_gpu && self.looked.saturating_sub(since) >= SOME_SECONDS
    }

    /// Since when the target has computed for some seconds without any sign of a pass.
    fn busy_since(&self, sign: u64) -> Option<u64> {
        let from = self.computing?.max(sign);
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
    let loaded = || models.clone().filter(|model| model.gone.is_none());
    let Some(first) = loaded().map(|model| model.at.0).min() else {
        let gone = models.filter_map(|model| model.gone).map(|(_, at)| at.0);
        let Some(gone) = gone.max() else {
            return (EngineState::NoModel, 0);
        };
        let is_after = pulse.from.is_some_and(|from| from >= gone);
        return match pulse.active {
            Some(active) if is_after => (EngineState::Loading, active.max(gone)),
            _ => (EngineState::NoModel, gone),
        };
    };
    let signs = || loaded().filter_map(|model| model.sign);
    let Some(last) = signs().map(|sign| sign.last).max() else {
        return match pulse.busy_since(first) {
            Some(from) => (EngineState::NoPasses, from),
            None => (EngineState::Waiting, first),
        };
    };
    let is_late = |sign: &Sign| now.0.saturating_sub(sign.last) < SOME_SECONDS;
    if let Some(since) = signs().filter(is_late).map(|sign| sign.since).min() {
        return (EngineState::Live, since);
    }
    let open = || {
        loaded().flat_map(|model| {
            let last = model
                .streams
                .iter()
                .filter_map(|stream| stream.passes.last());
            let open = last.filter(|pass| pass.end.is_none());
            open.map(move |pass| (model, pass))
        })
    };
    let running = open().filter(|(model, pass)| !pulse.is_over(pass, model));
    if let Some(began) = running.map(|(_, pass)| pass.pass.began.0).max() {
        return (EngineState::Working, began);
    }
    if open().next().is_some() {
        return (EngineState::Idle, last.max(pulse.last_active));
    }
    match pulse.busy_since(last) {
        Some(from) => (EngineState::NoPasses, from),
        None => (EngineState::Idle, last),
    }
}
