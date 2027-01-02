//! Derives the engine's state (idle, loading, working, ...) from its passes and process counters.

use crate::model_state::{ModelState, PassActivity};
use crate::passes::PassRecord;
use crate::{EngineState, LoadState, Pass, PassKind, ProcessCounters, Time};

/// Timeout for all activity checks. An engine that hasn't started a pass for this long counts as
/// idle.
pub(crate) const IDLE_TIMEOUT_NS: u64 = 3_000_000_000;

/// CPU and disk activity of the target process, derived from its counters.
#[derive(Default, Debug)]
pub(crate) struct ProcessActivity {
    last_counters: Option<ProcessCounters>,
    /// Time of the latest sample.
    sampled_at: u64,
    /// Start of the current stretch of uninterrupted CPU use. `None` if the process was idle at the
    /// latest sample.
    busy_since: Option<u64>,
    /// Latest time at which the process used the CPU or read from disk.
    last_active: u64,
    /// The process has exited.
    pub has_exited: bool,
}

impl ProcessActivity {
    pub(crate) fn update(&mut self, now: ProcessCounters) {
        self.sampled_at = self.sampled_at.max(now.at.0);
        let Some(before) = self
            .last_counters
            .replace(now)
            .filter(|before| before.at < now.at)
        else {
            return;
        };
        let (from, to) = (before.at.0, now.at.0);
        // A process that only waits for requests uses far less than 10% of one CPU.
        let computes = now.cpu_ns.saturating_sub(before.cpu_ns) >= (to - from) / 10;
        let reads = now.read_bytes > before.read_bytes;
        self.busy_since = computes.then(|| self.busy_since.unwrap_or(from));
        if computes || reads {
            self.last_active = self.last_active.max(to);
        }
    }

    /// How much of the process is swapped out. `None` before the first sample.
    pub(crate) fn swap_bytes(&self) -> Option<u64> {
        self.last_counters.map(|last| last.swap_bytes)
    }

    /// Whether a pass must be over even though its end was never reported.
    pub(crate) fn is_abandoned(&self, pass: &PassRecord, model: &ModelState) -> bool {
        let start = pass.pass.began;
        if self.has_exited
            || model.load_state == LoadState::Unloaded
            || !model.is_current_load(start)
        {
            return true;
        }
        // CPU time doesn't show whether a GPU is still working.
        let graph = model.graphs.get(pass.graph);
        let may_wait_for_gpu = graph.is_some_and(|graph| graph.may_wait_for_gpu);
        let since = start.0.max(self.last_active);
        !may_wait_for_gpu && self.sampled_at.saturating_sub(since) >= IDLE_TIMEOUT_NS
    }

    /// Returns the start of the current stretch of CPU use if it has lasted for the timeout. Any
    /// time before `max_gap` is ignored, because the last pass or the load accounts for it.
    fn busy_start(&self, max_gap: u64) -> Option<u64> {
        let from = self.busy_since?.max(max_gap);
        (self.sampled_at.saturating_sub(from) >= IDLE_TIMEOUT_NS).then_some(from)
    }
}

impl PassActivity {
    /// Updates the activity for a pass that began at `at`.
    pub(crate) fn pass_started(activity: Option<PassActivity>, at: Time) -> PassActivity {
        match activity {
            Some(activity) if at.0.saturating_sub(activity.last_event) < IDLE_TIMEOUT_NS => {
                PassActivity {
                    last_event: activity.last_event.max(at.0),
                    since: activity.since,
                }
            }
            _ => PassActivity {
                last_event: at.0,
                since: at.0,
            },
        }
    }
}

/// Returns the state of a running engine and when that state began.
pub(crate) fn engine_state<'a>(
    models: impl Iterator<Item = &'a ModelState> + Clone,
    pulse: &ProcessActivity,
    now: Time,
) -> (EngineState, u64) {
    let models_in = |load_state| {
        let models = models.clone();
        models.filter(move |model| model.load_state == load_state)
    };
    let last_unload = models_in(LoadState::Unloaded);
    let last_unload = last_unload.map(|model| model.state_since.0).max();
    let has_text_model = models_in(LoadState::Loaded).any(|model| !model.model.is_encoder());
    // It can't always be detected that the engine has unloaded an encoder. If it has unloaded another
    // model since the last pass of the encoder, and no text model is left, both are gone.
    let is_gone = |activity: PassActivity| {
        !has_text_model && last_unload.is_some_and(|unload| unload >= activity.last_event)
    };
    let loaded = || {
        let loaded = models_in(LoadState::Loaded);
        loaded.filter(|model| !model.pass_activity.is_some_and(is_gone))
    };
    let activities = || loaded().filter_map(|model| model.pass_activity);
    let is_late =
        |activity: &PassActivity| now.0.saturating_sub(activity.last_event) < IDLE_TIMEOUT_NS;
    if let Some(since) = activities()
        .filter(is_late)
        .map(|activity| activity.since)
        .min()
    {
        return (EngineState::Live, since);
    }
    let open = || {
        loaded().flat_map(|model| {
            let contexts = model.contexts.iter();
            let last = contexts.filter_map(|context| context.passes.last());
            let open =
                last.filter(|pass| pass.end.is_none() && model.is_current_load(pass.pass.began));
            open.map(move |pass| (model, pass))
        })
    };
    let running = open().filter(|(model, pass)| !pulse.is_abandoned(pass, model));
    let encodes = |pass: &Pass| matches!(pass.kind, PassKind::Image | PassKind::Audio);
    let running = running.map(|(_, pass)| (pass.pass.began.0, encodes(&pass.pass)));
    if let Some((start, encodes)) = running.max() {
        let state = match encodes {
            true => EngineState::Encoding,
            false => EngineState::Working,
        };
        return (state, start);
    }
    // Loading uses the CPU and the disk as well, so check for it before looking at the counters.
    if let Some(since) = models_in(LoadState::Loading)
        .map(|model| model.state_since.0)
        .min()
    {
        return (EngineState::Loading, since);
    }
    let last = activities().map(|activity| activity.last_event).max();
    if let Some(last) = last.filter(|_| open().next().is_some()) {
        return (EngineState::Idle, last.max(pulse.last_active));
    }
    // An encoder for images or audio only runs if a request contains some.
    let first_load = loaded().filter(|model| !model.model.is_encoder());
    let first_load = first_load.map(|model| model.state_since.0).min();
    let (idle_state, since) = match (last, first_load) {
        (Some(last), _) => (EngineState::Idle, last),
        (None, Some(loaded)) => (EngineState::Waiting, loaded),
        (None, None) => (EngineState::NoModel, last_unload.unwrap_or(0)),
    };
    match pulse.busy_start(since) {
        Some(from) => (EngineState::NoPasses, from),
        None => (idle_state, since),
    }
}
