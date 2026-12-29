//! Builds a story line by line, and keeps track of the time and the number of compute calls.

use crate::event::{
    AccessedWindow, Begin, DiskInterval, End, Event, FoundLocations, Graph, Location, Model,
    RamSnapshot, UsedExperts,
};
use crate::{EngineActivity, ExpectedEngineState, ExpectedSourceState, UnknownReason};

/// Time from the start of a pass to the start of the next one.
const STEP_NS: u64 = 1_000_000;
/// Duration of a pass, unless [`RecordingBuilder::wait`] makes it longer.
const PASS_NS: u64 = 900_000;
/// An interval ends after this time even if no new pass begins.
const WAIT_NS: u64 = 1_000_000_000;

pub(super) struct RecordingBuilder {
    pub events: Vec<Event>,
    pub engine_states: Vec<ExpectedEngineState>,
    /// Nanoseconds since the start of the recording. While a pass of normal length is running, this
    /// is the time when it began.
    pub at: u64,
    pub call_count: u64,
    /// End of the last pass that has an end event.
    last_pass_end: u64,
    /// End of the last window in which accessed bits were checked.
    last_window_end: u64,
}

impl RecordingBuilder {
    pub(super) fn new() -> RecordingBuilder {
        RecordingBuilder {
            events: Vec::new(),
            engine_states: Vec::new(),
            at: 0,
            call_count: 0,
            last_pass_end: 0,
            last_window_end: 0,
        }
    }

    /// Time of the next line. A line that follows the end of a pass can't have an earlier time.
    pub(super) fn now(&self) -> u64 {
        self.at.max(self.last_pass_end)
    }

    /// Adds the engine state that is expected after the lines so far, and when it began.
    pub(super) fn expect_state(&mut self, activity: EngineActivity, since_ns: u64) {
        self.engine_states.push(ExpectedEngineState {
            // Plus one for the header line.
            line: u64::try_from(self.events.len() + 1).unwrap_or(u64::MAX),
            activity,
            since_ns,
        });
    }

    pub(super) fn model(&mut self, model: Model) {
        let at = self.now();
        self.events.push(Event::Model(Model {
            found_ns: at,
            ..model
        }));
    }

    pub(super) fn graph(&mut self, graph: Graph) {
        self.events.push(Event::Graph(graph));
    }

    /// A memory scan finds these tensor locations.
    pub(super) fn locations_found(&mut self, model: u32, tensors: &[(usize, Location)]) {
        let (at, tensors) = (self.now(), tensors.to_vec());
        self.events
            .push(Event::LocationsFound(FoundLocations { model, at, tensors }));
    }

    pub(super) fn ram(&mut self, ram: RamSnapshot) {
        let at = self.now();
        self.events.push(Event::Ram(RamSnapshot { at, ..ram }));
    }

    /// The engine starts to load the model, for the first time or again.
    pub(super) fn loading(&mut self, model: u32) {
        let at = self.now();
        self.events.push(Event::ModelLoading { model, at });
    }

    pub(super) fn loaded(&mut self, model: u32) {
        let at = self.now();
        self.events.push(Event::ModelLoaded { model, at });
    }

    pub(super) fn unloaded(&mut self, model: u32) {
        let at = self.now();
        self.events.push(Event::ModelUnloaded { model, at });
    }

    /// Counters of the traced process since it started.
    pub(super) fn counters(&mut self, cpu_ns: u64, read_bytes: u64, swap_bytes: u64) {
        self.events.push(Event::Counters {
            at: self.now(),
            cpu_ns,
            read_bytes,
            swap_bytes,
        });
    }

    /// Begins a pass and returns its call number.
    pub(super) fn begin(&mut self, graph: u32, tokens: u32, outputs: u32) -> u64 {
        self.at += STEP_NS;
        self.call_count += 1;
        self.events.push(Event::Begin(Begin {
            call: self.call_count,
            at: self.at,
            graph,
            tokens,
            outputs,
        }));
        self.call_count
    }

    /// Ends a pass. Every [`RecordingBuilder::wait`] since it began makes it longer.
    pub(super) fn end(&mut self, call: u64, experts: Vec<UsedExperts>, rows: Vec<(usize, u64)>) {
        let start = self.events.iter().find_map(|event| match event {
            Event::Begin(begin) if begin.call == call => Some(begin.at),
            _ => None,
        });
        self.last_pass_end = self.at + PASS_NS;
        self.events.push(Event::End(End {
            call,
            ns: self.last_pass_end - start.unwrap_or(self.at),
            experts,
            rows,
            text: None,
        }));
    }

    /// Removes one expert of this set from the end of this pass, as if the event with its number
    /// had been lost.
    pub(super) fn drop_expert(&mut self, call: u64, set: usize) {
        for event in &mut self.events {
            if let Event::End(end) = event
                && end.call == call
            {
                end.experts[set].experts.pop();
                end.experts[set].incomplete = Some(UnknownReason::Lost { events: 1 });
            }
        }
    }

    /// Sets the text of the pass that has just ended.
    pub(super) fn text(&mut self, text: &'static str) {
        if let Some(Event::End(end)) = self.events.last_mut() {
            end.text = Some(text);
        }
    }

    /// Changes the state of a source.
    pub(super) fn source(&mut self, source: &'static str, state: ExpectedSourceState) {
        let at = self.now();
        self.events.push(Event::Source { source, state, at });
    }

    /// Reports lost observations of this source.
    pub(super) fn lost(&mut self, source: &'static str, count: u64) {
        let at = self.now();
        self.events.push(Event::Lost { source, count, at });
    }

    pub(super) fn exited(&mut self) {
        self.events.push(Event::TargetExited { at: self.now() });
    }

    /// Adds an interval that ends now.
    pub(super) fn disk(&mut self, disk: DiskInterval) {
        let at = self.now();
        self.events.push(Event::Disk(DiskInterval { at, ..disk }));
    }

    /// Adds a window from the end of the previous one until now.
    pub(super) fn accessed(&mut self, window: AccessedWindow) {
        let at = self.now();
        let from = std::mem::replace(&mut self.last_window_end, at);
        self.events
            .push(Event::Accessed(AccessedWindow { from, at, ..window }));
    }

    /// Advances the clock until the current interval ends without a new pass.
    pub(super) fn wait(&mut self) {
        self.at += WAIT_NS;
    }
}
