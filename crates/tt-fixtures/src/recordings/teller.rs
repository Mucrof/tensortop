//! Builds a story line by line, and keeps track of the time and the number of compute calls.

use crate::story::{Begin, Chosen, Disk, End, Event, Home, List, Model, Placed, Ram};
use crate::{Doing, MadeEngine, MadeState, Why};

/// Time from the start of a pass to the start of the next one.
const STEP_NS: u64 = 1_000_000;
/// Duration of a pass, unless [`Teller::wait`] makes it longer.
const PASS_NS: u64 = 900_000;
/// An interval ends after this time even if no new pass begins.
const WAIT_NS: u64 = 1_000_000_000;

pub(super) struct Teller {
    pub story: Vec<Event>,
    pub engine: Vec<MadeEngine>,
    /// Nanoseconds since the start of the recording. While a pass of normal length is running, this
    /// is the time when it began.
    pub at: u64,
    pub calls: u64,
    /// End of the last pass that has an end event.
    ended: u64,
}

impl Teller {
    pub(super) fn new() -> Teller {
        Teller {
            story: Vec::new(),
            engine: Vec::new(),
            at: 0,
            calls: 0,
            ended: 0,
        }
    }

    /// Time of the next line. A line that follows the end of a pass can't have an earlier time.
    pub(super) fn now(&self) -> u64 {
        self.at.max(self.ended)
    }

    /// Adds the engine state that is expected after the lines so far, and when it began.
    pub(super) fn does(&mut self, does: Doing, since_ns: u64) {
        self.engine.push(MadeEngine {
            // Plus one for the header line.
            line: u64::try_from(self.story.len() + 1).unwrap_or(u64::MAX),
            does,
            since_ns,
        });
    }

    pub(super) fn model(&mut self, model: Model) {
        let at = self.now();
        self.story.push(Event::Model(Model { at, ..model }));
    }

    pub(super) fn list(&mut self, list: List) {
        self.story.push(Event::List(list));
    }

    /// A memory scan finds these tensor locations.
    pub(super) fn placed(&mut self, model: u32, tensors: &[(usize, Home)]) {
        let (at, tensors) = (self.now(), tensors.to_vec());
        self.story
            .push(Event::Placed(Placed { model, at, tensors }));
    }

    pub(super) fn ram(&mut self, ram: Ram) {
        let at = self.now();
        self.story.push(Event::Ram(Ram { at, ..ram }));
    }

    /// The engine starts to load the model, for the first time or again.
    pub(super) fn loading(&mut self, model: u32) {
        let at = self.now();
        self.story.push(Event::ModelLoading { model, at });
    }

    pub(super) fn loaded(&mut self, model: u32) {
        let at = self.now();
        self.story.push(Event::ModelLoaded { model, at });
    }

    pub(super) fn gone(&mut self, model: u32) {
        let at = self.now();
        self.story.push(Event::ModelGone { model, at });
    }

    /// Counters of the traced process since it started.
    pub(super) fn alive(&mut self, cpu_ns: u64, read_bytes: u64, swap_bytes: u64) {
        self.story.push(Event::Alive {
            at: self.now(),
            cpu_ns,
            read_bytes,
            swap_bytes,
        });
    }

    /// Begins a pass and returns its call number.
    pub(super) fn begin(&mut self, list: u32, tokens: u32, outputs: u32) -> u64 {
        self.at += STEP_NS;
        self.calls += 1;
        self.story.push(Event::Begin(Begin {
            call: self.calls,
            at: self.at,
            list,
            tokens,
            outputs,
        }));
        self.calls
    }

    /// Ends a pass. Every [`Teller::wait`] since it began makes it longer.
    pub(super) fn end(&mut self, call: u64, experts: Vec<Chosen>, rows: Vec<(usize, u64)>) {
        let began = self.story.iter().find_map(|event| match event {
            Event::Begin(begin) if begin.call == call => Some(begin.at),
            _ => None,
        });
        self.ended = self.at + PASS_NS;
        self.story.push(Event::End(End {
            call,
            ns: self.ended - began.unwrap_or(self.at),
            experts,
            rows,
            text: None,
        }));
    }

    /// Removes one expert of this set from the end of this pass, as if the event with its number
    /// had been lost.
    pub(super) fn miss(&mut self, call: u64, set: usize) {
        for event in &mut self.story {
            if let Event::End(end) = event
                && end.call == call
            {
                end.experts[set].seen.pop();
                end.experts[set].missing = Some(Why::Lost { records: 1 });
            }
        }
    }

    /// Sets the text of the pass that has just ended.
    pub(super) fn text(&mut self, text: &'static str) {
        if let Some(Event::End(end)) = self.story.last_mut() {
            end.text = Some(text);
        }
    }

    /// Changes the state of a source.
    pub(super) fn source(&mut self, source: &'static str, state: MadeState) {
        let at = self.now();
        self.story.push(Event::Source { source, state, at });
    }

    /// Reports lost observations of this source.
    pub(super) fn lose(&mut self, source: &'static str, count: u64) {
        let at = self.now();
        self.story.push(Event::Lost { source, count, at });
    }

    pub(super) fn ended(&mut self) {
        self.story.push(Event::TargetGone { at: self.now() });
    }

    /// Adds an interval that ends now.
    pub(super) fn disk(&mut self, disk: Disk) {
        let at = self.now();
        self.story.push(Event::Disk(Disk { at, ..disk }));
    }

    /// Advances the clock until the current interval ends without a new pass.
    pub(super) fn wait(&mut self) {
        self.at += WAIT_NS;
    }
}
