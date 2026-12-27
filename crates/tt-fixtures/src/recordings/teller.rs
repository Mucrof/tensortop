//! Tells a story line by line, and keeps the clock and the count of the compute calls.

use crate::story::{Begin, Chosen, Disk, End, Event, Home, List, Model, Placed, Ram};
use crate::{Doing, MadeEngine, MadeState, Why};

/// The time from the start of a pass to the start of the next one.
const STEP_NS: u64 = 1_000_000;
/// The time from the start of a pass to its end, when nobody waits in between.
const PASS_NS: u64 = 900_000;
/// After this time without a new pass the period ends all the same.
const WAIT_NS: u64 = 1_000_000_000;

pub(super) struct Teller {
    pub story: Vec<Event>,
    pub engine: Vec<MadeEngine>,
    /// Nanoseconds since the recording began. While a pass runs that takes no longer than others, this
    /// is its start.
    pub at: u64,
    pub calls: u64,
    /// When the last pass ended that has an end.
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

    /// The time of a line. What is told behind the end of a pass did not happen before it.
    pub(super) fn now(&self) -> u64 {
        self.at.max(self.ended)
    }

    /// What has to be known about the engine from the lines so far: what it does, and since when.
    pub(super) fn does(&mut self, does: Doing, since_ns: u64) {
        self.engine.push(MadeEngine {
            // The recording has one line before the story begins.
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

    /// Somebody sees where the engine keeps these tensors.
    pub(super) fn placed(&mut self, model: u32, tensors: &[(usize, Home)]) {
        let (at, tensors) = (self.now(), tensors.to_vec());
        self.story
            .push(Event::Placed(Placed { model, at, tensors }));
    }

    pub(super) fn ram(&mut self, ram: Ram) {
        let at = self.now();
        self.story.push(Event::Ram(Ram { at, ..ram }));
    }

    /// The engine reads the model in, for the first time or again.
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

    /// The counters of the target since its start.
    pub(super) fn alive(&mut self, cpu_ns: u64, read_bytes: u64, swap_bytes: u64) {
        self.story.push(Event::Alive {
            at: self.now(),
            cpu_ns,
            read_bytes,
            swap_bytes,
        });
    }

    /// The start of a pass. Gives its number.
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

    /// The end of a pass. With every wait since its start it took longer.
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

    /// One expert of this set was used in this pass, but nobody has seen it.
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

    /// The words that the pass which has just ended has processed.
    pub(super) fn text(&mut self, text: &'static str) {
        if let Some(Event::End(end)) = self.story.last_mut() {
            end.text = Some(text);
        }
    }

    /// The state of a source changes.
    pub(super) fn source(&mut self, source: &'static str, state: MadeState) {
        let at = self.now();
        self.story.push(Event::Source { source, state, at });
    }

    /// Observations of this source are missing.
    pub(super) fn lose(&mut self, source: &'static str, count: u64) {
        let at = self.now();
        self.story.push(Event::Lost { source, count, at });
    }

    pub(super) fn ended(&mut self) {
        self.story.push(Event::TargetGone { at: self.now() });
    }

    /// A period that ends now.
    pub(super) fn disk(&mut self, disk: Disk) {
        let at = self.now();
        self.story.push(Event::Disk(Disk { at, ..disk }));
    }

    /// No pass begins for so long that a period ends without one.
    pub(super) fn wait(&mut self) {
        self.at += WAIT_NS;
    }
}
