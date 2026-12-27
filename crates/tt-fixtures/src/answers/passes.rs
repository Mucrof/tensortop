//! The passes in a recording.

use crate::event::{Begin, End, Event, Graph, Model};

/// A pass, as described by the lines so far.
#[derive(Clone, Copy)]
pub(super) struct RecordedPass<'a> {
    pub begin: &'a Begin,
    pub graph: &'a Graph,
    /// None while the pass is running, or if its end was never reported.
    pub end: Option<&'a End>,
}

impl RecordedPass<'_> {
    pub(super) fn generates(&self) -> bool {
        self.begin.tokens == self.begin.outputs
    }
}

/// The passes of all schedulers, in the order in which they began.
pub(super) fn all(lines: &[Event]) -> Vec<RecordedPass<'_>> {
    let mut passes = Vec::new();
    for event in lines {
        let Event::Begin(begin) = event else {
            continue;
        };
        let graph = lines.iter().find_map(|event| match event {
            Event::Graph(graph) if graph.number == begin.graph => Some(graph),
            _ => None,
        });
        let end = lines.iter().find_map(|event| match event {
            Event::End(end) if end.call == begin.call => Some(end),
            _ => None,
        });
        passes.extend(graph.map(|graph| RecordedPass { begin, graph, end }));
    }
    passes
}

/// Returns the main scheduler of a model after these lines. Only its passes count.
pub(super) fn main_scheduler(lines: &[Event], model: &Model) -> u32 {
    let has_begun = |(call, _): &&(u64, u32)| start(lines, *call).is_some();
    let later = model.scheduler_changes.iter().rev().find(has_begun);
    later.map_or(model.scheduler, |(_, scheduler)| *scheduler)
}

/// Returns the index of the event with which a call begins.
pub(super) fn start(lines: &[Event], call: u64) -> Option<usize> {
    let is_it = |event: &Event| matches!(event, Event::Begin(begin) if begin.call == call);
    lines.iter().position(is_it)
}

/// The passes of a model, without those of a helper that reads the same file.
pub(super) fn passes_of<'a>(lines: &'a [Event], model: &Model) -> Vec<RecordedPass<'a>> {
    of_scheduler(lines, model.number, main_scheduler(lines, model))
}

pub(super) fn of_scheduler(lines: &[Event], model: u32, scheduler: u32) -> Vec<RecordedPass<'_>> {
    let mut passes = all(lines);
    passes.retain(|pass| (pass.graph.model, pass.graph.scheduler) == (model, scheduler));
    passes
}
