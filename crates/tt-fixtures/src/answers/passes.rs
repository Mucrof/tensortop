//! The passes in a recording.

use crate::event::{Begin, DiskInterval, End, Event, Graph, Model};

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

    pub(super) fn is_in(&self, interval: &DiskInterval) -> bool {
        interval.calls.contains(&self.begin.call)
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

/// The passes of a model, without draft passes on another scheduler.
pub(super) fn passes_of<'a>(lines: &'a [Event], model: &Model) -> Vec<RecordedPass<'a>> {
    of_scheduler(lines, model.number, main_scheduler(lines, model))
}

pub(super) fn of_scheduler(lines: &[Event], model: u32, scheduler: u32) -> Vec<RecordedPass<'_>> {
    let mut passes = all(lines);
    passes.retain(|pass| (pass.graph.model, pass.graph.scheduler) == (model, scheduler));
    passes
}

/// The passes of a model on all schedulers, as described by the lines so far, and the draft passes
/// that are a part of each of them.
pub(super) struct Parts<'a> {
    /// For each pass, in the order in which they began: its draft passes, latest first, and the pass
    /// itself.
    parts: Vec<Vec<RecordedPass<'a>>>,
}

impl<'a> Parts<'a> {
    pub(super) fn new(lines: &'a [Event], model: &Model) -> Parts<'a> {
        let mut passes = all(lines);
        passes.retain(|pass| pass.graph.model == model.number);
        // The passes that other schedulers have run since the previous pass. A pass that began
        // before its scheduler was the main one has none. In no recording, more than 64 of them
        // precede a pass, or the model is unloaded in between.
        let parts = |(index, pass): (usize, &RecordedPass<'a>)| {
            let begin = start(lines, pass.begin.call).unwrap_or(0);
            let scheduler = pass.graph.scheduler;
            let counted = [scheduler, main_scheduler(&lines[..begin], model)];
            let is_main = main_scheduler(&lines[..=begin], model) == scheduler;
            let before = passes[..index].iter().rev();
            let drafts =
                before.take_while(|other| is_main && !counted.contains(&other.graph.scheduler));
            drafts.chain([pass]).copied().collect()
        };
        Parts {
            parts: passes.iter().enumerate().map(parts).collect(),
        }
    }

    pub(super) fn of(&self, pass: &RecordedPass) -> &[RecordedPass<'a>] {
        let is_it = |parts: &&Vec<RecordedPass>| last_call(parts) == Some(pass.begin.call);
        self.parts.iter().find(is_it).map_or(&[], Vec::as_slice)
    }

    /// The parts of several passes.
    pub(super) fn of_all(&self, passes: &[RecordedPass]) -> Vec<RecordedPass<'a>> {
        passes
            .iter()
            .flat_map(|pass| self.of(pass))
            .copied()
            .collect()
    }

    /// The passes that can have used what was read in an interval: those that ran in it, and all
    /// parts of a queried pass if one of them did.
    pub(super) fn users(
        &self,
        interval: &DiskInterval,
        queried: &[RecordedPass],
    ) -> Vec<RecordedPass<'a>> {
        let queried = queried.iter().map(|pass| self.of(pass));
        let queried = queried.filter(|parts| parts.iter().any(|part| part.is_in(interval)));
        let calls: Vec<u64> = queried.flatten().map(|part| part.begin.call).collect();
        let passes = self.parts.iter().filter_map(|parts| parts.last());
        let passes = passes.filter(|pass| pass.is_in(interval) || calls.contains(&pass.begin.call));
        passes.copied().collect()
    }
}

/// The call with which a pass begins, given its parts.
fn last_call(parts: &[RecordedPass]) -> Option<u64> {
    parts.last().map(|pass| pass.begin.call)
}
