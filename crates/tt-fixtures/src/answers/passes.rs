//! Which passes there are.

use crate::story::{Begin, End, Event, List, Model};

/// A pass, as far as the recording has come.
#[derive(Clone, Copy)]
pub(super) struct Seen<'a> {
    pub begin: &'a Begin,
    pub list: &'a List,
    /// None while it runs, and for ever when an error broke it off.
    pub end: Option<&'a End>,
}

impl Seen<'_> {
    pub(super) fn generates(&self) -> bool {
        self.begin.tokens == self.begin.outputs
    }
}

/// The passes of all schedulers, in the order in which they began.
pub(super) fn all(lines: &[Event]) -> Vec<Seen<'_>> {
    let mut passes = Vec::new();
    for event in lines {
        let Event::Begin(begin) = event else {
            continue;
        };
        let list = lines.iter().find_map(|event| match event {
            Event::List(list) if list.number == begin.list => Some(list),
            _ => None,
        });
        let end = lines.iter().find_map(|event| match event {
            Event::End(end) if end.call == begin.call => Some(end),
            _ => None,
        });
        passes.extend(list.map(|list| Seen { begin, list, end }));
    }
    passes
}

/// The scheduler of a model whose passes count after these lines.
pub(super) fn counted(lines: &[Event], model: &Model) -> u32 {
    let has_begun = |(call, _): &&(u64, u32)| start(lines, *call).is_some();
    let later = model.later.iter().rev().find(has_begun);
    later.map_or(model.scheduler, |(_, scheduler)| *scheduler)
}

/// The line with which a call begins, by its place.
pub(super) fn start(lines: &[Event], call: u64) -> Option<usize> {
    let is_it = |event: &Event| matches!(event, Event::Begin(begin) if begin.call == call);
    lines.iter().position(is_it)
}

/// The passes of one model, without those of a helper that reads the same file.
pub(super) fn of<'a>(lines: &'a [Event], model: &Model) -> Vec<Seen<'a>> {
    of_scheduler(lines, model.number, counted(lines, model))
}

pub(super) fn of_scheduler(lines: &[Event], model: u32, scheduler: u32) -> Vec<Seen<'_>> {
    let mut passes = all(lines);
    passes.retain(|pass| (pass.list.model, pass.list.scheduler) == (model, scheduler));
    passes
}
