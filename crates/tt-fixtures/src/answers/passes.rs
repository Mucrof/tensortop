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

/// The passes of one model, without those of a helper that reads the same file.
pub(super) fn of<'a>(lines: &'a [Event], model: &Model) -> Vec<Seen<'a>> {
    let mut passes = all(lines);
    passes.retain(|pass| pass.list.model == model.number && pass.list.scheduler == model.scheduler);
    passes
}
