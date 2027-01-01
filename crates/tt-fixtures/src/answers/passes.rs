//! The passes in a recording.

use crate::event::{Begin, DiskInterval, End, Event, Graph, Model};

/// A pass, as described by the lines so far.
#[derive(Clone, Copy)]
pub(super) struct RecordedPass<'a> {
    pub begin: &'a Begin,
    pub graph: &'a Graph,
    /// None while the pass is running, or if its end was never reported.
    pub end: Option<&'a End>,
    /// Whether it belongs to the generation of text. Otherwise it processes a prompt.
    pub generates: bool,
}

impl RecordedPass<'_> {
    /// Whether every token requests logits.
    fn has_all_outputs(&self) -> bool {
        self.begin.tokens == self.begin.outputs
    }

    pub(super) fn is_in(&self, interval: &DiskInterval) -> bool {
        interval.calls.contains(&self.begin.call)
    }
}

/// The passes of all contexts, in the order in which they began.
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
        let Some(graph) = graph else {
            continue;
        };
        let mut pass = RecordedPass {
            begin,
            graph,
            end,
            generates: false,
        };
        pass.generates = match is_draft(lines, graph.model) {
            true => pass.has_all_outputs() || continues_text(&passes, &pass),
            false => pass.has_all_outputs() && !ends_prompt(&passes, &pass),
        };
        passes.push(pass);
    }
    passes
}

fn is_draft(lines: &[Event], number: u32) -> bool {
    lines.iter().any(
        |event| matches!(event, Event::Model(model) if model.number == number && model.is_draft),
    )
}

/// Whether a pass only processes the last token of a prompt. Then the previous pass on the same
/// context was full and requested no logits. `before` contains all earlier passes.
fn ends_prompt(before: &[RecordedPass], pass: &RecordedPass) -> bool {
    let context = |pass: &RecordedPass| (pass.graph.model, pass.graph.context);
    let before = before.iter().filter(|other| other.begin.tokens > 0);
    let mut before = before.filter(|other| context(other) == context(pass));
    let most_tokens = before.clone().map(|other| other.begin.tokens).max();
    let is_full = |last: &RecordedPass| Some(last.begin.tokens) == most_tokens;
    let previous = before.next_back();
    pass.begin.tokens == 1 && previous.is_some_and(|last| last.begin.outputs == 0 && is_full(last))
}

/// Whether a pass of a draft model processes tokens that the main model has just generated, or drafts
/// for several requests. `before` contains all earlier passes.
fn continues_text(before: &[RecordedPass], pass: &RecordedPass) -> bool {
    let number = pass.graph.model;
    let before = before.iter().filter(|other| other.begin.tokens > 0);
    let mut before: Vec<_> = before.collect();
    let after_last = |found: Option<usize>| found.map_or(0, |last| last + 1);
    let of_draft = |other: &&RecordedPass| other.graph.model == number;
    // The last passes of the main model, and those of the draft model since then.
    let mut draft = before.split_off(after_last(
        before.iter().rposition(|other| !of_draft(other)),
    ));
    let main = before.split_off(after_last(before.iter().rposition(of_draft)));
    draft.push(pass);
    // The draft model repeats the passes of the main model in the same order, but can omit tokens.
    // In no recording, it splits the tokens into other passes.
    let mut left = main.iter();
    let mut repeated = None;
    for repeat in draft {
        let mut next = left.clone();
        repeated = next.find(|main| main.begin.tokens >= repeat.begin.tokens);
        if repeated.is_some() {
            left = next;
        }
    }
    let outputs: u32 = main.iter().map(|main| main.begin.outputs).sum();
    match repeated {
        Some(main) => main.generates,
        None => pass.begin.tokens <= outputs,
    }
}

/// Returns the main context of a model after these lines. Only its passes count.
pub(super) fn main_context(lines: &[Event], model: &Model) -> u32 {
    let has_begun = |(call, _): &&(u64, u32)| start(lines, *call).is_some();
    let later = model.context_changes.iter().rev().find(has_begun);
    later.map_or(model.context, |(_, context)| *context)
}

/// Returns the index of the event with which a call begins.
pub(super) fn start(lines: &[Event], call: u64) -> Option<usize> {
    let is_it = |event: &Event| matches!(event, Event::Begin(begin) if begin.call == call);
    lines.iter().position(is_it)
}

/// The passes of a model, without draft passes on another context.
pub(super) fn passes_of<'a>(lines: &'a [Event], model: &Model) -> Vec<RecordedPass<'a>> {
    of_context(lines, model.number, main_context(lines, model))
}

pub(super) fn of_context(lines: &[Event], model: u32, context: u32) -> Vec<RecordedPass<'_>> {
    let mut passes = all(lines);
    passes.retain(|pass| (pass.graph.model, pass.graph.context) == (model, context));
    passes
}

/// The passes of a model on all contexts, as described by the lines so far, and the draft passes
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
        // The passes that other contexts have run since the previous pass. A pass that began
        // before its context was the main one has none. In no recording, more than 64 of them
        // precede a pass, or the model is unloaded in between.
        let parts = |(index, pass): (usize, &RecordedPass<'a>)| {
            let begin = start(lines, pass.begin.call).unwrap_or(0);
            let context = pass.graph.context;
            let counted = [context, main_context(&lines[..begin], model)];
            let is_main = main_context(&lines[..=begin], model) == context;
            let before = passes[..index].iter().rev();
            let drafts =
                before.take_while(|other| is_main && !counted.contains(&other.graph.context));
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
