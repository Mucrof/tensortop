//! Everything that one picture says about a running model. A session gives it. A test makes it up,
//! and so does whoever wants to try a new look without an engine.

use std::collections::BTreeMap;

use tt_model::{Model, Piece};
use tt_session::{
    After, Engine, EngineState, Facts, FromDisk, Matched, ModelNo, Pass, PassEnd, PassKind, PassNo,
    Run, Session, Source, SourceState, Start, Use, Uses, WorkingSet,
};

use crate::Origin;
use crate::notes::Noted;
use crate::signs::WINDOW;

/// What is known at one moment. The same moment always gives the same picture.
pub struct Moment<'a> {
    pub origin: Origin,
    pub start: Option<&'a Start>,
    pub engine: Engine,
    pub sources: &'a BTreeMap<Source, SourceState>,
    /// How many observations of each source are missing.
    pub losses: &'a BTreeMap<Source, u64>,
    /// The user looks at one pass and does not follow the latest.
    pub paused: bool,
    /// Sentences that do not come from the session. The first is the most important.
    pub notes: Vec<String>,
    /// Nothing more will be observed, so nobody knows what the engine does now.
    pub over: bool,
    /// None when no model is loaded.
    pub model: Option<Loaded<'a>>,
}

/// Answers a question about some pieces of a model.
pub type Ask<'a, Answer> = Box<dyn Fn(&[Piece]) -> Answer + 'a>;

/// Answers a question about what a pass did with the whole model.
pub type AskPass<'a, Answer> = Box<dyn Fn(PassNo) -> Answer + 'a>;

/// A model, and what is known about it at the pass that is shown.
pub struct Loaded<'a> {
    pub model: &'a Model,
    /// The place of this model among the loaded ones, counted from 1, and how many there are.
    pub place: (usize, usize),
    /// None when no pass was seen yet.
    pub pass: Option<&'a Pass>,
    /// The oldest pass that is kept, and the latest.
    pub kept: Option<(PassNo, PassNo)>,
    /// The last passes that generated, up to this one.
    pub window: Total,
    /// The passes that read the same prompt, when this one reads a prompt.
    pub prompt: Option<Total>,
    pub cache_bytes: Option<u64>,
    /// How far the work list of the pass agrees with the model file.
    pub matched: Option<Matched>,
    /// About these pieces together, as it was after the pass that is shown.
    pub facts: Ask<'a, Facts>,
    /// In how many passes of the window any of these pieces was used.
    pub uses: Ask<'a, Uses>,
    /// The pass that is shown, and passes before and behind it, oldest first.
    pub around: Vec<&'a Pass>,
    /// What one of these used, read from the disk, and what was read between it and the next one.
    pub used: AskPass<'a, Use>,
    pub disk: AskPass<'a, Option<FromDisk>>,
    pub afterwards: AskPass<'a, Option<FromDisk>>,
}

/// Several passes together.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Total {
    pub passes: u32,
    pub used: WorkingSet,
}

/// What the user chose to look at.
#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct Choice {
    /// None for the one that most of the work reads.
    pub model: Option<ModelNo>,
    /// None for the latest one.
    pub pass: Option<PassNo>,
}

impl Choice {
    /// The number of the model that is shown, and its place among the loaded ones.
    pub(crate) fn model(self, session: &Session) -> Option<(ModelNo, usize, usize)> {
        let models = session.models();
        let place = models.iter().position(|no| Some(*no) == self.model);
        let place = place.unwrap_or(0);
        Some((*models.get(place)?, place, models.len()))
    }

    /// The pass that is shown: the one that the user chose, as long as it is kept, or the oldest
    /// one after it. Otherwise the latest.
    pub(crate) fn pass(self, session: &Session, model: ModelNo) -> Option<&Pass> {
        match self.pass {
            Some(wanted) => {
                let mut kept = session.passes(model);
                kept.find(|pass| pass.no >= wanted)
                    .or_else(|| session.passes(model).next_back())
            }
            None => latest(session, model),
        }
    }

    /// The model as it was after the pass that is shown.
    fn after<'a>(self, session: &'a Session, model: ModelNo) -> Option<After<'a>> {
        let now = session.now(model);
        let newest = now.and_then(|now| now.pass()).map(|pass| pass.no);
        match self.pass(session, model) {
            Some(pass) if self.pass.is_some() || Some(pass.no) != newest => {
                session.after(model, pass.no)
            }
            _ => now,
        }
    }
}

/// The latest pass of which all is known that somebody will know. Passes follow each other so
/// quickly that one nearly always runs, and what a pass read from the disk is told only when the
/// next one has begun. A pass that takes long is shown while it runs.
fn latest(session: &Session, model: ModelNo) -> Option<&Pass> {
    let mut passes = session.passes(model).rev();
    let last = passes.next()?;
    if session.engine().state != EngineState::Live {
        return Some(last);
    }
    let ended = match last.end {
        PassEnd::Running => passes.next().unwrap_or(last),
        _ => last,
    };
    let told = |pass: &Pass| {
        let after = session.after(model, pass.no);
        let disk = after.and_then(|after| after.disk(&everything(after.model())));
        disk.is_some_and(|disk| !disk.so_far)
    };
    match passes.next() {
        Some(before) if !told(ended) && told(before) => Some(before),
        _ => Some(ended),
    }
}

/// So many passes around the one that is shown are wanted.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Around {
    pub before: usize,
    pub behind: usize,
}

impl Around {
    /// As many as the head can show from the disk.
    pub(crate) fn for_bars(width: u16) -> Around {
        Around {
            before: usize::from(width),
            behind: 0,
        }
    }
}

impl<'a> Moment<'a> {
    pub(crate) fn of(
        session: &'a Session,
        origin: Origin,
        choice: Choice,
        around: Around,
        noted: Noted,
    ) -> Moment<'a> {
        let model = choice.model(session).and_then(|(no, place, of)| {
            let after = choice.after(session, no)?;
            Some(Loaded::of(session, no, (place + 1, of), after, around))
        });
        Moment {
            origin,
            start: session.start(),
            engine: session.engine(),
            sources: session.sources(),
            losses: session.losses(),
            paused: choice.pass.is_some(),
            notes: noted.sentences,
            over: noted.over,
            model,
        }
    }
}

impl<'a> Loaded<'a> {
    fn of(
        session: &'a Session,
        no: ModelNo,
        place: (usize, usize),
        after: After<'a>,
        around: Around,
    ) -> Loaded<'a> {
        let model = after.model();
        let all = everything(model);
        let total = |run: Run| Total {
            passes: run.passes(),
            used: run.working_set(&all),
        };
        let pass = after.pass();
        let reads_prompt = pass.is_some_and(|pass| pass.kind == PassKind::Prompt);
        let window = after.window(WINDOW);
        let mut kept = session.passes(no).map(|pass| pass.no);
        let oldest = kept.next();
        let newest = kept.next_back().or(oldest);
        Loaded {
            model,
            place,
            pass,
            kept: oldest.zip(newest),
            window: total(window.clone()),
            prompt: reads_prompt.then(|| total(after.prompt())),
            cache_bytes: after.cache_bytes(),
            matched: after.matched(),
            facts: Box::new(move |pieces| after.facts(pieces)),
            uses: Box::new(move |pieces| window.uses(pieces)),
            around: pass.map_or(Vec::new(), |pass| passes(session, no, pass.no, around)),
            used: Box::new(move |pass| match session.after(no, pass) {
                Some(after) => after.used(&everything(model)),
                None => Use::No,
            }),
            disk: Box::new(move |pass| session.after(no, pass)?.disk(&everything(model))),
            afterwards: Box::new(move |pass| {
                let after = session.after(no, pass)?;
                after.read_afterwards(&everything(model))
            }),
        }
    }

    /// The passes up to the one that is shown.
    pub(crate) fn up_to_this(&self) -> impl DoubleEndedIterator<Item = &'a Pass> {
        let shown = self.pass.map(|pass| pass.no);
        let around = self.around.iter().copied();
        around.filter(move |pass| Some(pass.no) <= shown)
    }
}

fn passes(session: &Session, model: ModelNo, shown: PassNo, around: Around) -> Vec<&Pass> {
    let before = session.passes(model).rev().filter(|pass| pass.no <= shown);
    let behind = session.passes(model).filter(|pass| pass.no > shown);
    let mut passes: Vec<&Pass> = before.take(around.before.saturating_add(1)).collect();
    passes.reverse();
    passes.extend(behind.take(around.behind));
    passes
}

/// All tensors of a model.
pub fn everything(model: &Model) -> Vec<Piece> {
    model.tensors().map(|(no, _)| Piece::Tensor(no)).collect()
}

#[cfg(test)]
mod tests {
    use tt_session::recording::from_line;

    use super::*;

    /// The second pass takes two seconds. What it read in the first of them is told while it runs,
    /// and the rest only when the third one has begun.
    #[test]
    fn the_latest_pass_is_shown_as_soon_as_all_that_it_read_is_told() {
        let mut session = Session::new(usize::MAX);
        for (line, shown) in [
            (
                r#"{"tensortop":1,"version":"0.1.0","page":4096,"sources":{"tensors":"working","ram":"working","disk":"working"}}"#,
                None,
            ),
            (
                r#"{"model":1,"at":0,"name":"Tiny","architecture":"llama","experts_used":[],"value_experts_used":[],"files":[["tiny.gguf",73728]],"tensors":[["output_norm.weight",0,[1024],0,0,4096]]}"#,
                None,
            ),
            (
                r#"{"list":7,"model":1,"scheduler":1,"reads":[[0,"whole","file"]],"experts":[],"matched":1}"#,
                None,
            ),
            (
                r#"{"begin":1,"at":1000,"list":7,"tokens":1,"outputs":1}"#,
                Some(1),
            ),
            (r#"{"pass":1,"ns":1000,"experts":[],"rows":[]}"#, Some(1)),
            (
                r#"{"begin":2,"at":3000,"list":7,"tokens":1,"outputs":1}"#,
                Some(1),
            ),
            (
                r#"{"disk":[1],"at":2900,"model":1,"read":[],"gone":[],"tables":[]}"#,
                Some(1),
            ),
            (
                r#"{"disk":[2],"at":1000003000,"model":1,"read":[],"gone":[[0,0,1,0]],"tables":[]}"#,
                Some(1),
            ),
            (
                r#"{"pass":2,"ns":2000000000,"experts":[],"rows":[]}"#,
                Some(1),
            ),
            (
                r#"{"begin":3,"at":2000005000,"list":7,"tokens":1,"outputs":1}"#,
                Some(1),
            ),
            (
                r#"{"disk":[2],"at":2000004900,"model":1,"read":[[0,0,1,0]],"gone":[],"tables":[]}"#,
                Some(2),
            ),
        ] {
            let told = from_line(line).unwrap().unwrap();
            session.observe(told).unwrap();
            let latest = latest(&session, ModelNo(1)).map(|pass| pass.no.0);
            assert_eq!(latest, shown, "after {line}");
        }
    }
}
