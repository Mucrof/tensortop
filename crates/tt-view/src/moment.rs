//! Everything that one picture says about a running model. A session gives it. A test makes it up,
//! and so does whoever wants to try a new look without an engine.

use std::cell::RefCell;
use std::collections::BTreeMap;

use tt_model::{Model, Piece};
use tt_session::{
    After, Amount, CallNo, Engine, EngineState, Facts, FromDisk, Matched, ModelNo, OfNoPiece, Pass,
    PassEnd, PassKind, PassNo, Presence, Run, Session, Source, SourceState, Start, Use, Uses,
    WorkingSet,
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
    /// The picture goes to a file or a pipe, so nobody can press a key.
    pub printed: bool,
    /// Sentences that do not come from the session. The first is the most important.
    pub notes: Vec<String>,
    /// Nothing more will be observed, so nobody knows what the engine does now.
    pub over: bool,
    /// Another engine can come when this one has ended.
    pub awaits_next: bool,
    /// Another one has come. It is shown as soon as the user no longer looks back.
    pub has_next: bool,
    /// None as long as nobody has seen a model.
    pub model: Option<Loaded<'a>>,
}

/// Answers a question about some pieces of a model.
pub type Ask<'a, Answer> = Box<dyn Fn(&[Piece]) -> Answer + 'a>;

/// Answers a question about what a pass did with the whole model.
pub type AskPass<'a, Answer> = Box<dyn Fn(PassNo) -> Answer + 'a>;

/// A model, and what is known about it at the pass that is shown.
pub struct Loaded<'a> {
    pub model: &'a Model,
    /// Whether the engine has it now.
    pub presence: Presence,
    /// The place of this model among those that can be shown, counted from 1. These are the ones that
    /// the engine has, or when it has none, those that went away last. None for a model that is only
    /// shown because the user has chosen a pass of it.
    pub place: Option<usize>,
    /// How many models can be shown.
    pub models: usize,
    /// None when no pass was seen yet.
    pub pass: Option<&'a Pass>,
    /// The oldest pass that is kept, and the latest.
    pub kept: Option<(PassNo, PassNo)>,
    /// The last passes that generated, up to this one.
    pub window: Total,
    /// The passes that read the same prompt, when this one reads a prompt.
    pub prompt: Option<Total>,
    pub cache_bytes: Option<u64>,
    /// So many bytes the kernel reads at once where a page of the model's files is missing. None when
    /// nobody knows it.
    pub read_ahead_bytes: Option<u64>,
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
    pub disk: AskPass<'a, Option<ReadByPass>>,
    pub afterwards: AskPass<'a, Option<ReadByPass>>,
}

/// Everything that was read from the disk for a pass, or for all passes that share its numbers, or
/// between two passes.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct ReadByPass {
    /// Of the tensors, together.
    pub of_tensors: FromDisk,
    pub of_none: OfNoPiece,
}

impl ReadByPass {
    /// What was read of the model. A page that came twice counts twice, because it took the time of
    /// two.
    pub fn of_model_bytes(&self) -> u64 {
        // A recording can name any number.
        let again = self.of_none.again_bytes;
        self.of_tensors.read_bytes.saturating_add(again)
    }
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
    /// None for the latest one. Every model counts its own passes, so a number alone would mean
    /// another pass as soon as another model is shown.
    pub pass: Option<(ModelNo, PassNo)>,
}

impl Choice {
    /// What is left of a choice. A session forgets a model some time after it went away, and then
    /// nobody can show the pass of it that was chosen.
    pub(crate) fn as_far_as_known(self, session: &Session) -> Choice {
        let is_known = |(model, _): &(ModelNo, PassNo)| session.model(*model).is_some();
        Choice {
            pass: self.pass.filter(is_known),
            ..self
        }
    }

    /// The model that is shown. That of a chosen pass stays when the engine gives it back.
    pub(crate) fn model(self, session: &Session) -> Option<ModelNo> {
        if let Some((model, _)) = self.pass {
            return Some(model);
        }
        let models = session.models();
        let chosen = self.model.filter(|model| models.contains(model));
        chosen.or(models.first().copied())
    }

    /// The pass that is shown: the one that the user chose, as long as it is kept, or the oldest
    /// one after it. Otherwise the latest.
    pub(crate) fn pass(self, session: &Session, model: ModelNo) -> Option<&Pass> {
        let Some((_, wanted)) = self.pass else {
            return latest(session, model);
        };
        let kept = || session.passes(model);
        find(session, model, wanted)
            .or_else(|| kept().next().filter(|oldest| oldest.no > wanted))
            .or_else(|| kept().next_back())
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

/// A pass that is kept. There can be a hundred thousand of them, so nothing searches through them:
/// their numbers have no gaps.
pub(crate) fn find(session: &Session, model: ModelNo, no: PassNo) -> Option<&Pass> {
    session.after(model, no)?.pass()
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
    pub before: u64,
    pub behind: u64,
}

impl Around {
    /// As many as the head can show from the disk.
    pub(crate) fn for_bars(width: u16) -> Around {
        Around {
            before: u64::from(width),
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
        told: &'a Told,
    ) -> Moment<'a> {
        let model = choice.model(session).and_then(|no| {
            let after = choice.after(session, no)?;
            Some(Loaded::of(session, no, after, around, told))
        });
        Moment {
            origin,
            start: session.start(),
            engine: session.engine(),
            sources: session.sources(),
            losses: session.losses(),
            paused: choice.pass.is_some(),
            printed: false,
            notes: noted.sentences,
            over: noted.over,
            awaits_next: noted.awaits_next,
            has_next: false,
            model,
        }
    }
}

impl<'a> Loaded<'a> {
    fn of(
        session: &'a Session,
        no: ModelNo,
        after: After<'a>,
        around: Around,
        told: &'a Told,
    ) -> Loaded<'a> {
        let model = after.model();
        let models = session.models();
        let place = models.iter().position(|loaded| *loaded == no);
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
        let around = pass.map_or(Vec::new(), |pass| passes(session, no, pass.no, around));
        if let Some(first) = around.first() {
            told.forget_before(first);
        }
        Loaded {
            model,
            presence: session.presence(no).unwrap_or(Presence::Gone),
            place: place.map(|place| place + 1),
            models: models.len(),
            pass,
            kept: oldest.zip(newest),
            window: total(window.clone()),
            prompt: reads_prompt.then(|| total(after.prompt())),
            cache_bytes: after.cache_bytes(),
            read_ahead_bytes: after.read_ahead_bytes(),
            matched: after.matched(),
            facts: Box::new(move |pieces| after.facts(pieces)),
            uses: Box::new(move |pieces| window.uses(pieces)),
            around,
            used: Box::new(move |pass| match session.after(no, pass) {
                Some(after) => after.used(&everything(model)),
                None => Use::No,
            }),
            disk: Box::new(move |pass| told.disk(session.after(no, pass)?)),
            afterwards: Box::new(move |pass| {
                let after = session.after(no, pass)?;
                Some(ReadByPass {
                    of_tensors: after.read_afterwards(&everything(model))?,
                    of_none: after.read_of_no_piece_afterwards()?,
                })
            }),
        }
    }

    /// Whether other models can be shown.
    pub(crate) fn has_others(&self) -> bool {
        self.models > usize::from(self.place.is_some())
    }

    /// The passes up to the one that is shown.
    pub(crate) fn up_to_this(&self) -> impl DoubleEndedIterator<Item = &'a Pass> {
        let shown = self.pass.map(|pass| pass.no);
        let around = self.around.iter().copied();
        around.filter(move |pass| Some(pass.no) <= shown)
    }
}

fn passes(session: &Session, model: ModelNo, shown: PassNo, around: Around) -> Vec<&Pass> {
    let first = shown.0.saturating_sub(around.before);
    let last = shown.0.saturating_add(around.behind);
    let numbers = (first..=last).map(PassNo);
    numbers.filter_map(|no| find(session, model, no)).collect()
}

/// What passes read from the disk. A picture shows hundreds of them, and the session has to count for
/// each. So an answer that cannot change any more is kept, also when the session has forgotten what
/// it rests on.
#[derive(Default, Debug)]
pub(crate) struct Told(RefCell<BTreeMap<CallNo, ReadByPass>>);

impl Told {
    fn disk(&self, after: After) -> Option<ReadByPass> {
        let pass = after.pass()?;
        let told = self.0.borrow().get(&pass.call).copied();
        if told.is_some() {
            return told;
        }
        let read = ReadByPass {
            of_tensors: after.disk(&everything(after.model()))?,
            of_none: after.read_of_no_piece()?,
        };
        let has_ended = matches!(pass.end, PassEnd::Took { .. });
        // Another pass that ran at the same time can still tell what it used.
        let is_known = matches!(read.of_tensors.used, Amount::Exactly(_));
        if has_ended && !read.of_tensors.so_far && is_known {
            self.0.borrow_mut().insert(pass.call, read);
        }
        Some(read)
    }

    /// Only the passes from this one on are shown now.
    fn forget_before(&self, pass: &Pass) {
        let mut told = self.0.borrow_mut();
        *told = told.split_off(&pass.call);
    }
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

    /// The first pass is broken off, and the last thing that it read is told after that. The second
    /// one runs together with a pass of another scheduler, which has read the other expert.
    #[test]
    fn what_a_pass_has_read_is_remembered_when_it_cannot_change_any_more() {
        let (mut session, told) = (Session::new(usize::MAX), Told::default());
        for line in [
            r#"{"tensortop":1,"version":"0.1.0","page":4096,"sources":{"tensors":"working","ram":"working","disk":"working"}}"#,
            r#"{"model":1,"at":0,"name":"Tiny","architecture":"llama","experts_used":[1],"value_experts_used":[],"files":[["tiny.gguf",8192]],"tensors":[["blk.0.ffn_up_exps.weight",0,[1024,1,2],0,0,8192]]}"#,
            r#"{"list":1,"model":1,"scheduler":1,"reads":[[0,"experts","file"]],"experts":[[0,1]],"matched":1}"#,
            r#"{"list":2,"model":1,"scheduler":2,"reads":[[0,"experts","file"]],"experts":[[0,1]],"matched":1}"#,
            r#"{"begin":1,"at":1000,"list":1,"tokens":1,"outputs":1}"#,
            r#"{"disk":[1],"at":2000,"model":1,"read":[],"gone":[],"tables":[]}"#,
            r#"{"begin":2,"at":3000,"list":1,"tokens":1,"outputs":1}"#,
            r#"{"disk":[1],"at":2900,"model":1,"read":[[0,0,1,0]],"gone":[],"tables":[]}"#,
            r#"{"disk":[2],"at":3900,"model":1,"read":[],"gone":[],"tables":[]}"#,
            r#"{"begin":3,"at":4000,"list":2,"tokens":1,"outputs":1}"#,
            r#"{"pass":2,"ns":2000,"experts":[[0]],"rows":[]}"#,
            r#"{"disk":[2,3],"at":5000,"model":1,"read":[[0,1,1,0]],"gone":[],"tables":[]}"#,
            r#"{"pass":3,"ns":2000,"experts":[[1]],"rows":[]}"#,
        ] {
            session.observe(from_line(line).unwrap().unwrap()).unwrap();
            for no in [PassNo(1), PassNo(2)] {
                if let Some(after) = session.after(ModelNo(1), no) {
                    let of_tensors = after.disk(&everything(after.model()));
                    let read = told.disk(after);
                    let of_none = read.map(|read| read.of_none);
                    let read = read.map(|read| read.of_tensors);
                    assert_eq!(read, of_tensors, "{no:?} after {line}");
                    assert_eq!(of_none, after.read_of_no_piece(), "{no:?} after {line}");
                }
            }
        }
        assert_eq!(told.0.borrow().len(), 1);
    }
}
