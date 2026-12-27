//! The data from which one picture of a running model is drawn. It normally comes from a session.
//! Tests and examples fill it with synthetic data, so a new design can be tried without an engine.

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

/// The input for one picture. The same input always produces the same picture.
pub struct Moment<'a> {
    pub origin: Origin,
    pub start: Option<&'a Start>,
    pub engine: Engine,
    pub sources: &'a BTreeMap<Source, SourceState>,
    /// Number of lost observations per source.
    pub losses: &'a BTreeMap<Source, u64>,
    /// The user has selected a pass, so the screen stays on it instead of showing the latest one.
    pub paused: bool,
    /// The picture is written to a file or a pipe, so key hints make no sense.
    pub printed: bool,
    /// Messages that don't come from the session, most important first.
    pub notes: Vec<String>,
    /// No more observations will arrive, so the current state of the engine is unknown.
    pub over: bool,
    /// Another engine may follow after this one has exited.
    pub awaits_next: bool,
    /// Another engine has started. The screen switches to it once the user returns to the latest
    /// pass.
    pub has_next: bool,
    /// `None` until a model has been found.
    pub model: Option<Loaded<'a>>,
}

/// A query about some pieces of the model, taken together.
pub type Ask<'a, Answer> = Box<dyn Fn(&[Piece]) -> Answer + 'a>;

/// A query about one pass and all tensors of the model.
pub type AskPass<'a, Answer> = Box<dyn Fn(PassNo) -> Answer + 'a>;

/// A model, and what is known about it as of the shown pass.
pub struct Loaded<'a> {
    pub model: &'a Model,
    /// Whether the engine has the model loaded right now, no matter which pass is shown.
    pub presence: Presence,
    /// Position of this model among those that the user can switch between, counted from 1. These
    /// are the loaded models or, if there are none, the ones that were unloaded last. `None` for a
    /// model that is only shown because one of its passes is selected.
    pub place: Option<usize>,
    /// Number of models that the user can switch between.
    pub models: usize,
    /// `None` if there hasn't been a pass yet.
    pub pass: Option<&'a Pass>,
    /// The oldest and the latest pass that the session still keeps.
    pub kept: Option<(PassNo, PassNo)>,
    /// The last generating passes up to this one.
    pub window: Total,
    /// The passes that processed the same prompt, up to this one. `None` if this pass generates
    /// text.
    pub prompt: Option<Total>,
    pub cache_bytes: Option<u64>,
    /// How many bytes the kernel reads at once if a page of the model files is missing. `None` if
    /// unknown.
    pub read_ahead_bytes: Option<u64>,
    /// How well the compute graph of the pass matches the model file.
    pub matched: Option<Matched>,
    /// The state after the shown pass.
    pub facts: Ask<'a, Facts>,
    /// How many passes of the window used any of the pieces.
    pub uses: Ask<'a, Uses>,
    /// The shown pass and its neighbors, oldest first.
    pub around: Vec<&'a Pass>,
    /// What one of these passes used, what it read from disk, and what was read between it and the
    /// next one.
    pub used: AskPass<'a, Use>,
    pub disk: AskPass<'a, Option<ReadByPass>>,
    pub afterwards: AskPass<'a, Option<ReadByPass>>,
}

/// Everything that was read from disk by a pass, by several passes that share an interval, or
/// between two passes.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct ReadByPass {
    /// Sum over all tensors.
    pub of_tensors: FromDisk,
    pub of_none: OfNoPiece,
}

impl ReadByPass {
    /// Bytes read from the model files. A page that was read twice counts twice, because it also
    /// took twice as long.
    pub fn of_model_bytes(&self) -> u64 {
        // A corrupt recording can contain any number, so avoid an overflow.
        let again = self.of_none.again_bytes;
        self.of_tensors.read_bytes.saturating_add(again)
    }
}

/// What several passes used together.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Total {
    pub passes: u32,
    pub used: WorkingSet,
}

/// The model and the pass that the user has selected.
#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct Choice {
    /// `None` shows the model that the engine reads the most of.
    pub model: Option<ModelNo>,
    /// `None` shows the latest pass. The model is included because each model numbers its own
    /// passes, so the number alone would refer to a different pass after switching models.
    pub pass: Option<(ModelNo, PassNo)>,
}

impl Choice {
    /// Clears the selected pass if the session no longer keeps its model.
    pub(crate) fn as_far_as_known(self, session: &Session) -> Choice {
        let is_known = |(model, _): &(ModelNo, PassNo)| session.model(*model).is_some();
        Choice {
            pass: self.pass.filter(is_known),
            ..self
        }
    }

    /// Returns the model to show. If a pass is selected, its model stays on the screen even after
    /// the engine has unloaded it.
    pub(crate) fn model(self, session: &Session) -> Option<ModelNo> {
        if let Some((model, _)) = self.pass {
            return Some(model);
        }
        let models = session.models();
        let chosen = self.model.filter(|model| models.contains(model));
        chosen.or(models.first().copied())
    }

    /// Returns the pass to show: the selected one or, if it's no longer kept, the oldest one after
    /// it. Without a selection, this is the latest pass.
    pub(crate) fn pass(self, session: &Session, model: ModelNo) -> Option<&Pass> {
        let Some((_, wanted)) = self.pass else {
            return latest(session, model);
        };
        let kept = || session.passes(model);
        find(session, model, wanted)
            .or_else(|| kept().next().filter(|oldest| oldest.no > wanted))
            .or_else(|| kept().next_back())
    }

    /// Returns the state after the shown pass. If the latest pass is shown without being selected,
    /// this is the current state.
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

/// Returns a pass if the session still keeps it. This is a lookup by index, because pass numbers
/// have no gaps. A search would be slow, since a session can keep a hundred thousand passes.
pub(crate) fn find(session: &Session, model: ModelNo, no: PassNo) -> Option<&Pass> {
    session.after(model, no)?.pass()
}

/// Returns the latest pass whose numbers are complete. While the engine generates text, a pass is
/// nearly always running, and the disk reads of a pass are only reported after the next one has
/// begun. In any other state, for example during a very long pass, this is simply the last pass.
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

/// How many passes before and after the shown one a page needs.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Around {
    pub before: u64,
    pub behind: u64,
}

impl Around {
    /// Enough for the disk bars in the head, which have one column per pass.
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

    /// Whether the user can switch to another model.
    pub(crate) fn has_others(&self) -> bool {
        self.models > usize::from(self.place.is_some())
    }

    /// The passes up to and including the shown one.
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

/// Cache of what each pass read from disk. A picture shows hundreds of passes, and the session has
/// to add up the reads of each one. A result is cached once it can't change anymore. It remains
/// valid after the session has dropped the data behind it.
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
        // A lower bound can still change when another pass in the same interval ends.
        let is_known = matches!(read.of_tensors.used, Amount::Exactly(_));
        if has_ended && !read.of_tensors.so_far && is_known {
            self.0.borrow_mut().insert(pass.call, read);
        }
        Some(read)
    }

    /// Drops the results of all passes before this one, because they are no longer shown.
    fn forget_before(&self, pass: &Pass) {
        let mut told = self.0.borrow_mut();
        *told = told.split_off(&pass.call);
    }
}

/// Returns all tensors of a model.
pub fn everything(model: &Model) -> Vec<Piece> {
    model.tensors().map(|(no, _)| Piece::Tensor(no)).collect()
}

#[cfg(test)]
mod tests {
    use tt_session::recording::from_line;

    use super::*;

    /// Pass 2 takes two seconds and spans two intervals. The first one is reported while the pass
    /// is running, the second one only after pass 3 has begun.
    #[test]
    fn latest_pass_is_shown_once_its_disk_reads_are_complete() {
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

    /// Pass 1 has no end event, and its last disk reads are reported after pass 2 has begun. Its
    /// result must not be cached, because it could be incomplete. Pass 2 shares an interval with a
    /// pass of another scheduler, which used the other expert.
    #[test]
    fn disk_reads_are_cached_only_once_final() {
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
