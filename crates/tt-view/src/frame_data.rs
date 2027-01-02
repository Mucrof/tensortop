//! The data from which one picture of a running model is drawn. It normally comes from a session.
//! Tests and examples fill it with synthetic data, so a new design can be tried without an engine.

use std::cell::RefCell;
use std::collections::BTreeMap;

use tt_model::{Model, Piece};
use tt_session::{
    Accessed, Amount, BytesRead, CacheLookups, CallId, DiskActivity, Engine, EngineState,
    GraphMatch, LoadState, ModelId, ModelView, Pass, PassEnd, PassKind, PassNumber, PassRange,
    Session, Source, SourceState, Start, Stats, UnattributedReads, Usage, UseCount, WorkingSet,
};

use crate::Origin;
use crate::notes::NotesState;
use crate::symbols::WINDOW;

/// Without a pass, the disk reads of this many seconds are shown.
const SHOWN_SECONDS: usize = 60;
const SECOND_NS: u64 = 1_000_000_000;

/// The input for one picture. The same input always produces the same picture.
pub struct FrameData<'a> {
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
    pub is_finished: bool,
    /// Another engine may follow after this one has exited.
    pub awaits_next: bool,
    /// Another engine has started. The screen switches to it once the user returns to the latest
    /// pass.
    pub has_next: bool,
    /// `None` until a model has been found.
    pub model: Option<ShownModel<'a>>,
}

/// A query about some pieces of the model, taken together.
pub type PieceQuery<'a, Answer> = Box<dyn Fn(&[Piece]) -> Answer + 'a>;

/// A query about one pass and all tensors of the model.
pub type PassQuery<'a, Answer> = Box<dyn Fn(PassNumber) -> Answer + 'a>;

/// A model, and what is known about it as of the shown pass.
pub struct ShownModel<'a> {
    pub model: &'a Model,
    /// Whether the engine has the model loaded right now, no matter which pass is shown.
    pub load_state: LoadState,
    /// Position of this model among those that the user can switch between, counted from 1. These
    /// are the loaded models or, if there are none, the ones that were unloaded last. `None` for a
    /// model that is only shown because one of its passes is selected.
    pub position: Option<usize>,
    /// Number of models that the user can switch between.
    pub model_count: usize,
    /// Whether one of these models is an encoder for images or audio.
    pub has_encoder: bool,
    /// `None` if there hasn't been a pass yet.
    pub pass: Option<&'a Pass>,
    /// The oldest and the latest pass that the session still keeps.
    pub available_passes: Option<(PassNumber, PassNumber)>,
    /// Number of passes that can't be shown, because they used another llama.cpp context.
    pub passes_left_out: u64,
    /// The last generating passes up to this one. For an encoder, the last ones of the same kind.
    pub window: RangeUsage,
    /// The passes that processed the same prompt, up to this one. `None` if this pass generates
    /// text.
    pub prompt: Option<RangeUsage>,
    pub cache_bytes: Option<u64>,
    /// Whether the engine computes with copies of the experts in its expert cache. The locations are
    /// those of the originals.
    pub uses_expert_cache: bool,
    /// What the shown pass found in this cache. `None` if it didn't look up any of these experts, or if
    /// the result is unknown.
    pub cache_lookups: PieceQuery<'a, Option<CacheLookups>>,
    /// How many bytes the kernel reads at once if a page of the model files is missing. `None` if
    /// unknown.
    pub read_ahead_bytes: Option<u64>,
    /// How well the compute graph of the pass matches the model file.
    pub graph_match: Option<GraphMatch>,
    /// The state after the shown pass. Without a pass, it contains the disk reads of the last
    /// second.
    pub stats: PieceQuery<'a, Stats>,
    /// How many passes of the window used any of the pieces.
    pub use_count: PieceQuery<'a, UseCount>,
    /// What the CPU accessed in the latest time window, for an engine whose passes can't be traced.
    /// `None` if there is no such window. If the passes can be traced, their compute graph is more
    /// precise.
    pub accessed: Option<PieceQuery<'a, Accessed>>,
    /// What was read from disk in each of the last seconds, latest first. Empty if there is a pass,
    /// because its disk reads are shown then.
    pub reads_by_second: Vec<BytesRead>,
    /// The shown pass and its neighbors, oldest first.
    pub nearby_passes: Vec<&'a Pass>,
    /// What one of these passes used, what it read from disk, and what was read between it and the
    /// next one.
    pub usage: PassQuery<'a, Usage>,
    pub disk: PassQuery<'a, Option<DiskReads>>,
    pub disk_after: PassQuery<'a, Option<DiskReads>>,
}

/// Everything that was read from disk by a pass, by several passes that share an interval, or
/// between two passes.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct DiskReads {
    /// Sum over all tensors.
    pub model: DiskActivity,
    pub other: UnattributedReads,
}

impl DiskReads {
    /// Bytes read from the model files. A page that was read twice counts twice, because it also
    /// took twice as long.
    pub fn model_bytes(&self) -> u64 {
        // A corrupt recording can contain any number, so avoid an overflow.
        let reread_pages = self.other.reread_bytes;
        self.model.read_bytes.saturating_add(reread_pages)
    }
}

/// How the screen knows what the engine uses.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum UsageSource {
    /// From the compute graph of the shown pass.
    Pass,
    /// From the accessed bits of the latest time window.
    AccessedBits,
    /// It doesn't. The map only shows what is in RAM and what was read from disk.
    None,
}

/// What several passes used together.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RangeUsage {
    pub passes: u32,
    pub used: WorkingSet,
}

/// The model and the pass that the user has selected.
#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct Selection {
    /// `None` shows the model that the engine reads the most of.
    pub model: Option<ModelId>,
    /// `None` shows the latest pass. The model is included because each model numbers its own
    /// passes, so the number alone would refer to a different pass after switching models.
    pub pass: Option<(ModelId, PassNumber)>,
}

impl Selection {
    /// Clears the selected pass if the session no longer keeps its model.
    pub(crate) fn validated(self, session: &Session) -> Selection {
        let is_known = |(model, _): &(ModelId, PassNumber)| session.model(*model).is_some();
        Selection {
            pass: self.pass.filter(is_known),
            ..self
        }
    }

    /// Returns the model to show. If a pass is selected, its model stays on the screen even after
    /// the engine has unloaded it.
    pub(crate) fn model(self, session: &Session) -> Option<ModelId> {
        if let Some((model, _)) = self.pass {
            return Some(model);
        }
        let models = session.models();
        let selected = self.model.filter(|model| models.contains(model));
        selected.or(models.first().copied())
    }

    /// Returns the pass to show: the selected one or, if it's no longer kept, the oldest one after
    /// it. Without a selection, this is the latest pass.
    pub(crate) fn pass(self, session: &Session, model: ModelId) -> Option<&Pass> {
        let Some((_, wanted)) = self.pass else {
            return latest_complete_pass(session, model);
        };
        let kept = || session.passes(model);
        find_pass(session, model, wanted)
            .or_else(|| kept().next().filter(|oldest| oldest.number > wanted))
            .or_else(|| kept().next_back())
    }

    /// Returns the state after the shown pass. If the latest pass is shown without being selected,
    /// this is the current state.
    fn view_of<'a>(self, session: &'a Session, model: ModelId) -> Option<ModelView<'a>> {
        let now = session.current(model);
        let newest = now.and_then(|now| now.pass()).map(|pass| pass.number);
        match self.pass(session, model) {
            Some(pass) if self.pass.is_some() || Some(pass.number) != newest => {
                session.at_pass(model, pass.number)
            }
            _ => now,
        }
    }
}

/// Returns a pass if the session still keeps it. This is a lookup by index, because pass numbers
/// have no gaps. A search would be slow, since a session can keep a hundred thousand passes.
pub(crate) fn find_pass(session: &Session, model: ModelId, id: PassNumber) -> Option<&Pass> {
    session.at_pass(model, id)?.pass()
}

/// Returns the latest pass whose numbers are complete. While the engine generates text, a pass is
/// nearly always running, and the disk reads of a pass are only reported after the next one has
/// begun. In any other state, for example during a very long pass, this is simply the last pass.
fn latest_complete_pass(session: &Session, model: ModelId) -> Option<&Pass> {
    let mut passes = session.passes(model).rev();
    let last = passes.next()?;
    if session.engine().state != EngineState::Live {
        return Some(last);
    }
    let ended = match last.end {
        PassEnd::Running => passes.next().unwrap_or(last),
        _ => last,
    };
    let is_final = |pass: &Pass| {
        let after = session.at_pass(model, pass.number);
        let disk = after.and_then(|after| after.disk(&all_tensors(after.model())));
        disk.is_some_and(|disk| !disk.is_partial)
    };
    match passes.next() {
        Some(before) if !is_final(ended) && is_final(before) => Some(before),
        _ => Some(ended),
    }
}

/// How many passes before and after the shown one a page needs.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Neighbors {
    pub before: u64,
    pub after: u64,
}

impl Neighbors {
    /// Enough for the disk bars in the head, which have one column per pass.
    pub(crate) fn for_bars(width: u16) -> Neighbors {
        Neighbors {
            before: u64::from(width),
            after: 0,
        }
    }
}

impl<'a> FrameData<'a> {
    pub(crate) fn of(
        session: &'a Session,
        origin: Origin,
        choice: Selection,
        around: Neighbors,
        notes: NotesState,
        cache: &'a DiskReadCache,
    ) -> FrameData<'a> {
        let model = choice.model(session).and_then(|id| {
            let after = choice.view_of(session, id)?;
            Some(ShownModel::of(session, id, after, around, cache))
        });
        FrameData {
            origin,
            start: session.start(),
            engine: session.engine(),
            sources: session.sources(),
            losses: session.losses(),
            paused: choice.pass.is_some(),
            printed: false,
            notes: notes.messages,
            is_finished: notes.is_finished,
            awaits_next: notes.awaits_next,
            has_next: false,
            model,
        }
    }
}

impl<'a> ShownModel<'a> {
    fn of(
        session: &'a Session,
        id: ModelId,
        after: ModelView<'a>,
        around: Neighbors,
        cache: &'a DiskReadCache,
    ) -> ShownModel<'a> {
        let model = after.model();
        let models = session.models();
        let index = models.iter().position(|loaded| *loaded == id);
        let all = all_tensors(model);
        let total = |run: PassRange| RangeUsage {
            passes: run.passes(),
            used: run.working_set(&all),
        };
        let pass = after.pass();
        let kind = pass.map_or(PassKind::Generating, |pass| pass.kind);
        let (reads_prompt, window_kind) = match kind {
            PassKind::Prompt => (true, PassKind::Generating),
            kind => (false, kind),
        };
        let window = after.window(window_kind, WINDOW);
        let mut kept = session.passes(id).map(|pass| pass.number);
        let oldest = kept.next();
        let newest = kept.next_back().or(oldest);
        let nearby_passes =
            pass.map_or(Vec::new(), |pass| passes(session, id, pass.number, around));
        if let Some(first) = nearby_passes.first() {
            cache.drop_before(first);
        }
        let has_pass = pass.is_some();
        let stats = move |pieces: &[Piece]| {
            let stats = after.stats(pieces);
            let disk = match has_pass {
                true => stats.disk,
                false => session.latest_reads(id, SECOND_NS, pieces),
            };
            Stats { disk, ..stats }
        };
        let is_encoder = |id: &ModelId| {
            let model = session.current(*id).map(|now| now.model());
            model.is_some_and(Model::is_encoder)
        };
        let tensors = session.sources().get(&Source::Tensors);
        let is_untraceable = !has_pass && matches!(tensors, Some(SourceState::Unavailable(_)));
        let has_window = is_untraceable && session.accessed(id, &all).is_some();
        let accessed = move |pieces: &[Piece]| session.accessed(id, pieces).unwrap_or_default();
        ShownModel {
            model,
            load_state: session.load_state(id).unwrap_or(LoadState::Unloaded),
            position: index.map(|index| index + 1),
            model_count: models.len(),
            has_encoder: models.iter().any(is_encoder),
            pass,
            available_passes: oldest.zip(newest),
            passes_left_out: session.passes_left_out(id),
            window: total(window.clone()),
            prompt: reads_prompt.then(|| total(after.prompt())),
            cache_bytes: after.cache_bytes(),
            uses_expert_cache: after.uses_expert_cache(),
            cache_lookups: Box::new(move |pieces| after.cache_lookups(pieces)),
            read_ahead_bytes: after.read_ahead_bytes(),
            graph_match: after.graph_match(),
            stats: Box::new(stats),
            use_count: Box::new(move |pieces| window.use_count(pieces)),
            accessed: has_window.then(|| -> PieceQuery<'a, Accessed> { Box::new(accessed) }),
            reads_by_second: match has_pass {
                true => Vec::new(),
                false => session.reads_by_time(id, SECOND_NS, SHOWN_SECONDS),
            },
            nearby_passes,
            usage: Box::new(move |pass| match session.at_pass(id, pass) {
                Some(after) => after.usage(&all_tensors(model)),
                None => Usage::No,
            }),
            disk: Box::new(move |pass| cache.disk(session.at_pass(id, pass)?)),
            disk_after: Box::new(move |pass| {
                let after = session.at_pass(id, pass)?;
                Some(DiskReads {
                    model: after.reads_after_pass(&all_tensors(model))?,
                    other: after.unattributed_reads_after_pass()?,
                })
            }),
        }
    }

    pub(crate) fn usage_source(&self) -> UsageSource {
        match (self.pass, &self.accessed) {
            (Some(_), _) => UsageSource::Pass,
            (None, Some(_)) => UsageSource::AccessedBits,
            (None, None) => UsageSource::None,
        }
    }

    /// Whether the passes of this model process tokens, which have a text.
    pub(crate) fn has_text(&self) -> bool {
        !self.model.is_encoder()
    }

    /// Whether the user can switch to another model.
    pub(crate) fn has_others(&self) -> bool {
        self.model_count > usize::from(self.position.is_some())
    }

    /// The passes up to and including the shown one.
    pub(crate) fn up_to_shown(&self) -> impl DoubleEndedIterator<Item = &'a Pass> {
        let shown = self.pass.map(|pass| pass.number);
        let around = self.nearby_passes.iter().copied();
        around.filter(move |pass| Some(pass.number) <= shown)
    }
}

fn passes(session: &Session, model: ModelId, shown: PassNumber, around: Neighbors) -> Vec<&Pass> {
    let first = shown.0.saturating_sub(around.before);
    let last = shown.0.saturating_add(around.after);
    let numbers = (first..=last).map(PassNumber);
    numbers
        .filter_map(|id| find_pass(session, model, id))
        .collect()
}

/// Cache of what each pass read from disk. A picture shows hundreds of passes, and the session has
/// to add up the reads of each one. A result is cached once it can't change anymore. It remains
/// valid after the session has dropped the data behind it.
#[derive(Default, Debug)]
pub(crate) struct DiskReadCache(RefCell<BTreeMap<CallId, DiskReads>>);

impl DiskReadCache {
    fn disk(&self, after: ModelView) -> Option<DiskReads> {
        let pass = after.pass()?;
        let cached = self.0.borrow().get(&pass.call).copied();
        if cached.is_some() {
            return cached;
        }
        let read = DiskReads {
            model: after.disk(&all_tensors(after.model()))?,
            other: after.unattributed_reads()?,
        };
        // A lower bound can still change when another pass in the same interval ends.
        let is_known = matches!(read.model.used, Amount::Exactly(_));
        if !read.model.is_partial && is_known {
            self.0.borrow_mut().insert(pass.call, read);
        }
        Some(read)
    }

    /// Drops the results of all passes before this one, because they are no longer shown.
    fn drop_before(&self, pass: &Pass) {
        let mut cache = self.0.borrow_mut();
        *cache = cache.split_off(&pass.call);
    }
}

/// Returns all tensors of a model.
pub fn all_tensors(model: &Model) -> Vec<Piece> {
    model.tensors().map(|(id, _)| Piece::Tensor(id)).collect()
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
            let observation = from_line(line).unwrap().unwrap();
            session.observe(observation).unwrap();
            let latest = latest_complete_pass(&session, ModelId(1)).map(|pass| pass.number.0);
            assert_eq!(latest, shown, "after {line}");
        }
    }

    /// The time of pass 1 is unknown, and its last disk reads are reported after pass 2 has begun, so
    /// its result must not be cached before that. Pass 2 shares an interval with a draft pass, which
    /// used one of the two experts that were read. The other one is used by pass 3. The draft pass is
    /// a part of that one, but this must not change the result of pass 2.
    #[test]
    fn disk_reads_are_cached_only_once_final() {
        let (mut session, cache) = (Session::new(usize::MAX), DiskReadCache::default());
        for line in [
            r#"{"tensortop":3,"version":"0.1.0","page":4096,"sources":{"tensors":"working","ram":"working","disk":"working"}}"#,
            r#"{"model":1,"at":0,"name":"Tiny","architecture":"llama","experts_used":[1],"value_experts_used":[],"files":[["tiny.gguf",12288]],"tensors":[["blk.0.ffn_up_exps.weight",0,[1024,1,3],0,0,12288]]}"#,
            r#"{"list":1,"model":1,"scheduler":1,"reads":[[0,"experts","file"]],"experts":[[0,1]],"matched":1}"#,
            r#"{"list":2,"model":1,"scheduler":2,"reads":[[0,"experts","file"]],"experts":[[0,1]],"matched":1}"#,
            r#"{"begin":1,"at":1000,"list":1,"tokens":1,"outputs":1}"#,
            r#"{"disk":[1],"at":2000,"model":1,"read":[],"gone":[],"tables":[]}"#,
            r#"{"pass":1,"experts":[[0]],"rows":[]}"#,
            r#"{"begin":2,"at":3000,"list":1,"tokens":1,"outputs":1}"#,
            r#"{"disk":[1],"at":2900,"model":1,"read":[[0,0,1,0]],"gone":[],"tables":[]}"#,
            r#"{"disk":[2],"at":3900,"model":1,"read":[],"gone":[],"tables":[]}"#,
            r#"{"begin":3,"at":4000,"list":2,"tokens":1,"outputs":1}"#,
            r#"{"pass":2,"ns":2000,"experts":[[0]],"rows":[]}"#,
            r#"{"disk":[2,3],"at":5000,"model":1,"read":[[0,1,2,0]],"gone":[],"tables":[]}"#,
            r#"{"pass":3,"ns":1000,"experts":[[1]],"rows":[]}"#,
            r#"{"begin":4,"at":7000,"list":1,"tokens":1,"outputs":1}"#,
            r#"{"pass":4,"ns":1000,"experts":[[2]],"rows":[]}"#,
            r#"{"disk":[4],"at":9000,"model":1,"read":[],"gone":[],"tables":[]}"#,
        ] {
            session.observe(from_line(line).unwrap().unwrap()).unwrap();
            for id in [1, 2, 3].map(PassNumber) {
                if let Some(after) = session.at_pass(ModelId(1), id) {
                    let model_reads = after.disk(&all_tensors(after.model()));
                    let read = cache.disk(after);
                    let unattributed = read.map(|read| read.other);
                    let read = read.map(|read| read.model);
                    assert_eq!(read, model_reads, "{id:?} after {line}");
                    assert_eq!(
                        unattributed,
                        after.unattributed_reads(),
                        "{id:?} after {line}"
                    );
                }
            }
        }
        assert_eq!(cache.0.borrow().len(), 3);
    }
}
