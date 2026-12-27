//! Takes in observations, keeps the past, and answers.
//!
//! What an observation changes is worked out when it comes, and what was there before stays beside
//! it with the number of its line. So a question about an earlier pass takes as long as one about
//! the last, and nothing has to be gone through again.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use tt_model::{Model, PageSize, Piece};

use crate::engine::{Pulse, SOME_SECONDS, state};
use crate::list::List;
use crate::loaded::{Loaded, Sign, Stream};
use crate::numbers::place;
use crate::passes::{End, Passes, Record, Unsure};
use crate::past::Line;
use crate::periods::PassOf;
use crate::places::{Asked, Places, all_ones};
use crate::{
    CallNo, DiskPeriod, Engine, EngineState, Facts, FromDisk, InRam, ListNo, Matched, ModelNo,
    Observation, OfNoPiece, Pass, PassBegan, PassEnd, PassEnded, PassKind, PassNo, Presence,
    SchedulerNo, Source, SourceState, Start, Time, Use, Uses, WorkList, WorkingSet,
};

/// An observation that does not fit what came before, such as the end of a pass that never began: a
/// sentence that goes on after the name of the source.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Contradiction(String);

impl std::fmt::Display for Contradiction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Contradiction {}

impl From<&str> for Contradiction {
    fn from(why: &str) -> Contradiction {
        Contradiction(why.to_owned())
    }
}

const SOURCES: [Source; 6] = [
    Source::Tensors,
    Source::Experts,
    Source::Ram,
    Source::Disk,
    Source::Touched,
    Source::Text,
];

/// So many of the last passes always stay. Their end, and what they read from the disk, can be told
/// when the next ones have begun already.
const LEAST_KEPT: usize = 16;
/// So many passes are forgotten at once at most, so that no observation takes long. The next one
/// goes on with it.
const MOST_AT_ONCE: usize = 64;
/// All lists together name so many tensors at most. The lists of a model are never forgotten before
/// the model is, because a pass can come back to any of them.
const MOST_LISTED: usize = 1 << 25;
/// So many models are loaded at the same time at most, and all of them together have so many tensors. No
/// engine comes near these numbers, and a damaged recording could fill the memory with more.
const MOST_MODELS: usize = 64;
const MOST_TENSORS: usize = 1 << 18;
/// Of the models that went away, so many of the last ones are kept. Only one of these can be loaded
/// again under its number. A recording rests on that, so the number never gets smaller.
pub const MOST_GONE: usize = 16;

/// What is known about one target, now and after earlier passes.
#[derive(Debug)]
pub struct Session {
    keep_bytes: usize,
    start: Option<Start>,
    page: Option<PageSize>,
    /// How many observations were taken in.
    line: Line,
    /// The latest time that any of them brought.
    now: Time,
    models: BTreeMap<ModelNo, Loaded>,
    /// The models that went away so long ago that nobody remembers them.
    old: BTreeSet<ModelNo>,
    /// The last call that was a pass of one of these.
    old_call: Option<CallNo>,
    lists: BTreeMap<ListNo, ListAt>,
    listed: usize,
    /// How many passes of all schedulers have begun.
    begun: u64,
    /// The lines of the latest ones, oldest first.
    latest: VecDeque<Line>,
    pulse: Pulse,
    target_gone: Option<Time>,
    sources: BTreeMap<Source, SourceState>,
    losses: BTreeMap<Source, u64>,
}

/// Where a work list stands: its model, and there its scheduler and its own place.
#[derive(Clone, Copy, Debug)]
struct ListAt {
    model: ModelNo,
    stream: usize,
    list: usize,
}

impl Session {
    /// `keep_bytes` bounds the memory for the past. When it is full, the oldest passes are
    /// forgotten. The last few always stay.
    pub fn new(keep_bytes: usize) -> Session {
        Session {
            keep_bytes,
            start: None,
            page: None,
            line: 0,
            now: Time(0),
            models: BTreeMap::new(),
            old: BTreeSet::new(),
            old_call: None,
            lists: BTreeMap::new(),
            listed: 0,
            begun: 0,
            latest: VecDeque::with_capacity(LEAST_KEPT + 1),
            pulse: Pulse::default(),
            target_gone: None,
            sources: BTreeMap::new(),
            losses: BTreeMap::new(),
        }
    }

    /// Takes in one observation. After an error the session is as it was before.
    pub fn observe(&mut self, observation: Observation) -> Result<(), Contradiction> {
        if matches!(observation, Observation::Start(_)) != self.start.is_none() {
            return Err("the start has to come first, and only once".into());
        }
        let line = self.line + 1;
        if let Some(time) = self.about_an_old_model(&observation) {
            self.line = line;
            self.now = self.now.max(time);
            return Ok(());
        }
        // Everything that can fail does so before anything changes.
        let time = match observation {
            Observation::Start(start) => {
                let off = SOURCES.iter().map(|source| (*source, SourceState::Off));
                self.sources = off.chain(start.sources.iter().cloned()).collect();
                self.page = Some(start.page);
                self.start = Some(start);
                Time(0)
            }
            Observation::ModelFound {
                model,
                at,
                table,
                read_ahead_bytes,
            } => {
                self.found(line, model, at, table, read_ahead_bytes)?;
                at
            }
            Observation::ModelLoading { model, at } => {
                let presence = self.presence(model).ok_or("nobody knows the model")?;
                if presence == Presence::Loading {
                    return Err("a model is loaded that loads already".into());
                }
                self.becomes(line, model, Presence::Loading, at);
                at
            }
            Observation::ModelLoaded { model, at } => {
                let presence = self.presence(model).ok_or("nobody knows the model")?;
                // A pass can have said it before.
                if presence != Presence::Loaded {
                    self.becomes(line, model, Presence::Loaded, at);
                }
                at
            }
            Observation::ModelGone { model, at } => {
                let presence = self.presence(model);
                if presence.is_none_or(|presence| presence == Presence::Gone) {
                    return Err("a model went away that was not there".into());
                }
                self.becomes(line, model, Presence::Gone, at);
                self.forget_a_model();
                at
            }
            Observation::List(list) => {
                self.list(line, &list)?;
                Time(0)
            }
            Observation::Placed(placed) => {
                let model = self.models.get_mut(&placed.model);
                let model = model.ok_or("nobody knows the model")?;
                if model.presence != Presence::Loaded {
                    return Err("tensors of a model that is not loaded".into());
                }
                model.place(&placed.tensors)?;
                placed.at
            }
            Observation::InRam(ram) => self.in_ram(line, &ram)?,
            Observation::PassBegan(pass) => self.pass_began(line, &pass)?,
            Observation::PassEnded(pass) => self.pass_ended(line, pass)?,
            Observation::Disk(period) => self.period(line, &period)?,
            Observation::Alive(alive) => {
                self.pulse.beat(alive);
                self.look_at_open_passes();
                alive.at
            }
            Observation::Lost { source, count, at } => {
                let all = self.losses.entry(source).or_default();
                *all = all.saturating_add(count);
                at
            }
            Observation::SourceChanged { source, state, at } => {
                self.sources.insert(source, state);
                at
            }
            Observation::TargetGone { at } => {
                if self.target_gone.is_some() {
                    return Err("the target ended twice".into());
                }
                self.target_gone = Some(at);
                self.pulse.is_gone = true;
                self.look_at_open_passes();
                at
            }
        };
        self.line = line;
        self.now = self.now.max(time);
        self.forget();
        Ok(())
    }

    fn found(
        &mut self,
        line: Line,
        model: ModelNo,
        at: Time,
        table: tt_model::Table,
        read_ahead_bytes: Option<u64>,
    ) -> Result<(), Contradiction> {
        if self.models.contains_key(&model) || self.old.contains(&model) {
            return Err("two models have the same number".into());
        }
        let made = Model::new(table).map_err(|error| Contradiction(error.to_string()))?;
        let there = || {
            let models = self.models.values();
            models.filter(|model| model.presence != Presence::Gone)
        };
        let tensors: usize = there().map(|model| model.tensors.len()).sum();
        if there().count() >= MOST_MODELS || tensors + made.tensors().count() > MOST_TENSORS {
            return Err("too many models".into());
        }
        let page = self.page.ok_or("nobody knows the size of a page")?;
        let places = Places::new(&made, page).ok_or("the model is too large")?;
        let mut loaded = Loaded::new(made, places, line, at, self.begun);
        loaded.read_ahead_bytes = read_ahead_bytes;
        self.models.insert(model, loaded);
        self.meet(model);
        Ok(())
    }

    /// The engine loads a known model, has loaded it, or gives it back.
    fn becomes(&mut self, line: Line, no: ModelNo, presence: Presence, at: Time) {
        let Some(model) = self.models.get_mut(&no) else {
            return;
        };
        let was_gone = model.presence == Presence::Gone;
        model.becomes(line, presence, at, self.begun);
        if was_gone {
            self.meet(no);
            self.rank_again(no);
        }
        self.look_at_open_passes();
    }

    /// A model has come, so the engine has it together with all others that are there.
    fn meet(&mut self, no: ModelNo) {
        let mut there = BTreeSet::new();
        for (other, model) in &mut self.models {
            if *other != no && model.presence != Presence::Gone {
                model.met.insert(no);
                there.insert(*other);
            }
        }
        if let Some(model) = self.models.get_mut(&no) {
            model.met.append(&mut there);
        }
    }

    fn list(&mut self, line: Line, told: &WorkList) -> Result<(), Contradiction> {
        let model = self
            .models
            .get_mut(&told.model)
            .ok_or("nobody knows the model")?;
        let list = List::new(told, &model.model, &model.places)?;
        if let Some(known) = self.lists.get(&told.list) {
            let stream = model.streams.get(known.stream);
            let is_same = known.model == told.model
                && stream.is_some_and(|stream| stream.scheduler == told.scheduler)
                && model.lists.get(known.list) == Some(&list);
            return match is_same {
                true => Ok(()),
                false => Err("two lists have one number".into()),
            };
        }
        if self.listed + list.ways.len() > MOST_LISTED {
            return Err("too many work lists".into());
        }
        self.listed += list.ways.len();
        let stream = stream_of(model, line, told.scheduler);
        self.lists.insert(
            told.list,
            ListAt {
                model: told.model,
                stream,
                list: model.lists.len(),
            },
        );
        let bytes = list.bytes;
        model.add_list(list);
        if model.names(stream, bytes) {
            self.rank_again(told.model);
        }
        Ok(())
    }

    /// Finds out which model helps which, after more of one is read than before, or after it came
    /// back. A model helps when more is read of another one that was there at the same time.
    fn rank_again(&mut self, model: ModelNo) {
        let Some(of) = self.models.get_mut(&model) else {
            return;
        };
        // Nobody knows yet how much is read of one without a work list.
        let Some(rank) = of.rank() else {
            return;
        };
        let met = std::mem::take(&mut of.met);
        let mut helps = false;
        for no in &met {
            let Some(other) = self.models.get_mut(no) else {
                continue;
            };
            match other.rank() {
                Some(others) if others < rank => helps = true,
                Some(_) => other.say_helps(true),
                None => {}
            }
        }
        if let Some(of) = self.models.get_mut(&model) {
            of.met = met;
            of.say_helps(helps);
        }
    }

    fn in_ram(&mut self, line: Line, told: &InRam) -> Result<Time, Contradiction> {
        let model = self
            .models
            .get_mut(&told.model)
            .ok_or("nobody knows the model")?;
        let look = model.check_look(told)?;
        model.look(line, look);
        Ok(told.at)
    }

    fn pass_began(&mut self, line: Line, told: &PassBegan) -> Result<Time, Contradiction> {
        let at = *self.lists.get(&told.list).ok_or("an unknown list")?;
        if self.find(told.call).is_some() {
            return Err("a call began twice".into());
        }
        let model = self.models.get(&at.model).ok_or("nobody knows the model")?;
        let stream = model.streams.get(at.stream).ok_or("an unknown list")?;
        let goes_back = |(call, began)| call >= told.call || began > told.at;
        if stream.passes.last_start().is_some_and(goes_back) {
            return Err("a call that goes back".into());
        }
        // One that is told late says nothing about the time since the model went away.
        let is_of_now = model.is_of_now(told.at);
        if is_of_now && model.presence != Presence::Loaded {
            self.becomes(line, at.model, Presence::Loaded, told.at);
        }
        let model = self
            .models
            .get_mut(&at.model)
            .ok_or("nobody knows the model")?;
        let begun_before = model.begun_before(at.stream);
        let stream = model.streams.get(at.stream).ok_or("an unknown list")?;
        let is_open = stream.passes.last().is_some_and(|last| last.end.is_none());
        model.name(at.list);
        let ways = Arc::clone(&model.ways);
        // The model has one of them, and this is another one.
        let is_new = Arc::strong_count(&ways) == 2;
        let stream = model.streams.get_mut(at.stream).ok_or("an unknown list")?;
        if is_open {
            let before = stream.passes.kept().end - 1;
            stream
                .passes
                .change(before, |pass| pass.pass.end = PassEnd::BrokenOff);
        }
        let others = u32::try_from(self.begun - begun_before).unwrap_or(u32::MAX);
        self.begun += 1;
        stream.begun = Some(self.begun);
        self.latest.push_back(line);
        if self.latest.len() > LEAST_KEPT {
            self.latest.pop_front();
        }
        stream.passes.push(Record {
            pass: Pass {
                no: PassNo(stream.passes.kept().end + 1),
                call: told.call,
                model: at.model,
                kind: match told.outputs >= told.tokens {
                    true => PassKind::Generating,
                    false => PassKind::Prompt,
                },
                began: told.at,
                end: PassEnd::Running,
                tokens: told.tokens,
                outputs: told.outputs,
                helpers: if model.helps { 0 } else { others },
                disk_shared_with: Vec::new(),
                text: None,
            },
            line,
            list: at.list,
            ways_bytes: if is_new { size_of_val(&*ways) } else { 0 },
            ways,
            others,
            end: None,
            periods: None,
            last_period: None,
        });
        if is_of_now {
            model.sign = Some(Sign::began(model.sign, told.at));
        }
        model.choose_main(at.stream);
        self.look_at_open_passes();
        Ok(told.at)
    }

    fn pass_ended(&mut self, line: Line, told: PassEnded) -> Result<Time, Contradiction> {
        let Some((model, of)) = self.find(told.call) else {
            return match self.may_have_forgotten(told.call) {
                // Nobody can ask about that pass any more.
                true => Ok(Time(0)),
                false => Err("a pass ended that never began".into()),
            };
        };
        let model = self
            .models
            .get_mut(&model)
            .ok_or("nobody knows the model")?;
        let pass = model
            .streams
            .get(of.stream)
            .and_then(|stream| stream.passes.get(of.no));
        let pass = pass.ok_or("a pass ended that never began")?;
        let list = model.lists.get(pass.list).ok_or("an unknown list")?;
        if pass.end.is_some() {
            return Err("a pass ended twice".into());
        }
        let end = end_of(line, &told, pass, list, &model.places)?;
        let ended = pass.pass.began.0.saturating_add(told.took_ns);
        let is_of_now = model.is_of_now(pass.pass.began);
        if let Some(sign) = model.sign.as_mut().filter(|_| is_of_now) {
            sign.last = sign.last.max(ended);
        }
        if let Some(stream) = model.streams.get_mut(of.stream) {
            stream.passes.has_ended(of.no, end, told.took_ns, told.text);
        }
        Ok(Time(ended))
    }

    fn period(&mut self, line: Line, told: &DiskPeriod) -> Result<Time, Contradiction> {
        if !self.models.contains_key(&told.model) {
            return Err("nobody knows the model".into());
        }
        let mut passes = Vec::new();
        for call in &told.calls {
            match self.find(*call) {
                // The files of another model are not watched here.
                Some((model, of)) => passes.extend((model == told.model).then_some(of)),
                None if self.may_have_forgotten(*call) => {}
                None => return Err("a period of a pass that never began".into()),
            }
        }
        let model = self
            .models
            .get_mut(&told.model)
            .ok_or("nobody knows the model")?;
        let (period, read, gone) = model.check_period(line, told, passes)?;
        model.add_period(period, &read, &gone);
        Ok(told.at)
    }

    /// The model of a compute call, and which of its passes it is.
    fn find(&self, call: CallNo) -> Option<(ModelNo, PassOf)> {
        self.models.iter().find_map(|(model, of)| {
            let mut streams = (0..).zip(&of.streams);
            let of = streams.find_map(|(stream, of)| {
                let no = of.passes.find(call)?;
                Some(PassOf { stream, no })
            });
            Some((*model, of?))
        })
    }

    fn may_have_forgotten(&self, call: CallNo) -> bool {
        let mut streams = self.models.values().flat_map(|model| &model.streams);
        self.old_call.is_some_and(|last| call <= last)
            || streams.any(|stream| stream.passes.may_have_forgotten(call))
    }

    /// Says of the last pass of every scheduler whether it still runs, as far as anybody knows.
    fn look_at_open_passes(&mut self) {
        for model in self.models.values_mut() {
            for stream in 0..model.streams.len() {
                let last = model.streams[stream].passes.last();
                let Some(last) = last.filter(|pass| pass.end.is_none()) else {
                    continue;
                };
                let end = match self.pulse.is_over(last, model) {
                    true => PassEnd::BrokenOff,
                    false => PassEnd::Running,
                };
                let passes = &mut model.streams[stream].passes;
                passes.change(passes.kept().end - 1, |pass| pass.pass.end = end);
            }
        }
    }

    // The past.

    /// The memory that the past takes, as `keep_bytes` bounds it.
    pub fn kept_bytes(&self) -> usize {
        self.models.values().map(Loaded::bytes).sum()
    }

    /// Forgets the model that went away first, when there are too many of them. Only its number and
    /// those of its lists stay.
    fn forget_a_model(&mut self) {
        let models = self.models.iter();
        let gone = models.filter(|(_, model)| model.presence == Presence::Gone);
        let gone: BTreeSet<(Line, ModelNo)> = gone.map(|(no, model)| (model.left.0, *no)).collect();
        let first = gone.first().filter(|_| gone.len() > MOST_GONE);
        let Some((no, of)) = first.and_then(|(_, no)| self.models.remove_entry(no)) else {
            return;
        };
        let listed: usize = of.lists.iter().map(|list| list.ways.len()).sum();
        self.listed = self.listed.saturating_sub(listed);
        let starts = of.streams.iter().filter_map(|of| of.passes.last_start());
        self.old_call = starts.map(|(call, _)| call).chain(self.old_call).max();
        for other in self.models.values_mut() {
            other.met.remove(&no);
        }
        self.old.insert(no);
    }

    /// The time of an observation about a model that is forgotten. Nobody can ask about that one any
    /// more, so nothing else is taken from it.
    fn about_an_old_model(&mut self, told: &Observation) -> Option<Time> {
        let (model, time) = match told {
            Observation::List(list) => (list.model, Time(0)),
            Observation::Placed(placed) => (placed.model, placed.at),
            Observation::InRam(ram) => (ram.model, ram.at),
            Observation::PassBegan(pass) => (self.lists.get(&pass.list)?.model, pass.at),
            Observation::Disk(period) => (period.model, period.at),
            _ => return None,
        };
        if !self.old.contains(&model) {
            return None;
        }
        match told {
            // A pass can still use this list.
            Observation::List(list) => {
                let nowhere = ListAt {
                    model,
                    stream: 0,
                    list: 0,
                };
                self.lists.entry(list.list).or_insert(nowhere);
            }
            // And this pass can still end.
            Observation::PassBegan(pass) => self.old_call = self.old_call.max(Some(pass.call)),
            _ => {}
        }
        Some(time)
    }

    fn forget(&mut self) {
        for _ in 0..MOST_AT_ONCE {
            if self.kept_bytes() <= self.keep_bytes {
                return;
            }
            let first_passes = self.models.iter().flat_map(|(model, of)| {
                let streams = (0..).zip(&of.streams).filter(|(no, stream)| {
                    // The last pass that counts for a model stays as well.
                    let kept = stream.passes.kept();
                    kept.end - kept.start > u64::from(*no == of.main)
                });
                streams.filter_map(|(no, stream)| Some((stream.passes.first()?.line, *model, no)))
            });
            let oldest = first_passes
                .min()
                .filter(|(line, ..)| self.latest.front().is_some_and(|first| line < first));
            let did = match oldest {
                Some((_, model, stream)) => self.models.get_mut(&model).is_some_and(|model| {
                    let stream: Option<&mut Stream> = model.streams.get_mut(stream);
                    stream
                        .into_iter()
                        .for_each(|stream| stream.passes.forget_oldest());
                    model.free();
                    true
                }),
                // A model that is not used can still be read and dropped for hours. After that, not
                // everything is known any more about its last passes.
                None => {
                    let models = self.models.values_mut();
                    models
                        .max_by_key(|model| model.bytes())
                        .is_some_and(Loaded::forget_more)
                }
            };
            if !did {
                return;
            }
        }
    }

    // The answers.

    pub fn start(&self) -> Option<&Start> {
        self.start.as_ref()
    }

    /// The models that the engine has or loads, the one that most of the work reads first. When there
    /// is none, those that went away last.
    pub fn models(&self) -> Vec<ModelNo> {
        let mut shown: Vec<(&ModelNo, &Loaded)> = self.models.iter().collect();
        let is_gone = |model: &Loaded| model.presence == Presence::Gone;
        if shown.iter().all(|(_, model)| is_gone(model)) {
            let last = shown.iter().map(|(_, model)| model.since.0).max();
            let since = last.unwrap_or(0).saturating_sub(SOME_SECONDS);
            shown.retain(|(_, model)| model.since.0 >= since);
        } else {
            shown.retain(|(_, model)| !is_gone(model));
        }
        shown.sort_by_key(|(_, model)| {
            let bytes = (model.most_bytes(), model.model.size_bytes());
            (Reverse(bytes), model.line)
        });
        shown.into_iter().map(|(no, _)| *no).collect()
    }

    /// None when nobody knows the model. One that went away is known until so many others have gone
    /// after it, and then its number still belongs to it.
    pub fn model(&self, no: ModelNo) -> Option<&Model> {
        self.models.get(&no).map(|model| &model.model)
    }

    /// Whether the engine has a model. None when nobody knows the model.
    pub fn presence(&self, no: ModelNo) -> Option<Presence> {
        self.models.get(&no).map(|model| model.presence)
    }

    pub fn engine(&self) -> Engine {
        let (state, since) = match self.target_gone {
            Some(at) => (EngineState::Ended, at.0),
            None => state(self.models.values(), &self.pulse, self.now),
        };
        Engine {
            state,
            since: Time(since),
            now: self.now,
            swap_bytes: self.pulse.swap_bytes(),
        }
    }

    /// The state of every source. One that nobody has named is off.
    pub fn sources(&self) -> &BTreeMap<Source, SourceState> {
        &self.sources
    }

    /// How many observations of each source are missing.
    pub fn losses(&self) -> &BTreeMap<Source, u64> {
        &self.losses
    }

    /// The passes of a model that are kept, oldest first.
    pub fn passes(&self, model: ModelNo) -> impl DoubleEndedIterator<Item = &Pass> {
        let passes = self.models.get(&model).and_then(Loaded::passes);
        passes
            .into_iter()
            .flat_map(Passes::iter)
            .map(|pass| &pass.pass)
    }

    /// The model as it was after a pass, which means after the last period in which the pass ran.
    /// What came and went before the next pass began is no part of it. None when the pass is not
    /// kept.
    pub fn after(&self, model: ModelNo, pass: PassNo) -> Option<After<'_>> {
        let of = self.models.get(&model)?;
        let passes = of.passes()?;
        let no = pass
            .0
            .checked_sub(1)
            .filter(|no| passes.kept().contains(no))?;
        let pass = passes.get(no)?;
        let end = pass.end.as_ref().map(|end| end.line);
        let next = passes.get(no + 1).map(|next| next.line);
        let ram = match (end, next) {
            (None, None) => self.line,
            (end, next) => {
                let before_the_next = next.map(|next| next - 1);
                pass.last_period.or(end).or(before_the_next).unwrap_or(0)
            }
        };
        Some(After {
            of,
            pass: Some(no),
            ram: (ram >= of.forgotten).then_some(ram),
            ways: &pass.ways,
        })
    }

    /// The model as it is after everything that was observed. Its pass is the latest one, which can
    /// still run.
    pub fn now(&self, model: ModelNo) -> Option<After<'_>> {
        let of = self.models.get(&model)?;
        Some(After {
            of,
            pass: of.passes().and_then(|passes| passes.kept().next_back()),
            ram: Some(self.line),
            ways: &of.ways,
        })
    }
}

/// The place of a scheduler in its model. A new one gets the next place.
fn stream_of(model: &mut Loaded, line: Line, scheduler: SchedulerNo) -> usize {
    let known = model
        .streams
        .iter()
        .position(|stream| stream.scheduler == scheduler);
    known.unwrap_or_else(|| {
        model.streams.push(Stream::new(scheduler, line));
        model.streams.len() - 1
    })
}

/// What the end of a pass tells. Fails when it does not fit its list.
fn end_of(
    line: Line,
    told: &PassEnded,
    pass: &Record,
    list: &List,
    places: &Places,
) -> Result<End, &'static str> {
    if told.experts.len() != list.products.len() {
        return Err("experts for other products");
    }
    let mut seen = vec![0u64; places.words];
    let mut unsure: Vec<Unsure> = Vec::new();
    for ((set, per_token), chosen) in list.products.iter().zip(&told.experts) {
        let of = places.sets.get(*set).ok_or("experts for other products")?;
        let bits = seen.get_mut(of.words.0..of.words.1);
        let bits = bits.ok_or("experts for other products")?;
        let grows = chosen.seen.windows(2).all(|two| two[0] < two[1]);
        if !grows || chosen.seen.last().is_some_and(|last| *last >= of.experts) {
            return Err("experts that are not there");
        }
        for expert in &chosen.seen {
            if let Some(word) = bits.get_mut(place(expert / 64)) {
                *word |= 1 << (expert % 64);
            }
        }
        let Some(reason) = &chosen.missing else {
            continue;
        };
        // One token uses a fixed number of them.
        let is_all = *per_token > 0 && all_ones(bits) >= u64::from(*per_token);
        if pass.pass.tokens == 1 && is_all {
            continue;
        }
        match unsure.last_mut() {
            Some(last) if last.sets.1 + 1 == *set && last.reason == *reason => last.sets.1 = *set,
            _ => unsure.push(Unsure {
                sets: (*set, *set),
                reason: reason.clone(),
            }),
        }
    }
    let mut rows = vec![None; list.tables.len()];
    for of in &told.rows {
        let table = list.tables.binary_search(&place(of.tensor.0));
        let table = table.ok().and_then(|table| rows.get_mut(table));
        let table = table.filter(|rows| rows.is_none());
        *table.ok_or("rows of other tables")? = Some(of.rows);
    }
    let rows: Option<Vec<u64>> = rows.into_iter().collect();
    Ok(End {
        line,
        seen: seen.into(),
        unsure: unsure.into(),
        rows: rows.ok_or("rows of other tables")?.into(),
    })
}

/// A model as it was after one pass. The pass is part of the question, so looking back changes
/// nothing that is measured.
#[derive(Clone, Copy, Debug)]
pub struct After<'a> {
    of: &'a Loaded,
    /// The place of the pass, one less than its number.
    pass: Option<u64>,
    /// The last line that counts for what is in RAM. None when that is forgotten.
    ram: Option<Line>,
    /// For every tensor how the engine reads it, and from where.
    ways: &'a [u16],
}

impl<'a> After<'a> {
    pub fn model(&self) -> &'a Model {
        &self.of.model
    }

    /// None when no pass was seen yet.
    pub fn pass(&self) -> Option<&'a Pass> {
        self.record().map(|record| &record.pass)
    }

    fn record(&self) -> Option<&'a Record> {
        self.of.passes()?.get(self.pass?)
    }

    fn list(&self) -> Option<&'a List> {
        self.of.lists.get(self.record()?.list)
    }

    fn asked(&self, pieces: &[Piece]) -> Asked {
        Asked::new(&self.of.model, &self.of.places, pieces)
    }

    /// The size of the engine's memory of the text, as the work list of this pass has it.
    pub fn cache_bytes(&self) -> Option<u64> {
        self.list()?.cache_bytes
    }

    /// So many bytes the kernel reads at once where a page of the model's files is missing. None when
    /// nobody knows it.
    pub fn read_ahead_bytes(&self) -> Option<u64> {
        self.of.read_ahead_bytes
    }

    /// How far the work list of this pass agrees with the model file. None when there was no pass.
    pub fn matched(&self) -> Option<Matched> {
        self.list().map(|list| list.matched)
    }

    /// The same as `used` of [`After::facts`], without looking at what is in RAM.
    pub fn used(&self, pieces: &[Piece]) -> Use {
        let used = |pass| self.of.used(pass, &self.asked(pieces));
        self.record().map_or(Use::No, used)
    }

    /// The same as `disk` of [`After::facts`], without looking at what is in RAM.
    pub fn disk(&self, pieces: &[Piece]) -> Option<FromDisk> {
        self.of.disk(&[self.pass?], &self.asked(pieces))
    }

    /// What the pass read from the disk that belongs to no piece of the model. None when that is not
    /// known, or when there was no pass.
    pub fn read_of_no_piece(&self) -> Option<OfNoPiece> {
        self.of.read_of_no_piece(self.pass?)
    }

    /// About these pieces, taken together. A byte that belongs to two of them counts once.
    pub fn facts(&self, pieces: &[Piece]) -> Facts {
        let asked = self.asked(pieces);
        let (homes, beside_copy) = self.of.homes(&asked, self.ram, self.ways);
        let used = |pass| self.of.used(pass, &asked);
        Facts {
            size_bytes: asked
                .tensors(&self.of.places)
                .map(|tensor| tensor.bytes)
                .sum(),
            homes,
            beside_copy,
            used: self.record().map_or(Use::No, used),
            disk: self.pass.and_then(|pass| self.of.disk(&[pass], &asked)),
            last_use: self.pass.and_then(|pass| self.of.last_use(pass, &asked)),
        }
    }

    /// What was read between this pass and the next one, or before the first pass when there is none
    /// yet. None when that is not known.
    pub fn read_afterwards(&self, pieces: &[Piece]) -> Option<FromDisk> {
        self.of.read_afterwards(self.pass, &self.asked(pieces))
    }

    /// What was read from the disk in the same time that belongs to no piece of the model.
    pub fn read_of_no_piece_afterwards(&self) -> Option<OfNoPiece> {
        self.of.read_of_no_piece_afterwards(self.pass)
    }

    /// The last so many generating passes up to this one.
    pub fn window(&self, passes: u32) -> Run<'a> {
        let up_to_this = self.up_to_this();
        let generating = up_to_this.filter(|(_, pass)| pass.kind == PassKind::Generating);
        let last = generating.map(|(no, _)| no).take(place(passes));
        self.run(last.collect())
    }

    /// The passes that read the same prompt, up to this one. Empty when this pass generates.
    pub fn prompt(&self) -> Run<'a> {
        let mut passes = Vec::new();
        for (no, pass) in self.up_to_this() {
            // The last pass of a prompt asks for a score, so one before that belongs to another.
            let is_another = !passes.is_empty() && pass.outputs > 0;
            if pass.kind == PassKind::Generating || is_another {
                break;
            }
            passes.push(no);
        }
        self.run(passes)
    }

    /// The kept passes up to this one, latest first.
    fn up_to_this(&self) -> impl Iterator<Item = (u64, &'a Pass)> + use<'a> {
        let passes = self.of.passes();
        let first = passes.map_or(0, |passes| passes.kept().start);
        let numbers = first..self.pass.map_or(first, |pass| pass + 1);
        let pass = move |no| Some((no, &passes?.get(no)?.pass));
        numbers.rev().filter_map(pass)
    }

    fn run(&self, mut passes: Vec<u64>) -> Run<'a> {
        passes.reverse();
        Run {
            after: *self,
            passes,
        }
    }
}

/// Some passes of one model.
#[derive(Clone, Debug)]
pub struct Run<'a> {
    after: After<'a>,
    /// Their places, oldest first.
    passes: Vec<u64>,
}

impl Run<'_> {
    /// How many passes it has. That can be fewer than were asked for.
    pub fn passes(&self) -> u32 {
        self.passes.len().try_into().unwrap_or(u32::MAX)
    }

    pub fn uses(&self, pieces: &[Piece]) -> Uses {
        self.after.of.uses(&self.passes, &self.after.asked(pieces))
    }

    pub fn working_set(&self, pieces: &[Piece]) -> WorkingSet {
        let asked = self.after.asked(pieces);
        self.after
            .of
            .working_set(&self.passes, &asked, self.after.ram)
    }

    /// What all passes of the run read from the disk. A period that several of them share counts
    /// once. None when it is not known of one of them.
    pub fn disk(&self, pieces: &[Piece]) -> Option<FromDisk> {
        self.after.of.disk(&self.passes, &self.after.asked(pieces))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recording::Reader;

    /// What a session forgets depends on this sum. If it went wrong, the memory would grow without
    /// a limit, or everything would be forgotten.
    #[test]
    fn the_memory_of_the_past_is_counted_right() {
        for recording in tt_fixtures::recordings() {
            for keep_bytes in [usize::MAX, 30_000, 0] {
                let mut session = Session::new(keep_bytes);
                for (line, told) in (1..).zip(Reader::new(recording.text.as_bytes()).unwrap()) {
                    session.observe(told.unwrap()).unwrap();
                    let counted: usize = session.models.values().map(Loaded::counted).sum();
                    let label = &recording.label;
                    assert_eq!(session.kept_bytes(), counted, "{label}, line {line}");
                }
            }
        }
    }
}
