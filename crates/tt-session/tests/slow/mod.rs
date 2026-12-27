//! Reference implementation of a session. It stores all observations and recomputes every answer
//! from scratch, using sets of page numbers. This is far too slow for large models, but simple
//! enough to be verified by reading it.

use std::collections::{BTreeMap, BTreeSet};

use tt_model::{Model, Piece, TensorNo};

use tt_session::{
    Alive, Amount, AtHome, CallNo, ChosenExperts, DiskPeriod, Engine, EngineState, Facts, FromDisk,
    Home, Homes, How, InRam, ListNo, Matched, ModelNo, Observation, OfNoPiece, PageRun, Pass,
    PassBegan, PassEnd, PassEnded, PassKind, PassNo, Placed, Presence, Read, Reason, SchedulerNo,
    Start, TableTraffic, Time, Use, Uses, WorkList, WorkingSet,
};

const SOME_SECONDS: u64 = 3_000_000_000;
const MOST_BYTES: u64 = 1 << 50;

/// Byte ranges per tensor, relative to its start. They are sorted and don't overlap.
type Asked = BTreeMap<TensorNo, Vec<(u64, u64)>>;

/// Identifies the passes that one scheduler runs with one model.
type Stream = (ModelNo, SchedulerNo);

#[derive(Default, Debug)]
pub struct Slow {
    start: Option<Start>,
    /// Each model with the number of its line, starting at 1.
    models: BTreeMap<ModelNo, (usize, Model)>,
    /// All changes in the presence of a model, with their line and time.
    presences: Vec<(usize, ModelNo, Presence, Time)>,
    lists: BTreeMap<ListNo, (usize, WorkList)>,
    placed: Vec<(usize, Placed)>,
    rams: Vec<(usize, InRam)>,
    begins: Vec<(usize, PassBegan)>,
    /// All main schedulers so far, each with the line of the pass that made it the main one.
    mains: Vec<(usize, Stream)>,
    ends: BTreeMap<CallNo, (usize, PassEnded)>,
    periods: Vec<(usize, DiskPeriod)>,
    alive: Vec<Alive>,
    target_gone: Option<Time>,
    now: Time,
    lines: usize,
    /// The oldest pass of each model that can still be queried. Models without an entry have kept
    /// all passes.
    kept: BTreeMap<ModelNo, PassNo>,
}

/// A model, and the last observations that a query about it takes into account.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Moment {
    pub model: ModelNo,
    /// Index of the pass in `begins`.
    pass: Option<usize>,
    /// The last line that is used to determine what is in RAM.
    ram_line: usize,
    /// The last line that is used to determine the locations of tensors.
    home_line: usize,
}

/// The parts of a tensor that several passes used.
struct Together {
    /// Ranges that are known to have been used, in ascending order.
    parts: Vec<(u64, u64)>,
    /// Total size of the experts that were also used, but whose numbers are unknown.
    unseen_bytes: u64,
    /// Total size of the rows that were looked up, assuming that no row was looked up twice.
    rows_bytes: u64,
    /// More may have been used.
    more: bool,
}

impl Together {
    fn bytes(&self) -> u64 {
        (length(&self.parts) + self.unseen_bytes).max(self.rows_bytes)
    }
}

/// The contents of RAM.
#[derive(Default, Debug)]
struct Memory {
    known: bool,
    /// All pages that were ever listed, by file and page number. The value says whether the page is
    /// in RAM, and which order its folio has.
    pages: BTreeMap<(u32, u64), (bool, u8)>,
    /// Bytes in the page cache for which only a total was reported.
    hidden: BTreeMap<TensorNo, u64>,
    copies: BTreeMap<TensorNo, Vec<(u64, u64)>>,
    /// The tensors for which the last snapshot reported totals instead of pages and ranges.
    counted: BTreeSet<TensorNo>,
}

impl Slow {
    /// From now on, answers as if all passes before `oldest` had been dropped.
    pub fn keep_from(&mut self, model: ModelNo, oldest: PassNo) {
        self.kept.insert(model, oldest);
    }

    fn is_kept(&self, model: ModelNo, nth: usize) -> bool {
        let oldest = self.kept.get(&model);
        oldest.is_none_or(|oldest| pass_number(nth) >= *oldest)
    }

    pub fn observe(&mut self, observation: Observation) -> Result<(), String> {
        self.check(&observation)?;
        self.lines += 1;
        let line = self.lines;
        let mut time = Time(0);
        match observation {
            Observation::Start(start) => self.start = Some(start),
            Observation::ModelFound {
                model, at, table, ..
            } => {
                let made = Model::new(table).map_err(|error| error.to_string())?;
                self.models.insert(model, (line, made));
                self.set_presence(model, Presence::Loaded, at);
                time = at;
            }
            Observation::ModelLoading { model, at } => {
                self.set_presence(model, Presence::Loading, at);
                time = at;
            }
            Observation::ModelLoaded { model, at } => {
                self.set_presence(model, Presence::Loaded, at);
                time = at;
            }
            Observation::ModelGone { model, at } => {
                self.set_presence(model, Presence::Gone, at);
                time = at;
            }
            Observation::List(list) => {
                self.lists.entry(list.list).or_insert((line, list));
            }
            Observation::Placed(placed) => {
                time = placed.at;
                self.placed.push((line, placed));
            }
            Observation::InRam(ram) => {
                time = ram.at;
                self.rams.push((line, ram));
            }
            Observation::PassBegan(pass) => {
                time = pass.at;
                let model = self.lists[&pass.list].1.model;
                // A pass shows that its model is loaded, unless it began before the last unload or
                // reload and is reported late.
                if self.began_after_last_unload(model, &pass) {
                    self.set_presence(model, Presence::Loaded, pass.at);
                }
                self.begins.push((line, pass));
                self.choose_main();
            }
            Observation::PassEnded(pass) => {
                let began = self
                    .begins
                    .iter()
                    .find(|(_, begin)| begin.call == pass.call);
                let began = began.map_or(0, |(_, begin)| begin.at.0);
                time = Time(began.saturating_add(pass.took_ns));
                self.ends.insert(pass.call, (line, pass));
            }
            Observation::Disk(period) => {
                time = period.at;
                self.periods.push((line, period));
            }
            Observation::Alive(alive) => {
                time = alive.at;
                self.alive.push(alive);
            }
            Observation::Lost { at, .. } | Observation::SourceChanged { at, .. } => time = at,
            Observation::TargetGone { at } => {
                self.target_gone = Some(at);
                time = at;
            }
        }
        self.now = self.now.max(time);
        Ok(())
    }

    // Validation of observations.

    fn check(&self, observation: &Observation) -> Result<(), String> {
        if matches!(observation, Observation::Start(_)) != self.start.is_none() {
            return Err("the start must be the first line and appear only once".to_owned());
        }
        match observation {
            Observation::Start(_)
            | Observation::Alive(_)
            | Observation::Lost { .. }
            | Observation::SourceChanged { .. } => Ok(()),
            Observation::ModelFound { model, table, .. } => {
                if self.models.contains_key(model) {
                    return Err("duplicate model number".to_owned());
                }
                let made = Model::new(table.clone()).map_err(|error| error.to_string())?;
                if made.size_bytes() > MOST_BYTES {
                    return Err("the model is too large".to_owned());
                }
                Ok(())
            }
            Observation::ModelLoading { model, .. } => {
                self.known(*model)?;
                match self.presence(*model) {
                    Some(Presence::Loading) => Err("the model is already loading".to_owned()),
                    _ => Ok(()),
                }
            }
            Observation::ModelLoaded { model, .. } => self.known(*model).map(|_| ()),
            Observation::ModelGone { model, .. } => match self.presence(*model) {
                None | Some(Presence::Gone) => Err("unloaded a model that isn't loaded".to_owned()),
                _ => Ok(()),
            },
            Observation::List(list) => self.check_list(list),
            Observation::Placed(placed) => {
                let model = self.known(placed.model)?;
                if self.presence(placed.model) != Some(Presence::Loaded) {
                    return Err("the model isn't loaded".to_owned());
                }
                let mut tensors = placed.tensors.iter();
                match tensors.all(|(tensor, _)| model.tensor(*tensor).is_some()) {
                    true => Ok(()),
                    false => Err("unknown tensor".to_owned()),
                }
            }
            Observation::InRam(ram) => self.check_ram(ram),
            Observation::PassBegan(pass) => self.check_begin(pass),
            Observation::PassEnded(pass) => self.check_end(pass),
            Observation::Disk(period) => self.check_period(period),
            Observation::TargetGone { .. } => match self.target_gone {
                Some(_) => Err("the engine ended twice".to_owned()),
                None => Ok(()),
            },
        }
    }

    fn known(&self, model: ModelNo) -> Result<&Model, String> {
        self.model(model).ok_or("unknown model".to_owned())
    }

    fn check_list(&self, list: &WorkList) -> Result<(), String> {
        let model = self.known(list.model)?;
        if let Some((_, other)) = self.lists.get(&list.list) {
            return if other == list {
                Ok(())
            } else {
                Err("two graphs have the same number".to_owned())
            };
        }
        let mut sets = BTreeSet::new();
        for product in &list.experts {
            let tensor = model.tensor(product.tensor).ok_or("unknown tensor")?;
            let set = tensor
                .expert_set
                .ok_or("an expert multiplication with a tensor without experts")?;
            let experts = model.expert_set(set).map_or(0, |set| set.experts);
            if !sets.insert(set) || product.used_per_token > experts {
                return Err("duplicate expert set or too many experts per token".to_owned());
            }
        }
        for read in &list.reads {
            let tensor = model.tensor(read.tensor).ok_or("unknown tensor")?;
            let by = |how: How| {
                list.reads
                    .iter()
                    .any(|r| r.tensor == read.tensor && r.how == how)
            };
            if by(How::Experts) && by(How::Rows) {
                return Err("a tensor is read both by row and by expert".to_owned());
            }
            if read.how == How::Experts && !tensor.expert_set.is_some_and(|set| sets.contains(&set))
            {
                return Err(
                    "a tensor is read by expert without an expert multiplication".to_owned(),
                );
            }
        }
        let tensors: BTreeSet<TensorNo> = list.reads.iter().map(|read| read.tensor).collect();
        if usize::try_from(list.matched).map_or(true, |matched| matched > tensors.len()) {
            return Err("more tensors matched than read".to_owned());
        }
        Ok(())
    }

    fn check_ram(&self, ram: &InRam) -> Result<(), String> {
        let model = self.known(ram.model)?;
        self.check_runs(model, &ram.pages)?;
        for copy in &ram.copies {
            let size = size_of(model, copy.tensor).ok_or("unknown tensor")?;
            if copy.start > copy.end || copy.end > size {
                return Err("invalid range of a copy".to_owned());
            }
        }
        let mut hidden: BTreeMap<TensorNo, u64> = BTreeMap::new();
        for table in &ram.tables {
            size_of(model, table.tensor).ok_or("unknown tensor")?;
            let sum = hidden.entry(table.tensor).or_default();
            *sum = sum.saturating_add(table.bytes);
            if *sum > self.interior_bytes(model, table.tensor) {
                return Err("more bytes in RAM than the table has".to_owned());
            }
        }
        Ok(())
    }

    fn check_runs(&self, model: &Model, runs: &[PageRun]) -> Result<(), String> {
        for run in runs {
            let file = usize::try_from(run.file.0)
                .ok()
                .and_then(|no| model.files().get(no));
            let file = file.ok_or("unknown file")?;
            let pages = file.size_bytes.div_ceil(self.page());
            let nothing = run.pages.start == run.pages.end;
            if run.pages.start > run.pages.end || (!nothing && run.pages.start >= pages) {
                return Err("pages beyond the end of the file".to_owned());
            }
            if run.unit > 30 {
                return Err("the folio order is too large".to_owned());
            }
        }
        Ok(())
    }

    fn check_begin(&self, pass: &PassBegan) -> Result<(), String> {
        let (_, list) = self.lists.get(&pass.list).ok_or("unknown graph")?;
        let stream = (list.model, list.scheduler);
        if self.begins.iter().any(|(_, other)| other.call == pass.call) {
            return Err("the call has already begun".to_owned());
        }
        if let Some(before) = self.stream(stream).last() {
            let before = &self.begins[*before].1;
            if before.call >= pass.call || before.at > pass.at {
                return Err("the call number or the time goes backwards".to_owned());
            }
        }
        Ok(())
    }

    fn check_end(&self, pass: &PassEnded) -> Result<(), String> {
        let begin = self
            .begins
            .iter()
            .find(|(_, begin)| begin.call == pass.call);
        let (_, begin) = begin.ok_or("the pass never began")?;
        if self.ends.contains_key(&pass.call) {
            return Err("the pass has already ended".to_owned());
        }
        let list = self.list_of(begin);
        let model = self.known(list.model)?;
        if pass.experts.len() != list.experts.len() {
            return Err("wrong number of expert lists".to_owned());
        }
        for (product, chosen) in list.experts.iter().zip(&pass.experts) {
            let experts = experts_in(model, product.tensor);
            let grows = chosen.seen.windows(2).all(|two| two[0] < two[1]);
            if !grows
                || chosen
                    .seen
                    .last()
                    .is_some_and(|last| u64::from(*last) >= experts)
            {
                return Err("expert numbers are out of order or out of range".to_owned());
            }
        }
        let by_row = list.reads.iter().filter(|read| read.how == How::Rows);
        let by_row: BTreeSet<TensorNo> = by_row.map(|read| read.tensor).collect();
        let told: BTreeSet<TensorNo> = pass.rows.iter().map(|rows| rows.tensor).collect();
        if by_row != told || pass.rows.len() != told.len() {
            return Err("the rows don't match the tables of the graph".to_owned());
        }
        Ok(())
    }

    fn check_period(&self, period: &DiskPeriod) -> Result<(), String> {
        let model = self.known(period.model)?;
        let mut before = self
            .periods
            .iter()
            .filter(|(_, other)| other.model == period.model);
        if before.any(|(_, other)| other.at > period.at) {
            return Err("the time of a disk interval goes backwards".to_owned());
        }
        self.check_runs(model, &period.read)?;
        self.check_runs(model, &period.gone)?;
        let looks = self
            .rams
            .iter()
            .filter(|(_, ram)| ram.model == period.model);
        if let Some(look) = looks.map(|(line, _)| *line).max() {
            let mut listed = self.pages(model, &period.read);
            listed.extend(self.pages(model, &period.gone));
            for tensor in self.counted_by(period.model, model, look) {
                let bytes = model.tensor(tensor).expect("the tensor exists").range;
                let lies_in_it = |page: u64| {
                    bytes.start <= page * self.page() && (page + 1) * self.page() <= bytes.end
                };
                let mut pages = listed.keys();
                if pages.any(|(file, page)| *file == bytes.file.0 && lies_in_it(*page)) {
                    return Err("listed a page of a tensor that is only counted".to_owned());
                }
            }
        }
        for table in &period.tables {
            size_of(model, table.tensor).ok_or("unknown tensor")?;
        }
        for call in &period.calls {
            if !self.begins.iter().any(|(_, begin)| begin.call == *call) {
                return Err("a disk interval of a pass that never began".to_owned());
            }
        }
        Ok(())
    }

    // Models, schedulers and passes.

    fn page(&self) -> u64 {
        self.start.as_ref().map_or(4096, |start| start.page.bytes())
    }

    pub fn start(&self) -> Option<&Start> {
        self.start.as_ref()
    }

    pub fn model(&self, model: ModelNo) -> Option<&Model> {
        self.models.get(&model).map(|(_, model)| model)
    }

    /// Returns the numbers of all models, including those that were unloaded.
    pub fn model_numbers(&self) -> impl Iterator<Item = ModelNo> {
        self.models.keys().copied()
    }

    pub fn matched(&self, moment: Moment) -> Option<Matched> {
        let list = self.list(moment)?;
        let tensors: BTreeSet<TensorNo> = list.reads.iter().map(|read| read.tensor).collect();
        Some(Matched {
            tensors: tensors.len().try_into().unwrap_or(u32::MAX),
            matched: list.matched,
        })
    }

    /// Records that the presence of a model changes at the current line. Does nothing if it's the
    /// same.
    fn set_presence(&mut self, model: ModelNo, presence: Presence, at: Time) {
        if self.presence(model) != Some(presence) {
            self.presences.push((self.lines, model, presence, at));
        }
    }

    fn presences_of(
        &self,
        model: ModelNo,
    ) -> impl DoubleEndedIterator<Item = (usize, Presence, Time)> {
        let of_it = self
            .presences
            .iter()
            .filter(move |(_, of, ..)| *of == model);
        of_it.map(|(line, _, presence, at)| (*line, *presence, *at))
    }

    pub fn presence(&self, model: ModelNo) -> Option<Presence> {
        self.presences_of(model).last().map(|(_, now, _)| now)
    }

    /// Returns the line and time at which the model was last unloaded or began to reload before
    /// `line`. Both are 0 if that never happened.
    fn last_unload(&self, model: ModelNo, line: usize) -> (usize, Time) {
        let mut before = self.presences_of(model).rev();
        let left = before.find(|(at, presence, _)| *at < line && *presence != Presence::Loaded);
        left.map_or((0, Time(0)), |(line, _, at)| (line, at))
    }

    /// Returns whether a pass began after the last unload or reload of its model.
    fn began_after_last_unload(&self, model: ModelNo, begin: &PassBegan) -> bool {
        begin.at >= self.last_unload(model, usize::MAX).1
    }

    /// Returns the models that currently have this presence, and since when.
    fn models_with(&self, presence: Presence) -> BTreeMap<ModelNo, Time> {
        let last = |model: &ModelNo| Some((*model, self.presences_of(*model).last()?));
        let now = self.models.keys().filter_map(last);
        let are = now.filter(|(_, (_, now, _))| *now == presence);
        are.map(|(model, (.., since))| (model, since)).collect()
    }

    pub fn models(&self) -> Vec<ModelNo> {
        let there =
            [Presence::Loading, Presence::Loaded].map(|presence| self.models_with(presence));
        let mut shown: Vec<ModelNo> = there
            .into_iter()
            .flatten()
            .map(|(model, _)| model)
            .collect();
        if shown.is_empty() {
            let gone = self.models_with(Presence::Gone);
            let last = gone.values().max().map_or(0, |last| last.0);
            let late = gone
                .into_iter()
                .filter(|(_, at)| at.0 + SOME_SECONDS >= last);
            shown = late.map(|(model, _)| model).collect();
        }
        shown.sort_by_key(|no| {
            let (line, model) = &self.models[no];
            let read = self.lists.values().filter(|(_, list)| list.model == *no);
            let read = read
                .map(|(_, list)| self.read_bytes(list))
                .max()
                .unwrap_or(0);
            (std::cmp::Reverse((read, model.size_bytes())), *line)
        });
        shown
    }

    /// Returns the total size of the tensors in a graph.
    fn read_bytes(&self, list: &WorkList) -> u64 {
        let tensors: BTreeSet<TensorNo> = list.reads.iter().map(|read| read.tensor).collect();
        let model = self.model(list.model);
        let size = |tensor: &TensorNo| model.and_then(|model| size_of(model, *tensor)).unwrap_or(0);
        tensors.iter().map(size).sum()
    }

    fn most_bytes(&self, stream: Stream) -> u64 {
        let lists = self.lists.values().map(|(_, list)| list);
        let lists = lists.filter(|list| (list.model, list.scheduler) == stream);
        lists.map(|list| self.read_bytes(list)).max().unwrap_or(0)
    }

    /// Returns the sort key of a model. The model whose graphs read the most bytes comes first. If
    /// two are equal, the one whose scheduler appeared first comes first.
    fn rank(&self, model: ModelNo) -> Option<(std::cmp::Reverse<u64>, usize)> {
        let first_list = |stream: Stream| {
            let lists = self.lists.values();
            let of_it = lists.filter(|(_, list)| (list.model, list.scheduler) == stream);
            of_it.map(|(line, _)| *line).min()
        };
        let lists = self.lists.values().map(|(_, list)| list);
        let streams = lists.filter(|list| list.model == model);
        let streams = streams.map(|list| (list.model, list.scheduler));
        streams
            .filter_map(|stream| {
                let most = self.most_bytes(stream);
                Some((std::cmp::Reverse(most), first_list(stream)?))
            })
            .min()
    }

    fn list_of(&self, begin: &PassBegan) -> &WorkList {
        &self.lists[&begin.list].1
    }

    fn stream_of(&self, begin: &PassBegan) -> Stream {
        let list = self.list_of(begin);
        (list.model, list.scheduler)
    }

    /// Returns the passes of a scheduler as indices into `begins`.
    fn stream(&self, stream: Stream) -> Vec<usize> {
        let of = |place: &usize| self.stream_of(&self.begins[*place].1) == stream;
        (0..self.begins.len()).filter(of).collect()
    }

    /// Returns the main scheduler before this line.
    fn main_before(&self, model: ModelNo, line: usize) -> Option<Stream> {
        let mains = self.mains.iter().rev();
        let mut mains = mains.filter(|(since, (of, _))| *since < line && *of == model);
        mains.next().map(|(_, stream)| *stream)
    }

    /// Decides whether the scheduler of the latest pass becomes the main one. This happens if it
    /// has run too many passes since the last pass of the main scheduler, because then that one is
    /// probably no longer used. The limit depends on how much of the model each of them reads.
    fn choose_main(&mut self) {
        let Some((line, begin)) = self.begins.last() else {
            return;
        };
        let this = self.stream_of(begin);
        let Some(main) = self.main_before(this.0, *line) else {
            self.mains.push((*line, this));
            return;
        };
        let back = self
            .begins
            .iter()
            .rev()
            .map(|(_, begin)| self.stream_of(begin));
        let without_main = back.take_while(|stream| *stream != main);
        let passes = without_main.filter(|stream| *stream == this).count();
        let (own, of_main) = (self.most_bytes(this), self.most_bytes(main));
        let harmless = match () {
            () if own > of_main => 0,
            () if own == of_main => 1,
            () => 64,
        };
        if passes > harmless {
            self.mains.push((*line, this));
        }
    }

    fn passes_of(&self, model: ModelNo) -> Vec<usize> {
        self.main_before(model, usize::MAX)
            .map_or(Vec::new(), |stream| self.stream(stream))
    }

    fn kept_passes_of(&self, model: ModelNo) -> Vec<usize> {
        let passes = self.passes_of(model).into_iter().enumerate();
        let kept = passes.filter(|(nth, _)| self.is_kept(model, *nth));
        kept.map(|(_, place)| place).collect()
    }

    /// Returns whether both models were ever present at the same time.
    fn were_present_together(&self, one: ModelNo, other: ModelNo) -> bool {
        let mut there = BTreeSet::new();
        self.presences.iter().any(|(_, model, presence, _)| {
            match presence {
                Presence::Gone => there.remove(model),
                _ => there.insert(*model),
            };
            there.contains(&one) && there.contains(&other)
        })
    }

    pub fn passes(&self, model: ModelNo) -> Vec<Pass> {
        let places = self.passes_of(model);
        (0..places.len())
            .filter(|nth| self.is_kept(model, *nth))
            .map(|nth| self.pass(&places, nth))
            .collect()
    }

    fn pass(&self, places: &[usize], nth: usize) -> Pass {
        let (line, begin) = &self.begins[places[nth]];
        let list = self.list_of(begin);
        let helps = self.models.keys().any(|other| {
            let ranks = self.rank(*other).zip(self.rank(list.model));
            ranks.is_some_and(|(other, this)| other < this)
                && self.were_present_together(*other, list.model)
        });
        // Helper passes are all those since the last pass of this scheduler or of the main one.
        let counted = [
            Some(self.stream_of(begin)),
            self.main_before(list.model, *line),
        ];
        let mut before = self.begins[..places[nth]].iter().rev();
        let before = before.find(|(_, begin)| counted.contains(&Some(self.stream_of(begin))));
        // Passes from before the model was loaded don't count.
        let presences = self.presences_of(list.model).filter(|(at, ..)| at <= line);
        let came = presences.map(|(line, ..)| line).max().unwrap_or(0);
        let first = before.map_or(came, |(line, _)| came.max(line + 1));
        let others = self
            .begins
            .iter()
            .filter(|(other, _)| (first..*line).contains(other));
        let end = self.ends.get(&begin.call);
        let mut shared = BTreeSet::new();
        for (_, period) in self.periods_of(places[nth]) {
            for (other, place) in places.iter().enumerate() {
                if other != nth && period.calls.contains(&self.begins[*place].1.call) {
                    shared.insert(pass_number(other));
                }
            }
        }
        Pass {
            no: pass_number(nth),
            call: begin.call,
            model: list.model,
            kind: kind(begin),
            began: begin.at,
            end: match end {
                Some((_, end)) => PassEnd::Took { ns: end.took_ns },
                None if nth + 1 < places.len() || self.is_quiet(begin) => PassEnd::BrokenOff,
                None => PassEnd::Running,
            },
            tokens: begin.tokens,
            outputs: begin.outputs,
            helpers: if helps {
                0
            } else {
                others.count().try_into().unwrap_or(u32::MAX)
            },
            disk_shared_with: shared.into_iter().collect(),
            text: end.and_then(|(_, end)| end.text.clone()),
        }
    }

    // The state after a pass, and the current one.

    pub fn after(&self, model: ModelNo, pass: PassNo) -> Option<Moment> {
        let places = self.passes_of(model);
        let nth = usize::try_from(pass.0.checked_sub(1)?).ok()?;
        let place = *places.get(nth).filter(|_| self.is_kept(model, nth))?;
        let (began_line, begin) = &self.begins[place];
        let end = self.ends.get(&begin.call).map(|(line, _)| *line);
        let next = places.get(nth + 1).map(|next| self.begins[*next].0);
        let last_period = self.periods_of(place).last().map(|(line, _)| *line);
        let ram_line = match (end, next) {
            (None, None) => self.lines,
            (end, next) => last_period
                .or(end)
                .or(next.map(|next| next - 1))
                .unwrap_or(0),
        };
        Some(Moment {
            model,
            pass: Some(place),
            ram_line,
            home_line: *began_line,
        })
    }

    pub fn now(&self, model: ModelNo) -> Option<Moment> {
        self.model(model)?;
        let pass = self.passes_of(model).last().copied();
        Some(Moment {
            model,
            pass,
            ram_line: self.lines,
            home_line: self.lines,
        })
    }

    /// Returns the number of the pass, counted among the passes of the main scheduler.
    pub fn pass_no(&self, moment: Moment) -> Option<PassNo> {
        let place = self
            .passes_of(moment.model)
            .iter()
            .position(|place| Some(*place) == moment.pass);
        place.map(pass_number)
    }

    pub fn list(&self, moment: Moment) -> Option<&WorkList> {
        moment.pass.map(|place| self.list_of(&self.begins[place].1))
    }

    /// Returns the disk intervals of a pass, without those of other models.
    fn periods_of(&self, place: usize) -> Vec<(usize, &DiskPeriod)> {
        let begin = &self.begins[place].1;
        let model = self.list_of(begin).model;
        let of = |period: &DiskPeriod| period.model == model && period.calls.contains(&begin.call);
        self.periods
            .iter()
            .filter(|(_, period)| of(period))
            .map(|(line, p)| (*line, p))
            .collect()
    }

    // Byte ranges.

    fn asked(&self, model: &Model, pieces: &[Piece]) -> Asked {
        let mut asked = Asked::new();
        for piece in pieces {
            for range in model.ranges(*piece) {
                if range.is_empty() {
                    continue;
                }
                let whole = |(_, tensor): &(TensorNo, &tt_model::Tensor)| {
                    let of = tensor.range;
                    of.file == range.file && of.start <= range.start && range.end <= of.end
                };
                let mut tensors = model.tensors().filter(whole).map(|(no, _)| no);
                let Some(tensor) = tensors.next() else {
                    continue;
                };
                let from = model.tensor(tensor).map_or(0, |tensor| tensor.range.start);
                let ranges = asked.entry(tensor).or_default();
                ranges.push((range.start - from, range.end - from));
                *ranges = merged(std::mem::take(ranges));
            }
        }
        asked
    }

    /// Returns the range of a tensor that is made up of pages without any other data, relative to
    /// its start.
    fn interior(&self, model: &Model, tensor: TensorNo) -> (u64, u64) {
        let Some(tensor) = model.tensor(tensor) else {
            return (0, 0);
        };
        let page = self.page();
        let (from, to) = (
            tensor.range.start.div_ceil(page) * page,
            tensor.range.end / page * page,
        );
        if from >= to {
            (0, 0)
        } else {
            (from - tensor.range.start, to - tensor.range.start)
        }
    }

    fn interior_bytes(&self, model: &Model, tensor: TensorNo) -> u64 {
        let (from, to) = self.interior(model, tensor);
        to - from
    }

    // The contents of RAM.

    fn memory(&self, model: ModelNo, line: usize) -> Memory {
        let mut memory = Memory::default();
        let Some(of) = self.model(model) else {
            return memory;
        };
        let rams = self
            .rams
            .iter()
            .filter(|(at, ram)| *at <= line && ram.model == model);
        let periods = self
            .periods
            .iter()
            .filter(|(at, period)| *at <= line && period.model == model);
        let mut lines: BTreeMap<usize, (Option<&InRam>, Option<&DiskPeriod>)> = BTreeMap::new();
        rams.for_each(|(at, ram)| _ = lines.insert(*at, (Some(ram), None)));
        periods.for_each(|(at, period)| _ = lines.insert(*at, (None, Some(period))));
        // The copies are freed when the model is unloaded or loaded again.
        let left = self
            .presences_of(model)
            .filter(|(_, presence, _)| *presence != Presence::Loaded);
        let left = left.map(|(at, ..)| at).filter(|at| *at <= line);
        left.for_each(|at| _ = lines.entry(at).or_default());
        for (at, (ram, period)) in lines {
            if ram.is_none() && period.is_none() {
                memory.copies.clear();
            }
            if let Some(ram) = ram {
                memory.known = true;
                memory.pages.values_mut().for_each(|page| page.0 = false);
                for (page, unit) in self.pages(of, &ram.pages) {
                    memory.pages.insert(page, (true, unit));
                }
                memory.hidden.clear();
                for table in &ram.tables {
                    *memory.hidden.entry(table.tensor).or_default() += table.bytes;
                }
                memory.counted = self.counted_by(model, of, at);
                memory.copies.clear();
                for tensor in self.copies_named_before(model, at) {
                    memory.copies.insert(tensor, Vec::new());
                }
                for copy in &ram.copies {
                    memory
                        .copies
                        .entry(copy.tensor)
                        .or_default()
                        .push((copy.start, copy.end));
                }
            }
            if let Some(period) = period {
                for (page, unit) in self.pages(of, &period.read) {
                    memory.pages.insert(page, (true, unit));
                }
                for (page, unit) in self.pages(of, &period.gone) {
                    memory.pages.insert(page, (false, unit));
                }
                for table in &period.tables {
                    let most = self.interior_bytes(of, table.tensor);
                    let hidden = memory.hidden.entry(table.tensor).or_default();
                    let more = hidden.saturating_add(table.read_bytes);
                    *hidden = more.saturating_sub(table.gone_bytes).min(most);
                }
            }
        }
        memory
    }

    /// Returns all pages of these runs up to the end of the file, with the order of their folio.
    fn pages(&self, model: &Model, runs: &[PageRun]) -> BTreeMap<(u32, u64), u8> {
        let mut pages = BTreeMap::new();
        for run in runs {
            let file = usize::try_from(run.file.0)
                .ok()
                .and_then(|no| model.files().get(no));
            let last = file.map_or(0, |file| file.size_bytes.div_ceil(self.page()));
            for page in run.pages.start..run.pages.end.min(last) {
                pages.insert((run.file.0, page), run.unit);
            }
        }
        pages
    }

    /// Returns the tensors that are read by row: those that a graph before this line reads this
    /// way, and those for which it's clear from the name, such as the embedding table.
    fn tables_before(&self, model: ModelNo, of: &Model, line: usize) -> BTreeSet<TensorNo> {
        let by_name = of.tensors().filter(|(_, tensor)| {
            use tt_model::Reading::{ByRow, ByRowAndWhole};
            matches!(tensor.reading, ByRow { .. } | ByRowAndWhole { .. })
        });
        let mut tables: BTreeSet<TensorNo> = by_name.map(|(no, _)| no).collect();
        for (at, list) in self.lists.values() {
            if *at < line && list.model == model {
                let rows = list.reads.iter().filter(|read| read.how == How::Rows);
                tables.extend(rows.map(|read| read.tensor));
            }
        }
        tables
    }

    /// Returns the tensors for which a snapshot at this line only reports totals: those that are
    /// read by row, and those without experts that no graph has named yet.
    fn counted_by(&self, model: ModelNo, of: &Model, line: usize) -> BTreeSet<TensorNo> {
        let mut counted: BTreeSet<TensorNo> = of.tensors().map(|(no, _)| no).collect();
        for (at, list) in self.lists.values() {
            if *at < line && list.model == model {
                list.reads
                    .iter()
                    .for_each(|read| _ = counted.remove(&read.tensor));
            }
        }
        for set in of.expert_sets() {
            set.tensors.iter().for_each(|no| _ = counted.remove(no));
        }
        counted.extend(self.tables_before(model, of, line));
        counted
    }

    /// Returns how many of the queried bytes of a copy are in RAM, and for how many this is
    /// unknown.
    fn copy_in_ram(
        &self,
        memory: &Memory,
        tensor: TensorNo,
        size: u64,
        asked: &[(u64, u64)],
    ) -> (u64, u64) {
        let all = length(asked);
        let Some(copy) = memory.copies.get(&tensor) else {
            return (0, all);
        };
        let there = merged(copy.clone());
        let is_part_of_it = 0 < length(&there) && length(&there) < size;
        if memory.counted.contains(&tensor) && is_part_of_it && all < size {
            return (0, all);
        }
        (shared(asked, &there), 0)
    }

    /// Returns the graphs of a model that were reported or used before this line, each with the
    /// line where this happened. Those from before the last unload are left out, because the
    /// tensors may have had other locations then.
    fn lists_before(&self, model: ModelNo, line: usize) -> Vec<(usize, &WorkList)> {
        let told = self.lists.values().map(|(at, list)| (*at, list));
        let used = self
            .begins
            .iter()
            .map(|(at, begin)| (*at, self.list_of(begin)));
        let left = self.last_unload(model, line).0;
        let of_it = told
            .chain(used)
            .filter(|(at, list)| list.model == model && left < *at && *at < line);
        let mut named: Vec<(usize, &WorkList)> = of_it.collect();
        named.sort_by_key(|(at, _)| *at);
        named
    }

    /// Returns the results of all memory searches since the model was loaded, before this line.
    fn placed_before(
        &self,
        model: ModelNo,
        line: usize,
    ) -> impl DoubleEndedIterator<Item = &Placed> {
        let left = self.last_unload(model, line).0;
        let of_it = self.placed.iter();
        let of_it = of_it.filter(move |(at, of)| of.model == model && left < *at && *at < line);
        of_it.map(|(_, placed)| placed)
    }

    fn copies_named_before(&self, model: ModelNo, line: usize) -> BTreeSet<TensorNo> {
        let lists = self.lists_before(model, line).into_iter();
        let reads = lists.flat_map(|(_, list)| &list.reads);
        let read = reads.map(|read| (read.tensor, read.home));
        let placed = self.placed_before(model, line);
        let seen = placed.flat_map(|placed| placed.tensors.iter().copied());
        read.chain(seen)
            .filter(|(_, home)| is_copy(*home))
            .map(|(tensor, _)| tensor)
            .collect()
    }

    /// Returns where the last successful memory search found a tensor. `None` if there wasn't any,
    /// or if a graph names the tensor, because its location takes precedence.
    fn only_placed(&self, model: ModelNo, tensor: TensorNo, line: usize) -> Option<BTreeSet<Home>> {
        if self.homes(model, tensor, line).is_some() {
            return None;
        }
        let seen = |placed: &Placed| -> BTreeSet<Home> {
            let of_it = placed.tensors.iter().filter(|(no, _)| *no == tensor);
            of_it.map(|(_, home)| *home).collect()
        };
        let mut seen = self.placed_before(model, line + 1).rev().map(seen);
        seen.find(|homes| !homes.is_empty())
    }

    /// Returns the locations from which the engine reads a tensor. For each way of reading it, this
    /// is the one in the latest graph that was reported or used up to this line. `None` if no graph
    /// names the tensor.
    fn homes(&self, model: ModelNo, tensor: TensorNo, line: usize) -> Option<BTreeSet<Home>> {
        let named = self.lists_before(model, line + 1);
        let mut homes = BTreeSet::new();
        for how in [How::Whole, How::Rows, How::Experts] {
            let of = |read: &&Read| read.tensor == tensor && read.how == how;
            let latest = named
                .iter()
                .rev()
                .find(|(_, list)| list.reads.iter().any(|r| of(&r)));
            if let Some((_, list)) = latest {
                homes.extend(list.reads.iter().filter(of).map(|read| read.home));
            }
        }
        (!homes.is_empty()).then_some(homes)
    }

    /// Returns how many of the queried bytes are in the page cache, and for how many this is
    /// unknown.
    fn file_in_ram(
        &self,
        model: &Model,
        memory: &Memory,
        tensor: TensorNo,
        asked: &[(u64, u64)],
    ) -> (u64, u64) {
        let all = length(asked);
        if !memory.known {
            return (0, all);
        }
        let of = model
            .tensor(tensor)
            .expect("the queried tensor exists")
            .range;
        let mut listed = 0;
        let interior = self.interior(model, tensor);
        let mut listed_at_the_border = 0;
        for page in of.start / self.page()..of.end.div_ceil(self.page()) {
            if memory
                .pages
                .get(&(of.file.0, page))
                .is_some_and(|(in_ram, _)| *in_ram)
            {
                let bytes = self.bytes_of_page(page, of.start, of.end);
                listed += shared(asked, &[bytes]);
                if !(interior.0 <= bytes.0 && bytes.1 <= interior.1) {
                    listed_at_the_border += shared(asked, &[bytes]);
                }
            }
        }
        let hidden = memory.hidden.get(&tensor).copied().unwrap_or(0);
        let hidden_asked = shared(asked, &[interior]);
        if hidden == 0 {
            (listed, 0)
        } else if hidden_asked == interior.1 - interior.0 {
            (listed.saturating_add(hidden).min(all), 0)
        } else if hidden == interior.1 - interior.0 {
            (listed_at_the_border + hidden_asked, 0)
        } else {
            (listed_at_the_border, hidden_asked)
        }
    }

    /// Returns the part of a page that belongs to a tensor, relative to the start of the tensor.
    fn bytes_of_page(&self, page: u64, start: u64, end: u64) -> (u64, u64) {
        let from = (page * self.page()).clamp(start, end);
        let to = ((page + 1) * self.page()).clamp(start, end);
        (from - start, to - start)
    }

    // What a pass used.

    /// Returns how many of the queried bytes a pass is known to have used, and if it may have used
    /// more, the reason why this is unknown.
    fn used_of(
        &self,
        model: &Model,
        place: usize,
        tensor: TensorNo,
        asked: &[(u64, u64)],
    ) -> (Option<u64>, Option<Reason>) {
        let begin = &self.begins[place].1;
        let hows: BTreeSet<u8> = self
            .ways_to_read(place, tensor, None)
            .into_iter()
            .map(rank_of)
            .collect();
        if hows.is_empty() {
            return (None, None);
        }
        let Some((_, end)) = self.ends.get(&begin.call) else {
            return (None, Some(Reason::NotEnded));
        };
        let size = size_of(model, tensor).expect("the queried tensor exists");
        let all = length(asked);
        if hows.contains(&rank_of(How::Whole)) {
            return (Some(all), None);
        }
        if hows.contains(&rank_of(How::Rows)) {
            let rows = end
                .rows
                .iter()
                .find(|rows| rows.tensor == tensor)
                .map_or(0, |r| r.rows);
            return match rows {
                0 => (None, None),
                _ if all == size => (
                    Some(rows.saturating_mul(row_bytes(model, tensor)).min(size)),
                    None,
                ),
                _ => (None, Some(Reason::RowsAreText)),
            };
        }
        let (chosen, per_token) = self.chosen(place, tensor, end);
        let slice = size / experts_in(model, tensor);
        let seen: Vec<(u64, u64)> = slices(&chosen.seen, slice);
        let sure = shared(asked, &seen);
        let count = chosen.seen.len();
        let complete = begin.tokens == 1 && per_token > 0 && count >= per_token;
        let Some(reason) = chosen.missing.clone().filter(|_| !complete) else {
            return ((sure > 0).then_some(sure), None);
        };
        let mut sure = sure;
        if all == size && per_token > 0 {
            sure = sure.max(slice * u64::try_from(per_token).expect("fits in u64"));
            if begin.tokens == 1 {
                return (Some(sure), None);
            }
        }
        let doubt = (sure < all).then_some(reason);
        ((sure > 0).then_some(sure), doubt)
    }

    /// Returns the ways in which the graph of a pass reads a tensor, optionally only from one
    /// location.
    fn ways_to_read(&self, place: usize, tensor: TensorNo, home: Option<Home>) -> Vec<How> {
        let list = self.list_of(&self.begins[place].1);
        let reads = list.reads.iter().filter(|read| read.tensor == tensor);
        let mut from = reads.filter(|read| home.is_none_or(|home| read.home == home));
        let mut hows = vec![How::Whole, How::Rows, How::Experts];
        let named: Vec<How> = from.by_ref().map(|read| read.how).collect();
        hows.retain(|how| named.contains(how));
        hows
    }

    fn rows(&self, place: usize, tensor: TensorNo) -> u64 {
        let end = self.ends.get(&self.begins[place].1.call);
        let told = end.and_then(|(_, end)| end.rows.iter().find(|rows| rows.tensor == tensor));
        told.map_or(0, |told| told.rows)
    }

    fn has_ended(&self, place: usize) -> bool {
        self.ends.contains_key(&self.begins[place].1.call)
    }

    fn chosen<'a>(
        &self,
        place: usize,
        tensor: TensorNo,
        end: &'a PassEnded,
    ) -> (&'a ChosenExperts, usize) {
        let list = self.list_of(&self.begins[place].1);
        let model = self.model(list.model).expect("the model of a graph exists");
        let set = |tensor| model.tensor(tensor).and_then(|tensor| tensor.expert_set);
        let nth = list
            .experts
            .iter()
            .position(|product| set(product.tensor) == set(tensor));
        let nth = nth.expect("a tensor that is read by expert has an expert multiplication");
        let per_token = usize::try_from(list.experts[nth].used_per_token).expect("fits in usize");
        (&end.experts[nth], per_token)
    }

    fn used(&self, model: &Model, place: usize, asked: &Asked) -> Use {
        let mut sum = 0;
        let mut why = None;
        for (tensor, ranges) in asked {
            let (sure, doubt) = self.used_of(model, place, *tensor, ranges);
            sum += sure.unwrap_or(0);
            why = why.or(doubt);
        }
        match (Some(sum).filter(|sum| *sum > 0), why) {
            (None, None) => Use::No,
            (None, Some(reason)) => Use::Unknown(reason),
            (Some(sum), None) => Use::Yes(Amount::Exactly(sum)),
            (Some(sum), Some(_)) => Use::Yes(Amount::AtLeast(sum)),
        }
    }

    // Disk reads.

    fn disk_in(&self, model: ModelNo, periods: &[&DiskPeriod], asked: &Asked) -> Option<FromDisk> {
        if periods.is_empty() {
            return None;
        }
        let of = self.model(model)?;
        let mut sum = FromDisk::default();
        let (mut used_bytes, mut used_more) = (0u64, false);
        // Size of the rows that each pass looked up, minus the disk reads already attributed to
        // them.
        let mut left: BTreeMap<(TensorNo, usize), u64> = BTreeMap::new();
        for period in periods {
            let ran = |place: &usize| {
                let begin = &self.begins[*place].1;
                self.list_of(begin).model == model && period.calls.contains(&begin.call)
            };
            let passes: Vec<usize> = (0..self.begins.len()).filter(ran).collect();
            let (read_pages, gone_pages) =
                (self.pages(of, &period.read), self.pages(of, &period.gone));
            let mut moved = 0;
            for (tensor, ranges) in asked {
                let place = of.tensor(*tensor).expect("the queried tensor exists").range;
                let whole = length(ranges) == place.len_bytes();
                let in_pages = |pages: &BTreeMap<(u32, u64), u8>, ranges: &[(u64, u64)]| {
                    let of_file = pages.keys().filter(|(file, _)| *file == place.file.0);
                    of_file
                        .map(|(_, page)| self.bytes_of_page(*page, place.start, place.end))
                        .map(|bytes| shared(ranges, &[bytes]))
                        .sum::<u64>()
                };
                let hidden = |bytes: fn(&TableTraffic) -> u64| {
                    let of_this = period.tables.iter().filter(|table| table.tensor == *tensor);
                    let sum = of_this.fold(0, |sum: u64, table| sum.saturating_add(bytes(table)));
                    sum.min(MOST_BYTES)
                };
                let (hidden_read, hidden_gone) = (
                    hidden(|table| table.read_bytes),
                    hidden(|table| table.gone_bytes),
                );
                if !whole && (hidden_read > 0 || hidden_gone > 0) {
                    return None;
                }
                let read = in_pages(&read_pages, ranges) + hidden_read;
                let gone = in_pages(&gone_pages, ranges) + hidden_gone;
                let mut parts = Vec::new();
                let mut more = false;
                for pass in &passes {
                    for how in self.ways_to_read(*pass, *tensor, Some(Home::File)) {
                        if !self.has_ended(*pass) {
                            more = true;
                            continue;
                        }
                        parts.extend(self.known_parts(of, *pass, *tensor, how, ranges));
                        more |= match how {
                            How::Whole => false,
                            How::Rows => !whole && self.rows(*pass, *tensor) > 0,
                            // If only the total is known, the bytes may belong to any expert.
                            How::Experts => {
                                let (all_known, some) = self.experts_known(*pass, *tensor);
                                !all_known || (some && hidden_read > 0)
                            }
                        };
                    }
                }
                let parts = merged(parts);
                let mut used = in_pages(&read_pages, &parts);
                if length(&parts) == length(ranges) {
                    used = read;
                } else if whole {
                    for pass in &passes {
                        if !self
                            .ways_to_read(*pass, *tensor, Some(Home::File))
                            .contains(&How::Rows)
                        {
                            continue;
                        }
                        let rows = self
                            .rows(*pass, *tensor)
                            .saturating_mul(row_bytes(of, *tensor));
                        let left = left
                            .entry((*tensor, *pass))
                            .or_insert(rows.min(place.len_bytes()));
                        let found = (*left).min(read - used);
                        *left -= found;
                        used += found;
                    }
                }
                sum.read_bytes = sum.read_bytes.saturating_add(read);
                used_bytes = used_bytes.saturating_add(used);
                used_more |= more && used < read;
                sum.dropped_bytes = sum.dropped_bytes.saturating_add(gone);
                moved += read + gone;
            }
            sum.uncertain |= period.uncertain && moved > 0;
        }
        sum.used = match used_more {
            true => Amount::AtLeast(used_bytes),
            false => Amount::Exactly(used_bytes),
        };
        Some(sum)
    }

    /// Returns whether all experts that an ended pass used of this tensor are known, and whether
    /// any of them are.
    fn experts_known(&self, place: usize, tensor: TensorNo) -> (bool, bool) {
        let begin = &self.begins[place].1;
        let (chosen, per_token) = self.chosen(place, tensor, &self.ends[&begin.call].1);
        let seen = chosen.seen.len();
        let of_one_token = begin.tokens == 1 && per_token > 0 && seen >= per_token;
        (chosen.missing.is_none() || of_one_token, seen > 0)
    }

    /// Returns the queried ranges that an ended pass is known to have read in this way. For rows,
    /// only their number is known, so the result is empty.
    fn known_parts(
        &self,
        model: &Model,
        place: usize,
        tensor: TensorNo,
        how: How,
        asked: &[(u64, u64)],
    ) -> Vec<(u64, u64)> {
        match how {
            How::Whole => asked.to_vec(),
            How::Rows => Vec::new(),
            How::Experts => {
                let (_, end) = &self.ends[&self.begins[place].1.call];
                let size = size_of(model, tensor).expect("the queried tensor exists");
                let seen = &self.chosen(place, tensor, end).0.seen;
                common(asked, &slices(seen, size / experts_in(model, tensor)))
            }
        }
    }

    // Queries.

    pub fn facts(&self, moment: Moment, pieces: &[Piece]) -> Facts {
        let model = self.model(moment.model).expect("the model exists");
        let asked = self.asked(model, pieces);
        let memory = self.memory(moment.model, moment.ram_line);
        let mut homes = Homes::default();
        // Bytes in the page cache that aren't needed because the engine reads a copy, and bytes for
        // which this is unknown.
        let (mut beside, mut perhaps_beside) = (0, 0);
        for (tensor, ranges) in &asked {
            let all = length(ranges);
            let known = |in_ram_bytes, unknown_bytes| AtHome {
                in_ram_bytes,
                not_in_ram_bytes: all - in_ram_bytes - unknown_bytes,
                unknown_bytes,
            };
            let (in_ram, unknown) = self.file_in_ram(model, &memory, *tensor, ranges);
            let named = self.homes(moment.model, *tensor, moment.home_line);
            let seen = self.only_placed(moment.model, *tensor, moment.home_line);
            match (&named, &seen) {
                (Some(_), _) => {}
                (None, Some(_)) => homes.only_placed_bytes += all,
                (None, None) => homes.unnamed_bytes += all,
            }
            let at = named.or(seen);
            let at = at.unwrap_or_else(|| BTreeSet::from([Home::File]));
            for home in &at {
                let (sum, part) = match home {
                    Home::File => (&mut homes.file, known(in_ram, unknown)),
                    Home::Gpu => (&mut homes.gpu, known(all, 0)),
                    Home::Unknown => (&mut homes.unknown, known(0, all)),
                    Home::Converted | Home::Copied => {
                        let size = size_of(model, *tensor).expect("the queried tensor exists");
                        let (in_ram, unknown) = self.copy_in_ram(&memory, *tensor, size, ranges);
                        let part = known(in_ram, unknown);
                        let converted = *home == Home::Converted;
                        (
                            if converted {
                                &mut homes.converted
                            } else {
                                &mut homes.copied
                            },
                            part,
                        )
                    }
                };
                sum.in_ram_bytes += part.in_ram_bytes;
                sum.not_in_ram_bytes += part.not_in_ram_bytes;
                sum.unknown_bytes += part.unknown_bytes;
            }
            if at.contains(&Home::File) {
                // The engine reads these pages, so they are needed.
            } else if at.contains(&Home::Unknown) {
                perhaps_beside += in_ram + unknown;
            } else {
                beside += in_ram;
                perhaps_beside += unknown;
            }
        }
        let used = moment
            .pass
            .map_or(Use::No, |pass| self.used(model, pass, &asked));
        let mut last_use = None;
        for (nth, place) in self.passes_of(moment.model).into_iter().enumerate() {
            let up_to_this = moment.pass.is_some_and(|this| place <= this);
            let is_asked = up_to_this && self.is_kept(moment.model, nth);
            if is_asked && matches!(self.used(model, place, &asked), Use::Yes(_)) {
                last_use = Some(pass_number(nth));
            }
        }
        Facts {
            size_bytes: asked.values().map(|ranges| length(ranges)).sum(),
            homes,
            beside_copy: match perhaps_beside {
                0 => Amount::Exactly(beside),
                _ => Amount::AtLeast(beside),
            },
            used,
            disk: moment.pass.and_then(|pass| {
                let periods: Vec<&DiskPeriod> = self.periods_of(pass).iter().map(|p| p.1).collect();
                let disk = self.disk_in(moment.model, &periods, &asked)?;
                let so_far = self.is_partial(pass);
                Some(FromDisk { so_far, ..disk })
            }),
            last_use,
        }
    }

    pub fn read_afterwards(&self, moment: Moment, pieces: &[Piece]) -> Option<FromDisk> {
        let model = self.model(moment.model)?;
        let periods = self.periods_after(moment);
        self.disk_in(moment.model, &periods, &self.asked(model, pieces))
    }

    pub fn read_of_no_piece_afterwards(&self, moment: Moment) -> Option<OfNoPiece> {
        of_no_piece(&self.periods_after(moment))
    }

    /// Returns the disk intervals between a pass and the next one, or before the first pass.
    fn periods_after(&self, moment: Moment) -> Vec<&DiskPeriod> {
        let passes = self.passes_of(moment.model);
        let began = |place: &usize| self.begins[*place].1.at;
        let calls: BTreeSet<CallNo> = passes
            .iter()
            .map(|place| self.begins[*place].1.call)
            .collect();
        let from = moment.pass.map(|pass| began(&pass));
        let line = moment.pass.map_or(0, |pass| self.begins[pass].0);
        let next = passes
            .iter()
            .find(|place| moment.pass.is_none_or(|pass| **place > pass));
        let to = next.map(began);
        let periods = self
            .periods
            .iter()
            .filter(|(told, _)| *told > line)
            .map(|(_, period)| period)
            .filter(|period| {
                period.model == moment.model
                    && !period.calls.iter().any(|call| calls.contains(call))
                    && from.is_none_or(|from| period.at > from)
                    && to.is_none_or(|to| period.at <= to)
            });
        periods.collect()
    }

    /// Returns the last `passes` generating passes up to this one.
    pub fn window(&self, moment: Moment, passes: u32) -> Vec<usize> {
        let of = self.kept_passes_of(moment.model).into_iter();
        let up_to_this = of.filter(|place| moment.pass.is_some_and(|this| *place <= this));
        let generating =
            up_to_this.filter(|place| kind(&self.begins[*place].1) == PassKind::Generating);
        let mut last: Vec<usize> = generating
            .rev()
            .take(usize::try_from(passes).unwrap_or(usize::MAX))
            .collect();
        last.reverse();
        last
    }

    /// Returns the passes that processed the same prompt, up to this one. Empty for a generating
    /// pass.
    pub fn prompt(&self, moment: Moment) -> Vec<usize> {
        let mut prompt = Vec::new();
        for place in self.kept_passes_of(moment.model).into_iter().rev() {
            let begin = &self.begins[place].1;
            if moment.pass.is_none_or(|this| place > this) {
                continue;
            }
            let ends_before = !prompt.is_empty() && begin.outputs > 0;
            if kind(begin) == PassKind::Generating || ends_before {
                break;
            }
            prompt.push(place);
        }
        prompt.reverse();
        prompt
    }

    pub fn uses(&self, moment: Moment, run: &[usize], pieces: &[Piece]) -> Uses {
        let model = self.model(moment.model).expect("the model exists");
        let asked = self.asked(model, pieces);
        let mut uses = Uses::default();
        for place in run {
            match self.used(model, *place, &asked) {
                Use::Yes(_) => uses.used += 1,
                Use::Unknown(_) => uses.unknown += 1,
                Use::No => {}
            }
        }
        uses
    }

    pub fn run_disk(&self, moment: Moment, run: &[usize], pieces: &[Piece]) -> Option<FromDisk> {
        let model = self.model(moment.model)?;
        if run.is_empty() {
            return Some(FromDisk::default());
        }
        let mut periods = BTreeMap::new();
        for place in run {
            let of = self.periods_of(*place);
            if of.is_empty() {
                return None;
            }
            periods.extend(of);
        }
        let periods: Vec<&DiskPeriod> = periods.into_values().collect();
        let disk = self.disk_in(moment.model, &periods, &self.asked(model, pieces))?;
        let so_far = run.iter().any(|place| self.is_partial(*place));
        Some(FromDisk { so_far, ..disk })
    }

    /// Returns the disk reads of a pass that can't be assigned to a piece of the model.
    pub fn read_of_no_piece(&self, moment: Moment) -> Option<OfNoPiece> {
        let pass = moment.pass?;
        let periods = self.periods_of(pass);
        let periods: Vec<&DiskPeriod> = periods.iter().map(|(_, period)| *period).collect();
        Some(OfNoPiece {
            so_far: self.is_partial(pass),
            ..of_no_piece(&periods)?
        })
    }

    /// Returns whether more disk intervals can follow for this pass: either it's still running, or
    /// no interval reaches its end.
    fn is_partial(&self, place: usize) -> bool {
        let begin = &self.begins[place].1;
        let Some((_, end)) = self.ends.get(&begin.call) else {
            let list = self.list_of(begin);
            let is_last = self.stream((list.model, list.scheduler)).last() == Some(&place);
            return is_last && !self.is_quiet(begin);
        };
        let ended = begin.at.0.saturating_add(end.took_ns);
        let periods = self.periods_of(place);
        periods.iter().all(|(_, period)| period.at.0 < ended)
    }

    pub fn working_set(&self, moment: Moment, run: &[usize], pieces: &[Piece]) -> WorkingSet {
        let model = self.model(moment.model).expect("the model exists");
        let memory = self.memory(moment.model, moment.ram_line);
        let mut used_bytes = 0;
        let mut more = false;
        let mut pages: BTreeSet<(u32, u64)> = BTreeSet::new();
        let mut other_bytes = 0;
        for (tensor, ranges) in self.asked(model, pieces) {
            let all = self.together(model, run, tensor, &ranges, None);
            used_bytes += all.bytes();
            more |= all.more && all.bytes() < length(&ranges);
            for home in [
                Home::File,
                Home::Converted,
                Home::Copied,
                Home::Gpu,
                Home::Unknown,
            ] {
                let there = self.together(model, run, tensor, &ranges, Some(home));
                if home == Home::File && !memory.counted.contains(&tensor) {
                    pages.extend(self.folio_pages(model, &memory, tensor, &there.parts));
                    other_bytes += there.bytes() - length(&there.parts);
                } else {
                    other_bytes += there.bytes();
                }
            }
        }
        let used = if more {
            Amount::AtLeast(used_bytes)
        } else {
            Amount::Exactly(used_bytes)
        };
        let count = u64::try_from(pages.len()).expect("fits in u64");
        let need = count * self.page() + other_bytes;
        let told = !memory.pages.is_empty();
        WorkingSet {
            used,
            need_bytes: told.then_some(need),
        }
    }

    /// Returns which of the queried bytes these passes used, optionally only from one location.
    fn together(
        &self,
        model: &Model,
        run: &[usize],
        tensor: TensorNo,
        asked: &[(u64, u64)],
        home: Option<Home>,
    ) -> Together {
        let size = size_of(model, tensor).expect("the queried tensor exists");
        let experts = experts_in(model, tensor);
        let whole = length(asked) == size;
        let mut parts = Vec::new();
        let mut rows = 0u64;
        let mut open = false;
        let mut seen: BTreeSet<u32> = BTreeSet::new();
        // A single pass used at least `least` experts. All passes together used at most `unseen`
        // experts whose numbers are unknown.
        let (mut least, mut unseen) = (0, 0);
        for place in run {
            for how in self.ways_to_read(*place, tensor, home) {
                let begin = &self.begins[*place].1;
                let Some((_, end)) = self.ends.get(&begin.call) else {
                    open = true;
                    continue;
                };
                parts.extend(self.known_parts(model, *place, tensor, how, asked));
                match how {
                    How::Whole => {}
                    How::Rows => rows = rows.saturating_add(self.rows(*place, tensor)),
                    How::Experts => {
                        let (chosen, per_token) = self.chosen(*place, tensor, end);
                        seen.extend(&chosen.seen);
                        let number = u64::try_from(chosen.seen.len()).expect("fits in u64");
                        let per_token = u64::try_from(per_token).expect("fits in u64");
                        let one_token = begin.tokens == 1 && per_token > 0;
                        if chosen.missing.is_none() || (one_token && number >= per_token) {
                            continue;
                        }
                        least = least.max(per_token);
                        unseen += if one_token {
                            per_token - number
                        } else {
                            experts
                        };
                    }
                }
            }
        }
        let number = u64::try_from(seen.len()).expect("fits in u64");
        let parts = merged(parts);
        let is_all = length(&parts) == length(asked);
        let known = if whole { number.max(least) } else { number };
        let by_row = rows.saturating_mul(row_bytes(model, tensor)).min(size);
        Together {
            unseen_bytes: if is_all {
                0
            } else {
                (known - number) * (size / experts)
            },
            rows_bytes: if whole { by_row } else { 0 },
            more: open || (number + unseen).min(experts) > known || (rows > 0 && !whole),
            parts,
        }
    }

    /// Returns all pages of the folios that contain these bytes of a tensor.
    fn folio_pages(
        &self,
        model: &Model,
        memory: &Memory,
        tensor: TensorNo,
        bytes: &[(u64, u64)],
    ) -> BTreeSet<(u32, u64)> {
        let of = model
            .tensor(tensor)
            .expect("the queried tensor exists")
            .range;
        let file = usize::try_from(of.file.0).expect("fits in usize");
        let last = model.files()[file].size_bytes.div_ceil(self.page());
        let mut pages = BTreeSet::new();
        for (start, end) in bytes {
            for page in (of.start + start) / self.page()..(of.start + end).div_ceil(self.page()) {
                let unit = memory
                    .pages
                    .get(&(of.file.0, page))
                    .map_or(0, |(_, unit)| *unit);
                let size = 1u64 << unit;
                let first = page / size * size;
                pages.extend((first..(first + size).min(last)).map(|page| (of.file.0, page)));
            }
        }
        pages
    }

    // The state of the engine.

    /// Returns the intervals between consecutive `alive` lines: start, end, whether the process
    /// used the CPU for at least a tenth of the time, and whether it read from disk.
    fn activity_intervals(&self) -> Vec<(u64, u64, bool, bool)> {
        let two = self.alive.windows(2).filter(|two| two[0].at < two[1].at);
        two.map(|two| {
            let (from, to) = (two[0].at.0, two[1].at.0);
            let cpu = two[1].cpu_ns.saturating_sub(two[0].cpu_ns);
            let read = two[1].read_bytes > two[0].read_bytes;
            (from, to, cpu >= (to - from) / 10, read)
        })
        .collect()
    }

    /// Returns the start of the last series of intervals for which `does` is true. `None` if it's
    /// false for the latest interval.
    fn since(&self, does: impl Fn(&(u64, u64, bool, bool)) -> bool) -> Option<u64> {
        let stretches = self.activity_intervals();
        stretches
            .iter()
            .rev()
            .take_while(|stretch| does(stretch))
            .last()
            .map(|stretch| stretch.0)
    }

    /// Returns the last time at which the process was seen using the CPU or reading from disk.
    fn last_active(&self) -> u64 {
        let active = self
            .activity_intervals()
            .into_iter()
            .filter(|(_, _, computes, reads)| *computes || *reads);
        active.map(|(_, to, _, _)| to).max().unwrap_or(0)
    }

    fn last_look(&self) -> u64 {
        self.alive.iter().map(|alive| alive.at.0).max().unwrap_or(0)
    }

    /// Returns whether a pass without an end event must be over. Only valid if no later pass has
    /// begun.
    fn is_quiet(&self, begin: &PassBegan) -> bool {
        let list = self.list_of(begin);
        let is_gone = self.presence(list.model) == Some(Presence::Gone);
        if self.target_gone.is_some() || is_gone || !self.began_after_last_unload(list.model, begin)
        {
            return true;
        }
        let on_gpu = list.reads.iter().any(|read| read.home == Home::Gpu);
        let since = begin.at.0.max(self.last_active());
        !on_gpu && self.last_look().saturating_sub(since) >= SOME_SECONDS
    }

    pub fn engine(&self) -> Engine {
        let (state, since) = self.state();
        Engine {
            state,
            since: Time(since),
            now: self.now,
            swap_bytes: self.alive.last().map(|alive| alive.swap_bytes),
        }
    }

    fn state(&self) -> (EngineState, u64) {
        if let Some(at) = self.target_gone {
            return (EngineState::Ended, at.0);
        }
        let loaded = self.models_with(Presence::Loaded);
        // The passes of the loaded models, each since its model was loaded.
        let begins: Vec<&(usize, PassBegan)> = self
            .begins
            .iter()
            .filter(|(_, begin)| {
                let model = self.list_of(begin).model;
                loaded.contains_key(&model) && self.began_after_last_unload(model, begin)
            })
            .collect();
        // Time of the last begin or end of a pass of this model, as known at this line.
        let sign_at = |model: ModelNo, line: usize| {
            let known = begins.iter().filter(|(at, _)| *at <= line);
            let known = known.filter(|(_, begin)| self.list_of(begin).model == model);
            let sign = known.map(|(_, begin)| match self.ends.get(&begin.call) {
                Some((at, end)) if *at <= line => begin.at.0.saturating_add(end.took_ns),
                _ => begin.at.0,
            });
            sign.max()
        };
        // Time since which passes of this model have followed each other without a long pause.
        // `None` if the last one was too long ago.
        let since = |model: &ModelNo| {
            let last = sign_at(*model, self.lines)?;
            let is_late = self.now.0.saturating_sub(last) < SOME_SECONDS;
            let of_model = begins
                .iter()
                .filter(|(_, begin)| self.list_of(begin).model == *model);
            let first = of_model.rev().find(|(line, begin)| {
                let before = sign_at(*model, line - 1);
                before.is_none_or(|sign| begin.at.0.saturating_sub(sign) >= SOME_SECONDS)
            });
            first.filter(|_| is_late).map(|(_, begin)| begin.at.0)
        };
        if let Some(since) = loaded.keys().filter_map(since).min() {
            return (EngineState::Live, since);
        }
        let is_open = |begin: &PassBegan| {
            let list = self.list_of(begin);
            let last = self.stream((list.model, list.scheduler)).last().copied();
            let is_last = last.is_some_and(|last| self.begins[last].1.call == begin.call);
            is_last && !self.ends.contains_key(&begin.call)
        };
        let open: Vec<&(usize, PassBegan)> = begins
            .iter()
            .filter(|(_, begin)| is_open(begin))
            .copied()
            .collect();
        let running = open.iter().filter(|(_, begin)| !self.is_quiet(begin));
        if let Some(began) = running.map(|(_, begin)| begin.at.0).max() {
            return (EngineState::Working, began);
        }
        if let Some(since) = self.models_with(Presence::Loading).values().min() {
            return (EngineState::Loading, since.0);
        }
        let sign = loaded
            .keys()
            .filter_map(|model| sign_at(*model, self.lines))
            .max();
        if !open.is_empty() {
            let sign = sign.expect("an open pass has begun");
            return (EngineState::Idle, sign.max(self.last_active()));
        }
        // This is the state unless the process has been using the CPU for some time.
        let (state, since) = if let Some(sign) = sign {
            (EngineState::Idle, sign)
        } else if let Some(first) = loaded.values().min() {
            (EngineState::Waiting, first.0)
        } else {
            let gone = self.models_with(Presence::Gone);
            (
                EngineState::NoModel,
                gone.values().max().map_or(0, |last| last.0),
            )
        };
        let computing = self.since(|(_, _, computes, _)| *computes);
        let busy = computing.map(|from| from.max(since));
        match busy.filter(|from| self.last_look().saturating_sub(*from) >= SOME_SECONDS) {
            Some(from) => (EngineState::NoPasses, from),
            None => (state, since),
        }
    }
}

/// Returns the sum of the disk reads that can't be assigned to a piece of the model. `None` if
/// there are no intervals.
fn of_no_piece(periods: &[&DiskPeriod]) -> Option<OfNoPiece> {
    let sum = |bytes: fn(&DiskPeriod) -> u64| {
        let of_each = periods.iter().map(|period| bytes(period));
        of_each.fold(0, u64::saturating_add)
    };
    (!periods.is_empty()).then(|| OfNoPiece {
        again_bytes: sum(|period| period.again_bytes),
        other_bytes: sum(|period| period.other_bytes),
        so_far: false,
    })
}

fn pass_number(nth: usize) -> PassNo {
    PassNo(u64::try_from(nth).expect("fits in u64") + 1)
}

fn kind(begin: &PassBegan) -> PassKind {
    if begin.outputs >= begin.tokens {
        PassKind::Generating
    } else {
        PassKind::Prompt
    }
}

fn is_copy(home: Home) -> bool {
    matches!(home, Home::Converted | Home::Copied)
}

fn rank_of(how: How) -> u8 {
    match how {
        How::Whole => 0,
        How::Rows => 1,
        How::Experts => 2,
    }
}

fn size_of(model: &Model, tensor: TensorNo) -> Option<u64> {
    model.tensor(tensor).map(|tensor| tensor.range.len_bytes())
}

fn experts_in(model: &Model, tensor: TensorNo) -> u64 {
    let set = model.tensor(tensor).and_then(|tensor| tensor.expert_set);
    let set = set.and_then(|set| model.expert_set(set));
    set.map_or(1, |set| u64::from(set.experts))
}

fn row_bytes(model: &Model, tensor: TensorNo) -> u64 {
    let Some(tensor) = model.tensor(tensor) else {
        return 0;
    };
    let rows = tensor
        .shape
        .iter()
        .skip(1)
        .fold(1u64, |rows, length| rows.saturating_mul(*length));
    tensor.range.len_bytes().checked_div(rows).unwrap_or(0)
}

fn slices(experts: &[u32], slice: u64) -> Vec<(u64, u64)> {
    let one = |expert: &u32| (u64::from(*expert) * slice, (u64::from(*expert) + 1) * slice);
    merged(experts.iter().map(one).collect())
}

/// Sorts the ranges and merges those that overlap or are adjacent.
fn merged(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ranges.retain(|(start, end)| start < end);
    ranges.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (start, end) in ranges {
        match merged.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => merged.push((start, end)),
        }
    }
    merged
}

fn length(ranges: &[(u64, u64)]) -> u64 {
    ranges.iter().map(|(start, end)| end - start).sum()
}

/// Returns the intersection of two lists of ranges.
fn common(one: &[(u64, u64)], other: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let pairs = one
        .iter()
        .flat_map(|a| other.iter().map(move |b| (a.0.max(b.0), a.1.min(b.1))));
    pairs.filter(|(start, end)| start < end).collect()
}

fn shared(one: &[(u64, u64)], other: &[(u64, u64)]) -> u64 {
    length(&common(one, other))
}
