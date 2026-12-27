//! A session without shortcuts. It keeps every observation, and answers each question by going
//! through all of them again, with sets of page numbers. It is far too slow for a large model, and
//! so simple that one can see that it is right.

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

/// Bytes of tensors, counted from the start of each. No byte stands there twice.
type Asked = BTreeMap<TensorNo, Vec<(u64, u64)>>;

/// All passes of one scheduler over one model.
type Stream = (ModelNo, SchedulerNo);

#[derive(Default, Debug)]
pub struct Slow {
    start: Option<Start>,
    /// With each: the number of its line, counted from 1.
    models: BTreeMap<ModelNo, (usize, Model)>,
    /// Every change of whether a model was there, with its line and its time.
    presences: Vec<(usize, ModelNo, Presence, Time)>,
    lists: BTreeMap<ListNo, (usize, WorkList)>,
    placed: Vec<(usize, Placed)>,
    rams: Vec<(usize, InRam)>,
    begins: Vec<(usize, PassBegan)>,
    /// The schedulers whose passes count or have counted, each with the line of the pass since which
    /// they do.
    mains: Vec<(usize, Stream)>,
    ends: BTreeMap<CallNo, (usize, PassEnded)>,
    periods: Vec<(usize, DiskPeriod)>,
    alive: Vec<Alive>,
    target_gone: Option<Time>,
    now: Time,
    lines: usize,
    /// The oldest pass of each model that can be asked for. All of them, where nothing stands.
    kept: BTreeMap<ModelNo, PassNo>,
}

/// A model at some moment.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Moment {
    pub model: ModelNo,
    /// The place of the pass among all begins.
    pass: Option<usize>,
    /// The last line that counts for what is in RAM.
    ram_line: usize,
    /// The last line that counts for where the engine reads a tensor.
    home_line: usize,
}

/// What several passes used of a tensor.
struct Together {
    /// The bytes that are known, in ascending order.
    parts: Vec<(u64, u64)>,
    /// The size of further experts that were used. Nobody saw which.
    unseen_bytes: u64,
    /// The size of the rows that were looked up, as if none came twice.
    rows_bytes: u64,
    /// It may have been more.
    more: bool,
}

impl Together {
    fn bytes(&self) -> u64 {
        (length(&self.parts) + self.unseen_bytes).max(self.rows_bytes)
    }
}

/// What is in RAM.
#[derive(Default, Debug)]
struct Memory {
    known: bool,
    /// Every page that was ever named: whether it is in RAM, and the size of its unit.
    pages: BTreeMap<(u32, u64), (bool, u8)>,
    hidden: BTreeMap<TensorNo, u64>,
    copies: BTreeMap<TensorNo, Vec<(u64, u64)>>,
    /// The tensors with rows. Of their copies only the number of bytes was told.
    tables: BTreeSet<TensorNo>,
    /// The tensors of whose pages only the sum was told.
    counted: BTreeSet<TensorNo>,
}

impl Slow {
    /// Answers from now on as if the passes before this one were forgotten.
    pub fn keep_from(&mut self, model: ModelNo, oldest: PassNo) {
        self.kept.insert(model, oldest);
    }

    fn is_kept(&self, model: ModelNo, nth: usize) -> bool {
        let oldest = self.kept.get(&model);
        oldest.is_none_or(|oldest| numbered(nth) >= *oldest)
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
                self.becomes(model, Presence::Loaded, at);
                time = at;
            }
            Observation::ModelLoading { model, at } => {
                self.becomes(model, Presence::Loading, at);
                time = at;
            }
            Observation::ModelLoaded { model, at } => {
                self.becomes(model, Presence::Loaded, at);
                time = at;
            }
            Observation::ModelGone { model, at } => {
                self.becomes(model, Presence::Gone, at);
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
                // It uses its model, unless it began before that went away and is told late.
                if self.is_of_now(model, &pass) {
                    self.becomes(model, Presence::Loaded, pass.at);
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

    // Whether an observation fits what came before.

    fn check(&self, observation: &Observation) -> Result<(), String> {
        if matches!(observation, Observation::Start(_)) != self.start.is_none() {
            return Err("the start has to come first, and only once".to_owned());
        }
        match observation {
            Observation::Start(_)
            | Observation::Alive(_)
            | Observation::Lost { .. }
            | Observation::SourceChanged { .. } => Ok(()),
            Observation::ModelFound { model, table, .. } => {
                if self.models.contains_key(model) {
                    return Err("two models have the same number".to_owned());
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
                    Some(Presence::Loading) => Err("it loads already".to_owned()),
                    _ => Ok(()),
                }
            }
            Observation::ModelLoaded { model, .. } => self.known(*model).map(|_| ()),
            Observation::ModelGone { model, .. } => match self.presence(*model) {
                None | Some(Presence::Gone) => {
                    Err("a model went away that was not there".to_owned())
                }
                _ => Ok(()),
            },
            Observation::List(list) => self.check_list(list),
            Observation::Placed(placed) => {
                let model = self.known(placed.model)?;
                if self.presence(placed.model) != Some(Presence::Loaded) {
                    return Err("it is not loaded".to_owned());
                }
                let mut tensors = placed.tensors.iter();
                match tensors.all(|(tensor, _)| model.tensor(*tensor).is_some()) {
                    true => Ok(()),
                    false => Err("no such tensor".to_owned()),
                }
            }
            Observation::InRam(ram) => self.check_ram(ram),
            Observation::PassBegan(pass) => self.check_begin(pass),
            Observation::PassEnded(pass) => self.check_end(pass),
            Observation::Disk(period) => self.check_period(period),
            Observation::TargetGone { .. } => match self.target_gone {
                Some(_) => Err("the target ended twice".to_owned()),
                None => Ok(()),
            },
        }
    }

    fn known(&self, model: ModelNo) -> Result<&Model, String> {
        self.model(model).ok_or("nobody knows the model".to_owned())
    }

    fn check_list(&self, list: &WorkList) -> Result<(), String> {
        let model = self.known(list.model)?;
        if let Some((_, other)) = self.lists.get(&list.list) {
            return if other == list {
                Ok(())
            } else {
                Err("two lists have one number".to_owned())
            };
        }
        let mut sets = BTreeSet::new();
        for product in &list.experts {
            let tensor = model.tensor(product.tensor).ok_or("no such tensor")?;
            let set = tensor.expert_set.ok_or("a product without experts")?;
            let experts = model.expert_set(set).map_or(0, |set| set.experts);
            if !sets.insert(set) || product.used_per_token > experts {
                return Err("a product that cannot be".to_owned());
            }
        }
        for read in &list.reads {
            let tensor = model.tensor(read.tensor).ok_or("no such tensor")?;
            let by = |how: How| {
                list.reads
                    .iter()
                    .any(|r| r.tensor == read.tensor && r.how == how)
            };
            if by(How::Experts) && by(How::Rows) {
                return Err("read by row and by expert".to_owned());
            }
            if read.how == How::Experts && !tensor.expert_set.is_some_and(|set| sets.contains(&set))
            {
                return Err("experts without a product".to_owned());
            }
        }
        let tensors: BTreeSet<TensorNo> = list.reads.iter().map(|read| read.tensor).collect();
        if usize::try_from(list.matched).map_or(true, |matched| matched > tensors.len()) {
            return Err("more matched than read".to_owned());
        }
        Ok(())
    }

    fn check_ram(&self, ram: &InRam) -> Result<(), String> {
        let model = self.known(ram.model)?;
        self.check_runs(model, &ram.pages)?;
        for copy in &ram.copies {
            let size = size_of(model, copy.tensor).ok_or("no such tensor")?;
            if copy.start > copy.end || copy.end > size {
                return Err("a copy larger than its tensor".to_owned());
            }
        }
        let mut hidden: BTreeMap<TensorNo, u64> = BTreeMap::new();
        for table in &ram.tables {
            size_of(model, table.tensor).ok_or("no such tensor")?;
            let sum = hidden.entry(table.tensor).or_default();
            *sum = sum.saturating_add(table.bytes);
            if *sum > self.interior_bytes(model, table.tensor) {
                return Err("more of a table than there is".to_owned());
            }
        }
        Ok(())
    }

    fn check_runs(&self, model: &Model, runs: &[PageRun]) -> Result<(), String> {
        for run in runs {
            let file = usize::try_from(run.file.0)
                .ok()
                .and_then(|no| model.files().get(no));
            let file = file.ok_or("no such file")?;
            let pages = file.size_bytes.div_ceil(self.page());
            let nothing = run.pages.start == run.pages.end;
            if run.pages.start > run.pages.end || (!nothing && run.pages.start >= pages) {
                return Err("pages behind the end of the file".to_owned());
            }
            if run.unit > 30 {
                return Err("a unit that no kernel has".to_owned());
            }
        }
        Ok(())
    }

    fn check_begin(&self, pass: &PassBegan) -> Result<(), String> {
        let (_, list) = self.lists.get(&pass.list).ok_or("an unknown list")?;
        let stream = (list.model, list.scheduler);
        if self.begins.iter().any(|(_, other)| other.call == pass.call) {
            return Err("a call began twice".to_owned());
        }
        if let Some(before) = self.stream(stream).last() {
            let before = &self.begins[*before].1;
            if before.call >= pass.call || before.at > pass.at {
                return Err("a call that goes back".to_owned());
            }
        }
        Ok(())
    }

    fn check_end(&self, pass: &PassEnded) -> Result<(), String> {
        let begin = self
            .begins
            .iter()
            .find(|(_, begin)| begin.call == pass.call);
        let (_, begin) = begin.ok_or("a pass ended that never began")?;
        if self.ends.contains_key(&pass.call) {
            return Err("a pass ended twice".to_owned());
        }
        let list = self.list_of(begin);
        let model = self.known(list.model)?;
        if pass.experts.len() != list.experts.len() {
            return Err("experts for other products".to_owned());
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
                return Err("experts that are not there".to_owned());
            }
        }
        let by_row = list.reads.iter().filter(|read| read.how == How::Rows);
        let by_row: BTreeSet<TensorNo> = by_row.map(|read| read.tensor).collect();
        let told: BTreeSet<TensorNo> = pass.rows.iter().map(|rows| rows.tensor).collect();
        if by_row != told || pass.rows.len() != told.len() {
            return Err("rows of other tables".to_owned());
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
            return Err("a period that goes back".to_owned());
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
                let bytes = model.tensor(tensor).expect("it has a number").range;
                let lies_in_it = |page: u64| {
                    bytes.start <= page * self.page() && (page + 1) * self.page() <= bytes.end
                };
                let mut pages = listed.keys();
                if pages.any(|(file, page)| *file == bytes.file.0 && lies_in_it(*page)) {
                    return Err("a page that must not be listed".to_owned());
                }
            }
        }
        for table in &period.tables {
            size_of(model, table.tensor).ok_or("no such tensor")?;
        }
        for call in &period.calls {
            if !self.begins.iter().any(|(_, begin)| begin.call == *call) {
                return Err("a period of a pass that never began".to_owned());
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

    /// Of every model that was ever loaded.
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

    /// From this line on it is so, unless it was before.
    fn becomes(&mut self, model: ModelNo, presence: Presence, at: Time) {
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

    /// The line and the time at which the model went away or was loaded again for the last time before
    /// some line.
    fn left(&self, model: ModelNo, line: usize) -> (usize, Time) {
        let mut before = self.presences_of(model).rev();
        let left = before.find(|(at, presence, _)| *at < line && *presence != Presence::Loaded);
        left.map_or((0, Time(0)), |(line, _, at)| (line, at))
    }

    /// Whether a pass began since then.
    fn is_of_now(&self, model: ModelNo, begin: &PassBegan) -> bool {
        begin.at >= self.left(model, usize::MAX).1
    }

    /// The models of which it is so now, each with the time since which it is.
    fn that_are(&self, presence: Presence) -> BTreeMap<ModelNo, Time> {
        let last = |model: &ModelNo| Some((*model, self.presences_of(*model).last()?));
        let now = self.models.keys().filter_map(last);
        let are = now.filter(|(_, (_, now, _))| *now == presence);
        are.map(|(model, (.., since))| (model, since)).collect()
    }

    pub fn models(&self) -> Vec<ModelNo> {
        let there = [Presence::Loading, Presence::Loaded].map(|presence| self.that_are(presence));
        let mut shown: Vec<ModelNo> = there
            .into_iter()
            .flatten()
            .map(|(model, _)| model)
            .collect();
        if shown.is_empty() {
            let gone = self.that_are(Presence::Gone);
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

    /// The size of all tensors that a list names.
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

    /// Models of which most is read first, and of two of which as much is read the one whose
    /// scheduler came first.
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

    /// The places of the passes of a stream among all begins.
    fn stream(&self, stream: Stream) -> Vec<usize> {
        let of = |place: &usize| self.stream_of(&self.begins[*place].1) == stream;
        (0..self.begins.len()).filter(of).collect()
    }

    /// The scheduler whose passes counted before this line.
    fn main_before(&self, model: ModelNo, line: usize) -> Option<Stream> {
        let mains = self.mains.iter().rev();
        let mut mains = mains.filter(|(since, (of, _))| *since < line && *of == model);
        mains.next().map(|(_, stream)| *stream)
    }

    /// Looks back from the pass that has just begun, up to the last one of the scheduler whose
    /// passes count so far. When too many of the new one stand there, that one does not come back.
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

    /// Whether the engine had both after some line.
    fn were_there_together(&self, one: ModelNo, other: ModelNo) -> bool {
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
                && self.were_there_together(*other, list.model)
        });
        // Back to the last one that is no helper of this pass.
        let counted = [
            Some(self.stream_of(begin)),
            self.main_before(list.model, *line),
        ];
        let mut before = self.begins[..places[nth]].iter().rev();
        let before = before.find(|(_, begin)| counted.contains(&Some(self.stream_of(begin))));
        // But not to one before the model came.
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
                    shared.insert(numbered(other));
                }
            }
        }
        Pass {
            no: numbered(nth),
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

    // The moment after a pass.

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

    /// The number of the pass in its own row.
    pub fn pass_no(&self, moment: Moment) -> Option<PassNo> {
        let place = self
            .passes_of(moment.model)
            .iter()
            .position(|place| Some(*place) == moment.pass);
        place.map(numbered)
    }

    pub fn list(&self, moment: Moment) -> Option<&WorkList> {
        moment.pass.map(|place| self.list_of(&self.begins[place].1))
    }

    /// The periods of a pass, of its own model only.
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

    // What is asked for.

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

    /// The bytes that lie wholly in pages of this tensor.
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

    // What is in RAM.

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
        // The copies are given back with the model.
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
                memory.tables = self.tables_before(model, of, at);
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

    /// Every page of some runs, with the size of its unit. The file ends the last run.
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

    /// The tensors that a list reads by row, or that every engine reads so.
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

    /// The tensors of which a `ram` line at this place lists no page that lies wholly in them: those
    /// with rows, and those that no list has named by then.
    fn counted_by(&self, model: ModelNo, of: &Model, line: usize) -> BTreeSet<TensorNo> {
        let mut counted: BTreeSet<TensorNo> = of.tensors().map(|(no, _)| no).collect();
        for (at, list) in self.lists.values() {
            if *at < line && list.model == model {
                list.reads
                    .iter()
                    .for_each(|read| _ = counted.remove(&read.tensor));
            }
        }
        counted.extend(self.tables_before(model, of, line));
        counted
    }

    /// The bytes in RAM of a part of a copy, and those of which nobody knows it.
    fn of_copy(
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
        if memory.tables.contains(&tensor) && is_part_of_it && all < size {
            return (0, all);
        }
        (shared(asked, &there), 0)
    }

    /// The lists of a model that were told or used before some line, each time with the line of it.
    /// Those from before the model came say nothing about where the engine reads it.
    fn named_before(&self, model: ModelNo, line: usize) -> Vec<(usize, &WorkList)> {
        let told = self.lists.values().map(|(at, list)| (*at, list));
        let used = self
            .begins
            .iter()
            .map(|(at, begin)| (*at, self.list_of(begin)));
        let left = self.left(model, line).0;
        let of_it = told
            .chain(used)
            .filter(|(at, list)| list.model == model && left < *at && *at < line);
        let mut named: Vec<(usize, &WorkList)> = of_it.collect();
        named.sort_by_key(|(at, _)| *at);
        named
    }

    /// Where somebody has seen tensors of the model since it came, before this line.
    fn placed_before(
        &self,
        model: ModelNo,
        line: usize,
    ) -> impl DoubleEndedIterator<Item = &Placed> {
        let left = self.left(model, line).0;
        let of_it = self.placed.iter();
        let of_it = of_it.filter(move |(at, of)| of.model == model && left < *at && *at < line);
        of_it.map(|(_, placed)| placed)
    }

    fn copies_named_before(&self, model: ModelNo, line: usize) -> BTreeSet<TensorNo> {
        let lists = self.named_before(model, line).into_iter();
        let reads = lists.flat_map(|(_, list)| &list.reads);
        let read = reads.map(|read| (read.tensor, read.home));
        let placed = self.placed_before(model, line);
        let seen = placed.flat_map(|placed| placed.tensors.iter().copied());
        read.chain(seen)
            .filter(|(_, home)| is_copy(*home))
            .map(|(tensor, _)| tensor)
            .collect()
    }

    /// Where somebody has seen a tensor that no list names up to this line.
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

    /// Where the engine reads a tensor: for each way of reading it, as the latest list says that
    /// was used or came up to this line. None as long as no list names it.
    fn homes(&self, model: ModelNo, tensor: TensorNo, line: usize) -> Option<BTreeSet<Home>> {
        let named = self.named_before(model, line + 1);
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

    /// Bytes of a tensor that are in RAM from the file, and bytes of which nobody knows it.
    fn of_file(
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
        let of = model.tensor(tensor).expect("it was asked for").range;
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

    /// The part of a page that belongs to a tensor, counted from the start of the tensor.
    fn bytes_of_page(&self, page: u64, start: u64, end: u64) -> (u64, u64) {
        let from = (page * self.page()).clamp(start, end);
        let to = ((page + 1) * self.page()).clamp(start, end);
        (from - start, to - start)
    }

    // What a pass used.

    /// What an ended pass surely used of one tensor, and the reason why it may have been more.
    fn used_of(
        &self,
        model: &Model,
        place: usize,
        tensor: TensorNo,
        asked: &[(u64, u64)],
    ) -> (Option<u64>, Option<Reason>) {
        let begin = &self.begins[place].1;
        let hows: BTreeSet<u8> = self
            .hows(place, tensor, None)
            .into_iter()
            .map(rank_of)
            .collect();
        if hows.is_empty() {
            return (None, None);
        }
        let Some((_, end)) = self.ends.get(&begin.call) else {
            return (None, Some(Reason::NotEnded));
        };
        let size = size_of(model, tensor).expect("it was asked for");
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
            sure = sure.max(slice * u64::try_from(per_token).expect("a small number"));
            if begin.tokens == 1 {
                return (Some(sure), None);
            }
        }
        let doubt = (sure < all).then_some(reason);
        ((sure > 0).then_some(sure), doubt)
    }

    /// The ways in which the list of a pass reads a tensor, from any home or from one.
    fn hows(&self, place: usize, tensor: TensorNo, home: Option<Home>) -> Vec<How> {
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
        let model = self.model(list.model).expect("a list has a model");
        let set = |tensor| model.tensor(tensor).and_then(|tensor| tensor.expert_set);
        let nth = list
            .experts
            .iter()
            .position(|product| set(product.tensor) == set(tensor));
        let nth = nth.expect("a tensor that is read by expert has a product");
        let per_token = usize::try_from(list.experts[nth].used_per_token).expect("a small number");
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

    // What came from the disk.

    fn disk_in(&self, model: ModelNo, periods: &[&DiskPeriod], asked: &Asked) -> Option<FromDisk> {
        if periods.is_empty() {
            return None;
        }
        let of = self.model(model)?;
        let mut sum = FromDisk::default();
        let (mut used_bytes, mut used_more) = (0u64, false);
        // The bytes of the rows that a pass looked up, and that were not found among those read yet.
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
                let place = of.tensor(*tensor).expect("it was asked for").range;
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
                    for how in self.hows(*pass, *tensor, Some(Home::File)) {
                        if !self.has_ended(*pass) {
                            more = true;
                            continue;
                        }
                        parts.extend(self.known_parts(of, *pass, *tensor, how, ranges));
                        more |= match how {
                            How::Whole => false,
                            How::Rows => !whole && self.rows(*pass, *tensor) > 0,
                            // Bytes that are only counted can belong to any expert.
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
                            .hows(*pass, *tensor, Some(Home::File))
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

    /// Of a pass that has ended: whether all experts are known that it used of this tensor, and
    /// whether any is.
    fn experts_known(&self, place: usize, tensor: TensorNo) -> (bool, bool) {
        let begin = &self.begins[place].1;
        let (chosen, per_token) = self.chosen(place, tensor, &self.ends[&begin.call].1);
        let seen = chosen.seen.len();
        let of_one_token = begin.tokens == 1 && per_token > 0 && seen >= per_token;
        (chosen.missing.is_none() || of_one_token, seen > 0)
    }

    /// The bytes of a tensor that an ended pass is known to have read in one way.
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
                let size = size_of(model, tensor).expect("it was asked for");
                let seen = &self.chosen(place, tensor, end).0.seen;
                common(asked, &slices(seen, size / experts_in(model, tensor)))
            }
        }
    }

    // The answers.

    pub fn facts(&self, moment: Moment, pieces: &[Piece]) -> Facts {
        let model = self.model(moment.model).expect("a moment has a model");
        let asked = self.asked(model, pieces);
        let memory = self.memory(moment.model, moment.ram_line);
        let mut homes = Homes::default();
        // The bytes of the file that are in RAM for nothing, and those of which nobody can say it.
        let (mut beside, mut perhaps_beside) = (0, 0);
        for (tensor, ranges) in &asked {
            let all = length(ranges);
            let known = |in_ram_bytes, unknown_bytes| AtHome {
                in_ram_bytes,
                not_in_ram_bytes: all - in_ram_bytes - unknown_bytes,
                unknown_bytes,
            };
            let (in_ram, unknown) = self.of_file(model, &memory, *tensor, ranges);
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
                        let size = size_of(model, *tensor).expect("it was asked for");
                        let (in_ram, unknown) = self.of_copy(&memory, *tensor, size, ranges);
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
                // The engine reads them there.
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
                last_use = Some(numbered(nth));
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
                let so_far = self.is_told_so_far(pass);
                Some(FromDisk { so_far, ..disk })
            }),
            last_use,
        }
    }

    pub fn read_afterwards(&self, moment: Moment, pieces: &[Piece]) -> Option<FromDisk> {
        let model = self.model(moment.model)?;
        let periods = self.periods_behind(moment);
        self.disk_in(moment.model, &periods, &self.asked(model, pieces))
    }

    pub fn read_of_no_piece_afterwards(&self, moment: Moment) -> Option<OfNoPiece> {
        of_no_piece(&self.periods_behind(moment))
    }

    /// Those between a pass and the next one, or before the first one.
    fn periods_behind(&self, moment: Moment) -> Vec<&DiskPeriod> {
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

    /// The last so many generating passes up to this one.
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

    /// The passes that read the same prompt, up to this one.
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
        let model = self.model(moment.model).expect("a moment has a model");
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
        let so_far = run.iter().any(|place| self.is_told_so_far(*place));
        Some(FromDisk { so_far, ..disk })
    }

    /// What a pass read of which no line says to which piece it belongs. Every line about the pass
    /// has its two numbers.
    pub fn read_of_no_piece(&self, moment: Moment) -> Option<OfNoPiece> {
        let pass = moment.pass?;
        let periods = self.periods_of(pass);
        let periods: Vec<&DiskPeriod> = periods.iter().map(|(_, period)| *period).collect();
        Some(OfNoPiece {
            so_far: self.is_told_so_far(pass),
            ..of_no_piece(&periods)?
        })
    }

    /// Whether another period of a pass can come: it runs, or no period reaches up to its end.
    fn is_told_so_far(&self, place: usize) -> bool {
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
        let model = self.model(moment.model).expect("a moment has a model");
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
                    pages.extend(self.units(model, &memory, tensor, &there.parts));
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
        let count = u64::try_from(pages.len()).expect("a count");
        let need = count * self.page() + other_bytes;
        let told = !memory.pages.is_empty();
        WorkingSet {
            used,
            need_bytes: told.then_some(need),
        }
    }

    /// What some passes used of a tensor, at one home or at any.
    fn together(
        &self,
        model: &Model,
        run: &[usize],
        tensor: TensorNo,
        asked: &[(u64, u64)],
        home: Option<Home>,
    ) -> Together {
        let size = size_of(model, tensor).expect("it was asked for");
        let experts = experts_in(model, tensor);
        let whole = length(asked) == size;
        let mut parts = Vec::new();
        let mut rows = 0u64;
        let mut open = false;
        let mut seen: BTreeSet<u32> = BTreeSet::new();
        // One pass used at least so many experts, and all of them together at most so many that
        // nobody saw.
        let (mut least, mut unseen) = (0, 0);
        for place in run {
            for how in self.hows(*place, tensor, home) {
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
                        let number = u64::try_from(chosen.seen.len()).expect("a count");
                        let per_token = u64::try_from(per_token).expect("a small number");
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
        let number = u64::try_from(seen.len()).expect("a count");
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

    /// All pages of the units in which some bytes of a tensor lie.
    fn units(
        &self,
        model: &Model,
        memory: &Memory,
        tensor: TensorNo,
        bytes: &[(u64, u64)],
    ) -> BTreeSet<(u32, u64)> {
        let of = model.tensor(tensor).expect("it was asked for").range;
        let file = usize::try_from(of.file.0).expect("a small number");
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

    // What the engine does.

    /// Between two lines of the counters: when it began and ended, whether the target computed, and
    /// whether it read.
    fn stretches(&self) -> Vec<(u64, u64, bool, bool)> {
        let two = self.alive.windows(2).filter(|two| two[0].at < two[1].at);
        two.map(|two| {
            let (from, to) = (two[0].at.0, two[1].at.0);
            let cpu = two[1].cpu_ns.saturating_sub(two[0].cpu_ns);
            let read = two[1].read_bytes > two[0].read_bytes;
            (from, to, cpu >= (to - from) / 10, read)
        })
        .collect()
    }

    /// Since when the target does something without a break, up to the last look at it.
    fn since(&self, does: impl Fn(&(u64, u64, bool, bool)) -> bool) -> Option<u64> {
        let stretches = self.stretches();
        stretches
            .iter()
            .rev()
            .take_while(|stretch| does(stretch))
            .last()
            .map(|stretch| stretch.0)
    }

    /// The last time at which the target was seen to compute or to read.
    fn last_active(&self) -> u64 {
        let active = self
            .stretches()
            .into_iter()
            .filter(|(_, _, computes, reads)| *computes || *reads);
        active.map(|(_, to, _, _)| to).max().unwrap_or(0)
    }

    fn last_look(&self) -> u64 {
        self.alive.iter().map(|alive| alive.at.0).max().unwrap_or(0)
    }

    /// Whether a pass without an end, and without one behind it, cannot be running any more.
    fn is_quiet(&self, begin: &PassBegan) -> bool {
        let list = self.list_of(begin);
        let is_gone = self.presence(list.model) == Some(Presence::Gone);
        if self.target_gone.is_some() || is_gone || !self.is_of_now(list.model, begin) {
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
        let loaded = self.that_are(Presence::Loaded);
        // The passes since each of these was loaded.
        let begins: Vec<&(usize, PassBegan)> = self
            .begins
            .iter()
            .filter(|(_, begin)| {
                let model = self.list_of(begin).model;
                loaded.contains_key(&model) && self.is_of_now(model, begin)
            })
            .collect();
        // The last time at which a pass of this model began or ended, as it was known at some line.
        let sign_at = |model: ModelNo, line: usize| {
            let known = begins.iter().filter(|(at, _)| *at <= line);
            let known = known.filter(|(_, begin)| self.list_of(begin).model == model);
            let sign = known.map(|(_, begin)| match self.ends.get(&begin.call) {
                Some((at, end)) if *at <= line => begin.at.0.saturating_add(end.took_ns),
                _ => begin.at.0,
            });
            sign.max()
        };
        // Since when its passes have followed each other without a long pause.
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
        if let Some(since) = self.that_are(Presence::Loading).values().min() {
            return (EngineState::Loading, since.0);
        }
        let sign = loaded
            .keys()
            .filter_map(|model| sign_at(*model, self.lines))
            .max();
        if !open.is_empty() {
            let sign = sign.expect("a pass has begun");
            return (EngineState::Idle, sign.max(self.last_active()));
        }
        // What it does, unless it computes.
        let (state, since) = if let Some(sign) = sign {
            (EngineState::Idle, sign)
        } else if let Some(first) = loaded.values().min() {
            (EngineState::Waiting, first.0)
        } else {
            let gone = self.that_are(Presence::Gone);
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

/// Every line about some passes has two numbers that belong to no piece.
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

fn numbered(nth: usize) -> PassNo {
    PassNo(u64::try_from(nth).expect("a count") + 1)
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

/// The same bytes in ascending order, each once.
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

/// The bytes that stand in both.
fn common(one: &[(u64, u64)], other: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let pairs = one
        .iter()
        .flat_map(|a| other.iter().map(move |b| (a.0.max(b.0), a.1.min(b.1))));
    pairs.filter(|(start, end)| start < end).collect()
}

fn shared(one: &[(u64, u64)], other: &[(u64, u64)]) -> u64 {
    length(&common(one, other))
}
