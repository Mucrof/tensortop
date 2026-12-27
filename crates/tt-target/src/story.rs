//! Tells the session what the engine does, in the words of the model file: which tensors a pass
//! reads, where each of them is, and which experts it uses.

use std::{
    collections::{BTreeMap, HashMap},
    mem,
    sync::Arc,
};

use tt_model::{Model, SetNo, TensorNo, TensorType};
use tt_probe::Taken;
use tt_session::{
    CallNo, ChosenExperts, DiskPeriod, ExpertProduct, Home, How, InRam, ListNo, ModelNo,
    Observation, PassBegan, PassEnded, Read, Reason, SchedulerNo, Source, SourceState, Start,
    TableRows, Time, WorkList,
};

use crate::{
    calls::Message,
    files::{Files, OnDisk},
    list::{List, News, Weight, WeightNo},
    memory::{Address, Mappings, Process},
    ram::Ram,
};

/// A period names so many passes at most. No engine computes more while a period is taken.
const MOST_PASSES: usize = 1000;

/// Notes from now on which pages of further models come and leave, and gives the time since when.
pub type Follow<'a> = dyn Fn(&mut [OnDisk]) -> Result<u64, Reason> + 'a;

/// A list in the words of the model file.
#[derive(Clone)]
struct Told {
    list: ListNo,
    /// The weights that are read by row, with their names in the file.
    tables: Vec<(WeightNo, TensorNo)>,
    /// For each product of the engine's list, its place in the list that was told.
    products: Vec<Option<usize>>,
    n_products: usize,
}

/// What is known about one scheduler.
struct Scheduler {
    no: SchedulerNo,
    model: ModelNo,
    /// The place of the model among the files.
    on_disk: usize,
}

/// A call that was told and has not ended.
struct Running {
    list: Arc<List>,
    told: Told,
    scheduler: Address,
}

pub struct Story<'a, T> {
    process: Process,
    files: Files,
    /// The beginning of a letter with which the words of a scheduler ended. The next word goes on
    /// with it.
    unfinished: HashMap<Address, Vec<u8>>,
    tell: T,
    /// When the session began, on the clock of the events.
    began_ns: u64,
    /// Every weight that a list has named, and where it is.
    weights: Vec<(Weight, Home)>,
    maps: Mappings,
    cache_bytes: Option<u64>,
    schedulers: HashMap<Address, Scheduler>,
    /// The models that the engine has loaded, by their place among the files.
    models: BTreeMap<usize, ModelNo>,
    next_scheduler: u32,
    next_model: u32,
    lists: Vec<WorkList>,
    /// The last list of each scheduler, so that it is translated only once.
    last: HashMap<Address, (Arc<List>, Option<Told>)>,
    running: HashMap<u64, Running>,
    /// A check has failed, and nothing about the tensors is believed any more.
    failed: bool,
    /// None when nobody can see what is in RAM.
    ram: Option<Ram>,
    follow: Option<&'a Follow<'a>>,
    /// The kernel says what it reads. For files in memory it does not.
    sees_disk: bool,
    /// The passes that a period can still belong to, each with its model. There is none when nobody
    /// knows what the pass computes, and it was not told. Nor is there one when the pass began before
    /// the model was followed, because some of what it read was not seen.
    passes: BTreeMap<u64, Option<ModelNo>>,
    /// When the last period ended.
    watched: Time,
}

/// Whether the kernel says what it reads of these models. Of one that lies in memory nothing is ever
/// read, and there are no events for its pages.
pub fn state_of_disk(models: &[OnDisk]) -> SourceState {
    if models.is_empty() || !models.iter().all(OnDisk::lies_in_memory) {
        return SourceState::Working;
    }
    let what = "events for the pages of a file that lies in memory";
    SourceState::Missing(Reason::KernelLacks(what.to_owned()))
}

impl<'a, T: FnMut(Observation)> Story<'a, T> {
    /// Tells nothing about RAM and the disk.
    pub fn new(process: Process, files: Files, began_ns: u64, tell: T) -> Story<'a, T> {
        Story {
            process,
            files,
            unfinished: HashMap::new(),
            tell,
            began_ns,
            weights: Vec::new(),
            maps: Mappings::default(),
            cache_bytes: None,
            schedulers: HashMap::new(),
            models: BTreeMap::new(),
            next_scheduler: 1,
            next_model: 1,
            lists: Vec::new(),
            last: HashMap::new(),
            running: HashMap::new(),
            failed: false,
            ram: None,
            follow: None,
            sees_disk: false,
            passes: BTreeMap::new(),
            watched: Time(0),
        }
    }

    /// Tells of RAM and the disk as well. The models that were found so far are followed already.
    pub fn watching(mut self, mut ram: Ram, follow: &'a Follow<'a>) -> Story<'a, T> {
        for model in &mut self.files.found {
            model.followed_ns = Some(self.began_ns);
            ram.add(&model.model);
        }
        (self.ram, self.follow) = (Some(ram), Some(follow));
        self
    }

    /// Tells the start and the models that were found, so that they are known before the first pass.
    pub fn begin(&mut self, start: Start, now_ns: u64) {
        let disk = (Source::Disk, SourceState::Working);
        self.sees_disk = start.sources.contains(&disk);
        self.tell(Observation::Start(start));
        for on_disk in 0..self.files.found.len() {
            self.model(on_disk, self.time(now_ns));
        }
        if let Some(ram) = &mut self.ram {
            ram.ask_all(true, now_ns);
        }
    }

    /// Comes once a second. `missed` is the number of page events that nobody has noted, and
    /// `swap_bytes` how much of the engine is swapped out.
    pub fn second(&mut self, missed: u64, swap_bytes: u64, now_ns: u64) {
        let ram = self.ram.as_mut();
        let lost = ram.map_or(0, |ram| ram.second(missed, swap_bytes, now_ns));
        self.lost_pages(lost, now_ns);
    }

    /// The same number, when everything ends. Nobody asks again what is in RAM.
    pub fn missed(&mut self, missed: u64, now_ns: u64) {
        let lost = self.ram.as_mut().map_or(0, |ram| ram.lost(missed));
        self.lost_pages(lost, now_ns);
    }

    fn lost_pages(&mut self, count: u64, now_ns: u64) {
        if count > 0 && self.sees_disk {
            let (source, at) = (Source::Disk, self.time(now_ns));
            self.tell(Observation::Lost { source, count, at });
        }
    }

    /// Nobody waits for an answer about RAM any more.
    pub fn stop_asking(&mut self) {
        if let Some(ram) = &mut self.ram {
            ram.stop_asking();
        }
    }

    pub fn tell(&mut self, observation: Observation) {
        (self.tell)(observation);
    }

    pub fn time(&self, at_ns: u64) -> Time {
        Time(at_ns.saturating_sub(self.began_ns))
    }

    /// Takes what the other thread says. `now_ns` is the time of it.
    pub fn take(&mut self, message: Message, now_ns: u64) {
        match message {
            // Whoever sets the probes sees to this one.
            Message::ReturnsTo(_) => {}
            Message::News(news) => self.news(news, now_ns),
            Message::Began {
                call,
                at_ns,
                scheduler,
                list,
            } => {
                if !self.failed {
                    self.began(call, at_ns, scheduler, list, now_ns);
                }
            }
            Message::Ended {
                call,
                took_ns,
                experts,
                words,
            } => self.ended(call, took_ns, &experts, words.as_deref()),
            Message::Lost { count, at_ns } => {
                let (count, at) = (u64::from(count), self.time(at_ns));
                self.tell(Observation::Lost {
                    source: Source::Tensors,
                    count,
                    at,
                });
            }
            Message::Period {
                taken,
                calls,
                others,
                elsewhere_bytes,
            } => self.period(taken, &calls, others, elsewhere_bytes),
            Message::Answer(answer) => {
                let ram = self.ram.as_mut();
                if let Some(why) = ram.and_then(|ram| ram.answered(answer, now_ns)) {
                    let (source, at) = (Source::Ram, self.time(now_ns));
                    let state = SourceState::Missing(why);
                    self.tell(Observation::SourceChanged { source, state, at });
                }
            }
            Message::Settled => {
                let differed = self.ram.as_mut().map_or(0, |ram| ram.settled(now_ns));
                self.lost_pages(differed, now_ns);
            }
        }
        self.tell_ram(now_ns);
    }

    /// Tells what is in RAM of the models of which something new is known.
    fn tell_ram(&mut self, now_ns: u64) {
        let Some(ram) = &mut self.ram else {
            return;
        };
        let at = Time(now_ns.saturating_sub(self.began_ns));
        for (on_disk, model) in &self.models {
            if let Some((pages, copies, tables)) = ram.due(*on_disk) {
                (self.tell)(Observation::InRam(InRam {
                    model: *model,
                    at,
                    pages,
                    copies,
                    tables,
                }));
            }
        }
    }

    fn period(&mut self, taken: Taken, calls: &[u64], others: bool, elsewhere_bytes: u64) {
        let Some(ram) = &mut self.ram else {
            return;
        };
        let mut moved = ram.moved(&taken);
        if !self.sees_disk {
            ram.tell_all(&moved);
            moved.clear();
        }
        // A call says when it has ended a period, and it may have looked at the clock before the last
        // one was over.
        let at = Time(taken.ended_ns.saturating_sub(self.began_ns)).max(self.watched);
        self.watched = at;
        // A call that is no pass was not told, and it reads nothing.
        let passes = || {
            calls
                .iter()
                .filter_map(|call| Some((*call, *self.passes.get(call)?)))
        };
        let known = || passes().filter_map(|(call, model)| Some((call, model?)));
        let ran: Vec<(u64, ModelNo)> = known().take(MOST_PASSES).collect();
        let unknown = others || passes().count() > ran.len();
        for (on_disk, moved) in moved.into_iter().enumerate() {
            // Nobody looked at the files of this model while the period ran, so it does not say that
            // nothing was read.
            let followed_ns = self.files.found[on_disk].followed_ns;
            if followed_ns.is_none_or(|since_ns| taken.ended_ns < since_ns) {
                continue;
            }
            let own = |model: &&ModelNo| ran.iter().any(|(_, of)| of == *model);
            let model = self.models.get(&on_disk);
            let Some(model) = model.filter(|m| ram.is_news(on_disk, &moved, own(m))) else {
                continue;
            };
            let has_read =
                !moved.read.is_empty() || moved.tables.iter().any(|table| table.read_bytes > 0);
            (self.tell)(Observation::Disk(DiskPeriod {
                model: *model,
                calls: ran.iter().map(|(call, _)| CallNo(*call)).collect(),
                at,
                read: moved.read,
                gone: moved.gone,
                tables: moved.tables,
                again_bytes: moved.again_bytes,
                other_bytes: elsewhere_bytes,
                uncertain: has_read && (unknown || moved.by_others),
            }));
        }
        // No later period belongs to a call before these.
        if let Some(first) = calls.iter().min() {
            self.passes = self.passes.split_off(first);
        }
    }

    fn news(&mut self, news: News, now_ns: u64) {
        if news.forgotten {
            // The engine has thrown a model away, and what it has loaded since is not known yet.
            let at = self.time(now_ns);
            for (_, model) in mem::take(&mut self.models) {
                self.tell(Observation::ModelGone { model, at });
            }
            self.weights.clear();
            self.schedulers.clear();
            self.unfinished.clear();
            self.last.clear();
            if let Some(ram) = &mut self.ram {
                ram.forget();
            }
        }
        self.cache_bytes = news.cache_bytes.or(self.cache_bytes);
        if news.weights.is_empty() {
            return;
        }
        self.maps = self.process.mappings().unwrap_or_default();
        self.files.look(&self.maps);
        self.follow_new(now_ns);
        for weight in news.weights {
            let home = home(&weight, &self.maps, &self.files);
            self.weights.push((weight, home));
        }
    }

    /// The models that were found since the last time are followed as well.
    fn follow_new(&mut self, now_ns: u64) {
        let (Some(ram), Some(follow)) = (&mut self.ram, self.follow) else {
            return;
        };
        let new = self.files.found.get_mut(ram.models()..);
        let Some(new) = new.filter(|new| !new.is_empty()) else {
            return;
        };
        let at = Time(now_ns.saturating_sub(self.began_ns));
        let since_ns = match follow(new) {
            Ok(since_ns) => since_ns,
            Err(why) => return self.stop_watching(why, at),
        };
        for model in new {
            model.followed_ns = Some(since_ns);
            ram.add(&model.model);
        }
        ram.ask_all(true, since_ns);
        let state = state_of_disk(&self.files.found);
        let sees_disk = state == SourceState::Working;
        if mem::replace(&mut self.sees_disk, sees_disk) != sees_disk {
            let source = Source::Disk;
            self.tell(Observation::SourceChanged { source, state, at });
        }
    }

    fn began(&mut self, call: u64, at_ns: u64, scheduler: Address, list: Arc<List>, now_ns: u64) {
        // Not every call is a pass. One that moves the engine's memory of the text reads no weight,
        // and one without tokens is no step in a text.
        let (false, Some(tokens)) = (list.reads.is_empty(), list.tokens) else {
            return;
        };
        let at = self.time(at_ns);
        let known = self
            .last
            .get(&scheduler)
            .filter(|(last, _)| Arc::ptr_eq(last, &list));
        let told = match known {
            Some((_, told)) => told.clone(),
            None => {
                let told = self.translate(scheduler, &list, at, now_ns);
                self.last.insert(scheduler, (list.clone(), told.clone()));
                told
            }
        };
        let Some(told) = told else {
            self.keep(call, at_ns, None);
            self.tell(Observation::Lost {
                source: Source::Tensors,
                count: 1,
                at,
            });
            return;
        };
        self.keep(call, at_ns, Some(scheduler));
        let outputs = list.outputs.unwrap_or(tokens).min(tokens);
        let (call_no, list_no) = (CallNo(call), told.list);
        self.tell(Observation::PassBegan(PassBegan {
            call: call_no,
            at,
            list: list_no,
            tokens,
            outputs,
        }));
        let running = Running {
            list,
            told,
            scheduler,
        };
        self.running.insert(call, running);
    }

    /// Remembers which model a pass computes, for the periods that name it. When nobody takes periods,
    /// nothing would ever be forgotten.
    fn keep(&mut self, call: u64, at_ns: u64, scheduler: Option<Address>) {
        if self.ram.is_none() {
            return;
        }
        let of = scheduler.and_then(|at| self.schedulers.get(&at));
        let is_seen = |of: &&Scheduler| {
            let followed_ns = self.files.found[of.on_disk].followed_ns;
            followed_ns.is_some_and(|since_ns| since_ns <= at_ns)
        };
        let model = of.filter(is_seen).map(|of| of.model);
        self.passes.insert(call, model);
    }

    /// The text of the words that went into a pass, by their numbers.
    fn text(&mut self, scheduler: Address, words: Option<&[u32]>) -> Option<String> {
        // Without the words of this pass, nobody knows how the letter goes on.
        let mut bytes = self.unfinished.remove(&scheduler).unwrap_or_default();
        let on_disk = self.schedulers.get(&scheduler)?.on_disk;
        let of = self.files.found.get(on_disk)?.words.as_ref()?;
        for word in words? {
            bytes.extend(of.get(*word).unwrap_or("\u{fffd}".as_bytes()));
        }
        let (text, rest) = letters(&bytes);
        if !rest.is_empty() {
            self.unfinished.insert(scheduler, rest.to_vec());
        }
        Some(text)
    }

    fn ended(&mut self, call: u64, took_ns: u64, experts: &[ChosenExperts], words: Option<&[u32]>) {
        let Some(run) = self.running.remove(&call) else {
            return;
        };
        // Whatever still seems to run began before this call on the same thread, or runs beside it.
        // It is kept as long as few do.
        if self.running.len() > 64 {
            self.running.clear();
        }
        let mut joined = vec![ChosenExperts::default(); run.told.n_products];
        for (chosen, place) in experts.iter().zip(&run.told.products) {
            if let Some(joined) = place.and_then(|place| joined.get_mut(place)) {
                joined.seen.extend(&chosen.seen);
                joined.seen.sort_unstable();
                joined.seen.dedup();
                joined.missing = joined.missing.take().or_else(|| chosen.missing.clone());
            }
        }
        let mut rows: Vec<TableRows> = Vec::new();
        for (weight, tensor) in &run.told.tables {
            let looked_up = run
                .list
                .rows
                .iter()
                .filter(|r| r.0 == *weight)
                .fold(0, |sum: u64, r| sum.saturating_add(r.1));
            match rows.iter_mut().find(|r| r.tensor == *tensor) {
                Some(known) => known.rows = known.rows.saturating_add(looked_up),
                None => rows.push(TableRows {
                    tensor: *tensor,
                    rows: looked_up,
                }),
            }
        }
        let call = CallNo(call);
        let text = self.text(run.scheduler, words);
        self.tell(Observation::PassEnded(PassEnded {
            call,
            took_ns,
            experts: joined,
            rows,
            text,
        }));
    }

    /// Says a list in the words of the model file, and tells the session when it is a new one. None
    /// when no file fits, or when the file contradicts the list.
    fn translate(
        &mut self,
        scheduler: Address,
        list: &List,
        at: Time,
        now_ns: u64,
    ) -> Option<Told> {
        let (scheduler, model_no, on_disk) = self.scheduler(scheduler, list, at)?;
        if let Some(name) = self.misplaced(list, &self.files.found[on_disk]) {
            self.failed = true;
            let why = Reason::UnknownLayout(format!("the place of {name}"));
            let (source, state) = (Source::Tensors, SourceState::Missing(why));
            self.tell(Observation::SourceChanged { source, state, at });
            return None;
        }

        if let Some(name) = self.other_file(list, &self.files.found[on_disk]) {
            self.stop_watching(Reason::OtherFile(name), at);
        }

        let found = &self.files.found[on_disk];
        let model = &found.model;
        let mut experts: Vec<(SetNo, ExpertProduct)> = Vec::new();
        let mut products = Vec::new();
        for product in &list.products {
            let tensor = model.find(&self.weights.get(product.weight.0)?.0.name);
            let set = tensor.and_then(|t| Some((t, model.tensor(t)?.expert_set?)));
            products.push(set.map(|(tensor, set)| {
                let known = experts.iter().position(|(other, _)| *other == set);
                known.unwrap_or_else(|| {
                    experts.push((
                        set,
                        ExpertProduct {
                            tensor,
                            used_per_token: product.used,
                        },
                    ));
                    experts.len() - 1
                })
            }));
        }
        let (mut reads, mut tables, mut matched) = (Vec::new(), Vec::new(), Vec::new());
        for (no, how) in &list.reads {
            let (weight, home) = self.weights.get(no.0)?;
            // The engine makes a few tensors itself, and nothing in the file belongs to them.
            let Some(tensor) = model.find(&weight.name) else {
                continue;
            };
            let of_known_set = |(set, _): &(SetNo, ExpertProduct)| {
                model
                    .tensor(tensor)
                    .is_some_and(|t| t.expert_set == Some(*set))
            };
            let how = match how {
                // Nobody knows where the slice of each expert begins.
                How::Experts if !experts.iter().any(of_known_set) => How::Whole,
                how => *how,
            };
            if how == How::Rows {
                tables.push((*no, tensor));
            }
            let home = match self.maps.at(weight.data) {
                Some(m) if *home == Home::File && found.file_at(m).is_none() => Home::Unknown,
                _ => *home,
            };
            let read = Read { tensor, how, home };
            if !reads.contains(&read) {
                reads.push(read);
            }
            if is_same(weight, model, tensor) && !matched.contains(&tensor) {
                matched.push(tensor);
            }
        }
        let experts: Vec<ExpertProduct> = experts.into_iter().map(|(_, product)| product).collect();
        let n_products = experts.len();
        let mut new = WorkList {
            list: ListNo(0),
            model: model_no,
            scheduler,
            reads,
            experts,
            matched: u32::try_from(matched.len()).unwrap_or(u32::MAX),
            cache_bytes: self.cache_bytes,
        };
        // A list that comes again keeps its number.
        let same = |old: &&WorkList| {
            WorkList {
                list: old.list,
                ..new.clone()
            } == **old
        };
        let known = self.lists.iter().find(same).map(|old| old.list);
        let list = known.unwrap_or_else(|| {
            new.list = ListNo(u32::try_from(self.lists.len()).unwrap_or(u32::MAX - 1) + 1);
            self.lists.push(new.clone());
            (self.tell)(Observation::List(new.clone()));
            if let Some(ram) = &mut self.ram {
                let copy = |weight: &Weight, home| {
                    matches!(home, Home::Converted | Home::Copied)
                        .then_some((weight.data, weight.size_bytes))
                };
                let named = list.reads.iter().filter_map(|(no, how)| {
                    let (weight, home) = self.weights.get(no.0)?;
                    Some((model.find(&weight.name)?, *how, copy(weight, *home)))
                });
                ram.named(on_disk, named, now_ns);
            }
            new.list
        });
        Some(Told {
            list,
            tables,
            products,
            n_products,
        })
    }

    /// The number of a model. It is told when it is new.
    fn model(&mut self, on_disk: usize, at: Time) -> ModelNo {
        if let Some(known) = self.models.get(&on_disk) {
            return *known;
        }
        let model = ModelNo(self.next_model);
        self.next_model += 1;
        self.models.insert(on_disk, model);
        let found = &self.files.found[on_disk];
        let (table, read_ahead_bytes) = (found.model.table().clone(), found.read_ahead_bytes);
        self.tell(Observation::ModelFound {
            model,
            at,
            table,
            read_ahead_bytes,
        });
        model
    }

    /// The model that a scheduler computes.
    fn scheduler(
        &mut self,
        at: Address,
        list: &List,
        time: Time,
    ) -> Option<(SchedulerNo, ModelNo, usize)> {
        // Where one was thrown away, another can come to lie that computes another model.
        let on_disk = self.best_model(list)?;
        let known = self.schedulers.get(&at);
        if let Some(known) = known.filter(|known| known.on_disk == on_disk) {
            return Some((known.no, known.model, known.on_disk));
        }
        let model = self.model(on_disk, time);
        let no = SchedulerNo(self.next_scheduler);
        self.next_scheduler += 1;
        self.schedulers.insert(at, Scheduler { no, model, on_disk });
        Some((no, model, on_disk))
    }

    /// The model in whose files most of these weights lie, and among equals the one that names most
    /// of them with the same type and size. A helper model has the same names as the main one.
    fn best_model(&self, list: &List) -> Option<usize> {
        let weights = || {
            list.reads
                .iter()
                .filter_map(|(no, _)| Some(&self.weights.get(no.0)?.0))
        };
        let score = |on_disk: &OnDisk| {
            let inside = |w: &&Weight| {
                self.maps
                    .at(w.data)
                    .is_some_and(|m| on_disk.file_at(m).is_some())
            };
            let model = &on_disk.model;
            let same = |w: &&Weight| model.find(&w.name).is_some_and(|t| is_same(w, model, t));
            (
                weights().filter(inside).count(),
                weights().filter(same).count(),
            )
        };
        let scores: Vec<(usize, usize)> = self.files.found.iter().map(score).collect();
        let best = scores.iter().max().filter(|best| **best != (0, 0))?;
        // The first of the best: the files stand in the order in which they were found.
        scores.iter().position(|score| score == best)
    }

    /// The name of a file that has weights of this model and is none of its files.
    fn other_file(&self, list: &List, on_disk: &OnDisk) -> Option<String> {
        self.ram.as_ref()?;
        let mut looked_at: Vec<Address> = Vec::new();
        list.reads.iter().find_map(|(no, _)| {
            let weight = &self.weights.get(no.0)?.0;
            let mapping = self.maps.at(weight.data)?;
            mapping.file.as_ref()?;
            on_disk.model.find(&weight.name)?;
            if looked_at.contains(&mapping.start) || on_disk.file_at(mapping).is_some() {
                return None;
            }
            looked_at.push(mapping.start);
            self.files.name_at(mapping)
        })
    }

    /// The pages that are watched are not all of those that the engine reads. So nothing more is said
    /// about RAM and the disk.
    fn stop_watching(&mut self, why: Reason, at: Time) {
        let had_ram = self.ram.take().is_some();
        let saw_disk = mem::take(&mut self.sees_disk);
        self.passes.clear();
        let state = SourceState::Missing(why);
        for (source, worked) in [(Source::Ram, had_ram), (Source::Disk, saw_disk)] {
            if worked {
                let state = state.clone();
                self.tell(Observation::SourceChanged { source, state, at });
            }
        }
    }

    /// The first weight that lies in a file of the model, and not where the file has it.
    fn misplaced(&self, list: &List, on_disk: &OnDisk) -> Option<String> {
        let wrong = |weight: &&Weight| {
            let Some(mapping) = self.maps.at(weight.data) else {
                return false;
            };
            let Some(file) = on_disk.file_at(mapping) else {
                return false;
            };
            let tensor = on_disk
                .model
                .find(&weight.name)
                .and_then(|t| on_disk.model.tensor(t));
            !tensor.is_some_and(|t| {
                usize::try_from(t.range.file.0) == Ok(file)
                    && t.range.start == mapping.in_file(weight.data)
            })
        };
        let mut weights = list
            .reads
            .iter()
            .filter_map(|(no, _)| Some(&self.weights.get(no.0)?.0));
        weights.find(wrong).map(|weight| weight.name.clone())
    }
}

/// Makes text of bytes. The beginning of a letter at the end is left over.
fn letters(bytes: &[u8]) -> (String, &[u8]) {
    let (mut text, mut rest) = (String::new(), bytes);
    while let Err(why) = str::from_utf8(rest) {
        let (sound, behind) = rest.split_at(why.valid_up_to());
        text.push_str(str::from_utf8(sound).unwrap_or_default());
        let Some(wrong) = why.error_len() else {
            return (text, behind);
        };
        text.push(char::REPLACEMENT_CHARACTER);
        rest = &behind[wrong..];
    }
    text.push_str(str::from_utf8(rest).unwrap_or_default());
    (text, &[])
}

/// Whether the file has a tensor of the same type and size under this number.
fn is_same(weight: &Weight, model: &Model, tensor: TensorNo) -> bool {
    model
        .tensor(tensor)
        .is_some_and(|t| t.ty == TensorType(weight.ty) && t.range.len_bytes() == weight.size_bytes)
}

/// Decided by the address alone. The names of the engine's buffers are no guide.
fn home(weight: &Weight, maps: &Mappings, files: &Files) -> Home {
    match maps.at(weight.data) {
        Some(m) if files.model_at(m).is_some() => Home::File,
        Some(m) if m.file.is_none() && weight.converted => Home::Converted,
        Some(m) if m.file.is_none() => Home::Copied,
        _ => Home::Unknown,
    }
}

#[cfg(test)]
mod tests {
    use std::{
        cell::RefCell,
        fs::{self, File},
        path::PathBuf,
        sync::mpsc::channel,
    };

    use tt_fixtures::Made;
    use tt_model::{PageSize, Piece};
    use tt_probe::{InFile, Word};
    use tt_session::{Session, TableTraffic};

    use super::*;
    use crate::{
        ask::{Answer, Question},
        cache::Seen,
        list::Product,
        system::Mapped,
    };

    /// The memory of a scheduler that was thrown away is used again, for one of another model.
    #[test]
    fn a_scheduler_at_a_used_address_can_compute_another_model() {
        let (small, large) = (
            Loaded::new("dense", "reuse"),
            Loaded::new("many-layers", "reuse"),
        );
        let name = "blk.1.attn_q.weight";
        let told = told(vec![
            news(vec![large.weight(name), small.weight(name)]),
            began(1, 1, &whole(&[0])),
            began(2, 1, &whole(&[1])),
        ]);
        let lists = lists(&told);
        let of: Vec<_> = lists
            .iter()
            .map(|l| (l.scheduler, l.model, l.matched))
            .collect();
        assert_eq!(
            of,
            [
                (SchedulerNo(1), ModelNo(1), 1),
                (SchedulerNo(2), ModelNo(2), 1)
            ]
        );
    }

    /// A model that this process has mapped. It stands in the place of an engine.
    struct Loaded {
        made: Made,
        mapped: Mapped,
        dir: PathBuf,
    }

    impl Loaded {
        /// Its file lies beside this program and so on a disk. A directory for temporary files can lie in
        /// memory.
        fn new(label: &str, test: &str) -> Loaded {
            let name = format!("tensortop-{}-{test}-{label}", std::process::id());
            let dir = std::env::current_exe().unwrap().with_file_name(name);
            fs::create_dir_all(&dir).unwrap();
            let made = tt_fixtures::model(&dir, label).unwrap();
            let file = File::open(&made.files[0]).unwrap();
            let bytes = usize::try_from(file.metadata().unwrap().len()).unwrap();
            Loaded {
                made,
                mapped: Mapped::new(&file, bytes).unwrap(),
                dir,
            }
        }

        /// What happens to each file when the first page of this tensor is read. Other tests can have models
        /// of their own in this process.
        fn reads(&self, name: &str, files: &Files) -> Vec<InFile> {
            let own = |model: &OnDisk| model.path.starts_with(&self.dir);
            let place = files.found.iter().position(own).unwrap();
            let tensor = self.made.tensors.iter().find(|t| t.name == name).unwrap();
            let page = tensor.offset_bytes / 4096;
            let mut all = vec![InFile::default(); files.found.len()];
            all[place] = InFile {
                words: vec![Word {
                    at: usize::try_from(page / 64).unwrap(),
                    read: 1 << (page % 64),
                    gone: 0,
                    first: 1 << (page % 64),
                }],
                added: 1,
                added_by_others: 0,
            };
            all
        }

        /// This tensor as the engine describes it when it computes with the bytes in the file.
        fn weight(&self, name: &str) -> Weight {
            let tensor = self.made.tensors.iter().find(|t| t.name == name).unwrap();
            Weight {
                name: name.to_owned(),
                ty: tensor.type_number,
                size_bytes: tensor.size_bytes,
                data: self.mapped.address().plus(tensor.offset_bytes),
                converted: false,
                experts: 0,
            }
        }
    }

    impl Drop for Loaded {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }

    /// What is told after these messages. The session begins at 1000 on the clock of the events.
    fn told(messages: Vec<Message>) -> Vec<Observation> {
        told_of(Files::new(Process::own(), &[]).unwrap(), messages)
    }

    fn told_of(files: Files, messages: Vec<Message>) -> Vec<Observation> {
        let mut told = Vec::new();
        let tell = |observation| told.push(observation);
        let mut story = Story::new(Process::own(), files, 1000, tell);
        for message in messages {
            story.take(message, 1000);
        }
        drop(story);
        told
    }

    fn news(weights: Vec<Weight>) -> Message {
        Message::News(News {
            weights,
            ..News::default()
        })
    }

    /// A list that reads these weights whole, for one token.
    fn whole(weights: &[usize]) -> List {
        let reads = weights
            .iter()
            .map(|no| (WeightNo(*no), How::Whole))
            .collect();
        List {
            reads,
            tokens: Some(1),
            outputs: Some(1),
            ..List::default()
        }
    }

    fn began(call: u64, scheduler: u64, list: &List) -> Message {
        let list = Arc::new(list.clone());
        Message::Began {
            call,
            at_ns: 1000 + call,
            scheduler: Address(scheduler),
            list,
        }
    }

    fn lists(told: &[Observation]) -> Vec<WorkList> {
        let list = |o: &Observation| match o {
            Observation::List(list) => Some(list.clone()),
            _ => None,
        };
        told.iter().filter_map(list).collect()
    }

    /// The names of the models that were told, by the number of their tensors.
    fn models(told: &[Observation]) -> Vec<(ModelNo, usize)> {
        let model = |o: &Observation| match o {
            Observation::ModelFound { model, table, .. } => Some((*model, table.entries.len())),
            _ => None,
        };
        told.iter().filter_map(model).collect()
    }

    #[test]
    fn a_pass_is_told_in_the_words_of_the_file() {
        let loaded = Loaded::new("experts", "words");
        let (table, gate) = ("token_embd.weight", "blk.0.ffn_gate_exps.weight");
        let (up, query) = ("blk.0.ffn_up_exps.weight", "blk.0.attn_q.weight");
        // Memory that belongs to no file.
        let memory = Box::new(0_u8);
        let data = Address(u64::try_from((&raw const *memory).addr()).unwrap());
        let own = Weight {
            name: "made by the engine".to_owned(),
            data,
            ..loaded.weight(query)
        };
        let weights = vec![
            loaded.weight(table),
            Weight {
                data,
                converted: true,
                ..loaded.weight(gate)
            },
            Weight {
                data,
                ..loaded.weight(query)
            },
            loaded.weight(up),
            own,
        ];
        let all = |weight, numbers| Product {
            numbers: Address(numbers),
            weight: WeightNo(weight),
            used: 3,
            experts: 8,
            tokens: 2,
        };
        let ways = [
            How::Rows,
            How::Experts,
            How::Whole,
            How::Experts,
            How::Whole,
        ];
        let list = List {
            reads: (0..).map(WeightNo).zip(ways).collect(),
            // The two stacks belong together, so they are one product for whoever looks at it.
            products: vec![all(1, 0x10), all(3, 0x20)],
            rows: vec![(WeightNo(0), 2)],
            tokens: Some(2),
            outputs: Some(1),
            ..List::default()
        };
        let chosen = |seen: &[u32]| ChosenExperts {
            seen: seen.to_vec(),
            missing: None,
        };
        let experts = vec![chosen(&[1, 4]), chosen(&[2, 4])];
        let told = told(vec![
            news(weights),
            began(7, 1, &list),
            Message::Ended {
                call: 7,
                took_ns: 300,
                experts,
                words: None,
            },
        ]);

        let model = Model::new(
            tt_model::open(&loaded.made.files[0])
                .unwrap()
                .table()
                .clone(),
        )
        .unwrap();
        let find = |name: &str| model.find(name).unwrap();
        let read = |name: &str, how, home| Read {
            tensor: find(name),
            how,
            home,
        };
        let expected = vec![
            Observation::ModelFound {
                model: ModelNo(1),
                at: Time(7),
                table: model.table().clone(),
                read_ahead_bytes: None,
            },
            Observation::List(WorkList {
                list: ListNo(1),
                model: ModelNo(1),
                scheduler: SchedulerNo(1),
                reads: vec![
                    read(table, How::Rows, Home::File),
                    read(gate, How::Experts, Home::Converted),
                    read(query, How::Whole, Home::Copied),
                    read(up, How::Experts, Home::File),
                ],
                experts: vec![ExpertProduct {
                    tensor: find(gate),
                    used_per_token: 3,
                }],
                matched: 4,
                cache_bytes: None,
            }),
            Observation::PassBegan(PassBegan {
                call: CallNo(7),
                at: Time(7),
                list: ListNo(1),
                tokens: 2,
                outputs: 1,
            }),
            Observation::PassEnded(PassEnded {
                call: CallNo(7),
                took_ns: 300,
                experts: vec![chosen(&[1, 2, 4])],
                rows: vec![TableRows {
                    tensor: find(table),
                    rows: 2,
                }],
                text: None,
            }),
        ];
        assert_eq!(told, expected);
    }

    /// A word can end in the middle of a letter, and then the next pass of the same scheduler goes on
    /// with it.
    #[test]
    fn a_letter_can_take_two_passes() {
        let loaded = Loaded::new("dense", "text");
        let words = [&b"caf\xc3"[..], b"\xa9", b" \xff!", b"\xe2\x82"];
        let mut files = Files::new(Process::own(), &loaded.made.files).unwrap();
        files.found[0].words = Some(words.iter().map(|word| word.to_vec()).collect());
        let list = whole(&[0]);
        let mut messages = vec![news(vec![loaded.weight("blk.0.attn_q.weight")])];
        let passes: [(u64, Option<&[u32]>, _); 7] = [
            (1, Some(&[0]), Some("caf")),
            (2, Some(&[2]), Some(" \u{fffd}!")),
            // No word has the number 9.
            (1, Some(&[1, 9, 3]), Some("\u{e9}\u{fffd}")),
            (1, None, None),
            (1, Some(&[2, 3]), Some(" \u{fffd}!")),
            (1, Some(&[2]), Some("\u{fffd} \u{fffd}!")),
            (1, Some(&[]), Some("")),
        ];
        for (call, (scheduler, words, _)) in (1..).zip(&passes) {
            messages.push(began(call, *scheduler, &list));
            messages.push(Message::Ended {
                call,
                took_ns: 1,
                experts: Vec::new(),
                words: words.map(<[u32]>::to_vec),
            });
        }
        let expected = passes.map(|(_, _, text)| text.map(str::to_owned));
        assert_eq!(texts(&told_of(files, messages)), expected);
    }

    /// The text of every pass that has ended.
    fn texts(told: &[Observation]) -> Vec<Option<String>> {
        let text = |o: &Observation| match o {
            Observation::PassEnded(end) => Some(end.text.clone()),
            _ => None,
        };
        told.iter().filter_map(text).collect()
    }

    #[test]
    fn the_words_of_a_model_that_is_found_later_are_read_then() {
        let name = "blk.1.attn_q.weight";
        let both = ["dense", "many-layers"].map(|label| Loaded::new(label, "later"));
        let mut messages = vec![news(both.iter().map(|one| one.weight(name)).collect())];
        for (weight, call) in [(0, 1), (1, 2)] {
            messages.push(began(call, call, &whole(&[weight])));
            messages.push(Message::Ended {
                call,
                took_ns: 1,
                experts: Vec::new(),
                words: Some(vec![20]),
            });
        }
        let mut files = Files::new(Process::own(), &[]).unwrap();
        files.read_words().unwrap();
        let text = Some("token 20".to_owned());
        assert_eq!(texts(&told_of(files, messages)), [text.clone(), text]);
    }

    /// A helper model has the same names as the model that it helps.
    #[test]
    fn the_file_that_holds_the_weights_decides_the_model() {
        let (small, large) = (
            Loaded::new("dense", "two"),
            Loaded::new("many-layers", "two"),
        );
        let name = "blk.1.attn_q.weight";
        let told = told(vec![
            news(vec![large.weight(name), small.weight(name)]),
            began(1, 1, &whole(&[0])),
            began(2, 2, &whole(&[1])),
        ]);
        let tensors = |loaded: &Loaded| loaded.made.tensors.len();
        let expected = [(ModelNo(1), tensors(&large)), (ModelNo(2), tensors(&small))];
        assert_eq!(models(&told), expected);
        let of: Vec<ModelNo> = lists(&told).iter().map(|list| list.model).collect();
        assert_eq!(of, [ModelNo(1), ModelNo(2)]);
    }

    #[test]
    fn a_weight_at_a_wrong_place_ends_the_source() {
        let loaded = Loaded::new("dense", "place");
        let good = loaded.weight("blk.0.attn_q.weight");
        let bad = Weight {
            data: good.data.plus(32),
            ..good.clone()
        };
        let told = told(vec![
            news(vec![good, bad]),
            began(1, 1, &whole(&[1])),
            began(2, 1, &whole(&[0])),
        ]);
        let why = Reason::UnknownLayout("the place of blk.0.attn_q.weight".to_owned());
        let state = SourceState::Missing(why);
        let changed = Observation::SourceChanged {
            source: Source::Tensors,
            state,
            at: Time(1),
        };
        assert!(told.contains(&changed));
        assert_eq!(lists(&told).len(), 0);
    }

    #[test]
    fn a_model_that_the_engine_has_thrown_away_is_gone() {
        let loaded = Loaded::new("dense", "gone");
        let weights = vec![loaded.weight("blk.0.attn_q.weight")];
        let again = News {
            forgotten: true,
            weights: weights.clone(),
            cache_bytes: None,
        };
        let told = told(vec![
            news(weights),
            began(1, 1, &whole(&[0])),
            Message::News(again),
            began(2, 1, &whole(&[0])),
        ]);
        let numbers: Vec<ModelNo> = models(&told).iter().map(|model| model.0).collect();
        assert_eq!(numbers, [ModelNo(1), ModelNo(2)]);
        assert!(told.contains(&Observation::ModelGone {
            model: ModelNo(1),
            at: Time(0)
        }));
    }

    /// These sources work.
    fn start(sources: &[Source]) -> Start {
        let working = |source: &Source| (*source, SourceState::Working);
        Start {
            version: "0".to_owned(),
            date: None,
            made_up: true,
            page: PageSize::new(4096).unwrap(),
            machine: None,
            target: None,
            engine: None,
            sources: sources.iter().map(working).collect(),
        }
    }

    /// The user has named a model, and the engine reads the same tensors from a file that does not look
    /// like one.
    #[test]
    fn nothing_is_said_about_pages_that_the_engine_does_not_read() {
        let mut loaded = Loaded::new("dense", "other");
        let files = Files::new(Process::own(), &loaded.made.files).unwrap();
        let mut bytes = fs::read(&loaded.made.files[0]).unwrap();
        bytes[..4].fill(0);
        let other = std::env::current_exe().unwrap().with_file_name("other.bin");
        fs::write(&other, &bytes).unwrap();
        loaded.mapped = Mapped::new(&File::open(&other).unwrap(), bytes.len()).unwrap();
        fs::remove_file(&other).unwrap();

        let (ask, _questions) = channel();
        let ram = Ram::new(PageSize::new(4096).unwrap(), ask);
        let mut told = Vec::new();
        let tell = |observation| told.push(observation);
        let story = Story::new(Process::own(), files, 1000, tell);
        let mut story = story.watching(ram, &|_| Ok(2000));
        story.begin(start(&[Source::Tensors, Source::Ram, Source::Disk]), 1000);
        for message in [
            news(vec![loaded.weight("blk.0.attn_q.weight")]),
            began(1, 1, &whole(&[0])),
            began(2, 1, &whole(&[0])),
        ] {
            story.take(message, 2000);
        }
        assert!(story.passes.is_empty());
        drop(story);

        let state = SourceState::Missing(Reason::OtherFile("other.bin".to_owned()));
        let expected = [Source::Ram, Source::Disk].map(|source| (source, state.clone()));
        assert_eq!(changes(&told), expected);
        // The tensors and the passes are known all the same.
        let homes = lists(&told).iter().map(|list| list.reads[0].home).collect();
        let passes = told
            .iter()
            .filter(|o| matches!(o, Observation::PassBegan(_)));
        assert_eq!((homes, passes.count()), (vec![Home::Unknown], 2));
    }

    /// Which sources have changed, and how.
    fn changes(told: &[Observation]) -> Vec<(Source, SourceState)> {
        let change = |o: &Observation| match o {
            Observation::SourceChanged { source, state, .. } => Some((*source, state.clone())),
            _ => None,
        };
        told.iter().filter_map(change).collect()
    }

    /// What the page cache did in the time of these calls.
    fn period(ended_ns: u64, calls: &[u64], files: Vec<InFile>) -> Message {
        Message::Period {
            taken: Taken {
                ended_ns,
                files,
                ..Taken::default()
            },
            calls: calls.to_vec(),
            others: false,
            elsewhere_bytes: 0,
        }
    }

    /// The periods that were told: when each ended, its passes, and whether what was read may belong to
    /// something else.
    fn periods(told: &[Observation]) -> Vec<(u64, Vec<CallNo>, bool)> {
        let period = |o: &Observation| match o {
            Observation::Disk(of) => Some((of.at.0, of.calls.clone(), of.uncertain)),
            _ => None,
        };
        told.iter().filter_map(period).collect()
    }

    /// An engine that has no model at first.
    #[test]
    fn a_model_that_is_found_later_is_followed_from_then_on() {
        let loaded = Loaded::new("aligned-4096", "found-later");
        let (ask, questions) = channel();
        let ram = Ram::new(PageSize::new(4096).unwrap(), ask);
        let told = RefCell::new(Vec::new());
        let files = Files::new(Process::own(), &[]).unwrap();
        let tell = |observation| told.borrow_mut().push(observation);
        let follow = |models: &mut [OnDisk]| {
            for model in models {
                model.read_ahead_bytes = Some(8192);
            }
            Ok(3000)
        };
        let mut story = Story::new(Process::own(), files, 1000, tell).watching(ram, &follow);
        story.begin(start(&[Source::Tensors, Source::Ram, Source::Disk]), 1000);
        let list = whole(&[0]);
        let query = "blk.0.attn_q.weight";
        story.take(news(vec![loaded.weight(query)]), 2900);
        // This pass begins at 1001, before the files are followed.
        story.take(began(1, 1, &list), 3000);

        // The question from before is about no page. The next one is about all.
        let answer = |story: &mut Story<'_, _>| {
            let Ok(Question::Pages { blocks, .. }) = questions.try_recv() else {
                panic!("nobody has asked");
            };
            let count = blocks.len();
            let nothing = blocks.into_iter().map(|at| (at, [Seen::default(); 64]));
            story.take(Message::Answer(Answer::Pages(nothing.collect())), 3000);
            story.take(Message::Settled, 3000);
            count
        };
        let is_known = || {
            let told = told.borrow();
            told.iter().any(|o| matches!(o, Observation::InRam(_)))
        };
        assert_eq!((answer(&mut story), is_known()), (0, false));
        assert!(answer(&mut story) > 0 && is_known());

        // The first period was over before anybody looked at the file.
        story.take(period(2999, &[1], Vec::new()), 4000);
        let read = loaded.reads(query, &story.files);
        story.take(period(4000, &[1], read.clone()), 4000);
        story.take(began(3500, 1, &list), 4500);
        story.take(period(5000, &[3500], read), 5000);
        drop(story);

        let told = told.into_inner();
        let read_ahead = told.iter().find_map(|o| match o {
            Observation::ModelFound {
                read_ahead_bytes, ..
            } => Some(*read_ahead_bytes),
            _ => None,
        });
        assert_eq!(read_ahead, Some(Some(8192)));
        // Nobody saw all that the first pass read, so no period names it.
        let expected = [(3000, vec![], true), (4000, vec![CallNo(3500)], false)];
        assert_eq!(periods(&told), expected);
        assert_eq!(changes(&told), []);
        let mut session = Session::new(1 << 20);
        for observation in told {
            session.observe(observation).unwrap();
        }
    }

    #[test]
    fn a_model_that_cannot_be_followed_ends_both_sources() {
        let loaded = Loaded::new("dense", "refused");
        let ram = Ram::new(PageSize::new(4096).unwrap(), channel().0);
        let mut told = Vec::new();
        let files = Files::new(Process::own(), &[]).unwrap();
        let why = Reason::KernelRefused("no more programs".to_owned());
        let follow = |_: &mut [OnDisk]| Err(why.clone());
        let story = Story::new(Process::own(), files, 1000, |o| told.push(o));
        let mut story = story.watching(ram, &follow);
        story.begin(start(&[Source::Tensors, Source::Ram, Source::Disk]), 1000);
        story.take(news(vec![loaded.weight("blk.0.attn_q.weight")]), 1000);
        story.take(began(1, 1, &whole(&[0])), 1000);
        assert!(story.passes.is_empty());
        drop(story);
        let missing = |source| (source, SourceState::Missing(why.clone()));
        assert_eq!(changes(&told), [Source::Ram, Source::Disk].map(missing));
        assert_eq!(models(&told).len(), 1);
    }

    /// Nothing is ever read of a model in memory, so the kernel had nothing to say before.
    #[test]
    fn the_disk_is_a_source_as_soon_as_a_model_lies_on_it() {
        let (loaded, query) = (Loaded::new("dense", "on-disk"), "blk.0.attn_q.weight");
        let ram = Ram::new(PageSize::new(4096).unwrap(), channel().0);
        let mut told = Vec::new();
        let files = Files::new(Process::own(), &[]).unwrap();
        let story = Story::new(Process::own(), files, 1000, |o| told.push(o));
        let mut story = story.watching(ram, &|_| Ok(1000));
        story.begin(start(&[Source::Tensors, Source::Ram]), 1000);
        // The weights of this pass are in no model that is known.
        story.take(began(1, 1, &whole(&[0])), 1000);
        story.take(period(2000, &[1], Vec::new()), 2000);
        story.take(news(vec![loaded.weight(query)]), 2000);
        story.take(began(2, 2, &whole(&[0])), 2000);
        let read = loaded.reads(query, &story.files);
        story.take(period(3000, &[1, 2], read), 3000);
        drop(story);
        assert_eq!(changes(&told), [(Source::Disk, SourceState::Working)]);
        // The first pass still ran, and may have read some of it.
        assert_eq!(periods(&told), [(2000, vec![CallNo(2)], true)]);
    }

    /// The session accepts all of this, and the numbers are those of the observations before.
    #[test]
    fn a_period_names_its_passes_and_what_they_read() {
        let loaded = Loaded::new("aligned-4096", "period");
        let files = Files::new(Process::own(), &loaded.made.files).unwrap();
        let (ask, questions) = channel();
        let ram = Ram::new(PageSize::new(4096).unwrap(), ask);
        let (table, query) = ("token_embd.weight", "blk.0.attn_q.weight");
        let mut told = Vec::new();
        let tell = |observation| told.push(observation);
        let story = Story::new(Process::own(), files, 1000, tell);
        let mut story = story.watching(ram, &|_| Ok(2000));
        story.begin(start(&[Source::Tensors, Source::Ram, Source::Disk]), 1000);

        // Nothing is in RAM.
        let Ok(Question::Pages { blocks, .. }) = questions.try_recv() else {
            panic!("everything has to be asked at the start");
        };
        let nothing = blocks.into_iter().map(|at| (at, [Seen::default(); 64]));
        let known = [
            Message::Answer(Answer::Pages(nothing.collect())),
            Message::Settled,
        ];
        let first_page = |name: &str| {
            let tensor = loaded.made.tensors.iter().find(|t| t.name == name).unwrap();
            assert_eq!(tensor.offset_bytes % 4096, 0);
            tensor.offset_bytes / 4096
        };
        let period = |ended_ns, added_by_others, read: &[u64], calls: &[u64]| {
            let word = |page: &u64| Word {
                at: usize::try_from(page / 64).unwrap(),
                read: 1 << (page % 64),
                gone: 0,
                first: 1 << (page % 64),
            };
            Message::Period {
                taken: Taken {
                    ended_ns,
                    files: vec![InFile {
                        words: read.iter().map(word).collect(),
                        // Every page came twice.
                        added: 2 * read.len() as u64,
                        added_by_others,
                    }],
                    ..Taken::default()
                },
                calls: calls.to_vec(),
                others: false,
                elsewhere_bytes: 512,
            }
        };
        let (of_table, of_query) = (first_page(table), first_page(query));
        // The engine reads one page of the table by row and one of the other tensor whole.
        let mut list = whole(&[1]);
        list.reads.insert(0, (WeightNo(0), How::Rows));
        let no_pass = List {
            tokens: None,
            ..list.clone()
        };
        let elsewhere = Weight {
            name: "elsewhere".to_owned(),
            data: Address(16),
            ..loaded.weight(query)
        };
        let messages = known.into_iter().chain([
            period(2000, 0, &[], &[]),
            period(3000, 0, &[], &[]),
            news(vec![loaded.weight(table), loaded.weight(query), elsewhere]),
            began(1, 1, &list),
            began(2, 1, &no_pass),
            period(5000, 0, &[of_query], &[1, 2]),
            // The clock of the kernel was read before the last period had ended.
            period(4000, 1, &[of_table], &[1]),
            // The weights of this pass are in no file that was found, so what is read may be its own.
            began(3, 2, &whole(&[2])),
            period(5500, 0, &[of_query], &[1, 3]),
            period(6000, 1, &[], &[]),
        ]);
        for message in messages {
            story.take(message, 7000);
        }
        drop(story);

        let model = Model::new(
            tt_model::open(&loaded.made.files[0])
                .unwrap()
                .table()
                .clone(),
        );
        let model = model.unwrap();
        let periods = told.iter().filter_map(|o| match o {
            Observation::Disk(period) => Some(period),
            _ => None,
        });
        let periods: Vec<_> = periods
            .map(|p| {
                let read: Vec<u64> = p.read.iter().map(|run| run.pages.start).collect();
                let again_bytes = 4096 * (read.len() + p.tables.len()) as u64;
                assert_eq!((p.again_bytes, p.other_bytes), (again_bytes, 512));
                (p.at.0, p.calls.clone(), read, p.tables.clone(), p.uncertain)
            })
            .collect();
        let row = TableTraffic {
            tensor: model.find(table).unwrap(),
            read_bytes: 4096,
            gone_bytes: 0,
        };
        let expected = [
            (1000, vec![], vec![], vec![], false),
            // The call that is no pass was not told, so nobody knows its number.
            (4000, vec![CallNo(1)], vec![of_query], vec![], false),
            (4000, vec![CallNo(1)], vec![], vec![row], true),
            (4500, vec![CallNo(1)], vec![of_query], vec![], true),
            (5000, vec![], vec![], vec![], false),
        ];
        assert_eq!(periods, expected);

        // Before the list came, nobody knew that the query is not read by row.
        let in_ram = told.iter().filter(|o| matches!(o, Observation::InRam(_)));
        assert_eq!(in_ram.count(), 2);
        let mut session = Session::new(1 << 20);
        for observation in told {
            session.observe(observation).unwrap();
        }
        let no = session.models()[0];
        let now = session.now(no).unwrap();
        let file = |name| {
            now.facts(&[Piece::Tensor(model.find(name).unwrap())])
                .homes
                .file
        };
        assert_eq!(
            [file(table), file(query)].map(|home| home.in_ram_bytes),
            [4096; 2]
        );
    }

    #[test]
    fn a_pass_that_no_period_will_name_is_not_remembered() {
        let loaded = Loaded::new("dense", "forget");
        let files = Files::new(Process::own(), &loaded.made.files).unwrap();
        let mut story = Story::new(Process::own(), files, 1000, |_| {});
        story.take(news(vec![loaded.weight("blk.0.attn_q.weight")]), 1000);
        for call in 1..10 {
            story.take(began(call, 1, &whole(&[0])), 1000);
        }
        assert!(story.passes.is_empty());
    }

    #[test]
    fn a_list_that_comes_again_keeps_its_number() {
        let loaded = Loaded::new("dense", "again");
        let weights =
            ["blk.0.attn_q.weight", "blk.1.attn_q.weight"].map(|name| loaded.weight(name));
        let (one, both) = (whole(&[0]), whole(&[0, 1]));
        // A call without tokens and one without weights are no passes.
        let (no_text, no_weights) = (
            List {
                tokens: None,
                ..one.clone()
            },
            whole(&[]),
        );
        let calls = [&one, &both, &no_text, &no_weights, &one];
        let calls = (1..).zip(calls).map(|(call, list)| began(call, 1, list));
        let told = told([news(weights.to_vec())].into_iter().chain(calls).collect());
        assert_eq!(lists(&told).len(), 2);
        let used = |o: &Observation| {
            if let Observation::PassBegan(p) = o {
                Some(p.list.0)
            } else {
                None
            }
        };
        assert_eq!(
            told.iter().filter_map(used).collect::<Vec<u32>>(),
            [1, 2, 1]
        );
    }
}
