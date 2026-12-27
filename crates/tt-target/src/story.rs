//! Turns the messages of the other threads into observations for the session.
//!
//! The messages describe tensors as the engine knows them, by name, type, size and address. This
//! module matches them to the tensors in the model files, and keeps track of which models are
//! loaded.

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    mem,
    sync::{Arc, mpsc::Sender},
    time::Duration,
};

use tt_model::{Model, SetNo, TensorNo, TensorType};
use tt_probe::Taken;
use tt_session::{
    CallNo, ChosenExperts, DiskPeriod, ExpertProduct, Home, How, InRam, ListNo, MOST_GONE, ModelNo,
    Observation, PassBegan, PassEnded, Placed, Presence, Read, Reason, SchedulerNo, Source,
    SourceState, Start, TableRows, Time, WorkList,
};

use crate::{
    Rest,
    calls::Message,
    counters::own_bytes,
    files::{Files, OnDisk},
    list::{List, News, WeightNo},
    memory::{Address, Mappings, Process},
    presence::{Sight, Stay},
    ram::Ram,
    record::Weight,
    search::{SearchRequest, TensorKey},
};

/// Maximum number of passes to report per interval. Every pass starts a new interval if the reader
/// has collected the previous one, so real engines stay far below this.
const MOST_PASSES: usize = 1000;
/// Polling interval for the engine's open files while no model is loaded or one is loading.
const SOON: Duration = Duration::from_millis(50);
/// Interval between two full checks of which models are loaded.
const SECOND: Duration = Duration::from_secs(1);
/// llama.cpp runs a warm-up pass right after loading a model, and its compute graph contains the
/// location of every tensor. Wait this long for it before falling back to a memory search.
/// ENGINE(llama.cpp b13710): common/common.cpp common_init_from_params
const WARM_UP: Duration = Duration::from_millis(500);
/// Number of searches without a result before giving up. The delay between them starts at one
/// second and doubles each time.
const MAX_FAILED_SEARCHES: u32 = 6;

/// Starts tracing page cache events for newly found models, and returns the time when tracing
/// started. Earlier events may be missing.
pub type Follow<'a> = dyn Fn(&mut [OnDisk]) -> Result<u64, Reason> + 'a;

/// A compute graph whose tensors have been matched to a model file.
#[derive(Clone)]
struct Told {
    list: ListNo,
    /// Index of the model in `Files::found`.
    on_disk: usize,
    /// The tensors that the graph reads by row, with their numbers in the model file.
    tables: Vec<(WeightNo, TensorNo)>,
    /// For each product of the graph, its index in `WorkList::experts`. `None` if the tensor isn't
    /// part of a known expert set.
    products: Vec<Option<usize>>,
    n_products: usize,
}

/// A ggml scheduler. Every llama.cpp context has its own.
struct Scheduler {
    no: SchedulerNo,
    /// Index of the model in `Files::found`.
    on_disk: usize,
    /// Incomplete UTF-8 sequence at the end of the last pass. The next token continues it.
    unfinished: Vec<u8>,
}

/// A model that has been reported to the session.
struct Of {
    no: ModelNo,
    /// Whether it is loading, loaded or unloaded.
    stay: Stay,
    /// When the engine last started to load this model, or unloaded it.
    left_ns: u64,
    /// Value of `Story::left` at that time. Orders the models by when they were unloaded.
    left: u64,
    /// What compute graphs have shown since the model was loaded.
    named: Named,
    /// `None` once a memory search has found tensors of this model, or after too many failed
    /// searches.
    search: Option<PendingSearch>,
}

/// Schedule of the memory searches for a loaded model. They stop as soon as a compute graph shows
/// where its tensors are.
#[derive(Clone, Copy, Default)]
struct PendingSearch {
    /// Earliest time of the next search.
    next_ns: u64,
    /// Number of searches that found nothing.
    failed: u32,
}

/// What compute graphs have shown about a model since it was loaded.
#[derive(Default)]
struct Named {
    lists: HashSet<ListNo>,
    weights: HashSet<WeightNo>,
    /// One sample tensor per memory mapping that contains tensors, keyed by the start of the
    /// mapping.
    places: BTreeMap<Address, (Address, Home)>,
}

impl Named {
    /// Returns whether the sample tensors are still mapped as before, or `None` if there are none.
    fn are_in_place(&self, on_disk: &OnDisk, maps: &Mappings) -> Option<bool> {
        let is_there = |(at, home): &(Address, Home)| {
            maps.at(*at).is_some_and(|mapping| match home {
                Home::File => on_disk.file_at(mapping).is_some(),
                _ => mapping.file.is_none(),
            })
        };
        (!self.places.is_empty()).then(|| self.places.values().all(is_there))
    }
}

/// A pass that was reported to the session and hasn't ended.
struct Running {
    list: Arc<List>,
    told: Told,
    scheduler: Address,
}

pub struct Story<'a, T> {
    process: Process,
    files: Files,
    tell: T,
    /// Start of the session (`CLOCK_MONOTONIC`).
    began_ns: u64,
    /// The tensors seen in compute graphs and their locations, indexed by `WeightNo`.
    weights: Vec<(Weight, Home)>,
    maps: Mappings,
    cache_bytes: Option<u64>,
    schedulers: HashMap<Address, Scheduler>,
    /// The models that the session knows, keyed by their index in `Files::found`. The session only
    /// remembers the last `MOST_GONE` unloaded models, so older ones are removed here as well.
    models: BTreeMap<usize, Of>,
    /// Counts how often any model started loading or was unloaded.
    left: u64,
    /// Length of `Files::found` at the last check.
    looked_at: usize,
    /// Time of the next full check.
    look_ns: u64,
    next_scheduler: u32,
    next_model: u32,
    lists: Vec<WorkList>,
    /// The last compute graph of each scheduler. llama.cpp reuses graphs, so most passes don't have
    /// to be matched again.
    last: HashMap<Address, (Arc<List>, Option<Told>)>,
    running: HashMap<u64, Running>,
    /// Set once a tensor was found at the wrong file offset. The engine's structs probably have a
    /// different layout than we expect, so all further passes are ignored.
    failed: bool,
    /// The tensor source is reported as unavailable, because the engine uses a model whose file is
    /// unknown.
    lacks_file: bool,
    /// `None` if page cache tracing is unavailable or was stopped.
    ram: Option<Ram>,
    follow: Option<&'a Follow<'a>>,
    /// Sends requests to the search thread.
    search: Option<Sender<SearchRequest>>,
    /// Set while a search is running: the value of `left` when it was requested.
    searching: Option<u64>,
    /// Whether the disk source is available. It isn't if all models are on a RAM-backed file
    /// system.
    sees_disk: bool,
    /// The passes that later intervals can still refer to, and their models. The model is `None` if
    /// it is unknown, or if the pass began before the model's page events were traced, because some
    /// of its reads were missed then.
    passes: BTreeMap<u64, Option<ModelNo>>,
    /// End of the last interval.
    watched: Time,
    /// Time of the last start or end of a pass. Initially the start of the session.
    worked_ns: u64,
}

/// Returns the state of the disk source. It is unavailable if all models are on tmpfs or a similar
/// file system, because these never read from disk and have no page cache events.
pub fn state_of_disk(models: &[OnDisk]) -> SourceState {
    if models.is_empty() || !models.iter().all(OnDisk::lies_in_memory) {
        return SourceState::Working;
    }
    let what = "page cache events for files on tmpfs";
    SourceState::Missing(Reason::KernelLacks(what.to_owned()))
}

impl<'a, T: FnMut(Observation)> Story<'a, T> {
    /// Creates a story that doesn't report RAM or disk, see [`Story::watching`].
    pub fn new(process: Process, files: Files, began_ns: u64, tell: T) -> Story<'a, T> {
        Story {
            process,
            files,
            tell,
            began_ns,
            weights: Vec::new(),
            maps: Mappings::default(),
            cache_bytes: None,
            schedulers: HashMap::new(),
            models: BTreeMap::new(),
            left: 0,
            looked_at: 0,
            look_ns: 0,
            next_scheduler: 1,
            next_model: 1,
            lists: Vec::new(),
            last: HashMap::new(),
            running: HashMap::new(),
            failed: false,
            lacks_file: false,
            ram: None,
            follow: None,
            search: None,
            searching: None,
            sees_disk: false,
            passes: BTreeMap::new(),
            watched: Time(0),
            worked_ns: began_ns,
        }
    }

    /// Enables the RAM and disk sources. The page events of all models in `files` must already be
    /// traced. `follow` is called for models that are found later.
    pub fn watching(mut self, mut ram: Ram, follow: &'a Follow<'a>) -> Story<'a, T> {
        for model in &mut self.files.found {
            model.followed_ns = Some(self.began_ns);
            ram.add(&model.model);
        }
        (self.ram, self.follow) = (Some(ram), Some(follow));
        self
    }

    /// Enables the memory search, which finds the tensors of an idle engine.
    pub fn searching(mut self, search: Sender<SearchRequest>) -> Story<'a, T> {
        self.search = Some(search);
        self
    }

    /// Reports the start of the session and the models found so far, and queries which of their
    /// pages are in RAM.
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

    /// Checks which models are loading, loaded or unloaded. Returns the delay until the next check.
    /// `clock` returns `CLOCK_MONOTONIC` time.
    pub fn look(&mut self, clock: impl Fn() -> u64) -> Duration {
        let now_ns = clock();
        let known = self.files.found.len();
        // Listing the open files is cheap, so do that on every call.
        let is_due = now_ns >= self.look_ns
            || self.models.values().any(|of| of.stay.is_closed())
            || self.files.have_changed();
        if is_due {
            if !self.look_now(now_ns) {
                return SECOND;
            }
            self.search_if_due(now_ns);
            self.tell_ram(now_ns);
        }
        let pause = match self.has_one(Presence::Loading) || !self.has_one(Presence::Loaded) {
            true => SOON,
            false => SECOND,
        };
        // If every check is slow, for example because the engine has thousands of files, wait
        // longer to keep the overhead below 5%. A check that finds a new model is slow only once,
        // so it doesn't count.
        let took = Duration::from_nanos(clock().saturating_sub(now_ns));
        match self.files.found.len() > known {
            true => pause,
            false => pause.max(took * 20),
        }
    }

    /// Checks which models are loaded. Returns false if the process is exiting.
    fn look_now(&mut self, now_ns: u64) -> bool {
        self.look_ns = now_ns.saturating_add(nanoseconds(SECOND));
        let maps = self.process.mappings().unwrap_or_default();
        // An exiting process loses its mappings first. That doesn't mean its models were unloaded.
        if maps.is_empty() {
            return false;
        }
        self.maps = maps;
        self.files.look(&self.maps);
        self.follow_new(now_ns);
        self.tell_presence(now_ns);
        true
    }

    fn loaded(&self) -> impl Iterator<Item = (usize, &Of)> {
        let models = self.models.iter();
        let loaded = models.filter(|(_, of)| of.stay.presence() == Presence::Loaded);
        loaded.map(|(on_disk, of)| (*on_disk, of))
    }

    /// Requests a memory search if it is due for a loaded model that no compute graph has named
    /// yet.
    fn search_if_due(&mut self, now_ns: u64) {
        let is_due = |of: &Of| {
            let search = of.search.filter(|_| of.named.lists.is_empty());
            search.is_some_and(|search| search.next_ns <= now_ns)
        };
        let is_wanted = self.loaded().any(|(_, of)| is_due(of));
        let Some(search) = &self.search else {
            return;
        };
        if !is_wanted || self.searching.is_some() || self.failed {
            return;
        }
        // Search for the tensors of all loaded models. Models can share tensor names, and the
        // complete set shows which model a buffer belongs to.
        let models = self.loaded().map(|(on_disk, _)| &self.files.found[on_disk]);
        let mut request = SearchRequest::default();
        for (_, tensor) in models.flat_map(|of| of.model.tensors()) {
            let keys = match tensor.skipped {
                true => &mut request.optional,
                false => &mut request.required,
            };
            keys.push(TensorKey {
                name: tensor.name.clone(),
                ty: tensor.ty.0,
                size_bytes: tensor.range.len_bytes(),
            });
        }
        // Sending only fails during shutdown, when the receiver is gone.
        let _ = search.send(request);
        self.searching = Some(self.left);
    }

    /// Handles the result of a memory search.
    fn found(&mut self, buffers: Vec<Vec<Weight>>, now_ns: u64) {
        let left = self.searching.take();
        // If a model was loaded or unloaded during the search, some addresses may be stale. Discard
        // the result and let the next check request a new search.
        if self.look_now(now_ns) && left == Some(self.left) && !self.failed {
            self.place(buffers, now_ns);
        }
    }

    /// Reports the location of every tensor that was found and that no compute graph has named yet.
    fn place(&mut self, buffers: Vec<Vec<Weight>>, now_ns: u64) {
        let mut found: BTreeMap<usize, Vec<(TensorNo, Home, Weight)>> = BTreeMap::new();
        for weights in buffers {
            if let Some(on_disk) = self.model_of(&weights) {
                let of = found.entry(on_disk).or_default();
                of.extend(weights.into_iter().filter_map(|weight| {
                    let (tensor, home) = self.place_of(&weight, on_disk)?;
                    Some((tensor, home, weight))
                }));
            }
        }
        let at = self.time(now_ns);
        for (on_disk, of) in &mut self.models {
            let Some(search) = &mut of.search else {
                continue;
            };
            let Some(found) = found.remove(on_disk).filter(|found| !found.is_empty()) else {
                search.failed += 1;
                search.next_ns = now_ns + (nanoseconds(SECOND) << (search.failed - 1));
                of.search = of
                    .search
                    .filter(|search| search.failed < MAX_FAILED_SEARCHES);
                continue;
            };
            of.search = None;
            let model = &self.files.found[*on_disk].model;
            let named = of.named.weights.iter();
            let named = named.filter_map(|no| model.find(&self.weights.get(no.0)?.0.name));
            let named: HashSet<TensorNo> = named.collect();
            let new = || found.iter().filter(|(tensor, ..)| !named.contains(tensor));
            let mut tensors: Vec<_> = new().map(|(tensor, home, _)| (*tensor, *home)).collect();
            tensors.sort_unstable_by_key(|(tensor, _)| *tensor);
            if tensors.is_empty() {
                continue;
            }
            (self.tell)(Observation::Placed(Placed {
                model: of.no,
                at,
                tensors,
            }));
            if let Some(ram) = &mut self.ram {
                let copies = new().filter(|(_, home, _)| is_copy(*home));
                let copies = copies.map(|(no, _, of)| (*no, (of.data, of.size_bytes)));
                ram.seen(*on_disk, copies, now_ns);
            }
        }
    }

    /// Returns the loaded model that the tensors of a buffer belong to, or `None` if two models
    /// match equally well.
    fn model_of(&self, weights: &[Weight]) -> Option<usize> {
        let fit = |on_disk| self.fit(weights.iter(), &self.files.found[on_disk]);
        let mut fits: Vec<_> = self.loaded().map(|(no, _)| (fit(no), no)).collect();
        fits.sort_unstable();
        let (best, on_disk) = fits.pop()?;
        let is_clear = fits.last().is_none_or(|(next, _)| *next < best);
        (is_clear && best != (0, 0)).then_some(on_disk)
    }

    /// Returns the matching tensor of this model and its location. Returns `None` if the model has
    /// no such tensor, or if the data is in the model's file but at the wrong offset.
    fn place_of(&self, weight: &Weight, on_disk: usize) -> Option<(TensorNo, Home)> {
        let found = &self.files.found[on_disk];
        let tensor = found.model.find(&weight.name)?;
        let is_it = is_same(weight, &found.model, tensor) && !self.is_misplaced(weight, found);
        let home = home(weight, &self.maps, &self.files);
        is_it.then(|| (tensor, self.home_of(weight, home, found)))
    }

    /// The engine's memory mappings at the last check.
    pub fn maps(&self) -> &Mappings {
        &self.maps
    }

    fn has_one(&self, presence: Presence) -> bool {
        let mut models = self.models.values();
        models.any(|of| of.stay.presence() == presence)
    }

    /// Returns why the engine is idle, or `None` if it is computing or loading a model.
    pub fn rest(&self, now_ns: u64) -> Option<Rest> {
        if self.has_one(Presence::Loading) {
            return None;
        }
        // If `lacks_file` is set, the engine has a model, but its file is unknown.
        if !self.lacks_file && !self.has_one(Presence::Loaded) {
            return Some(Rest::NoModel);
        }
        let idle_ns = now_ns.saturating_sub(self.worked_ns);
        (idle_ns > nanoseconds(SECOND)).then_some(Rest::Idle)
    }

    /// Updates the state of every model after a check and reports the changes.
    fn tell_presence(&mut self, at_ns: u64) {
        let own_bytes = own_bytes(self.process, &self.maps);
        for on_disk in 0..self.files.found.len() {
            let found = &self.files.found[on_disk];
            let known = self.models.get(&on_disk);
            let sight = Sight {
                open: found.is_among(&self.files.open),
                mapped: found.is_mapped(&self.maps),
                room: own_bytes >= found.least_copied_bytes(),
                in_place: known.and_then(|of| of.named.are_in_place(found, &self.maps)),
            };
            // The session has forgotten this model, and it is still unloaded, so don't report it
            // again.
            if known.is_none() && on_disk < self.looked_at && !(sight.open || sight.mapped) {
                continue;
            }
            self.model(on_disk, self.time(at_ns));
            let of = self.models.get_mut(&on_disk);
            for presence in of.map_or(&[][..], |of| of.stay.look(sight, at_ns)) {
                self.tell_new_presence(on_disk, *presence, at_ns);
            }
        }
        self.looked_at = self.files.found.len();
    }

    fn tell_new_presence(&mut self, on_disk: usize, presence: Presence, at_ns: u64) {
        let at = self.time(at_ns);
        let Some(of) = self.models.get_mut(&on_disk) else {
            return;
        };
        let model = of.no;
        of.search = (presence == Presence::Loaded).then(|| PendingSearch {
            next_ns: at_ns.saturating_add(nanoseconds(WARM_UP)),
            failed: 0,
        });
        if presence != Presence::Loaded {
            self.left += 1;
            (of.left, of.left_ns) = (self.left, at_ns);
            self.forget(on_disk);
        }
        self.tell(match presence {
            Presence::Loading => Observation::ModelLoading { model, at },
            Presence::Loaded => Observation::ModelLoaded { model, at },
            Presence::Gone => Observation::ModelGone { model, at },
        });
        // The session forgets the model that was unloaded first, so do the same here.
        let models = self.models.iter();
        let gone = models.filter(|(_, of)| of.stay.presence() == Presence::Gone);
        let gone: BTreeMap<u64, usize> = gone.map(|(on_disk, of)| (of.left, *on_disk)).collect();
        if gone.len() > MOST_GONE
            && let Some((_, first)) = gone.first_key_value()
        {
            self.models.remove(first);
            if let Some(ram) = &mut self.ram {
                ram.forget_lists(*first);
            }
        }
    }

    /// Drops the known tensor locations of a model that was unloaded or is being loaded again.
    fn forget(&mut self, on_disk: usize) {
        if let Some(of) = self.models.get_mut(&on_disk) {
            of.named = Named::default();
        }
        let own = |_: &Address, of: &mut Scheduler| of.on_disk == on_disk;
        for (scheduler, _) in self.schedulers.extract_if(own) {
            self.last.remove(&scheduler);
        }
        if let Some(ram) = &mut self.ram {
            ram.forget(on_disk);
        }
    }

    /// Called once a second. `missed` is the total number of lost page events, and `swap_bytes` is
    /// how much of the engine is swapped out.
    pub fn second(&mut self, missed: u64, swap_bytes: u64, now_ns: u64) {
        let ram = self.ram.as_mut();
        let lost = ram.map_or(0, |ram| ram.second(missed, swap_bytes, now_ns));
        self.lost_pages(lost, now_ns);
    }

    /// Reports the page events that were lost before shutdown, without querying the page cache
    /// again.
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

    /// Closes the channels to the RAM and search threads, so that they can finish.
    pub fn stop_asking(&mut self) {
        self.search = None;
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

    /// Handles a message from one of the other threads. `now_ns` is the current time.
    pub fn take(&mut self, message: Message, now_ns: u64) {
        if matches!(message, Message::Began { .. } | Message::Ended { .. }) {
            self.worked_ns = now_ns;
        }
        match message {
            // Handled in `Engine::watch`, which attaches the probe.
            Message::ReturnsTo(_) => {}
            Message::News { news, at_ns } => self.news(news, at_ns, now_ns),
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
            Message::Found(buffers) => self.found(buffers, now_ns),
            Message::Settled => {
                let differed = self.ram.as_mut().map_or(0, |ram| ram.settled(now_ns));
                self.lost_pages(differed, now_ns);
            }
        }
        self.tell_ram(now_ns);
    }

    /// Reports what is in RAM for every model with unreported changes.
    fn tell_ram(&mut self, now_ns: u64) {
        let Some(ram) = &mut self.ram else {
            return;
        };
        let at = Time(now_ns.saturating_sub(self.began_ns));
        for (on_disk, of) in &self.models {
            if let Some((pages, copies, tables)) = ram.due(*on_disk) {
                (self.tell)(Observation::InRam(InRam {
                    model: of.no,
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
        // If a compute call ended the interval, its timestamp can be older than the end of the
        // previous interval. Keep the times in order.
        let at = Time(taken.ended_ns.saturating_sub(self.began_ns)).max(self.watched);
        self.watched = at;
        // Compute calls that aren't passes were never reported, so leave them out.
        let passes = || {
            calls
                .iter()
                .filter_map(|call| Some((*call, *self.passes.get(call)?)))
        };
        let known = || passes().filter_map(|(call, model)| Some((call, model?)));
        let ran: Vec<(u64, ModelNo)> = known().take(MOST_PASSES).collect();
        let unknown = others || passes().count() > ran.len();
        for (on_disk, moved) in moved.into_iter().enumerate() {
            // The interval ended before this model's files were traced, so having no events doesn't
            // mean that nothing was read.
            let followed_ns = self.files.found[on_disk].followed_ns;
            if followed_ns.is_none_or(|since_ns| taken.ended_ns < since_ns) {
                continue;
            }
            let own = |model: &ModelNo| ran.iter().any(|(_, of)| of == model);
            let model = self.models.get(&on_disk).map(|of| of.no);
            let Some(model) = model.filter(|m| ram.is_news(on_disk, &moved, own(m))) else {
                continue;
            };
            let has_read =
                !moved.read.is_empty() || moved.tables.iter().any(|table| table.read_bytes > 0);
            (self.tell)(Observation::Disk(DiskPeriod {
                model,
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
        // Later intervals can't refer to passes older than these.
        if let Some(first) = calls.iter().min() {
            self.passes = self.passes.split_off(first);
        }
    }

    /// Handles what the reader has learned from a compute graph. `at_ns` is the start of the
    /// compute call.
    fn news(&mut self, news: News, at_ns: u64, now_ns: u64) {
        if !news.gone.is_empty() {
            let models = self.models.iter_mut();
            let gone = models.filter(|(_, of)| {
                // If the model is already loading again, the unload was reported before.
                let is_gone = news.gone.iter().any(|no| of.named.weights.contains(no));
                is_gone && of.stay.presence() == Presence::Loaded
            });
            let gone = gone.map(|(on_disk, of)| {
                of.stay.becomes(Presence::Gone);
                *on_disk
            });
            for on_disk in gone.collect::<Vec<usize>>() {
                self.tell_new_presence(on_disk, Presence::Gone, at_ns);
            }
            // The tensors are numbered from 0 again, including those of models that are still
            // loaded.
            self.weights.clear();
            self.last.clear();
            for of in self.models.values_mut() {
                of.named = Named::default();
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

    /// Starts page cache tracing for models that were found since the last call.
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
        // Not every compute call is a pass. Shifting the KV cache reads no weights, and a graph
        // without input tokens doesn't process any text.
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
                let told = self.translate(scheduler, &list, at_ns, now_ns);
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
        let on_disk = told.on_disk;
        self.keep(call, at_ns, Some(on_disk));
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
        // The model was unloaded or reloaded after this pass began, so the locations from its graph
        // are stale.
        if self
            .models
            .get(&on_disk)
            .is_some_and(|of| at_ns < of.left_ns)
        {
            self.forget(on_disk);
        }
    }

    /// Remembers the model of a pass for the intervals that will refer to it. Without page cache
    /// tracing there are no intervals, and the map would grow forever.
    fn keep(&mut self, call: u64, at_ns: u64, on_disk: Option<usize>) {
        if self.ram.is_none() {
            return;
        }
        let is_seen = |on_disk: &usize| {
            let followed_ns = self.files.found[*on_disk].followed_ns;
            followed_ns.is_some_and(|since_ns| since_ns <= at_ns)
        };
        let of = on_disk
            .filter(is_seen)
            .and_then(|on_disk| self.models.get(&on_disk));
        self.passes.insert(call, of.map(|of| of.no));
    }

    /// Returns the text of a pass's input tokens, or `None` if the tokens or the vocabulary are
    /// unknown.
    fn text(&mut self, run: &Running, words: Option<&[u32]>) -> Option<String> {
        let mut scheduler = self.schedulers.get_mut(&run.scheduler);
        // Drop the incomplete sequence even if the tokens of this pass are unknown, because later
        // tokens don't continue it.
        let unfinished = scheduler.as_mut().map(|of| mem::take(&mut of.unfinished));
        let mut bytes = unfinished.unwrap_or_default();
        let of = self.files.found.get(run.told.on_disk)?.words.as_ref()?;
        for word in words? {
            bytes.extend(of.get(*word).unwrap_or("\u{fffd}".as_bytes()));
        }
        let (text, rest) = letters(&bytes);
        if let Some(scheduler) = scheduler {
            scheduler.unfinished = rest.to_vec();
        }
        Some(text)
    }

    fn ended(&mut self, call: u64, took_ns: u64, experts: &[ChosenExperts], words: Option<&[u32]>) {
        let Some(run) = self.running.remove(&call) else {
            return;
        };
        // Passes whose end was missed stay in the map. Clear it once it has more entries than
        // passes could really run in parallel.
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
        let text = self.text(&run, words);
        self.tell(Observation::PassEnded(PassEnded {
            call,
            took_ns,
            experts: joined,
            rows,
            text,
        }));
    }

    /// Matches the tensors of a compute graph to a model file, and reports the graph if it is new.
    /// Returns `None` if no model matches, or if a tensor isn't at the file offset where it should
    /// be.
    fn translate(
        &mut self,
        scheduler: Address,
        list: &List,
        at_ns: u64,
        now_ns: u64,
    ) -> Option<Told> {
        let at = self.time(at_ns);
        let Some(on_disk) = self.best_model(list) else {
            self.miss_file(at);
            return None;
        };
        if mem::take(&mut self.lacks_file) {
            let (source, state) = (Source::Tensors, SourceState::Working);
            self.tell(Observation::SourceChanged { source, state, at });
        }
        let model_no = self.model(on_disk, at);
        let of = self.models.get_mut(&on_disk)?;
        // A pass that began before the last unload doesn't show that the model is loaded.
        if at_ns >= of.left_ns {
            of.stay.becomes(Presence::Loaded);
        }
        if let Some(name) = self.misplaced(list, &self.files.found[on_disk]) {
            self.failed = true;
            let why = Reason::UnknownLayout(format!("wrong file offset of {name}"));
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
            // llama.cpp creates a few tensors itself, which aren't in the file.
            let Some(tensor) = model.find(&weight.name) else {
                continue;
            };
            let of_known_set = |(set, _): &(SetNo, ExpertProduct)| {
                model
                    .tensor(tensor)
                    .is_some_and(|t| t.expert_set == Some(*set))
            };
            let how = match how {
                // Which slice belongs to which expert is unknown, so report the whole tensor.
                How::Experts if !experts.iter().any(of_known_set) => How::Whole,
                how => *how,
            };
            if how == How::Rows {
                tables.push((*no, tensor));
            }
            let home = self.home_of(weight, *home, found);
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
            scheduler: self.scheduler(scheduler, on_disk, model_no, &reads),
            reads,
            experts,
            matched: u32::try_from(matched.len()).unwrap_or(u32::MAX),
            cache_bytes: self.cache_bytes,
        };
        // If the same graph was reported before, reuse its number.
        let is_known = self.lists.iter().any(|old| {
            new.list = old.list;
            new == *old
        });
        if !is_known {
            new.list = ListNo(u32::try_from(self.lists.len()).unwrap_or(u32::MAX - 1) + 1);
            self.lists.push(new.clone());
            (self.tell)(Observation::List(new.clone()));
        }
        self.name(on_disk, new.list, list, now_ns);
        Some(Told {
            list: new.list,
            on_disk,
            tables,
            products,
            n_products,
        })
    }

    /// Remembers where the tensors of a graph are. Does nothing if the graph has already been seen
    /// since the model was loaded.
    fn name(&mut self, on_disk: usize, no: ListNo, list: &List, now_ns: u64) {
        let found = &self.files.found[on_disk];
        let Some(of) = self.models.get_mut(&on_disk) else {
            return;
        };
        if !of.named.lists.insert(no) {
            return;
        }
        let of_model = |(no, how): &(WeightNo, How)| {
            let (weight, home) = self.weights.get(no.0)?;
            Some((*no, found.model.find(&weight.name)?, *how, weight, *home))
        };
        for (no, _, _, weight, home) in list.reads.iter().filter_map(of_model) {
            of.named.weights.insert(no);
            let mapping = self.maps.at(weight.data);
            let is_in_file = |mapping| home == Home::File && found.file_at(mapping).is_some();
            if let Some(mapping) = mapping.filter(|mapping| is_copy(home) || is_in_file(mapping)) {
                let places = of.named.places.entry(mapping.start);
                places.or_insert((weight.data, home));
            }
        }
        if let Some(ram) = &mut self.ram {
            let named = list.reads.iter().filter_map(of_model);
            let named = named.map(|(_, tensor, how, weight, home)| {
                let copy = is_copy(home).then_some((weight.data, weight.size_bytes));
                (tensor, how, copy)
            });
            ram.named(on_disk, named, now_ns);
        }
    }

    /// Returns the number of a model, and reports the model if it is new.
    fn model(&mut self, on_disk: usize, at: Time) -> ModelNo {
        if let Some(known) = self.models.get(&on_disk) {
            return known.no;
        }
        let model = ModelNo(self.next_model);
        self.next_model += 1;
        let of = Of {
            no: model,
            stay: Stay::default(),
            left_ns: 0,
            left: 0,
            named: Named::default(),
            search: Some(PendingSearch::default()),
        };
        self.models.insert(on_disk, of);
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

    /// Returns the number of the scheduler at this address. `reads` are the tensors that its graph
    /// reads.
    fn scheduler(
        &mut self,
        at: Address,
        on_disk: usize,
        model: ModelNo,
        reads: &[Read],
    ) -> SchedulerNo {
        // A new scheduler for another model can reuse the address of a freed one.
        let known = self.schedulers.get(&at);
        if let Some(known) = known.filter(|known| known.on_disk == on_disk) {
            return known.no;
        }
        // Reloading a model creates a new scheduler. It takes over the number of an earlier one
        // that read the same tensors and no longer exists, so that its passes continue.
        let used: HashSet<SchedulerNo> = self.schedulers.values().map(|of| of.no).collect();
        let is_it = |old: &&WorkList| {
            old.model == model && old.reads == reads && !used.contains(&old.scheduler)
        };
        let before = self.lists.iter().find(is_it).map(|old| old.scheduler);
        let no = before.unwrap_or_else(|| {
            self.next_scheduler += 1;
            SchedulerNo(self.next_scheduler - 1)
        });
        let new = Scheduler {
            no,
            on_disk,
            unfinished: Vec::new(),
        };
        self.schedulers.insert(at, new);
        no
    }

    /// Returns the model that a compute graph belongs to: the one with the most tensors mapped from
    /// its files, then the one with the most matches by name, type and size. A draft model can have
    /// the same tensor names as the main model.
    ///
    /// If a model file was replaced and loaded again, the old and the new version can match equally
    /// well. Models that haven't been unloaded are preferred for that reason.
    fn best_model(&self, list: &List) -> Option<usize> {
        let weights = || {
            list.reads
                .iter()
                .filter_map(|(no, _)| Some(&self.weights.get(no.0)?.0))
        };
        let score = |(no, on_disk): (usize, &OnDisk)| {
            let of = self.models.get(&no);
            let is_there = of.is_none_or(|of| of.stay.presence() != Presence::Gone);
            (self.fit(weights(), on_disk), is_there)
        };
        let found = self.files.found.iter().enumerate();
        let scores: Vec<((usize, usize), bool)> = found.map(score).collect();
        let best = scores.iter().max();
        let best = best.filter(|(fit, _)| *fit != (0, 0))?;
        // On a tie, take the model that was found first.
        scores.iter().position(|score| score == best)
    }

    /// Returns how many of the tensors are mapped from the model's files, and how many match a
    /// tensor of the model by name, type and size.
    fn fit<'w>(
        &self,
        weights: impl Iterator<Item = &'w Weight>,
        on_disk: &OnDisk,
    ) -> (usize, usize) {
        let model = &on_disk.model;
        weights.fold((0, 0), |(inside, same), weight| {
            let mapping = self.maps.at(weight.data);
            let is_inside = mapping.is_some_and(|m| on_disk.file_at(m).is_some());
            let tensor = model.find(&weight.name);
            let is_same = tensor.is_some_and(|tensor| is_same(weight, model, tensor));
            (inside + usize::from(is_inside), same + usize::from(is_same))
        })
    }

    /// Like [`home`], but the location is unknown if the tensor is mapped from another model's
    /// file.
    fn home_of(&self, weight: &Weight, home: Home, found: &OnDisk) -> Home {
        match self.maps.at(weight.data) {
            Some(m) if home == Home::File && found.file_at(m).is_none() => Home::Unknown,
            _ => home,
        }
    }

    /// Reports that the file of the model in use is unknown. Does nothing if another model is
    /// loaded, because the passes are counted as lost in any case.
    fn miss_file(&mut self, at: Time) {
        let mut models = self.models.values();
        let sees_one = models.any(|of| of.stay.presence() == Presence::Loaded);
        if self.lacks_file || sees_one {
            return;
        }
        self.lacks_file = true;
        let why = self.files.why_not();
        let state = SourceState::Missing(why.map_or(Reason::NoFile, Reason::BadFile));
        let source = Source::Tensors;
        self.tell(Observation::SourceChanged { source, state, at });
    }

    /// Returns the name of a mapped file that contains tensors of this model but isn't one of the
    /// model's files.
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

    /// Turns off the RAM and disk sources. They would be wrong, because the engine reads pages that
    /// aren't traced.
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

    /// Returns the name of the first tensor that is mapped from a model file at the wrong offset.
    fn misplaced(&self, list: &List, on_disk: &OnDisk) -> Option<String> {
        let mut weights = list
            .reads
            .iter()
            .filter_map(|(no, _)| Some(&self.weights.get(no.0)?.0));
        let wrong = weights.find(|weight| self.is_misplaced(weight, on_disk));
        wrong.map(|weight| weight.name.clone())
    }

    /// Whether the data is in one of the model's files, but not at the offset given there.
    fn is_misplaced(&self, weight: &Weight, on_disk: &OnDisk) -> bool {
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
    }
}

fn nanoseconds(time: Duration) -> u64 {
    u64::try_from(time.as_nanos()).unwrap_or(u64::MAX)
}

/// Decodes UTF-8 and replaces invalid bytes. An incomplete sequence at the end is returned
/// separately.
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

/// Whether the tensor in the file has the same type and size.
fn is_same(weight: &Weight, model: &Model, tensor: TensorNo) -> bool {
    model
        .tensor(tensor)
        .is_some_and(|t| t.ty == TensorType(weight.ty) && t.range.len_bytes() == weight.size_bytes)
}

/// Whether this is a copy in anonymous memory.
fn is_copy(home: Home) -> bool {
    matches!(home, Home::Converted | Home::Copied)
}

/// Determines a tensor's location from the mapping at its address. The names of llama.cpp's buffers
/// can't be relied on for this.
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
        cell::{Cell, RefCell},
        fs::{self, File},
        path::{Path, PathBuf},
        sync::mpsc::channel,
    };

    use tt_fixtures::Made;
    use tt_model::{PageSize, Piece};
    use tt_probe::{InFile, Word};
    use tt_session::{PassNo, Session, TableTraffic};

    use super::*;
    use crate::{
        ask::{Answer, Question},
        cache::Seen,
        files::tests::{Directory, Shell},
        list::Product,
        system::Mapped,
    };

    /// While another model is loaded, passes with an unknown model are only counted as lost.
    #[test]
    fn missing_model_file_is_reported_until_it_is_found() {
        let dir = Directory::new("no-file");
        let path = dir.0.join("model.gguf");
        sparse_model(&path, 4096);
        let mut shell = Shell::new(&[]);
        let weight = |name: &str| Weight {
            name: name.to_owned(),
            ty: 0,
            size_bytes: 4096,
            data: Address(0),
            converted: false,
            experts: 1,
        };
        let weights = || vec![weight("a.weight"), weight("b.weight")];
        let files = Files::new(shell.process(), &[]).unwrap();
        let mut told = Vec::new();
        let mut story = Story::new(shell.process(), files, 1000, |o| told.push(o));
        let (known, unknown) = (graph_reading(&[0]), graph_reading(&[1]));
        story.take(news(weights()), 1000);
        story.take(began(1, 1, &known), 1000);
        story.take(began(2, 1, &known), 1000);
        shell.open(&[&path]);
        story.look(|| 1003);
        story.take(began(4, 1, &known), 1000);
        story.take(began(5, 2, &unknown), 1000);
        story.take(gone(&[0], weights(), 6), 1000);
        story.take(began(7, 2, &unknown), 1000);
        drop(story);
        let state = |o: &Observation| match o {
            Observation::SourceChanged { state, at, .. } => Some((at.0, state.clone())),
            _ => None,
        };
        let states: Vec<_> = told.iter().filter_map(state).collect();
        let missing = || SourceState::Missing(Reason::NoFile);
        let expected = [(1, missing()), (4, SourceState::Working), (7, missing())];
        assert_eq!(states, expected);
        let lost = |o: &Observation| match o {
            Observation::Lost { at, .. } => Some(at.0),
            _ => None,
        };
        let lost: Vec<u64> = told.iter().filter_map(lost).collect();
        assert_eq!(lost, [1, 2, 5, 7]);
    }

    #[test]
    fn unreadable_model_file_is_reported_with_its_error() {
        let dir = Directory::new("bad-file");
        let path = dir.0.join("cut-off.gguf");
        fs::write(&path, b"GGUF").unwrap();
        let mut shell = Shell::new(&[]);
        shell.open(&[&path]);
        let mut files = Files::new(shell.process(), &[]).unwrap();
        files.look(&shell.process().mappings().unwrap());
        let loaded = Loaded::new("dense", "bad-file");
        let weight = loaded.weight("blk.0.attn_q.weight");
        let mut told = Vec::new();
        let mut story = Story::new(shell.process(), files, 1000, |o| told.push(o));
        assert_eq!(story.rest(1000), Some(Rest::NoModel));
        for message in [news(vec![weight]), began(1, 1, &graph_reading(&[0]))] {
            story.take(message, 1_500_000_000);
        }
        // The engine counts as idle once it hasn't computed anything for a second.
        assert_eq!(story.rest(2_000_000_000), None);
        assert_eq!(story.rest(3_000_000_000), Some(Rest::Idle));
        drop(story);
        let [(Source::Tensors, SourceState::Missing(Reason::BadFile(why)))] = &changes(&told)[..]
        else {
            panic!("{told:?}");
        };
        assert!(why.starts_with(path.to_str().unwrap()), "{why}");
    }

    #[test]
    fn scheduler_address_can_be_reused_by_another_model() {
        let (small, large) = (
            Loaded::new("dense", "reuse"),
            Loaded::new("many-layers", "reuse"),
        );
        let name = "blk.1.attn_q.weight";
        let told = observe(vec![
            news(vec![large.weight(name), small.weight(name)]),
            began(1, 1, &graph_reading(&[0])),
            began(2, 1, &graph_reading(&[1])),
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

    /// A model file that is mapped into the test process, which plays the role of the engine.
    struct Loaded {
        made: Made,
        mapped: Mapped,
        dir: PathBuf,
    }

    impl Loaded {
        /// The file is created next to the test binary, because a temporary directory can be on
        /// tmpfs. Every combination of `label` and `test` may only be used once.
        fn new(label: &str, test: &str) -> Loaded {
            let name = format!("tensortop-{}-{test}-{label}", std::process::id());
            let dir = std::env::current_exe().unwrap().with_file_name(name);
            fs::create_dir(&dir).unwrap();
            let made = tt_fixtures::model(&dir, label).unwrap();
            let file = File::open(&made.files[0]).unwrap();
            let bytes = usize::try_from(file.metadata().unwrap().len()).unwrap();
            Loaded {
                made,
                mapped: Mapped::new(&file, bytes).unwrap(),
                dir,
            }
        }

        /// Page events for reading the first page of this tensor. The result has an entry for every
        /// file in `files`, which can include models of other tests in this process.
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

        /// Like `weight`, but the engine has copied the tensor to this address.
        fn copy(&self, name: &str, place: &u8) -> Weight {
            Weight {
                data: Address(u64::try_from((&raw const *place).addr()).unwrap()),
                ..self.weight(name)
            }
        }

        /// The tensor as the engine describes it if it uses the mapped file directly.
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

    /// Returns the observations for these messages. The session starts at 1000 ns.
    fn observe(messages: Vec<Message>) -> Vec<Observation> {
        observe_with(Files::new(Process::own(), &[]).unwrap(), messages)
    }

    fn observe_with(files: Files, messages: Vec<Message>) -> Vec<Observation> {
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
        let news = News {
            weights,
            ..News::default()
        };
        Message::News { news, at_ns: 1000 }
    }

    /// A graph for one token that reads these tensors completely.
    fn graph_reading(weights: &[usize]) -> List {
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

    /// The reported models and their number of tensors.
    fn models(told: &[Observation]) -> Vec<(ModelNo, usize)> {
        let model = |o: &Observation| match o {
            Observation::ModelFound { model, table, .. } => Some((*model, table.entries.len())),
            _ => None,
        };
        told.iter().filter_map(model).collect()
    }

    #[test]
    fn pass_is_reported_with_tensors_from_the_model_file() {
        let loaded = Loaded::new("experts", "words");
        let (table, gate) = ("token_embd.weight", "blk.0.ffn_gate_exps.weight");
        let (up, query) = ("blk.0.ffn_up_exps.weight", "blk.0.attn_q.weight");
        // Anonymous memory.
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
            // Both tensors belong to the same expert set, so they are reported as one product.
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
        let told = observe(vec![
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

    /// A token can end in the middle of a UTF-8 sequence, which the next pass of the same scheduler
    /// continues.
    #[test]
    fn utf8_character_can_span_two_passes() {
        let loaded = Loaded::new("dense", "text");
        let words = [&b"caf\xc3"[..], b"\xa9", b" \xff!", b"\xe2\x82"];
        let mut files = Files::new(Process::own(), &loaded.made.files).unwrap();
        files.found[0].words = Some(words.iter().map(|word| word.to_vec()).collect());
        let list = graph_reading(&[0]);
        let mut messages = vec![news(vec![loaded.weight("blk.0.attn_q.weight")])];
        let passes: [(u64, Option<&[u32]>, _); 7] = [
            (1, Some(&[0]), Some("caf")),
            (2, Some(&[2]), Some(" \u{fffd}!")),
            // There is no token 9.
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
        assert_eq!(texts(&observe_with(files, messages)), expected);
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
    fn vocabulary_is_loaded_for_models_found_later() {
        let name = "blk.1.attn_q.weight";
        let both = ["dense", "many-layers"].map(|label| Loaded::new(label, "later"));
        let mut messages = vec![news(both.iter().map(|one| one.weight(name)).collect())];
        for (weight, call) in [(0, 1), (1, 2)] {
            messages.push(began(call, call, &graph_reading(&[weight])));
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
        assert_eq!(texts(&observe_with(files, messages)), [text.clone(), text]);
    }

    /// A draft model can have the same tensor names as the main model.
    #[test]
    fn model_is_chosen_by_the_file_that_contains_the_data() {
        let (small, large) = (
            Loaded::new("dense", "two"),
            Loaded::new("many-layers", "two"),
        );
        let name = "blk.1.attn_q.weight";
        let told = observe(vec![
            news(vec![large.weight(name), small.weight(name)]),
            began(1, 1, &graph_reading(&[0])),
            began(2, 2, &graph_reading(&[1])),
        ]);
        let tensors = |loaded: &Loaded| loaded.made.tensors.len();
        let expected = [(ModelNo(1), tensors(&large)), (ModelNo(2), tensors(&small))];
        assert_eq!(models(&told), expected);
        let of: Vec<ModelNo> = lists(&told).iter().map(|list| list.model).collect();
        assert_eq!(of, [ModelNo(1), ModelNo(2)]);
    }

    #[test]
    fn wrong_file_offset_disables_the_tensor_source() {
        let loaded = Loaded::new("dense", "place");
        let good = loaded.weight("blk.0.attn_q.weight");
        let bad = Weight {
            data: good.data.plus(32),
            ..good.clone()
        };
        let told = observe(vec![
            news(vec![good, bad]),
            began(1, 1, &graph_reading(&[1])),
            began(2, 1, &graph_reading(&[0])),
        ]);
        let why = Reason::UnknownLayout("wrong file offset of blk.0.attn_q.weight".to_owned());
        let state = SourceState::Missing(why);
        let changed = Observation::SourceChanged {
            source: Source::Tensors,
            state,
            at: Time(1),
        };
        assert!(told.contains(&changed));
        assert_eq!(lists(&told).len(), 0);
    }

    /// The graph of this call shows that the engine has freed the tensors `gone`. `weights` are the
    /// tensors that it uses now.
    fn gone(gone: &[usize], weights: Vec<Weight>, call: u64) -> Message {
        let news = News {
            gone: gone.iter().copied().map(WeightNo).collect(),
            weights,
            cache_bytes: None,
        };
        let at_ns = 1000 + call;
        Message::News { news, at_ns }
    }

    /// The reported state changes of all models: model number, event and time.
    fn presence(told: &[Observation]) -> Vec<(u32, &'static str, u64)> {
        let news = |o: &Observation| match o {
            Observation::ModelFound { model, at, .. } => Some((model.0, "found", at.0)),
            Observation::ModelLoading { model, at } => Some((model.0, "loading", at.0)),
            Observation::ModelLoaded { model, at } => Some((model.0, "loaded", at.0)),
            Observation::ModelGone { model, at } => Some((model.0, "gone", at.0)),
            _ => None,
        };
        told.iter().filter_map(news).collect()
    }

    /// Feeds the observations into a session, which must accept all of them.
    fn session(told: &[Observation]) -> Session {
        let mut session = Session::new(1 << 20);
        let working = start(&[Source::Tensors]);
        for observation in [Observation::Start(working)].iter().chain(told) {
            session.observe(observation.clone()).unwrap();
        }
        session
    }

    /// After a reload the engine has a new scheduler, usually at another address.
    #[test]
    fn reloaded_model_continues_its_pass_history() {
        let loaded = Loaded::new("dense", "loaded_again");
        let [query, key] =
            ["attn_q", "attn_k"].map(|name| loaded.weight(&format!("blk.0.{name}.weight")));
        let told = observe(vec![
            news(vec![query.clone(), key.clone()]),
            began(1, 1, &graph_reading(&[0, 1])),
            gone(&[1], vec![key, query], 5),
            // This scheduler reads different tensors, so it doesn't continue the old one.
            began(5, 2, &graph_reading(&[0])),
            began(6, 3, &graph_reading(&[1, 0])),
        ]);
        assert_eq!(presence(&told), [(1, "found", 1), (1, "gone", 5)]);
        let lists: Vec<_> = lists(&told).iter().map(|l| (l.list, l.scheduler)).collect();
        let expected = [(ListNo(1), SchedulerNo(1)), (ListNo(2), SchedulerNo(2))];
        assert_eq!(lists, expected);
        let session = session(&told);
        let passes = session.passes(ModelNo(1)).map(|pass| (pass.no, pass.call));
        let expected = [(PassNo(1), CallNo(1)), (PassNo(2), CallNo(6))];
        assert_eq!(passes.collect::<Vec<_>>(), expected);
    }

    #[test]
    fn unloading_one_model_keeps_the_other() {
        let (small, large) = (
            Loaded::new("dense", "beside"),
            Loaded::new("many-layers", "beside"),
        );
        let name = "blk.1.attn_q.weight";
        let told = observe(vec![
            news(vec![small.weight(name), large.weight(name)]),
            began(1, 1, &graph_reading(&[1])),
            began(2, 2, &graph_reading(&[0])),
            gone(&[0], vec![large.weight(name)], 3),
            // Its tensors have been renumbered.
            began(3, 1, &graph_reading(&[0])),
            gone(&[0], Vec::new(), 4),
        ]);
        let expected = [
            (1, "found", 1),
            (2, "found", 2),
            (2, "gone", 3),
            (1, "gone", 4),
        ];
        assert_eq!(presence(&told), expected);
        assert_eq!(lists(&told).len(), 2);
    }

    /// Two contexts of the same model compute identical graphs.
    #[test]
    fn identical_schedulers_of_one_model_stay_separate() {
        let loaded = Loaded::new("dense", "contexts");
        let weights = || vec![loaded.weight("blk.0.attn_q.weight")];
        let both = |first| {
            [
                began(first, first, &graph_reading(&[0])),
                began(first + 1, first + 1, &graph_reading(&[0])),
            ]
        };
        let mut messages = vec![news(weights())];
        messages.extend(both(1));
        messages.push(gone(&[0], weights(), 3));
        messages.extend(both(3));
        let told = observe(messages);
        let lists: Vec<_> = lists(&told).iter().map(|l| (l.list, l.scheduler)).collect();
        let expected = [(ListNo(1), SchedulerNo(1)), (ListNo(2), SchedulerNo(2))];
        assert_eq!(lists, expected);
    }

    /// After a reload the copies are at new addresses, which are unknown until the next pass.
    #[test]
    fn copies_are_dropped_when_the_model_is_unloaded() {
        // No other test uses a tensor with this name and size.
        let (loaded, name) = (Loaded::new("padded", "copies"), "blk.0.ffn_down.weight");
        let files = Files::new(Process::own(), &loaded.made.files).unwrap();
        let (ask, questions) = channel();
        let ram = Ram::new(PageSize::new(4096).unwrap(), ask);
        let mut told = Vec::new();
        let story = Story::new(Process::own(), files, 1000, |o| told.push(o));
        let mut story = story.watching(ram, &|_| Ok(1000));
        story.begin(start(&[Source::Tensors, Source::Ram]), 1000);
        let Ok(Question::Pages { blocks, .. }) = questions.try_recv() else {
            panic!("expected a query for all pages at the start");
        };
        let nothing = blocks.into_iter().map(|at| (at, [Seen::default(); 64]));
        story.take(Message::Answer(Answer::Pages(nothing.collect())), 1000);
        story.take(Message::Settled, 1000);

        let memory = [Box::new(0_u8), Box::new(0_u8)];
        for (place, call) in [(0, 1), (1, 2), (1, 3)] {
            let copy = loaded.copy(name, &memory[place]);
            let piece = (copy.data, copy.size_bytes);
            match call {
                1 => story.take(news(vec![copy]), 1000),
                2 => story.take(gone(&[0], vec![copy], call), 1000),
                // A check detects that the model is loading again. The copy ends up at the same
                // address.
                _ => story.tell_new_presence(0, Presence::Loading, 1000),
            }
            story.take(began(call, call, &graph_reading(&[0])), 1000);
            let of_copies = |question| match question {
                Question::Copies { round, pieces } => Some((round, pieces)),
                // Models of other tests in this process cause page queries too.
                Question::Pages { .. } => None,
            };
            let (round, pieces) = questions.try_iter().find_map(of_copies).unwrap();
            assert_eq!(pieces, [piece]);
            let in_ram = Some(vec![vec![(0, piece.1)]]);
            story.take(Message::Answer(Answer::Copies { round, in_ram }), 1000);
        }
        drop(story);
        let copies = told.iter().filter_map(|o| match o {
            Observation::InRam(ram) => Some(ram.copies.len()),
            _ => None,
        });
        assert_eq!(copies.collect::<Vec<_>>(), [0, 1, 0, 1, 1]);
    }

    /// Both files have the same content and the weights are copied, so only the unload tells them
    /// apart.
    #[test]
    fn replaced_model_file_is_not_matched_again() {
        let (old, new) = (Loaded::new("dense", "old"), Loaded::new("dense", "new"));
        let name = "blk.0.attn_q.weight";
        let memory = Box::new(0_u8);
        let named = [&old, &new].map(|loaded| loaded.made.files[0].clone());
        let files = Files::new(Process::own(), &named).unwrap();
        let mut told = Vec::new();
        let mut story = Story::new(Process::own(), files, 1000, |o| told.push(o));
        for message in [
            news(vec![old.weight(name)]),
            began(1, 1, &graph_reading(&[0])),
            gone(&[0], vec![old.copy(name, &memory)], 2),
            began(2, 2, &graph_reading(&[0])),
        ] {
            story.take(message, 1000);
        }
        drop(story);
        let expected = [(1, "found", 1), (1, "gone", 2), (2, "found", 2)];
        assert_eq!(presence(&told), expected);
    }

    /// Like `observe`, but with page cache tracing. No page is ever in RAM.
    fn observe_with_ram(messages: Vec<Message>) -> Vec<Observation> {
        let (ask, questions) = channel();
        let ram = Ram::new(PageSize::new(4096).unwrap(), ask);
        let files = Files::new(Process::own(), &[]).unwrap();
        let mut told = Vec::new();
        let story = Story::new(Process::own(), files, 1000, |o| told.push(o));
        let mut story = story.watching(ram, &|_| Ok(1000));
        for message in messages {
            story.take(message, 1000);
            while let Ok(question) = questions.try_recv() {
                let Question::Pages { blocks, .. } = question else {
                    panic!("unexpected query about copies");
                };
                let nothing = blocks.into_iter().map(|at| (at, [Seen::default(); 64]));
                story.take(Message::Answer(Answer::Pages(nothing.collect())), 1000);
                story.take(Message::Settled, 1000);
            }
        }
        drop(story);
        told
    }

    /// The session forgets the model that was unloaded first and rejects its old number.
    #[test]
    fn model_unloaded_long_ago_gets_a_new_number() {
        let name = "blk.0.attn_q.weight";
        let most = MOST_GONE + 1;
        let loaded: Vec<Loaded> = (0..most)
            .map(|no| Loaded::new("dense", &format!("many-{no}")))
            .collect();
        let mut messages = vec![news(vec![loaded[0].weight(name)])];
        for no in 0..most {
            let call = u64::try_from(no).unwrap() + 1;
            messages.push(began(call, call, &graph_reading(&[0])));
            let next = loaded[(no + 1) % most].weight(name);
            messages.push(gone(&[0], vec![next], call + 1));
        }
        let last = u64::try_from(most).unwrap() + 1;
        messages.push(began(last, last, &graph_reading(&[0])));
        let told = observe_with_ram(messages);
        let found = models(&told).iter().map(|model| model.0.0).max();
        assert_eq!(found, u32::try_from(most + 1).ok());
        let session = session(&told);
        let last = ModelNo(u32::try_from(most + 1).unwrap());
        assert_eq!(session.models(), [last]);
        // Everything about the model is reported again.
        let model = session.model(last).unwrap();
        let query = Piece::Tensor(model.find(name).unwrap());
        let file = session.now(last).unwrap().facts(&[query]).homes.file;
        assert!(file.unknown_bytes == 0 && file.not_in_ram_bytes > 0);
    }

    /// Writes a sparse model file with a single tensor of this size.
    fn sparse_model(path: &Path, tensor_bytes: u64) {
        sparse_model_with(path, &[("a.weight", tensor_bytes)]);
    }

    /// Like `sparse_model`, with these tensors one after the other. Sizes must be multiples of 32.
    /// Returns the file offset of the first tensor.
    fn sparse_model_with(path: &Path, tensors: &[(&str, u64)]) -> u64 {
        let bytes = |number: usize| u64::try_from(number).unwrap().to_le_bytes();
        let mut header = [&b"GGUF"[..], &3_u32.to_le_bytes()].concat();
        // No metadata entries.
        header.extend([bytes(tensors.len()), bytes(0)].concat());
        let mut all: u64 = 0;
        for (name, tensor_bytes) in tensors {
            header.extend(bytes(name.len()));
            header.extend(name.as_bytes());
            // One dimension, type F32.
            header.extend(1_u32.to_le_bytes());
            header.extend((tensor_bytes / 4).to_le_bytes());
            header.extend(0_u32.to_le_bytes());
            header.extend(all.to_le_bytes());
            all += tensor_bytes;
        }
        header.resize(header.len().next_multiple_of(32), 0);
        fs::write(path, &header).unwrap();
        let first = u64::try_from(header.len()).unwrap();
        let file = File::options().write(true).open(path).unwrap();
        file.set_len(first + all).unwrap();
        first
    }

    /// The tensor of a 64-byte sparse model, located in the heap of the shell process.
    fn in_the_heap(shell: &Shell) -> Weight {
        let maps = shell.process().mappings().unwrap();
        let heap = maps.iter().find(|m| m.path == "[heap]").unwrap();
        Weight {
            name: "a.weight".to_owned(),
            ty: 0,
            size_bytes: 64,
            data: heap.start,
            converted: false,
            experts: 1,
        }
    }

    fn placed(told: &[Observation]) -> Vec<Placed> {
        let placed = |o: &Observation| match o {
            Observation::Placed(placed) => Some(placed.clone()),
            _ => None,
        };
        told.iter().filter_map(placed).collect()
    }

    #[test]
    fn failed_searches_are_retried_with_backoff_then_given_up() {
        let dir = Directory::new("idle");
        let path = dir.0.join("model.gguf");
        sparse_model(&path, 64);
        let shell = Shell::new(&["-m", path.to_str().unwrap()]);
        let files = Files::new(shell.process(), &[]).unwrap();
        let (search, searches) = channel();
        let mut told = Vec::new();
        let story = Story::new(shell.process(), files, 0, |o| told.push(o));
        let mut story = story.searching(search);
        let mut searched = Vec::new();
        for second in 0..100 {
            let now_ns = second * 1_000_000_000;
            story.look(|| now_ns);
            for request in searches.try_iter() {
                let key = TensorKey {
                    name: "a.weight".to_owned(),
                    ty: 0,
                    size_bytes: 64,
                };
                let expected = SearchRequest {
                    required: vec![key],
                    optional: Vec::new(),
                };
                assert_eq!(request, expected);
                searched.push(second);
                // A check while the search is running must not start another one.
                story.look(|| now_ns + 1);
                story.take(Message::Found(Vec::new()), now_ns);
            }
        }
        assert_eq!(searched, [0, 1, 3, 7, 15, 31]);
        drop(story);
        assert_eq!(placed(&told), []);
    }

    /// llama.cpp only loads the MTP layer with extra options.
    #[test]
    fn tensors_skipped_by_default_are_optional_in_a_search() {
        let dir = Directory::new("optional");
        let made = tt_fixtures::model(&dir.0, "skipped-layer").unwrap();
        let files = Files::new(Process::own(), &made.files).unwrap();
        let (search, searches) = channel();
        let story = Story::new(Process::own(), files, 0, |_| {});
        let mut story = story.searching(search);
        story.begin(start(&[Source::Tensors]), 0);
        story.search_if_due(0);
        let request = searches.try_recv().unwrap();
        let names = |keys: Vec<TensorKey>| {
            let names = keys.into_iter().map(|key| key.name);
            names.collect::<HashSet<String>>()
        };
        let expected = |loaded: bool| {
            let tensors = made.tensors.iter().filter(|of| of.loaded == loaded);
            tensors.map(|of| of.name.clone()).collect::<HashSet<_>>()
        };
        assert!(!expected(false).is_empty());
        assert_eq!(names(request.required), expected(true));
        assert_eq!(names(request.optional), expected(false));
    }

    #[test]
    fn search_result_is_discarded_if_a_model_was_reloaded_meanwhile() {
        let dir = Directory::new("found");
        let path = dir.0.join("model.gguf");
        sparse_model(&path, 64);
        let mut shell = Shell::new(&["-m", path.to_str().unwrap()]);
        let files = Files::new(shell.process(), &[]).unwrap();
        let (search, searches) = channel();
        let weight = in_the_heap(&shell);
        let found = || Message::Found(vec![vec![weight.clone()]]);
        let mut told = Vec::new();
        let story = Story::new(shell.process(), files, 0, |o| told.push(o));
        let mut story = story.searching(search);
        let searches_at = |story: &mut Story<'_, _>, at_ms: u64| {
            story.look(|| at_ms * 1_000_000);
            searches.try_iter().count()
        };
        assert_eq!(searches_at(&mut story, 0), 1);
        // The engine starts to reload the model before the result arrives.
        shell.open(&[&path]);
        story.take(found(), 50_000_000);
        assert_eq!(searches_at(&mut story, 1050), 0, "still loading");
        shell.open(&[]);
        assert_eq!(searches_at(&mut story, 1100), 0);
        assert_eq!(
            searches_at(&mut story, 1150),
            0,
            "waits for the warm-up pass"
        );
        assert_eq!(searches_at(&mut story, 2150), 1);
        story.take(found(), 2_200_000_000);
        assert_eq!(searches_at(&mut story, 9000), 0, "already found");

        // After the next reload a compute graph arrives in time, so no search is needed.
        shell.open(&[&path]);
        assert_eq!(searches_at(&mut story, 10_000), 0);
        shell.open(&[]);
        story.take(news(vec![weight.clone()]), 10_050_000_000);
        let began = Message::Began {
            call: 1,
            at_ns: 10_050_000_000,
            scheduler: Address(1),
            list: Arc::new(graph_reading(&[0])),
        };
        story.take(began, 10_050_000_000);
        assert_eq!(searches_at(&mut story, 12_000), 0);
        drop(story);
        let expected = Placed {
            model: ModelNo(1),
            at: Time(2_200_000_000),
            tensors: vec![(TensorNo(0), Home::Copied)],
        };
        assert_eq!(placed(&told), [expected]);
        assert_eq!(lists(&told).len(), 1);
    }

    /// A draft model has the same tensor names as the main model, and some tensors can even have
    /// the same size.
    #[test]
    fn buffer_is_assigned_to_the_best_matching_model() {
        let dir = Directory::new("helper");
        let paths = ["main.gguf", "helper.gguf"].map(|name| dir.0.join(name));
        let names = [["same", "own"], ["same", "other"]];
        let of_model = |i: usize| {
            let first = sparse_model_with(&paths[i], &names[i].map(|name| (name, 8288)));
            let size = usize::try_from(fs::metadata(&paths[i]).unwrap().len()).unwrap();
            let mapped = Mapped::new(&File::open(&paths[i]).unwrap(), size).unwrap();
            (mapped, first)
        };
        let mapped = [of_model(0), of_model(1)];
        let memory = Box::new(0_u8);
        let copy = |name: &str| Weight {
            name: name.to_owned(),
            ty: 0,
            size_bytes: 8288,
            data: Address(u64::try_from((&raw const *memory).addr()).unwrap()),
            converted: false,
            experts: 1,
        };
        let in_file = |i: usize| Weight {
            data: mapped[i].0.address().plus(mapped[i].1),
            ..copy("same")
        };
        // The locations reported for these buffers, by model number.
        let locations = |is_gone: bool, buffers: Vec<Vec<Weight>>| {
            let mut told = Vec::new();
            let files = Files::new(Process::own(), &paths).unwrap();
            let mut story = Story::new(Process::own(), files, 0, |o| told.push(o));
            story.begin(start(&[Source::Tensors]), 0);
            story.maps = story.process.mappings().unwrap();
            if is_gone {
                let main = story.models.get_mut(&0).unwrap();
                main.stay.becomes(Presence::Gone);
            }
            story.place(buffers, 0);
            drop(story);
            let placed = placed(&told).into_iter();
            placed
                .map(|of| (of.model.0, of.tensors))
                .collect::<Vec<_>>()
        };
        let of = |homes: &[(u32, Home)]| {
            let homes = homes.iter().map(|(no, home)| (TensorNo(*no), *home));
            homes.collect::<Vec<_>>()
        };
        let one = || vec![copy("same")];
        assert_eq!(locations(false, vec![one()]), [], "matches both models");
        assert_eq!(
            locations(true, vec![one()]),
            [(2, of(&[(0, Home::Copied)]))]
        );
        let both = vec![vec![copy("same"), copy("own")], vec![in_file(1)]];
        let expected = [
            (1, of(&[(0, Home::Copied), (1, Home::Copied)])),
            (2, of(&[(0, Home::File)])),
        ];
        assert_eq!(locations(false, both), expected);
        // Data in the other model's file has an unknown location.
        let strange = vec![vec![in_file(0), in_file(1), copy("own")]];
        let expected = [(0, Home::File), (0, Home::Unknown), (1, Home::Copied)];
        assert_eq!(locations(false, strange), [(1, of(&expected))]);
    }

    /// The compute graph takes precedence over search results, and a tensor at the wrong file
    /// offset is ignored.
    #[test]
    fn search_reports_only_tensors_missing_from_compute_graphs() {
        // Other tests map model files in this process too, so use unique tensor names and sizes.
        let names = ["here", "wrong", "named", "converted", "copied", "far"];
        let dir = Directory::new("placed");
        let path = dir.0.join("model.gguf");
        let first = sparse_model_with(&path, &names.map(|name| (name, 8224)));
        let size = usize::try_from(fs::metadata(&path).unwrap().len()).unwrap();
        let mapped = Mapped::new(&File::open(&path).unwrap(), size).unwrap();
        let memory = [Box::new(0_u8), Box::new(0_u8)];
        let own = |place: &u8| Address(u64::try_from((&raw const *place).addr()).unwrap());
        let weight = |no: usize, data: Address| Weight {
            name: names[no].to_owned(),
            ty: 0,
            size_bytes: 8224,
            data,
            converted: no == 3,
            experts: 1,
        };
        let in_file = |no: u64| mapped.address().plus(first + 8224 * no);

        let files = Files::new(Process::own(), &[path]).unwrap();
        let (ask, questions) = channel();
        let ram = Ram::new(PageSize::new(4096).unwrap(), ask);
        let mut told = Vec::new();
        let story = Story::new(Process::own(), files, 1000, |o| told.push(o));
        let mut story = story.watching(ram, &|_| Ok(1000));
        story.begin(start(&[Source::Tensors, Source::Ram]), 1000);
        story.take(news(vec![weight(2, in_file(2))]), 1000);
        story.take(began(1, 1, &graph_reading(&[0])), 1000);
        let copies = [weight(3, own(&memory[0])), weight(4, own(&memory[1]))];
        let pieces: Vec<_> = copies.iter().map(|of| (of.data, of.size_bytes)).collect();
        let [converted, copied] = copies;
        let of_file = vec![
            weight(0, in_file(0)),
            weight(1, in_file(3)),
            weight(2, in_file(2)),
        ];
        // A tensor can be in two buffers, but always with the same size.
        let other = Weight {
            size_bytes: 64,
            ..weight(5, own(&memory[1]))
        };
        let twice = vec![copied, weight(0, own(&memory[1])), other];
        story.place(
            vec![
                of_file,
                vec![converted],
                twice,
                vec![weight(5, Address(16))],
            ],
            5000,
        );
        let of_copies = |question| match question {
            Question::Copies { pieces, .. } => Some(pieces),
            Question::Pages { .. } => None,
        };
        let asked = questions.try_iter().find_map(of_copies).unwrap();
        assert_eq!(asked, [pieces[0], pieces[1], pieces[1]]);
        // A second result must not be reported again.
        story.place(vec![vec![weight(0, in_file(0))]], 6000);
        drop(story);
        let expected = [
            (0, Home::File),
            (0, Home::Copied),
            (3, Home::Converted),
            (4, Home::Copied),
            (5, Home::Unknown),
        ];
        let expected = Placed {
            model: ModelNo(1),
            at: Time(4000),
            tensors: expected.map(|(no, home)| (TensorNo(no), home)).to_vec(),
        };
        assert_eq!(placed(&told), [expected]);
    }

    /// What the engine does between two checks, which are 50 ms apart.
    enum Step {
        Opens,
        Closes,
        /// Runs a pass that began this many milliseconds after the first check.
        Computes(u64),
        Ends,
    }

    /// Runs the steps in a shell that plays the role of the engine, with a check after each step.
    /// Returns the reported state changes with times in milliseconds, and the delay until the next
    /// check.
    fn run_steps(
        name: &str,
        tensor_bytes: u64,
        steps: &[Step],
    ) -> (Vec<(u32, &'static str, u64)>, Duration) {
        let dir = Directory::new(name);
        let path = dir.0.join("model.gguf");
        sparse_model(&path, tensor_bytes);
        let mut shell = Shell::new(&["-m", path.to_str().unwrap()]);
        let files = Files::new(shell.process(), &[]).unwrap();
        // The location of the tensor is unknown.
        let weight = Weight {
            name: "a.weight".to_owned(),
            ty: 0,
            size_bytes: tensor_bytes,
            data: Address(0),
            converted: false,
            experts: 1,
        };
        let list = Arc::new(graph_reading(&[0]));
        let (mut told, now_ns, mut pause) = (Vec::new(), Cell::new(0), Duration::ZERO);
        let mut story = Story::new(shell.process(), files, 0, |o| told.push(o));
        story.take(news(vec![weight]), 0);
        for (step, call) in steps.iter().zip(1..) {
            match step {
                Step::Opens => shell.open(&[&path]),
                Step::Closes => shell.open(&[]),
                Step::Computes(at_ms) => {
                    let began = Message::Began {
                        call,
                        at_ns: at_ms * 1_000_000,
                        scheduler: Address(1),
                        list: list.clone(),
                    };
                    story.take(began, now_ns.get());
                }
                Step::Ends => shell.end(),
            }
            pause = story.look(|| now_ns.get());
            now_ns.set(now_ns.get() + 50_000_000);
        }
        drop(story);
        let in_ms = presence(&told).into_iter();
        let in_ms = in_ms.map(|(no, what, at)| (no, what, at / 1_000_000));
        (in_ms.collect(), pause)
    }

    #[test]
    fn model_is_loaded_once_its_file_stays_closed() {
        use Step::{Closes, Opens};
        let (told, pause) = run_steps(
            "load",
            64,
            &[Closes, Opens, Closes, Opens, Opens, Closes, Closes],
        );
        let expected = [(1, "found", 0), (1, "loading", 50), (1, "loaded", 300)];
        assert_eq!((told, pause), (expected.to_vec(), SECOND));
    }

    /// The shell uses far less memory than the model needs, so it can't have a copy.
    #[test]
    fn model_larger_than_the_engine_is_reported_as_unloaded() {
        let mut steps = vec![Step::Closes, Step::Opens];
        steps.extend((0..21).map(|_| Step::Closes));
        let (told, pause) = run_steps("no-load", 1 << 30, &steps);
        let expected = [
            (1, "found", 0),
            (1, "gone", 0),
            (1, "loading", 50),
            (1, "gone", 1100),
        ];
        assert_eq!((told, pause), (expected.to_vec(), SOON));
    }

    /// The kernel frees the memory of an exiting process first, which looks like an unload.
    #[test]
    fn exiting_engine_does_not_report_unloaded_models() {
        let mut steps = vec![Step::Closes, Step::Computes(40)];
        steps.extend((0..21).map(|_| Step::Ends));
        let (told, _) = run_steps("ends", 64, &steps);
        assert_eq!(told, [(1, "found", 0)]);
    }

    /// An engine can have many model files on its command line and load none of them.
    #[test]
    fn forgotten_model_is_reported_again_only_when_it_loads() {
        let dir = Directory::new("offered");
        let path = |no: usize| dir.0.join(no.to_string());
        let paths: Vec<PathBuf> = (0..MOST_GONE + 2).map(path).collect();
        paths.iter().for_each(|path| sparse_model(path, 1 << 30));
        let arguments = paths.iter().map(|path| path.to_str().unwrap());
        let mut shell = Shell::new(&arguments.collect::<Vec<_>>());
        let files = Files::new(shell.process(), &[]).unwrap();
        let mut told = Vec::new();
        let mut story = Story::new(shell.process(), files, 0, |o| told.push(o));
        story.look(|| 0);
        story.look(|| 1_000_000_000);
        shell.open(&[&paths[0]]);
        story.look(|| 2_000_000_000);
        drop(story);
        let last = u32::try_from(paths.len()).unwrap() + 1;
        let news = presence(&told);
        assert_eq!(news.len(), 2 * paths.len() + 2);
        let expected = [
            (last, "found", 2_000_000_000),
            (last, "loading", 2_000_000_000),
        ];
        assert_eq!(news[2 * paths.len()..], expected);
    }

    /// The pass began before the model was loaded again. Only a later pass shows that loading has
    /// finished, even if it computes the same graph.
    #[test]
    fn late_message_about_a_pass_does_not_end_a_load() {
        use Step::{Closes, Computes, Opens};
        let late = [Closes, Opens, Computes(40), Closes, Closes];
        let expected = [(1, "found", 0), (1, "loading", 50)];
        let (told, pause) = run_steps("late", 64, &late[..3]);
        assert_eq!((told, pause), (expected.to_vec(), SOON));
        let (told, _) = run_steps("late", 64, &late);
        assert_eq!(told.last(), Some(&(1, "loaded", 200)));

        let after_it = [Closes, Opens, Computes(40), Computes(120), Closes, Closes];
        let (told, pause) = run_steps("late", 64, &after_it);
        assert_eq!((told, pause), (expected.to_vec(), SECOND));
    }

    /// The start of a session in which these sources are available.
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

    /// The user passed a model file, but the engine reads the same tensors from a file that isn't
    /// recognized as a model.
    #[test]
    fn page_sources_stop_if_the_engine_uses_another_file() {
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
            began(1, 1, &graph_reading(&[0])),
            began(2, 1, &graph_reading(&[0])),
        ] {
            story.take(message, 2000);
        }
        assert!(story.passes.is_empty());
        drop(story);

        let state = SourceState::Missing(Reason::OtherFile("other.bin".to_owned()));
        let expected = [Source::Ram, Source::Disk].map(|source| (source, state.clone()));
        assert_eq!(changes(&told), expected);
        // Tensors and passes are still reported.
        let homes = lists(&told).iter().map(|list| list.reads[0].home).collect();
        let passes = told
            .iter()
            .filter(|o| matches!(o, Observation::PassBegan(_)));
        assert_eq!((homes, passes.count()), (vec![Home::Unknown], 2));
    }

    /// The reported state changes of the sources.
    fn changes(told: &[Observation]) -> Vec<(Source, SourceState)> {
        let change = |o: &Observation| match o {
            Observation::SourceChanged { source, state, .. } => Some((*source, state.clone())),
            _ => None,
        };
        told.iter().filter_map(change).collect()
    }

    /// The page cache activity of an interval in which these calls ran.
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

    /// The reported intervals: end, passes, and whether some of the reads may have another cause.
    fn periods(told: &[Observation]) -> Vec<(u64, Vec<CallNo>, bool)> {
        let period = |o: &Observation| match o {
            Observation::Disk(of) => Some((of.at.0, of.calls.clone(), of.uncertain)),
            _ => None,
        };
        told.iter().filter_map(period).collect()
    }

    /// The engine has no model at first.
    #[test]
    fn page_tracing_starts_when_a_model_is_found_later() {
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
        let list = graph_reading(&[0]);
        let query = "blk.0.attn_q.weight";
        story.take(news(vec![loaded.weight(query)]), 2900);
        // This pass begins at 1001, before the files are traced.
        story.take(began(1, 1, &list), 3000);

        // The first query was sent before the model was found, so it covers no pages. The next one
        // covers all of them.
        let answer = |story: &mut Story<'_, _>| {
            let Ok(Question::Pages { blocks, .. }) = questions.try_recv() else {
                panic!("expected a query about pages");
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

        // The first interval ended before the model's files were traced.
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
        // Some reads of the first pass were missed, so no interval lists it.
        let expected = [(3000, vec![], true), (4000, vec![CallNo(3500)], false)];
        assert_eq!(periods(&told), expected);
        assert_eq!(changes(&told), []);
        let mut session = Session::new(1 << 20);
        for observation in told {
            session.observe(observation).unwrap();
        }
    }

    #[test]
    fn failed_page_tracing_disables_ram_and_disk_sources() {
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
        story.take(began(1, 1, &graph_reading(&[0])), 1000);
        assert!(story.passes.is_empty());
        drop(story);
        let missing = |source| (source, SourceState::Missing(why.clone()));
        assert_eq!(changes(&told), [Source::Ram, Source::Disk].map(missing));
        assert_eq!(models(&told).len(), 1);
    }

    /// The disk source is unavailable while all models are on a RAM-backed file system.
    #[test]
    fn disk_source_starts_with_the_first_model_on_disk() {
        let (loaded, query) = (Loaded::new("dense", "on-disk"), "blk.0.attn_q.weight");
        let ram = Ram::new(PageSize::new(4096).unwrap(), channel().0);
        let mut told = Vec::new();
        let files = Files::new(Process::own(), &[]).unwrap();
        let story = Story::new(Process::own(), files, 1000, |o| told.push(o));
        let mut story = story.watching(ram, &|_| Ok(1000));
        story.begin(start(&[Source::Tensors, Source::Ram]), 1000);
        // The tensors of this pass don't belong to any known model.
        story.take(began(1, 1, &graph_reading(&[0])), 1000);
        story.take(period(2000, &[1], Vec::new()), 2000);
        story.take(news(vec![loaded.weight(query)]), 2000);
        story.take(began(2, 2, &graph_reading(&[0])), 2000);
        let read = loaded.reads(query, &story.files);
        story.take(period(3000, &[1, 2], read), 3000);
        drop(story);
        let expected = [
            (Source::Tensors, SourceState::Missing(Reason::NoFile)),
            (Source::Disk, SourceState::Working),
            (Source::Tensors, SourceState::Working),
        ];
        assert_eq!(changes(&told), expected);
        // The first pass was still running and may have caused some of the reads.
        assert_eq!(periods(&told), [(2000, vec![CallNo(2)], true)]);
    }

    /// The session must accept all observations and arrive at the same numbers.
    #[test]
    fn interval_is_reported_with_its_passes_and_reads() {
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

        // No page is in RAM at the start.
        let Ok(Question::Pages { blocks, .. }) = questions.try_recv() else {
            panic!("expected a query for all pages at the start");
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
                        // Every page was read twice.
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
        // The graph reads the embedding table by row and the other tensor completely.
        let mut list = graph_reading(&[1]);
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
            // The timestamp is older than the end of the previous interval.
            period(4000, 1, &[of_table], &[1]),
            // The tensors of this pass aren't in any known file, so it may have caused some of the
            // reads.
            began(3, 2, &graph_reading(&[2])),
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
            // Call 2 isn't a pass, so it isn't listed.
            (4000, vec![CallNo(1)], vec![of_query], vec![], false),
            (4000, vec![CallNo(1)], vec![], vec![row], true),
            (4500, vec![CallNo(1)], vec![of_query], vec![], true),
            (5000, vec![], vec![], vec![], false),
        ];
        assert_eq!(periods, expected);

        // Reported a second time once the graph shows that the query tensor isn't read by row.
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
    fn passes_are_not_remembered_without_page_tracing() {
        let loaded = Loaded::new("dense", "forget");
        let files = Files::new(Process::own(), &loaded.made.files).unwrap();
        let mut story = Story::new(Process::own(), files, 1000, |_| {});
        story.take(news(vec![loaded.weight("blk.0.attn_q.weight")]), 1000);
        for call in 1..10 {
            story.take(began(call, 1, &graph_reading(&[0])), 1000);
        }
        assert!(story.passes.is_empty());
    }

    #[test]
    fn repeated_graph_keeps_its_number() {
        let loaded = Loaded::new("dense", "again");
        let weights =
            ["blk.0.attn_q.weight", "blk.1.attn_q.weight"].map(|name| loaded.weight(name));
        let (one, both) = (graph_reading(&[0]), graph_reading(&[0, 1]));
        // Calls without input tokens or without weights aren't passes.
        let (no_text, no_weights) = (
            List {
                tokens: None,
                ..one.clone()
            },
            graph_reading(&[]),
        );
        let calls = [&one, &both, &no_text, &no_weights, &one];
        let calls = (1..).zip(calls).map(|(call, list)| began(call, 1, list));
        let told = observe([news(weights.to_vec())].into_iter().chain(calls).collect());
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
