//! Turns the messages of the other threads into observations for the session.
//!
//! The messages describe tensors as the engine knows them, by name, type, size and address. This
//! module matches them to the tensors in the model files, and keeps track of which models are
//! loaded.

use std::{
    borrow::Cow,
    cmp::Reverse,
    collections::{BTreeMap, HashMap, HashSet},
    mem,
    sync::{Arc, mpsc::Sender},
    time::Duration,
};

use tt_model::{SetId, TensorId, is_encoder_tensor};
use tt_probe::PageInterval;
use tt_session::{
    Access, CallId, ComputeGraph, ContextId, DiskInterval, ExpertSelection, FoundLocations,
    GraphId, LoadState, Location, MAX_GRAPH_ENTRIES, MAX_UNLOADED_MODELS, ModelId, Observation,
    PassBegan, PassEnded, RamSnapshot, Read, Reason, Source, SourceState, Start, TableRows, Time,
    UsedExperts, graph_entries,
};

use crate::{
    IdleReason,
    access_tracker::AccessTracker,
    accessed::CheckResult,
    buffer::Memory,
    calls::{Context, MAX_LAST_GRAPHS, Message},
    counters::anonymous_bytes,
    files::{Files, ModelOnDisk},
    ggml::type_before_repacking,
    graph::{Graph, WeightChanges, WeightId},
    load_state::{Check, LoadTracker},
    memory::{Address, Mapping, Mappings, Process},
    merged::{differs_from_file, matches_file, merged_by_ollama, tensors_in},
    model_search::{KnownModels, LoadedModel},
    ram::RamTracker,
    raw_struct::Weight,
    search::{SearchRequest, SearchResult, TensorKey},
    speech_part::{find_prefix, is_created_table},
};

/// Maximum number of passes to report per interval. Every pass starts a new interval if the reader
/// has collected the previous one, so real engines stay far below this.
const MAX_PASSES: usize = 1000;
/// Polling interval for the engine's open files while no model is loaded or one is loading.
const FAST_CHECK_INTERVAL: Duration = Duration::from_millis(50);
/// Interval between two full checks of which models are loaded.
const CHECK_INTERVAL: Duration = Duration::from_secs(1);
/// llama.cpp runs a warm-up pass right after loading a model, and its compute graph contains the
/// location of every tensor. Wait this long for it before falling back to a memory search.
/// ENGINE(llama.cpp b13710): common/common.cpp common_init_from_params
const WARM_UP_TIME: Duration = Duration::from_millis(500);
/// How long the engine may take to load a second model after the first one, such as a draft model or
/// an encoder for images. It can have the file open for only a moment.
const NEXT_LOAD_TIME: Duration = Duration::from_secs(5);
/// Number of searches without a result before giving up. The delay between them starts at one
/// second and doubles each time.
const MAX_FAILED_SEARCHES: u32 = 6;

/// Traces the page cache events of model files.
pub trait PageTracer {
    /// Starts tracing the files of newly found models, and returns the time when tracing started.
    /// Earlier events may be missing.
    fn add(&self, models: &mut [ModelOnDisk]) -> Result<u64, Reason>;

    /// Stops tracing the files of a model. Our mappings of them can be removed afterwards.
    fn remove(&self, model: &ModelOnDisk);
}

/// A compute graph whose tensors have been matched to a model file.
#[derive(Clone)]
struct MatchedGraph {
    id: GraphId,
    context: ContextId,
    /// Index of the model in `Files::models`.
    model_index: usize,
    /// The tensors that the graph reads by row.
    rows: Vec<TableRows>,
    /// For each expert selection of the graph, its index in `ComputeGraph::selections`. `None` if
    /// the tensor isn't part of a known expert set.
    selections: Vec<Option<usize>>,
    /// One entry per selection in `ComputeGraph::selections`, without any experts. Contains a reason
    /// if no event can show the experts of this set.
    no_experts: Vec<UsedExperts>,
}

/// Identifies a context of llama.cpp, or the scheduler of an encoder for images or audio. The compute
/// calls of a context that have no input tokens are treated like those of another context, because
/// they aren't passes: they prepare the input for one, as the encoder of a draft model does.
/// ENGINE(llama.cpp b13710): common/speculative.cpp common_speculative_impl_draft_eagle3,
/// common_speculative_impl_draft_dflash
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct ContextKey {
    context: Context,
    has_tokens: bool,
}

/// What is known about the passes of a context, or about its calls without input tokens.
struct ReportedContext {
    id: ContextId,
    /// Index of the model in `Files::models`.
    model_index: usize,
    /// Incomplete UTF-8 sequence at the end of the last pass. The next token continues it.
    partial_utf8: Vec<u8>,
}

/// A model that has been reported to the session.
struct ReportedModel {
    id: ModelId,
    /// Whether it is loading, loaded or unloaded.
    load: LoadTracker,
    /// When the engine last started to load this model, or unloaded it.
    load_changed_ns: u64,
    /// Value of `Reporter::load_changes` at that time. Orders the models by when they were
    /// unloaded.
    load_change: u64,
    /// What compute graphs have shown since the model was loaded.
    graph_info: GraphInfo,
    /// `None` once a memory search has found tensors of this model, or after too many failed
    /// searches.
    search: Option<PendingSearch>,
    /// The tensors that the last memory search has found. `None` if there was none since the model was
    /// loaded, or if it can have missed some.
    found: Option<HashSet<TensorId>>,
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

/// When to search for loaded models whose files are unknown.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum SearchTime {
    /// A search takes a few tenths of a second of CPU time, so it can slow down an engine that is
    /// computing.
    WhenIdle,
    /// Passes can't be shown until the file is found.
    Now,
}

/// Searches for loaded models whose files are neither mapped, open nor on the command line.
#[derive(Default)]
struct ModelSearch {
    /// `None` if there is no reason for another search.
    next: Option<SearchTime>,
    /// Set while a search is running: the value of `load_changes` when it was requested.
    running: Option<u64>,
    /// Whether the engine has used tensors that it didn't use before the last search. Only then can
    /// another one find more.
    has_new_tensors: bool,
    /// Number of passes of encoders that were skipped because a search for their file is still to
    /// come or running.
    skipped_passes: u64,
}

/// What compute graphs have shown about a model since it was loaded.
#[derive(Default)]
struct GraphInfo {
    graphs: HashSet<GraphId>,
    weights: HashSet<WeightId>,
    /// One sample tensor per memory mapping that contains tensors, keyed by the start of the
    /// mapping.
    samples: BTreeMap<Address, (Address, Location)>,
    /// A graph reads experts from the expert cache or from unknown tensors, and the location of the
    /// originals is unknown. A memory search can find them.
    lacks_originals: bool,
}

impl GraphInfo {
    /// Returns whether the sample tensors are still mapped as before, or `None` if there are none.
    fn are_samples_in_place(&self, on_disk: &ModelOnDisk, maps: &Mappings) -> Option<bool> {
        let is_mapped = |(at, location): &(Address, Location)| {
            maps.at(*at).is_some_and(|mapping| match location {
                Location::File => on_disk.file_at(mapping).is_some(),
                _ => mapping.is_memory(),
            })
        };
        (!self.samples.is_empty()).then(|| self.samples.values().all(is_mapped))
    }
}

/// The tensors that compute graphs have named, and their locations.
#[derive(Default)]
struct NamedWeights {
    /// Indexed by `WeightId`.
    all: Vec<(Weight, Location)>,
    /// Expert tensors in main memory, by model and name. If the engine uses its expert cache, the
    /// graph only contains the matrices in the cache. These are the tensors that the cache is filled
    /// from.
    originals: HashMap<(usize, String), (Weight, Location)>,
}

impl NamedWeights {
    fn get(&self, id: WeightId) -> Option<&Weight> {
        Some(&self.all.get(id.0)?.0)
    }

    /// Changes the name of a tensor to the one in the mmproj file, unless it already has that name
    /// or isn't in the file.
    fn add_prefix(&mut self, id: WeightId, prefix: &str) {
        if let Some((weight, _)) = self.all.get_mut(id.0)
            && !weight.name.starts_with(prefix)
            && !is_created_table(weight)
        {
            weight.name.insert_str(0, prefix);
        }
    }

    /// Remembers the expert tensors in main memory that a graph reads. The next graph may only read
    /// them from the expert cache.
    fn remember_originals(&mut self, reads: &[(WeightId, Access)], on_disk: usize) {
        for (id, access) in reads {
            if let (Access::Experts, Some(named)) = (access, self.all.get(id.0))
                && named.0.memory == Some(Memory::Cpu)
            {
                let key = (on_disk, named.0.name.clone());
                self.originals.insert(key, named.clone());
            }
        }
    }

    /// Returns a tensor from a graph of this model, and its location. If the graph reads it from the
    /// expert cache, this is the original, unless it hasn't been found yet.
    fn original(&self, id: WeightId, on_disk: usize) -> Option<&(Weight, Location)> {
        let named = self.all.get(id.0)?;
        let original = match named.0.memory {
            Some(Memory::ExpertCache) => self.originals.get(&(on_disk, named.0.name.clone())),
            _ => None,
        };
        Some(original.unwrap_or(named))
    }
}

/// A pass that was reported to the session and hasn't ended.
struct RunningPass {
    matched: MatchedGraph,
    context: ContextKey,
}

pub struct Reporter<'a, T> {
    process: Process,
    files: Files,
    report: T,
    /// Start of the session (`CLOCK_MONOTONIC`).
    start_ns: u64,
    weights: NamedWeights,
    maps: Mappings,
    contexts: HashMap<ContextKey, ReportedContext>,
    /// The models that the session knows, keyed by their index in `Files::models`. The session only
    /// remembers the last `MAX_UNLOADED_MODELS` unloaded models, so older ones are removed here as
    /// well.
    models: BTreeMap<usize, ReportedModel>,
    /// Counts how often any model started loading or was unloaded.
    load_changes: u64,
    /// Length of `Files::models` at the last check, or `None` before the first one.
    checked_files: Option<usize>,
    /// Time of the next full check.
    next_check_ns: u64,
    next_context: u32,
    next_model: u32,
    next_graph: u32,
    /// The different graphs of the models in `models`.
    graphs: Vec<ComputeGraph>,
    /// The last compute graph of each scheduler, which is identified by its address and its context.
    /// llama.cpp reuses graphs, so most passes don't have to be matched again.
    last_graphs: HashMap<(Address, ContextKey), (Arc<Graph>, Option<MatchedGraph>)>,
    running: HashMap<u64, RunningPass>,
    /// Number and start time of the last call of each context.
    last_calls: HashMap<ContextId, (u64, Time)>,
    /// Set once a tensor was found at the wrong file offset. The engine's structs probably have a
    /// different layout than we expect, so all further passes are ignored.
    has_misplaced_tensor: bool,
    /// The tensor source is reported as unavailable, because the engine uses a model whose file is
    /// unknown.
    is_file_missing: bool,
    /// Whether the passes of encoders for images and audio can be traced, as reported last.
    encoder_state: SourceState,
    /// `None` if page cache tracing is unavailable or was stopped.
    ram: Option<RamTracker>,
    page_tracer: Option<&'a dyn PageTracer>,
    /// Sends requests to the search thread.
    search_requests: Option<Sender<SearchRequest>>,
    /// Set while a search is running: the value of `load_changes` when it was requested.
    running_search: Option<u64>,
    /// Sends requests to the thread that searches for models.
    model_search_requests: Option<Sender<KnownModels>>,
    model_search: ModelSearch,
    /// Until then, the open files are checked as often as while a model is being loaded.
    fast_until_ns: u64,
    /// `None` if accessed bits aren't checked.
    accesses: Option<AccessTracker>,
    /// Whether the disk source is available. It isn't if all models are on a RAM-backed file
    /// system.
    is_disk_available: bool,
    /// The passes that later intervals can still refer to, and their models. The model is `None` if
    /// it is unknown, or if the pass began before the model's page events were traced, because some
    /// of its reads were missed then.
    passes: BTreeMap<u64, Option<ModelId>>,
    /// End of the last interval.
    last_interval_end: Time,
    /// Time of the last start or end of a pass. Initially the start of the session.
    last_activity_ns: u64,
}

/// Returns the state of the disk source. It is unavailable if all models are on tmpfs or a similar
/// file system, because these never read from disk and have no page cache events.
pub fn disk_state(models: &[ModelOnDisk]) -> SourceState {
    if models.is_empty() || !models.iter().all(ModelOnDisk::is_in_memory) {
        return SourceState::Working;
    }
    let what = "page cache events for files on tmpfs";
    SourceState::Unavailable(Reason::KernelLacks(what.to_owned()))
}

impl<'a, T: FnMut(Observation)> Reporter<'a, T> {
    /// Creates a reporter without RAM and disk data, see [`Reporter::with_ram`].
    pub fn new(process: Process, files: Files, start_ns: u64, report: T) -> Reporter<'a, T> {
        Reporter {
            process,
            files,
            report,
            start_ns,
            weights: NamedWeights::default(),
            maps: Mappings::default(),
            contexts: HashMap::new(),
            models: BTreeMap::new(),
            load_changes: 0,
            checked_files: None,
            next_check_ns: 0,
            next_context: 1,
            next_model: 1,
            next_graph: 1,
            graphs: Vec::new(),
            last_graphs: HashMap::new(),
            running: HashMap::new(),
            last_calls: HashMap::new(),
            has_misplaced_tensor: false,
            is_file_missing: false,
            encoder_state: SourceState::Working,
            ram: None,
            page_tracer: None,
            search_requests: None,
            running_search: None,
            model_search_requests: None,
            model_search: ModelSearch::default(),
            fast_until_ns: 0,
            accesses: None,
            is_disk_available: false,
            passes: BTreeMap::new(),
            last_interval_end: Time(0),
            last_activity_ns: start_ns,
        }
    }

    /// Enables the RAM and disk sources. The page events of all models in `files` must already be
    /// traced. `tracer` traces those that are found later.
    pub fn with_ram(mut self, mut ram: RamTracker, tracer: &'a dyn PageTracer) -> Reporter<'a, T> {
        for model in &mut self.files.models {
            model.traced_since_ns = Some(self.start_ns);
            ram.add(&model.model);
        }
        (self.ram, self.page_tracer) = (Some(ram), Some(tracer));
        self
    }

    /// Enables the memory search, which finds the tensors of an idle engine.
    pub fn with_search(mut self, search: Sender<SearchRequest>) -> Reporter<'a, T> {
        self.search_requests = Some(search);
        self
    }

    /// Enables the search for loaded models whose files aren't found in another way.
    pub fn with_model_search(mut self, search: Sender<KnownModels>) -> Reporter<'a, T> {
        self.model_search_requests = Some(search);
        self
    }

    /// Enables the source for accessed tensors and experts.
    pub fn with_accessed_bits(mut self, accesses: AccessTracker) -> Reporter<'a, T> {
        self.accesses = Some(accesses);
        self
    }

    /// Reports the start of the session and the models found so far, and queries which of their
    /// pages are in RAM.
    pub fn start(&mut self, start: Start, now_ns: u64) {
        let disk = (Source::Disk, SourceState::Working);
        self.is_disk_available = start.sources.contains(&disk);
        self.report(Observation::Start(start));
        self.maps = self.process.mappings().unwrap_or_default();
        if !self.maps.is_empty() {
            self.update_load_states(now_ns);
        }
        self.model_search.next = Some(SearchTime::WhenIdle);
        self.fast_until_ns = now_ns.saturating_add(nanoseconds(NEXT_LOAD_TIME));
        if let Some(ram) = &mut self.ram {
            ram.query_all_pages(true, now_ns);
        }
    }

    /// Checks which models are loading, loaded or unloaded. Returns the delay until the next check.
    /// `clock` returns `CLOCK_MONOTONIC` time.
    pub fn poll(&mut self, clock: impl Fn() -> u64) -> Duration {
        let now_ns = clock();
        let known = self.files.models.len();
        // Listing the open files is cheap, so do that on every call.
        let is_due = now_ns >= self.next_check_ns
            || self
                .models
                .values()
                .any(|model| model.load.is_file_closed())
            || self.files.has_changed();
        if is_due {
            if !self.check_models(now_ns) {
                return CHECK_INTERVAL;
            }
            self.search_if_due(now_ns);
            self.search_models_if_due(now_ns);
            self.report_ram(now_ns);
            self.update_access_checks();
        }
        let may_load_soon =
            self.is_loading() || !self.has_text_model() || now_ns < self.fast_until_ns;
        let pause = match may_load_soon {
            true => FAST_CHECK_INTERVAL,
            false => CHECK_INTERVAL,
        };
        // If every check is slow, for example because the engine has thousands of files, wait
        // longer to keep the overhead below 5%. A check that finds a new model is slow only once,
        // so it doesn't count.
        let duration = Duration::from_nanos(clock().saturating_sub(now_ns));
        match self.files.models.len() > known {
            true => pause,
            false => pause.max(duration * 20),
        }
    }

    /// Checks which models are loaded. Returns false if the process is exiting.
    fn check_models(&mut self, now_ns: u64) -> bool {
        self.next_check_ns = now_ns.saturating_add(nanoseconds(CHECK_INTERVAL));
        let maps = self.process.mappings().unwrap_or_default();
        // An exiting process loses its mappings first. That doesn't mean its models were unloaded.
        if maps.is_empty() {
            return false;
        }
        self.maps = maps;
        self.scan_files(now_ns);
        self.update_load_states(now_ns);
        true
    }

    /// Looks for model files that are new, or that the engine can no longer load. `self.maps` has
    /// to be up to date.
    fn scan_files(&mut self, now_ns: u64) {
        let known = self.files.models.len();
        self.files.scan(&self.maps);
        for (on_disk, model) in self.files.models.iter_mut().enumerate() {
            if model.must_be_released() {
                if let Some(ram) = &mut self.ram {
                    ram.clear_pages(on_disk);
                }
                if let Some(tracer) = self.page_tracer {
                    tracer.remove(model);
                }
                model.release();
            }
        }
        if self.files.models.len() > known {
            // The engine may already use the new model. llama.cpp reuses its graph for many passes,
            // so match the last one again.
            self.last_graphs.clear();
            for (weight, location) in &mut self.weights.all {
                if *location == Location::Unknown {
                    *location = locate(weight, &self.maps, &self.files);
                }
            }
        }
        self.trace_new_models(now_ns);
    }

    fn loaded_models(&self) -> impl Iterator<Item = (usize, &ReportedModel)> {
        let models = self.models.iter();
        let loaded = models.filter(|(_, model)| model.load.state() == LoadState::Loaded);
        loaded.map(|(on_disk, model)| (*on_disk, model))
    }

    /// Requests a memory search if it is due for a loaded model whose tensor locations no compute
    /// graph has shown yet.
    fn search_if_due(&mut self, now_ns: u64) {
        let is_due = |(on_disk, model): (usize, &ReportedModel)| {
            let graph_info = &model.graph_info;
            // A graph of an encoder doesn't show all locations. The encoders for images and for audio
            // can be in the same file, and some models don't use the last layer of their encoder.
            let is_incomplete =
                graph_info.lacks_originals || self.files.models[on_disk].model.is_encoder();
            let is_needed = graph_info.graphs.is_empty() || is_incomplete;
            let search = model.search.filter(|_| is_needed);
            search.is_some_and(|search| search.next_ns <= now_ns)
        };
        let is_wanted = self.loaded_models().any(is_due);
        let Some(search) = &self.search_requests else {
            return;
        };
        if !is_wanted || self.running_search.is_some() || self.has_misplaced_tensor {
            return;
        }
        // Search for the tensors of all loaded models. Models can share tensor names, and the
        // complete set shows which model a buffer belongs to.
        let models = self
            .loaded_models()
            .map(|(on_disk, _)| &self.files.models[on_disk].model);
        let mut request = SearchRequest::default();
        for model in models {
            for (_, tensor) in model.tensors() {
                let keys = match tensor.skipped {
                    true => &mut request.optional,
                    false => &mut request.required,
                };
                keys.push(TensorKey {
                    name: tensor.engine_name().to_owned(),
                    ty: type_before_repacking(tensor.ty.0),
                    size_bytes: tensor.range.len_bytes(),
                });
            }
            request.merged.extend(merged_by_ollama(model));
        }
        // Sending only fails during shutdown, when the receiver is gone.
        let _ = search.send(request);
        self.running_search = Some(self.load_changes);
    }

    /// Requests a search for loaded models whose files are unknown, if one is due.
    fn search_models_if_due(&mut self, now_ns: u64) {
        let is_due = match self.model_search.next {
            None => false,
            Some(SearchTime::WhenIdle) => {
                self.running.is_empty() && self.idle_reason(now_ns) == Some(IdleReason::Idle)
            }
            // While the engine loads a model, it may still open its file.
            Some(SearchTime::Now) => !self.is_loading(),
        };
        if !is_due || self.model_search.running.is_some() {
            return;
        }
        let Some(requests) = &self.model_search_requests else {
            return;
        };
        let known = self.loaded_models();
        let known = KnownModels::new(known.map(|(on_disk, _)| &self.files.models[on_disk]));
        // Sending only fails during shutdown, when the receiver is gone.
        let _ = requests.send(known);
        let search = &mut self.model_search;
        (search.next, search.running) = (None, Some(self.load_changes));
        search.has_new_tensors = false;
    }

    /// Requests a search because the engine uses a model whose file is unknown. Returns whether one
    /// will run, or is running. It isn't repeated until the engine uses other tensors.
    fn request_model_search(&mut self) -> bool {
        if self.model_search_requests.is_none() {
            return false;
        }
        let search = &mut self.model_search;
        if mem::take(&mut search.has_new_tensors) {
            search.next = Some(SearchTime::Now);
        }
        search.next.is_some() || search.running.is_some()
    }

    /// Adds the loaded models that a search has found.
    fn handle_found_models(&mut self, found: &[LoadedModel], now_ns: u64) {
        if self.model_search.running.take() != Some(self.load_changes) {
            // A model was loaded or unloaded during the search, so the result can be stale.
            self.model_search.next = Some(SearchTime::Now);
            return;
        }
        let maps = self.process.mappings().unwrap_or_default();
        // An exiting process loses its mappings first.
        if maps.is_empty() {
            return;
        }
        self.maps = maps;
        self.files.add_found(found);
        self.scan_files(now_ns);
        let at = self.time(now_ns);
        let found = found
            .iter()
            .filter_map(|model| self.files.position_of(model));
        for on_disk in found.collect::<Vec<_>>() {
            self.model_id(on_disk, at);
            let load = self.models.get_mut(&on_disk).map(|model| &mut model.load);
            match load {
                // A check would assume that a copied model isn't loaded, because its file was found
                // so late.
                Some(load) if load.state() == LoadState::Loaded => load.set(LoadState::Loaded),
                _ => self.report_load_state(on_disk, LoadState::Loaded, now_ns),
            }
        }
        self.report_skipped_encoder_passes(at);
    }

    /// Reports the passes of encoders that were skipped during a search for their file, and whether
    /// it was found.
    fn report_skipped_encoder_passes(&mut self, at: Time) {
        let is_encoder =
            |(on_disk, _): (usize, &ReportedModel)| self.files.models[on_disk].model.is_encoder();
        let has_encoder = self.loaded_models().any(is_encoder);
        let no_file = SourceState::Unavailable(Reason::NoFile);
        if has_encoder && self.encoder_state == no_file {
            self.set_encoder_state(SourceState::Working, at);
        }
        if !has_encoder && self.model_search.next == Some(SearchTime::Now) {
            return;
        }
        let count = mem::take(&mut self.model_search.skipped_passes);
        match has_encoder {
            _ if count == 0 => {}
            true => self.report(Observation::Lost {
                source: Source::Encoders,
                count,
                at,
            }),
            // This explains why the passes are missing, so they don't count as lost.
            false => self.set_encoder_state(no_file, at),
        }
    }

    /// Handles the result of a memory search.
    fn handle_search_result(&mut self, result: SearchResult, now_ns: u64) {
        let finished = self.running_search.take();
        // If a model was loaded or unloaded during the search, some addresses may be stale. Discard
        // the result and let the next check request a new search.
        if self.check_models(now_ns)
            && finished == Some(self.load_changes)
            && !self.has_misplaced_tensor
        {
            self.report_locations(result, now_ns);
            let graphs = self.last_graphs.values();
            let unknown = graphs.filter(|(_, matched)| matched.is_none());
            let unknown: Vec<Arc<Graph>> = unknown.map(|(graph, _)| graph.clone()).collect();
            for graph in unknown {
                self.reject_models(&graph, now_ns);
            }
        }
    }

    /// Reports the location of every tensor that was found and that no compute graph has named yet.
    fn report_locations(&mut self, result: SearchResult, now_ns: u64) {
        let mut found: BTreeMap<usize, Vec<(TensorId, Location, Weight)>> = BTreeMap::new();
        for mut weights in result.buffers {
            if weights.iter().any(is_created_table) {
                let Some(prefix) = self.prefix_in_mmproj(weights.iter()) else {
                    continue;
                };
                for weight in weights
                    .iter_mut()
                    .filter(|weight| !is_created_table(weight))
                {
                    weight.name.insert_str(0, &prefix);
                }
            }
            let Some(on_disk) = self.model_of(&weights) else {
                continue;
            };
            let locations = found.entry(on_disk).or_default();
            for weight in weights {
                let tensors = self.find_tensors(&weight, on_disk);
                let model = &self.files.models[on_disk].model;
                let has_experts = |(tensor, ..): &(TensorId, Location, Weight)| {
                    let tensor = model.tensor(*tensor);
                    tensor.is_some_and(|tensor| tensor.expert_set.is_some())
                };
                if weight.memory == Some(Memory::Cpu) && tensors.iter().any(has_experts) {
                    let location = locate(&weight, &self.maps, &self.files);
                    let key = (on_disk, weight.name.clone());
                    self.weights.originals.insert(key, (weight, location));
                }
                locations.extend(tensors);
            }
        }
        let at = self.time(now_ns);
        let mut incomplete = Vec::new();
        for (on_disk, reported) in &mut self.models {
            let Some(search) = &mut reported.search else {
                continue;
            };
            let tensors = found.get(on_disk).into_iter().flatten();
            let tensors = tensors.map(|(tensor, ..)| *tensor).collect();
            reported.found = result.is_complete.then_some(tensors);
            let Some(found) = found.remove(on_disk).filter(|found| !found.is_empty()) else {
                search.failed += 1;
                search.next_ns = now_ns + (nanoseconds(CHECK_INTERVAL) << (search.failed - 1));
                reported.search = reported
                    .search
                    .filter(|search| search.failed < MAX_FAILED_SEARCHES);
                continue;
            };
            reported.search = None;
            if mem::take(&mut reported.graph_info.lacks_originals) {
                incomplete.push(*on_disk);
            }
            let model = &self.files.models[*on_disk].model;
            let named = reported.graph_info.weights.iter();
            let named = named.filter_map(|id| self.weights.get(*id));
            let named = named.flat_map(|weight| tensors_in(weight, model));
            let named: HashSet<TensorId> = named.map(|(tensor, _)| tensor).collect();
            let new = || found.iter().filter(|(tensor, ..)| !named.contains(tensor));
            let mut tensors: Vec<_> = new()
                .map(|(tensor, location, _)| (*tensor, *location))
                .collect();
            tensors.sort_unstable_by_key(|(tensor, _)| *tensor);
            if tensors.is_empty() {
                continue;
            }
            (self.report)(Observation::LocationsFound(FoundLocations {
                model: reported.id,
                at,
                tensors,
            }));
            if let Some(ram) = &mut self.ram {
                let copies = new().filter(|(_, location, _)| is_copy(*location));
                let copies = copies.filter_map(|(id, _, weight)| {
                    Some((*id, (weight.address()?, weight.size_bytes)))
                });
                ram.add_found_copies(*on_disk, copies, now_ns);
            }
        }
        for on_disk in incomplete {
            self.match_graphs_again(on_disk, now_ns);
        }
    }

    /// Matches the last graphs of a model again after a search has found the originals of tensors in
    /// the expert cache.
    fn match_graphs_again(&mut self, on_disk: usize, now_ns: u64) {
        let mut last_graphs = Vec::new();
        for ((scheduler, context), (graph, matched)) in &self.last_graphs {
            let model_index = self
                .contexts
                .get(context)
                .map(|context| context.model_index);
            if model_index == Some(on_disk) {
                let before = matched.as_ref().map(|matched| matched.id);
                last_graphs.push((before, *scheduler, *context, graph.clone()));
            }
        }
        last_graphs.sort_unstable_by_key(|(before, ..)| *before);
        for (_, scheduler, context, graph) in last_graphs {
            let matched = self.match_graph(context, &graph, now_ns, now_ns);
            self.last_graphs
                .insert((scheduler, context), (graph, matched));
        }
    }

    /// Returns the loaded model that the tensors of a buffer belong to, or `None` if two models
    /// match equally well.
    fn model_of(&self, weights: &[Weight]) -> Option<usize> {
        let match_quality =
            |on_disk| self.match_counts(weights.iter(), &self.files.models[on_disk]);
        let mut candidates: Vec<_> = self
            .loaded_models()
            .map(|(index, _)| (match_quality(index), index))
            .collect();
        candidates.sort_unstable();
        let (best_match, on_disk) = candidates.pop()?;
        let is_clear = candidates.last().is_none_or(|(next, _)| *next < best_match);
        (is_clear && best_match != (0, 0)).then_some(on_disk)
    }

    /// Returns the tensors of this model that the weight contains, usually one, with their
    /// locations. Leaves out a tensor whose type or size differs from the model, or whose data is in
    /// the model's file but at the wrong offset.
    fn find_tensors(&self, weight: &Weight, on_disk: usize) -> Vec<(TensorId, Location, Weight)> {
        let on_disk = &self.files.models[on_disk];
        let find = |(tensor, weight): (TensorId, Cow<'_, Weight>)| {
            let is_it = matches_file(&weight, &on_disk.model, tensor);
            if !is_it || self.is_misplaced(&weight, on_disk) {
                return None;
            }
            let location = locate(&weight, &self.maps, &self.files);
            let location = self.location_of(&weight, location, on_disk);
            Some((tensor, location, weight.into_owned()))
        };
        let tensors = tensors_in(weight, &on_disk.model).into_iter();
        tensors.filter_map(find).collect()
    }

    /// The engine's memory mappings at the last check.
    pub fn maps(&self) -> &Mappings {
        &self.maps
    }

    /// Whether the engine was loading a model at the last check.
    pub fn is_loading(&self) -> bool {
        let mut models = self.models.values();
        models.any(|model| model.load.state() == LoadState::Loading)
    }

    /// Whether a model other than an image encoder was loaded at the last check. An encoder is only
    /// used together with a text model, and if it's small, we can't detect that it was freed.
    fn has_text_model(&self) -> bool {
        let is_encoder = |on_disk: usize| self.files.models[on_disk].model.is_encoder();
        self.loaded_models()
            .any(|(on_disk, _)| !is_encoder(on_disk))
    }

    /// Returns why the engine is idle, or `None` if it is computing or loading a model.
    pub fn idle_reason(&self, now_ns: u64) -> Option<IdleReason> {
        if self.is_loading() {
            return None;
        }
        // If `is_file_missing` is set, the engine has a model, but its file is unknown.
        if !self.is_file_missing && !self.has_text_model() {
            return Some(IdleReason::NoModel);
        }
        let idle_ns = now_ns.saturating_sub(self.last_activity_ns);
        (idle_ns > nanoseconds(CHECK_INTERVAL)).then_some(IdleReason::Idle)
    }

    /// Updates the state of every model after a check and reports the changes.
    fn update_load_states(&mut self, at_ns: u64) {
        let own_bytes = anonymous_bytes(self.process, &self.maps);
        for on_disk in 0..self.files.models.len() {
            let model = &self.files.models[on_disk];
            let known = self.models.get(&on_disk);
            let is_open = model.is_open_in(&self.files.loading_files);
            let check = Check {
                is_open,
                may_stay_open: !is_open && model.is_open_in(&self.files.open_files),
                is_mapped: model.is_mapped(&self.maps),
                fits_in_memory: own_bytes >= model.min_copied_bytes(),
                tensors_in_place: known.and_then(|reported| {
                    reported.graph_info.are_samples_in_place(model, &self.maps)
                }),
            };
            // The session has forgotten this model, and it is still unloaded, so don't report it
            // again.
            if known.is_none()
                && self.checked_files.is_some_and(|checked| on_disk < checked)
                && !(check.is_open || check.is_mapped)
            {
                continue;
            }
            self.model_id(on_disk, self.time(at_ns));
            let reported = self.models.get_mut(&on_disk);
            for load_state in reported.map_or(&[][..], |model| model.load.update(check, at_ns)) {
                self.report_load_state(on_disk, *load_state, at_ns);
            }
        }
        self.checked_files = Some(self.files.models.len());
    }

    fn report_load_state(&mut self, on_disk: usize, load_state: LoadState, at_ns: u64) {
        let at = self.time(at_ns);
        let Some(reported) = self.models.get_mut(&on_disk) else {
            return;
        };
        let model = reported.id;
        // There can be another change after this one. The session applies them one by one, so do the
        // same here.
        reported.load.set(load_state);
        reported.search = (load_state == LoadState::Loaded).then(|| PendingSearch {
            next_ns: at_ns.saturating_add(nanoseconds(WARM_UP_TIME)),
            failed: 0,
        });
        reported.found = None;
        if load_state == LoadState::Loaded {
            self.fast_until_ns = at_ns.saturating_add(nanoseconds(NEXT_LOAD_TIME));
            let next = &mut self.model_search.next;
            *next = (*next).max(Some(SearchTime::WhenIdle));
        } else {
            self.load_changes += 1;
            (reported.load_change, reported.load_changed_ns) = (self.load_changes, at_ns);
            self.drop_locations(on_disk);
        }
        self.report(match load_state {
            LoadState::Loading => Observation::ModelLoading { model, at },
            LoadState::Loaded => Observation::ModelLoaded { model, at },
            LoadState::Unloaded => Observation::ModelUnloaded { model, at },
        });
        // The session forgets the model that was unloaded first, so do the same here.
        let models = self.models.iter();
        let unloaded = models.filter(|(_, model)| model.load.state() == LoadState::Unloaded);
        let unloaded: BTreeMap<u64, usize> = unloaded
            .map(|(on_disk, model)| (model.load_change, *on_disk))
            .collect();
        if unloaded.len() > MAX_UNLOADED_MODELS
            && let Some((_, first)) = unloaded.first_key_value()
        {
            if let Some(dropped) = self.models.remove(first) {
                self.graphs.retain(|graph| graph.model != dropped.id);
            }
            if let Some(ram) = &mut self.ram {
                ram.forget_graphs(*first);
            }
        }
    }

    /// Drops the known tensor locations of a model that was unloaded or is being loaded again.
    fn drop_locations(&mut self, on_disk: usize) {
        if let Some(model) = self.models.get_mut(&on_disk) {
            model.graph_info = GraphInfo::default();
        }
        let originals = &mut self.weights.originals;
        originals.retain(|(model, _), _| *model != on_disk);
        let own = |_: &ContextKey, context: &mut ReportedContext| context.model_index == on_disk;
        for (dropped, _) in self.contexts.extract_if(own) {
            self.last_graphs
                .retain(|(_, context), _| *context != dropped);
        }
        if let Some(ram) = &mut self.ram {
            ram.drop_copies(on_disk);
        }
    }

    /// Called once a second. `lost_events` is the total number of lost page events, and
    /// `swap_bytes` is how much of the engine is swapped out.
    pub fn tick(&mut self, lost_events: u64, swap_bytes: u64, now_ns: u64) {
        let ram = self.ram.as_mut();
        let lost = ram.map_or(0, |ram| ram.tick(lost_events, swap_bytes, now_ns));
        self.count_lost_pages(lost, now_ns);
    }

    /// Reports the page events that were lost before shutdown, without querying the page cache
    /// again.
    pub fn report_lost_pages(&mut self, lost_events: u64, now_ns: u64) {
        let lost = self
            .ram
            .as_mut()
            .map_or(0, |ram| ram.new_losses(lost_events));
        self.count_lost_pages(lost, now_ns);
    }

    fn count_lost_pages(&mut self, count: u64, now_ns: u64) {
        if count > 0 && self.is_disk_available {
            let (source, at) = (Source::Disk, self.time(now_ns));
            self.report(Observation::Lost { source, count, at });
        }
    }

    /// Requests a check of the accessed bits if the loaded models have changed.
    fn update_access_checks(&mut self) {
        let Some(mut accesses) = self.accesses.take() else {
            return;
        };
        let loaded = self.loaded_models();
        let loaded = loaded.map(|(on_disk, model)| (model.id, &self.files.models[on_disk]));
        accesses.update(&loaded.collect::<Vec<_>>());
        self.accesses = Some(accesses);
    }

    fn handle_check_result(&mut self, result: CheckResult, now_ns: u64) {
        match result {
            CheckResult::Window(window) => {
                let (start, end) = (self.time(window.start_ns), self.time(window.end_ns));
                // A model can be unloaded before the next poll requests a check of the others.
                let loaded = self.loaded_models().map(|(_, model)| model.id);
                let loaded: Vec<ModelId> = loaded.collect();
                let accesses = self.accesses.iter();
                let windows = accesses.flat_map(|accesses| accesses.windows(&window, start, end));
                for window in windows.filter(|window| loaded.contains(&window.model)) {
                    (self.report)(Observation::Accessed(window));
                }
            }
            CheckResult::Failed(reason) => {
                self.accesses = None;
                self.report(Observation::SourceChanged {
                    source: Source::Accessed,
                    state: SourceState::Unavailable(reason),
                    at: self.time(now_ns),
                });
            }
        }
    }

    /// Closes the channels to the other threads, so that they can finish.
    pub fn close_channels(&mut self) {
        self.search_requests = None;
        self.model_search_requests = None;
        self.accesses = None;
        if let Some(ram) = &mut self.ram {
            ram.stop_queries();
        }
    }

    pub fn report(&mut self, observation: Observation) {
        (self.report)(observation);
    }

    pub fn time(&self, at_ns: u64) -> Time {
        Time(at_ns.saturating_sub(self.start_ns))
    }

    /// Handles a message from one of the other threads. `now_ns` is the current time.
    pub fn handle(&mut self, message: Message, now_ns: u64) {
        if matches!(message, Message::Began { .. } | Message::Ended { .. }) {
            self.last_activity_ns = now_ns;
        }
        match message {
            // Handled in `Engine::watch`, which attaches the probe.
            Message::ReturnAddress { .. } => {}
            Message::Weights { changes, at_ns } => {
                self.handle_weight_changes(changes, at_ns, now_ns)
            }
            Message::Began {
                call,
                at_ns,
                scheduler,
                context,
                graph,
            } => {
                if !self.has_misplaced_tensor {
                    self.begin_pass(call, at_ns, (scheduler, context), graph, now_ns);
                }
            }
            Message::Ended {
                call,
                duration_ns,
                experts,
                tokens,
            } => self.end_pass(call, duration_ns, &experts, tokens.as_deref()),
            Message::Lost {
                source,
                count,
                at_ns,
            } => {
                let (count, at) = (u64::from(count), self.time(at_ns));
                self.report(Observation::Lost { source, count, at });
            }
            Message::Interval {
                pages,
                calls,
                has_unknown_calls,
                other_bytes,
            } => self.report_interval(pages, &calls, has_unknown_calls, other_bytes),
            Message::RamResult(result) => {
                let ram = self.ram.as_mut();
                if let Some(reason) = ram.and_then(|ram| ram.handle_result(result, now_ns)) {
                    let (source, at) = (Source::Ram, self.time(now_ns));
                    let state = SourceState::Unavailable(reason);
                    self.report(Observation::SourceChanged { source, state, at });
                }
            }
            Message::SearchResult(result) => self.handle_search_result(result, now_ns),
            Message::ModelsFound(found) => self.handle_found_models(&found, now_ns),
            Message::CheckResult(result) => self.handle_check_result(result, now_ns),
            Message::IntervalsFlushed => {
                let differed = self
                    .ram
                    .as_mut()
                    .map_or(0, |ram| ram.compare_result(now_ns));
                self.count_lost_pages(differed, now_ns);
            }
        }
        self.report_ram(now_ns);
    }

    /// Reports what is in RAM for every model with unreported changes.
    fn report_ram(&mut self, now_ns: u64) {
        let Some(ram) = &mut self.ram else {
            return;
        };
        let at = Time(now_ns.saturating_sub(self.start_ns));
        for (on_disk, model) in &self.models {
            if let Some((pages, copies, tables)) = ram.take_snapshot(*on_disk) {
                (self.report)(Observation::Ram(RamSnapshot {
                    model: model.id,
                    at,
                    pages,
                    copies,
                    tables,
                }));
            }
        }
    }

    fn report_interval(
        &mut self,
        interval: PageInterval,
        calls: &[u64],
        has_unknown_calls: bool,
        other_bytes: u64,
    ) {
        let Some(ram) = &mut self.ram else {
            return;
        };
        let mut activity = ram.apply_interval(&interval);
        if !self.is_disk_available {
            ram.mark_changed(&activity);
            activity.clear();
        }
        // If a compute call ended the interval, its timestamp can be older than the end of the
        // previous interval. Keep the times in order.
        let at = Time(interval.ended_ns.saturating_sub(self.start_ns)).max(self.last_interval_end);
        self.last_interval_end = at;
        // Compute calls that aren't passes were never reported, so leave them out.
        let passes = || {
            calls
                .iter()
                .filter_map(|call| Some((*call, *self.passes.get(call)?)))
        };
        let known = || passes().filter_map(|(call, model)| Some((call, model?)));
        let ran: Vec<(u64, ModelId)> = known().take(MAX_PASSES).collect();
        let unknown = has_unknown_calls || passes().count() > ran.len();
        // The engine's I/O counter contains many reads from ZFS twice, so what remains without the
        // model isn't necessarily other data.
        // OpenZFS 2.4: module/os/linux/zfs/zfs_racct.c zfs_racct_read
        // KERNEL(7.0, 7.4): block/blk-core.c submit_bio
        let other_bytes = match self.files.models.iter().any(|model| model.is_on_zfs) {
            true => 0,
            false => other_bytes,
        };
        for (on_disk, activity) in activity.into_iter().enumerate() {
            // The interval ended before this model's files were traced, so having no events doesn't
            // mean that nothing was read.
            let files = &self.files.models[on_disk];
            let traced_since_ns = files.traced_since_ns;
            if traced_since_ns.is_none_or(|since_ns| interval.ended_ns < since_ns) {
                continue;
            }
            let Some(model) = self.models.get(&on_disk).map(|model| model.id) else {
                continue;
            };
            let may_be_less = unknown || activity.by_others || files.is_on_zfs;
            let uncertain = activity.has_reads() && may_be_less;
            (self.report)(Observation::Disk(DiskInterval {
                model,
                calls: ran.iter().map(|(call, _)| CallId(*call)).collect(),
                end: at,
                read: activity.read,
                evicted: activity.evicted,
                tables: activity.tables,
                direct: activity.direct,
                direct_tables: activity.direct_tables,
                reread_bytes: activity.reread_bytes,
                other_bytes,
                uncertain,
            }));
        }
        // Later intervals can't refer to passes older than these.
        if let Some(first) = calls.iter().min() {
            self.passes = self.passes.split_off(first);
        }
    }

    /// Handles what the reader has learned from a compute graph. `at_ns` is the start of the
    /// compute call.
    fn handle_weight_changes(&mut self, changes: WeightChanges, at_ns: u64, now_ns: u64) {
        if !changes.removed.is_empty() {
            let is_unloaded = |(_, model): &(&usize, &ReportedModel)| {
                let mut removed = changes.removed.iter();
                // If the model is already loading again, the unload was reported before.
                model.load.state() == LoadState::Loaded
                    && removed.any(|id| model.graph_info.weights.contains(id))
            };
            let unloaded = self.models.iter().filter(is_unloaded);
            let unloaded: Vec<usize> = unloaded.map(|(on_disk, _)| *on_disk).collect();
            for on_disk in unloaded {
                self.report_load_state(on_disk, LoadState::Unloaded, at_ns);
            }
            // The tensors are numbered from 0 again, including those of models that are still
            // loaded.
            self.weights.all.clear();
            self.last_graphs.clear();
            for model in self.models.values_mut() {
                model.graph_info = GraphInfo::default();
            }
        }
        if changes.added.is_empty() {
            return;
        }
        self.model_search.has_new_tensors = true;
        self.maps = self.process.mappings().unwrap_or_default();
        self.scan_files(now_ns);
        for weight in changes.added {
            let location = locate(&weight, &self.maps, &self.files);
            self.weights.all.push((weight, location));
        }
        // They can show that a buffer belongs to a different model than assumed so far.
        self.last_graphs.clear();
    }

    /// Starts page cache tracing for models that were found since the last call.
    fn trace_new_models(&mut self, now_ns: u64) {
        let (Some(ram), Some(tracer)) = (&mut self.ram, self.page_tracer) else {
            return;
        };
        let new = self.files.models.get_mut(ram.model_count()..);
        let Some(new) = new.filter(|new| !new.is_empty()) else {
            return;
        };
        let at = Time(now_ns.saturating_sub(self.start_ns));
        let since_ns = match tracer.add(new) {
            Ok(since_ns) => since_ns,
            Err(reason) => return self.disable_page_sources(reason, at),
        };
        for model in new {
            model.traced_since_ns = Some(since_ns);
            ram.add(&model.model);
        }
        ram.query_all_pages(true, since_ns);
        let state = disk_state(&self.files.models);
        let is_available = state == SourceState::Working;
        if mem::replace(&mut self.is_disk_available, is_available) != is_available {
            let source = Source::Disk;
            self.report(Observation::SourceChanged { source, state, at });
        }
    }

    fn begin_pass(
        &mut self,
        call: u64,
        at_ns: u64,
        (scheduler, context): (Address, Context),
        graph: Arc<Graph>,
        now_ns: u64,
    ) {
        // Shifting the KV cache also needs a compute call. It reads no weights, except for the RoPE
        // scaling factors that some models have. Those are also read by the next pass.
        // ENGINE(llama.cpp b13710): src/llama-kv-cache.cpp build_graph_shift
        if graph.reads.is_empty() {
            return;
        }
        let at = self.time(at_ns);
        let context = ContextKey {
            context,
            has_tokens: graph.tokens.is_some(),
        };
        let known = self
            .last_graphs
            .get(&(scheduler, context))
            .filter(|(last, _)| Arc::ptr_eq(last, &graph));
        let matched = match known {
            Some((_, matched)) => matched.clone(),
            None => {
                let is_speech_part = self.name_speech_part(&graph);
                if (is_speech_part || !context.has_tokens)
                    && let Some(reason) = self.encoder_error(&graph, is_speech_part)
                {
                    // A part of a draft model isn't needed to trace the passes.
                    if is_speech_part || self.has_encoder_tensor(&graph.reads) {
                        if reason == Reason::NoFile && self.request_model_search() {
                            self.model_search.skipped_passes += 1;
                        } else {
                            self.set_encoder_state(SourceState::Unavailable(reason), at);
                        }
                    }
                    return;
                }
                let matched = self.match_graph(context, &graph, at_ns, now_ns);
                let model = matched.as_ref().map(|matched| matched.model_index);
                if model.is_some_and(|on_disk| self.files.models[on_disk].model.is_encoder()) {
                    self.set_encoder_state(SourceState::Working, at);
                }
                if self.last_graphs.len() >= MAX_LAST_GRAPHS {
                    self.last_graphs.clear();
                }
                self.last_graphs
                    .insert((scheduler, context), (graph.clone(), matched.clone()));
                matched
            }
        };
        // The session rejects a pass that began before the previous one of its context. This only happens
        // if two threads use a context at the same time, because their events can be in the wrong order.
        // llama.cpp doesn't allow that.
        let is_next = |matched: &MatchedGraph| {
            let last = self.last_calls.get(&matched.context);
            last.is_none_or(|(last, start)| *last < call && *start <= at)
        };
        let Some(matched) = matched.filter(is_next) else {
            self.remember_pass(call, at_ns, None);
            self.report(Observation::Lost {
                source: Source::Tensors,
                count: 1,
                at,
            });
            return;
        };
        self.last_calls.insert(matched.context, (call, at));
        let on_disk = matched.model_index;
        self.remember_pass(call, at_ns, Some(on_disk));
        let tokens = graph.tokens.unwrap_or(0);
        let model = &self.files.models[on_disk].model;
        let outputs = match model.table().architecture.as_str() {
            // These draft models predict a token at the position of each input token. The graph
            // doesn't show it.
            // ENGINE(llama.cpp b13710): common/speculative.cpp
            // common_speculative_impl_draft_dflash::draft
            "dflash" => tokens,
            // Without this number, a pass with several tokens most likely processes a prompt.
            _ => graph.outputs.unwrap_or(1).min(tokens),
        };
        self.report(Observation::PassBegan(PassBegan {
            call: CallId(call),
            at,
            graph: matched.id,
            tokens,
            outputs,
        }));
        self.running.insert(call, RunningPass { matched, context });
        let Some(reported) = self.models.get_mut(&on_disk) else {
            return;
        };
        if at_ns < reported.load_changed_ns {
            // The model was unloaded or reloaded after this pass began, so the locations from its
            // graph are stale.
            self.drop_locations(on_disk);
        } else {
            // The session learns from the same pass that the model is loaded. A skipped pass must not
            // change the state, because the session doesn't see it.
            if reported.load.state() != LoadState::Loaded {
                // No check has seen that the model was loaded, so no search is scheduled yet.
                reported.search = Some(PendingSearch::default());
            }
            reported.load.set(LoadState::Loaded);
        }
    }

    /// Whether the graph belongs to a part of a speech model that the engine has loaded from the
    /// mmproj file like a text model. If that file is known, this gives the tensors their names from
    /// it. Otherwise they could be mistaken for those of the main model.
    fn name_speech_part(&mut self, graph: &Graph) -> bool {
        let reads = graph.reads.iter().map(|(id, _)| *id);
        let weights = reads.clone().filter_map(|id| self.weights.get(id));
        if !weights.clone().any(is_created_table) {
            return false;
        }
        if let Some(prefix) = self.prefix_in_mmproj(weights) {
            for id in reads {
                self.weights.add_prefix(id, &prefix);
            }
        }
        true
    }

    /// Returns the prefix that the names of these tensors have in an mmproj file.
    fn prefix_in_mmproj<'w>(
        &self,
        weights: impl Iterator<Item = &'w Weight> + Clone,
    ) -> Option<String> {
        let mut models = self.files.models.iter();
        models.find_map(|on_disk| find_prefix(weights.clone(), &on_disk.model))
    }

    /// Returns why a compute call can't be reported that has no input tokens or belongs to a part of a
    /// speech model. `None` if it's the encoder of a draft model, or if its tensors match an mmproj
    /// file. An error doesn't affect the passes of the text model, so they don't count as lost.
    fn encoder_error(&self, graph: &Graph, is_speech_part: bool) -> Option<Reason> {
        let Some((on_disk, reads)) = self.find_model(graph) else {
            return Some(Reason::NoFile);
        };
        let found = &self.files.models[on_disk];
        if is_speech_part && !found.model.is_encoder() {
            return Some(Reason::NoFile);
        }
        let bad_file = |error: &str| {
            let path = found.path.display();
            Some(Reason::BadFile(format!("{path}: {error}")))
        };
        // In Ollama's older format, the encoder for images is in the same file as the text model.
        if !found.model.is_encoder() && self.has_encoder_tensor(&reads) {
            return bad_file("most tensors of its encoder have other names in the engine");
        }
        if !self.other_versions(on_disk, &reads).is_empty() {
            return bad_file("its tensors differ from those in the engine");
        }
        let misplaced = self.find_misplaced(&reads, found)?;
        let reason = format!("wrong file offset of {misplaced}");
        Some(Reason::UnknownLayout(reason))
    }

    /// Whether an encoder for images or audio reads these tensors, judging by their names.
    fn has_encoder_tensor(&self, reads: &[(WeightId, Access)]) -> bool {
        let mut weights = reads.iter().filter_map(|(id, _)| self.weights.get(*id));
        weights.any(|weight| is_encoder_tensor(&weight.name))
    }

    /// Reports whether the passes of encoders for images and audio can be traced, if that has
    /// changed.
    fn set_encoder_state(&mut self, state: SourceState, at: Time) {
        if self.encoder_state != state {
            self.encoder_state = state.clone();
            let source = Source::Encoders;
            self.report(Observation::SourceChanged { source, state, at });
        }
    }

    /// Remembers the model of a pass for the intervals that will refer to it. Without page cache
    /// tracing there are no intervals, and the map would grow forever.
    fn remember_pass(&mut self, call: u64, at_ns: u64, on_disk: Option<usize>) {
        if self.ram.is_none() {
            return;
        }
        let is_unassigned = |on_disk: &usize| {
            let traced_since_ns = self.files.models[*on_disk].traced_since_ns;
            traced_since_ns.is_some_and(|since_ns| since_ns <= at_ns)
        };
        let reported = on_disk
            .filter(is_unassigned)
            .and_then(|on_disk| self.models.get(&on_disk));
        self.passes.insert(call, reported.map(|model| model.id));
        // Intervals only end once a file is traced. Without one, no pass would ever be removed.
        if self.passes.len() > 2 * MAX_PASSES {
            self.passes.pop_first();
        }
    }

    /// Returns the text of a pass's input tokens, or `None` if the tokens or the vocabulary are
    /// unknown.
    fn pass_text(&mut self, run: &RunningPass, tokens: Option<&[u32]>) -> Option<String> {
        let mut context = self.contexts.get_mut(&run.context);
        // Drop the incomplete sequence even if the tokens of this pass are unknown, because later
        // tokens don't continue it.
        let unfinished = context
            .as_mut()
            .map(|context| mem::take(&mut context.partial_utf8));
        let mut bytes = unfinished.unwrap_or_default();
        let vocabulary = self
            .files
            .models
            .get(run.matched.model_index)?
            .vocabulary
            .as_ref()?;
        for word in tokens? {
            bytes.extend(vocabulary.get(*word).unwrap_or("\u{fffd}".as_bytes()));
        }
        let (text, rest) = decode_utf8(&bytes);
        if let Some(context) = context {
            context.partial_utf8 = rest.to_vec();
        }
        Some(text)
    }

    fn end_pass(
        &mut self,
        call: u64,
        duration_ns: Option<u64>,
        experts: &[UsedExperts],
        tokens: Option<&[u32]>,
    ) {
        let Some(run) = self.running.remove(&call) else {
            return;
        };
        // Passes whose end was missed stay in the map. Clear it once it has more entries than
        // passes could really run in parallel.
        if self.running.len() > 64 {
            self.running.clear();
        }
        let mut merged = run.matched.no_experts.clone();
        for (experts, index) in experts.iter().zip(&run.matched.selections) {
            if let Some(merged_entry) = index.and_then(|index| merged.get_mut(index)) {
                merged_entry.experts.extend(&experts.experts);
                merged_entry.experts.sort_unstable();
                merged_entry.experts.dedup();
                merged_entry.incomplete = merged_entry
                    .incomplete
                    .take()
                    .or_else(|| experts.incomplete.clone());
                merged_entry.cached = merged_entry
                    .cached
                    .take()
                    .or_else(|| experts.cached.clone());
            }
        }
        let rows = run.matched.rows.clone();
        let call = CallId(call);
        let text = self.pass_text(&run, tokens);
        self.report(Observation::PassEnded(PassEnded {
            call,
            duration_ns,
            experts: merged,
            rows,
            text,
        }));
    }

    /// Matches the tensors of a compute graph to a model file, and reports the graph if it is new.
    /// Returns `None` if no model matches, or if a tensor isn't at the file offset where it should
    /// be.
    fn match_graph(
        &mut self,
        context: ContextKey,
        graph: &Graph,
        at_ns: u64,
        now_ns: u64,
    ) -> Option<MatchedGraph> {
        let at = self.time(at_ns);
        let is_same = |(on_disk, reads): &(usize, Vec<(WeightId, Access)>)| {
            self.other_versions(*on_disk, reads).is_empty()
        };
        let Some((on_disk, own_reads)) = self.find_model(graph).filter(is_same) else {
            self.reject_models(graph, at_ns);
            self.report_missing_file(None, at);
            self.request_model_search();
            return None;
        };
        if mem::take(&mut self.is_file_missing) {
            let (source, state) = (Source::Tensors, SourceState::Working);
            self.report(Observation::SourceChanged { source, state, at });
        }
        let model_id = self.model_id(on_disk, at);
        if let Some(name) = self.find_misplaced(&own_reads, &self.files.models[on_disk]) {
            self.has_misplaced_tensor = true;
            let reason = Reason::UnknownLayout(format!("wrong file offset of {name}"));
            let (source, state) = (Source::Tensors, SourceState::Unavailable(reason));
            self.report(Observation::SourceChanged { source, state, at });
            return None;
        }

        if let Some(name) = self.other_file(&own_reads, &self.files.models[on_disk]) {
            self.disable_page_sources(Reason::OtherFile(name), at);
        }
        // With `--moe-cache-cpu-share`, the same graph also contains the tensors in the cache.
        self.weights.remember_originals(&own_reads, on_disk);

        let found = &self.files.models[on_disk];
        let model = &found.model;
        let mut experts: Vec<ExpertSelection> = Vec::new();
        // The index of each expert set in `experts`.
        let mut sets: HashMap<SetId, usize> = HashMap::new();
        let mut selections = Vec::new();
        let mut has_unknown_experts = graph.has_unknown_experts;
        for product in &graph.selections {
            let tensors = tensors_in(self.weights.get(product.weight)?, model);
            has_unknown_experts |= tensors.is_empty();
            let tensor = tensors.first().map(|(tensor, _)| *tensor);
            let set = tensor.and_then(|t| Some((t, model.tensor(t)?.expert_set?)));
            // It's unknown how many different experts a token uses if they are grouped.
            let used_per_token = match product.is_grouped {
                true => 0,
                false => product.used_per_token,
            };
            // A crafted engine can have more experts than the file. The session would reject them.
            let set = set.filter(|(_, set)| {
                let in_file = model.expert_set(*set).map_or(0, |set| set.experts);
                product.experts.max(used_per_token) <= in_file
            });
            selections.push(set.map(|(tensor, set)| {
                *sets.entry(set).or_insert_with(|| {
                    experts.push(ExpertSelection {
                        tensor,
                        used_per_token,
                    });
                    experts.len() - 1
                })
            }));
        }
        let mut no_experts = vec![UsedExperts::default(); experts.len()];
        if has_unknown_experts {
            // The unknown tensors can contain the experts of any other set.
            for (set, all) in (0..).map(SetId).zip(model.expert_sets()) {
                let is_known = sets.contains_key(&set);
                if let Some(tensor) = all.tensors.first().filter(|_| !is_known) {
                    sets.insert(set, experts.len());
                    experts.push(ExpertSelection {
                        tensor: *tensor,
                        used_per_token: 0,
                    });
                    let reason = "expert tensors that are not in the model file".to_owned();
                    no_experts.push(UsedExperts {
                        incomplete: Some(Reason::UnknownLayout(reason)),
                        ..UsedExperts::default()
                    });
                }
            }
        }
        // A crafted graph can have so many reads that comparing each with all others takes seconds.
        let (mut reads, mut known_reads) = (Vec::new(), HashSet::new());
        let looked_up: HashMap<WeightId, u64> = graph.rows.iter().copied().collect();
        let mut rows: BTreeMap<TensorId, u64> = BTreeMap::new();
        let mut matched: HashSet<TensorId> = HashSet::new();
        for (id, access) in &own_reads {
            let (weight, location) = self.weights.original(*id, on_disk)?;
            // There are none for the few tensors that llama.cpp creates itself.
            for (tensor, weight) in tensors_in(weight, model) {
                let set = model.tensor(tensor).and_then(|tensor| tensor.expert_set);
                let access = match access {
                    // Which slice belongs to which expert is unknown, so report the whole tensor.
                    Access::Experts if !set.is_some_and(|set| sets.contains_key(&set)) => {
                        Access::Whole
                    }
                    access => *access,
                };
                if access == Access::Rows {
                    let sum = rows.entry(tensor).or_default();
                    *sum = sum.saturating_add(looked_up.get(id).copied().unwrap_or(0));
                }
                let location = self.location_of(&weight, *location, found);
                let read = Read {
                    tensor,
                    access,
                    location,
                };
                if known_reads.insert(read) {
                    reads.push(read);
                }
                if matches_file(&weight, model, tensor) {
                    matched.insert(tensor);
                }
            }
        }
        let mut lacks_originals = false;
        if has_unknown_experts {
            let locations = self.original_locations(on_disk);
            let known: HashSet<TensorId> = reads.iter().map(|read| read.tensor).collect();
            for tensor in model.expert_sets().iter().flat_map(|set| &set.tensors) {
                if !known.contains(tensor) {
                    let location = locations.get(tensor).copied();
                    lacks_originals |= location.is_none();
                    reads.push(Read {
                        tensor: *tensor,
                        access: Access::Experts,
                        location: location.unwrap_or(Location::Unknown),
                    });
                }
            }
        }
        // No engine reads a tensor both by row and by expert. The session would reject the graph.
        let is_table = |read: &Read| rows.contains_key(&read.tensor);
        if reads
            .iter()
            .any(|read| read.access == Access::Experts && is_table(read))
        {
            return None;
        }
        let mut new = ComputeGraph {
            graph: GraphId(0),
            model: model_id,
            context: self.context_id(context, on_disk, model_id, &reads),
            reads,
            selections: experts,
            matched: u32::try_from(matched.len()).unwrap_or(u32::MAX),
            cache_bytes: graph.cache_bytes,
            uses_expert_cache: graph.uses_expert_cache,
            ends_on_gpu: graph.ends_on_gpu,
            computes_logits: graph.computes_logits,
        };
        // If the same graph was reported before, reuse its number.
        let is_known = self.graphs.iter().any(|old| {
            new.graph = old.graph;
            new == *old
        });
        if !is_known {
            // The session would reject it. Only a crafted engine has this many different graphs.
            if !self.has_room_for_graph(on_disk) {
                return None;
            }
            new.graph = GraphId(self.next_graph);
            self.next_graph += 1;
            self.graphs.push(new.clone());
            (self.report)(Observation::Graph(new.clone()));
        }
        self.record_locations(on_disk, new.graph, &own_reads, lacks_originals, now_ns);
        Some(MatchedGraph {
            id: new.graph,
            context: new.context,
            model_index: on_disk,
            rows: rows
                .into_iter()
                .map(|(tensor, rows)| TableRows { tensor, rows })
                .collect(),
            selections,
            no_experts,
        })
    }

    /// Returns whether the session accepts another graph of this model.
    fn has_room_for_graph(&self, on_disk: usize) -> bool {
        let entries = |on_disk: usize| {
            let model = &self.files.models[on_disk].model;
            graph_entries(model.table().entries.len())
        };
        let known = self.models.iter().map(|(on_disk, reported)| {
            let graphs = self.graphs.iter();
            entries(*on_disk) * graphs.filter(|graph| graph.model == reported.id).count()
        });
        known.sum::<usize>() + entries(on_disk) <= MAX_GRAPH_ENTRIES
    }

    /// Returns the locations of the model's expert tensors in main memory, as far as earlier graphs
    /// or a memory search have shown them.
    fn original_locations(&self, on_disk: usize) -> HashMap<TensorId, Location> {
        let found = &self.files.models[on_disk];
        let originals = self.weights.originals.iter();
        let originals = originals.filter(|((model, _), _)| *model == on_disk);
        let tensors = originals.flat_map(|(_, (weight, location))| {
            let tensors = tensors_in(weight, &found.model).into_iter();
            tensors.map(|(tensor, weight)| (tensor, self.location_of(&weight, *location, found)))
        });
        tensors.collect()
    }

    /// Remembers where the tensors of a graph are. Does nothing if the graph has already been seen
    /// since the model was loaded.
    fn record_locations(
        &mut self,
        on_disk: usize,
        id: GraphId,
        reads: &[(WeightId, Access)],
        lacks_originals: bool,
        now_ns: u64,
    ) {
        let model = &self.files.models[on_disk];
        let Some(reported) = self.models.get_mut(&on_disk) else {
            return;
        };
        if !reported.graph_info.graphs.insert(id) {
            return;
        }
        reported.graph_info.lacks_originals |= lacks_originals;
        let resolve = |(id, access): &(WeightId, Access)| {
            let (weight, location) = self.weights.original(*id, on_disk)?;
            let (id, access, location) = (*id, *access, *location);
            let tensors = tensors_in(weight, &model.model).into_iter();
            Some(tensors.map(move |(tensor, weight)| (id, tensor, access, weight, location)))
        };
        for (id, _, _, weight, location) in reads.iter().filter_map(resolve).flatten() {
            let graph_info = &mut reported.graph_info;
            graph_info.weights.insert(id);
            graph_info.lacks_originals |= weight.memory == Some(Memory::ExpertCache);
            let is_in_file =
                |mapping| location == Location::File && model.file_at(mapping).is_some();
            if let Some((address, mapping)) = mapping_of(&weight, &self.maps)
                && (is_copy(location) || is_in_file(mapping))
            {
                let sample = graph_info.samples.entry(mapping.start);
                sample.or_insert((address, location));
            }
        }
        if let Some(ram) = &mut self.ram {
            let named = reads.iter().filter_map(resolve).flatten();
            let named = named.map(|(_, tensor, access, weight, location)| {
                let copy = weight.address().filter(|_| is_copy(location));
                let copy = copy.map(|address| (address, weight.size_bytes));
                (tensor, access, copy)
            });
            ram.handle_graph(on_disk, named, now_ns);
        }
    }

    /// Returns the number of a model, and reports the model if it is new.
    fn model_id(&mut self, on_disk: usize, at: Time) -> ModelId {
        if let Some(known) = self.models.get(&on_disk) {
            return known.id;
        }
        let model = ModelId(self.next_model);
        self.next_model += 1;
        let reported = ReportedModel {
            id: model,
            load: LoadTracker::new(self.checked_files.is_some()),
            load_changed_ns: 0,
            load_change: 0,
            graph_info: GraphInfo::default(),
            search: Some(PendingSearch::default()),
            found: None,
        };
        self.models.insert(on_disk, reported);
        let on_disk = &self.files.models[on_disk];
        let (table, read_ahead_bytes) = (on_disk.model.table().clone(), on_disk.read_ahead_bytes);
        self.report(Observation::ModelFound {
            model,
            at,
            table,
            read_ahead_bytes,
        });
        model
    }

    /// Returns the number of a context. `reads` are the tensors that one of its graphs reads.
    fn context_id(
        &mut self,
        key: ContextKey,
        on_disk: usize,
        model: ModelId,
        reads: &[Read],
    ) -> ContextId {
        // A new context for another model can reuse the address of a freed one.
        let known = self.contexts.get(&key);
        if let Some(known) = known.filter(|known| known.model_index == on_disk) {
            return known.id;
        }
        // Reloading a model creates a new context. It takes over the number of an earlier one that
        // read the same tensors and no longer exists, so that its passes continue.
        let used: HashSet<ContextId> = self.contexts.values().map(|context| context.id).collect();
        let is_it = |old: &&ComputeGraph| {
            old.model == model && old.reads == reads && !used.contains(&old.context)
        };
        let before = self.graphs.iter().find(is_it).map(|old| old.context);
        let id = before.unwrap_or_else(|| {
            self.next_context += 1;
            ContextId(self.next_context - 1)
        });
        let new = ReportedContext {
            id,
            model_index: on_disk,
            partial_utf8: Vec::new(),
        };
        self.contexts.insert(key, new);
        id
    }

    /// Returns the model that a compute graph belongs to, and the graph's reads without the tensors
    /// of other models. A draft model can use the embedding table and the output matrix of the main
    /// model, so the graph belongs to the model with the most tensors in it. What it reads from the
    /// other model isn't reported.
    /// ENGINE(llama.cpp b13710): `ctx_other` in src/models/gemma4-assistant.cpp, eagle3.cpp and
    /// dflash.cpp
    ///
    /// Several models can match equally well if their files aren't mapped. If a model file was
    /// replaced and loaded again, these are its old and its new version, so models that haven't been
    /// unloaded are preferred. A draft model can also consist of the first layers of the main model.
    /// Then the smaller model is the right one, because a graph of the main model also reads tensors
    /// that the draft model doesn't have.
    ///
    /// Tensors in the expert cache always belong to the model of the graph.
    fn find_model(&self, graph: &Graph) -> Option<(usize, Vec<(WeightId, Access)>)> {
        let buffer_of = |id| self.weights.get(id).and_then(buffer_of_model);
        let buffers = graph.reads.iter().filter_map(|(id, _)| buffer_of(*id));
        let owners = self.models_of_buffers(buffers);
        let owners_of = |id: WeightId| buffer_of(id).map_or(&[][..], |buffer| &owners[&buffer]);
        let mut own_reads = vec![0_usize; self.files.models.len()];
        for model in graph.reads.iter().flat_map(|(id, _)| owners_of(*id)) {
            own_reads[*model] += 1;
        }
        let match_quality = |index: usize| {
            let reported = self.models.get(&index);
            let is_present = reported.is_none_or(|model| model.load.state() != LoadState::Unloaded);
            let tensors = self.files.models[index].model.tensors().count();
            // Two files can have the same tensors, for example after an update. The engine uses the
            // one that it loaded last.
            let load_change = reported.map_or(0, |model| model.load_change);
            (own_reads[index], is_present, Reverse(tensors), load_change)
        };
        let scores: Vec<_> = (0..self.files.models.len()).map(match_quality).collect();
        let best_match = scores.iter().max().filter(|(own, ..)| *own > 0)?;
        // On a tie, take the model that was found first.
        let model = scores.iter().position(|score| score == best_match)?;
        // A buffer without a model can contain tensors that the engine has converted while loading,
        // or the expert cache.
        let is_own = |(id, _): &&(WeightId, Access)| {
            let owners = owners_of(*id);
            owners.is_empty() || owners.contains(&model)
        };
        Some((model, graph.reads.iter().filter(is_own).copied().collect()))
    }

    /// Returns the models that the weights in each of these buffers can belong to: those with the
    /// most tensors mapped from their files, then those with the most matches by name, type and size.
    /// A draft model can have the same tensor names as the main model. There is more than one if the
    /// known weights match several models equally well.
    fn models_of_buffers(
        &self,
        buffers: impl Iterator<Item = Address>,
    ) -> HashMap<Address, Vec<usize>> {
        let mut weights: HashMap<Address, Vec<&Weight>> =
            buffers.map(|buffer| (buffer, Vec::new())).collect();
        for (weight, _) in &self.weights.all {
            let buffer = buffer_of_model(weight);
            if let Some(weights) = buffer.and_then(|buffer| weights.get_mut(&buffer)) {
                weights.push(weight);
            }
        }
        let models_of = |weights: Vec<&Weight>| {
            let models = self.files.models.iter();
            let scores: Vec<_> = models
                .map(|on_disk| self.match_counts(weights.iter().copied(), on_disk))
                .collect();
            let best_match = scores.iter().max().filter(|counts| **counts != (0, 0));
            let is_best = |index: &usize| Some(&scores[*index]) == best_match;
            (0..scores.len()).filter(is_best).collect()
        };
        let weights = weights.into_iter();
        weights
            .map(|(buffer, weights)| (buffer, models_of(weights)))
            .collect()
    }

    /// Returns how many of the tensors are mapped from the model's files, and how many match a
    /// tensor of the model by name, type and size.
    fn match_counts<'w>(
        &self,
        weights: impl Iterator<Item = &'w Weight>,
        on_disk: &ModelOnDisk,
    ) -> (usize, usize) {
        let model = &on_disk.model;
        weights.fold((0, 0), |(found, equal), weight| {
            let mapping = mapping_of(weight, &self.maps);
            let is_inside = mapping.is_some_and(|(_, mapping)| on_disk.file_at(mapping).is_some());
            let tensors = tensors_in(weight, model).into_iter();
            let same = tensors.filter(|(tensor, weight)| matches_file(weight, model, *tensor));
            (found + usize::from(is_inside), equal + same.count())
        })
    }

    /// Returns `location`, or `Unknown` if the tensor is mapped from another model's file.
    fn location_of(&self, weight: &Weight, location: Location, model: &ModelOnDisk) -> Location {
        match mapping_of(weight, &self.maps) {
            Some((_, mapping))
                if location == Location::File && model.file_at(mapping).is_none() =>
            {
                Location::Unknown
            }
            _ => location,
        }
    }

    /// Reports a model as unloaded if the file at its path isn't the one that the engine has loaded:
    /// this graph, which matches no file, reads other versions of its tensors, and a memory search has
    /// found none of them as they are in the file. The graph alone doesn't show this, because it can
    /// belong to a second model whose file is unknown, such as a draft model.
    fn reject_models(&mut self, graph: &Graph, at_ns: u64) {
        let is_replaced = |(on_disk, reported): &(usize, &ReportedModel)| {
            let model = &self.files.models[*on_disk].model;
            let mut others = self.other_versions(*on_disk, &graph.reads);
            // The engine doesn't load these by default.
            others.retain(|tensor| model.tensor(*tensor).is_some_and(|tensor| !tensor.skipped));
            let is_missing =
                |found: &HashSet<TensorId>| others.iter().all(|one| !found.contains(one));
            let is_unused = reported.graph_info.graphs.is_empty();
            is_unused && !others.is_empty() && reported.found.as_ref().is_some_and(is_missing)
        };
        let replaced = self.loaded_models().filter(is_replaced);
        let replaced: Vec<usize> = replaced.map(|(on_disk, _)| on_disk).collect();
        for on_disk in replaced {
            self.report_load_state(on_disk, LoadState::Unloaded, at_ns);
            let path = self.files.models[on_disk].path.display();
            let error = format!("{path}: its tensors differ from those in the engine");
            self.report_missing_file(Some(error), self.time(at_ns));
        }
    }

    /// Returns the tensors that have another type or size in the engine than in the model's file. Only
    /// checks a file that the engine has neither mapped nor open. It was found by its path, and can
    /// have been replaced after the engine has copied the model.
    fn other_versions(&self, on_disk: usize, reads: &[(WeightId, Access)]) -> Vec<TensorId> {
        let on_disk = &self.files.models[on_disk];
        if on_disk.is_mapped(&self.maps) || on_disk.is_open_in(&self.files.open_files) {
            return Vec::new();
        }
        let weights = reads.iter().filter_map(|(id, _)| self.weights.get(*id));
        // The expert cache only contains some of the experts, so its tensors are smaller.
        let originals = weights.filter(|weight| weight.memory != Some(Memory::ExpertCache));
        let tensors = originals.flat_map(|weight| tensors_in(weight, &on_disk.model));
        let others =
            tensors.filter(|(tensor, weight)| differs_from_file(weight, &on_disk.model, *tensor));
        others.map(|(tensor, _)| tensor).collect()
    }

    /// Reports that the file of the model in use is unknown, or why it can't be used. Does nothing if
    /// another model is loaded, because the passes are counted as lost in any case.
    fn report_missing_file(&mut self, error: Option<String>, at: Time) {
        let mut models = self.models.values();
        let has_loaded_model = models.any(|model| model.load.state() == LoadState::Loaded);
        if self.is_file_missing || has_loaded_model {
            return;
        }
        self.is_file_missing = true;
        let error = error.or_else(|| self.files.error());
        let state = SourceState::Unavailable(error.map_or(Reason::NoFile, Reason::BadFile));
        let source = Source::Tensors;
        self.report(Observation::SourceChanged { source, state, at });
    }

    /// Returns the name of a mapped file that contains tensors of this model but isn't one of the
    /// model's files.
    fn other_file(&self, reads: &[(WeightId, Access)], on_disk: &ModelOnDisk) -> Option<String> {
        self.ram.as_ref()?;
        let mut checked: HashSet<Address> = HashSet::new();
        reads.iter().find_map(|(id, _)| {
            let weight = self.weights.get(*id)?;
            let (_, mapping) = mapping_of(weight, &self.maps)?;
            on_disk.model.find(&weight.name)?;
            if mapping.is_memory()
                || on_disk.file_at(mapping).is_some()
                || !checked.insert(mapping.start)
            {
                return None;
            }
            self.files.name_at(mapping)
        })
    }

    /// Turns off the RAM and disk sources. They would be wrong, because the engine reads pages that
    /// aren't traced.
    fn disable_page_sources(&mut self, reason: Reason, at: Time) {
        let had_ram_source = self.ram.take().is_some();
        let had_disk_source = mem::take(&mut self.is_disk_available);
        self.passes.clear();
        let state = SourceState::Unavailable(reason);
        for (source, was_available) in [
            (Source::Ram, had_ram_source),
            (Source::Disk, had_disk_source),
        ] {
            if was_available {
                let state = state.clone();
                self.report(Observation::SourceChanged { source, state, at });
            }
        }
    }

    /// Returns the name of the first tensor that is mapped from a model file at the wrong offset.
    fn find_misplaced(
        &self,
        reads: &[(WeightId, Access)],
        on_disk: &ModelOnDisk,
    ) -> Option<String> {
        let mut weights = reads.iter().filter_map(|(id, _)| self.weights.get(*id));
        let wrong = weights.find(|weight| self.is_misplaced(weight, on_disk));
        wrong.map(|weight| weight.name.clone())
    }

    /// Whether the data is in one of the model's files, but not at the offset given there.
    fn is_misplaced(&self, weight: &Weight, on_disk: &ModelOnDisk) -> bool {
        let Some((address, mapping)) = mapping_of(weight, &self.maps) else {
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
                && t.range.start == mapping.file_offset(address)
        })
    }
}

fn nanoseconds(time: Duration) -> u64 {
    u64::try_from(time.as_nanos()).unwrap_or(u64::MAX)
}

/// Decodes UTF-8 and replaces invalid bytes. An incomplete sequence at the end is returned
/// separately.
fn decode_utf8(bytes: &[u8]) -> (String, &[u8]) {
    let (mut text, mut rest) = (String::new(), bytes);
    while let Err(error) = str::from_utf8(rest) {
        let (valid, invalid) = rest.split_at(error.valid_up_to());
        text.push_str(str::from_utf8(valid).unwrap_or_default());
        let Some(wrong) = error.error_len() else {
            return (text, invalid);
        };
        text.push(char::REPLACEMENT_CHARACTER);
        rest = &invalid[wrong..];
    }
    text.push_str(str::from_utf8(rest).unwrap_or_default());
    (text, &[])
}

/// Whether this is a copy in anonymous memory.
fn is_copy(location: Location) -> bool {
    matches!(location, Location::Repacked | Location::Copied)
}

/// Returns the address of the tensor's data and the mapping that contains it. Returns `None` if the
/// address is unknown or not mapped.
fn mapping_of<'a>(weight: &Weight, maps: &'a Mappings) -> Option<(Address, &'a Mapping)> {
    let address = weight.address()?;
    Some((address, maps.at(address)?))
}

/// Returns the buffer that contains this weight and others of the same model. `None` for a tensor in
/// the expert cache, whose buffer belongs to a context. After the engine has freed the context,
/// another model can have a buffer at the same address.
fn buffer_of_model(weight: &Weight) -> Option<Address> {
    (weight.memory != Some(Memory::ExpertCache)).then_some(weight.buffer)
}

/// Determines a tensor's location from its buffer and the mapping at its address. The names of
/// llama.cpp's buffers can't be relied on for this.
fn locate(weight: &Weight, maps: &Mappings, files: &Files) -> Location {
    let mapping = mapping_of(weight, maps).map(|(_, mapping)| mapping);
    let is_in_ram = |mapping: &Mapping| match weight.memory {
        // An integrated GPU can use anonymous memory of the engine. Otherwise, the driver maps the
        // memory of the GPU, or only reserves the address range, which isn't writable then.
        Some(Memory::GpuAddress) => mapping.writable && !mapping.is_from_gpu_driver(),
        _ => true,
    };
    match (mapping, weight.memory) {
        (Some(mapping), _) if files.model_at(mapping).is_some() => Location::File,
        (Some(mapping), _) if mapping.is_memory() && is_in_ram(mapping) => {
            match weight.is_repacked {
                true => Location::Repacked,
                false => Location::Copied,
            }
        }
        (_, Some(Memory::GpuAddress | Memory::GpuOffset)) => Location::Gpu,
        _ => Location::Unknown,
    }
}

#[cfg(test)]
mod tests {
    use std::{
        cell::{Cell, RefCell},
        fs::{self, File},
        iter,
        os::unix::fs::MetadataExt,
        path::{Path, PathBuf},
        slice,
        sync::{
            atomic::{AtomicUsize, Ordering},
            mpsc::channel,
        },
    };

    use tt_fixtures::{GeneratedModel, GeneratedTensor, Mapper};
    use tt_model::{Model, PageSize, Piece, TensorTable};
    use tt_probe::{FileEvents, PageWord, Scheduler};
    use tt_session::{PassNumber, Session, TableTraffic, Usage};

    use super::*;
    use crate::{
        accessed::{CheckedWindow, PageAccess},
        files::tests::{Directory, Shell, cpu_time},
        graph::{CacheUse, Selection},
        page_cache::QueriedPages,
        query::{RamQuery, RamResult},
        system::FileMapping,
    };

    /// Stands in for the page cache probes.
    struct TestTracer {
        /// Result of adding models.
        added: Result<u64, Reason>,
        /// Names of the removed models.
        removed: RefCell<Vec<String>>,
    }

    impl TestTracer {
        fn since(start_ns: u64) -> TestTracer {
            TestTracer {
                added: Ok(start_ns),
                removed: RefCell::default(),
            }
        }
    }

    impl PageTracer for TestTracer {
        fn add(&self, models: &mut [ModelOnDisk]) -> Result<u64, Reason> {
            for model in models {
                model.read_ahead_bytes = Some(8192);
            }
            self.added.clone()
        }

        fn remove(&self, model: &ModelOnDisk) {
            // The mappings are still needed to find the files.
            assert_eq!(model.mappings(4096).count(), model.model.files().len());
            self.removed
                .borrow_mut()
                .push(model.model.name().to_owned());
        }
    }

    /// While another model is loaded, passes with an unknown model are only counted as lost.
    #[test]
    fn missing_model_file_is_reported_until_it_is_found() {
        let dir = Directory::new("no-file");
        let path = dir.0.join("model.gguf");
        sparse_model(&path, 4096);
        let mut shell = Shell::new(&[]);
        let weight = |name: &str, buffer| Weight {
            name: name.to_owned(),
            ty: 0,
            size_bytes: 4096,
            data: Address(0),
            memory: None,
            is_repacked: false,
            rows: 1,
            experts: 1,
            buffer: Address(buffer),
        };
        let weights = || vec![weight("output.weight", 1), weight("b.weight", 2)];
        let files = Files::new(shell.process(), &[]).unwrap();
        let mut observations = Vec::new();
        let mut reporter = Reporter::new(shell.process(), files, 1000, |observation| {
            observations.push(observation)
        });
        let (known, unknown) = (graph_reading(&[0]), graph_reading(&[1]));
        reporter.handle(weights_message(weights()), 1000);
        reporter.handle(begin_message(1, 1, &known), 1000);
        reporter.handle(begin_message(2, 1, &known), 1000);
        shell.open(&[&path]);
        reporter.poll(|| 1003);
        reporter.handle(begin_message(4, 1, &known), 1000);
        reporter.handle(begin_message(5, 2, &unknown), 1000);
        reporter.handle(unload_message(&[0], weights(), 6), 1000);
        reporter.handle(begin_message(7, 2, &unknown), 1000);
        drop(reporter);
        let state = |observation: &Observation| match observation {
            Observation::SourceChanged { state, at, .. } => Some((at.0, state.clone())),
            _ => None,
        };
        let states: Vec<_> = observations.iter().filter_map(state).collect();
        let unavailable = || SourceState::Unavailable(Reason::NoFile);
        let expected = [
            (1, unavailable()),
            (4, SourceState::Working),
            (7, unavailable()),
        ];
        assert_eq!(states, expected);
        let lost = |observation: &Observation| match observation {
            Observation::Lost { at, .. } => Some(at.0),
            _ => None,
        };
        let lost: Vec<u64> = observations.iter().filter_map(lost).collect();
        assert_eq!(lost, [1, 2, 5, 7]);
    }

    /// llama.cpp reuses its graph for all tokens of an answer.
    #[test]
    fn reused_graph_is_matched_again_when_its_file_is_found() {
        let dir = Directory::new("reused");
        let path = dir.0.join("model.gguf");
        sparse_model(&path, 4096);
        let mut shell = Shell::new(&[]);
        let weight = Weight {
            name: "output.weight".to_owned(),
            ty: 0,
            size_bytes: 4096,
            data: Address(0),
            memory: None,
            is_repacked: false,
            rows: 1,
            experts: 1,
            buffer: Address::NONE,
        };
        let files = Files::new(shell.process(), &[]).unwrap();
        let mut observations = Vec::new();
        let mut reporter = Reporter::new(shell.process(), files, 1000, |observation| {
            observations.push(observation)
        });
        let graph = Arc::new(graph_reading(&[0]));
        let begin = |call| Message::Began {
            call,
            at_ns: 1000 + call,
            scheduler: Address(1),
            context: context(1),
            graph: graph.clone(),
        };
        reporter.handle(weights_message(vec![weight]), 1000);
        reporter.handle(begin(1), 1001);
        shell.open(&[&path]);
        reporter.poll(|| 1002);
        reporter.handle(begin(3), 1003);
        drop(reporter);
        let word = |observation: &Observation| match observation {
            Observation::Lost { .. } => Some("lost"),
            Observation::ModelFound { .. } => Some("found"),
            Observation::PassBegan(_) => Some("pass"),
            _ => None,
        };
        let words: Vec<&str> = observations.iter().filter_map(word).collect();
        assert_eq!(words, ["lost", "found", "pass"]);
    }

    #[test]
    fn new_file_beside_a_copied_model_is_not_loaded() {
        let dir = Directory::new("beside");
        let path = dir.0.join("model.gguf");
        // So small that it fits into the memory of the shell.
        sparse_model(&path, 64);
        let shell = Shell::new(&["-m", path.to_str().unwrap()]);
        let files = Files::new(shell.process(), &[]).unwrap();
        let mut observations = Vec::new();
        let mut reporter = Reporter::new(shell.process(), files, 0, |observation| {
            observations.push(observation)
        });
        reporter.poll(|| 0);
        let newer = dir.0.join("newer.gguf");
        sparse_model(&newer, 96);
        fs::rename(&newer, &path).unwrap();
        for second in 1..4 {
            reporter.poll(|| second * 1_000_000_000);
        }
        let states = reporter.models.values().map(|model| model.load.state());
        assert_eq!(
            states.collect::<Vec<_>>(),
            [LoadState::Loaded, LoadState::Unloaded]
        );
    }

    /// What happens in an engine that has copied its model.
    enum CopyStep {
        /// A pass reads these tensors.
        Pass([usize; 2]),
        /// The memory search ends.
        Search { is_complete: bool },
    }

    /// The path on the engine's command line leads to a file with two F32 tensors of 64 bytes, and the
    /// engine has `tensors`, two in each buffer. Returns the number of reported passes, the state of
    /// the model, the changes of the sources without the path, and the number of memory searches.
    fn run_with_copied_model(
        tensors: &[(&str, u32, u64)],
        steps: &[CopyStep],
    ) -> (usize, LoadState, Vec<String>, usize) {
        static NUMBER: AtomicUsize = AtomicUsize::new(0);
        let number = NUMBER.fetch_add(1, Ordering::Relaxed);
        let dir = Directory::new(&format!("compared-{number}"));
        // So small that it fits into the memory of the shell.
        let path = dir.0.join("model.gguf");
        sparse_model_with(&path, &[("token_embd.weight", 64), ("output.weight", 64)]);
        let shell = Shell::new(&["-m", path.to_str().unwrap()]);
        let weight = |(index, (name, ty, size_bytes)): (usize, &(&str, u32, u64))| Weight {
            name: (*name).to_owned(),
            ty: *ty,
            size_bytes: *size_bytes,
            buffer: Address(index as u64 / 2 + 1),
            ..in_the_heap(shell.process())
        };
        let weights: Vec<Weight> = tensors.iter().enumerate().map(weight).collect();

        let files = Files::new(shell.process(), &[]).unwrap();
        let (search, requests) = channel();
        let mut observations = Vec::new();
        let report = |observation| observations.push(observation);
        let mut reporter = Reporter::new(shell.process(), files, 0, report).with_search(search);
        reporter.poll(|| 0);
        reporter.handle(weights_message(weights.clone()), 0);
        let mut searches = Vec::new();
        for (step, second) in steps.iter().zip(1..) {
            let now_ns = second * 1_000_000_000;
            searches.extend(requests.try_iter());
            reporter.handle(
                match step {
                    CopyStep::Pass(reads) => begin_message(second, 1, &graph_reading(reads)),
                    CopyStep::Search { is_complete } => {
                        let request: &SearchRequest = searches.last().unwrap();
                        let is_wanted = |weight: &&Weight| {
                            let key = TensorKey {
                                name: weight.name.clone(),
                                ty: weight.ty,
                                size_bytes: weight.size_bytes,
                            };
                            request.required.contains(&key)
                        };
                        let buffers = weights.chunks(2);
                        let found = buffers.map(|weights| weights.iter().filter(is_wanted));
                        Message::SearchResult(SearchResult {
                            buffers: found.map(|weights| weights.cloned().collect()).collect(),
                            is_complete: *is_complete,
                        })
                    }
                },
                now_ns,
            );
            reporter.poll(|| now_ns);
        }
        searches.extend(requests.try_iter());
        let state = reporter.models[&0].load.state();
        drop(reporter);
        let passes = reported_passes(&observations).len();
        let path = path.to_str().unwrap();
        let changes = source_changes(&observations).into_iter();
        let changes = changes.map(|change| format!("{change:?}").replace(path, "PATH"));
        (passes, state, changes.collect(), searches.len())
    }

    const TABLE: (&str, u32, u64) = ("token_embd.weight", 0, 64);
    const OUTPUT: (&str, u32, u64) = ("output.weight", 0, 64);

    /// If the file at the path has other tensors than the engine, it was replaced after the engine has
    /// copied it, and says nothing about the engine.
    #[test]
    fn copied_model_is_compared_with_the_file_at_its_path() {
        use CopyStep::{Pass, Search};
        const PASS: CopyStep = Pass([0, 1]);
        let result = |tensors: [(&str, u32, u64); 2], steps: &[CopyStep]| {
            let (passes, state, changes, _) = run_with_copied_model(&tensors, steps);
            (passes, state, changes)
        };
        let same = [
            [TABLE, OUTPUT],
            // ik_llama.cpp converts some tensors to this type, and Ollama can shorten the embedding
            // table.
            [TABLE, (OUTPUT.0, 168, 96)],
            [(TABLE.0, 0, 32), OUTPUT],
        ];
        for tensors in same {
            let (loaded, steps) = ((2, LoadState::Loaded, vec![]), [PASS, PASS]);
            assert_eq!(result(tensors, &steps), loaded, "{tensors:?}");
        }
        let other = [
            [TABLE, (OUTPUT.0, 8, 64)],
            [TABLE, (OUTPUT.0, 0, 32)],
            [(TABLE.0, 0, 96), OUTPUT],
            // Another model
            [(TABLE.0, 0, 96), (OUTPUT.0, 0, 96)],
        ];
        for tensors in other {
            // The tensors could belong to a second model until the memory search has finished.
            let (is_complete, unknown) = (true, (0, LoadState::Loaded, vec![]));
            assert_eq!(result(tensors, &[PASS, PASS]), unknown, "{tensors:?}");
            let limited = [PASS, Search { is_complete: false }, PASS];
            assert_eq!(result(tensors, &limited), unknown, "{tensors:?}");

            let reason = "PATH: its tensors differ from those in the engine";
            let change = format!("(Tensors, Unavailable(BadFile({reason:?})))");
            let replaced = (0, LoadState::Unloaded, vec![change]);
            for steps in [
                [PASS, Search { is_complete }],
                [Search { is_complete }, PASS],
            ] {
                assert_eq!(result(tensors, &steps), replaced, "{tensors:?}");
            }
        }
    }

    /// The path of a draft model can be unknown, for example if the engine has downloaded it.
    #[test]
    fn model_stays_loaded_if_a_model_without_a_file_runs_first() {
        use CopyStep::{Pass, Search};
        const MAIN: CopyStep = Pass([0, 1]);
        const DRAFT: CopyStep = Pass([2, 3]);
        const SEARCH: CopyStep = Search { is_complete: true };
        let drafts = [
            [(TABLE.0, 0, 96), (OUTPUT.0, 0, 96)],
            // One of its tensors is the same as in the main model.
            [TABLE, (OUTPUT.0, 8, 64)],
        ];
        for draft in drafts {
            let tensors = [&[TABLE, OUTPUT][..], &draft].concat();
            let orders = [
                [DRAFT, DRAFT, SEARCH, DRAFT, DRAFT, DRAFT],
                [SEARCH, DRAFT, DRAFT, DRAFT, DRAFT, DRAFT],
            ];
            for steps in orders {
                let expected = (0, LoadState::Loaded, vec![], 1);
                assert_eq!(run_with_copied_model(&tensors, &steps), expected);
            }
            let (passes, ..) = run_with_copied_model(&tensors, &[DRAFT, SEARCH, MAIN, DRAFT, MAIN]);
            assert_eq!(passes, 2);
        }

        // The search doesn't find a tensor that the engine has converted, but the pass has used it.
        let converted = [TABLE, (OUTPUT.0, 168, 96), TABLE, (OUTPUT.0, 8, 64)];
        let (passes, state, ..) = run_with_copied_model(&converted, &[SEARCH, MAIN, DRAFT]);
        assert_eq!((passes, state), (1, LoadState::Loaded));
    }

    /// The engine has a copy of the model, so it can still use that.
    #[test]
    fn pages_of_an_overwritten_file_are_forgotten() {
        let dir = Directory::new("forgotten");
        let path = dir.0.join("model.gguf");
        sparse_model(&path, 8 * 4096);
        let shell = Shell::new(&["-m", path.to_str().unwrap()]);
        let (queries, query_receiver) = channel();
        let ram = RamTracker::new(PageSize::new(4096).unwrap(), queries);
        let mut files = Files::new(shell.process(), &[]).unwrap();
        files.scan(&shell.process().mappings().unwrap());
        let (observations, tracer) = (RefCell::new(Vec::new()), TestTracer::since(3000));
        let report = |observation| observations.borrow_mut().push(observation);
        let reporter = Reporter::new(shell.process(), files, 1000, report);
        let mut reporter = reporter.with_ram(ram, &tracer);
        reporter.start(start(&[Source::Tensors, Source::Ram, Source::Disk]), 1000);
        // All pages are in RAM. Returns the blocks of the query.
        let answer = |reporter: &mut Reporter<'_, _>| {
            let Ok(RamQuery::Pages { blocks, .. }) = query_receiver.try_recv() else {
                panic!("expected a query about pages");
            };
            let all = QueriedPages {
                resident: u64::MAX,
                present: u64::MAX,
                uptodate: u64::MAX,
                folio_starts: u64::MAX,
            };
            let pages = blocks.iter().map(|at| (*at, [all; 64])).collect();
            reporter.handle(Message::RamResult(RamResult::Pages(pages)), 3000);
            reporter.handle(Message::IntervalsFlushed, 3000);
            blocks
        };
        assert_eq!(answer(&mut reporter), [(0, 0)]);
        reporter.poll(|| 4000);
        assert!(tracer.removed.borrow().is_empty());

        sparse_model(&path, 16 * 4096);
        reporter.poll(|| 2_000_000_000);
        assert_eq!(tracer.removed.borrow().len(), 1);
        // Only the pages of the new file are queried from now on.
        assert_eq!(answer(&mut reporter), [(1, 0)]);
        drop(reporter);
        let bytes_in_ram = |observation: &Observation| match observation {
            Observation::Ram(ram) => {
                let tables = ram.tables.iter().map(|table| table.bytes);
                let pages = ram.pages.iter().map(|run| run.pages.end - run.pages.start);
                Some((ram.model.0, pages.sum::<u64>() * 4096 + tables.sum::<u64>()))
            }
            _ => None,
        };
        let observations = observations.into_inner();
        let in_ram: Vec<(u32, u64)> = observations.iter().filter_map(bytes_in_ram).collect();
        // The header shares its page with the start of the tensor.
        assert_eq!(in_ram, [(1, 9 * 4096), (1, 0), (2, 17 * 4096)]);
    }

    /// No interval ends in this case, because no file is traced.
    #[test]
    fn number_of_remembered_passes_is_limited_if_no_file_is_found() {
        let shell = Shell::new(&[]);
        let files = Files::new(shell.process(), &[]).unwrap();
        let (queries, _query_receiver) = channel();
        let ram = RamTracker::new(PageSize::new(4096).unwrap(), queries);
        let tracer = TestTracer::since(2000);
        let reporter = Reporter::new(shell.process(), files, 1000, |_| {});
        let mut reporter = reporter.with_ram(ram, &tracer);
        let weight = Weight {
            name: "output.weight".to_owned(),
            ty: 0,
            size_bytes: 4096,
            data: Address(0),
            memory: None,
            is_repacked: false,
            rows: 1,
            experts: 1,
            buffer: Address::NONE,
        };
        reporter.handle(weights_message(vec![weight]), 2000);
        for call in 1..=5000 {
            reporter.handle(begin_message(call, 1, &graph_reading(&[0])), 2000 + call);
        }
        let calls: Vec<u64> = reporter.passes.keys().copied().collect();
        // The oldest ones are dropped.
        assert_eq!(calls, Vec::from_iter(3001..=5000));
    }

    #[test]
    fn unreadable_model_file_is_reported_with_its_error() {
        let dir = Directory::new("bad-file");
        let path = dir.0.join("cut-off.gguf");
        fs::write(&path, b"GGUF").unwrap();
        let mut shell = Shell::new(&[]);
        shell.open(&[&path]);
        let mut files = Files::new(shell.process(), &[]).unwrap();
        files.scan(&shell.process().mappings().unwrap());
        let model = TestModel::new("dense", "bad-file");
        let weight = model.weight("blk.0.attn_q.weight");
        let mut observations = Vec::new();
        let mut reporter = Reporter::new(shell.process(), files, 1000, |observation| {
            observations.push(observation)
        });
        assert_eq!(reporter.idle_reason(1000), Some(IdleReason::NoModel));
        for message in [
            weights_message(vec![weight]),
            begin_message(1, 1, &graph_reading(&[0])),
        ] {
            reporter.handle(message, 1_500_000_000);
        }
        // The engine counts as idle once it hasn't computed anything for a second.
        assert_eq!(reporter.idle_reason(2_000_000_000), None);
        assert_eq!(reporter.idle_reason(3_000_000_000), Some(IdleReason::Idle));
        drop(reporter);
        let [(Source::Tensors, SourceState::Unavailable(Reason::BadFile(reason)))] =
            &source_changes(&observations)[..]
        else {
            panic!("{observations:?}");
        };
        assert!(reason.starts_with(path.to_str().unwrap()), "{reason}");
    }

    /// If a server frees its model and a small encoder, only the unload of the model is visible.
    #[test]
    fn engine_with_only_an_image_encoder_has_no_model() {
        let dir = Directory::new("only-encoder");
        let path = dir.0.join("model.gguf");
        sparse_model(&path, 64);
        let shell = Shell::new(&[]);
        for (architecture, pause, reason) in [
            ("llama", CHECK_INTERVAL, IdleReason::Idle),
            ("clip", FAST_CHECK_INTERVAL, IdleReason::NoModel),
        ] {
            let files = Files::new(shell.process(), std::slice::from_ref(&path)).unwrap();
            let files = with_architecture(files, architecture);
            let mut reporter = Reporter::new(shell.process(), files, 0, |_| {});
            assert_eq!(reporter.poll(|| 0), pause, "{architecture}");
            assert_eq!(reporter.loaded_models().count(), 1);
            assert_eq!(reporter.idle_reason(3_000_000_000), Some(reason));
        }
    }

    #[test]
    fn address_of_a_context_can_be_reused_by_another_model() {
        let (small, large) = (
            TestModel::new("dense", "reuse"),
            TestModel::new("many-layers", "reuse"),
        );
        let name = "blk.1.attn_q.weight";
        let observations = observe(vec![
            weights_message(vec![large.weight(name), small.weight(name)]),
            begin_message(1, 1, &graph_reading(&[0])),
            begin_message(2, 1, &graph_reading(&[1])),
        ]);
        let graphs = reported_graphs(&observations);
        let pairs: Vec<_> = graphs
            .iter()
            .map(|l| (l.context, l.model, l.matched))
            .collect();
        assert_eq!(
            pairs,
            [(ContextId(1), ModelId(1), 1), (ContextId(2), ModelId(2), 1)]
        );
    }

    /// A model file that is mapped into the test process, which plays the role of the engine.
    struct TestModel {
        generated: GeneratedModel,
        mapping: FileMapping,
        dir: PathBuf,
    }

    impl TestModel {
        /// The file is created next to the test binary, because a temporary directory can be on
        /// tmpfs. Every combination of `label` and `test` may only be used once.
        fn new(label: &str, test: &str) -> TestModel {
            let name = format!("tensortop-{}-{test}-{label}", std::process::id());
            let dir = std::env::current_exe().unwrap().with_file_name(name);
            fs::create_dir(&dir).unwrap();
            let generated = tt_fixtures::model(&dir, label).unwrap();
            let file = File::open(&generated.files[0]).unwrap();
            let bytes = usize::try_from(file.metadata().unwrap().len()).unwrap();
            TestModel {
                generated,
                mapping: FileMapping::new(&file, bytes).unwrap(),
                dir,
            }
        }

        /// Page events for reading the first page of this tensor. The result has an entry for every
        /// file in `files`, which can include models of other tests in this process.
        fn reads(&self, name: &str, files: &Files) -> Vec<FileEvents> {
            let own = |model: &ModelOnDisk| model.path.starts_with(&self.dir);
            let index = files.models.iter().position(own).unwrap();
            let tensor = self
                .generated
                .tensors
                .iter()
                .find(|t| t.name == name)
                .unwrap();
            let page = tensor.offset_bytes / 4096;
            let mut all = vec![FileEvents::default(); files.models.len()];
            all[index] = FileEvents {
                words: vec![PageWord {
                    index: usize::try_from(page / 64).unwrap(),
                    read: 1 << (page % 64),
                    folio_starts: 1 << (page % 64),
                    ..PageWord::default()
                }],
                added: 1,
                ..FileEvents::default()
            };
            all
        }

        /// Like `weight`, but the engine has copied the tensor to this address.
        fn copy(&self, name: &str, index: &u8) -> Weight {
            Weight {
                data: Address(u64::try_from((&raw const *index).addr()).unwrap()),
                buffer: Address(1),
                ..self.weight(name)
            }
        }

        /// The tensor as the engine describes it if it uses the mapped file directly.
        fn weight(&self, name: &str) -> Weight {
            let tensor = self
                .generated
                .tensors
                .iter()
                .find(|t| t.name == name)
                .unwrap();
            Weight {
                name: name.to_owned(),
                ty: tensor.type_number,
                size_bytes: tensor.size_bytes,
                data: self.mapping.address().plus(tensor.offset_bytes),
                memory: Some(Memory::Cpu),
                is_repacked: false,
                rows: 0,
                experts: 0,
                buffer: self.mapping.address(),
            }
        }
    }

    impl Drop for TestModel {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }

    /// Returns the observations for these messages. The session starts at 1000 ns.
    fn observe(messages: Vec<Message>) -> Vec<Observation> {
        observe_with(Files::new(Process::current(), &[]).unwrap(), messages)
    }

    fn observe_with(files: Files, messages: Vec<Message>) -> Vec<Observation> {
        observe_in(Process::current(), files, messages)
    }

    /// The same for another process. Other tests can open model files in this one.
    fn observe_in(process: Process, files: Files, messages: Vec<Message>) -> Vec<Observation> {
        let mut observations = Vec::new();
        let report = |observation| observations.push(observation);
        let mut reporter = Reporter::new(process, files, 1000, report);
        for message in messages {
            reporter.handle(message, 1000);
        }
        drop(reporter);
        observations
    }

    fn weights_message(weights: Vec<Weight>) -> Message {
        let changes = WeightChanges {
            added: weights,
            ..WeightChanges::default()
        };
        Message::Weights {
            changes,
            at_ns: 1000,
        }
    }

    /// A graph for one token that reads these tensors completely.
    fn graph_reading(weights: &[usize]) -> Graph {
        let reads = weights
            .iter()
            .map(|index| (WeightId(*index), Access::Whole))
            .collect();
        Graph {
            reads,
            tokens: Some(1),
            outputs: Some(1),
            ..Graph::default()
        }
    }

    /// The same graph without input tokens, as in an encoder.
    fn without_tokens(graph: &Graph) -> Graph {
        Graph {
            tokens: None,
            outputs: None,
            ..graph.clone()
        }
    }

    /// The context whose first backend is at this address.
    fn context(first_backend: u64) -> Context {
        Context::from(Scheduler {
            address: 0,
            first_backend,
        })
    }

    /// The start of a call in a context with a single scheduler.
    fn begin_message(call: u64, context: u64, graph: &Graph) -> Message {
        begin_on_scheduler(call, (context, context), graph)
    }

    fn begin_on_scheduler(call: u64, at: (u64, u64), graph: &Graph) -> Message {
        let (scheduler, backend) = at;
        Message::Began {
            call,
            at_ns: 1000 + call,
            scheduler: Address(scheduler),
            context: context(backend),
            graph: Arc::new(graph.clone()),
        }
    }

    /// Changes the architecture of the first model.
    fn with_architecture(mut files: Files, name: &str) -> Files {
        let table = TensorTable {
            architecture: name.to_owned(),
            ..files.models[0].model.table().clone()
        };
        files.models[0].model = Model::new(table).unwrap();
        files
    }

    /// The graph, the number of tokens and the number of outputs of each pass.
    fn reported_passes(observations: &[Observation]) -> Vec<(u32, u32, u32)> {
        let pass = |observation: &Observation| match observation {
            Observation::PassBegan(pass) => Some((pass.graph.0, pass.tokens, pass.outputs)),
            _ => None,
        };
        observations.iter().filter_map(pass).collect()
    }

    fn reported_graphs(observations: &[Observation]) -> Vec<ComputeGraph> {
        let graph = |observation: &Observation| match observation {
            Observation::Graph(graph) => Some(graph.clone()),
            _ => None,
        };
        observations.iter().filter_map(graph).collect()
    }

    /// The reported models and their number of tensors.
    fn reported_models(observations: &[Observation]) -> Vec<(ModelId, usize)> {
        let model = |observation: &Observation| match observation {
            Observation::ModelFound { model, table, .. } => Some((*model, table.entries.len())),
            _ => None,
        };
        observations.iter().filter_map(model).collect()
    }

    #[test]
    fn location_depends_on_the_buffer_and_on_the_mapping() {
        let maps = Mappings::parse(
            "10000-11000 rw-p 00000000 00:00 0 [heap]\n\
             20000-21000 rw-s 00000000 00:01 7 /dev/zero (deleted)\n\
             30000-31000 rw-s 00000000 00:01 8 /memfd:allocation fd (deleted)\n\
             40000-41000 rw-p 00000000 00:10 9 /anon_hugepage (deleted)\n\
             50000-51000 rw-s 00000000 00:06 10 /dev/dri/renderD128\n\
             60000-61000 ---p 00000000 00:00 0 \n\
             70000-71000 r--p 00000000 08:01 11 /usr/lib/libggml.so\n",
        );
        let (cpu, address) = (Some(Memory::Cpu), Some(Memory::GpuAddress));
        let offset = Some(Memory::GpuOffset);
        let cases = [
            (cpu, 0x10000, Location::Copied),
            (cpu, 0x20000, Location::Copied),
            (cpu, 0x30000, Location::Copied),
            (cpu, 0x40000, Location::Copied),
            // RAM that a GPU driver has allocated for weights that the CPU uses.
            (cpu, 0x50000, Location::Copied),
            (cpu, 0x70000, Location::Unknown),
            (cpu, 0x80000, Location::Unknown),
            // An integrated GPU that uses anonymous memory of the engine.
            (address, 0x10000, Location::Copied),
            (address, 0x20000, Location::Copied),
            (address, 0x50000, Location::Gpu),
            // The driver has only reserved the address.
            (address, 0x60000, Location::Gpu),
            (address, 0x80000, Location::Gpu),
            // This is not the address of the heap.
            (offset, 0x10000, Location::Gpu),
            (None, 0x10000, Location::Unknown),
        ];
        let shell = Shell::new(&[]);
        let files = Files::new(shell.process(), &[]).unwrap();
        for (memory, data, expected) in cases {
            let weight = |is_repacked| Weight {
                name: "output.weight".to_owned(),
                ty: 0,
                size_bytes: 64,
                data: Address(data),
                memory,
                is_repacked,
                rows: 1,
                experts: 1,
                buffer: Address::NONE,
            };
            let case = format!("{memory:?} at {data:#x}");
            assert_eq!(locate(&weight(false), &maps, &files), expected, "{case}");
            let expected = match expected {
                Location::Copied => Location::Repacked,
                other => other,
            };
            assert_eq!(locate(&weight(true), &maps, &files), expected, "{case}");
        }
    }

    #[test]
    fn pass_is_reported_with_tensors_from_the_model_file() {
        let test_model = TestModel::new("experts", "words");
        let (table, gate) = ("token_embd.weight", "blk.0.ffn_gate_exps.weight");
        let (up, query) = ("blk.0.ffn_up_exps.weight", "blk.0.attn_q.weight");
        // Anonymous memory.
        let memory = Box::new(0_u8);
        let data = Address(u64::try_from((&raw const *memory).addr()).unwrap());
        let own = Weight {
            name: "made by the engine".to_owned(),
            data,
            ..test_model.weight(query)
        };
        let weights = vec![
            test_model.weight(table),
            Weight {
                data,
                is_repacked: true,
                ..test_model.weight(gate)
            },
            Weight {
                data,
                ..test_model.weight(query)
            },
            test_model.weight(up),
            own,
        ];
        let all = |weight, ids| Selection {
            ids: vec![Address(ids)],
            is_grouped: false,
            undivided_ids: None,
            weight: WeightId(weight),
            used_per_token: 3,
            experts: 8,
            tokens: 2,
            matrices: None,
            uses_gpu: false,
            is_traceable: true,
            cache: CacheUse::None,
        };
        let accesses = [
            Access::Rows,
            Access::Experts,
            Access::Whole,
            Access::Experts,
            Access::Whole,
        ];
        let graph = Graph {
            reads: (0..).map(WeightId).zip(accesses).collect(),
            // Both tensors belong to the same expert set, so they are reported as one selection.
            selections: vec![all(1, 0x10), all(3, 0x20)],
            rows: vec![(WeightId(0), 2)],
            tokens: Some(2),
            computes_logits: true,
            outputs: Some(1),
            ends_on_gpu: true,
            ..Graph::default()
        };
        let used_experts = |experts: &[u32]| UsedExperts {
            experts: experts.to_vec(),
            ..UsedExperts::default()
        };
        let experts = vec![used_experts(&[1, 4]), used_experts(&[2, 4])];
        let observations = observe(vec![
            weights_message(weights),
            begin_message(7, 1, &graph),
            Message::Ended {
                call: 7,
                duration_ns: Some(300),
                experts,
                tokens: None,
            },
        ]);

        let model = Model::new(
            tt_model::open(&test_model.generated.files[0])
                .unwrap()
                .table()
                .clone(),
        )
        .unwrap();
        let find = |name: &str| model.find(name).unwrap();
        let read = |name: &str, access, location| Read {
            tensor: find(name),
            access,
            location,
        };
        let expected = vec![
            Observation::ModelFound {
                model: ModelId(1),
                at: Time(7),
                table: model.table().clone(),
                read_ahead_bytes: None,
            },
            Observation::Graph(ComputeGraph {
                graph: GraphId(1),
                model: ModelId(1),
                context: ContextId(1),
                reads: vec![
                    read(table, Access::Rows, Location::File),
                    read(gate, Access::Experts, Location::Repacked),
                    read(query, Access::Whole, Location::Copied),
                    read(up, Access::Experts, Location::File),
                ],
                selections: vec![ExpertSelection {
                    tensor: find(gate),
                    used_per_token: 3,
                }],
                matched: 4,
                cache_bytes: None,
                uses_expert_cache: false,
                ends_on_gpu: true,
                computes_logits: true,
            }),
            Observation::PassBegan(PassBegan {
                call: CallId(7),
                at: Time(7),
                graph: GraphId(1),
                tokens: 2,
                outputs: 1,
            }),
            Observation::PassEnded(PassEnded {
                call: CallId(7),
                duration_ns: Some(300),
                experts: vec![used_experts(&[1, 2, 4])],
                rows: vec![TableRows {
                    tensor: find(table),
                    rows: 2,
                }],
                text: None,
            }),
        ];
        assert_eq!(observations, expected);
    }

    /// ik_llama.cpp can merge tensors while it loads a model.
    #[test]
    fn merged_tensors_are_reported_as_the_tensors_of_the_file() {
        const EXPERTS: [&str; 2] = ["blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight"];
        const ATTENTION: [&str; 3] = [
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.0.attn_v.weight",
        ];
        let test_model = TestModel::new("many-experts", "merged");
        let bytes = |parts: &[&str]| -> u64 {
            let sizes = parts.iter().map(|part| test_model.weight(part).size_bytes);
            sizes.sum()
        };
        // The engine's memory contains the merged experts, followed by the merged attention.
        let length = bytes(&EXPERTS) + bytes(&ATTENTION);
        let memory = vec![0_u8; usize::try_from(length).unwrap()];
        let data = Address(u64::try_from(memory.as_ptr().addr()).unwrap());
        let merged = |name: &str, parts: &[&str], data| Weight {
            name: name.to_owned(),
            size_bytes: bytes(parts),
            data,
            ..test_model.weight(parts[0])
        };
        let weights = vec![
            merged("blk.0.ffn_gate_up_exps.weight", &EXPERTS, data),
            merged(
                "blk.0.attn_qkv.weight",
                &ATTENTION,
                data.plus(bytes(&EXPERTS)),
            ),
            // The size doesn't match the parts, so this must be something else.
            merged("blk.0.attn_qk.weight", &ATTENTION, data),
        ];
        let graph = Graph {
            reads: vec![
                (WeightId(0), Access::Experts),
                (WeightId(1), Access::Whole),
                (WeightId(2), Access::Whole),
            ],
            selections: vec![Selection {
                ids: vec![Address(0x10)],
                is_grouped: false,
                undivided_ids: None,
                weight: WeightId(0),
                used_per_token: 5,
                experts: 130,
                tokens: 1,
                matrices: None,
                uses_gpu: false,
                is_traceable: true,
                cache: CacheUse::None,
            }],
            ..graph_reading(&[])
        };
        let observations = observe(vec![weights_message(weights), begin_message(1, 1, &graph)]);
        let graph = reported_graphs(&observations).remove(0);

        let file = tt_model::open(&test_model.generated.files[0]).unwrap();
        let model = Model::new(file.table().clone()).unwrap();
        let read = |name: &str, access| Read {
            tensor: model.find(name).unwrap(),
            access,
            location: Location::Copied,
        };
        let experts = EXPERTS.map(|name| read(name, Access::Experts));
        let attention = ATTENTION.map(|name| read(name, Access::Whole));
        assert_eq!(graph.reads, [&experts[..], &attention].concat());
        assert_eq!(graph.matched, 5);
        let selected: Vec<_> = graph.selections.iter().map(|one| one.tensor).collect();
        assert_eq!(selected, [experts[0].tensor]);
    }

    #[test]
    fn number_of_grouped_experts_per_token_is_unknown() {
        let test_model = TestModel::new("experts", "grouped");
        let reported = [false, true].map(|is_grouped| {
            let selection = Selection {
                ids: vec![Address(0x10)],
                is_grouped,
                undivided_ids: None,
                weight: WeightId(0),
                used_per_token: 3,
                experts: 8,
                tokens: 1,
                matrices: None,
                uses_gpu: false,
                is_traceable: true,
                cache: CacheUse::None,
            };
            let graph = Graph {
                reads: vec![(WeightId(0), Access::Experts)],
                selections: vec![selection],
                ..graph_reading(&[])
            };
            let weight = test_model.weight("blk.0.ffn_up_exps.weight");
            let messages = vec![weights_message(vec![weight]), begin_message(1, 1, &graph)];
            let graph = reported_graphs(&observe(messages)).remove(0);
            graph.selections[0].used_per_token
        });
        assert_eq!(reported, [3, 0]);
    }

    /// Another version of the engine could compute with copies of the experts that have unknown names.
    /// The tensors in the file must not look unused then.
    #[test]
    fn experts_in_unknown_tensors_have_an_unknown_usage() {
        let test_model = TestModel::new("experts", "renamed");
        let file = tt_model::open(&test_model.generated.files[0]).unwrap();
        let model = Model::new(file.table().clone()).unwrap();
        let find = |name: &str| model.find(name).unwrap();
        let (known, copied) = ("blk.1.ffn_up_exps.weight", "blk.0.ffn_up_exps.weight");
        let copy = Weight {
            name: "experts_in_gpu_memory.0".to_owned(),
            memory: Some(Memory::GpuOffset),
            ..test_model.weight(copied)
        };
        let selection = |weight| Selection {
            ids: vec![Address(0x10)],
            is_grouped: false,
            undivided_ids: None,
            weight: WeightId(weight),
            used_per_token: 3,
            experts: 8,
            tokens: 1,
            matrices: None,
            uses_gpu: weight == 1,
            is_traceable: weight == 0,
            cache: CacheUse::None,
        };
        // The copy can be in a buffer for weights or in the compute buffer. Only the first one counts
        // as a weight.
        let graph = |weights: &[usize]| Graph {
            reads: weights
                .iter()
                .map(|weight| (WeightId(*weight), Access::Experts))
                .collect(),
            selections: weights.iter().copied().map(selection).collect(),
            has_unknown_experts: weights.len() == 1,
            ..graph_reading(&[])
        };
        let used_experts = UsedExperts {
            experts: vec![1, 2, 4],
            ..UsedExperts::default()
        };
        let on_gpu = UsedExperts {
            incomplete: Some(Reason::ComputedOnGpu),
            ..UsedExperts::default()
        };
        for graph in [graph(&[0, 1]), graph(&[0])] {
            let experts = [used_experts.clone(), on_gpu.clone()];
            let observations = observe(vec![
                weights_message(vec![test_model.weight(known), copy.clone()]),
                begin_message(1, 1, &graph),
                Message::Ended {
                    call: 1,
                    duration_ns: Some(300),
                    experts: experts[..graph.selections.len()].to_vec(),
                    tokens: None,
                },
            ]);
            let reported = reported_graphs(&observations).remove(0);
            assert_eq!(reported.matched, 1);
            let mut read: Vec<_> = reported.reads.iter().map(|read| read.tensor).collect();
            read.sort_unstable();
            let sets = model.expert_sets().iter();
            let all: Vec<TensorId> = sets.flat_map(|set| set.tensors.clone()).collect();
            assert_eq!(read, all);

            let session = session(&observations);
            let view = session.current(ModelId(1)).unwrap();
            let usage = |name: &str, expert| {
                let set = model.tensor(find(name)).unwrap().expert_set.unwrap();
                view.stats(&[Piece::Expert { set, expert }]).used
            };
            let reason = "expert tensors that are not in the model file".to_owned();
            let unknown = Usage::Unknown(Reason::UnknownLayout(reason));
            assert_eq!(
                [usage(copied, 1), usage(copied, 3)],
                [unknown.clone(), unknown]
            );
            assert!(matches!(usage(known, 1), Usage::Yes(_)));
            assert_eq!(usage(known, 3), Usage::No);
        }
    }

    /// A token can end in the middle of a UTF-8 sequence. The next pass of the same context continues
    /// it, even on another scheduler.
    #[test]
    fn utf8_character_can_span_two_passes() {
        let model = TestModel::new("dense", "text");
        let tokens = [&b"caf\xc3"[..], b"\xa9", b" \xff!", b"\xe2\x82"];
        let mut files = Files::new(Process::current(), &model.generated.files).unwrap();
        files.models[0].vocabulary = Some(tokens.iter().map(|word| word.to_vec()).collect());
        let graph = graph_reading(&[0]);
        let mut messages = vec![weights_message(vec![model.weight("blk.0.attn_q.weight")])];
        let (main, same_context, other_context) = ((1, 1), (2, 1), (3, 3));
        let passes: [(_, Option<&[u32]>, _); 7] = [
            (main, Some(&[0]), Some("caf")),
            (other_context, Some(&[2]), Some(" \u{fffd}!")),
            // There is no token 9.
            (same_context, Some(&[1, 9, 3]), Some("\u{e9}\u{fffd}")),
            (main, None, None),
            (main, Some(&[2, 3]), Some(" \u{fffd}!")),
            (main, Some(&[2]), Some("\u{fffd} \u{fffd}!")),
            (main, Some(&[]), Some("")),
        ];
        for (call, (scheduler, tokens, _)) in (1..).zip(&passes) {
            messages.push(begin_on_scheduler(call, *scheduler, &graph));
            messages.push(Message::Ended {
                call,
                duration_ns: Some(1),
                experts: Vec::new(),
                tokens: tokens.map(<[u32]>::to_vec),
            });
        }
        let expected = passes.map(|(_, _, text)| text.map(str::to_owned));
        assert_eq!(texts(&observe_with(files, messages)), expected);
    }

    /// The encoder of a draft model runs in the same context between two passes.
    #[test]
    fn utf8_character_can_span_a_call_without_tokens() {
        let model = TestModel::new("dense", "encoder-text");
        let mut files = Files::new(Process::current(), &model.generated.files).unwrap();
        let words = [&b"\xc3"[..], b"\xa9"].map(<[u8]>::to_vec);
        files.models[0].vocabulary = Some(words.into_iter().collect());
        let decoder = graph_reading(&[0]);
        let mut messages = vec![weights_message(vec![model.weight("blk.0.attn_q.weight")])];
        let calls = [
            (&decoder, Some(vec![0])),
            (&without_tokens(&decoder), None),
            (&decoder, Some(vec![1])),
        ];
        for (call, (graph, tokens)) in (1..).zip(calls) {
            messages.push(begin_message(call, 1, graph));
            messages.push(Message::Ended {
                call,
                duration_ns: Some(1),
                experts: Vec::new(),
                tokens,
            });
        }
        let expected = [Some(""), None, Some("\u{e9}")].map(|text| text.map(str::to_owned));
        assert_eq!(texts(&observe_with(files, messages)), expected);
    }

    /// The text of every pass that has ended.
    fn texts(observations: &[Observation]) -> Vec<Option<String>> {
        let text = |observation: &Observation| match observation {
            Observation::PassEnded(end) => Some(end.text.clone()),
            _ => None,
        };
        observations.iter().filter_map(text).collect()
    }

    #[test]
    fn vocabulary_is_loaded_for_models_found_later() {
        let name = "blk.1.attn_q.weight";
        let both = ["dense", "many-layers"].map(|label| TestModel::new(label, "later"));
        let mut messages = vec![weights_message(
            both.iter().map(|one| one.weight(name)).collect(),
        )];
        for (weight, call) in [(0, 1), (1, 2)] {
            messages.push(begin_message(call, call, &graph_reading(&[weight])));
            messages.push(Message::Ended {
                call,
                duration_ns: Some(1),
                experts: Vec::new(),
                tokens: Some(vec![20]),
            });
        }
        let mut files = Files::new(Process::current(), &[]).unwrap();
        files.read_vocabularies().unwrap();
        let text = Some("token 20".to_owned());
        assert_eq!(texts(&observe_with(files, messages)), [text.clone(), text]);
    }

    /// A draft model can have the same tensor names as the main model.
    #[test]
    fn model_is_chosen_by_the_file_that_contains_the_data() {
        let (small, large) = (
            TestModel::new("dense", "two"),
            TestModel::new("many-layers", "two"),
        );
        let name = "blk.1.attn_q.weight";
        let observations = observe(vec![
            weights_message(vec![large.weight(name), small.weight(name)]),
            begin_message(1, 1, &graph_reading(&[0])),
            begin_message(2, 2, &graph_reading(&[1])),
        ]);
        let tensors = |model: &TestModel| model.generated.tensors.len();
        let expected = [(ModelId(1), tensors(&large)), (ModelId(2), tensors(&small))];
        assert_eq!(reported_models(&observations), expected);
        let models: Vec<ModelId> = reported_graphs(&observations)
            .iter()
            .map(|graph| graph.model)
            .collect();
        assert_eq!(models, [ModelId(1), ModelId(2)]);
    }

    /// The main model and a draft model that looks up its tokens in the embedding table of the main
    /// model, like the assistant models of Gemma 4.
    struct SharedEmbeddings {
        main: TestModel,
        draft: TestModel,
    }

    impl SharedEmbeddings {
        fn new(purpose: &str) -> SharedEmbeddings {
            SharedEmbeddings {
                main: TestModel::new("many-layers", purpose),
                draft: TestModel::new("dense", purpose),
            }
        }

        fn files(&self) -> Files {
            let models = [&self.main, &self.draft];
            let paths = models.map(|model| model.generated.files[0].clone());
            Files::new(Process::current(), &paths).unwrap()
        }

        /// A pass of the draft model, and the embedding table of the main model as the first of the
        /// weights. The draft model has such a table too, but only uses it as its output matrix.
        fn draft_pass(&self, draft_weight: impl Fn(&str) -> Weight) -> [Message; 2] {
            let names = ["token_embd", "blk.0.attn_q", "blk.0.ffn_up", "output_norm"];
            let own = names.map(|name| draft_weight(&format!("{name}.weight")));
            let shared = self.main.weight("token_embd.weight");
            let mut graph = graph_reading(&[1, 2, 3, 4]);
            graph.reads.push((WeightId(0), Access::Rows));
            let weights = [shared].into_iter().chain(own).collect();
            [weights_message(weights), begin_message(1, 1, &graph)]
        }

        /// Checks that the only graph belongs to the draft model and contains no other tensors.
        fn check(&self, observations: &[Observation], location: Location) {
            let [graph] = &reported_graphs(observations)[..] else {
                panic!("{observations:?}");
            };
            let tensors = self.draft.generated.tensors.len();
            assert!(reported_models(observations).contains(&(graph.model, tensors)));
            let reads = graph.reads.iter().map(|read| (read.access, read.location));
            assert_eq!(reads.collect::<Vec<_>>(), [(Access::Whole, location); 4]);
        }
    }

    /// Only the embedding table of the main model is mapped from a file then.
    #[test]
    fn draft_model_on_a_gpu_can_use_embeddings_of_the_main_model() {
        let models = SharedEmbeddings::new("shared-gpu");
        let on_gpu = |name: &str| Weight {
            data: Address(4096),
            memory: Some(Memory::GpuOffset),
            buffer: Address(1),
            ..models.draft.weight(name)
        };
        let messages = models.draft_pass(on_gpu).into();
        models.check(&observe_with(models.files(), messages), Location::Gpu);
    }

    /// The table is in a file that doesn't belong to the draft model, but that isn't an unknown file.
    #[test]
    fn page_sources_keep_working_if_a_draft_model_uses_embeddings_of_the_main_model() {
        let models = SharedEmbeddings::new("shared-file");
        let (queries, _questions) = channel();
        let ram = RamTracker::new(PageSize::new(4096).unwrap(), queries);
        let mut observations = Vec::new();
        let report = |observation| observations.push(observation);
        let reporter = Reporter::new(Process::current(), models.files(), 1000, report);
        let tracer = TestTracer::since(2000);
        let mut reporter = reporter.with_ram(ram, &tracer);
        reporter.start(start(&[Source::Tensors, Source::Ram, Source::Disk]), 1000);
        for message in models.draft_pass(|name| models.draft.weight(name)) {
            reporter.handle(message, 2000);
        }
        drop(reporter);
        assert_eq!(source_changes(&observations), []);
        models.check(&observations, Location::File);
    }

    /// The layers of a draft model can have the same names, types and sizes as those of the main
    /// model. Another tensor in the same buffer then shows which model they belong to.
    #[test]
    fn layers_that_match_two_models_belong_to_the_model_of_their_buffer() {
        let models = ["tied", "dense"].map(|label| TestModel::new(label, "same-layers"));
        let paths = models
            .each_ref()
            .map(|model| model.generated.files[0].clone());
        // In this process, the reporter would also find the models of other tests.
        let shell = Shell::new(&[]);
        let files = Files::new(shell.process(), &paths).unwrap();
        let mut observations = Vec::new();
        let mut reporter = Reporter::new(shell.process(), files, 1000, |observation| {
            observations.push(observation)
        });
        let on_gpu = |name: &str| Weight {
            data: Address(4096),
            memory: Some(Memory::GpuOffset),
            buffer: Address(1),
            ..models[1].weight(name)
        };
        let layer = Arc::new(graph_reading(&[0]));
        let begin = |call| Message::Began {
            call,
            at_ns: 1000 + call,
            scheduler: Address(1),
            context: context(1),
            graph: layer.clone(),
        };
        // Only the second model has an output matrix. The engine reuses the graph of the layer.
        for message in [
            weights_message(vec![on_gpu("blk.0.attn_q.weight")]),
            begin(1),
            weights_message(vec![on_gpu("output.weight")]),
            begin(2),
        ] {
            reporter.handle(message, 1000);
        }
        drop(reporter);
        let tensors = models.each_ref().map(|model| model.generated.tensors.len());
        let expected = [(ModelId(1), tensors[0]), (ModelId(2), tensors[1])];
        assert_eq!(reported_models(&observations), expected);
        let graphs = reported_graphs(&observations);
        let owners: Vec<ModelId> = graphs.iter().map(|graph| graph.model).collect();
        assert_eq!(owners, [ModelId(1), ModelId(2)]);
    }

    /// If the engine frees a context with an expert cache and loads another model, a buffer of that
    /// model can get the address of the cache's buffer. The next context of the first model has a new
    /// cache, but the graph reader still knows its tensors by the old address.
    #[test]
    fn cached_experts_belong_to_the_model_of_their_graph() {
        let models = ["experts", "dense"].map(|label| TestModel::new(label, "freed-cache"));
        let paths = models
            .each_ref()
            .map(|model| model.generated.files[0].clone());
        // In this process, the reporter would also find the models of other tests.
        let shell = Shell::new(&[]);
        let files = Files::new(shell.process(), &paths).unwrap();
        let mut observations = Vec::new();
        let mut reporter = Reporter::new(shell.process(), files, 1000, |observation| {
            observations.push(observation)
        });
        let on_gpu = |model: usize, name: &str, buffer| Weight {
            data: Address(4096),
            memory: Some(Memory::GpuOffset),
            buffer: Address(buffer),
            ..models[model].weight(name)
        };
        let cached = Weight {
            data: Address::NONE,
            memory: Some(Memory::ExpertCache),
            ..on_gpu(0, "blk.0.ffn_up_exps.weight", 2)
        };
        let weights = vec![
            on_gpu(0, "blk.0.attn_q.weight", 1),
            cached,
            on_gpu(1, "blk.0.attn_q.weight", 2),
            on_gpu(1, "output.weight", 2),
        ];
        let mut graph = graph_reading(&[0]);
        graph.reads.push((WeightId(1), Access::Experts));
        reporter.handle(weights_message(weights), 1000);
        reporter.handle(begin_message(1, 1, &graph), 1000);
        reporter.handle(begin_message(2, 2, &graph_reading(&[2, 3])), 1000);
        drop(reporter);
        let graphs = reported_graphs(&observations);
        let reads = graphs.iter().map(|graph| (graph.model, graph.reads.len()));
        assert_eq!(
            reads.collect::<Vec<_>>(),
            [(ModelId(1), 2), (ModelId(2), 2)]
        );
    }

    #[test]
    fn wrong_file_offset_disables_the_tensor_source() {
        let model = TestModel::new("dense", "place");
        let good = model.weight("blk.0.attn_q.weight");
        let bad = Weight {
            data: good.data.plus(32),
            ..good.clone()
        };
        let observations = observe(vec![
            weights_message(vec![good, bad]),
            begin_message(1, 1, &graph_reading(&[1])),
            begin_message(2, 1, &graph_reading(&[0])),
        ]);
        let reason = Reason::UnknownLayout("wrong file offset of blk.0.attn_q.weight".to_owned());
        let state = SourceState::Unavailable(reason);
        let changed = Observation::SourceChanged {
            source: Source::Tensors,
            state,
            at: Time(1),
        };
        assert!(observations.contains(&changed));
        assert_eq!(reported_graphs(&observations).len(), 0);
    }

    /// The graph of this call shows that the engine has freed the tensors `unloaded`. `weights` are
    /// the tensors that it uses now.
    fn unload_message(unloaded: &[usize], weights: Vec<Weight>, call: u64) -> Message {
        let changes = WeightChanges {
            removed: unloaded.iter().copied().map(WeightId).collect(),
            added: weights,
        };
        let at_ns = 1000 + call;
        Message::Weights { changes, at_ns }
    }

    /// The reported state changes of all models: model number, event and time.
    fn load_changes(observations: &[Observation]) -> Vec<(u32, &'static str, u64)> {
        let load_change = |observation: &Observation| match observation {
            Observation::ModelFound { model, at, .. } => Some((model.0, "found", at.0)),
            Observation::ModelLoading { model, at } => Some((model.0, "loading", at.0)),
            Observation::ModelLoaded { model, at } => Some((model.0, "loaded", at.0)),
            Observation::ModelUnloaded { model, at } => Some((model.0, "gone", at.0)),
            _ => None,
        };
        observations.iter().filter_map(load_change).collect()
    }

    /// Feeds the observations into a session, which must accept all of them.
    fn session(observations: &[Observation]) -> Session {
        let mut session = Session::new(1 << 20);
        let working = start(&[Source::Tensors]);
        for observation in [Observation::Start(working)].iter().chain(observations) {
            session.observe(observation.clone()).unwrap();
        }
        session
    }

    /// After a reload the engine has a new context, usually at another address.
    #[test]
    fn reloaded_model_continues_its_pass_history() {
        let model = TestModel::new("dense", "loaded_again");
        let [query, key] =
            ["attn_q", "attn_k"].map(|name| model.weight(&format!("blk.0.{name}.weight")));
        let observations = observe(vec![
            weights_message(vec![query.clone(), key.clone()]),
            begin_message(1, 1, &graph_reading(&[0, 1])),
            unload_message(&[1], vec![key, query], 5),
            // This context reads different tensors, so it doesn't continue the old one.
            begin_message(5, 2, &graph_reading(&[0])),
            begin_message(6, 3, &graph_reading(&[1, 0])),
        ]);
        assert_eq!(
            load_changes(&observations),
            [(1, "found", 1), (1, "gone", 5)]
        );
        let graphs: Vec<_> = reported_graphs(&observations)
            .iter()
            .map(|l| (l.graph, l.context))
            .collect();
        let expected = [(GraphId(1), ContextId(1)), (GraphId(2), ContextId(2))];
        assert_eq!(graphs, expected);
        let session = session(&observations);
        let passes = session
            .passes(ModelId(1))
            .map(|pass| (pass.number, pass.call));
        let expected = [(PassNumber(1), CallId(1)), (PassNumber(2), CallId(6))];
        assert_eq!(passes.collect::<Vec<_>>(), expected);
    }

    #[test]
    fn unloading_one_model_keeps_the_other() {
        let (small, large) = (
            TestModel::new("dense", "beside"),
            TestModel::new("many-layers", "beside"),
        );
        let name = "blk.1.attn_q.weight";
        let observations = observe(vec![
            weights_message(vec![small.weight(name), large.weight(name)]),
            begin_message(1, 1, &graph_reading(&[1])),
            begin_message(2, 2, &graph_reading(&[0])),
            unload_message(&[0], vec![large.weight(name)], 3),
            // Its tensors have been renumbered.
            begin_message(3, 1, &graph_reading(&[0])),
            unload_message(&[0], Vec::new(), 4),
        ]);
        let expected = [
            (1, "found", 1),
            (2, "found", 2),
            (2, "gone", 3),
            (1, "gone", 4),
        ];
        assert_eq!(load_changes(&observations), expected);
        assert_eq!(reported_graphs(&observations).len(), 2);
    }

    /// Two contexts of the same model compute identical graphs.
    #[test]
    fn identical_contexts_of_one_model_stay_separate() {
        let model = TestModel::new("dense", "contexts");
        let weights = || vec![model.weight("blk.0.attn_q.weight")];
        let both = |first| {
            [
                begin_message(first, first, &graph_reading(&[0])),
                begin_message(first + 1, first + 1, &graph_reading(&[0])),
            ]
        };
        let mut messages = vec![weights_message(weights())];
        messages.extend(both(1));
        messages.push(unload_message(&[0], weights(), 3));
        messages.extend(both(3));
        let observations = observe(messages);
        let graphs: Vec<_> = reported_graphs(&observations)
            .iter()
            .map(|l| (l.graph, l.context))
            .collect();
        let expected = [(GraphId(1), ContextId(1)), (GraphId(2), ContextId(2))];
        assert_eq!(graphs, expected);
    }

    /// Newer versions of llama.cpp compute a prompt and the generated tokens on different schedulers.
    /// After a reload, the context has new ones.
    #[test]
    fn schedulers_of_a_context_share_its_number() {
        let model = TestModel::new("dense", "schedulers");
        let weights = || {
            let names = ["blk.0.attn_q.weight", "blk.1.attn_q.weight"];
            names.map(|name| model.weight(name)).to_vec()
        };
        let (prompt, token) = (graph_reading(&[0, 1]), graph_reading(&[1, 0]));
        let draft = graph_reading(&[1]);
        let mut messages = vec![weights_message(weights())];
        for (first_call, first_scheduler, backends) in [(1, 10, [1, 2]), (7, 20, [3, 4])] {
            let [main, other] = backends;
            let calls = [
                (first_scheduler, main, &prompt),
                (first_scheduler + 1, other, &draft),
                (first_scheduler + 2, main, &token),
                (first_scheduler + 3, other, &draft),
                (first_scheduler, main, &prompt),
            ];
            for (call, (scheduler, backend, graph)) in (first_call..).zip(calls) {
                messages.push(begin_on_scheduler(call, (scheduler, backend), graph));
            }
            messages.push(unload_message(&[0, 1], weights(), first_call + 5));
        }
        let observations = observe(messages);
        let graphs = reported_graphs(&observations);
        let contexts: Vec<ContextId> = graphs.iter().map(|graph| graph.context).collect();
        assert_eq!(contexts, [1, 2, 1].map(ContextId));
        let passes: Vec<u32> = reported_passes(&observations)
            .iter()
            .map(|(graph, ..)| *graph)
            .collect();
        assert_eq!(passes, [1, 2, 3, 2, 1, 1, 2, 3, 2, 1]);
    }

    /// After a reload the copies are at new addresses, which are unknown until the next pass.
    #[test]
    fn copies_are_dropped_when_the_model_is_unloaded() {
        // No other test uses a tensor with this name and size.
        let (model, name) = (TestModel::new("padded", "copies"), "blk.0.ffn_down.weight");
        let files = Files::new(Process::current(), &model.generated.files).unwrap();
        let (queries, query_receiver) = channel();
        let ram = RamTracker::new(PageSize::new(4096).unwrap(), queries);
        let mut observations = Vec::new();
        let reporter = Reporter::new(Process::current(), files, 1000, |observation| {
            observations.push(observation)
        });
        let tracer = TestTracer::since(1000);
        let mut reporter = reporter.with_ram(ram, &tracer);
        reporter.start(start(&[Source::Tensors, Source::Ram]), 1000);
        let Ok(RamQuery::Pages { blocks, .. }) = query_receiver.try_recv() else {
            panic!("expected a query for all pages at the start");
        };
        let nothing = blocks
            .into_iter()
            .map(|at| (at, [QueriedPages::default(); 64]));
        reporter.handle(
            Message::RamResult(RamResult::Pages(nothing.collect())),
            1000,
        );
        reporter.handle(Message::IntervalsFlushed, 1000);

        let memory = [Box::new(0_u8), Box::new(0_u8)];
        for (index, call) in [(0, 1), (1, 2), (1, 3)] {
            let copy = model.copy(name, &memory[index]);
            let piece = (copy.data, copy.size_bytes);
            match call {
                1 => reporter.handle(weights_message(vec![copy]), 1000),
                2 => reporter.handle(unload_message(&[0], vec![copy], call), 1000),
                // A check detects that the model is loading again. The copy ends up at the same
                // address.
                _ => reporter.report_load_state(0, LoadState::Loading, 1000),
            }
            reporter.handle(begin_message(call, call, &graph_reading(&[0])), 1000);
            let copies_query = |query| match query {
                RamQuery::Copies { id: round, pieces } => Some((round, pieces)),
                // Models of other tests in this process cause page queries too.
                RamQuery::Pages { .. } => None,
            };
            let (round, pieces) = query_receiver.try_iter().find_map(copies_query).unwrap();
            assert_eq!(pieces, [piece]);
            let in_ram = Some(vec![vec![(0, piece.1)]]);
            reporter.handle(
                Message::RamResult(RamResult::Copies { id: round, in_ram }),
                1000,
            );
        }
        drop(reporter);
        let copies = observations
            .iter()
            .filter_map(|observation| match observation {
                Observation::Ram(ram) => Some(ram.copies.len()),
                _ => None,
            });
        assert_eq!(copies.collect::<Vec<_>>(), [0, 1, 0, 1, 1]);
    }

    /// Both files have the same content and the weights are copied, so only the unload tells them
    /// apart.
    #[test]
    fn replaced_model_file_is_not_matched_again() {
        let (old, new) = (
            TestModel::new("dense", "old"),
            TestModel::new("dense", "new"),
        );
        let name = "blk.0.attn_q.weight";
        let memory = Box::new(0_u8);
        let named = [&old, &new].map(|model| model.generated.files[0].clone());
        let files = Files::new(Process::current(), &named).unwrap();
        let mut observations = Vec::new();
        let mut reporter = Reporter::new(Process::current(), files, 1000, |observation| {
            observations.push(observation)
        });
        for message in [
            weights_message(vec![old.weight(name)]),
            begin_message(1, 1, &graph_reading(&[0])),
            unload_message(&[0], vec![old.copy(name, &memory)], 2),
            begin_message(2, 2, &graph_reading(&[0])),
        ] {
            reporter.handle(message, 1000);
        }
        drop(reporter);
        let expected = [(1, "found", 1), (1, "gone", 2), (2, "found", 2)];
        assert_eq!(load_changes(&observations), expected);
    }

    /// Like `observe`, but with page cache tracing. No page is ever in RAM.
    fn observe_with_ram(messages: Vec<Message>) -> Vec<Observation> {
        let (queries, query_receiver) = channel();
        let ram = RamTracker::new(PageSize::new(4096).unwrap(), queries);
        let files = Files::new(Process::current(), &[]).unwrap();
        let mut observations = Vec::new();
        let reporter = Reporter::new(Process::current(), files, 1000, |observation| {
            observations.push(observation)
        });
        let tracer = TestTracer::since(1000);
        let mut reporter = reporter.with_ram(ram, &tracer);
        for message in messages {
            reporter.handle(message, 1000);
            while let Ok(query) = query_receiver.try_recv() {
                let RamQuery::Pages { blocks, .. } = query else {
                    panic!("unexpected query about copies");
                };
                let nothing = blocks
                    .into_iter()
                    .map(|at| (at, [QueriedPages::default(); 64]));
                reporter.handle(
                    Message::RamResult(RamResult::Pages(nothing.collect())),
                    1000,
                );
                reporter.handle(Message::IntervalsFlushed, 1000);
            }
        }
        drop(reporter);
        observations
    }

    /// The session forgets the model that was unloaded first and rejects its old number.
    #[test]
    fn model_unloaded_long_ago_gets_a_new_number() {
        let name = "blk.0.attn_q.weight";
        let max = MAX_UNLOADED_MODELS + 1;
        let models: Vec<TestModel> = (0..max)
            .map(|index| TestModel::new("dense", &format!("many-{index}")))
            .collect();
        let mut messages = vec![weights_message(vec![models[0].weight(name)])];
        for index in 0..max {
            let call = u64::try_from(index).unwrap() + 1;
            messages.push(begin_message(call, call, &graph_reading(&[0])));
            let next = models[(index + 1) % max].weight(name);
            messages.push(unload_message(&[0], vec![next], call + 1));
        }
        let last = u64::try_from(max).unwrap() + 1;
        messages.push(begin_message(last, last, &graph_reading(&[0])));
        let observations = observe_with_ram(messages);
        let found = reported_models(&observations)
            .iter()
            .map(|model| model.0.0)
            .max();
        assert_eq!(found, u32::try_from(max + 1).ok());
        let session = session(&observations);
        let last = ModelId(u32::try_from(max + 1).unwrap());
        assert_eq!(session.models(), [last]);
        // Everything about the model is reported again.
        let model = session.model(last).unwrap();
        let query = Piece::Tensor(model.find(name).unwrap());
        let file = session
            .current(last)
            .unwrap()
            .stats(&[query])
            .locations
            .file;
        assert!(file.unknown_bytes == 0 && file.not_in_ram_bytes > 0);
    }

    #[test]
    fn copy_of_two_equal_models_belongs_to_the_one_loaded_last() {
        let models = ["tie-one", "tie-two"].map(|name| TestModel::new("dense", name));
        let paths = models.each_ref().map(|m| m.generated.files[0].clone());
        // Other tests can open models with the same tensors in this process.
        let engine = Shell::new(&[]);
        for last in [0, 1] {
            let files = Files::new(engine.process(), &paths).unwrap();
            let mut observations = Vec::new();
            let mut reporter = Reporter::new(engine.process(), files, 1000, |observation| {
                observations.push(observation)
            });
            reporter.start(start(&[Source::Tensors]), 1000);
            for state in [LoadState::Loading, LoadState::Loaded] {
                reporter.report_load_state(last, state, 1000);
            }
            let weight = Weight {
                data: in_the_heap(engine.process()).data,
                buffer: Address(1),
                ..models[last].weight("blk.0.attn_q.weight")
            };
            reporter.handle(weights_message(vec![weight]), 2000);
            reporter.handle(begin_message(1, 1, &graph_reading(&[0])), 2000);
            let expected = reporter.models[&last].id;
            drop(reporter);
            let graphs = reported_graphs(&observations);
            let used: Vec<ModelId> = graphs.iter().map(|graph| graph.model).collect();
            assert_eq!(used, [expected]);
        }
    }

    /// The draft model consists of the first layer of the main model, and neither file is mapped.
    #[test]
    fn draft_model_can_be_a_part_of_the_main_model() {
        let dir = Directory::new("first-layer");
        let paths = ["main.gguf", "draft.gguf"].map(|name| dir.0.join(name));
        let layers = ["blk.0.attn_q.weight", "blk.1.attn_q.weight"];
        sparse_model_with(&paths[0], &layers.map(|name| (name, 64)));
        sparse_model_with(&paths[1], &[(layers[0], 64)]);
        let weight = |name: &str, buffer: u64| Weight {
            name: name.to_owned(),
            buffer: Address(buffer),
            ..in_the_heap(Process::current())
        };
        let main = layers.map(|name| weight(name, 1));
        let weights = [&main[..], &[weight(layers[0], 2)]].concat();
        for last in [0, 1] {
            let files = Files::new(Process::current(), &paths).unwrap();
            let mut observations = Vec::new();
            let mut reporter = Reporter::new(Process::current(), files, 1000, |observation| {
                observations.push(observation)
            });
            reporter.start(start(&[Source::Tensors]), 1000);
            for state in [LoadState::Loading, LoadState::Loaded] {
                reporter.report_load_state(last, state, 1000);
            }
            reporter.handle(weights_message(weights.clone()), 2000);
            reporter.handle(begin_message(1, 1, &graph_reading(&[0, 1])), 2000);
            reporter.handle(begin_message(2, 2, &graph_reading(&[2])), 2000);
            let expected = [0, 1].map(|model| reporter.models[&model].id);
            drop(reporter);
            let graphs = reported_graphs(&observations);
            let used: Vec<ModelId> = graphs.iter().map(|graph| graph.model).collect();
            assert_eq!(used, expected);
        }
    }

    /// The session only keeps the last unloaded models. It must forget the same ones as the
    /// reporter, or it would reject observations about the others.
    #[test]
    fn models_removed_at_the_same_time_are_all_reported_as_unloaded() {
        let name = "blk.0.attn_q.weight";
        let models: Vec<TestModel> = (0..MAX_UNLOADED_MODELS + 1)
            .map(|index| TestModel::new("dense", &format!("pair-{index}")))
            .collect();
        let weights = |models: &[TestModel]| models.iter().map(|m| m.weight(name)).collect();
        // The last two models are loaded at the same time, the others one after the other.
        let (alone, pair) = models.split_at(MAX_UNLOADED_MODELS - 1);
        let mut messages = vec![weights_message(weights(&alone[..1]))];
        for (index, call) in (1..alone.len()).zip(1..) {
            messages.push(begin_message(call, call, &graph_reading(&[0])));
            let next = weights(&alone[index..=index]);
            messages.push(unload_message(&[0], next, call + 1));
        }
        messages.push(begin_message(50, 50, &graph_reading(&[0])));
        messages.push(unload_message(&[0], weights(pair), 51));
        messages.push(begin_message(52, 52, &graph_reading(&[0])));
        messages.push(begin_message(53, 53, &graph_reading(&[1])));
        messages.push(unload_message(&[0, 1], Vec::new(), 54));
        let session = session(&observe(messages));
        // If no model is loaded, `models` returns the unloaded ones.
        assert_eq!(session.models().len(), MAX_UNLOADED_MODELS);
        let states = session
            .models()
            .into_iter()
            .map(|id| session.load_state(id));
        assert!(
            states
                .into_iter()
                .all(|state| state == Some(LoadState::Unloaded))
        );
    }

    #[test]
    fn reload_between_two_checks_drops_the_oldest_unloaded_model() {
        let dir = Directory::new("many");
        let path = |index| dir.0.join(format!("{index}.gguf"));
        let paths: Vec<PathBuf> = (0..MAX_UNLOADED_MODELS + 1).map(path).collect();
        let last = paths.len() - 1;
        for (index, path) in paths.iter().enumerate() {
            // Only the last model is small enough to be in the memory of the shell.
            sparse_model(path, if index == last { 64 } else { 1 << 30 });
        }
        let arguments = paths.iter().map(|path| path.to_str().unwrap());
        let mut shell = Shell::new(&arguments.collect::<Vec<_>>());
        let files = Files::new(shell.process(), &[]).unwrap();
        let mut observations = Vec::new();
        let mut reporter = Reporter::new(shell.process(), files, 0, |observation| {
            observations.push(observation)
        });
        reporter.poll(|| 0);
        for state in [LoadState::Unloaded, LoadState::Loaded] {
            reporter.report_load_state(last, state, 1);
        }
        // The engine loads the model that was unloaded first.
        shell.open(&[&paths[0]]);
        reporter.poll(|| 2_000_000_000);
        drop(reporter);
        assert_eq!(session(&observations).models().len(), 2);
    }

    #[test]
    fn many_models_on_the_command_line_are_accepted() {
        let dir = Directory::new("seventy");
        let path = |index| dir.0.join(format!("{index}.gguf"));
        let paths: Vec<PathBuf> = (0..70).map(path).collect();
        paths.iter().for_each(|path| sparse_model(path, 1 << 30));
        let arguments = paths.iter().map(|path| path.to_str().unwrap());
        let shell = Shell::new(&arguments.collect::<Vec<_>>());
        let mut files = Files::new(shell.process(), &[]).unwrap();
        files.scan(&shell.process().mappings().unwrap());
        assert_eq!(files.models.len(), 70);
        let mut observations = Vec::new();
        let mut reporter = Reporter::new(shell.process(), files, 1000, |observation| {
            observations.push(observation)
        });
        reporter.start(start(&[Source::Tensors]), 1000);
        reporter.poll(|| 1_000_001_000);
        drop(reporter);
        // The first observation is the start.
        let session = session(&observations[1..]);
        assert_eq!(session.models().len(), MAX_UNLOADED_MODELS);
    }

    /// Writes a sparse model file with a single tensor of this size.
    fn sparse_model(path: &Path, tensor_bytes: u64) {
        sparse_model_with(path, &[("output.weight", tensor_bytes)]);
    }

    /// Like `sparse_model`, with these tensors one after the other. Sizes must be multiples of 32.
    /// Returns the file offset of the first tensor.
    fn sparse_model_with(path: &Path, tensors: &[(&str, u64)]) -> u64 {
        sparse_file(path, None, tensors)
    }

    /// Like `sparse_model_with`, for a model with this architecture.
    fn sparse_file(path: &Path, architecture: Option<&str>, tensors: &[(&str, u64)]) -> u64 {
        const STRING: u32 = 8;
        let bytes = |number: usize| u64::try_from(number).unwrap().to_le_bytes();
        let text = |text: &str| [&bytes(text.len())[..], text.as_bytes()].concat();
        let mut header = [&b"GGUF"[..], &3_u32.to_le_bytes()].concat();
        header.extend(bytes(tensors.len()));
        // The metadata has at most this entry.
        header.extend(bytes(architecture.iter().len()));
        if let Some(architecture) = architecture {
            header.extend(text("general.architecture"));
            header.extend(STRING.to_le_bytes());
            header.extend(text(architecture));
        }
        let mut all: u64 = 0;
        for (name, tensor_bytes) in tensors {
            header.extend(text(name));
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

    /// Writes a model file with this many tensors. Returns the weights of an engine that has loaded
    /// each of them into a separate buffer.
    fn model_with_many_tensors(path: &Path, count: usize) -> Vec<Weight> {
        let names: Vec<String> = (0..count).map(|number| format!("t{number}")).collect();
        let tensors: Vec<(&str, u64)> = names.iter().map(|name| (name.as_str(), 32)).collect();
        sparse_model_with(path, &tensors);
        let weight = |(name, buffer): (String, u64)| Weight {
            name,
            ty: 0,
            size_bytes: 32,
            data: Address::NONE,
            memory: None,
            is_repacked: false,
            rows: 8,
            experts: 1,
            buffer: Address(buffer),
        };
        names.into_iter().zip(1..).map(weight).collect()
    }

    /// The tensor of a 64-byte sparse model, located in the heap of this process.
    fn in_the_heap(process: Process) -> Weight {
        let maps = process.mappings().unwrap();
        let heap = maps
            .iter()
            .find(|mapping| mapping.path == "[heap]")
            .unwrap();
        Weight {
            name: "output.weight".to_owned(),
            ty: 0,
            size_bytes: 64,
            data: heap.start,
            memory: Some(Memory::Cpu),
            is_repacked: false,
            rows: 2,
            experts: 1,
            buffer: Address::NONE,
        }
    }

    /// The result of a search that has read everything.
    fn found_in(buffers: Vec<Vec<Weight>>) -> SearchResult {
        SearchResult {
            buffers,
            is_complete: true,
        }
    }

    fn found_locations(observations: &[Observation]) -> Vec<FoundLocations> {
        let locations = |observation: &Observation| match observation {
            Observation::LocationsFound(locations) => Some(locations.clone()),
            _ => None,
        };
        observations.iter().filter_map(locations).collect()
    }

    #[test]
    fn failed_searches_are_retried_with_backoff_then_given_up() {
        let dir = Directory::new("idle");
        let path = dir.0.join("model.gguf");
        sparse_model(&path, 64);
        let shell = Shell::new(&["-m", path.to_str().unwrap()]);
        let files = Files::new(shell.process(), &[]).unwrap();
        let (search, searches) = channel();
        let mut observations = Vec::new();
        let reporter = Reporter::new(shell.process(), files, 0, |observation| {
            observations.push(observation)
        });
        let mut reporter = reporter.with_search(search);
        let mut addresses = Vec::new();
        for second in 0..100 {
            let now_ns = second * 1_000_000_000;
            reporter.poll(|| now_ns);
            for request in searches.try_iter() {
                let key = TensorKey {
                    name: "output.weight".to_owned(),
                    ty: 0,
                    size_bytes: 64,
                };
                let expected = SearchRequest {
                    required: vec![key],
                    ..SearchRequest::default()
                };
                assert_eq!(request, expected);
                addresses.push(second);
                // A check while the search is running must not start another one.
                reporter.poll(|| now_ns + 1);
                reporter.handle(Message::SearchResult(found_in(Vec::new())), now_ns);
            }
        }
        assert_eq!(addresses, [0, 1, 3, 7, 15, 31]);
        drop(reporter);
        assert_eq!(found_locations(&observations), []);
    }

    /// llama.cpp only loads the MTP layer with extra options.
    #[test]
    fn tensors_skipped_by_default_are_optional_in_a_search() {
        let dir = Directory::new("optional");
        let generated = tt_fixtures::model(&dir.0, "skipped-layer").unwrap();
        let files = Files::new(Process::current(), &generated.files).unwrap();
        let (search, searches) = channel();
        let reporter = Reporter::new(Process::current(), files, 0, |_| {});
        let mut reporter = reporter.with_search(search);
        reporter.start(start(&[Source::Tensors]), 0);
        reporter.search_if_due(0);
        let request = searches.try_recv().unwrap();
        let names = |keys: Vec<TensorKey>| {
            let names = keys.into_iter().map(|key| key.name);
            names.collect::<HashSet<String>>()
        };
        let expected = |is_loaded: bool| {
            let tensors = generated
                .tensors
                .iter()
                .filter(|tensor| tensor.is_loaded == is_loaded);
            tensors
                .map(|tensor| tensor.name.clone())
                .collect::<HashSet<_>>()
        };
        assert!(!expected(false).is_empty());
        assert_eq!(names(request.required), expected(true));
        assert_eq!(names(request.optional), expected(false));
    }

    #[test]
    fn search_uses_the_names_in_the_engine() {
        let dir = Directory::new("engine-names");
        let generated = tt_fixtures::model(&dir.0, "ollama-format").unwrap();
        let files = Files::new(Process::current(), &generated.files).unwrap();
        let (search, searches) = channel();
        let reporter = Reporter::new(Process::current(), files, 0, |_| {});
        let mut reporter = reporter.with_search(search);
        reporter.start(start(&[Source::Tensors]), 0);
        reporter.search_if_due(0);
        let keys = searches.try_recv().unwrap().required;
        let has = |name: &str| keys.iter().any(|key| key.name == name);
        assert!(has("blk.0.attn_output.weight") && !has("blk.0.attn_out.weight"));
    }

    /// The search finds one tensor that contains two tensors of the file.
    #[test]
    fn location_of_a_merged_tensor_applies_to_all_its_parts() {
        const NAMES: [&str; 2] = ["blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"];
        let test_model = TestModel::new("dense", "merged-search");
        let mut files = Files::new(Process::current(), &test_model.generated.files).unwrap();
        // The names in a GLM-OCR file, whose matrices Ollama merges.
        let mut table = files.models[0].model.table().clone();
        table.architecture = "glmocr".to_owned();
        files.models[0].model = Model::new(table).unwrap();
        let [gate, up] = NAMES.map(|name| files.models[0].model.find(name).unwrap());
        let size_bytes = NAMES.iter().map(|name| test_model.weight(name).size_bytes);
        let size_bytes = size_bytes.sum();
        let memory = vec![0_u8; usize::try_from(size_bytes).unwrap()];
        let merged = Weight {
            size_bytes,
            data: Address(u64::try_from(memory.as_ptr().addr()).unwrap()),
            ..test_model.weight(NAMES[1])
        };

        let (search, searches) = channel();
        let mut observations = Vec::new();
        let reporter = Reporter::new(Process::current(), files, 0, |observation| {
            observations.push(observation)
        });
        let mut reporter = reporter.with_search(search);
        reporter.start(start(&[Source::Tensors]), 0);
        reporter.search_if_due(0);
        let request = searches.try_recv().unwrap();
        let key = TensorKey {
            name: NAMES[1].to_owned(),
            ty: merged.ty,
            size_bytes,
        };
        assert!(request.merged.contains(&key) && !request.required.contains(&key));
        reporter.maps = reporter.process.mappings().unwrap();
        reporter.report_locations(found_in(vec![vec![merged]]), 0);
        drop(reporter);
        let mut expected = vec![(gate, Location::Copied), (up, Location::Copied)];
        expected.sort_unstable_by_key(|(tensor, _)| *tensor);
        assert_eq!(found_locations(&observations)[0].tensors, expected);
    }

    enum CacheStep {
        /// The graph of a long pass contains the expert tensor itself.
        LongPass,
        /// The graph only contains the expert tensor in the cache.
        ShortPass,
        /// The CPU computes some of the experts, so the graph contains both.
        SharedPass,
        /// The search finds the expert tensor in main memory.
        Search,
        Reload,
    }

    /// Runs the steps with an expert tensor that the engine has copied from the file, and a norm that
    /// every pass uses. Returns the locations of the expert tensor in each reported graph, and the
    /// graphs of the passes.
    fn run_with_expert_cache(
        test: &str,
        steps: &[CacheStep],
    ) -> (Vec<Vec<Location>>, Vec<GraphId>) {
        let dir = Directory::new(test);
        let generated = tt_fixtures::model(&dir.0, "experts").unwrap();
        // Other tests in this process use the same model.
        let mut engine = Mapper::start(&generated.files[0], &[]).unwrap();
        engine.close_file().unwrap();
        let process = Process(i32::try_from(engine.pid()).unwrap());
        let copied = |name: &str| {
            let is_it = |tensor: &&GeneratedTensor| tensor.name == name;
            let tensor = generated.tensors.iter().find(is_it).unwrap();
            Weight {
                name: tensor.name.clone(),
                ty: tensor.type_number,
                size_bytes: tensor.size_bytes,
                ..in_the_heap(process)
            }
        };
        let original = copied("blk.0.ffn_up_exps.weight");
        let norm = copied("output_norm.weight");
        let cached = Weight {
            data: Address::NONE,
            memory: Some(Memory::ExpertCache),
            ..original.clone()
        };
        let piece = (original.data, original.size_bytes);
        let graph = |weights: &[usize]| Graph {
            selections: vec![Selection {
                ids: vec![Address(0x10)],
                is_grouped: false,
                undivided_ids: None,
                weight: WeightId(weights[0]),
                used_per_token: 3,
                experts: 8,
                tokens: 1,
                matrices: None,
                uses_gpu: false,
                is_traceable: true,
                cache: CacheUse::None,
            }],
            reads: [(WeightId(2), Access::Whole)]
                .into_iter()
                .chain(weights.iter().map(|at| (WeightId(*at), Access::Experts)))
                .collect(),
            uses_expert_cache: weights.contains(&1),
            ..graph_reading(&[])
        };

        let files = Files::new(process, &generated.files).unwrap();
        let (search, searches) = channel();
        let (queries, query_receiver) = channel();
        let ram = RamTracker::new(PageSize::new(4096).unwrap(), queries);
        let tracer = TestTracer::since(1000);
        let mut observations = Vec::new();
        let reporter = Reporter::new(process, files, 1000, |observation| {
            observations.push(observation)
        });
        let mut reporter = reporter.with_search(search).with_ram(ram, &tracer);
        reporter.start(start(&[Source::Tensors, Source::Ram]), 1000);
        let weights = || vec![original.clone(), cached.clone(), norm.clone()];
        reporter.handle(weights_message(weights()), 1000);
        for (step, call) in steps.iter().zip(1..) {
            let weights_read: &[usize] = match step {
                CacheStep::LongPass => &[0],
                CacheStep::ShortPass => &[1],
                CacheStep::SharedPass => &[1, 0],
                CacheStep::Search => {
                    reporter.search_if_due(1000 + call);
                    assert_eq!(searches.try_iter().count(), 1, "a search is needed");
                    let found = found_in(vec![vec![original.clone()]]);
                    reporter.report_locations(found, 1000 + call);
                    continue;
                }
                CacheStep::Reload => {
                    reporter.handle(unload_message(&[0, 1, 2], weights(), call), 1000 + call);
                    continue;
                }
            };
            reporter.handle(begin_message(call, 1, &graph(weights_read)), 1000 + call);
        }
        let is_known = !reporter.models[&0].graph_info.lacks_originals;
        reporter.search_if_due(2000);
        assert_eq!(searches.try_iter().count(), usize::from(!is_known));
        drop(reporter);
        let queried = query_receiver.try_iter().any(|query| match query {
            RamQuery::Copies { pieces, .. } => pieces.contains(&piece),
            RamQuery::Pages { .. } => false,
        });
        assert!(queried, "the copy isn't checked");

        let graphs = reported_graphs(&observations).into_iter().map(|graph| {
            assert_eq!(graph.matched, 2);
            let reads = graph.reads.iter();
            let of_experts = reads.filter(|read| read.access == Access::Experts);
            of_experts.map(|read| read.location).collect()
        });
        let graph_of_pass = |observation: &Observation| match observation {
            Observation::PassBegan(pass) => Some(pass.graph),
            _ => None,
        };
        let passes = observations.iter().filter_map(graph_of_pass).collect();
        (graphs.collect(), passes)
    }

    #[test]
    fn experts_in_the_cache_have_the_location_of_the_original() {
        use CacheStep::{LongPass, Reload, Search, SharedPass, ShortPass};
        let (copied, unknown) = (vec![Location::Copied], vec![Location::Unknown]);
        let graphs = |numbers: &[u32]| numbers.iter().copied().map(GraphId).collect::<Vec<_>>();

        let after_search = run_with_expert_cache("cache-1", &[Search, ShortPass]);
        assert_eq!(after_search, (vec![copied.clone()], graphs(&[1])));

        let steps = [ShortPass, Search, ShortPass];
        let before_search = run_with_expert_cache("cache-2", &steps);
        let expected = vec![unknown.clone(), copied.clone()];
        assert_eq!(before_search, (expected, graphs(&[1, 2])));

        let after_long_pass = run_with_expert_cache("cache-3", &[LongPass, ShortPass]);
        let expected = vec![copied.clone(), copied.clone()];
        assert_eq!(after_long_pass, (expected, graphs(&[1, 2])));

        let shared = run_with_expert_cache("cache-4", &[SharedPass, ShortPass]);
        assert_eq!(shared, (vec![copied.clone()], graphs(&[1, 1])));

        // The engine can have allocated the tensor at another address.
        let reloaded = run_with_expert_cache("cache-5", &[LongPass, Reload, ShortPass]);
        assert_eq!(reloaded, (vec![copied, unknown], graphs(&[1, 2])));
    }

    #[test]
    fn search_result_is_discarded_if_a_model_was_reloaded_meanwhile() {
        let dir = Directory::new("found");
        let path = dir.0.join("model.gguf");
        sparse_model(&path, 64);
        let mut shell = Shell::new(&["-m", path.to_str().unwrap()]);
        let files = Files::new(shell.process(), &[]).unwrap();
        let (search, searches) = channel();
        let weight = in_the_heap(shell.process());
        let found = || Message::SearchResult(found_in(vec![vec![weight.clone()]]));
        let mut observations = Vec::new();
        let reporter = Reporter::new(shell.process(), files, 0, |observation| {
            observations.push(observation)
        });
        let mut reporter = reporter.with_search(search);
        let searches_at = |reporter: &mut Reporter<'_, _>, at_ms: u64| {
            reporter.poll(|| at_ms * 1_000_000);
            searches.try_iter().count()
        };
        assert_eq!(searches_at(&mut reporter, 0), 1);
        // The engine starts to reload the model before the result arrives.
        shell.open(&[&path]);
        reporter.handle(found(), 50_000_000);
        assert_eq!(searches_at(&mut reporter, 1050), 0, "still loading");
        shell.open(&[]);
        assert_eq!(searches_at(&mut reporter, 1100), 0);
        assert_eq!(
            searches_at(&mut reporter, 1150),
            0,
            "waits for the warm-up pass"
        );
        assert_eq!(searches_at(&mut reporter, 2150), 1);
        // This time the reload is complete before the result arrives.
        shell.open(&[&path]);
        assert_eq!(searches_at(&mut reporter, 3150), 0);
        shell.open(&[]);
        assert_eq!(searches_at(&mut reporter, 3200), 0);
        reporter.handle(found(), 3_250_000_000);
        assert_eq!(searches_at(&mut reporter, 4250), 1);
        reporter.handle(found(), 4_300_000_000);
        assert_eq!(searches_at(&mut reporter, 9000), 0, "already found");

        // After the next reload a compute graph arrives in time, so no search is needed.
        shell.open(&[&path]);
        assert_eq!(searches_at(&mut reporter, 10_000), 0);
        shell.open(&[]);
        assert_eq!(searches_at(&mut reporter, 10_050), 0);
        assert_eq!(searches_at(&mut reporter, 10_100), 0);
        reporter.handle(weights_message(vec![weight.clone()]), 10_150_000_000);
        let began = Message::Began {
            call: 1,
            at_ns: 10_150_000_000,
            scheduler: Address(1),
            context: context(1),
            graph: Arc::new(graph_reading(&[0])),
        };
        reporter.handle(began, 10_150_000_000);
        assert_eq!(searches_at(&mut reporter, 12_000), 0);
        drop(reporter);
        let expected = FoundLocations {
            model: ModelId(1),
            at: Time(4_300_000_000),
            tensors: vec![(TensorId(0), Location::Copied)],
        };
        assert_eq!(found_locations(&observations), [expected]);
        assert_eq!(reported_graphs(&observations).len(), 1);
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
            let mapped = FileMapping::new(&File::open(&paths[i]).unwrap(), size).unwrap();
            (mapped, first)
        };
        let mapped = [of_model(0), of_model(1)];
        let memory = Box::new(0_u8);
        let copy = |name: &str| Weight {
            name: name.to_owned(),
            ty: 0,
            size_bytes: 8288,
            data: Address(u64::try_from((&raw const *memory).addr()).unwrap()),
            memory: Some(Memory::Cpu),
            is_repacked: false,
            rows: 1,
            experts: 1,
            buffer: Address::NONE,
        };
        let in_file = |i: usize| Weight {
            data: mapped[i].0.address().plus(mapped[i].1),
            ..copy("same")
        };
        // The locations reported for these buffers, by model number.
        let locations = |is_unloaded: bool, buffers: Vec<Vec<Weight>>| {
            let mut observations = Vec::new();
            let files = Files::new(Process::current(), &paths).unwrap();
            let mut reporter = Reporter::new(Process::current(), files, 0, |observation| {
                observations.push(observation)
            });
            reporter.start(start(&[Source::Tensors]), 0);
            reporter.maps = reporter.process.mappings().unwrap();
            if is_unloaded {
                let main = reporter.models.get_mut(&0).unwrap();
                main.load.set(LoadState::Unloaded);
            }
            reporter.report_locations(found_in(buffers), 0);
            drop(reporter);
            let results = found_locations(&observations).into_iter();
            results
                .map(|found| (found.model.0, found.tensors))
                .collect::<Vec<_>>()
        };
        let with_ids = |locations: &[(u32, Location)]| {
            let locations = locations
                .iter()
                .map(|(number, location)| (TensorId(*number), *location));
            locations.collect::<Vec<_>>()
        };
        let one = || vec![copy("same")];
        assert_eq!(locations(false, vec![one()]), [], "matches both models");
        assert_eq!(
            locations(true, vec![one()]),
            [(2, with_ids(&[(0, Location::Copied)]))]
        );
        let both = vec![vec![copy("same"), copy("own")], vec![in_file(1)]];
        let expected = [
            (1, with_ids(&[(0, Location::Copied), (1, Location::Copied)])),
            (2, with_ids(&[(0, Location::File)])),
        ];
        assert_eq!(locations(false, both), expected);
        // Data in the other model's file has an unknown location.
        let other_file = vec![vec![in_file(0), in_file(1), copy("own")]];
        let expected = [
            (0, Location::File),
            (0, Location::Unknown),
            (1, Location::Copied),
        ];
        assert_eq!(locations(false, other_file), [(1, with_ids(&expected))]);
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
        let mapped = FileMapping::new(&File::open(&path).unwrap(), size).unwrap();
        let memory = [Box::new(0_u8), Box::new(0_u8)];
        let own = |index: &u8| Address(u64::try_from((&raw const *index).addr()).unwrap());
        let weight = |index: usize, data: Address| Weight {
            name: names[index].to_owned(),
            ty: 0,
            size_bytes: 8224,
            data,
            memory: Some(Memory::Cpu),
            is_repacked: index == 3,
            rows: 1,
            experts: 1,
            buffer: Address::NONE,
        };
        let in_file = |number: u64| mapped.address().plus(first + 8224 * number);

        let files = Files::new(Process::current(), &[path]).unwrap();
        let (queries, query_receiver) = channel();
        let ram = RamTracker::new(PageSize::new(4096).unwrap(), queries);
        let mut observations = Vec::new();
        let reporter = Reporter::new(Process::current(), files, 1000, |observation| {
            observations.push(observation)
        });
        let tracer = TestTracer::since(1000);
        let mut reporter = reporter.with_ram(ram, &tracer);
        reporter.start(start(&[Source::Tensors, Source::Ram]), 1000);
        reporter.handle(weights_message(vec![weight(2, in_file(2))]), 1000);
        reporter.handle(begin_message(1, 1, &graph_reading(&[0])), 1000);
        let copies = [weight(3, own(&memory[0])), weight(4, own(&memory[1]))];
        let pieces: Vec<_> = copies
            .iter()
            .map(|weight| (weight.data, weight.size_bytes))
            .collect();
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
        let unmapped = vec![weight(5, Address(16))];
        let buffers = vec![of_file, vec![converted], twice, unmapped];
        reporter.report_locations(found_in(buffers), 5000);
        let copies_query = |query| match query {
            RamQuery::Copies { pieces, .. } => Some(pieces),
            RamQuery::Pages { .. } => None,
        };
        let queried = query_receiver.try_iter().find_map(copies_query).unwrap();
        assert_eq!(queried, [pieces[0], pieces[1], pieces[1]]);
        // A second result must not be reported again.
        reporter.report_locations(found_in(vec![vec![weight(0, in_file(0))]]), 6000);
        drop(reporter);
        let expected = [
            (0, Location::File),
            (0, Location::Copied),
            (3, Location::Repacked),
            (4, Location::Copied),
            (5, Location::Unknown),
        ];
        let expected = FoundLocations {
            model: ModelId(1),
            at: Time(4000),
            tensors: expected
                .map(|(number, location)| (TensorId(number), location))
                .to_vec(),
        };
        assert_eq!(found_locations(&observations), [expected]);
    }

    /// What the engine does between two checks, which are 50 ms apart.
    enum Step {
        Opens,
        Closes,
        /// Runs a pass that began this many milliseconds after the first check.
        Computes(u64),
        /// The same, but the pass is skipped, because the events of a later one came first.
        ComputesTooLate(u64),
        /// Does nothing for a while.
        Waits(Duration),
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
            name: "output.weight".to_owned(),
            ty: 0,
            size_bytes: tensor_bytes,
            data: Address(0),
            memory: None,
            is_repacked: false,
            rows: 1,
            experts: 1,
            buffer: Address::NONE,
        };
        let graph = Arc::new(graph_reading(&[0]));
        let (mut observations, now_ns, mut pause) = (Vec::new(), Cell::new(0), Duration::ZERO);
        let mut reporter = Reporter::new(shell.process(), files, 0, |observation| {
            observations.push(observation)
        });
        reporter.handle(weights_message(vec![weight]), 0);
        for (step, call) in steps.iter().zip(1..) {
            match step {
                Step::Opens => shell.open(&[&path]),
                Step::Closes => shell.open(&[]),
                Step::Computes(at_ms) | Step::ComputesTooLate(at_ms) => {
                    let is_late = matches!(step, Step::ComputesTooLate(_));
                    let began = Message::Began {
                        call: if is_late { 0 } else { call },
                        at_ns: at_ms * 1_000_000,
                        scheduler: Address(1),
                        context: context(1),
                        graph: graph.clone(),
                    };
                    reporter.handle(began, now_ns.get());
                }
                Step::Waits(time) => now_ns.set(now_ns.get() + nanoseconds(*time)),
                Step::Ends => shell.end(),
            }
            pause = reporter.poll(|| now_ns.get());
            now_ns.set(now_ns.get() + 50_000_000);
        }
        drop(reporter);
        session(&observations);
        let in_ms = load_changes(&observations).into_iter();
        let in_ms = in_ms.map(|(number, what, at)| (number, what, at / 1_000_000));
        (in_ms.collect(), pause)
    }

    #[test]
    fn model_is_loaded_once_its_file_stays_closed() {
        use Step::{Closes, Opens, Waits};
        let mut steps = vec![Closes, Opens, Closes, Opens, Opens, Closes, Closes];
        let expected = [(1, "found", 0), (1, "loading", 50), (1, "loaded", 300)];
        // The engine can load a draft model or an encoder next.
        let (changes, pause) = run_steps("load", 64, &steps);
        assert_eq!((changes, pause), (expected.to_vec(), FAST_CHECK_INTERVAL));
        steps.push(Waits(NEXT_LOAD_TIME));
        let (changes, pause) = run_steps("load", 64, &steps);
        assert_eq!((changes, pause), (expected.to_vec(), CHECK_INTERVAL));
    }

    /// A program without ggml may keep the file open, so its model counts as loaded from the start.
    #[test]
    fn model_is_reported_as_loaded_when_an_unknown_engine_closes_its_file() {
        let dir = Directory::new("closes");
        let path = tt_fixtures::model(&dir.0, "dense").unwrap().files[0].clone();
        let mut engine = Mapper::start(&path, &[]).unwrap();
        let process = Process(i32::try_from(engine.pid()).unwrap());
        let mut files = Files::new(process, &[]).unwrap();
        files.may_stay_open = true;
        let observations = RefCell::new(Vec::new());
        let report = |observation| observations.borrow_mut().push(observation);
        let mut reporter = Reporter::new(process, files, 0, report);
        for second in 0..5 {
            if second == 2 {
                engine.close_file().unwrap();
            }
            reporter.poll(|| second * 1_000_000_000);
        }
        let expected = [(1, "found", 0), (1, "loaded", 2_000_000_000)];
        assert_eq!(load_changes(&observations.borrow()), expected);
    }

    /// The shell uses far less memory than the model needs, so it can't have a copy.
    #[test]
    fn model_larger_than_the_engine_is_reported_as_unloaded() {
        let mut steps = vec![Step::Closes, Step::Opens];
        steps.extend((0..21).map(|_| Step::Closes));
        let (changes, pause) = run_steps("no-load", 1 << 30, &steps);
        let expected = [
            (1, "found", 0),
            (1, "gone", 0),
            (1, "loading", 50),
            (1, "gone", 1100),
        ];
        assert_eq!((changes, pause), (expected.to_vec(), FAST_CHECK_INTERVAL));
    }

    /// The kernel frees the memory of an exiting process first, which looks like an unload.
    #[test]
    fn exiting_engine_does_not_report_unloaded_models() {
        let mut steps = vec![Step::Closes, Step::Computes(40)];
        steps.extend((0..21).map(|_| Step::Ends));
        let (changes, _) = run_steps("ends", 64, &steps);
        assert_eq!(changes, [(1, "found", 0)]);
    }

    /// An engine can have many model files on its command line and load none of them.
    #[test]
    fn forgotten_model_is_reported_again_only_when_it_loads() {
        let dir = Directory::new("offered");
        let path = |index: usize| dir.0.join(index.to_string());
        let paths: Vec<PathBuf> = (0..MAX_UNLOADED_MODELS + 2).map(path).collect();
        paths.iter().for_each(|path| sparse_model(path, 1 << 30));
        let arguments = paths.iter().map(|path| path.to_str().unwrap());
        let mut shell = Shell::new(&arguments.collect::<Vec<_>>());
        let files = Files::new(shell.process(), &[]).unwrap();
        let mut observations = Vec::new();
        let mut reporter = Reporter::new(shell.process(), files, 0, |observation| {
            observations.push(observation)
        });
        reporter.poll(|| 0);
        reporter.poll(|| 1_000_000_000);
        shell.open(&[&paths[0]]);
        reporter.poll(|| 2_000_000_000);
        drop(reporter);
        let last = u32::try_from(paths.len()).unwrap() + 1;
        let changes = load_changes(&observations);
        assert_eq!(changes.len(), 2 * paths.len() + 2);
        let expected = [
            (last, "found", 2_000_000_000),
            (last, "loading", 2_000_000_000),
        ];
        assert_eq!(changes[2 * paths.len()..], expected);
    }

    /// Accessed bits are only checked while a model is loaded, and only in its current files.
    #[test]
    fn accessed_bits_are_requested_when_the_loaded_models_change() {
        let dir = Directory::new("accessed-bits");
        let [first, second] = ["first", "second"].map(|name| dir.0.join(name));
        let page = PageSize::new(4096).unwrap();
        sparse_model(&first, 4 * page.bytes());
        sparse_model(&second, 64);
        let inode = |path: &Path| Some(fs::metadata(path).unwrap().ino());
        let mut shell = Shell::new(&[first.to_str().unwrap()]);
        let files = Files::new(shell.process(), &[]).unwrap();
        let (sender, requests) = channel();
        let observations = RefCell::new(Vec::new());
        let report = |observation| observations.borrow_mut().push(observation);
        let reporter = Reporter::new(shell.process(), files, 0, report);
        let accesses = AccessTracker::new(page, page, sender);
        let mut reporter = reporter.with_accessed_bits(accesses);
        let mut now_ns = 0;
        let mut poll = |reporter: &mut Reporter<'_, _>| {
            // A load ends when the file stays closed for a while.
            for _ in 0..10 {
                now_ns += 1_000_000_000;
                reporter.poll(|| now_ns);
            }
            let requests = requests.try_iter().map(|request| {
                let files = request.files.iter();
                let files = files.map(|file| file.as_ref().map(|file| file.inode));
                let pages = request.pages.iter().map(|page| (page.file, page.page));
                (
                    request.id,
                    files.collect::<Vec<_>>(),
                    pages.collect::<Vec<_>>(),
                )
            });
            requests.collect::<Vec<_>>()
        };
        let window = |request, accesses: &[PageAccess]| {
            Message::CheckResult(CheckResult::Window(CheckedWindow {
                request,
                start_ns: 2000,
                end_ns: 3000,
                accesses: accesses.to_vec(),
            }))
        };
        let (yes, no) = (PageAccess::Accessed, PageAccess::NotSeen);
        // The models that were reported as accessed, and their tensors.
        let accessed = || {
            let observations = observations.take().into_iter();
            let windows = observations.filter_map(|observation| match observation {
                Observation::Accessed(window) => {
                    assert_eq!((window.start, window.end), (Time(2000), Time(3000)));
                    Some((window.model.0, window.accessed.tensors))
                }
                _ => None,
            });
            windows.collect::<Vec<_>>()
        };

        let found = poll(&mut reporter);
        assert_eq!(found, [(1, vec![inode(&first)], vec![(0, 2)])]);
        reporter.handle(window(1, &[yes]), 0);
        assert_eq!(accessed(), [(1, vec![TensorId(0)])]);

        shell.open(&[&second]);
        assert_eq!(poll(&mut reporter), [], "the second model isn't loaded yet");
        shell.open(&[]);
        let both = vec![inode(&first), inode(&second)];
        let pages = vec![(0, 2), (1, 0)];
        assert_eq!(poll(&mut reporter), [(2, both, pages.clone())]);
        // A result for the previous request.
        reporter.handle(window(1, &[yes]), 0);
        assert_eq!(accessed(), []);
        reporter.handle(window(2, &[no, yes]), 0);
        assert_eq!(accessed(), [(1, vec![]), (2, vec![TensorId(0)])]);

        // The engine still has a copy of the first model, but its file now contains something else.
        fs::write(&first, "no model").unwrap();
        let expected = (3, vec![None, inode(&second)], pages);
        assert_eq!(poll(&mut reporter), [expected]);
        reporter.report_load_state(0, LoadState::Unloaded, 0);
        // The next request is sent by the next poll. Until then, there are results for both models.
        reporter.handle(window(3, &[yes, yes]), 0);
        assert_eq!(accessed(), [(2, vec![TensorId(0)])]);
        let expected = (4, vec![inode(&second)], vec![(0, 0)]);
        assert_eq!(poll(&mut reporter), [expected]);

        let failed = CheckResult::Failed(Reason::NeedsRoot);
        reporter.handle(Message::CheckResult(failed), 0);
        let state = SourceState::Unavailable(Reason::NeedsRoot);
        let changes = source_changes(&observations.take());
        assert_eq!(changes, [(Source::Accessed, state)]);
        reporter.report_load_state(1, LoadState::Unloaded, 0);
        assert_eq!(poll(&mut reporter), []);
    }

    /// The pass began before the model was loaded again. Only a later pass shows that loading has
    /// finished, even if it computes the same graph.
    #[test]
    fn late_message_about_a_pass_does_not_end_a_load() {
        use Step::{Closes, Computes, Opens};
        let late = [Closes, Opens, Computes(40), Closes, Closes];
        let expected = [(1, "found", 0), (1, "loading", 50)];
        let (changes, pause) = run_steps("late", 64, &late[..3]);
        assert_eq!((changes, pause), (expected.to_vec(), FAST_CHECK_INTERVAL));
        let (changes, _) = run_steps("late", 64, &late);
        assert_eq!(changes.last(), Some(&(1, "loaded", 200)));

        let after_it = [Closes, Opens, Computes(40), Computes(120), Closes, Closes];
        let (changes, pause) = run_steps("late", 64, &after_it);
        assert_eq!((changes, pause), (expected.to_vec(), CHECK_INTERVAL));
    }

    /// The session doesn't see a skipped pass, so the model is still unloaded for it. If the reporter
    /// marked the model as loaded, it would report the unload a second time, which the session rejects.
    #[test]
    fn skipped_pass_does_not_mark_its_model_as_loaded() {
        let mut steps = vec![Step::Closes];
        for compute in [Step::Computes(40), Step::ComputesTooLate(1_090)] {
            steps.push(compute);
            // The next check of the loaded models is due after a second.
            steps.extend((0..20).map(|_| Step::Closes));
        }
        let (changes, _) = run_steps("skipped", 1 << 30, &steps);
        assert_eq!(
            changes,
            [(1, "found", 0), (1, "gone", 0), (1, "gone", 1_000)]
        );
    }

    /// The session rejects tensor locations of a model that wasn't reported as loaded.
    #[test]
    fn search_after_a_skipped_pass_waits_until_the_model_is_loaded() {
        let dir = Directory::new("skipped_search");
        let generated = tt_fixtures::model(&dir.0, "experts").unwrap();
        // Other tests in this process use the same model.
        let mut engine = Mapper::start(&generated.files[0], &[]).unwrap();
        engine.close_file().unwrap();
        let process = Process(i32::try_from(engine.pid()).unwrap());
        let mut tensors = generated.tensors.iter();
        let gate = tensors.find(|tensor| tensor.name == "blk.0.ffn_gate_exps.weight");
        let gate = gate.unwrap();
        let gate = Weight {
            name: gate.name.clone(),
            ty: gate.type_number,
            size_bytes: gate.size_bytes,
            ..in_the_heap(process)
        };
        let files = Files::new(process, &generated.files).unwrap();
        let (search, searches) = channel();
        let mut observations = Vec::new();
        let reporter = Reporter::new(process, files, 0, |observation| {
            observations.push(observation)
        });
        let mut reporter = reporter.with_search(search);
        let skipped = graph_reading_by_row_and_by_expert();
        for message in [
            weights_message(vec![gate.clone()]),
            begin_message(1, 1, &graph_reading(&[0])),
            unload_message(&[0], vec![gate.clone()], 2),
            begin_message(3, 1, &skipped),
        ] {
            reporter.handle(message, 1003);
        }
        for second in 1..4 {
            let now_ns = second * 1_000_000_000;
            reporter.poll(|| now_ns);
            for _ in searches.try_iter() {
                let found = found_in(vec![vec![gate.clone()]]);
                reporter.handle(Message::SearchResult(found), now_ns);
            }
        }
        drop(reporter);
        session(&observations);
        // The first check finds that the file is mapped.
        let changes = [
            (1, "found", 1001),
            (1, "gone", 1002),
            (1, "loaded", 1_000_000_000),
        ];
        assert_eq!(load_changes(&observations), changes);
        assert_eq!(found_locations(&observations).len(), 1);
    }

    /// The start of a session in which these sources are available.
    fn start(sources: &[Source]) -> Start {
        let working = |source: &Source| (*source, SourceState::Working);
        Start {
            version: "0".to_owned(),
            date: None,
            is_synthetic: true,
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
        let mut model = TestModel::new("dense", "other");
        let files = Files::new(Process::current(), &model.generated.files).unwrap();
        let mut bytes = fs::read(&model.generated.files[0]).unwrap();
        bytes[..4].fill(0);
        let other = std::env::current_exe().unwrap().with_file_name("other.bin");
        fs::write(&other, &bytes).unwrap();
        model.mapping = FileMapping::new(&File::open(&other).unwrap(), bytes.len()).unwrap();
        fs::remove_file(&other).unwrap();

        let (queries, _questions) = channel();
        let ram = RamTracker::new(PageSize::new(4096).unwrap(), queries);
        let mut observations = Vec::new();
        let report = |observation| observations.push(observation);
        let reporter = Reporter::new(Process::current(), files, 1000, report);
        let tracer = TestTracer::since(2000);
        let mut reporter = reporter.with_ram(ram, &tracer);
        reporter.start(start(&[Source::Tensors, Source::Ram, Source::Disk]), 1000);
        for message in [
            weights_message(vec![model.weight("blk.0.attn_q.weight")]),
            begin_message(1, 1, &graph_reading(&[0])),
            begin_message(2, 1, &graph_reading(&[0])),
        ] {
            reporter.handle(message, 2000);
        }
        assert!(reporter.passes.is_empty());
        drop(reporter);

        let state = SourceState::Unavailable(Reason::OtherFile("other.bin".to_owned()));
        let expected = [Source::Ram, Source::Disk].map(|source| (source, state.clone()));
        assert_eq!(source_changes(&observations), expected);
        // Tensors and passes are still reported.
        let locations = reported_graphs(&observations)
            .iter()
            .map(|graph| graph.reads[0].location)
            .collect();
        let passes = observations
            .iter()
            .filter(|observation| matches!(observation, Observation::PassBegan(_)));
        assert_eq!((locations, passes.count()), (vec![Location::Unknown], 2));
    }

    /// The reported state changes of the sources.
    fn source_changes(observations: &[Observation]) -> Vec<(Source, SourceState)> {
        let change = |observation: &Observation| match observation {
            Observation::SourceChanged { source, state, .. } => Some((*source, state.clone())),
            _ => None,
        };
        observations.iter().filter_map(change).collect()
    }

    /// The page cache activity of an interval in which these calls ran.
    fn interval_message(ended_ns: u64, calls: &[u64], files: Vec<FileEvents>) -> Message {
        Message::Interval {
            pages: PageInterval {
                ended_ns,
                files,
                ..PageInterval::default()
            },
            calls: calls.to_vec(),
            has_unknown_calls: false,
            other_bytes: 0,
        }
    }

    /// The reported intervals: end, passes, and whether some of the reads may have another cause.
    fn reported_intervals(observations: &[Observation]) -> Vec<(u64, Vec<CallId>, bool)> {
        let interval = |observation: &Observation| match observation {
            Observation::Disk(interval) => {
                Some((interval.end.0, interval.calls.clone(), interval.uncertain))
            }
            _ => None,
        };
        observations.iter().filter_map(interval).collect()
    }

    /// The engine has no model at first.
    #[test]
    fn page_tracing_starts_when_a_model_is_found_later() {
        let test_model = TestModel::new("aligned-4096", "found-later");
        let (queries, query_receiver) = channel();
        let ram = RamTracker::new(PageSize::new(4096).unwrap(), queries);
        let observations = RefCell::new(Vec::new());
        let files = Files::new(Process::current(), &[]).unwrap();
        let report = |observation| observations.borrow_mut().push(observation);
        let tracer = TestTracer::since(3000);
        let mut reporter =
            Reporter::new(Process::current(), files, 1000, report).with_ram(ram, &tracer);
        reporter.start(start(&[Source::Tensors, Source::Ram, Source::Disk]), 1000);
        let graph = graph_reading(&[0]);
        let query = "blk.0.attn_q.weight";
        reporter.handle(weights_message(vec![test_model.weight(query)]), 2900);
        // This pass begins at 1001, before the files are traced.
        reporter.handle(begin_message(1, 1, &graph), 3000);

        // The first query was sent before the model was found, so it covers no pages. The next one
        // covers all of them.
        let answer = |reporter: &mut Reporter<'_, _>| {
            let Ok(RamQuery::Pages { blocks, .. }) = query_receiver.try_recv() else {
                panic!("expected a query about pages");
            };
            let count = blocks.len();
            let nothing = blocks
                .into_iter()
                .map(|at| (at, [QueriedPages::default(); 64]));
            reporter.handle(
                Message::RamResult(RamResult::Pages(nothing.collect())),
                3000,
            );
            reporter.handle(Message::IntervalsFlushed, 3000);
            count
        };
        let is_known = || {
            let observations = observations.borrow();
            observations
                .iter()
                .any(|observation| matches!(observation, Observation::Ram(_)))
        };
        assert_eq!((answer(&mut reporter), is_known()), (0, false));
        assert!(answer(&mut reporter) > 0 && is_known());

        // The first interval ended before the model's files were traced.
        reporter.handle(interval_message(2999, &[1], Vec::new()), 4000);
        let read = test_model.reads(query, &reporter.files);
        reporter.handle(interval_message(4000, &[1], read.clone()), 4000);
        reporter.handle(begin_message(3500, 1, &graph), 4500);
        reporter.handle(interval_message(5000, &[3500], read), 5000);
        drop(reporter);

        let observations = observations.into_inner();
        let read_ahead = observations
            .iter()
            .find_map(|observation| match observation {
                Observation::ModelFound {
                    read_ahead_bytes, ..
                } => Some(*read_ahead_bytes),
                _ => None,
            });
        assert_eq!(read_ahead, Some(Some(8192)));
        // Some reads of the first pass were missed, so no interval lists it.
        let expected = [(3000, vec![], true), (4000, vec![CallId(3500)], false)];
        assert_eq!(reported_intervals(&observations), expected);
        assert_eq!(source_changes(&observations), []);
        let mut session = Session::new(1 << 20);
        for observation in observations {
            session.observe(observation).unwrap();
        }
    }

    #[test]
    fn failed_page_tracing_disables_ram_and_disk_sources() {
        let model = TestModel::new("dense", "refused");
        let ram = RamTracker::new(PageSize::new(4096).unwrap(), channel().0);
        let mut observations = Vec::new();
        let files = Files::new(Process::current(), &[]).unwrap();
        let reason = Reason::KernelRejected("no more programs".to_owned());
        let tracer = TestTracer {
            added: Err(reason.clone()),
            ..TestTracer::since(0)
        };
        let reporter = Reporter::new(Process::current(), files, 1000, |observation| {
            observations.push(observation)
        });
        let mut reporter = reporter.with_ram(ram, &tracer);
        reporter.start(start(&[Source::Tensors, Source::Ram, Source::Disk]), 1000);
        reporter.handle(
            weights_message(vec![model.weight("blk.0.attn_q.weight")]),
            1000,
        );
        reporter.handle(begin_message(1, 1, &graph_reading(&[0])), 1000);
        assert!(reporter.passes.is_empty());
        drop(reporter);
        let unavailable = |source| (source, SourceState::Unavailable(reason.clone()));
        assert_eq!(
            source_changes(&observations),
            [Source::Ram, Source::Disk].map(unavailable)
        );
        assert_eq!(reported_models(&observations).len(), 1);
    }

    /// The disk source is unavailable while all models are on a RAM-backed file system.
    #[test]
    fn disk_source_starts_with_the_first_model_on_disk() {
        let (model, query) = (TestModel::new("dense", "on-disk"), "blk.0.attn_q.weight");
        let ram = RamTracker::new(PageSize::new(4096).unwrap(), channel().0);
        let mut observations = Vec::new();
        let files = Files::new(Process::current(), &[]).unwrap();
        let reporter = Reporter::new(Process::current(), files, 1000, |observation| {
            observations.push(observation)
        });
        let tracer = TestTracer::since(1000);
        let mut reporter = reporter.with_ram(ram, &tracer);
        reporter.start(start(&[Source::Tensors, Source::Ram]), 1000);
        // The tensors of this pass don't belong to any known model.
        reporter.handle(begin_message(1, 1, &graph_reading(&[0])), 1000);
        reporter.handle(interval_message(2000, &[1], Vec::new()), 2000);
        reporter.handle(weights_message(vec![model.weight(query)]), 2000);
        reporter.handle(begin_message(2, 2, &graph_reading(&[0])), 2000);
        let read = model.reads(query, &reporter.files);
        reporter.handle(interval_message(3000, &[1, 2], read), 3000);
        drop(reporter);
        let expected = [
            (Source::Tensors, SourceState::Unavailable(Reason::NoFile)),
            (Source::Disk, SourceState::Working),
            (Source::Tensors, SourceState::Working),
        ];
        assert_eq!(source_changes(&observations), expected);
        // The first pass was still running and may have caused some of the reads.
        assert_eq!(
            reported_intervals(&observations),
            [(2000, vec![CallId(2)], true)]
        );
    }

    /// The pages can come from the cache of ZFS, and the engine's counter isn't reliable.
    #[test]
    fn reads_from_zfs_are_uncertain() {
        let (model, query) = (TestModel::new("dense", "zfs"), "blk.0.attn_q.weight");
        let ram = RamTracker::new(PageSize::new(4096).unwrap(), channel().0);
        let mut observations = Vec::new();
        let mut files = Files::new(Process::current(), &model.generated.files).unwrap();
        files.models[0].is_on_zfs = true;
        let reporter = Reporter::new(Process::current(), files, 1000, |observation| {
            observations.push(observation)
        });
        let tracer = TestTracer::since(1000);
        let mut reporter = reporter.with_ram(ram, &tracer);
        reporter.start(start(&[Source::Tensors, Source::Ram, Source::Disk]), 1000);
        reporter.handle(weights_message(vec![model.weight(query)]), 1000);
        reporter.handle(begin_message(1, 1, &graph_reading(&[0])), 1000);
        let mut with_reads = interval_message(2000, &[1], model.reads(query, &reporter.files));
        if let Message::Interval { other_bytes, .. } = &mut with_reads {
            *other_bytes = 512;
        }
        reporter.handle(with_reads, 2000);
        reporter.handle(interval_message(3000, &[1], Vec::new()), 3000);
        drop(reporter);
        assert_eq!(
            reported_intervals(&observations),
            [
                (1000, vec![CallId(1)], true),
                (2000, vec![CallId(1)], false)
            ]
        );
        let other_bytes = observations
            .iter()
            .filter_map(|observation| match observation {
                Observation::Disk(interval) => Some(interval.other_bytes),
                _ => None,
            });
        assert_eq!(other_bytes.sum::<u64>(), 0);
    }

    /// The session must accept all observations and arrive at the same numbers.
    #[test]
    fn interval_is_reported_with_its_passes_and_reads() {
        let test_model = TestModel::new("aligned-4096", "period");
        let files = Files::new(Process::current(), &test_model.generated.files).unwrap();
        let (queries, query_receiver) = channel();
        let ram = RamTracker::new(PageSize::new(4096).unwrap(), queries);
        let (table, query) = ("token_embd.weight", "blk.0.attn_q.weight");
        let unused = "blk.1.attn_q.weight";
        let mut observations = Vec::new();
        let report = |observation| observations.push(observation);
        let reporter = Reporter::new(Process::current(), files, 1000, report);
        let tracer = TestTracer::since(2000);
        let mut reporter = reporter.with_ram(ram, &tracer);
        reporter.start(start(&[Source::Tensors, Source::Ram, Source::Disk]), 1000);

        // No page is in RAM at the start.
        let Ok(RamQuery::Pages { blocks, .. }) = query_receiver.try_recv() else {
            panic!("expected a query for all pages at the start");
        };
        let nothing = blocks
            .into_iter()
            .map(|at| (at, [QueriedPages::default(); 64]));
        let known = [
            Message::RamResult(RamResult::Pages(nothing.collect())),
            Message::IntervalsFlushed,
        ];
        let first_page = |name: &str| {
            let tensor = test_model
                .generated
                .tensors
                .iter()
                .find(|t| t.name == name)
                .unwrap();
            assert_eq!(tensor.offset_bytes % 4096, 0);
            tensor.offset_bytes / 4096
        };
        let interval = |ended_ns, added_by_others, read: &[u64], calls: &[u64]| {
            let word = |page: &u64| PageWord {
                index: usize::try_from(page / 64).unwrap(),
                read: 1 << (page % 64),
                folio_starts: 1 << (page % 64),
                ..PageWord::default()
            };
            Message::Interval {
                pages: PageInterval {
                    ended_ns,
                    files: vec![FileEvents {
                        words: read.iter().map(word).collect(),
                        // Every page was read twice.
                        added: 2 * read.len() as u64,
                        added_by_others,
                        ..FileEvents::default()
                    }],
                    ..PageInterval::default()
                },
                calls: calls.to_vec(),
                has_unknown_calls: false,
                other_bytes: 512,
            }
        };
        // The engine reads the first page of three tensors with direct I/O.
        let direct = |ended_ns, direct_by_others| {
            let word = |name: &str| {
                let page = first_page(name);
                PageWord {
                    index: usize::try_from(page / 64).unwrap(),
                    direct: 1 << (page % 64),
                    ..PageWord::default()
                }
            };
            let words = [table, query, unused].map(word);
            Message::Interval {
                pages: PageInterval {
                    ended_ns,
                    files: vec![FileEvents {
                        words: words.to_vec(),
                        direct_bytes: 3 * 4096,
                        direct_by_others,
                        ..FileEvents::default()
                    }],
                    ..PageInterval::default()
                },
                calls: Vec::new(),
                has_unknown_calls: false,
                other_bytes: 512,
            }
        };
        let (of_table, of_query) = (first_page(table), first_page(query));
        // The graph reads the embedding table by row and the other tensor completely.
        let mut graph = graph_reading(&[1]);
        graph.reads.insert(0, (WeightId(0), Access::Rows));
        let elsewhere = Weight {
            name: "elsewhere".to_owned(),
            data: Address(16),
            buffer: Address(1),
            ..test_model.weight(query)
        };
        let messages = known.into_iter().chain([
            interval(2000, 0, &[], &[]),
            interval(3000, 0, &[], &[]),
            weights_message(vec![
                test_model.weight(table),
                test_model.weight(query),
                elsewhere,
            ]),
            begin_message(1, 1, &graph),
            begin_message(2, 1, &graph_reading(&[])),
            interval(5000, 0, &[of_query], &[1, 2]),
            // The timestamp is older than the end of the previous interval.
            interval(4000, 1, &[of_table], &[1]),
            // The tensors of this pass aren't in any known file, so it may have caused some of the
            // reads.
            begin_message(3, 2, &graph_reading(&[2])),
            interval(5500, 0, &[of_query], &[1, 3]),
            interval(6000, 1, &[], &[]),
            begin_message(4, 1, &without_tokens(&graph)),
            interval(6050, 0, &[of_query], &[4]),
            direct(6100, 0),
            direct(6200, 4096),
        ]);
        for message in messages {
            reporter.handle(message, 7000);
        }
        drop(reporter);

        let model = Model::new(
            tt_model::open(&test_model.generated.files[0])
                .unwrap()
                .table()
                .clone(),
        );
        let model = model.unwrap();
        let intervals = observations
            .iter()
            .filter_map(|observation| match observation {
                Observation::Disk(interval) => Some(interval),
                _ => None,
            });
        let intervals: Vec<_> = intervals
            .map(|p| {
                let read: Vec<u64> = p.read.iter().map(|run| run.pages.start).collect();
                let again_bytes = 4096 * (read.len() + p.tables.len()) as u64;
                assert_eq!((p.reread_bytes, p.other_bytes), (again_bytes, 512));
                (
                    p.end.0,
                    p.calls.clone(),
                    read,
                    p.tables.clone(),
                    p.uncertain,
                )
            })
            .collect();
        let row = TableTraffic {
            tensor: model.find(table).unwrap(),
            read_bytes: 4096,
            evicted_bytes: 0,
        };
        let expected = [
            // Intervals without events are reported too. The next one begins at their end.
            (1000, vec![], vec![], vec![], false),
            (2000, vec![], vec![], vec![], false),
            // Call 2 reads no weights, so it isn't reported.
            (4000, vec![CallId(1)], vec![of_query], vec![], false),
            (4000, vec![CallId(1)], vec![], vec![row], true),
            (4500, vec![CallId(1)], vec![of_query], vec![], true),
            (5000, vec![], vec![], vec![], false),
            // Call 4 has no input tokens.
            (5050, vec![CallId(4)], vec![of_query], vec![], false),
            (5100, vec![], vec![], vec![], false),
            (5200, vec![], vec![], vec![], true),
        ];
        assert_eq!(intervals, expected);
        let direct_reads = observations
            .iter()
            .filter_map(|observation| match observation {
                Observation::Disk(interval) if !interval.direct.is_empty() => {
                    let pages = interval.direct.iter().map(|run| run.pages.start);
                    let tables = interval.direct_tables.iter().map(|t| (t.tensor, t.bytes));
                    Some((pages.collect(), tables.collect()))
                }
                _ => None,
            });
        // It's unknown how the unused tensor is read, so it may be an embedding table.
        let totals = [table, unused].map(|name| (model.find(name).unwrap(), 4096));
        let expected: (Vec<u64>, Vec<(TensorId, u64)>) = (vec![of_query], totals.to_vec());
        assert_eq!(
            direct_reads.collect::<Vec<_>>(),
            [expected.clone(), expected]
        );

        // Reported a second time once the graph shows that the query tensor isn't read by row.
        let in_ram = observations
            .iter()
            .filter(|observation| matches!(observation, Observation::Ram(_)));
        assert_eq!(in_ram.count(), 2);
        let mut session = Session::new(1 << 20);
        for observation in observations {
            session.observe(observation).unwrap();
        }
        let id = session.models()[0];
        let now = session.current(id).unwrap();
        let file = |name| {
            now.stats(&[Piece::Tensor(model.find(name).unwrap())])
                .locations
                .file
        };
        assert_eq!(
            [table, query, unused].map(|name| file(name).in_ram_bytes),
            [4096, 4096, 0]
        );
    }

    #[test]
    fn passes_are_not_remembered_without_page_tracing() {
        let model = TestModel::new("dense", "forget");
        let files = Files::new(Process::current(), &model.generated.files).unwrap();
        let mut reporter = Reporter::new(Process::current(), files, 1000, |_| {});
        reporter.handle(
            weights_message(vec![model.weight("blk.0.attn_q.weight")]),
            1000,
        );
        for call in 1..10 {
            reporter.handle(begin_message(call, 1, &graph_reading(&[0])), 1000);
        }
        assert!(reporter.passes.is_empty());
    }

    /// Only a crafted graph has this many tensors. Comparing each of them with all others would take
    /// more than ten seconds.
    #[test]
    fn graph_with_many_tensors_is_matched_in_a_short_time() {
        const TENSORS: usize = 30_000;
        let dir = Directory::new("many-tensors");
        let path = dir.0.join("a.gguf");
        let weights = model_with_many_tensors(&path, TENSORS);
        let shell = Shell::new(&[]);
        let files = Files::new(shell.process(), &[path]).unwrap();
        let ids = (0..TENSORS).map(WeightId);
        let graph = Graph {
            reads: ids.clone().map(|id| (id, Access::Rows)).collect(),
            rows: ids.map(|id| (id, 1)).collect(),
            ..graph_reading(&[])
        };
        let ended = Message::Ended {
            call: 1,
            duration_ns: Some(1),
            experts: Vec::new(),
            tokens: None,
        };
        let messages = vec![weights_message(weights), begin_message(1, 1, &graph), ended];

        let before = cpu_time();
        let observations = observe_in(shell.process(), files, messages);
        let duration = cpu_time() - before;
        assert_eq!(reported_graphs(&observations)[0].reads.len(), TENSORS);
        let Some(Observation::PassEnded(pass)) = observations.last() else {
            panic!("the pass has not ended");
        };
        assert_eq!(pass.rows.len(), TENSORS);
        assert!(pass.rows.iter().all(|table| table.rows == 1));
        assert!(duration < Duration::from_secs(3), "{duration:?}");
    }

    /// A graph that no engine has. Passes with it are skipped.
    fn graph_reading_by_row_and_by_expert() -> Graph {
        let accesses = [Access::Rows, Access::Experts];
        Graph {
            reads: accesses.map(|access| (WeightId(0), access)).to_vec(),
            rows: vec![(WeightId(0), 1)],
            selections: vec![Selection {
                ids: vec![Address(0x10)],
                is_grouped: false,
                undivided_ids: None,
                weight: WeightId(0),
                used_per_token: 3,
                experts: 8,
                tokens: 1,
                matrices: None,
                uses_gpu: false,
                is_traceable: true,
                cache: CacheUse::None,
            }],
            ..graph_reading(&[])
        }
    }

    #[test]
    fn graph_that_reads_a_tensor_by_row_and_by_expert_is_skipped() {
        let model = TestModel::new("experts", "two_ways");
        let gate = model.weight("blk.0.ffn_gate_exps.weight");
        let graph = graph_reading_by_row_and_by_expert();
        let messages = vec![weights_message(vec![gate]), begin_message(1, 1, &graph)];
        let observations = observe(messages);
        assert!(reported_graphs(&observations).is_empty());
        let last = observations.last();
        assert!(matches!(last, Some(Observation::Lost { count: 1, .. })));
        session(&observations);
    }

    #[test]
    fn tensor_with_more_experts_than_in_the_file_is_reported_as_read_completely() {
        let model = TestModel::new("experts", "shape");
        let gate = model.weight("blk.0.ffn_gate_exps.weight");
        for (used_per_token, experts) in [(3, 9), (9, 8)] {
            let graph = Graph {
                reads: vec![(WeightId(0), Access::Experts)],
                selections: vec![Selection {
                    ids: vec![Address(0x10)],
                    is_grouped: false,
                    undivided_ids: None,
                    weight: WeightId(0),
                    used_per_token,
                    experts,
                    tokens: 1,
                    matrices: None,
                    uses_gpu: false,
                    is_traceable: true,
                    cache: CacheUse::None,
                }],
                ..graph_reading(&[])
            };
            let used = UsedExperts {
                experts: vec![experts - 1],
                ..UsedExperts::default()
            };
            let observations = observe(vec![
                weights_message(vec![gate.clone()]),
                begin_message(1, 1, &graph),
                Message::Ended {
                    call: 1,
                    duration_ns: Some(1),
                    experts: vec![used],
                    tokens: None,
                },
            ]);
            let [graph] = &reported_graphs(&observations)[..] else {
                panic!("{observations:?}");
            };
            assert_eq!(graph.reads[0].access, Access::Whole);
            assert!(graph.selections.is_empty());
            session(&observations);
        }
    }

    #[test]
    fn call_that_began_before_the_last_one_of_its_context_is_skipped() {
        let model = TestModel::new("dense", "order");
        let graph = graph_reading(&[0]);
        let mut messages = vec![weights_message(vec![model.weight("blk.0.attn_q.weight")])];
        // The third call belongs to another context.
        let calls = [(2, 1), (1, 1), (4, 1), (3, 2), (5, 1)];
        messages.extend(calls.map(|(call, context)| begin_message(call, context, &graph)));
        let observations = observe(messages);
        let passes = observations.iter().filter_map(|one| match one {
            Observation::PassBegan(pass) => Some(pass.call.0),
            _ => None,
        });
        assert_eq!(passes.collect::<Vec<_>>(), [2, 4, 3, 5]);
        let is_lost = |one: &&Observation| matches!(one, Observation::Lost { count: 1, .. });
        assert_eq!(observations.iter().filter(is_lost).count(), 1);
        session(&observations);
    }

    /// A crafted engine can change its graph before every pass.
    #[test]
    fn number_of_different_graphs_is_limited() {
        let dir = Directory::new("many-graphs");
        let path = dir.0.join("a.gguf");
        let weights = model_with_many_tensors(&path, 1);
        let shell = Shell::new(&[]);
        let files = Files::new(shell.process(), &[path]).unwrap();
        let mut observations = Vec::new();
        let report = |observation| observations.push(observation);
        let mut reporter = Reporter::new(shell.process(), files, 1000, report);
        reporter.handle(weights_message(weights), 1000);
        // Only the size of the KV cache differs between the graphs.
        for (call, bytes) in [(1, 10), (2, 20), (3, 30), (4, 10)] {
            let graph = Graph {
                cache_bytes: Some(bytes),
                ..graph_reading(&[0])
            };
            reporter.handle(begin_message(call, 1, &graph), 1000);
            if call == 1 {
                // The session accepts 16,384 graphs of a small model. Leave room for one more.
                let first = reporter.graphs[0].clone();
                reporter.graphs.resize(16_383, first);
            }
        }
        assert_eq!(reported_graphs(&observations).len(), 2);
        assert_eq!(reported_passes(&observations).len(), 3);
        let is_lost = |one: &&Observation| matches!(one, Observation::Lost { count: 1, .. });
        assert_eq!(observations.iter().filter(is_lost).count(), 1);
    }

    #[test]
    fn repeated_graph_keeps_its_number() {
        let model = TestModel::new("dense", "again");
        let weights = ["blk.0.attn_q.weight", "blk.1.attn_q.weight"].map(|name| model.weight(name));
        let (one, both) = (graph_reading(&[0]), graph_reading(&[0, 1]));
        // A call that reads no weights isn't reported.
        let calls = [&one, &both, &graph_reading(&[]), &one];
        let calls = (1..)
            .zip(calls)
            .map(|(call, graph)| begin_message(call, 1, graph));
        let observations = observe(
            [weights_message(weights.to_vec())]
                .into_iter()
                .chain(calls)
                .collect(),
        );
        assert_eq!(reported_graphs(&observations).len(), 2);
        let passes = [(1, 1, 1), (2, 1, 1), (1, 1, 1)];
        assert_eq!(reported_passes(&observations), passes);
    }

    /// The encoder of a draft model runs in the context of the draft passes, before the first of them.
    /// After a reload, both keep their numbers.
    #[test]
    fn calls_without_tokens_have_a_separate_context_number() {
        let model = TestModel::new("dense", "encoder");
        let weights = || {
            let names = ["blk.0.attn_q.weight", "blk.1.attn_q.weight"];
            names.map(|name| model.weight(name)).to_vec()
        };
        let encoder = without_tokens(&graph_reading(&[1]));
        let decoder = graph_reading(&[0]);
        let mut messages = vec![weights_message(weights())];
        let calls = [&encoder, &decoder, &decoder, &encoder, &decoder];
        messages.extend(
            (1..)
                .zip(calls)
                .map(|(call, graph)| begin_message(call, 1, graph)),
        );
        messages.push(unload_message(&[0, 1], weights(), 6));
        let calls = [&encoder, &decoder];
        messages.extend(
            (7..)
                .zip(calls)
                .map(|(call, graph)| begin_message(call, 2, graph)),
        );
        let observations = observe(messages);

        let (first, second) = ((1, 0, 0), (2, 1, 1));
        let passes = [first, second, second, first, second, first, second];
        assert_eq!(reported_passes(&observations), passes);
        let graphs = reported_graphs(&observations);
        let contexts: Vec<ContextId> = graphs.iter().map(|graph| graph.context).collect();
        assert_eq!(contexts, [ContextId(1), ContextId(2)]);
        // The session only lists the passes with tokens.
        let session = session(&observations);
        let passes = session.passes(ModelId(1));
        let calls: Vec<(CallId, u32)> = passes.map(|pass| (pass.call, pass.draft_passes)).collect();
        assert_eq!(calls, [2, 3, 5, 8].map(|call| (CallId(call), 0)));
    }

    #[test]
    fn dflash_model_has_an_output_for_every_token() {
        let model = TestModel::new("dense", "dflash");
        let block = Graph {
            tokens: Some(5),
            outputs: None,
            ..graph_reading(&[0])
        };
        for (architecture, outputs) in [("llama", 1), ("dflash", 5)] {
            let files = Files::new(Process::current(), &model.generated.files).unwrap();
            let messages = vec![
                weights_message(vec![model.weight("blk.0.attn_q.weight")]),
                begin_message(1, 1, &block),
                begin_message(2, 1, &without_tokens(&block)),
            ];
            let observations = observe_with(with_architecture(files, architecture), messages);
            let passes = [(1, 5, outputs), (2, 0, 0)];
            assert_eq!(reported_passes(&observations), passes, "{architecture}");
        }
    }

    /// An engine that has copied an encoder from a file with two tensors, and a file with this
    /// architecture.
    fn engine_with_encoder(path: &Path, architecture: &str) -> (Shell, Files, [Weight; 2]) {
        let tensors = [("v.blk.0.ln1.weight", 32), ("a.blk.0.ln1.weight", 64)];
        sparse_model_with(path, &tensors);
        let shell = Shell::new(&[]);
        let files = Files::new(shell.process(), &[path.to_owned()]).unwrap();
        let in_engine = in_the_heap(shell.process());
        let weights = tensors.map(|(name, size_bytes)| Weight {
            name: name.to_owned(),
            size_bytes,
            rows: 1,
            ..in_engine.clone()
        });
        (shell, with_architecture(files, architecture), weights)
    }

    /// If the requests only contain images, no graph names the tensors that encode audio.
    #[test]
    fn memory_is_searched_for_the_tensors_that_an_encoder_has_not_used() {
        let dir = Directory::new("unused-encoder");
        let text = graph_reading(&[0]);
        for (architecture, graph, count) in
            [("llama", &text, 0), ("clip", &without_tokens(&text), 1)]
        {
            let path = dir.0.join(architecture);
            let (shell, files, [image, audio]) = engine_with_encoder(&path, architecture);
            let mut observations = Vec::new();
            let (search, searches) = channel();
            let reporter = Reporter::new(shell.process(), files, 0, |observation| {
                observations.push(observation)
            });
            let mut reporter = reporter.with_search(search);
            reporter.handle(weights_message(vec![image.clone()]), 1000);
            reporter.handle(begin_message(1, 1, graph), 1000);
            reporter.poll(|| 1_000_000_000);
            assert_eq!(searches.try_iter().count(), count, "{architecture}");
            if count == 0 {
                continue;
            }
            let found = found_in(vec![vec![image, audio]]);
            reporter.handle(Message::SearchResult(found), 1_500_000_000);
            reporter.poll(|| 9_000_000_000);
            assert_eq!(searches.try_iter().count(), 0);
            drop(reporter);
            let [found] = &found_locations(&observations)[..] else {
                panic!("{observations:?}");
            };
            assert_eq!(found.tensors, [(TensorId(1), Location::Copied)]);
        }
    }

    /// A text model that was named by the user, and an encoder that the engine has loaded as well.
    struct WithUnknownEncoder {
        _dir: Directory,
        shell: Shell,
        text_model: PathBuf,
        encoder: PathBuf,
    }

    impl WithUnknownEncoder {
        fn new(name: &str) -> WithUnknownEncoder {
            let dir = Directory::new(name);
            let [text_model, encoder] = ["model.gguf", "mmproj.gguf"].map(|name| dir.0.join(name));
            sparse_model(&text_model, 64);
            let tensors = [("v.patch_embd.weight", 64), ("a.conv1d.1.weight", 32)];
            sparse_file(&encoder, Some("clip"), &tensors);
            WithUnknownEncoder {
                shell: Shell::new(&[]),
                _dir: dir,
                text_model,
                encoder,
            }
        }

        fn reporter<'a>(
            &self,
            observations: &'a mut Vec<Observation>,
            searches: Sender<KnownModels>,
        ) -> Reporter<'a, impl FnMut(Observation) + use<'a>> {
            let process = self.shell.process();
            let files = Files::new(process, slice::from_ref(&self.text_model)).unwrap();
            let reporter = Reporter::new(process, files, 0, |observation| {
                observations.push(observation);
            });
            let mut reporter = reporter.with_model_search(searches);
            reporter.start(start(&[]), 0);
            reporter
        }

        /// The result of a search that has found the encoder.
        fn found_encoder(&self) -> Message {
            Message::ModelsFound(vec![LoadedModel::new(&self.read(&self.encoder))])
        }

        fn read(&self, path: &Path) -> ModelOnDisk {
            let (process, path) = (self.shell.process(), iter::once(path));
            Files::read_models(process, path, &HashSet::new()).remove(0)
        }

        /// One of the tensors of the encoder, in another buffer than those of the text model.
        fn weight(&self, name: &str) -> Weight {
            let encoder = self.read(&self.encoder);
            let entries = &encoder.model.table().entries;
            let entry = entries.iter().find(|entry| entry.name == name).unwrap();
            Weight {
                name: entry.name.clone(),
                size_bytes: entry.size_bytes,
                buffer: Address(1),
                ..in_the_heap(self.shell.process())
            }
        }
    }

    /// `llama-server -hf`, for example, chooses the encoder itself, so its file isn't on the command
    /// line.
    #[test]
    fn encoder_is_found_by_its_path_in_memory() {
        const SECOND: u64 = 1_000_000_000;
        let engine = WithUnknownEncoder::new("encoder-in-memory");
        let (search, searches) = channel();
        let mut observations = Vec::new();
        let mut reporter = engine.reporter(&mut observations, search);
        let text_weight = in_the_heap(engine.shell.process());
        reporter.handle(weights_message(vec![text_weight]), SECOND);
        reporter.handle(begin_message(1, 1, &graph_reading(&[0])), SECOND);
        // The search would slow down the running pass.
        reporter.poll(|| 5 * SECOND);
        assert_eq!(searches.try_iter().count(), 0);
        let ended = Message::Ended {
            call: 1,
            duration_ns: None,
            experts: Vec::new(),
            tokens: None,
        };
        reporter.handle(ended, 5 * SECOND);
        for (second, requested) in [(6, 0), (7, 1)] {
            reporter.poll(|| second * SECOND);
            assert_eq!(searches.try_iter().count(), requested);
        }
        reporter.handle(engine.found_encoder(), 8 * SECOND);
        reporter.poll(|| 9 * SECOND);
        // It's loaded, although its file is neither mapped nor open.
        assert_eq!(reporter.loaded_models().count(), 2);
        let image_weight = engine.weight("v.patch_embd.weight");
        reporter.handle(weights_message(vec![image_weight]), 10 * SECOND);
        let image = without_tokens(&graph_reading(&[1]));
        reporter.handle(begin_message(2, 1, &image), 10 * SECOND);
        reporter.poll(|| 19 * SECOND);
        assert_eq!(searches.try_iter().count(), 0);
        drop(reporter);
        let expected = [(1, "found", 0), (2, "found", 8 * SECOND)];
        assert_eq!(load_changes(&observations), expected);
        let graphs = reported_graphs(&observations);
        let models: Vec<ModelId> = graphs.iter().map(|graph| graph.model).collect();
        assert_eq!(models, [ModelId(1), ModelId(2)]);
        assert_eq!(source_changes(&observations), []);
    }

    #[test]
    fn model_search_is_repeated_if_a_model_was_loaded_meanwhile() {
        const SECOND: u64 = 1_000_000_000;
        let mut engine = WithUnknownEncoder::new("search-during-load");
        let (search, searches) = channel();
        let mut observations = Vec::new();
        let mut reporter = engine.reporter(&mut observations, search);
        reporter.poll(|| 2 * SECOND);
        engine.shell.open(&[&engine.text_model]);
        reporter.poll(|| 3 * SECOND);
        assert!(reporter.is_loading());
        reporter.handle(engine.found_encoder(), 3 * SECOND);
        assert_eq!(reporter.loaded_models().count(), 0);
        assert_eq!(searches.try_iter().count(), 1);
        reporter.poll(|| 4 * SECOND);
        assert_eq!(searches.try_iter().count(), 0);
        engine.shell.open(&[]);
        for second in 5..8 {
            reporter.poll(|| second * SECOND);
        }
        assert_eq!(searches.try_iter().count(), 1);
        reporter.handle(engine.found_encoder(), 8 * SECOND);
        assert_eq!(reporter.loaded_models().count(), 2);
    }

    /// The path can be missing in the engine's memory, or the encoder was loaded after the search.
    #[test]
    fn unknown_encoder_is_reported_after_a_search() {
        const SECOND: u64 = 1_000_000_000;
        let engine = WithUnknownEncoder::new("encoder-not-in-memory");
        let (search, searches) = channel();
        let mut observations = Vec::new();
        let mut reporter = engine.reporter(&mut observations, search);
        let image = without_tokens(&graph_reading(&[0]));
        let audio = without_tokens(&graph_reading(&[1]));
        let image_weight = engine.weight("v.patch_embd.weight");
        reporter.handle(weights_message(vec![image_weight]), SECOND);
        reporter.handle(begin_message(1, 1, &image), SECOND);
        reporter.poll(|| SECOND);
        assert_eq!(searches.try_iter().count(), 1);
        reporter.handle(Message::ModelsFound(Vec::new()), 2 * SECOND);
        // The same tensors can't lead to another result.
        reporter.handle(begin_message(2, 1, &image), 3 * SECOND);
        reporter.poll(|| 4 * SECOND);
        assert_eq!(searches.try_iter().count(), 0);
        let audio_weight = engine.weight("a.conv1d.1.weight");
        reporter.handle(weights_message(vec![audio_weight]), 5 * SECOND);
        for call in [3, 4] {
            reporter.handle(begin_message(call, 1, &audio), 5 * SECOND);
        }
        reporter.poll(|| 6 * SECOND);
        assert_eq!(searches.try_iter().count(), 1);
        reporter.handle(engine.found_encoder(), 7 * SECOND);
        reporter.handle(begin_message(5, 1, &audio), 8 * SECOND);
        drop(reporter);
        let unknown = SourceState::Unavailable(Reason::NoFile);
        let expected = [unknown, SourceState::Working];
        let expected = expected.map(|state| (Source::Encoders, state));
        assert_eq!(source_changes(&observations), expected);
        assert_eq!(reported_passes(&observations), [(1, 0, 0)]);
        // The passes during the search that was successful.
        let lost = observations
            .iter()
            .filter_map(|observation| match observation {
                Observation::Lost { source, count, .. } => Some((*source, *count)),
                _ => None,
            });
        assert_eq!(lost.collect::<Vec<_>>(), [(Source::Encoders, 2)]);
    }

    /// The engine has loaded a part of the mmproj file like a text model. One of its tensors has the
    /// same name and size as in the main model.
    #[test]
    fn part_of_a_speech_model_is_not_mistaken_for_the_main_model() {
        const NAME: &str = "blk.0.attn_q.weight";
        let dir = Directory::new("speech-part");
        let [main, mmproj] = ["main.gguf", "mmproj.gguf"].map(|name| dir.0.join(name));
        sparse_model_with(&main, &[(NAME, 64), ("token_embd.weight", 96)]);
        sparse_file(
            &mmproj,
            Some("clip"),
            &[("a.gen.prosody.blk.0.attn_q.weight", 64)],
        );
        let shell = Shell::new(&[]);
        let weight = |name: &str, size_bytes, rows| Weight {
            name: name.to_owned(),
            size_bytes,
            rows,
            ..in_the_heap(shell.process())
        };
        let part = vec![weight("token_embd.weight", 32, 1), weight(NAME, 64, 2)];
        let speech = Graph {
            tokens: Some(90),
            ..graph_reading(&[0, 1])
        };
        for named in [vec![main.clone()], vec![main, mmproj]] {
            let files = Files::new(shell.process(), &named).unwrap();
            let (search, searches) = channel();
            let mut observations = Vec::new();
            let reporter = Reporter::new(shell.process(), files, 0, |observation| {
                observations.push(observation)
            });
            let mut reporter = reporter.with_search(search);
            reporter.poll(|| 0);
            assert_eq!(searches.try_iter().count(), 1);
            let found = found_in(vec![part.clone()]);
            reporter.handle(Message::SearchResult(found), 1000);
            reporter.handle(weights_message(part.clone()), 2000);
            reporter.handle(begin_message(1, 1, &speech), 2000);
            drop(reporter);
            let found = found_locations(&observations);
            let graphs = reported_graphs(&observations);
            if named.len() == 1 {
                let no_file = SourceState::Unavailable(Reason::NoFile);
                assert_eq!(source_changes(&observations), [(Source::Encoders, no_file)]);
                assert_eq!((found.len(), graphs.len()), (0, 0));
                continue;
            }
            let (speech_model, tensor) = (ModelId(2), TensorId(0));
            assert_eq!(found[0].model, speech_model);
            assert_eq!(found[0].tensors, [(tensor, Location::Copied)]);
            assert_eq!((found.len(), graphs.len()), (1, 1));
            assert_eq!(graphs[0].model, speech_model);
            let reads = graphs[0].reads.iter();
            let reads: Vec<_> = reads.map(|read| (read.tensor, read.location)).collect();
            assert_eq!(reads, [(tensor, Location::Copied)]);
            assert_eq!(reported_passes(&observations), [(1, 90, 1)]);
        }
    }

    /// The file was replaced after the engine has copied the encoder from it.
    #[test]
    fn passes_of_an_encoder_from_a_replaced_file_are_not_lost() {
        let dir = Directory::new("replaced-encoder");
        let path = dir.0.join("mmproj.gguf");
        let (shell, files, [image, audio]) = engine_with_encoder(&path, "clip");
        let other = Weight {
            size_bytes: 96,
            ..audio
        };
        let encoder = without_tokens(&graph_reading(&[0, 1]));
        let messages = vec![
            weights_message(vec![image, other]),
            begin_message(1, 1, &encoder),
            begin_message(2, 1, &encoder),
        ];
        let observations = observe_in(shell.process(), files, messages);
        let error = "its tensors differ from those in the engine";
        let reason = Reason::BadFile(format!("{}: {error}", path.display()));
        let state = SourceState::Unavailable(reason);
        assert_eq!(source_changes(&observations), [(Source::Encoders, state)]);
        assert_eq!(observations.len(), 1, "{observations:?}");
    }

    #[test]
    fn call_without_tokens_is_only_reported_if_its_tensors_are_known() {
        let model = TestModel::new("dense", "images");
        let name = "blk.0.attn_q.weight";
        let encoder = without_tokens(&graph_reading(&[0]));
        let observe = |files, weight| {
            observe_with(
                files,
                vec![weights_message(vec![weight]), begin_message(1, 1, &encoder)],
            )
        };
        let files = || Files::new(Process::current(), &model.generated.files).unwrap();
        // A part of a draft model, or an encoder for images
        for files in [files(), with_architecture(files(), "clip")] {
            let observations = observe(files, model.weight(name));
            assert_eq!(reported_passes(&observations), [(1, 0, 0)]);
        }
        let error = |observations: Vec<Observation>| {
            assert_eq!(observations.len(), 1, "{observations:?}");
            match source_changes(&observations).remove(0) {
                (Source::Encoders, SourceState::Unavailable(reason)) => reason,
                change => panic!("{change:?}"),
            }
        };
        // The encoder for images is in the same file as the text model, and most of its tensors have
        // other names in the engine.
        let combined = TestModel::new("ollama-format", "images");
        let files_of = |model: &TestModel| Files::new(Process::current(), &model.generated.files);
        let of_text_model = observe(files_of(&combined).unwrap(), combined.weight(name));
        assert_eq!(reported_passes(&of_text_model), [(1, 0, 0)]);
        let weight = combined.weight("v.blk.0.attn_k.weight");
        let reason = error(observe(files_of(&combined).unwrap(), weight));
        assert!(
            matches!(&reason, Reason::BadFile(text) if text.contains("other names")),
            "{reason:?}"
        );
        let other = |name: &str| Weight {
            name: name.to_owned(),
            ..in_the_heap(Process::current())
        };
        assert_eq!(
            error(observe(files(), other("v.class_embd"))),
            Reason::NoFile
        );
        // An unknown part of a draft model, or a tensor that is at the wrong offset in the file
        let misplaced = Weight {
            data: model.weight(name).data.plus(4096),
            ..model.weight(name)
        };
        for weight in [other("fc.weight"), misplaced] {
            assert_eq!(observe(files(), weight), []);
        }
    }
}
