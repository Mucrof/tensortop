//! Reference implementation of a session. It stores all observations and recomputes every answer
//! from scratch, using sets of page numbers. This is far too slow for large models, but simple
//! enough to be verified by reading it.

use std::collections::{BTreeMap, BTreeSet};
use std::iter;

use tt_model::{Model, Piece, SetId, TensorId};

use tt_session::{
    Access, Accessed, AccessedWindow, Amount, BytesByLocation, BytesRead, CacheLookups, CallId,
    ComputeGraph, ContextId, DiskActivity, DiskInterval, Engine, EngineState, ExpertMask,
    FoundLocations, GraphId, GraphMatch, LoadState, Location, ModelId, Observation, PageRun, Pass,
    PassBegan, PassEnd, PassEnded, PassKind, PassNumber, PieceList, ProcessCounters, RamSnapshot,
    Read, Reason, Residency, Source, SourceState, Start, Stats, TableTraffic, Time,
    UnattributedReads, UncheckedReason, Usage, UseCount, UsedExperts, WorkingSet,
};

const IDLE_TIMEOUT_NS: u64 = 3_000_000_000;
const MAX_INTERVAL_BYTES: u64 = 1 << 50;
const MAX_COMPARED_PASSES: usize = 64;

const ALL_LOCATIONS: &[Location] = &[
    Location::File,
    Location::Repacked,
    Location::Copied,
    Location::Gpu,
    Location::Unknown,
];
const WITHOUT_GPU: &[Location] = &[
    Location::File,
    Location::Repacked,
    Location::Copied,
    Location::Unknown,
];

/// Byte ranges per tensor, relative to its start. They are sorted and don't overlap.
type ByteRanges = BTreeMap<TensorId, Vec<(u64, u64)>>;

/// Identifies the passes that one context runs with one model.
type ContextOfModel = (ModelId, ContextId);

#[derive(Default, Debug)]
pub struct ReferenceSession {
    start: Option<Start>,
    /// Each model with the number of its line, starting at 1.
    models: BTreeMap<ModelId, (usize, Model)>,
    /// All changes of a model's load state, with their line and time.
    load_states: Vec<(usize, ModelId, LoadState, Time)>,
    graphs: BTreeMap<GraphId, (usize, ComputeGraph)>,
    found_locations: Vec<(usize, FoundLocations)>,
    snapshots: Vec<(usize, RamSnapshot)>,
    begins: Vec<(usize, PassBegan)>,
    /// For each entry of `begins`: the pass itself and its draft passes, as indices into `begins`.
    parts: Vec<Vec<usize>>,
    /// The lines of passes that began before the last unload or reload of their model, but were
    /// reported after it.
    late_begins: Vec<(usize, ModelId)>,
    /// All main contexts so far, each with the line of the pass that made it the main one.
    main_contexts: Vec<(usize, ContextOfModel)>,
    ends: BTreeMap<CallId, (usize, PassEnded)>,
    intervals: Vec<(usize, DiskInterval)>,
    accessed_windows: Vec<(usize, AccessedWindow)>,
    /// All reports that a model was loaded, even if it was loaded before.
    finished_loads: Vec<(usize, ModelId, Time)>,
    counters: Vec<ProcessCounters>,
    source_changes: Vec<(Source, SourceState)>,
    exited_at: Option<Time>,
    now: Time,
    lines: usize,
    /// The oldest pass of each model that can still be queried. Models without an entry have kept
    /// all passes.
    first_kept: BTreeMap<ModelId, PassNumber>,
}

/// A model, and the last observations that a query about it takes into account.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StatePoint {
    pub model: ModelId,
    /// Index of the pass in `begins`.
    pass: Option<usize>,
    /// The last line that is used to determine what is in RAM.
    ram_line: usize,
    /// The last line that is used to determine the locations of tensors.
    location_line: usize,
}

/// The parts of a tensor that several passes used.
struct CombinedUsage {
    /// Ranges that are known to have been used, in ascending order.
    ranges: Vec<(u64, u64)>,
    /// Total size of the experts that were also used, but whose numbers are unknown.
    unobserved_bytes: u64,
    /// Total size of the rows that were looked up, assuming that no row was looked up twice.
    rows_bytes: u64,
    /// More may have been used.
    may_be_more: bool,
}

impl CombinedUsage {
    fn bytes(&self) -> u64 {
        (total_length(&self.ranges) + self.unobserved_bytes).max(self.rows_bytes)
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
    unlisted: BTreeMap<TensorId, u64>,
    copies: BTreeMap<TensorId, Vec<(u64, u64)>>,
    /// The tensors for which the last snapshot reported totals instead of pages and ranges.
    totals_only: BTreeSet<TensorId>,
}

impl ReferenceSession {
    /// From now on, answers as if all passes before `oldest` had been dropped.
    pub fn keep_from(&mut self, model: ModelId, oldest: PassNumber) {
        self.first_kept.insert(model, oldest);
    }

    fn is_kept(&self, model: ModelId, nth: usize) -> bool {
        let oldest = self.first_kept.get(&model);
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
                let new_model = Model::new(table).map_err(|error| error.to_string())?;
                self.models.insert(model, (line, new_model));
                self.set_load_state(model, LoadState::Loaded, at);
                time = at;
            }
            Observation::ModelLoading { model, at } => {
                self.set_load_state(model, LoadState::Loading, at);
                time = at;
            }
            Observation::ModelLoaded { model, at } => {
                self.set_load_state(model, LoadState::Loaded, at);
                self.finished_loads.push((line, model, at));
                time = at;
            }
            Observation::ModelUnloaded { model, at } => {
                self.set_load_state(model, LoadState::Unloaded, at);
                time = at;
            }
            Observation::Graph(graph) => {
                self.graphs.entry(graph.graph).or_insert((line, graph));
            }
            Observation::LocationsFound(found) => {
                time = found.at;
                self.found_locations.push((line, found));
            }
            Observation::Ram(ram) => {
                time = ram.at;
                self.snapshots.push((line, ram));
            }
            Observation::PassBegan(pass) => {
                time = pass.at;
                let model = self.graphs[&pass.graph].1.model;
                // A pass shows that its model is loaded, unless it began before the last unload or
                // reload and is reported late.
                if self.began_after_last_unload(model, &pass) {
                    self.set_load_state(model, LoadState::Loaded, pass.at);
                } else {
                    self.late_begins.push((line, model));
                }
                self.begins.push((line, pass));
                self.update_main_context();
                self.parts.push(self.parts_of(self.begins.len() - 1));
            }
            Observation::PassEnded(pass) => {
                let began = self
                    .begins
                    .iter()
                    .find(|(_, begin)| begin.call == pass.call);
                let start = began.map_or(0, |(_, begin)| begin.at.0);
                time = Time(start.saturating_add(pass.duration_ns.unwrap_or(0)));
                self.ends.insert(pass.call, (line, pass));
            }
            Observation::Disk(interval) => {
                time = interval.end;
                self.intervals.push((line, interval));
            }
            Observation::Accessed(window) => {
                time = window.end;
                self.accessed_windows.push((line, window));
            }
            Observation::Counters(counters) => {
                time = counters.at;
                self.counters.push(counters);
            }
            Observation::SourceChanged { source, state, at } => {
                time = at;
                self.source_changes.push((source, state));
            }
            Observation::Lost { at, .. } => time = at,
            Observation::TargetExited { at } => {
                self.exited_at = Some(at);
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
            | Observation::Counters(_)
            | Observation::Lost { .. }
            | Observation::SourceChanged { .. } => Ok(()),
            Observation::ModelFound { model, table, .. } => {
                if self.models.contains_key(model) {
                    return Err("duplicate model number".to_owned());
                }
                let model = Model::new(table.clone()).map_err(|error| error.to_string())?;
                if model.size_bytes() > MAX_INTERVAL_BYTES {
                    return Err("the model is too large".to_owned());
                }
                Ok(())
            }
            Observation::ModelLoading { model, .. } => {
                self.existing_model(*model)?;
                match self.load_state(*model) {
                    Some(LoadState::Loading) => Err("the model is already loading".to_owned()),
                    _ => Ok(()),
                }
            }
            Observation::ModelLoaded { model, .. } => self.existing_model(*model).map(|_| ()),
            Observation::ModelUnloaded { model, .. } => match self.load_state(*model) {
                None | Some(LoadState::Unloaded) => {
                    Err("unloaded a model that isn't loaded".to_owned())
                }
                _ => Ok(()),
            },
            Observation::Graph(graph) => self.check_graph(graph),
            Observation::LocationsFound(found) => {
                let model = self.existing_model(found.model)?;
                if self.load_state(found.model) != Some(LoadState::Loaded) {
                    return Err("the model isn't loaded".to_owned());
                }
                let mut tensors = found.tensors.iter();
                match tensors.all(|(tensor, _)| model.tensor(*tensor).is_some()) {
                    true => Ok(()),
                    false => Err("unknown tensor".to_owned()),
                }
            }
            Observation::Ram(ram) => self.check_ram(ram),
            Observation::PassBegan(pass) => self.check_begin(pass),
            Observation::PassEnded(pass) => self.check_end(pass),
            Observation::Disk(interval) => self.check_interval(interval),
            Observation::Accessed(window) => self.check_accessed_window(window),
            Observation::TargetExited { .. } => match self.exited_at {
                Some(_) => Err("the engine ended twice".to_owned()),
                None => Ok(()),
            },
        }
    }

    fn existing_model(&self, model: ModelId) -> Result<&Model, String> {
        self.model(model).ok_or("unknown model".to_owned())
    }

    fn check_graph(&self, graph: &ComputeGraph) -> Result<(), String> {
        let model = self.existing_model(graph.model)?;
        if let Some((_, other)) = self.graphs.get(&graph.graph) {
            return if other == graph {
                Ok(())
            } else {
                Err("two graphs have the same number".to_owned())
            };
        }
        let mut sets = BTreeSet::new();
        for product in &graph.selections {
            let tensor = model.tensor(product.tensor).ok_or("unknown tensor")?;
            let set = tensor
                .expert_set
                .ok_or("an expert multiplication with a tensor without experts")?;
            let experts = model.expert_set(set).map_or(0, |set| set.experts);
            if !sets.insert(set) || product.used_per_token > experts {
                return Err("duplicate expert set or too many experts per token".to_owned());
            }
        }
        for read in &graph.reads {
            let tensor = model.tensor(read.tensor).ok_or("unknown tensor")?;
            let by = |access: Access| {
                graph
                    .reads
                    .iter()
                    .any(|r| r.tensor == read.tensor && r.access == access)
            };
            if by(Access::Experts) && by(Access::Rows) {
                return Err("a tensor is read both by row and by expert".to_owned());
            }
            if read.access == Access::Experts
                && !tensor.expert_set.is_some_and(|set| sets.contains(&set))
            {
                return Err(
                    "a tensor is read by expert without an expert multiplication".to_owned(),
                );
            }
        }
        let tensors: BTreeSet<TensorId> = graph.reads.iter().map(|read| read.tensor).collect();
        if usize::try_from(graph.matched).map_or(true, |matched| matched > tensors.len()) {
            return Err("more tensors matched than read".to_owned());
        }
        Ok(())
    }

    fn check_ram(&self, ram: &RamSnapshot) -> Result<(), String> {
        let model = self.existing_model(ram.model)?;
        self.check_runs(model, &ram.pages)?;
        for copy in &ram.copies {
            let size = size_of(model, copy.tensor).ok_or("unknown tensor")?;
            if copy.start > copy.end || copy.end > size {
                return Err("invalid range of a copy".to_owned());
            }
        }
        let mut unlisted: BTreeMap<TensorId, u64> = BTreeMap::new();
        for table in &ram.tables {
            size_of(model, table.tensor).ok_or("unknown tensor")?;
            let sum = unlisted.entry(table.tensor).or_default();
            *sum = sum.saturating_add(table.bytes);
            if *sum > self.own_page_bytes(model, table.tensor) {
                return Err("more bytes in RAM than the table has".to_owned());
            }
        }
        Ok(())
    }

    fn check_runs(&self, model: &Model, runs: &[PageRun]) -> Result<(), String> {
        for run in runs {
            let file = usize::try_from(run.file.0)
                .ok()
                .and_then(|number| model.files().get(number));
            let file = file.ok_or("unknown file")?;
            let pages = file.size_bytes.div_ceil(self.page());
            let nothing = run.pages.start == run.pages.end;
            if run.pages.start > run.pages.end || (!nothing && run.pages.start >= pages) {
                return Err("pages beyond the end of the file".to_owned());
            }
            if run.folio_order > 30 {
                return Err("the folio order is too large".to_owned());
            }
        }
        Ok(())
    }

    fn check_begin(&self, pass: &PassBegan) -> Result<(), String> {
        let (_, graph) = self.graphs.get(&pass.graph).ok_or("unknown graph")?;
        let context = self.context_of_graph(graph);
        if self.begins.iter().any(|(_, other)| other.call == pass.call) {
            return Err("the call has already begun".to_owned());
        }
        if let Some(before) = self.passes_of_context(context).last() {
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
        let graph = self.graph_of(begin);
        let model = self.existing_model(graph.model)?;
        if pass.experts.len() != graph.selections.len() {
            return Err("wrong number of expert lists".to_owned());
        }
        for (product, used_experts) in graph.selections.iter().zip(&pass.experts) {
            let count = expert_count(model, product.tensor);
            let cached = used_experts.cached.as_ref().map(numbers);
            for experts in iter::once(&used_experts.experts).chain(&cached) {
                let is_ascending = experts.windows(2).all(|two| two[0] < two[1]);
                if !is_ascending || experts.iter().any(|expert| u64::from(*expert) >= count) {
                    return Err("expert numbers are out of order or out of range".to_owned());
                }
            }
        }
        let by_row = graph
            .reads
            .iter()
            .filter(|read| read.access == Access::Rows);
        let by_row: BTreeSet<TensorId> = by_row.map(|read| read.tensor).collect();
        let tables: BTreeSet<TensorId> = pass.rows.iter().map(|rows| rows.tensor).collect();
        if by_row != tables || pass.rows.len() != tables.len() {
            return Err("the rows don't match the tables of the graph".to_owned());
        }
        Ok(())
    }

    fn check_interval(&self, interval: &DiskInterval) -> Result<(), String> {
        let model = self.existing_model(interval.model)?;
        let mut before = self
            .intervals
            .iter()
            .filter(|(_, other)| other.model == interval.model);
        if before.any(|(_, other)| other.end > interval.end) {
            return Err("the time of a disk interval goes backwards".to_owned());
        }
        self.check_runs(model, &interval.read)?;
        self.check_runs(model, &interval.evicted)?;
        self.check_runs(model, &interval.direct)?;
        let snapshots = self
            .snapshots
            .iter()
            .filter(|(_, ram)| ram.model == interval.model);
        if let Some(snapshot_line) = snapshots.map(|(line, _)| *line).max() {
            let mut listed = self.pages(model, &interval.read);
            listed.extend(self.pages(model, &interval.evicted));
            listed.extend(self.pages(model, &interval.direct));
            for tensor in self.totals_only_before(interval.model, model, snapshot_line) {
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
        let tables = interval.tables.iter().map(|table| table.tensor);
        let direct_tables = interval.direct_tables.iter().map(|table| table.tensor);
        for tensor in tables.chain(direct_tables) {
            size_of(model, tensor).ok_or("unknown tensor")?;
        }
        for call in &interval.calls {
            if !self.begins.iter().any(|(_, begin)| begin.call == *call) {
                return Err("a disk interval of a pass that never began".to_owned());
            }
        }
        Ok(())
    }

    fn check_accessed_window(&self, window: &AccessedWindow) -> Result<(), String> {
        let model = self.existing_model(window.model)?;
        if self.load_state(window.model) != Some(LoadState::Loaded) || window.start > window.end {
            return Err("the model isn't loaded, or the time is wrong".to_owned());
        }
        let unchecked = window.unchecked.iter().map(|(_, pieces)| pieces);
        // Every tensor and expert that is listed. An expert is identified by its number and by the
        // first tensor of its set.
        let mut listed: Vec<(TensorId, Option<u32>)> = Vec::new();
        for pieces in unchecked.chain([&window.accessed]) {
            listed.extend(pieces.tensors.iter().map(|tensor| (*tensor, None)));
            for (tensor, experts) in &pieces.experts {
                let set = model.tensor(*tensor).and_then(|tensor| tensor.expert_set);
                let set = set.and_then(|set| model.expert_set(set));
                let set = set.ok_or("the tensor has no experts")?;
                if experts.iter().any(|expert| *expert >= set.experts) {
                    return Err("the set has no such expert".to_owned());
                }
                let first = set.tensors[0];
                listed.extend(experts.iter().map(|expert| (first, Some(*expert))));
            }
        }
        if listed
            .iter()
            .any(|(tensor, _)| model.tensor(*tensor).is_none())
        {
            return Err("unknown tensor".to_owned());
        }
        let different: BTreeSet<_> = listed.iter().collect();
        match different.len() == listed.len() {
            true => Ok(()),
            false => Err("listed twice".to_owned()),
        }
    }

    // Models, contexts and passes.

    fn page(&self) -> u64 {
        self.start.as_ref().map_or(4096, |start| start.page.bytes())
    }

    pub fn start(&self) -> Option<&Start> {
        self.start.as_ref()
    }

    pub fn model(&self, model: ModelId) -> Option<&Model> {
        self.models.get(&model).map(|(_, model)| model)
    }

    /// Returns the numbers of all models, including those that were unloaded.
    pub fn model_numbers(&self) -> impl Iterator<Item = ModelId> {
        self.models.keys().copied()
    }

    /// Returns the same numbers in the order in which the models were found.
    pub fn known_models(&self) -> Vec<ModelId> {
        let mut known: Vec<ModelId> = self.model_numbers().collect();
        known.sort_by_key(|model| self.models[model].0);
        known
    }

    pub fn graph_match(&self, point: StatePoint) -> Option<GraphMatch> {
        let graph = self.graph(point)?;
        let tensors: BTreeSet<TensorId> = graph.reads.iter().map(|read| read.tensor).collect();
        Some(GraphMatch {
            tensors: tensors.len().try_into().unwrap_or(u32::MAX),
            matched: graph.matched,
        })
    }

    /// Records that the load state of a model changes at the current line. Does nothing if it's the
    /// same.
    fn set_load_state(&mut self, model: ModelId, load_state: LoadState, at: Time) {
        if self.load_state(model) != Some(load_state) {
            self.load_states.push((self.lines, model, load_state, at));
        }
    }

    fn load_states_of(
        &self,
        model: ModelId,
    ) -> impl DoubleEndedIterator<Item = (usize, LoadState, Time)> {
        let states = self.load_states.iter();
        let states = states.filter(move |(_, id, ..)| *id == model);
        states.map(|(line, _, load_state, at)| (*line, *load_state, *at))
    }

    pub fn load_state(&self, model: ModelId) -> Option<LoadState> {
        self.load_states_of(model).last().map(|(_, now, _)| now)
    }

    /// Returns the line and time at which the model was last unloaded or began to reload before
    /// `line`. Both are 0 if that never happened.
    fn last_unload(&self, model: ModelId, line: usize) -> (usize, Time) {
        let mut before = self.load_states_of(model).rev();
        let left =
            before.find(|(at, load_state, _)| *at < line && *load_state != LoadState::Loaded);
        left.map_or((0, Time(0)), |(line, _, at)| (line, at))
    }

    /// Returns the last line before `line` after which the locations of the model's tensors were
    /// unknown: an unload, a reload, or a pass from before that.
    fn last_reset(&self, model: ModelId, line: usize) -> usize {
        let mut late = self.late_begins.iter().rev();
        let late = late.find(|(at, id)| *at < line && *id == model);
        let unloaded = self.last_unload(model, line).0;
        late.map_or(unloaded, |(at, _)| unloaded.max(*at))
    }

    /// Returns whether a pass began after the last unload or reload of its model.
    fn began_after_last_unload(&self, model: ModelId, begin: &PassBegan) -> bool {
        begin.at >= self.last_unload(model, usize::MAX).1
    }

    /// Returns the models that currently have this load state, and since when.
    fn models_in_state(&self, load_state: LoadState) -> BTreeMap<ModelId, Time> {
        let last = |model: &ModelId| Some((*model, self.load_states_of(*model).last()?));
        let now = self.models.keys().filter_map(last);
        let predicate = now.filter(|(_, (_, now, _))| *now == load_state);
        predicate
            .map(|(model, (.., since))| (model, since))
            .collect()
    }

    /// Returns whether this is an encoder for images or audio.
    fn is_encoder(&self, model: ModelId) -> bool {
        self.models[&model].1.table().architecture == "clip"
    }

    pub fn models(&self) -> Vec<ModelId> {
        let there = [LoadState::Loading, LoadState::Loaded]
            .map(|load_state| self.models_in_state(load_state));
        let mut shown: Vec<ModelId> = there
            .into_iter()
            .flatten()
            .map(|(model, _)| model)
            .collect();
        if shown.iter().all(|model| self.is_encoder(*model)) {
            let unloaded = self.models_in_state(LoadState::Unloaded);
            let last = unloaded.values().max().map_or(0, |last| last.0);
            let late = unloaded
                .into_iter()
                .filter(|(_, at)| at.0 + IDLE_TIMEOUT_NS >= last);
            shown.extend(late.map(|(model, _)| model));
        }
        shown.sort_by_key(|id| {
            let (line, model) = &self.models[id];
            let read = self.graphs.values().filter(|(_, graph)| graph.model == *id);
            let read = read
                .map(|(_, graph)| self.read_bytes(graph))
                .max()
                .unwrap_or(0);
            let bytes = std::cmp::Reverse((read, model.size_bytes()));
            (self.is_encoder(*id), bytes, *line)
        });
        shown
    }

    /// Returns the total size of the tensors in a graph.
    fn read_bytes(&self, graph: &ComputeGraph) -> u64 {
        let tensors: BTreeSet<TensorId> = graph.reads.iter().map(|read| read.tensor).collect();
        let model = self.model(graph.model);
        let size = |tensor: &TensorId| model.and_then(|model| size_of(model, *tensor)).unwrap_or(0);
        tensors.iter().map(size).sum()
    }

    fn max_graph_bytes(&self, context: ContextOfModel) -> u64 {
        let graphs = self.graphs.values().map(|(_, graph)| graph);
        let graphs = graphs.filter(|graph| self.context_of_graph(graph) == context);
        graphs
            .map(|graph| self.read_bytes(graph))
            .max()
            .unwrap_or(0)
    }

    /// Returns the sort key of a model. The model whose graphs read the most bytes comes first. If
    /// two are equal, the one whose context appeared first comes first.
    fn rank(&self, model: ModelId) -> Option<(std::cmp::Reverse<u64>, usize)> {
        let first_line = |context: ContextOfModel| {
            let graphs = self.graphs.values();
            let matching = graphs.filter(|(_, graph)| self.context_of_graph(graph) == context);
            matching.map(|(line, _)| *line).min()
        };
        let graphs = self.graphs.values().map(|(_, graph)| graph);
        let contexts = graphs.filter(|graph| graph.model == model);
        let contexts = contexts.map(|graph| self.context_of_graph(graph));
        contexts
            .filter_map(|context| {
                let max = self.max_graph_bytes(context);
                Some((std::cmp::Reverse(max), first_line(context)?))
            })
            .min()
    }

    fn graph_of(&self, begin: &PassBegan) -> &ComputeGraph {
        &self.graphs[&begin.graph].1
    }

    /// All passes of an encoder are in one list, no matter which context they use.
    fn context_of_graph(&self, graph: &ComputeGraph) -> ContextOfModel {
        match self.is_encoder(graph.model) {
            true => (graph.model, ContextId(0)),
            false => (graph.model, graph.context),
        }
    }

    fn context_of(&self, begin: &PassBegan) -> ContextOfModel {
        self.context_of_graph(self.graph_of(begin))
    }

    /// Whether this is a pass of a text model with input tokens.
    fn has_tokens(&self, begin: &PassBegan) -> bool {
        begin.tokens > 0 && !self.is_encoder(self.graph_of(begin).model)
    }

    /// Returns the passes of a context as indices into `begins`.
    fn passes_of_context(&self, context: ContextOfModel) -> Vec<usize> {
        let of = |index: &usize| self.context_of(&self.begins[*index].1) == context;
        (0..self.begins.len()).filter(of).collect()
    }

    /// Returns the main context before this line.
    fn main_context_before(&self, model: ModelId, line: usize) -> Option<ContextOfModel> {
        let mains = self.main_contexts.iter().rev();
        let mut mains = mains.filter(|(since, (id, _))| *since < line && *id == model);
        mains.next().map(|(_, context)| *context)
    }

    /// Decides whether the context of the latest pass becomes the main one. This happens if it
    /// has run too many passes since the last pass of the main context, because then that one is
    /// probably no longer used. The limit depends on how much of the model each of them reads. A
    /// compute call without input tokens doesn't count, unless the model is an encoder.
    fn update_main_context(&mut self) {
        let can_be_main = |begin: &PassBegan| {
            self.has_tokens(begin) || self.is_encoder(self.graph_of(begin).model)
        };
        let last = self.begins.last();
        let Some((line, begin)) = last.filter(|(_, begin)| can_be_main(begin)) else {
            return;
        };
        let this = self.context_of(begin);
        let Some(main) = self.main_context_before(this.0, *line) else {
            self.main_contexts.push((*line, this));
            return;
        };
        let back = self.begins.iter().rev().map(|(_, begin)| begin);
        let without_main = back.take_while(|begin| self.context_of(begin) != main);
        let own = without_main.filter(|begin| self.context_of(begin) == this);
        let passes = own.filter(|begin| self.has_tokens(begin)).count();
        let (own_bytes, main_bytes) = (self.max_graph_bytes(this), self.max_graph_bytes(main));
        let harmless = match () {
            () if own_bytes > main_bytes => 0,
            () if own_bytes == main_bytes => 1,
            () => 64,
        };
        if passes > harmless {
            self.main_contexts.push((*line, this));
        }
    }

    fn passes_of(&self, model: ModelId) -> Vec<usize> {
        self.main_context_before(model, usize::MAX)
            .map_or(Vec::new(), |context| self.passes_of_context(context))
    }

    fn kept_passes_of(&self, model: ModelId) -> Vec<usize> {
        let passes = self.passes_of(model).into_iter().enumerate();
        let kept = passes.filter(|(nth, _)| self.is_kept(model, *nth));
        kept.map(|(_, index)| index).collect()
    }

    /// Returns whether both models were ever present at the same time.
    fn were_loaded_together(&self, one: ModelId, other: ModelId) -> bool {
        let mut loaded = BTreeSet::new();
        self.load_states.iter().any(|(_, model, load_state, _)| {
            match load_state {
                LoadState::Unloaded => loaded.remove(model),
                _ => loaded.insert(*model),
            };
            loaded.contains(&one) && loaded.contains(&other)
        })
    }

    /// Returns all passes since the last one of this context or of the main one, except for those
    /// from before the model was loaded.
    fn passes_since_previous(&self, index: usize) -> Vec<usize> {
        let (line, begin) = &self.begins[index];
        let (model, _) = self.context_of(begin);
        let counted = [
            Some(self.context_of(begin)),
            self.main_context_before(model, *line),
        ];
        let is_counted = |index: &usize| {
            let context = self.context_of(&self.begins[*index].1);
            counted.contains(&Some(context))
        };
        let load_states = self.load_states_of(model).filter(|(at, ..)| at <= line);
        let loaded_line = load_states.map(|(line, ..)| line).max().unwrap_or(0);
        let previous = (0..index).rev().find(is_counted);
        let first = previous.map_or(0, |previous| previous + 1);
        let is_since_load = |index: &usize| self.begins[*index].0 >= loaded_line;
        (first..index).filter(is_since_load).collect()
    }

    /// Returns a pass and its draft passes. Those are the last 64 passes that other contexts have
    /// run with the same model since the previous pass. Only a pass of the main context has any.
    fn parts_of(&self, index: usize) -> Vec<usize> {
        let (line, begin) = &self.begins[index];
        let context = self.context_of(begin);
        let mut parts = vec![index];
        if self.main_context_before(context.0, line + 1) == Some(context) {
            let has_same_model =
                |other: &usize| self.context_of(&self.begins[*other].1).0 == context.0;
            let mut drafts = self.passes_since_previous(index);
            drafts.retain(has_same_model);
            parts.extend(&drafts[drafts.len().saturating_sub(64)..]);
        }
        parts
    }

    pub fn passes(&self, model: ModelId) -> Vec<Pass> {
        let indices = self.passes_of(model);
        (0..indices.len())
            .filter(|nth| self.is_kept(model, *nth))
            .map(|nth| self.pass(&indices, nth))
            .collect()
    }

    /// Returns how many passes used another context than the main one and aren't draft passes.
    pub fn passes_left_out(&self, model: ModelId) -> usize {
        let Some(main) = self.main_context_before(model, usize::MAX) else {
            return 0;
        };
        let drafts = self.parts.iter().flat_map(|parts| &parts[1..]);
        let mut drafts: BTreeSet<usize> = drafts.copied().collect();
        if self.exited_at.is_none() {
            // The next pass of the main context would include these.
            let last = self.passes_of_context(main).last().copied();
            let loaded = self.load_states_of(model).last();
            let loaded_line = loaded.map_or(0, |(line, ..)| line);
            let is_recent = |index: &usize| {
                let (line, begin) = &self.begins[*index];
                Some(*index) > last && *line >= loaded_line && self.context_of(begin).0 == model
            };
            let recent = (0..self.begins.len()).rev().filter(is_recent);
            drafts.extend(recent.take(64));
        }
        let only_drafts = |context: ContextOfModel| {
            let was_main = self.main_contexts.iter().any(|(_, main)| *main == context);
            !was_main && self.max_graph_bytes(context) < self.max_graph_bytes(main)
        };
        let is_left_out = |(index, (_, begin)): &(usize, &(usize, PassBegan))| {
            let context = self.context_of(begin);
            let is_other = context.0 == model && context != main && !only_drafts(context);
            is_other && self.has_tokens(begin) && !drafts.contains(index)
        };
        self.begins.iter().enumerate().filter(is_left_out).count()
    }

    fn pass(&self, indices: &[usize], nth: usize) -> Pass {
        let begin = &self.begins[indices[nth]].1;
        let graph = self.graph_of(begin);
        let end = self.ends.get(&begin.call);
        let mut shared = BTreeSet::new();
        for (_, interval) in self.intervals_of(indices[nth]) {
            for (other, index) in indices.iter().enumerate() {
                if other != nth && self.is_in(interval, *index) {
                    shared.insert(pass_number(other));
                }
            }
        }
        Pass {
            number: pass_number(nth),
            call: begin.call,
            model: graph.model,
            kind: self.kind(indices[nth]),
            began: begin.at,
            end: match end {
                Some((_, end)) => PassEnd::Completed {
                    ns: end.duration_ns,
                },
                None if nth + 1 < indices.len() || self.is_abandoned(begin) => PassEnd::Missing,
                None => PassEnd::Running,
            },
            tokens: begin.tokens,
            outputs: begin.outputs,
            draft_passes: if self.is_draft(graph.model) || self.is_encoder(graph.model) {
                0
            } else {
                let mut others = self.passes_since_previous(indices[nth]);
                others.retain(|index| self.has_tokens(&self.begins[*index].1));
                others.len().try_into().unwrap_or(u32::MAX)
            },
            disk_shared_with: shared.into_iter().collect(),
            text: end.and_then(|(_, end)| end.text.clone()),
        }
    }

    /// Returns whether the engine reads more of another text model that was loaded at the same time.
    fn is_draft(&self, model: ModelId) -> bool {
        let others = self.models.keys().filter(|other| !self.is_encoder(**other));
        !self.is_encoder(model)
            && others.clone().any(|other| {
                let ranks = self.rank(*other).zip(self.rank(model));
                ranks.is_some_and(|(other, this)| other < this)
                    && self.were_loaded_together(*other, model)
            })
    }

    fn kind(&self, index: usize) -> PassKind {
        let begin = &self.begins[index].1;
        let graph = self.graph_of(begin);
        if self.is_encoder(graph.model) {
            let model = &self.models[&graph.model].1;
            let names = graph
                .reads
                .iter()
                .filter_map(|read| model.tensor(read.tensor));
            let names: Vec<&str> = names.map(|tensor| tensor.name.as_str()).collect();
            let has = |prefix: &str| names.iter().any(|name| name.starts_with(prefix));
            return match (has("a.gen."), has("a.") || has("mm.a.")) {
                (true, _) => PassKind::AudioOutput,
                (false, true) => PassKind::Audio,
                (false, false) => PassKind::Image,
            };
        }
        let is_generating = match self.is_draft(graph.model) {
            true => {
                let continues_text = || graph.computes_logits && self.draft_continues_text(index);
                self.has_all_outputs(begin) || continues_text()
            }
            false => self.generates(index),
        };
        match is_generating {
            true => PassKind::Generating,
            false => PassKind::Prompt,
        }
    }

    fn has_all_outputs(&self, begin: &PassBegan) -> bool {
        begin.outputs >= begin.tokens && self.graph_of(begin).computes_logits
    }

    /// Whether a pass of the main model generates text. Otherwise it processes a prompt.
    fn generates(&self, index: usize) -> bool {
        self.has_all_outputs(&self.begins[index].1) && !self.ends_prompt(index)
    }

    /// Whether a pass only processes the last token of a prompt. Then the previous pass of the
    /// context was full and had no outputs.
    fn ends_prompt(&self, index: usize) -> bool {
        let this = &self.begins[index].1;
        let context = self.context_of(this);
        let before = self.begins[..index].iter().map(|(_, before)| before);
        let mut before =
            before.filter(|before| self.has_tokens(before) && self.context_of(before) == context);
        let most_tokens = before.clone().map(|before| before.tokens).max();
        let is_full = |last: &PassBegan| Some(last.tokens) == most_tokens;
        let ends_full_pass = |last: &PassBegan| last.outputs == 0 && is_full(last);
        this.tokens == 1 && before.next_back().is_some_and(ends_full_pass)
    }

    /// Whether a draft model processes text in this pass that the main model has just generated, or
    /// drafts for several texts.
    fn draft_continues_text(&self, index: usize) -> bool {
        let this = &self.begins[index].1;
        if this.tokens == 0 {
            return false;
        }
        // The last passes of the main model, and those of the draft model after them, up to this one.
        let mut runs: [Vec<(usize, &PassBegan)>; 2] = Default::default();
        let mut model = self.graph_of(this).model;
        let mut run = 1;
        for (index, (_, begin)) in self.begins[..=index].iter().enumerate().rev() {
            if !self.has_tokens(begin) {
                continue;
            }
            if self.graph_of(begin).model != model {
                if run == 0 {
                    break;
                }
                model = self.graph_of(begin).model;
                run = 0;
            }
            runs[run].insert(0, (index, begin));
        }
        let [main, draft] = runs;
        // For each token that the draft model hasn't repeated yet, the index of its pass.
        let mut left: Vec<usize> = Vec::new();
        for (index, main) in &main[main.len().saturating_sub(MAX_COMPARED_PASSES)..] {
            left.extend((0..main.tokens).map(|_| *index));
        }
        let mut repeated = Vec::new();
        for (_, begin) in draft {
            let tokens = usize::try_from(begin.tokens).unwrap();
            // If a pass has outputs, tokens can be missing in it. Then it repeats the next pass with
            // enough of them, and nothing is left of that one.
            let may_omit_tokens = begin.outputs > 0;
            if may_omit_tokens {
                let is_one_pass = |part: &[usize]| part[0] == part[tokens - 1];
                let skipped = left.windows(tokens).position(is_one_pass);
                left.drain(..skipped.unwrap_or(0));
            }
            repeated = left.drain(..tokens.min(left.len())).collect();
            if may_omit_tokens && let Some(last) = repeated.last() {
                left.retain(|index| index != last);
            }
        }
        if u32::try_from(repeated.len()) == Ok(this.tokens) {
            return repeated.iter().all(|index| self.generates(*index));
        }
        let outputs = main.iter().map(|(_, main)| u64::from(main.outputs)).sum();
        u64::from(this.tokens) <= outputs
    }

    // The state after a pass, and the current one.

    pub fn at_pass(&self, model: ModelId, pass: PassNumber) -> Option<StatePoint> {
        let indices = self.passes_of(model);
        let nth = usize::try_from(pass.0.checked_sub(1)?).ok()?;
        let index = *indices.get(nth).filter(|_| self.is_kept(model, nth))?;
        let (began_line, begin) = &self.begins[index];
        let end = self.ends.get(&begin.call).map(|(line, _)| *line);
        let next = indices.get(nth + 1).map(|next| self.begins[*next].0);
        let last_period = self.intervals_of_part(index).last().map(|(line, _)| *line);
        let ram_line = match (end, next) {
            (None, None) => self.lines,
            (end, next) => last_period
                .or(end)
                .or(next.map(|next| next - 1))
                .unwrap_or(0),
        };
        Some(StatePoint {
            model,
            pass: Some(index),
            ram_line,
            location_line: *began_line,
        })
    }

    pub fn current(&self, model: ModelId) -> Option<StatePoint> {
        self.model(model)?;
        let pass = self.passes_of(model).last().copied();
        Some(StatePoint {
            model,
            pass,
            ram_line: self.lines,
            // After the last line, because a late pass has other locations than the current state.
            location_line: self.lines + 1,
        })
    }

    /// Returns the number of the pass, counted among the passes of the main context.
    pub fn number_of_pass(&self, point: StatePoint) -> Option<PassNumber> {
        let index = self
            .passes_of(point.model)
            .iter()
            .position(|index| Some(*index) == point.pass);
        index.map(pass_number)
    }

    pub fn graph(&self, point: StatePoint) -> Option<&ComputeGraph> {
        point.pass.map(|index| self.graph_of(&self.begins[index].1))
    }

    /// Returns the disk intervals of a pass and its draft passes, without those of other models.
    fn intervals_of(&self, index: usize) -> Vec<(usize, &DiskInterval)> {
        let model = self.context_of(&self.begins[index].1).0;
        let intervals = self.intervals.iter();
        let own = intervals
            .filter(|(_, interval)| interval.model == model && self.is_in(interval, index));
        own.map(|(line, interval)| (*line, interval)).collect()
    }

    /// Same as `intervals_of`, but only for the pass itself.
    fn intervals_of_part(&self, index: usize) -> Vec<(usize, &DiskInterval)> {
        let call = self.begins[index].1.call;
        let mut intervals = self.intervals_of(index);
        intervals.retain(|(_, interval)| interval.calls.contains(&call));
        intervals
    }

    /// Returns whether an interval contains a pass or one of its draft passes.
    fn is_in(&self, interval: &DiskInterval, index: usize) -> bool {
        let mut parts = self.parts[index].iter();
        parts.any(|part| interval.calls.contains(&self.begins[*part].1.call))
    }

    // Byte ranges.

    fn query_ranges(&self, model: &Model, pieces: &[Piece]) -> ByteRanges {
        let mut queried = ByteRanges::new();
        for piece in pieces {
            for range in model.ranges(*piece) {
                if range.is_empty() {
                    continue;
                }
                let whole = |(_, tensor): &(TensorId, &tt_model::Tensor)| {
                    let tensor_range = tensor.range;
                    tensor_range.file == range.file
                        && tensor_range.start <= range.start
                        && range.end <= tensor_range.end
                };
                let mut tensors = model.tensors().filter(whole).map(|(id, _)| id);
                let Some(tensor) = tensors.next() else {
                    continue;
                };
                let from = model.tensor(tensor).map_or(0, |tensor| tensor.range.start);
                let ranges = queried.entry(tensor).or_default();
                ranges.push((range.start - from, range.end - from));
                *ranges = merge(std::mem::take(ranges));
            }
        }
        queried
    }

    /// Returns the range of a tensor that is made up of pages without any other data, relative to
    /// its start.
    fn own_pages(&self, model: &Model, tensor: TensorId) -> (u64, u64) {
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

    fn own_page_bytes(&self, model: &Model, tensor: TensorId) -> u64 {
        let (from, to) = self.own_pages(model, tensor);
        to - from
    }

    // The contents of RAM.

    fn memory(&self, model: ModelId, line: usize) -> Memory {
        let mut memory = Memory::default();
        let Some(info) = self.model(model) else {
            return memory;
        };
        let rams = self
            .snapshots
            .iter()
            .filter(|(at, ram)| *at <= line && ram.model == model);
        let intervals = self
            .intervals
            .iter()
            .filter(|(at, interval)| *at <= line && interval.model == model);
        let mut lines: BTreeMap<usize, (Option<&RamSnapshot>, Option<&DiskInterval>)> =
            BTreeMap::new();
        rams.for_each(|(at, ram)| _ = lines.insert(*at, (Some(ram), None)));
        intervals.for_each(|(at, interval)| _ = lines.insert(*at, (None, Some(interval))));
        // The copies are freed when the model is unloaded or loaded again.
        let left = self
            .load_states_of(model)
            .filter(|(_, load_state, _)| *load_state != LoadState::Loaded);
        let late = self.late_begins.iter().filter(|(_, id)| *id == model);
        let left = left.map(|(at, ..)| at).chain(late.map(|(at, _)| *at));
        let left = left.filter(|at| *at <= line);
        left.for_each(|at| _ = lines.entry(at).or_default());
        for (at, (ram, interval)) in lines {
            if ram.is_none() && interval.is_none() {
                memory.copies.clear();
            }
            if let Some(ram) = ram {
                memory.known = true;
                memory.pages.values_mut().for_each(|page| page.0 = false);
                for (page, order) in self.pages(info, &ram.pages) {
                    memory.pages.insert(page, (true, order));
                }
                memory.unlisted.clear();
                for table in &ram.tables {
                    *memory.unlisted.entry(table.tensor).or_default() += table.bytes;
                }
                memory.totals_only = self.totals_only_before(model, info, at);
                memory.copies.clear();
                for tensor in self.known_copies(model, at) {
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
            if let Some(interval) = interval {
                for (page, order) in self.pages(info, &interval.read) {
                    memory.pages.insert(page, (true, order));
                }
                for (page, order) in self.pages(info, &interval.evicted) {
                    memory.pages.insert(page, (false, order));
                }
                let mut totals: BTreeMap<TensorId, (u64, u64)> = BTreeMap::new();
                for table in &interval.tables {
                    let (read, evicted) = totals.entry(table.tensor).or_default();
                    *read = read.saturating_add(table.read_bytes);
                    *evicted = evicted.saturating_add(table.evicted_bytes);
                }
                for (tensor, (read, evicted)) in totals {
                    let unlisted = memory.unlisted.entry(tensor).or_default();
                    let more = *unlisted + read.min(MAX_INTERVAL_BYTES);
                    let left = more.saturating_sub(evicted.min(MAX_INTERVAL_BYTES));
                    *unlisted = left.min(self.own_page_bytes(info, tensor));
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
                .and_then(|number| model.files().get(number));
            let last = file.map_or(0, |file| file.size_bytes.div_ceil(self.page()));
            for page in run.pages.start..run.pages.end.min(last) {
                pages.insert((run.file.0, page), run.folio_order);
            }
        }
        pages
    }

    /// Returns the tensors that are read by row: those that a graph before this line reads this
    /// way, and those for which it's clear from the name, such as the embedding table.
    fn tables_before(&self, model: ModelId, info: &Model, line: usize) -> BTreeSet<TensorId> {
        let by_name = info.tensors().filter(|(_, tensor)| {
            use tt_model::ReadPattern::{ByRow, ByRowAndWhole};
            matches!(tensor.read_pattern, ByRow { .. } | ByRowAndWhole { .. })
        });
        let mut tables: BTreeSet<TensorId> = by_name.map(|(id, _)| id).collect();
        for (at, graph) in self.graphs.values() {
            if *at < line && graph.model == model {
                let rows = graph
                    .reads
                    .iter()
                    .filter(|read| read.access == Access::Rows);
                tables.extend(rows.map(|read| read.tensor));
            }
        }
        tables
    }

    /// Returns the tensors for which a snapshot at this line only reports totals: those that are
    /// read by row, and those without experts that no graph has named yet.
    fn totals_only_before(&self, model: ModelId, info: &Model, line: usize) -> BTreeSet<TensorId> {
        let mut counted: BTreeSet<TensorId> = info.tensors().map(|(id, _)| id).collect();
        for (at, graph) in self.graphs.values() {
            if *at < line && graph.model == model {
                graph
                    .reads
                    .iter()
                    .for_each(|read| _ = counted.remove(&read.tensor));
            }
        }
        for set in info.expert_sets() {
            set.tensors.iter().for_each(|id| _ = counted.remove(id));
        }
        counted.extend(self.tables_before(model, info, line));
        counted
    }

    /// Returns how many of the queried bytes of a copy are in RAM, and for how many this is
    /// unknown.
    fn copy_in_ram(
        &self,
        memory: &Memory,
        tensor: TensorId,
        size: u64,
        ranges: &[(u64, u64)],
    ) -> (u64, u64) {
        let all = total_length(ranges);
        let Some(copy) = memory.copies.get(&tensor) else {
            return (0, all);
        };
        let there = merge(copy.clone());
        let is_part_of_it = 0 < total_length(&there) && total_length(&there) < size;
        if memory.totals_only.contains(&tensor) && is_part_of_it && all < size {
            return (0, all);
        }
        (overlap_length(ranges, &there), 0)
    }

    /// Returns the graphs of a model that were reported or used up to this line, each with the line
    /// where this happened. Those from before the last reset are left out, because the tensors may
    /// have had other locations then.
    fn graphs_up_to(&self, model: ModelId, line: usize) -> Vec<(usize, &ComputeGraph)> {
        let reported = self.graphs.values().map(|(at, graph)| (*at, graph));
        let used = self
            .begins
            .iter()
            .map(|(at, begin)| (*at, self.graph_of(begin)));
        let reset = self.last_reset(model, line);
        let mut graphs: Vec<(usize, &ComputeGraph)> = reported
            .chain(used)
            .filter(|(at, graph)| graph.model == model && reset < *at && *at <= line)
            .collect();
        graphs.sort_by_key(|(at, _)| *at);
        graphs
    }

    /// Returns the results of all memory searches since the last reset, up to this line.
    fn found_locations_up_to(
        &self,
        model: ModelId,
        line: usize,
    ) -> impl DoubleEndedIterator<Item = &FoundLocations> {
        let reset = self.last_reset(model, line);
        let searches = self
            .found_locations
            .iter()
            .filter(move |(at, found)| found.model == model && reset < *at && *at <= line);
        searches.map(|(_, found)| found)
    }

    /// Returns the tensors that the engine reads from a copy according to these graphs and searches.
    fn known_copies(&self, model: ModelId, line: usize) -> BTreeSet<TensorId> {
        let graphs = self.graphs_up_to(model, line).into_iter();
        let reads = graphs.flat_map(|(_, graph)| &graph.reads);
        let read = reads.map(|read| (read.tensor, read.location));
        let searches = self.found_locations_up_to(model, line);
        let found = searches.flat_map(|found| found.tensors.iter().copied());
        read.chain(found)
            .filter(|(_, location)| is_copy(*location))
            .map(|(tensor, _)| tensor)
            .collect()
    }

    /// Returns where the last successful memory search found a tensor. `None` if there wasn't any,
    /// or if a graph names the tensor, because its location takes precedence.
    fn scan_only_location(
        &self,
        model: ModelId,
        tensor: TensorId,
        line: usize,
    ) -> Option<BTreeSet<Location>> {
        if self.locations(model, tensor, line).is_some() {
            return None;
        }
        let locations = |found: &FoundLocations| -> BTreeSet<Location> {
            let copies = found.tensors.iter().filter(|(id, _)| *id == tensor);
            copies.map(|(_, location)| *location).collect()
        };
        let searches = self.found_locations_up_to(model, line).rev();
        searches
            .map(locations)
            .find(|locations| !locations.is_empty())
    }

    /// Returns the locations from which the engine reads a tensor. For each way of reading it, this
    /// is the one in the latest graph that was reported or used up to this line. `None` if no graph
    /// names the tensor.
    fn locations(
        &self,
        model: ModelId,
        tensor: TensorId,
        line: usize,
    ) -> Option<BTreeSet<Location>> {
        let named = self.graphs_up_to(model, line);
        let mut locations = BTreeSet::new();
        for access in [Access::Whole, Access::Rows, Access::Experts] {
            let of = |read: &&Read| read.tensor == tensor && read.access == access;
            let latest = named
                .iter()
                .rev()
                .find(|(_, graph)| graph.reads.iter().any(|r| of(&r)));
            if let Some((_, graph)) = latest {
                locations.extend(graph.reads.iter().filter(of).map(|read| read.location));
            }
        }
        (!locations.is_empty()).then_some(locations)
    }

    /// Returns how many of the queried bytes are in the page cache, and for how many this is
    /// unknown.
    fn file_in_ram(
        &self,
        model: &Model,
        memory: &Memory,
        tensor: TensorId,
        ranges: &[(u64, u64)],
    ) -> (u64, u64) {
        let all = total_length(ranges);
        if !memory.known {
            return (0, all);
        }
        let range = model
            .tensor(tensor)
            .expect("the queried tensor exists")
            .range;
        let mut listed = 0;
        let interior = self.own_pages(model, tensor);
        let mut listed_at_the_border = 0;
        for page in range.start / self.page()..range.end.div_ceil(self.page()) {
            if memory
                .pages
                .get(&(range.file.0, page))
                .is_some_and(|(in_ram, _)| *in_ram)
            {
                let bytes = self.queried_bytes_of_page(page, range.start, range.end);
                listed += overlap_length(ranges, &[bytes]);
                if !(interior.0 <= bytes.0 && bytes.1 <= interior.1) {
                    listed_at_the_border += overlap_length(ranges, &[bytes]);
                }
            }
        }
        let unlisted = memory.unlisted.get(&tensor).copied().unwrap_or(0);
        let hidden_asked = overlap_length(ranges, &[interior]);
        if unlisted == 0 {
            (listed, 0)
        } else if hidden_asked == interior.1 - interior.0 {
            (listed.saturating_add(unlisted).min(all), 0)
        } else if unlisted == interior.1 - interior.0 {
            (listed_at_the_border + hidden_asked, 0)
        } else {
            (listed_at_the_border, hidden_asked)
        }
    }

    /// Returns the part of a page that belongs to a tensor, relative to the start of the tensor.
    fn queried_bytes_of_page(&self, page: u64, start: u64, end: u64) -> (u64, u64) {
        let from = (page * self.page()).clamp(start, end);
        let to = ((page + 1) * self.page()).clamp(start, end);
        (from - start, to - start)
    }

    // What a pass used.

    /// Returns how many of the queried bytes a pass and its draft passes are known to have used from
    /// these locations, and if they may have used more, the reason why this is unknown.
    fn used_by_pass(
        &self,
        model: &Model,
        index: usize,
        tensor: TensorId,
        ranges: &[(u64, u64)],
        locations: &[Location],
    ) -> (Option<u64>, Option<Reason>) {
        let mut parts = self.parts[index].clone();
        parts.retain(|part| !self.accesses(*part, tensor, locations).is_empty());
        match parts[..] {
            [] => (None, None),
            [part] => self.used_by_part(model, part, tensor, ranges, locations),
            _ => {
                let used = self.combined_usage(model, &parts, tensor, ranges, locations);
                let whole = Some(total_length(ranges)) == size_of(model, tensor);
                let mut parts = parts.iter();
                let reason =
                    parts.find_map(|part| self.unknown_reason(*part, tensor, whole, locations));
                let is_more = used.may_be_more && used.bytes() < total_length(ranges);
                (
                    Some(used.bytes()).filter(|bytes| *bytes > 0),
                    reason.filter(|_| is_more),
                )
            }
        }
    }

    /// Returns why it isn't completely known what one part of a pass used of a tensor.
    fn unknown_reason(
        &self,
        index: usize,
        tensor: TensorId,
        whole: bool,
        locations: &[Location],
    ) -> Option<Reason> {
        let accesses = self.accesses(index, tensor, locations);
        let begin = &self.begins[index].1;
        let Some((_, end)) = self.ends.get(&begin.call) else {
            return (!accesses.is_empty()).then_some(Reason::NotEnded);
        };
        if accesses.is_empty() || accesses.contains(&Access::Whole) {
            None
        } else if accesses.contains(&Access::Rows) {
            let has_rows = self.rows(index, tensor) > 0;
            (has_rows && !whole).then_some(Reason::RowsRevealText)
        } else if self.are_experts_known(index, tensor).0 {
            None
        } else {
            self.used_experts(index, tensor, end).0.incomplete.clone()
        }
    }

    /// Same as `used_by_pass`, but without the draft passes.
    fn used_by_part(
        &self,
        model: &Model,
        index: usize,
        tensor: TensorId,
        ranges: &[(u64, u64)],
        locations: &[Location],
    ) -> (Option<u64>, Option<Reason>) {
        let begin = &self.begins[index].1;
        let access: BTreeSet<u8> = self
            .accesses(index, tensor, locations)
            .into_iter()
            .map(access_rank)
            .collect();
        if access.is_empty() {
            return (None, None);
        }
        let Some((_, end)) = self.ends.get(&begin.call) else {
            return (None, Some(Reason::NotEnded));
        };
        let size = size_of(model, tensor).expect("the queried tensor exists");
        let all = total_length(ranges);
        if access.contains(&access_rank(Access::Whole)) {
            return (Some(all), None);
        }
        if access.contains(&access_rank(Access::Rows)) {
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
                _ => (None, Some(Reason::RowsRevealText)),
            };
        }
        let (experts, per_token) = self.used_experts(index, tensor, end);
        let slice = size / expert_count(model, tensor);
        let found: Vec<(u64, u64)> = slices(&experts.experts, slice);
        let certain_bytes = overlap_length(ranges, &found);
        let count = experts.experts.len();
        let complete = begin.tokens == 1 && per_token > 0 && count >= per_token;
        let Some(reason) = experts.incomplete.clone().filter(|_| !complete) else {
            return ((certain_bytes > 0).then_some(certain_bytes), None);
        };
        let mut certain_bytes = certain_bytes;
        if all == size && per_token > 0 {
            certain_bytes =
                certain_bytes.max(slice * u64::try_from(per_token).expect("fits in u64"));
            if begin.tokens == 1 {
                return (Some(certain_bytes), None);
            }
        }
        let uncertain_reason = (certain_bytes < all).then_some(reason);
        (
            (certain_bytes > 0).then_some(certain_bytes),
            uncertain_reason,
        )
    }

    /// Returns the ways in which the graph of a pass reads a tensor from these locations.
    fn accesses(&self, index: usize, tensor: TensorId, locations: &[Location]) -> Vec<Access> {
        let graph = self.graph_of(&self.begins[index].1);
        let reads = graph.reads.iter().filter(|read| read.tensor == tensor);
        let mut from = reads.filter(|read| locations.contains(&read.location));
        let mut accesses = vec![Access::Whole, Access::Rows, Access::Experts];
        let named: Vec<Access> = from.by_ref().map(|read| read.access).collect();
        accesses.retain(|access| named.contains(access));
        accesses
    }

    fn rows(&self, index: usize, tensor: TensorId) -> u64 {
        let end = self.ends.get(&self.begins[index].1.call);
        let rows = end.and_then(|(_, end)| end.rows.iter().find(|rows| rows.tensor == tensor));
        rows.map_or(0, |rows| rows.rows)
    }

    fn has_ended(&self, index: usize) -> bool {
        self.ends.contains_key(&self.begins[index].1.call)
    }

    fn used_experts<'a>(
        &self,
        index: usize,
        tensor: TensorId,
        end: &'a PassEnded,
    ) -> (&'a UsedExperts, usize) {
        let graph = self.graph_of(&self.begins[index].1);
        let model = self
            .model(graph.model)
            .expect("the model of a graph exists");
        let set = |tensor| model.tensor(tensor).and_then(|tensor| tensor.expert_set);
        let nth = graph
            .selections
            .iter()
            .position(|product| set(product.tensor) == set(tensor));
        let nth = nth.expect("a tensor that is read by expert has an expert multiplication");
        let per_token =
            usize::try_from(graph.selections[nth].used_per_token).expect("fits in usize");
        (&end.experts[nth], per_token)
    }

    /// Returns the experts of a tensor that were in the engine's expert cache when it looked up those
    /// that an ended pass uses. `None` if it didn't look them up, or if the result is unknown.
    fn cached_experts(&self, index: usize, tensor: TensorId) -> Option<Vec<u32>> {
        let begin = &self.begins[index].1;
        let (_, end) = self.ends.get(&begin.call)?;
        let graph = self.graph_of(begin);
        let model = self.model(graph.model)?;
        let is_bias = model.tensor(tensor)?.name.ends_with(".bias");
        let set = |tensor| model.tensor(tensor)?.expert_set;
        let set_of_tensor = set(tensor).filter(|_| !is_bias)?;
        let mut selections = graph.selections.iter();
        let nth = selections.position(|selection| set(selection.tensor) == Some(set_of_tensor))?;
        end.experts[nth].cached.as_ref().map(numbers)
    }

    /// Returns the queried bytes of a tensor that were in the engine's expert cache.
    fn cached_ranges(
        &self,
        model: &Model,
        index: usize,
        tensor: TensorId,
        ranges: &[(u64, u64)],
    ) -> Vec<(u64, u64)> {
        let size = size_of(model, tensor).expect("the queried tensor exists");
        let slice = size / expert_count(model, tensor);
        let cached = self.cached_experts(index, tensor);
        cached.map_or(Vec::new(), |experts| {
            intersection(ranges, &slices(&experts, slice))
        })
    }

    pub fn cache_lookups(&self, point: StatePoint, pieces: &[Piece]) -> Option<CacheLookups> {
        let (model, index) = (self.model(point.model)?, point.pass?);
        let mut lookups = CacheLookups::default();
        let mut queried: BTreeSet<(SetId, u32)> = BTreeSet::new();
        let (mut used, mut cached) = (queried.clone(), queried.clone());
        for (tensor, ranges) in self.query_ranges(model, pieces) {
            let Some(experts) = self.cached_experts(index, tensor) else {
                continue;
            };
            let end = &self.ends[&self.begins[index].1.call].1;
            let used_experts = self.used_experts(index, tensor, end).0;
            if !self.are_experts_known(index, tensor).0 {
                return None;
            }
            let in_cache = self.cached_ranges(model, index, tensor, &ranges);
            lookups.cached_bytes += total_length(&in_cache);
            let set = model.tensor(tensor)?.expert_set?;
            let slice = size_of(model, tensor)? / expert_count(model, tensor);
            let in_set = |experts: &[u32]| -> Vec<(SetId, u32)> {
                experts.iter().map(|expert| (set, *expert)).collect()
            };
            let all: Vec<u32> = (0..model.expert_set(set)?.experts).collect();
            let is_queried = |expert: &u32| overlap_length(&ranges, &slices(&[*expert], slice)) > 0;
            queried.extend(in_set(&all).iter().filter(|(_, expert)| is_queried(expert)));
            used.extend(in_set(&used_experts.experts));
            cached.extend(in_set(&experts));
        }
        let number = |experts: &dyn Fn(&(SetId, u32)) -> bool| {
            let number = queried.iter().filter(|expert| experts(expert)).count();
            u64::try_from(number).expect("fits in u64")
        };
        lookups.experts = number(&|_| true);
        lookups.used = number(&|expert| used.contains(expert));
        lookups.hits = number(&|expert| used.contains(expert) && cached.contains(expert));
        lookups.cached = number(&|expert| cached.contains(expert));
        (!queried.is_empty()).then_some(lookups)
    }

    fn usage(
        &self,
        model: &Model,
        index: usize,
        queried: &ByteRanges,
        locations: &[Location],
    ) -> Usage {
        let mut sum = 0;
        let mut cause = None;
        for (tensor, ranges) in queried {
            let (certain_bytes, uncertain_reason) =
                self.used_by_pass(model, index, *tensor, ranges, locations);
            sum += certain_bytes.unwrap_or(0);
            cause = cause.or(uncertain_reason);
        }
        match (Some(sum).filter(|sum| *sum > 0), cause) {
            (None, None) => Usage::No,
            (None, Some(reason)) => Usage::Unknown(reason),
            (Some(sum), None) => Usage::Yes(Amount::Exactly(sum)),
            (Some(sum), Some(_)) => Usage::Yes(Amount::AtLeast(sum)),
        }
    }

    // Disk reads.

    /// Returns what was read in these intervals. `run` contains the passes that the query is about.
    fn disk_activity(
        &self,
        model: ModelId,
        intervals: &[&DiskInterval],
        run: &[usize],
        queried: &ByteRanges,
    ) -> Option<DiskActivity> {
        if intervals.is_empty() {
            return None;
        }
        let info = self.model(model)?;
        let mut sum = DiskActivity::default();
        let (mut used_bytes, mut used_more) = (0u64, false);
        // Size of the rows that each pass looked up, minus the disk reads already attributed to
        // them.
        let mut left: BTreeMap<(TensorId, usize), u64> = BTreeMap::new();
        for interval in intervals {
            let ran = |index: &usize| {
                let begin = &self.begins[*index].1;
                self.graph_of(begin).model == model && interval.calls.contains(&begin.call)
            };
            // A part of a queried pass can use what was read during another part.
            let queried_parts = run.iter().map(|index| &self.parts[*index]);
            let queried_parts = queried_parts.filter(|parts| parts.iter().any(ran));
            let passes = (0..self.begins.len()).filter(ran);
            let passes: BTreeSet<usize> = passes.chain(queried_parts.flatten().copied()).collect();
            let (mut read_pages, gone_pages) = (
                self.pages(info, &interval.read),
                self.pages(info, &interval.evicted),
            );
            read_pages.extend(self.pages(info, &interval.direct));
            let mut moved = 0;
            for (tensor, ranges) in queried {
                let range = info
                    .tensor(*tensor)
                    .expect("the queried tensor exists")
                    .range;
                let whole = total_length(ranges) == range.len_bytes();
                let in_pages = |pages: &BTreeMap<(u32, u64), u8>, ranges: &[(u64, u64)]| {
                    let file_pages = pages.keys().filter(|(file, _)| *file == range.file.0);
                    file_pages
                        .map(|(_, page)| self.queried_bytes_of_page(*page, range.start, range.end))
                        .map(|bytes| overlap_length(ranges, &[bytes]))
                        .sum::<u64>()
                };
                let unlisted = |bytes: fn(&TableTraffic) -> u64| {
                    let own_tables = interval
                        .tables
                        .iter()
                        .filter(|table| table.tensor == *tensor);
                    let sum =
                        own_tables.fold(0, |sum: u64, table| sum.saturating_add(bytes(table)));
                    sum.min(MAX_INTERVAL_BYTES)
                };
                let direct = interval.direct_tables.iter();
                let direct = direct.filter(|table| table.tensor == *tensor);
                let direct = direct.fold(0, |sum: u64, table| sum.saturating_add(table.bytes));
                let (hidden_read, hidden_evicted) = (
                    unlisted(|table| table.read_bytes) + direct.min(MAX_INTERVAL_BYTES),
                    unlisted(|table| table.evicted_bytes),
                );
                if !whole && (hidden_read > 0 || hidden_evicted > 0) {
                    return None;
                }
                let read = in_pages(&read_pages, ranges) + hidden_read;
                let evicted = in_pages(&gone_pages, ranges) + hidden_evicted;
                let mut parts = Vec::new();
                let mut more = false;
                for pass in &passes {
                    for access in self.accesses(*pass, *tensor, &[Location::File]) {
                        if !self.has_ended(*pass) {
                            more = true;
                            continue;
                        }
                        let found = self.known_ranges(info, *pass, *tensor, access, ranges);
                        more |= match access {
                            Access::Whole => false,
                            Access::Rows => !whole && self.rows(*pass, *tensor) > 0,
                            // If only the total is known, the bytes may belong to any expert.
                            Access::Experts => {
                                let (all_known, some) = self.are_experts_known(*pass, *tensor);
                                !all_known || (some && hidden_read > 0)
                            }
                        };
                        // The engine didn't read these experts from the file.
                        let cached = match access {
                            Access::Experts => self.cached_ranges(info, *pass, *tensor, ranges),
                            Access::Whole | Access::Rows => Vec::new(),
                        };
                        parts.extend(difference(&found, &cached));
                    }
                }
                let parts = merge(parts);
                let mut used = in_pages(&read_pages, &parts);
                if total_length(&parts) == total_length(ranges) {
                    used = read;
                } else if whole {
                    for pass in &passes {
                        if !self
                            .accesses(*pass, *tensor, &[Location::File])
                            .contains(&Access::Rows)
                        {
                            continue;
                        }
                        let rows = self
                            .rows(*pass, *tensor)
                            .saturating_mul(row_bytes(info, *tensor));
                        let left = left
                            .entry((*tensor, *pass))
                            .or_insert(rows.min(range.len_bytes()));
                        let found = (*left).min(read - used);
                        *left -= found;
                        used += found;
                    }
                }
                sum.read_bytes = sum.read_bytes.saturating_add(read);
                used_bytes = used_bytes.saturating_add(used);
                used_more |= more && used < read;
                sum.evicted_bytes = sum.evicted_bytes.saturating_add(evicted);
                moved += read + evicted;
            }
            sum.uncertain |= interval.uncertain && moved > 0;
        }
        sum.used = match used_more {
            true => Amount::AtLeast(used_bytes),
            false => Amount::Exactly(used_bytes),
        };
        Some(sum)
    }

    /// Returns whether all experts that an ended pass used of this tensor are known, and whether any of
    /// them are that weren't in the engine's expert cache.
    fn are_experts_known(&self, index: usize, tensor: TensorId) -> (bool, bool) {
        let begin = &self.begins[index].1;
        let (experts, per_token) = self.used_experts(index, tensor, &self.ends[&begin.call].1);
        let found = experts.experts.len();
        let is_complete_token = begin.tokens == 1 && per_token > 0 && found >= per_token;
        let cached = self.cached_experts(index, tensor);
        let is_cached = |expert: &u32| cached.iter().flatten().any(|cached| cached == expert);
        let from_file = experts.experts.iter().any(|expert| !is_cached(expert));
        (experts.incomplete.is_none() || is_complete_token, from_file)
    }

    /// Returns the queried ranges that an ended pass is known to have read in this way. For rows,
    /// only their number is known, so the result is empty.
    fn known_ranges(
        &self,
        model: &Model,
        index: usize,
        tensor: TensorId,
        access: Access,
        ranges: &[(u64, u64)],
    ) -> Vec<(u64, u64)> {
        match access {
            Access::Whole => ranges.to_vec(),
            Access::Rows => Vec::new(),
            Access::Experts => {
                let (_, end) = &self.ends[&self.begins[index].1.call];
                let size = size_of(model, tensor).expect("the queried tensor exists");
                let experts = &self.used_experts(index, tensor, end).0.experts;
                intersection(ranges, &slices(experts, size / expert_count(model, tensor)))
            }
        }
    }

    // Queries.

    /// Returns the location of the queried bytes, and how many bytes in the page cache aren't needed
    /// because the engine reads a copy.
    fn bytes_by_location(
        &self,
        point: StatePoint,
        queried: &ByteRanges,
    ) -> (BytesByLocation, Amount) {
        let model = self.model(point.model).expect("the model exists");
        let memory = self.memory(point.model, point.ram_line);
        let mut locations = BytesByLocation::default();
        // Bytes in the page cache that aren't needed because the engine reads a copy, and bytes for
        // which this is unknown.
        let (mut unused_cache, mut possibly_unused_cache) = (0, 0);
        for (tensor, ranges) in queried {
            let all = total_length(ranges);
            let known = |in_ram_bytes, unknown_bytes| Residency {
                in_ram_bytes,
                not_in_ram_bytes: all - in_ram_bytes - unknown_bytes,
                unknown_bytes,
            };
            let (in_ram, unknown) = self.file_in_ram(model, &memory, *tensor, ranges);
            let named = self.locations(point.model, *tensor, point.location_line);
            let found = self.scan_only_location(point.model, *tensor, point.location_line);
            match (&named, &found) {
                (Some(_), _) => {}
                (None, Some(_)) => locations.scan_only_bytes += all,
                (None, None) => locations.assumed_file_bytes += all,
            }
            let at = named.or(found);
            let at = at.unwrap_or_else(|| BTreeSet::from([Location::File]));
            for location in &at {
                let (sum, part) = match location {
                    Location::File => (&mut locations.file, known(in_ram, unknown)),
                    Location::Gpu => (&mut locations.gpu, known(all, 0)),
                    Location::Unknown => (&mut locations.unknown, known(0, all)),
                    Location::Repacked | Location::Copied => {
                        let size = size_of(model, *tensor).expect("the queried tensor exists");
                        let (in_ram, unknown) = self.copy_in_ram(&memory, *tensor, size, ranges);
                        let part = known(in_ram, unknown);
                        let converted = *location == Location::Repacked;
                        (
                            if converted {
                                &mut locations.repacked
                            } else {
                                &mut locations.copied
                            },
                            part,
                        )
                    }
                };
                sum.in_ram_bytes += part.in_ram_bytes;
                sum.not_in_ram_bytes += part.not_in_ram_bytes;
                sum.unknown_bytes += part.unknown_bytes;
            }
            if at.contains(&Location::File) {
                // The engine reads these pages, so they are needed.
            } else if at.contains(&Location::Unknown) {
                possibly_unused_cache += in_ram + unknown;
            } else {
                unused_cache += in_ram;
                possibly_unused_cache += unknown;
            }
        }
        let unused_cache = match possibly_unused_cache {
            0 => Amount::Exactly(unused_cache),
            _ => Amount::AtLeast(unused_cache),
        };
        (locations, unused_cache)
    }

    /// Same as `bytes_by_location`, but experts in the engine's expert cache count as in GPU memory.
    fn bytes_by_location_with_cache(
        &self,
        point: StatePoint,
        queried: &ByteRanges,
    ) -> BytesByLocation {
        let model = self.model(point.model).expect("the model exists");
        // The cache of an earlier load doesn't exist anymore.
        let is_past = point.location_line <= self.lines;
        let has_cache = |index: &usize| {
            is_past || self.began_after_last_unload(point.model, &self.begins[*index].1)
        };
        let pass = point.pass.filter(has_cache);
        let (mut others, mut cached_bytes) = (ByteRanges::new(), 0);
        for (tensor, ranges) in queried {
            let cached = pass.map_or(Vec::new(), |pass| {
                self.cached_ranges(model, pass, *tensor, ranges)
            });
            cached_bytes += total_length(&cached);
            let others_of_tensor = difference(ranges, &cached);
            if !others_of_tensor.is_empty() {
                others.insert(*tensor, others_of_tensor);
            }
        }
        let (mut locations, _) = self.bytes_by_location(point, &others);
        locations.gpu.in_ram_bytes += cached_bytes;
        locations
    }

    pub fn stats(&self, point: StatePoint, pieces: &[Piece]) -> Stats {
        let model = self.model(point.model).expect("the model exists");
        let queried = self.query_ranges(model, pieces);
        let (locations, unused_cache) = self.bytes_by_location(point, &queried);
        let used = point.pass.map_or(Usage::No, |pass| {
            self.usage(model, pass, &queried, ALL_LOCATIONS)
        });
        let mut last_use = None;
        for (nth, index) in self.passes_of(point.model).into_iter().enumerate() {
            let up_to_this = point.pass.is_some_and(|this| index <= this);
            let is_asked = up_to_this && self.is_kept(point.model, nth);
            if is_asked
                && matches!(
                    self.usage(model, index, &queried, ALL_LOCATIONS),
                    Usage::Yes(_)
                )
            {
                last_use = Some(pass_number(nth));
            }
        }
        Stats {
            size_bytes: queried.values().map(|ranges| total_length(ranges)).sum(),
            locations,
            locations_with_cache: self.bytes_by_location_with_cache(point, &queried),
            unused_cache,
            used,
            disk: point.pass.and_then(|pass| {
                let intervals: Vec<&DiskInterval> =
                    self.intervals_of(pass).iter().map(|p| p.1).collect();
                let disk = self.disk_activity(point.model, &intervals, &[pass], &queried)?;
                let is_partial = self.is_partial(pass);
                Some(DiskActivity { is_partial, ..disk })
            }),
            last_use,
        }
    }

    pub fn reads_after_pass(&self, point: StatePoint, pieces: &[Piece]) -> Option<DiskActivity> {
        let model = self.model(point.model)?;
        let intervals = self.intervals_after(point);
        let queried = self.query_ranges(model, pieces);
        self.disk_activity(point.model, &intervals, &[], &queried)
    }

    pub fn unattributed_reads_after_pass(&self, point: StatePoint) -> Option<UnattributedReads> {
        sum_unattributed(&self.intervals_after(point))
    }

    /// Returns the disk intervals of a model after the last one with a pass, each with its line and
    /// the time at which it began.
    fn intervals_since_pass(&self, model: ModelId) -> Vec<(usize, u64, &DiskInterval)> {
        let (_, _, found_at) = self.load_states_of(model).next().expect("the model exists");
        let (mut began, mut intervals) = (found_at, Vec::new());
        for (line, interval) in &self.intervals {
            if interval.model != model {
                continue;
            }
            let has_pass = self.begins.iter().any(|(_, begin)| {
                self.graph_of(begin).model == model && interval.calls.contains(&begin.call)
            });
            if has_pass {
                intervals.clear();
            } else {
                intervals.push((*line, began.min(interval.end).0, interval));
            }
            began = interval.end;
        }
        intervals
    }

    /// Whether the session still has all intervals since the last pass of a model after it has
    /// dropped old passes. It also drops the intervals that were reported before the oldest pass
    /// that is left.
    pub fn has_intervals_since_pass(&self, model: ModelId) -> bool {
        let oldest_pass = self.kept_passes_of(model).first().copied();
        let oldest_line = oldest_pass.map_or(0, |index| self.begins[index].0);
        let intervals = self.intervals_since_pass(model);
        intervals.iter().all(|(line, ..)| *line > oldest_line)
    }

    fn is_working(&self, wanted: Source) -> bool {
        let start = self.start.as_ref().map(|start| &start.sources);
        let mut states = start.into_iter().flatten().chain(&self.source_changes);
        let last = states.rfind(|(source, _)| *source == wanted);
        last.is_some_and(|(_, state)| *state == SourceState::Working)
    }

    /// Returns the windows that were reported after the last load of the model had finished, and
    /// that didn't begin before that.
    fn windows_since_load(&self, model: ModelId) -> Vec<&AccessedWindow> {
        let mut loads = self.finished_loads.iter().rev();
        let last = loads.find(|(_, id, _)| *id == model);
        let (loaded_line, loaded_at) = last.map_or((0, Time(0)), |(line, _, at)| (*line, *at));
        let from = self.last_unload(model, usize::MAX).0.max(loaded_line);
        let windows = self.accessed_windows.iter();
        let windows = windows.filter(|(line, window)| window.model == model && *line > from);
        let windows = windows.map(|(_, window)| window);
        windows.filter(|window| window.start >= loaded_at).collect()
    }

    /// Looks up every tensor and expert that overlaps the pieces in the lists of the last window.
    pub fn accessed(&self, model: ModelId, pieces: &[Piece]) -> Option<Accessed> {
        let of_load = self.windows_since_load(model);
        let window = *of_load.last()?;
        if !self.is_working(Source::Accessed) {
            return None;
        }
        let info = self.model(model)?;
        let mut sum = Accessed {
            start: window.start,
            end: window.end,
            ..Accessed::default()
        };
        for (tensor, ranges) in self.query_ranges(info, pieces) {
            let set_of = |tensor| info.tensor(tensor).and_then(|tensor| tensor.expert_set);
            // Whether any window lists the tensor or any expert of its set as accessed, or with a
            // reason that could be an access.
            let is_listed = |list: &PieceList| {
                let mut sets = list
                    .experts
                    .iter()
                    .filter(|(_, experts)| !experts.is_empty());
                let own = set_of(tensor);
                list.tensors.contains(&tensor)
                    || sets.any(|(other, _)| own.is_some() && set_of(*other) == own)
            };
            let was_ever_seen = of_load.iter().any(|window| {
                let unchecked = window.unchecked.iter();
                let mut unchecked = unchecked
                    .filter(|(reason, _)| match reason {
                        UncheckedReason::NotMapped | UncheckedReason::RemovedEntry => false,
                        UncheckedReason::RowsRevealText
                        | UncheckedReason::SharedEntry
                        | UncheckedReason::Changed => true,
                    })
                    .map(|(_, list)| list);
                is_listed(&window.accessed) || unchecked.any(is_listed)
            });
            // Returns whether a list contains the tensor or, if `expert` is set, the expert.
            let contains = |list: &PieceList, expert: Option<u64>| match expert {
                None => list.tensors.contains(&tensor),
                Some(expert) => list.experts.iter().any(|(other, experts)| {
                    let mut experts = experts.iter().map(|expert| u64::from(*expert));
                    set_of(*other) == set_of(tensor) && experts.any(|other| other == expert)
                }),
            };
            let mut add = |expert: Option<u64>, bytes: u64| {
                let mut unchecked = window.unchecked.iter();
                let unchecked = unchecked.find(|(_, pieces)| contains(pieces, expert));
                let reason = unchecked.map(|(reason, _)| reason);
                let is_accessed = contains(&window.accessed, expert);
                if !is_accessed && reason.is_none() && !was_ever_seen {
                    sum.never_seen_bytes += bytes;
                }
                let sum = match reason {
                    _ if is_accessed => &mut sum.accessed_bytes,
                    None => &mut sum.not_seen_bytes,
                    Some(UncheckedReason::RowsRevealText) => &mut sum.table_bytes,
                    Some(UncheckedReason::SharedEntry) => &mut sum.shared_bytes,
                    Some(UncheckedReason::Changed | UncheckedReason::RemovedEntry) => {
                        &mut sum.changed_bytes
                    }
                    Some(UncheckedReason::NotMapped) => &mut sum.not_mapped_bytes,
                };
                *sum += bytes;
            };
            let unchecked = window.unchecked.iter().map(|(_, pieces)| pieces);
            let mut lists = unchecked.chain([&window.accessed]);
            if set_of(tensor).is_none() || lists.any(|list| contains(list, None)) {
                add(None, total_length(&ranges));
                continue;
            }
            let experts = expert_count(info, tensor);
            let slice = size_of(info, tensor)? / experts;
            for expert in 0..experts {
                let own = [(expert * slice, (expert + 1) * slice)];
                add(Some(expert), overlap_length(&ranges, &own));
            }
        }
        Some(sum)
    }

    /// Returns the end of the latest disk interval of a model.
    fn last_interval_end(&self, model: ModelId) -> Option<u64> {
        let mut latest = self.intervals.iter().rev();
        let (_, last) = latest.find(|(_, interval)| interval.model == model)?;
        Some(last.end.0)
    }

    pub fn latest_reads(
        &self,
        model: ModelId,
        duration_ns: u64,
        pieces: &[Piece],
    ) -> Option<DiskActivity> {
        let until = self
            .last_interval_end(model)
            .filter(|_| self.is_working(Source::Disk))?;
        let is_recent = |(_, began, interval): &(usize, u64, &DiskInterval)| {
            let sum = u128::from(*began) + u128::from(interval.end.0);
            interval.end.0 == until || u128::from(until) - sum / 2 < u128::from(duration_ns)
        };
        let intervals = self.intervals_since_pass(model).into_iter();
        let intervals: Vec<&DiskInterval> = intervals
            .filter(is_recent)
            .map(|(.., interval)| interval)
            .collect();
        let queried = self.query_ranges(self.model(model)?, pieces);
        let disk = match intervals.is_empty() {
            true => DiskActivity::default(),
            false => self.disk_activity(model, &intervals, &[], &queried)?,
        };
        Some(DiskActivity {
            used: Amount::AtLeast(0),
            ..disk
        })
    }

    pub fn reads_by_time(&self, model: ModelId, slice_ns: u64, count: usize) -> Vec<BytesRead> {
        if !self.is_working(Source::Disk) {
            return Vec::new();
        }
        let info = self.model(model).expect("the model exists");
        let all: Vec<Piece> = info.tensors().map(|(id, _)| Piece::Tensor(id)).collect();
        let all = self.query_ranges(info, &all);
        let intervals = self.intervals_since_pass(model);
        let until = self.last_interval_end(model).unwrap_or(0);
        // How long ago each interval ended, how long it lasted, and how much was read in it.
        let intervals: Vec<(u64, u64, u64, u64)> = intervals
            .into_iter()
            .map(|(_, began, interval)| {
                let activity = self.disk_activity(model, &[interval], &[], &all);
                let read_bytes = activity.expect("all tensors are asked").read_bytes;
                (
                    until - interval.end.0,
                    (interval.end.0 - began).max(1),
                    read_bytes.saturating_add(interval.reread_bytes),
                    interval.other_bytes,
                )
            })
            .collect();
        let known_ns = intervals.iter().map(|(ended, lasted, ..)| ended + lasted);
        let known_ns = known_ns.max().unwrap_or(0);
        let slices = (0..count).map(|slice| u64::try_from(slice).unwrap() * slice_ns);
        let slices = slices.take_while(|start| *start < known_ns);
        // The part of an interval's bytes that was read in the last `age` nanoseconds.
        let part = |bytes: u64, ended: u64, lasted: u64, age: u64| {
            let inside = age.saturating_sub(ended).min(lasted);
            u64::try_from(u128::from(bytes) * u128::from(inside) / u128::from(lasted)).unwrap()
        };
        let read = |start: u64| {
            let mut sum = BytesRead::default();
            for (ended, lasted, model, other) in &intervals {
                let in_slice = |bytes: u64| {
                    part(bytes, *ended, *lasted, start + slice_ns)
                        - part(bytes, *ended, *lasted, start)
                };
                sum.model = sum.model.saturating_add(in_slice(*model));
                sum.other = sum.other.saturating_add(in_slice(*other));
            }
            sum
        };
        slices.map(read).collect()
    }

    /// Returns the disk intervals between a pass and the next one, or before the first pass, without
    /// those of draft passes that are a part of the next one.
    fn intervals_after(&self, point: StatePoint) -> Vec<&DiskInterval> {
        let passes = self.passes_of(point.model);
        let began = |index: &usize| self.begins[*index].1.at;
        let from = point.pass.map(|pass| began(&pass));
        let line = point.pass.map_or(0, |pass| self.begins[pass].0);
        let next = passes
            .iter()
            .find(|index| point.pass.is_none_or(|pass| **index > pass));
        let to = next.map(began);
        let intervals = self
            .intervals
            .iter()
            .filter(|(at, _)| *at > line)
            .map(|(_, interval)| interval)
            .filter(|interval| {
                interval.model == point.model
                    && !passes.iter().any(|index| self.is_in(interval, *index))
                    && from.is_none_or(|from| interval.end > from)
                    && to.is_none_or(|to| interval.end <= to)
            });
        intervals.collect()
    }

    /// Returns the last `passes` passes of this kind up to this one.
    pub fn window(&self, point: StatePoint, of_kind: PassKind, passes: u32) -> Vec<usize> {
        let kept = self.kept_passes_of(point.model).into_iter();
        let up_to_this = kept.filter(|index| point.pass.is_some_and(|this| *index <= this));
        let same_kind = up_to_this.filter(|index| self.kind(*index) == of_kind);
        let mut last: Vec<usize> = same_kind
            .rev()
            .take(usize::try_from(passes).unwrap_or(usize::MAX))
            .collect();
        last.reverse();
        last
    }

    /// Returns the passes that processed the same prompt, up to this one. Empty for a generating
    /// pass.
    pub fn prompt(&self, point: StatePoint) -> Vec<usize> {
        let mut prompt = Vec::new();
        for index in self.kept_passes_of(point.model).into_iter().rev() {
            let begin = &self.begins[index].1;
            if point.pass.is_none_or(|this| index > this) {
                continue;
            }
            let ends_before = !prompt.is_empty() && begin.outputs > 0;
            if self.kind(index) != PassKind::Prompt || ends_before {
                break;
            }
            prompt.push(index);
        }
        prompt.reverse();
        prompt
    }

    pub fn use_count(&self, point: StatePoint, run: &[usize], pieces: &[Piece]) -> UseCount {
        let model = self.model(point.model).expect("the model exists");
        let queried = self.query_ranges(model, pieces);
        let mut count = UseCount::default();
        for index in run {
            match self.usage(model, *index, &queried, ALL_LOCATIONS) {
                Usage::Yes(_) => count.used += 1,
                Usage::Unknown(_) => count.unknown += 1,
                Usage::No => {}
            }
        }
        count
    }

    /// Adds up what each of these passes used, except for what it read from GPU memory.
    pub fn total_usage_without_gpu(
        &self,
        point: StatePoint,
        run: &[usize],
        pieces: &[Piece],
    ) -> Amount {
        let model = self.model(point.model).expect("the model exists");
        let queried = self.query_ranges(model, pieces);
        let mut total_bytes = 0;
        let mut may_be_more = false;
        for index in run {
            match self.usage(model, *index, &queried, WITHOUT_GPU) {
                Usage::No => {}
                Usage::Yes(Amount::Exactly(bytes)) => total_bytes += bytes,
                Usage::Yes(Amount::AtLeast(bytes)) => {
                    total_bytes += bytes;
                    may_be_more = true;
                }
                Usage::Unknown(_) => may_be_more = true,
            }
        }
        if may_be_more {
            Amount::AtLeast(total_bytes)
        } else {
            Amount::Exactly(total_bytes)
        }
    }

    pub fn range_disk_activity(
        &self,
        point: StatePoint,
        run: &[usize],
        pieces: &[Piece],
    ) -> Option<DiskActivity> {
        let model = self.model(point.model)?;
        if run.is_empty() {
            return Some(DiskActivity::default());
        }
        let mut intervals = BTreeMap::new();
        for index in run {
            let pass_intervals = self.intervals_of(*index);
            if pass_intervals.is_empty() {
                return None;
            }
            intervals.extend(pass_intervals);
        }
        let intervals: Vec<&DiskInterval> = intervals.into_values().collect();
        let queried = self.query_ranges(model, pieces);
        let disk = self.disk_activity(point.model, &intervals, run, &queried)?;
        let is_partial = run.iter().any(|index| self.is_partial(*index));
        Some(DiskActivity { is_partial, ..disk })
    }

    /// Returns the disk reads of a pass that can't be assigned to a piece of the model.
    pub fn unattributed_reads(&self, point: StatePoint) -> Option<UnattributedReads> {
        self.range_unattributed_reads(&[point.pass?])
    }

    /// Returns the disk reads of several passes that can't be assigned to a piece of the model.
    pub fn range_unattributed_reads(&self, run: &[usize]) -> Option<UnattributedReads> {
        let mut intervals = BTreeMap::new();
        for index in run {
            let pass_intervals = self.intervals_of(*index);
            if pass_intervals.is_empty() {
                return None;
            }
            intervals.extend(pass_intervals);
        }
        let intervals: Vec<&DiskInterval> = intervals.into_values().collect();
        Some(UnattributedReads {
            is_partial: run.iter().any(|index| self.is_partial(*index)),
            ..sum_unattributed(&intervals).unwrap_or_default()
        })
    }

    /// Returns those passes of a run whose disk reads are completely known.
    pub fn passes_with_known_reads(&self, run: &[usize]) -> Vec<usize> {
        let is_known =
            |index: &&usize| !self.intervals_of(**index).is_empty() && !self.is_partial(**index);
        run.iter().filter(is_known).copied().collect()
    }

    /// Returns whether more disk intervals can follow for this pass or one of its draft passes.
    fn is_partial(&self, index: usize) -> bool {
        let mut parts = self.parts[index].iter();
        parts.any(|part| self.is_part_partial(*part))
    }

    /// Returns whether more disk intervals can follow for a part of a pass: either it's still
    /// running, or no interval reaches its end. If the time of its end is unknown, it's over when an
    /// interval doesn't contain it.
    fn is_part_partial(&self, index: usize) -> bool {
        let begin = &self.begins[index].1;
        let graph = self.graph_of(begin);
        let end = self.ends.get(&begin.call);
        if end.is_none() {
            let is_last =
                self.passes_of_context(self.context_of_graph(graph)).last() == Some(&index);
            if is_last && !self.is_abandoned(begin) {
                return true;
            }
        }
        let intervals = self.intervals_of_part(index);
        if intervals.is_empty() {
            return true;
        }
        if let Some(duration_ns) = end.and_then(|(_, end)| end.duration_ns) {
            let ended_at = begin.at.0.saturating_add(duration_ns);
            return intervals
                .iter()
                .all(|(_, interval)| interval.end.0 < ended_at);
        }
        let mut of_model = self.intervals.iter().rev();
        let newest = of_model.find(|(_, interval)| interval.model == graph.model);
        intervals.last().map(|(line, _)| line) == newest.map(|(line, _)| line)
    }

    /// Returns the sizes of the folios in RAM, each with the number of bytes in such folios.
    pub fn folio_sizes(&self, point: StatePoint) -> Vec<(u64, u64)> {
        let mut sizes = BTreeMap::new();
        for (in_ram, order) in self.memory(point.model, point.ram_line).pages.values() {
            if *in_ram {
                *sizes.entry(self.page() << order).or_insert(0) += self.page();
            }
        }
        sizes.into_iter().collect()
    }

    pub fn working_set(&self, point: StatePoint, run: &[usize], pieces: &[Piece]) -> WorkingSet {
        let model = self.model(point.model).expect("the model exists");
        let memory = self.memory(point.model, point.ram_line);
        let mut pages: BTreeSet<(u32, u64)> = BTreeSet::new();
        let mut other_bytes = 0;
        let run = &self.all_parts(run);
        let queried = self.query_ranges(model, pieces);
        for (tensor, ranges) in &queried {
            let tensor = *tensor;
            for location in WITHOUT_GPU {
                let there = self.combined_usage(model, run, tensor, ranges, &[*location]);
                if *location == Location::File && !memory.totals_only.contains(&tensor) {
                    pages.extend(self.folio_pages(model, &memory, tensor, &there.ranges));
                    other_bytes += there.bytes() - total_length(&there.ranges);
                } else {
                    other_bytes += there.bytes();
                }
            }
        }
        let used = |locations: &[Location]| {
            let (mut used_bytes, mut more) = (0, false);
            for (tensor, ranges) in &queried {
                let used = self.combined_usage(model, run, *tensor, ranges, locations);
                used_bytes += used.bytes();
                more |= used.may_be_more && used.bytes() < total_length(ranges);
            }
            if more {
                Amount::AtLeast(used_bytes)
            } else {
                Amount::Exactly(used_bytes)
            }
        };
        let count = u64::try_from(pages.len()).expect("fits in u64");
        let need = count * self.page() + other_bytes;
        let is_known = !memory.pages.is_empty();
        WorkingSet {
            used: used(ALL_LOCATIONS),
            used_without_gpu: used(WITHOUT_GPU),
            need_bytes: is_known.then_some(need),
        }
    }

    /// Returns several passes and all of their draft passes.
    fn all_parts(&self, run: &[usize]) -> Vec<usize> {
        let parts = run.iter().flat_map(|index| &self.parts[*index]);
        parts.copied().collect()
    }

    /// Returns those passes of a run for which it's completely known what they and their draft
    /// passes used.
    pub fn complete_passes(&self, run: &[usize]) -> Vec<usize> {
        let is_complete = |index: &usize| {
            let graph = self.graph_of(&self.begins[*index].1);
            let mut by_expert = graph.reads.iter().filter(|read| {
                read.access == Access::Experts && WITHOUT_GPU.contains(&read.location)
            });
            self.has_ended(*index)
                && by_expert.all(|read| self.are_experts_known(*index, read.tensor).0)
        };
        let run = run.iter();
        let complete = run.filter(|index| self.parts[**index].iter().all(is_complete));
        complete.copied().collect()
    }

    /// Returns everything that these passes used, in file order and with its size. These are folios
    /// if the files are cached in folios of the given size, and otherwise whole tensors and slices
    /// of experts. Rows of embedding tables are only returned as a total.
    fn used_units(
        &self,
        point: StatePoint,
        run: &[usize],
        folio_bytes: Option<u64>,
    ) -> (BTreeMap<(u32, u64), u64>, u64) {
        let model = self.model(point.model).expect("the model exists");
        let all: Vec<Piece> = model.tensors().map(|(id, _)| Piece::Tensor(id)).collect();
        let run = &self.all_parts(run);
        let (mut units, mut rows_bytes) = (BTreeMap::new(), 0);
        for (tensor, ranges) in self.query_ranges(model, &all) {
            let used = self.combined_usage(model, run, tensor, &ranges, WITHOUT_GPU);
            rows_bytes += used.bytes() - total_length(&used.ranges);
            units.extend(self.units(model, tensor, &used.ranges, folio_bytes));
        }
        (units, rows_bytes)
    }

    /// Returns the folios that contain these ranges of a tensor, or its experts.
    fn units(
        &self,
        model: &Model,
        tensor: TensorId,
        ranges: &[(u64, u64)],
        folio_bytes: Option<u64>,
    ) -> Vec<((u32, u64), u64)> {
        let mut units = Vec::new();
        let in_file = model.tensor(tensor).expect("the tensor exists").range;
        let file = usize::try_from(in_file.file.0).expect("fits in usize");
        let end_of_file = model.files()[file].size_bytes.next_multiple_of(self.page());
        for (start, end) in ranges.iter().filter(|(start, end)| start < end) {
            if let Some(folio) = folio_bytes {
                let (start, end) = (in_file.start + start, in_file.start + end);
                for number in start / folio..end.div_ceil(folio) {
                    let bytes = folio.min(end_of_file - number * folio);
                    units.push(((in_file.file.0, number), bytes));
                }
            } else {
                let slice = in_file.len_bytes() / expert_count(model, tensor);
                for expert in start / slice..end / slice {
                    units.push(((tensor.0, expert), slice));
                }
            }
        }
        units
    }

    /// Returns the size of all tensors that aren't only in GPU memory, or of the folios that contain
    /// them. The locations are those after the last pass and those of these passes.
    pub fn size_bytes(&self, point: StatePoint, run: &[usize], folio_bytes: Option<u64>) -> u64 {
        let model = self.model(point.model).expect("the model exists");
        let mut units = BTreeMap::new();
        for (tensor, info) in model.tensors() {
            let named = self.locations(point.model, tensor, point.location_line);
            let found = self.scan_only_location(point.model, tensor, point.location_line);
            let mut locations = named.or(found).unwrap_or_default();
            for index in self.all_parts(run) {
                let reads = self.graph_of(&self.begins[index].1).reads.iter();
                let reads = reads.filter(|read| read.tensor == tensor);
                locations.extend(reads.map(|read| read.location));
            }
            if locations != BTreeSet::from([Location::Gpu]) {
                let whole = [(0, info.range.len_bytes())];
                units.extend(self.units(model, tensor, &whole, folio_bytes));
            }
        }
        units.values().sum()
    }

    /// Returns whether these passes used nothing except rows of embedding tables.
    pub fn is_only_rows(&self, point: StatePoint, run: &[usize]) -> bool {
        self.used_units(point, run, None).0.is_empty()
    }

    /// Returns whether these passes all used the same, not counting rows of embedding tables.
    pub fn all_use_the_same(&self, point: StatePoint, run: &[usize]) -> bool {
        let used = |index: &usize| self.used_units(point, &[*index], None).0;
        let different: BTreeSet<_> = run.iter().map(used).collect();
        different.len() < 2
    }

    /// Returns the size of everything that these passes used.
    pub fn used_bytes(&self, point: StatePoint, run: &[usize], folio_bytes: Option<u64>) -> u64 {
        let (units, rows_bytes) = self.used_units(point, run, folio_bytes);
        units.values().sum::<u64>() + rows_bytes
    }

    /// Simulates a cache of this size that evicts the least recently used unit first. Returns the
    /// number of passes that began after the cache was filled, how much these had to read, and how
    /// many units they found in the cache.
    pub fn simulate_cache(
        &self,
        point: StatePoint,
        run: &[usize],
        cache_bytes: u64,
        folio_bytes: Option<u64>,
    ) -> (u32, u64, u32) {
        // The most recently used unit is the last one.
        let mut cache: Vec<((u32, u64), u64)> = Vec::new();
        let mut seen = BTreeMap::new();
        let (mut passes, mut read_bytes, mut hits) = (0, 0, 0);
        for index in run {
            let is_full = seen.values().sum::<u64>() >= cache_bytes;
            passes += u32::from(is_full);
            for (unit, bytes) in self.used_units(point, &[*index], folio_bytes).0 {
                match cache.iter().position(|(cached, _)| *cached == unit) {
                    Some(at) => {
                        cache.remove(at);
                        hits += u32::from(is_full);
                    }
                    None if is_full => read_bytes += bytes,
                    None => {}
                }
                cache.push((unit, bytes));
                while cache.iter().map(|(_, bytes)| bytes).sum::<u64>() > cache_bytes {
                    cache.remove(0);
                }
                seen.insert(unit, bytes);
            }
        }
        (passes, read_bytes, hits)
    }

    /// Returns which of the queried bytes these passes used from these locations. Their draft passes
    /// have to be in the list as well.
    fn combined_usage(
        &self,
        model: &Model,
        run: &[usize],
        tensor: TensorId,
        ranges: &[(u64, u64)],
        locations: &[Location],
    ) -> CombinedUsage {
        let size = size_of(model, tensor).expect("the queried tensor exists");
        let experts = expert_count(model, tensor);
        let whole = total_length(ranges) == size;
        let mut parts = Vec::new();
        let mut rows = 0u64;
        let mut open = false;
        let mut found: BTreeSet<u32> = BTreeSet::new();
        // A single pass used at least `min_experts` experts. All passes together used at most `max_missed`
        // experts whose numbers are unknown.
        let (mut min_experts, mut max_missed) = (0, 0);
        for index in run {
            for access in self.accesses(*index, tensor, locations) {
                let begin = &self.begins[*index].1;
                let Some((_, end)) = self.ends.get(&begin.call) else {
                    open = true;
                    continue;
                };
                parts.extend(self.known_ranges(model, *index, tensor, access, ranges));
                match access {
                    Access::Whole => {}
                    Access::Rows => rows = rows.saturating_add(self.rows(*index, tensor)),
                    Access::Experts => {
                        let (used_experts, per_token) = self.used_experts(*index, tensor, end);
                        found.extend(&used_experts.experts);
                        let number =
                            u64::try_from(used_experts.experts.len()).expect("fits in u64");
                        let per_token = u64::try_from(per_token).expect("fits in u64");
                        let one_token = begin.tokens == 1 && per_token > 0;
                        if used_experts.incomplete.is_none() || (one_token && number >= per_token) {
                            continue;
                        }
                        min_experts = min_experts.max(per_token);
                        max_missed += if one_token {
                            per_token - number
                        } else {
                            experts
                        };
                    }
                }
            }
        }
        let number = u64::try_from(found.len()).expect("fits in u64");
        let parts = merge(parts);
        let is_all = total_length(&parts) == total_length(ranges);
        let known = if whole {
            number.max(min_experts)
        } else {
            number
        };
        let by_row = rows.saturating_mul(row_bytes(model, tensor)).min(size);
        CombinedUsage {
            unobserved_bytes: if is_all {
                0
            } else {
                (known - number) * (size / experts)
            },
            rows_bytes: if whole { by_row } else { 0 },
            may_be_more: open || (number + max_missed).min(experts) > known || (rows > 0 && !whole),
            ranges: parts,
        }
    }

    /// Returns all pages of the folios that contain these bytes of a tensor.
    fn folio_pages(
        &self,
        model: &Model,
        memory: &Memory,
        tensor: TensorId,
        bytes: &[(u64, u64)],
    ) -> BTreeSet<(u32, u64)> {
        let range = model
            .tensor(tensor)
            .expect("the queried tensor exists")
            .range;
        let file = usize::try_from(range.file.0).expect("fits in usize");
        let last = model.files()[file].size_bytes.div_ceil(self.page());
        let mut pages = BTreeSet::new();
        for (start, end) in bytes {
            for page in
                (range.start + start) / self.page()..(range.start + end).div_ceil(self.page())
            {
                let order = memory
                    .pages
                    .get(&(range.file.0, page))
                    .map_or(0, |(_, order)| *order);
                let size = 1u64 << order;
                let first = page / size * size;
                pages.extend((first..(first + size).min(last)).map(|page| (range.file.0, page)));
            }
        }
        pages
    }

    // The state of the engine.

    /// Returns the intervals between consecutive `alive` lines: start, end, whether the process
    /// used the CPU for at least a tenth of the time, and whether it read from disk.
    fn activity_intervals(&self) -> Vec<(u64, u64, bool, bool)> {
        let two = self.counters.windows(2).filter(|two| two[0].at < two[1].at);
        two.map(|two| {
            let (from, to) = (two[0].at.0, two[1].at.0);
            let cpu = two[1].cpu_ns.saturating_sub(two[0].cpu_ns);
            let read = two[1].read_bytes > two[0].read_bytes;
            (from, to, cpu >= (to - from) / 10, read)
        })
        .collect()
    }

    /// Returns the start of the last series of intervals for which `decode_accessor` is true.
    /// `None` if it's false for the latest interval.
    fn start_of_last_series(
        &self,
        decode_accessor: impl Fn(&(u64, u64, bool, bool)) -> bool,
    ) -> Option<u64> {
        let stretches = self.activity_intervals();
        stretches
            .iter()
            .rev()
            .take_while(|stretch| decode_accessor(stretch))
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

    fn last_sample(&self) -> u64 {
        self.counters
            .iter()
            .map(|counters| counters.at.0)
            .max()
            .unwrap_or(0)
    }

    /// Returns whether a pass without an end event must be over. Only valid if no later pass has
    /// begun.
    fn is_abandoned(&self, begin: &PassBegan) -> bool {
        let graph = self.graph_of(begin);
        let is_gone = self.load_state(graph.model) == Some(LoadState::Unloaded);
        if self.exited_at.is_some() || is_gone || !self.began_after_last_unload(graph.model, begin)
        {
            return true;
        }
        let is_elsewhere =
            |read: &Read| [Location::Gpu, Location::Unknown].contains(&read.location);
        let on_gpu = graph.ends_on_gpu || graph.reads.iter().any(is_elsewhere);
        let since = begin.at.0.max(self.last_active());
        !on_gpu && self.last_sample().saturating_sub(since) >= IDLE_TIMEOUT_NS
    }

    pub fn engine(&self) -> Engine {
        let (state, since) = self.state();
        Engine {
            state,
            since: Time(since),
            now: self.now,
            swap_bytes: self.counters.last().map(|counters| counters.swap_bytes),
        }
    }

    fn state(&self) -> (EngineState, u64) {
        if let Some(at) = self.exited_at {
            return (EngineState::Ended, at.0);
        }
        let loaded = self.models_in_state(LoadState::Loaded);
        // The passes of the loaded models, each since its model was loaded.
        let begins: Vec<&(usize, PassBegan)> = self
            .begins
            .iter()
            .filter(|(_, begin)| {
                let model = self.graph_of(begin).model;
                loaded.contains_key(&model) && self.began_after_last_unload(model, begin)
            })
            .collect();
        // Time of the last begin or end of a pass of this model, as known at this line.
        let activity_at = |model: ModelId, line: usize| {
            let known = begins.iter().filter(|(at, _)| *at <= line);
            let known = known.filter(|(_, begin)| self.graph_of(begin).model == model);
            let last_activity = known.map(|(_, begin)| match self.ends.get(&begin.call) {
                Some((at, end)) if *at <= line => {
                    begin.at.0.saturating_add(end.duration_ns.unwrap_or(0))
                }
                _ => begin.at.0,
            });
            last_activity.max()
        };
        // If no text model is left, the engine has unloaded its encoders as well, even if only the
        // unload of the text model was noticed.
        let mut text_models = loaded.iter().filter(|(model, _)| !self.is_encoder(**model));
        let has_text_model = text_models.clone().next().is_some();
        let last_unload = self.models_in_state(LoadState::Unloaded);
        let last_unload = last_unload.values().max().copied();
        let was_active_since_unload = |model: &&ModelId| {
            let last_activity = activity_at(**model, self.lines);
            last_unload.is_none_or(|unload| last_activity > Some(unload.0))
        };
        let active: Vec<&ModelId> = loaded
            .keys()
            .filter(|model| has_text_model || was_active_since_unload(model))
            .collect();
        // Time since which passes of this model have followed each other without a long pause.
        // `None` if the last one was too long ago.
        let since = |model: &&ModelId| {
            let model = *model;
            let last = activity_at(*model, self.lines)?;
            let is_late = self.now.0.saturating_sub(last) < IDLE_TIMEOUT_NS;
            let of_model = begins
                .iter()
                .filter(|(_, begin)| self.graph_of(begin).model == *model);
            let first = of_model.rev().find(|(line, begin)| {
                let before = activity_at(*model, line - 1);
                before.is_none_or(|last_activity| {
                    begin.at.0.saturating_sub(last_activity) >= IDLE_TIMEOUT_NS
                })
            });
            first.filter(|_| is_late).map(|(_, begin)| begin.at.0)
        };
        if let Some(since) = active.iter().filter_map(since).min() {
            return (EngineState::Live, since);
        }
        let is_open = |begin: &PassBegan| {
            let graph = self.graph_of(begin);
            let last = self
                .passes_of_context(self.context_of_graph(graph))
                .last()
                .copied();
            let is_last = last.is_some_and(|last| self.begins[last].1.call == begin.call);
            is_last && !self.ends.contains_key(&begin.call)
        };
        let is_active = |begin: &PassBegan| active.contains(&&self.graph_of(begin).model);
        let open: Vec<&(usize, PassBegan)> = begins
            .iter()
            .filter(|(_, begin)| is_open(begin) && is_active(begin))
            .copied()
            .collect();
        let running = open.iter().filter(|(_, begin)| !self.is_abandoned(begin));
        let running = running.map(|(line, begin)| {
            let index = self.begins.iter().position(|(other, _)| other == line);
            let kind = self.kind(index.expect("it's in the list"));
            (
                begin.at.0,
                [PassKind::Image, PassKind::Audio].contains(&kind),
            )
        });
        match running.max() {
            Some((start, true)) => return (EngineState::Encoding, start),
            Some((start, false)) => return (EngineState::Working, start),
            None => {}
        }
        if let Some(since) = self.models_in_state(LoadState::Loading).values().min() {
            return (EngineState::Loading, since.0);
        }
        let last_activity = active
            .iter()
            .filter_map(|model| activity_at(**model, self.lines))
            .max();
        if let Some(last_activity) = last_activity.filter(|_| !open.is_empty()) {
            return (EngineState::Idle, last_activity.max(self.last_active()));
        }
        // This is the state unless the process has been using the CPU for some time.
        let (state, since) = if let Some(last_activity) = last_activity {
            (EngineState::Idle, last_activity)
        } else if let Some(first) = text_models.by_ref().map(|(_, since)| since).min() {
            (EngineState::Waiting, first.0)
        } else {
            (EngineState::NoModel, last_unload.map_or(0, |last| last.0))
        };
        let computing = self.start_of_last_series(|(_, _, computes, _)| *computes);
        let busy = computing.map(|from| from.max(since));
        match busy.filter(|from| self.last_sample().saturating_sub(*from) >= IDLE_TIMEOUT_NS) {
            Some(from) => (EngineState::NoPasses, from),
            None => (state, since),
        }
    }
}

/// Returns the sum of the disk reads that can't be assigned to a piece of the model. `None` if
/// there are no intervals.
fn sum_unattributed(intervals: &[&DiskInterval]) -> Option<UnattributedReads> {
    let sum = |bytes: fn(&DiskInterval) -> u64| {
        let all = intervals.iter().map(|interval| bytes(interval));
        all.fold(0, u64::saturating_add)
    };
    (!intervals.is_empty()).then(|| UnattributedReads {
        reread_bytes: sum(|interval| interval.reread_bytes),
        other_bytes: sum(|interval| interval.other_bytes),
        is_partial: false,
    })
}

fn pass_number(nth: usize) -> PassNumber {
    PassNumber(u64::try_from(nth).expect("fits in u64") + 1)
}

fn is_copy(location: Location) -> bool {
    matches!(location, Location::Repacked | Location::Copied)
}

fn access_rank(access: Access) -> u8 {
    match access {
        Access::Whole => 0,
        Access::Rows => 1,
        Access::Experts => 2,
    }
}

fn size_of(model: &Model, tensor: TensorId) -> Option<u64> {
    model.tensor(tensor).map(|tensor| tensor.range.len_bytes())
}

fn expert_count(model: &Model, tensor: TensorId) -> u64 {
    let set = model.tensor(tensor).and_then(|tensor| tensor.expert_set);
    let set = set.and_then(|set| model.expert_set(set));
    set.map_or(1, |set| u64::from(set.experts))
}

fn row_bytes(model: &Model, tensor: TensorId) -> u64 {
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

/// Returns the numbers of these experts in ascending order.
fn numbers(experts: &ExpertMask) -> Vec<u32> {
    let words = experts.words().iter();
    let bits = words.flat_map(|word| (0..64).map(move |bit| word >> bit & 1 == 1));
    let experts = (0..).zip(bits).filter(|(_, is_contained)| *is_contained);
    experts.map(|(expert, _)| expert).collect()
}

fn slices(experts: &[u32], slice: u64) -> Vec<(u64, u64)> {
    let one = |expert: &u32| (u64::from(*expert) * slice, (u64::from(*expert) + 1) * slice);
    merge(experts.iter().map(one).collect())
}

/// Sorts the ranges and merges those that overlap or are adjacent.
fn merge(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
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

fn total_length(ranges: &[(u64, u64)]) -> u64 {
    ranges.iter().map(|(start, end)| end - start).sum()
}

/// Returns the parts of the first ranges that aren't in the others.
fn difference(one: &[(u64, u64)], other: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut left = one.to_vec();
    for (start, end) in other {
        let parts = left
            .iter()
            .flat_map(|(from, to)| [(*from, *start.min(to)), (*end.max(from), *to)]);
        left = parts.filter(|(from, to)| from < to).collect();
    }
    left
}

/// Returns the intersection of two lists of ranges.
fn intersection(one: &[(u64, u64)], other: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let pairs = one
        .iter()
        .flat_map(|a| other.iter().map(move |b| (a.0.max(b.0), a.1.min(b.1))));
    pairs.filter(|(start, end)| start < end).collect()
}

fn overlap_length(one: &[(u64, u64)], other: &[(u64, u64)]) -> u64 {
    total_length(&intersection(one, other))
}
