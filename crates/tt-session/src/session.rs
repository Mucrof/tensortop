//! Processes observations, keeps the history and answers queries.
//!
//! The effects of an observation are computed when it arrives. The values that it replaces are kept
//! together with the line number of the observation that replaced them. A query about an earlier
//! pass is therefore as fast as one about the latest, and nothing has to be replayed.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::mem;
use std::sync::Arc;

use tt_model::{Model, PageSize, Piece};

use crate::accessed::AccessedState;
use crate::engine::{IDLE_TIMEOUT_NS, ProcessActivity, engine_state};
use crate::graph::Graph;
use crate::history::Line;
use crate::intervals::PassId;
use crate::layout::{ModelLayout, Query, total_ones};
use crate::model_state::{ContextState, ModelState, PassActivity};
use crate::numbers::index;
use crate::passes::{CachedExperts, IncompleteSets, PassRecord, PassResult, Passes};
use crate::run_usage::RunUsage;
use crate::{
    Accessed, AccessedWindow, Amount, BytesRead, CacheLookups, CallId, ComputeGraph, ContextId,
    DiskActivity, DiskInterval, Engine, EngineState, ExpertMask, GraphId, GraphMatch, LoadState,
    ModelId, Observation, Pass, PassBegan, PassEnd, PassEnded, PassKind, PassNumber, RamSnapshot,
    Source, SourceState, Start, Stats, Time, UnattributedReads, Usage, UseCount, WorkingSet,
};

/// Error for an observation that contradicts earlier ones, such as the end of a pass that never
/// began. The message is lowercase and has no full stop, because callers print it after "line N: ".
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct InvalidObservation(String);

impl std::fmt::Display for InvalidObservation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for InvalidObservation {}

impl From<&str> for InvalidObservation {
    fn from(reason: &str) -> InvalidObservation {
        InvalidObservation(reason.to_owned())
    }
}

const SOURCES: [Source; 7] = [
    Source::Tensors,
    Source::Experts,
    Source::Encoders,
    Source::Ram,
    Source::Disk,
    Source::Accessed,
    Source::Text,
];

/// Number of latest passes that are always kept. The end of a pass and its disk reads can be
/// reported after the next passes have already begun.
const MIN_KEPT_PASSES: usize = 16;
/// Maximum number of passes to drop per observation, so that none of them takes long. The next
/// observation continues where this one stopped.
const MAX_DROPPED_AT_ONCE: usize = 64;
/// Maximum number of passes of the main model to compare with those of a draft model. The engine only
/// needs more of them for a batch if its physical batch size is unusually small.
const MAX_COMPARED_PASSES: usize = 64;
/// Maximum number of entries in the graphs of all models together. A graph is only dropped together
/// with its model, because any later pass can use it again. It has one entry per tensor of the model,
/// and counts as at least `MIN_GRAPH_ENTRIES`. This also limits the number of contexts, because some
/// calculations go through all of them for every observation. With 64 contexts, a session needs 7 µs
/// for a pass, and with 16,384 it needs up to 10 ms.
///
/// 16,384 graphs of models with up to 2,048 tensors are allowed. An engine has a few graphs per
/// context, but some programs create a new context for each request. If it has the address of an
/// earlier one, it also gets the number of that one, and its graphs don't count again.
pub const MAX_GRAPH_ENTRIES: usize = 1 << 25;
const MIN_GRAPH_ENTRIES: usize = 1 << 11;
/// Limits for the models that are loaded at the same time, and for the number of tensors of all
/// models that are kept. They prevent a corrupt recording from using up all memory. They allow 64
/// loaded and 16 unloaded models with 3,000 tensors each, and gpt-oss-120b has 687.
const MAX_LOADED_MODELS: usize = 64;
const MAX_TENSORS: usize = 1 << 18;
/// Number of unloaded models to keep. If one of them is loaded again, it keeps its number and its
/// history. This must never be lowered, because existing recordings rely on it.
pub const MAX_UNLOADED_MODELS: usize = 16;

/// The state of one traced process, now and after earlier passes.
#[derive(Debug)]
pub struct Session {
    max_history_bytes: usize,
    start: Option<Start>,
    page: Option<PageSize>,
    /// Number of observations so far.
    line: Line,
    /// Latest time of any observation.
    now: Time,
    models: BTreeMap<ModelId, ModelState>,
    /// Numbers of the unloaded models that have been dropped.
    dropped_models: BTreeSet<ModelId>,
    /// The latest call that was a pass of one of these.
    dropped_call: Option<CallId>,
    graphs: BTreeMap<GraphId, GraphRef>,
    graph_entries: usize,
    /// Number of passes that have begun, over all contexts.
    passes_begun: u64,
    /// The lines at which the latest passes began, oldest first.
    latest_passes: VecDeque<Line>,
    /// The latest passes of the model that has run last, and those of another model before them.
    last_runs: [PassRun; 2],
    activity: ProcessActivity,
    exited_at: Option<Time>,
    sources: BTreeMap<Source, SourceState>,
    losses: BTreeMap<Source, u64>,
}

/// Where a graph is stored: its model, the index of its context, and its index in that model.
#[derive(Clone, Copy, Debug)]
struct GraphRef {
    model: ModelId,
    context: usize,
    graph: usize,
}

/// The passes with input tokens that a model has run without a pass of another model in between.
/// They determine the kind of the next passes of a draft model.
#[derive(Default, Debug)]
struct PassRun {
    /// `None` before the first pass.
    model: Option<ModelId>,
    /// For each pass, the number of tokens that no draft model has repeated yet, and whether the
    /// pass generated text.
    passes: VecDeque<(u32, bool)>,
    /// Number of tokens that requested logits, in all passes.
    outputs: u64,
}

impl PassRun {
    fn add(&mut self, tokens: u32, outputs: u32, generates: bool) {
        if self.passes.len() == MAX_COMPARED_PASSES {
            self.passes.pop_front();
        }
        self.passes.push_back((tokens, generates));
        self.outputs = self.outputs.saturating_add(u64::from(outputs));
    }

    /// Returns whether the next pass of a draft model belongs to the generation of text, although
    /// not all of its tokens request logits.
    ///
    /// A draft model repeats each batch of the main model. If its context has another physical batch
    /// size, llama.cpp splits the batch into other passes, but keeps the order of the requests. So
    /// this counts the tokens. They aren't a prompt if the main model has just generated or checked
    /// all of them.
    /// ENGINE(llama.cpp b13710): common/speculative.cpp
    /// common_speculative_impl_draft_simple::process
    fn is_continued_by(&mut self, tokens: u32, outputs: u32) -> bool {
        // EAGLE3 leaves out the last token of each request. So nothing is left of a repeated pass,
        // and the next one can be too small. Its graph doesn't contain the number of outputs, and a
        // single one is reported. Other draft models request none until the end of the batch.
        // ENGINE(llama.cpp b13710): common/speculative.cpp
        // common_speculative_impl_draft_eagle3::process
        let may_omit_tokens = outputs > 0;
        if may_omit_tokens {
            let is_large_enough = |(unrepeated, _): &(u32, bool)| *unrepeated >= tokens;
            let skipped = self.passes.iter().position(is_large_enough);
            self.passes.drain(..skipped.unwrap_or(0));
        }
        let (mut left, mut generates) = (tokens, true);
        while left > 0 {
            let Some((unrepeated, is_generated)) = self.passes.front_mut() else {
                // A draft for several requests has one token for each of them, and the main model
                // has requested logits for all of these requests.
                return u64::from(tokens) <= self.outputs;
            };
            let repeated = left.min(*unrepeated);
            left -= repeated;
            *unrepeated -= repeated;
            generates &= *is_generated;
            if *unrepeated == 0 || may_omit_tokens {
                self.passes.pop_front();
            }
        }
        generates
    }
}

impl Session {
    /// `max_history_bytes` limits the memory used for history. When it's exceeded, the oldest
    /// passes are dropped, except for the last few, which are always kept.
    pub fn new(max_history_bytes: usize) -> Session {
        Session {
            max_history_bytes,
            start: None,
            page: None,
            line: 0,
            now: Time(0),
            models: BTreeMap::new(),
            dropped_models: BTreeSet::new(),
            dropped_call: None,
            graphs: BTreeMap::new(),
            graph_entries: 0,
            passes_begun: 0,
            latest_passes: VecDeque::with_capacity(MIN_KEPT_PASSES + 1),
            last_runs: Default::default(),
            activity: ProcessActivity::default(),
            exited_at: None,
            sources: BTreeMap::new(),
            losses: BTreeMap::new(),
        }
    }

    /// Processes one observation. If it returns an error, the session is unchanged.
    pub fn observe(&mut self, observation: Observation) -> Result<(), InvalidObservation> {
        if matches!(observation, Observation::Start(_)) != self.start.is_none() {
            return Err("the start event must come first and only once".into());
        }
        let line = self.line + 1;
        if let Some(time) = self.time_if_model_dropped(&observation) {
            self.line = line;
            self.now = self.now.max(time);
            return Ok(());
        }
        // Do everything that can fail before changing any state.
        let time = match observation {
            Observation::Start(start) => {
                let all_off = SOURCES.iter().map(|source| (*source, SourceState::Off));
                self.sources = all_off.chain(start.sources.iter().cloned()).collect();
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
                self.add_model(line, model, at, table, read_ahead_bytes)?;
                at
            }
            Observation::ModelLoading { model, at } => {
                let load_state = self.load_state(model).ok_or("unknown model")?;
                if load_state == LoadState::Loading {
                    return Err("the model is already loading".into());
                }
                self.set_load_state(line, model, LoadState::Loading, at);
                at
            }
            Observation::ModelLoaded { model, at } => {
                let load_state = self.load_state(model).ok_or("unknown model")?;
                // A pass may have implied this already.
                if load_state != LoadState::Loaded {
                    self.set_load_state(line, model, LoadState::Loaded, at);
                }
                if let Some(model) = self.models.get_mut(&model) {
                    model.finish_load(at);
                }
                at
            }
            Observation::ModelUnloaded { model, at } => {
                let load_state = self.load_state(model);
                if load_state.is_none_or(|load_state| load_state == LoadState::Unloaded) {
                    return Err("the model was already unloaded".into());
                }
                self.set_load_state(line, model, LoadState::Unloaded, at);
                self.drop_unloaded_model();
                at
            }
            Observation::Graph(graph) => {
                self.add_graph(line, &graph)?;
                Time(0)
            }
            Observation::LocationsFound(found) => {
                let model = self.models.get_mut(&found.model);
                let model = model.ok_or("unknown model")?;
                if model.load_state != LoadState::Loaded {
                    return Err("tensor locations of a model that is not loaded".into());
                }
                model.set_found_locations(&found.tensors)?;
                found.at
            }
            Observation::Ram(ram) => self.add_ram_snapshot(line, &ram)?,
            Observation::PassBegan(pass) => self.begin_pass(line, &pass)?,
            Observation::PassEnded(pass) => self.end_pass(line, pass)?,
            Observation::Disk(interval) => self.add_interval(line, &interval)?,
            Observation::Accessed(window) => self.add_accessed_window(&window)?,
            Observation::Counters(counters) => {
                self.activity.update(counters);
                self.check_running_passes();
                counters.at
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
            Observation::TargetExited { at } => {
                if self.exited_at.is_some() {
                    return Err("the engine ended twice".into());
                }
                self.exited_at = Some(at);
                self.activity.has_exited = true;
                self.check_running_passes();
                at
            }
        };
        self.line = line;
        self.now = self.now.max(time);
        self.trim_history();
        Ok(())
    }

    fn add_model(
        &mut self,
        line: Line,
        model: ModelId,
        at: Time,
        table: tt_model::TensorTable,
        read_ahead_bytes: Option<u64>,
    ) -> Result<(), InvalidObservation> {
        if self.models.contains_key(&model) || self.dropped_models.contains(&model) {
            return Err("duplicate model number".into());
        }
        let new_model = Model::new(table).map_err(|error| InvalidObservation(error.to_string()))?;
        let models = || self.models.values();
        let loaded = models().filter(|model| model.load_state != LoadState::Unloaded);
        let tensors: usize = models().map(|model| model.tensors.len()).sum();
        if loaded.count() >= MAX_LOADED_MODELS
            || tensors + new_model.tensors().count() > MAX_TENSORS
        {
            return Err("too many models".into());
        }
        let page = self.page.ok_or("the page size is unknown")?;
        let layout = ModelLayout::new(&new_model, page).ok_or("the model is too large")?;
        let mut state = ModelState::new(new_model, layout, line, at, self.passes_begun);
        state.read_ahead_bytes = read_ahead_bytes;
        self.models.insert(model, state);
        self.record_coexisting(model);
        Ok(())
    }

    /// Handles a change in the load state of a known model.
    fn set_load_state(&mut self, line: Line, id: ModelId, load_state: LoadState, at: Time) {
        let Some(model) = self.models.get_mut(&id) else {
            return;
        };
        let was_gone = model.load_state == LoadState::Unloaded;
        model.set_load_state(line, load_state, at, self.passes_begun);
        if was_gone {
            self.record_coexisting(id);
            self.update_draft_models(id);
        }
        self.check_running_passes();
    }

    /// Records that a new or reloaded model is present at the same time as the other models that
    /// haven't been unloaded.
    fn record_coexisting(&mut self, id: ModelId) {
        // An encoder for images or audio is never a draft model, even if the engine reads more of it
        // than of the text model.
        let is_encoder = |model: &ModelState| model.model.is_encoder();
        if self.models.get(&id).is_some_and(is_encoder) {
            return;
        }
        let mut loaded = BTreeSet::new();
        for (other, model) in &mut self.models {
            let is_loaded = model.load_state != LoadState::Unloaded;
            if *other != id && is_loaded && !is_encoder(model) {
                model.coexisting.insert(id);
                loaded.insert(*other);
            }
        }
        if let Some(model) = self.models.get_mut(&id) {
            model.coexisting.append(&mut loaded);
        }
    }

    fn add_graph(&mut self, line: Line, recorded: &ComputeGraph) -> Result<(), InvalidObservation> {
        let model = self
            .models
            .get_mut(&recorded.model)
            .ok_or("unknown model")?;
        let graph = Graph::new(recorded, &model.model, &model.layout)?;
        if let Some(known) = self.graphs.get(&recorded.graph) {
            let is_same = known.model == recorded.model
                && find_context(model, recorded.context) == Some(known.context)
                && model.graphs.get(known.graph) == Some(&graph);
            return match is_same {
                true => Ok(()),
                false => Err("duplicate graph number".into()),
            };
        }
        let entries = graph_entries(graph.access.len());
        if self.graph_entries + entries > MAX_GRAPH_ENTRIES {
            return Err("too many compute graphs".into());
        }
        self.graph_entries += entries;
        let context = context_index(model, line, recorded.context);
        self.graphs.insert(
            recorded.graph,
            GraphRef {
                model: recorded.model,
                context,
                graph: model.graphs.len(),
            },
        );
        let bytes = graph.bytes;
        model.add_graph(graph);
        if model.record_graph_size(context, bytes) {
            self.update_draft_models(recorded.model);
        }
        Ok(())
    }

    /// Updates which models are draft models. Called when a graph reads more of a model than
    /// before, or when a model was loaded again. A model counts as a draft model if the engine had
    /// another one at the same time and reads more of that one.
    fn update_draft_models(&mut self, model: ModelId) {
        let Some(state) = self.models.get_mut(&model) else {
            return;
        };
        // Without a graph, it's unknown how much of the model is read.
        let Some(rank) = state.rank() else {
            return;
        };
        let met = std::mem::take(&mut state.coexisting);
        let mut is_draft = false;
        for id in &met {
            let Some(other) = self.models.get_mut(id) else {
                continue;
            };
            match other.rank() {
                Some(others) if others < rank => is_draft = true,
                Some(_) => other.set_draft(true),
                None => {}
            }
        }
        if let Some(model) = self.models.get_mut(&model) {
            model.coexisting = met;
            model.set_draft(is_draft);
        }
    }

    fn add_ram_snapshot(
        &mut self,
        line: Line,
        recorded: &RamSnapshot,
    ) -> Result<Time, InvalidObservation> {
        let model = self
            .models
            .get_mut(&recorded.model)
            .ok_or("unknown model")?;
        let snapshot = model.check_snapshot(recorded)?;
        model.add_snapshot(line, snapshot);
        Ok(recorded.at)
    }

    fn begin_pass(&mut self, line: Line, event: &PassBegan) -> Result<Time, InvalidObservation> {
        let at = *self
            .graphs
            .get(&event.graph)
            .ok_or("unknown compute graph")?;
        if self.find_pass(event.call).is_some() {
            return Err("the pass began twice".into());
        }
        let model = self.models.get(&at.model).ok_or("unknown model")?;
        let context = model
            .contexts
            .get(at.context)
            .ok_or("unknown compute graph")?;
        let goes_back = |(call, start)| call >= event.call || start > event.at;
        if context.passes.last_start().is_some_and(goes_back) {
            return Err("the pass began before the previous one".into());
        }
        // A late event for a pass from before the unload doesn't mean that the model is back.
        let is_current = model.is_current_load(event.at);
        if is_current && model.load_state != LoadState::Loaded {
            self.set_load_state(line, at.model, LoadState::Loaded, event.at);
        }
        let model = self.models.get_mut(&at.model).ok_or("unknown model")?;
        let begun_before = model.draft_count_start(at.context);
        let context = model
            .contexts
            .get(at.context)
            .ok_or("unknown compute graph")?;
        let is_open = context.passes.last().is_some_and(|last| last.end.is_none());
        model.use_graph(at.graph);
        let graph = model.graphs.get(at.graph);
        let computes_logits = graph.is_none_or(|graph| graph.computes_logits);
        let encoder_kind = graph.and_then(|graph| graph.encoder_kind);
        let access = Arc::clone(&model.access);
        // If only the model and the clone above refer to it, no earlier pass shares it.
        let is_new = Arc::strong_count(&access) == 2;
        let context = model
            .contexts
            .get_mut(at.context)
            .ok_or("unknown compute graph")?;
        if is_open {
            let before = context.passes.kept().end - 1;
            context
                .passes
                .change(before, |pass| pass.pass.end = PassEnd::Missing);
        }
        let others = match encoder_kind {
            // The passes of the text model between two images aren't draft passes.
            Some(_) => 0,
            None => u32::try_from(self.passes_begun - begun_before).unwrap_or(u32::MAX),
        };
        // A compute call without input tokens, such as the encoder of a draft model, only prepares
        // the next pass. So it's a part of that pass, but doesn't count as a draft pass, and its
        // context doesn't become the main one. Most passes of an encoder for images or audio have no
        // tokens either. They don't count as draft passes of the text model, but they are listed.
        let has_tokens = event.tokens > 0 && encoder_kind.is_none();
        let has_all_outputs = computes_logits && event.outputs >= event.tokens;
        // If a single token of a long prompt is left for the last pass, it requests logits, like a
        // generated token. With parallel requests, a generated token can also follow a part of a
        // prompt, but that part is rarely a full pass.
        let ends_prompt = context.is_within_prompt && event.tokens == 1;
        let generates = has_all_outputs && !ends_prompt;
        let mut continues_text = false;
        if has_tokens {
            context.max_tokens = context.max_tokens.max(event.tokens);
            context.is_within_prompt = event.outputs == 0 && event.tokens == context.max_tokens;
            let [run, before] = &mut self.last_runs;
            if run.model != Some(at.model) {
                *before = mem::take(run);
                run.model = Some(at.model);
            }
            run.add(event.tokens, event.outputs, generates);
            continues_text = before.is_continued_by(event.tokens, event.outputs);
        }
        let kind_if = |generates| match generates {
            true => PassKind::Generating,
            false => PassKind::Prompt,
        };
        let kind = encoder_kind.unwrap_or(kind_if(generates));
        // Some draft models request no logits for the whole prompt. Their next pass is a draft.
        // ENGINE(llama.cpp b13710): common/speculative.cpp common_speculative_impl_draft_mtp::process
        let draft_kind = kind_if(has_all_outputs || computes_logits && continues_text);
        let draft_kind = encoder_kind.unwrap_or(draft_kind);
        self.passes_begun += u64::from(has_tokens);
        context.separate_passes += u64::from(has_tokens);
        context.pass_counter = Some(self.passes_begun);
        self.latest_passes.push_back(line);
        if self.latest_passes.len() > MIN_KEPT_PASSES {
            self.latest_passes.pop_front();
        }
        context.passes.push(PassRecord {
            pass: Pass {
                number: PassNumber(context.passes.kept().end + 1),
                call: event.call,
                model: at.model,
                kind: if model.is_draft { draft_kind } else { kind },
                began: event.at,
                end: PassEnd::Running,
                tokens: event.tokens,
                outputs: event.outputs,
                draft_passes: if model.is_draft { 0 } else { others },
                disk_shared_with: Vec::new(),
                text: None,
            },
            line,
            graph: at.graph,
            drafts: Box::default(),
            draft_graphs: Box::default(),
            open_parts: 1,
            part_of: None,
            access_bytes: if is_new { size_of_val(&*access) } else { 0 },
            access,
            other_passes: others,
            kind,
            draft_kind,
            end: None,
            intervals: None,
            last_interval: None,
        });
        if is_current {
            model.pass_activity = Some(PassActivity::pass_started(model.pass_activity, event.at));
        } else {
            // The locations in the graph of this pass are from before the unload.
            model.forget_locations(line);
        }
        if has_tokens || encoder_kind.is_some() {
            model.update_main(at.context);
        }
        model.assign_drafts(at.context);
        self.check_running_passes();
        Ok(event.at)
    }

    fn end_pass(&mut self, line: Line, event: PassEnded) -> Result<Time, InvalidObservation> {
        let Some((model, pass_id)) = self.find_pass(event.call) else {
            return match self.may_be_dropped(event.call) {
                // The pass has been dropped, so its end no longer matters.
                true => Ok(Time(0)),
                false => Err("the pass never began".into()),
            };
        };
        let model = self.models.get_mut(&model).ok_or("unknown model")?;
        let pass = model
            .contexts
            .get(pass_id.context)
            .and_then(|context| context.passes.get(pass_id.index));
        let pass = pass.ok_or("the pass never began")?;
        let graph = model
            .graphs
            .get(pass.graph)
            .ok_or("unknown compute graph")?;
        if pass.end.is_some() {
            return Err("the pass ended twice".into());
        }
        let end = convert_end(line, &event, pass, graph, &model.layout)?;
        let (graph, part_of) = (pass.graph, pass.part_of);
        // If the duration is unknown, all we know is that the pass was running at its start.
        let ended_at = pass.pass.began.0;
        let ended_at = ended_at.saturating_add(event.duration_ns.unwrap_or(0));
        let is_current = model.is_current_load(pass.pass.began);
        if let Some(activity) = model.pass_activity.as_mut().filter(|_| is_current) {
            activity.last_event = activity.last_event.max(ended_at);
        }
        if let Some(whole) = part_of
            && let Some(context) = model.contexts.get_mut(whole.context)
        {
            context.passes.add_to_summaries(whole.index, graph, &end);
            context.passes.end_part(whole.index);
        }
        if let Some(context) = model.contexts.get_mut(pass_id.context) {
            context
                .passes
                .set_end(pass_id.index, end, event.duration_ns, event.text);
        }
        Ok(Time(ended_at))
    }

    fn add_interval(
        &mut self,
        line: Line,
        recorded: &DiskInterval,
    ) -> Result<Time, InvalidObservation> {
        if !self.models.contains_key(&recorded.model) {
            return Err("unknown model".into());
        }
        let mut passes = Vec::new();
        for call in &recorded.calls {
            match self.find_pass(*call) {
                // The report only covers the files of its own model, so skip passes of other
                // models.
                Some((model, pass)) => passes.extend((model == recorded.model).then_some(pass)),
                None if self.may_be_dropped(*call) => {}
                None => return Err("an interval of a pass that never began".into()),
            }
        }
        let model = self
            .models
            .get_mut(&recorded.model)
            .ok_or("unknown model")?;
        let (interval, read, evicted) = model.check_interval(line, recorded, passes)?;
        model.add_interval(interval, &read, &evicted);
        Ok(recorded.end)
    }

    fn add_accessed_window(
        &mut self,
        recorded: &AccessedWindow,
    ) -> Result<Time, InvalidObservation> {
        let model = self
            .models
            .get_mut(&recorded.model)
            .ok_or("unknown model")?;
        if model.load_state != LoadState::Loaded {
            return Err("accesses to a model that is not loaded".into());
        }
        let previous = model.accessed.as_ref();
        let latest = AccessedState::new(recorded, previous, &model.layout)?;
        // Otherwise, the engine was still loading the model when this window began.
        if recorded.start >= model.loaded_at {
            model.accessed = Some(latest);
        }
        Ok(recorded.end)
    }

    /// Finds the pass that a compute call belongs to, and its model.
    fn find_pass(&self, call: CallId) -> Option<(ModelId, PassId)> {
        self.models.iter().find_map(|(model, state)| {
            let mut streams = (0..).zip(&state.contexts);
            let pass = streams.find_map(|(context, state)| {
                let number = state.passes.find(call)?;
                Some(PassId {
                    context,
                    index: number,
                })
            });
            Some((*model, pass?))
        })
    }

    fn may_be_dropped(&self, call: CallId) -> bool {
        let mut streams = self.models.values().flat_map(|model| &model.contexts);
        self.dropped_call.is_some_and(|last| call <= last)
            || streams.any(|context| context.passes.may_be_freed(call))
    }

    /// Updates whether the last pass of each context is still running.
    fn check_running_passes(&mut self) {
        for model in self.models.values_mut() {
            for context in 0..model.contexts.len() {
                let last = model.contexts[context].passes.last();
                let Some(last) = last.filter(|pass| pass.end.is_none()) else {
                    continue;
                };
                let end = match self.activity.is_abandoned(last, model) {
                    true => PassEnd::Missing,
                    false => PassEnd::Running,
                };
                let passes = &mut model.contexts[context].passes;
                passes.change(passes.kept().end - 1, |pass| pass.pass.end = end);
            }
        }
    }

    // History.

    /// Memory used for history. This is what `max_history_bytes` limits.
    pub fn history_bytes(&self) -> usize {
        self.models.values().map(ModelState::bytes).sum()
    }

    /// If too many unloaded models are kept, drops the one that was unloaded first. Only its number
    /// and the numbers of its graphs remain.
    fn drop_unloaded_model(&mut self) {
        let models = self.models.iter();
        let unloaded = models.filter(|(_, model)| model.load_state == LoadState::Unloaded);
        let unloaded: BTreeSet<(Line, ModelId)> = unloaded
            .map(|(id, model)| (model.unloaded_at.0, *id))
            .collect();
        let first = unloaded
            .first()
            .filter(|_| unloaded.len() > MAX_UNLOADED_MODELS);
        let Some((id, model)) = first.and_then(|(_, id)| self.models.remove_entry(id)) else {
            return;
        };
        let entries = model.graphs.iter();
        let entries = entries.map(|graph| graph_entries(graph.access.len()));
        self.graph_entries = self.graph_entries.saturating_sub(entries.sum());
        let starts = model
            .contexts
            .iter()
            .filter_map(|context| context.passes.last_start());
        self.dropped_call = starts.map(|(call, _)| call).chain(self.dropped_call).max();
        for other in self.models.values_mut() {
            other.coexisting.remove(&id);
        }
        self.dropped_models.insert(id);
    }

    /// Returns the time of an observation about a model that has been dropped, or `None` if it's
    /// about something else. The model can't be queried anymore, so its other contents don't
    /// matter.
    fn time_if_model_dropped(&mut self, observation: &Observation) -> Option<Time> {
        let (model, time) = match observation {
            Observation::Graph(graph) => (graph.model, Time(0)),
            Observation::LocationsFound(found) => (found.model, found.at),
            Observation::Ram(ram) => (ram.model, ram.at),
            Observation::PassBegan(pass) => (self.graphs.get(&pass.graph)?.model, pass.at),
            Observation::Disk(interval) => (interval.model, interval.end),
            Observation::Accessed(window) => (window.model, window.end),
            _ => return None,
        };
        if !self.dropped_models.contains(&model) {
            return None;
        }
        match observation {
            // Later passes can still refer to this graph.
            Observation::Graph(graph) => {
                let nowhere = GraphRef {
                    model,
                    context: 0,
                    graph: 0,
                };
                self.graphs.entry(graph.graph).or_insert(nowhere);
            }
            // The end of this pass can still be reported.
            Observation::PassBegan(pass) => {
                self.dropped_call = self.dropped_call.max(Some(pass.call))
            }
            _ => {}
        }
        Some(time)
    }

    fn trim_history(&mut self) {
        for _ in 0..MAX_DROPPED_AT_ONCE {
            if self.history_bytes() <= self.max_history_bytes {
                return;
            }
            let first_passes = self.models.iter().flat_map(|(model, state)| {
                let streams = (0..).zip(&state.contexts).filter(|(number, context)| {
                    // Always keep the last pass of a model's main context.
                    let kept = context.passes.kept();
                    kept.end - kept.start > u64::from(Some(*number) == state.main)
                        && !state.is_oldest_needed(*number)
                });
                streams.filter_map(|(number, context)| {
                    Some((context.passes.first()?.line, *model, number))
                })
            });
            let oldest = first_passes
                .min()
                .filter(|(line, ..)| self.latest_passes.front().is_some_and(|first| line < first));
            let has_dropped = match oldest {
                Some((_, model, context)) => self.models.get_mut(&model).is_some_and(|model| {
                    let context: Option<&mut ContextState> = model.contexts.get_mut(context);
                    context
                        .into_iter()
                        .for_each(|context| context.passes.drop_oldest());
                    model.free();
                    true
                }),
                // The pages of an unused model can be read and evicted for hours. Drop the oldest
                // changes in that case, even if some details about its last passes are lost.
                None => {
                    let models = self.models.values_mut();
                    models
                        .max_by_key(|model| model.bytes())
                        .is_some_and(ModelState::drop_oldest_change)
                }
            };
            if !has_dropped {
                return;
            }
        }
    }

    // Queries.

    pub fn start(&self) -> Option<&Start> {
        self.start.as_ref()
    }

    /// The models that are loaded or loading, starting with the one of which the engine reads the
    /// most. If there are none, the ones that were unloaded last. An encoder for images or audio only
    /// works for a text model, so it comes last, and the unloaded models are also returned if nothing
    /// else is loaded.
    pub fn models(&self) -> Vec<ModelId> {
        let mut shown: Vec<(&ModelId, &ModelState)> = self.models.iter().collect();
        let is_unloaded = |model: &ModelState| model.load_state == LoadState::Unloaded;
        let is_encoder = |model: &ModelState| model.model.is_encoder();
        if shown
            .iter()
            .all(|(_, model)| is_unloaded(model) || is_encoder(model))
        {
            let unloaded = shown.iter().filter(|(_, model)| is_unloaded(model));
            let last = unloaded.map(|(_, model)| model.state_since.0).max();
            let since = last.unwrap_or(0).saturating_sub(IDLE_TIMEOUT_NS);
            shown.retain(|(_, model)| !is_unloaded(model) || model.state_since.0 >= since);
        } else {
            shown.retain(|(_, model)| !is_unloaded(model));
        }
        shown.sort_by_key(|(_, model)| {
            let bytes = (model.max_graph_bytes(), model.model.size_bytes());
            (is_encoder(model), Reverse(bytes), model.line)
        });
        shown.into_iter().map(|(id, _)| *id).collect()
    }

    /// All models that are still known, including unloaded ones, in the order in which they were
    /// found.
    pub fn known_models(&self) -> Vec<ModelId> {
        let mut known: Vec<(Line, ModelId)> = self
            .models
            .iter()
            .map(|(id, model)| (model.line, *id))
            .collect();
        known.sort_unstable();
        known.into_iter().map(|(_, id)| id).collect()
    }

    /// `None` if the model is unknown. An unloaded model remains available until
    /// [`MAX_UNLOADED_MODELS`] others have been unloaded after it. Its number is never reused.
    pub fn model(&self, id: ModelId) -> Option<&Model> {
        self.models.get(&id).map(|model| &model.model)
    }

    /// Whether the engine has loaded the model. `None` if the model is unknown.
    pub fn load_state(&self, id: ModelId) -> Option<LoadState> {
        self.models.get(&id).map(|model| model.load_state)
    }

    pub fn engine(&self) -> Engine {
        let (state, since) = match self.exited_at {
            Some(at) => (EngineState::Ended, at.0),
            None => engine_state(self.models.values(), &self.activity, self.now),
        };
        Engine {
            state,
            since: Time(since),
            now: self.now,
            swap_bytes: self.activity.swap_bytes(),
        }
    }

    /// The state of every source. Sources that were never mentioned are off.
    pub fn sources(&self) -> &BTreeMap<Source, SourceState> {
        &self.sources
    }

    /// Number of lost observations per source.
    pub fn losses(&self) -> &BTreeMap<Source, u64> {
        &self.losses
    }

    /// The passes of a model that are still kept, oldest first.
    pub fn passes(&self, model: ModelId) -> impl DoubleEndedIterator<Item = &Pass> {
        let passes = self.models.get(&model).and_then(ModelState::passes);
        passes
            .into_iter()
            .flat_map(Passes::iter)
            .map(|pass| &pass.pass)
    }

    /// Number of passes that [`Session::passes`] leaves out, because they used another llama.cpp
    /// context and aren't draft passes of a later pass. `llama-bench`, for example, creates a new
    /// context for each test.
    pub fn passes_left_out(&self, model: ModelId) -> u64 {
        let model = self.models.get(&model);
        model.map_or(0, |model| model.passes_left_out(self.exited_at.is_none()))
    }

    /// The model as it was at the end of a pass, or more precisely at the end of the last interval
    /// in which the pass ran. Pages that were read or evicted between then and the next pass aren't
    /// taken into account. `None` if the pass is no longer kept.
    pub fn at_pass(&self, model: ModelId, pass: PassNumber) -> Option<ModelView<'_>> {
        let model = self.models.get(&model)?;
        let passes = model.passes()?;
        let number = pass
            .0
            .checked_sub(1)
            .filter(|number| passes.kept().contains(number))?;
        let pass = passes.get(number)?;
        let end = pass.end.as_ref().map(|end| end.line);
        let next = passes.get(number + 1).map(|next| next.line);
        let ram = match (end, next) {
            (None, None) => self.line,
            (end, next) => {
                let before_the_next = next.map(|next| next - 1);
                pass.last_interval.or(end).or(before_the_next).unwrap_or(0)
            }
        };
        Some(ModelView {
            state: model,
            pass: Some(number),
            ram: (ram >= model.history_start).then_some(ram),
            access: &pass.access,
            cached: pass.cached_experts(),
        })
    }

    /// Whether a source works. If it has stopped, its latest observation says nothing about the
    /// present.
    fn is_working(&self, source: Source) -> bool {
        self.sources.get(&source) == Some(&SourceState::Working)
    }

    /// What was read from disk in the last `duration_ns` nanoseconds before the end of the latest
    /// interval, without the reads of passes. This shows what an engine reads before its first
    /// pass, or if its passes can't be traced. `None` if unknown.
    pub fn latest_reads(
        &self,
        model: ModelId,
        duration_ns: u64,
        pieces: &[Piece],
    ) -> Option<DiskActivity> {
        let model = self.models.get(&model);
        let state = model.filter(|_| self.is_working(Source::Disk))?;
        let query = Query::new(&state.model, &state.layout, pieces);
        state.latest_reads(duration_ns, &query)
    }

    /// What was read from disk in each of the last `count` time slices of `slice_ns` nanoseconds,
    /// latest first. They end with the latest interval. There are fewer if a pass ran or the model
    /// was found in this time, and the last one can then be incomplete. There are none if disk
    /// reads aren't traced.
    pub fn reads_by_time(&self, model: ModelId, slice_ns: u64, count: usize) -> Vec<BytesRead> {
        let model = self.models.get(&model);
        let Some(state) = model.filter(|_| self.is_working(Source::Disk)) else {
            return Vec::new();
        };
        let all: Vec<Piece> = state
            .model
            .tensors()
            .map(|(id, _)| Piece::Tensor(id))
            .collect();
        let whole_model = Query::new(&state.model, &state.layout, &all);
        state.reads_by_time(slice_ns.max(1), count, &whole_model)
    }

    /// What the CPU accessed in the latest time window, no matter whether passes were traced in it.
    /// `None` if there hasn't been a window since the model was loaded, or if the accessed bits
    /// aren't checked.
    pub fn accessed(&self, model: ModelId, pieces: &[Piece]) -> Option<Accessed> {
        let model = self.models.get(&model);
        let state = model.filter(|_| self.is_working(Source::Accessed))?;
        let query = Query::new(&state.model, &state.layout, pieces);
        Some(state.accessed.as_ref()?.accessed(&query, &state.layout))
    }

    /// The model after the latest observation, together with its latest pass, which may still be
    /// running.
    pub fn current(&self, model: ModelId) -> Option<ModelView<'_>> {
        let model = self.models.get(&model)?;
        let passes = model.passes();
        let last = passes.and_then(|passes| passes.last());
        // The engine frees the cache when it unloads the model.
        let has_cache = |last: &&PassRecord| model.is_current_load(last.pass.began);
        Some(ModelView {
            state: model,
            pass: passes.and_then(|passes| passes.kept().next_back()),
            ram: Some(self.line),
            access: &model.access,
            cached: last.filter(has_cache).and_then(PassRecord::cached_experts),
        })
    }
}

/// Returns how much a graph of a model with this many tensors counts towards [`MAX_GRAPH_ENTRIES`].
pub fn graph_entries(tensors: usize) -> usize {
    tensors.max(MIN_GRAPH_ENTRIES)
}

/// Returns the index of a known context in its model.
fn find_context(model: &ModelState, context: ContextId) -> Option<usize> {
    let mut contexts = model.contexts.iter();
    // A file can contain an encoder for images and one for audio. Up to b12260, llama.cpp creates a
    // scheduler for each of them, so they look like two contexts. Their passes are kept in one list,
    // because none of them is a draft pass.
    // ENGINE(llama.cpp b8681): tools/mtmd/clip.cpp clip_init
    let is_same = |state: &ContextState| state.context == context || model.model.is_encoder();
    contexts.position(is_same)
}

/// Returns the index of a context in its model. Adds the context if it's new.
fn context_index(model: &mut ModelState, line: Line, context: ContextId) -> usize {
    find_context(model, context).unwrap_or_else(|| {
        model.contexts.push(ContextState::new(context, line));
        model.contexts.len() - 1
    })
}

/// Checks the end event of a pass against its graph and converts it.
fn convert_end(
    line: Line,
    event: &PassEnded,
    pass: &PassRecord,
    graph: &Graph,
    layout: &ModelLayout,
) -> Result<PassResult, &'static str> {
    if event.experts.len() != graph.expert_sets.len() {
        return Err("the experts do not match the compute graph");
    }
    let mut used_experts = vec![0u64; layout.words];
    let mut cached: Option<CachedExperts> = None;
    let mut uncertain: Vec<IncompleteSets> = Vec::new();
    for ((set, per_token), experts) in graph.expert_sets.iter().zip(&event.experts) {
        let set_layout = layout
            .sets
            .get(*set)
            .ok_or("the experts do not match the compute graph")?;
        let bits = used_experts.get_mut(set_layout.words.0..set_layout.words.1);
        let bits = bits.ok_or("the experts do not match the compute graph")?;
        set_expert_bits(bits, &experts.experts, set_layout.experts)?;
        if let Some(experts) = &experts.cached {
            let cached = cached.get_or_insert_with(|| CachedExperts {
                experts: vec![0; layout.words].into(),
                sets: vec![0; layout.sets.len().div_ceil(64)].into(),
            });
            let words = set_layout.words.0..set_layout.words.1;
            if let Some(bits) = cached.experts.get_mut(words) {
                copy_expert_mask(bits, experts, set_layout.experts)?;
            }
            if let Some(word) = cached.sets.get_mut(set / 64) {
                *word |= 1 << (set % 64);
            }
        }
        let Some(reason) = &experts.incomplete else {
            continue;
        };
        // A single token uses a fixed number of experts. Once that many were seen, none is missing.
        let is_all = *per_token > 0 && total_ones(bits) >= u64::from(*per_token);
        if pass.pass.tokens == 1 && is_all {
            continue;
        }
        match uncertain.last_mut() {
            Some(last) if last.sets.1 + 1 == *set && last.reason == *reason => last.sets.1 = *set,
            _ => uncertain.push(IncompleteSets {
                sets: (*set, *set),
                reason: reason.clone(),
            }),
        }
    }
    let mut rows = vec![None; graph.tables.len()];
    for entry in &event.rows {
        let table = graph.tables.binary_search(&index(entry.tensor.0));
        let table = table.ok().and_then(|table| rows.get_mut(table));
        let table = table.filter(|rows| rows.is_none());
        *table.ok_or("the rows do not match the compute graph")? = Some(entry.rows);
    }
    let rows: Option<Vec<u64>> = rows.into_iter().collect();
    Ok(PassResult {
        line,
        experts: used_experts.into(),
        incomplete: uncertain.into(),
        cached,
        rows: rows
            .ok_or("the rows do not match the compute graph")?
            .into(),
    })
}

/// Sets the bits of these experts of a set. Fails unless the numbers are ascending and less than
/// `count`.
fn set_expert_bits(bits: &mut [u64], experts: &[u32], count: u32) -> Result<(), &'static str> {
    let is_ascending = experts.windows(2).all(|two| two[0] < two[1]);
    if !is_ascending || experts.last().is_some_and(|last| *last >= count) {
        return Err("invalid expert numbers");
    }
    for expert in experts {
        if let Some(word) = bits.get_mut(index(expert / 64)) {
            *word |= 1 << (expert % 64);
        }
    }
    Ok(())
}

/// Copies the bits of these experts of a set. Fails unless all numbers are less than `count`.
fn copy_expert_mask(
    bits: &mut [u64],
    experts: &ExpertMask,
    count: u32,
) -> Result<(), &'static str> {
    if experts.end() > u64::from(count) {
        return Err("invalid expert numbers");
    }
    for (bits, word) in bits.iter_mut().zip(experts.words()) {
        *bits = *word;
    }
    Ok(())
}

/// A model as it was after one pass. Queries are read-only, so looking back doesn't affect the
/// running trace.
#[derive(Clone, Copy, Debug)]
pub struct ModelView<'a> {
    state: &'a ModelState,
    /// Index of the pass, which is its number minus one.
    pass: Option<u64>,
    /// The line as of which to look up what is in RAM. `None` if that state has been dropped.
    ram: Option<Line>,
    /// How the engine reads each tensor, and from which location.
    access: &'a [u16],
    /// One bit for each expert that was in the engine's expert cache when the pass looked up its
    /// experts. `None` if that's unknown, or if the cache no longer exists.
    cached: Option<&'a [u64]>,
}

impl<'a> ModelView<'a> {
    pub fn model(&self) -> &'a Model {
        &self.state.model
    }

    /// `None` if there hasn't been a pass yet.
    pub fn pass(&self) -> Option<&'a Pass> {
        self.pass_record().map(|record| &record.pass)
    }

    fn pass_record(&self) -> Option<&'a PassRecord> {
        self.state.passes()?.get(self.pass?)
    }

    fn graph(&self) -> Option<&'a Graph> {
        self.state.graphs.get(self.pass_record()?.graph)
    }

    fn query(&self, pieces: &[Piece]) -> Query {
        Query::new(&self.state.model, &self.state.layout, pieces)
    }

    /// Size of the KV cache, according to the compute graph of this pass. Doesn't include the caches
    /// of its draft passes.
    pub fn cache_bytes(&self) -> Option<u64> {
        self.graph()?.cache_bytes
    }

    /// Whether the engine computes with copies of the experts in its expert cache, according to the
    /// compute graph of this pass.
    pub fn uses_expert_cache(&self) -> bool {
        self.graph().is_some_and(|graph| graph.uses_expert_cache)
    }

    /// What this pass found in the expert cache when it looked up these experts. `None` if it didn't
    /// look them up, or if the result is unknown. Draft passes aren't included, because llama.cpp only
    /// creates the cache for the context of the main model.
    // ENGINE(llama.cpp b13710): common/speculative.cpp `moe_cache_size = 0`
    pub fn cache_lookups(&self, pieces: &[Piece]) -> Option<CacheLookups> {
        self.state
            .cache_lookups(self.pass_record()?, &self.query(pieces))
    }

    /// How many bytes the kernel reads at once if a page of the model files is missing. `None` if
    /// unknown.
    pub fn read_ahead_bytes(&self) -> Option<u64> {
        self.state.read_ahead_bytes
    }

    /// Returns the folio sizes in which the model files are cached, each with the number of bytes in
    /// RAM. Doesn't include embedding tables, whose pages aren't listed. Empty if nothing is known.
    pub fn folio_sizes(&self) -> Vec<(u64, u64)> {
        self.ram
            .map_or(Vec::new(), |line| self.state.folio_sizes(line))
    }

    /// How well the compute graph of this pass matches the model file. `None` if there hasn't been
    /// a pass yet.
    pub fn graph_match(&self) -> Option<GraphMatch> {
        self.graph().map(|graph| graph.matched)
    }

    /// Same as `usage` in [`ModelView::stats`], without computing what is in RAM.
    pub fn usage(&self, pieces: &[Piece]) -> Usage {
        let used = |pass| self.state.usage(pass, &self.query(pieces));
        self.pass_record().map_or(Usage::No, used)
    }

    /// Same as `disk` in [`ModelView::stats`], without computing what is in RAM.
    pub fn disk(&self, pieces: &[Piece]) -> Option<DiskActivity> {
        self.state.disk(&[self.pass?], &self.query(pieces))
    }

    /// What the pass read from disk that can't be assigned to a piece of the model. `None` if
    /// that's unknown or if there hasn't been a pass yet.
    pub fn unattributed_reads(&self) -> Option<UnattributedReads> {
        self.state.unattributed_reads(&[self.pass?])
    }

    /// Everything about these pieces, taken together. Bytes that belong to two of them count once.
    pub fn stats(&self, pieces: &[Piece]) -> Stats {
        let query = self.query(pieces);
        let (locations, unused_cache) = self.state.locations(&query, self.ram, self.access);
        let with_cache = self.cached.and_then(|cached| {
            self.state
                .locations_with_cache(&query, cached, self.ram, self.access)
        });
        let used = |pass| self.state.usage(pass, &query);
        Stats {
            size_bytes: query
                .tensors(&self.state.layout)
                .map(|tensor| tensor.bytes)
                .sum(),
            locations,
            locations_with_cache: with_cache.unwrap_or(locations),
            unused_cache,
            used: self.pass_record().map_or(Usage::No, used),
            disk: self.pass.and_then(|pass| self.state.disk(&[pass], &query)),
            last_use: self.pass.and_then(|pass| self.state.last_use(pass, &query)),
        }
    }

    /// What was read from disk between this pass and the next one, or before the first pass if
    /// there hasn't been one yet. Includes the reads of draft passes until the next pass begins.
    /// From then on, they belong to that one. `None` if unknown.
    pub fn reads_after_pass(&self, pieces: &[Piece]) -> Option<DiskActivity> {
        self.state.reads_after_pass(self.pass, &self.query(pieces))
    }

    /// What was read in the same time that can't be assigned to a piece of the model.
    pub fn unattributed_reads_after_pass(&self) -> Option<UnattributedReads> {
        self.state.unattributed_reads_after_pass(self.pass)
    }

    /// The last `passes` passes of this kind up to this one.
    pub fn window(&self, kind: PassKind, passes: u32) -> PassRange<'a> {
        let up_to_this = self.passes_up_to_here();
        let same_kind = up_to_this.filter(|(_, pass)| pass.kind == kind);
        let last = same_kind.map(|(number, _)| number).take(index(passes));
        self.run(last.collect())
    }

    /// The last passes that processed a prompt, up to this one. They belong to the same prompt,
    /// unless the one before it was aborted, because that isn't visible in the events. Empty if
    /// this pass generates text.
    pub fn prompt(&self) -> PassRange<'a> {
        let mut passes = Vec::new();
        for (number, pass) in self.passes_up_to_here() {
            // Only the last pass of a prompt requests logits. If an earlier pass requested some, it
            // was the end of the previous prompt.
            let is_another = !passes.is_empty() && pass.outputs > 0;
            if pass.kind != PassKind::Prompt || is_another {
                break;
            }
            passes.push(number);
        }
        self.run(passes)
    }

    /// All passes up to this one that are still kept, latest first.
    fn passes_up_to_here(&self) -> impl Iterator<Item = (u64, &'a Pass)> + use<'a> {
        let passes = self.state.passes();
        let first = passes.map_or(0, |passes| passes.kept().start);
        let numbers = first..self.pass.map_or(first, |pass| pass + 1);
        let pass = move |number| Some((number, &passes?.get(number)?.pass));
        numbers.rev().filter_map(pass)
    }

    fn run(&self, mut passes: Vec<u64>) -> PassRange<'a> {
        passes.reverse();
        PassRange {
            view: *self,
            passes,
        }
    }
}

/// Several passes of one model.
#[derive(Clone, Debug)]
pub struct PassRange<'a> {
    view: ModelView<'a>,
    /// Indices of the passes, oldest first.
    passes: Vec<u64>,
}

impl<'a> PassRange<'a> {
    /// What each of these passes used, for calculations about many windows and cache sizes.
    pub fn run_usage(&self) -> RunUsage<'a> {
        self.view.state.run_usage(&self.passes, self.view.access)
    }

    /// Number of passes, which can be lower than requested.
    pub fn passes(&self) -> u32 {
        self.passes.len().try_into().unwrap_or(u32::MAX)
    }

    pub fn use_count(&self, pieces: &[Piece]) -> UseCount {
        self.view
            .state
            .count_uses(&self.passes, &self.view.query(pieces))
    }

    /// Adds up what each pass used, except for what it read from GPU memory. Bytes that several
    /// passes used count several times.
    pub fn total_usage_without_gpu(&self, pieces: &[Piece]) -> Amount {
        let query = self.view.query(pieces);
        self.view
            .state
            .total_usage_without_gpu(&self.passes, &query)
    }

    pub fn working_set(&self, pieces: &[Piece]) -> WorkingSet {
        let query = self.view.query(pieces);
        self.view
            .state
            .working_set(&self.passes, &query, self.view.ram)
    }

    /// What the passes read from disk. An interval that several of them share counts once. `None`
    /// if the disk reads of any of them are unknown.
    pub fn disk(&self, pieces: &[Piece]) -> Option<DiskActivity> {
        self.view.state.disk(&self.passes, &self.view.query(pieces))
    }

    /// What the passes read from disk that can't be assigned to a piece of the model. `None` in the
    /// same cases as [`PassRange::disk`].
    pub fn unattributed_reads(&self) -> Option<UnattributedReads> {
        self.view.state.unattributed_reads(&self.passes)
    }

    /// Leaves out the passes whose disk reads are unknown or incomplete.
    #[must_use]
    pub fn with_known_reads(mut self) -> PassRange<'a> {
        let state = self.view.state;
        self.passes.retain(|pass| {
            let reads = state.unattributed_reads(&[*pass]);
            reads.is_some_and(|reads| !reads.is_partial)
        });
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recording::Reader;

    /// Dropping old passes relies on this running total. If it drifted, history would grow without
    /// limit or be dropped entirely.
    #[test]
    fn kept_bytes_matches_a_full_recount() {
        for recording in tt_fixtures::recordings() {
            for keep_bytes in [usize::MAX, 30_000, 0] {
                let mut session = Session::new(keep_bytes);
                for (line, observation) in
                    (1..).zip(Reader::new(recording.text.as_bytes()).unwrap())
                {
                    session.observe(observation.unwrap()).unwrap();
                    let counted: usize = session.models.values().map(ModelState::recount).sum();
                    let label = &recording.label;
                    assert_eq!(session.history_bytes(), counted, "{label}, line {line}");
                }
            }
        }
    }
}
