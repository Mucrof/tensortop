//! State of one model: its compute graphs, its passes and what is in RAM. It can be queried as of
//! any earlier line that is still in the history. The state is kept when the engine unloads the
//! model, so a model that is loaded again keeps its history.

use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use tt_model::{Model, TensorId};

use crate::accessed::AccessedState;
use crate::graph::{COPY, EXPERTS, Graph, ROWS, SCAN_ONLY, WHOLE, location_bits};
use crate::history::{History, Line};
use crate::intervals::{Interval, Intervals, PassId, UnlistedActivity};
use crate::layout::ModelLayout;
use crate::numbers::{count, index};
use crate::passes::{PassRecord, Passes};
use crate::ram::{FolioRun, RamHistory, merge_runs};
use crate::{
    ContextId, DiskInterval, LoadState, Location, ModelId, PageRun, PassNumber, RamSnapshot, Time,
};

/// Which part of a tensor's copy in anonymous memory is in RAM.
#[derive(Clone, PartialEq, Eq, Default, Debug)]
pub(crate) enum CopyResidency {
    /// Not checked yet.
    #[default]
    Unknown,
    Ranges(Box<[(u64, u64)]>),
    /// Total number of bytes, for a tensor that is or could be an embedding table. The ranges
    /// aren't reported, because they would show which rows were read.
    Total(u64),
}

/// What we know about one tensor.
#[derive(Default, Debug)]
pub(crate) struct TensorState {
    pub own_pages: History<OwnPages>,
    pub copy: History<CopyResidency>,
    /// Whether a graph has named the tensor, and whether one has read it by row.
    in_graph: bool,
    read_by_row: bool,
    /// A copy of it was reported since the model was loaded.
    has_copy: bool,
}

/// State of the pages that contain nothing but one tensor.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub(crate) struct OwnPages {
    /// The pages aren't listed, only their total size is reported. That's the case for an embedding
    /// table, because the pages would show which rows were read. It's also the case for a tensor
    /// that could be one because no graph has named it yet.
    pub only_total: bool,
    /// Total size of the unlisted pages that are in RAM.
    pub bytes: u64,
}

/// Refers to a value that was replaced by a newer one. It's only kept for queries about the past.
#[derive(Clone, Copy, Debug)]
enum Replaced {
    Block(u32),
    OwnPages(usize),
    Copy(usize),
}

/// The passes of one context over the model.
#[derive(Debug)]
pub(crate) struct ContextState {
    pub context: ContextId,
    /// Line of its first graph.
    pub line: Line,
    /// Total size of the tensors in its largest graph.
    pub max_graph_bytes: u64,
    /// The session's pass counter, which counts all contexts, after its latest pass began.
    pub pass_counter: Option<u64>,
    /// Number of its passes since the last pass of the main context. The first field is that
    /// pass's `pass_counter`.
    consecutive_passes: (Option<u64>, u32),
    /// Whether it is or was the main context.
    was_main: bool,
    /// Number of its passes that aren't draft passes of another one. Compute calls without input
    /// tokens don't count.
    pub separate_passes: u64,
    /// The most tokens in one of its passes.
    pub max_tokens: u32,
    /// Whether its last pass with input tokens was full and requested no logits. Then the prompt
    /// continues in the next pass.
    pub is_within_prompt: bool,
    pub passes: Passes,
}

/// A context that reads less of the model than the main one is assumed to compute draft passes, as
/// a multi-token prediction head does. If it runs more passes than this between two passes of the
/// main context, it's assumed to have replaced that one.
const MAX_DRAFT_PASSES: u32 = 64;

#[derive(Debug)]
pub(crate) struct ModelState {
    pub model: Model,
    pub layout: ModelLayout,
    pub read_ahead_bytes: Option<u64>,
    pub line: Line,
    pub found_at: Time,
    pub load_state: LoadState,
    /// When `load_state` last changed.
    pub state_since: Time,
    /// Line and time at which the model was last unloaded or started to load again. A pass that
    /// began before that can't be running anymore, and locations from earlier graphs are outdated.
    pub unloaded_at: (Line, Time),
    /// All models that have been loaded at the same time as this one and may be its draft model, or
    /// the other way round. Encoders for images or audio have none.
    pub coexisting: BTreeSet<ModelId>,
    /// The session's pass counter when `load_state` last changed.
    pub pass_counter: u64,
    pub graphs: Vec<Graph>,
    pub contexts: Vec<ContextState>,
    /// Index of the main context, whose passes count. `None` until the first pass has begun. A
    /// compute call that only prepares a pass doesn't count as one.
    pub main: Option<usize>,
    /// The draft passes since the last pass of the main context, each with its line, oldest first.
    /// They will be a part of the next one. Contains no more than [`MAX_DRAFT_PASSES`], so that the
    /// passes of abandoned contexts can be dropped.
    pending_drafts: VecDeque<(Line, PassId)>,
    /// Set if this is a draft model, that is, if the engine reads more of another model.
    pub is_draft: bool,
    /// Rank of the context that reads the most of the model.
    rank: Option<Rank>,
    pub tensors: Vec<TensorState>,
    /// How the engine currently reads each tensor, and from which location. For each way of
    /// reading, the latest graph that contains the tensor wins. If there is none, this is the
    /// location found by a memory search. Each pass keeps the version from when it ran.
    pub access: Arc<[u16]>,
    /// The graph that was last reported or used. Reset when the model is unloaded or reloaded.
    current_graph: Option<usize>,
    pub ram: RamHistory,
    /// The pages for which the last snapshot only reported a total, in ascending order.
    unlisted_pages: Vec<(u32, u32)>,
    /// Line of the first snapshot of what is in RAM.
    pub first_snapshot: Option<Line>,
    /// The first line that contained the folio size of any page.
    pub first_folio_info: Option<Line>,
    pub intervals: Intervals,
    /// End of the latest interval, even if it wasn't kept. `None` until there has been one.
    pub last_interval_end: Option<Time>,
    /// Replaced values with the line that replaced them, oldest first.
    replaced: VecDeque<(Line, Replaced)>,
    replaced_bytes: usize,
    /// The state before this line is no longer available.
    pub history_start: Line,
    /// Recent pass activity. `None` until the first pass after a load.
    pub pass_activity: Option<PassActivity>,
    /// The latest time window in which accessed bits were checked. `None` until the first one after
    /// a load.
    pub accessed: Option<AccessedState>,
    /// When the engine had last finished loading the model.
    pub loaded_at: Time,
}

/// Time of recent passes, used to determine whether the engine is active.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PassActivity {
    /// Latest time at which a pass began or ended.
    pub last_event: u64,
    /// Start of the current activity. All gaps between passes since then were shorter than
    /// `IDLE_TIMEOUT_NS`.
    pub since: u64,
}

/// Limit for the bytes read or evicted in one interval, so that sums can't overflow. No disk is
/// fast enough to reach it.
const MAX_INTERVAL_BYTES: u64 = 1 << 50;
/// Maximum number of passes per interval. Each of them stores the numbers of all others.
const MAX_INTERVAL_PASSES: usize = 1_000;

/// A snapshot that has been checked against the model.
pub(crate) struct CheckedSnapshot {
    pages: Vec<FolioRun>,
    copies: BTreeMap<usize, Vec<(u64, u64)>>,
    unlisted: BTreeMap<usize, u64>,
}

/// Sort key for contexts. The one that reads the most comes first. If two read the same amount,
/// it's the one whose first graph came earlier.
pub(crate) type Rank = (Reverse<u64>, Line);

impl ContextState {
    pub(crate) fn new(context: ContextId, line: Line) -> ContextState {
        ContextState {
            context,
            line,
            max_graph_bytes: 0,
            pass_counter: None,
            consecutive_passes: (None, 0),
            was_main: false,
            separate_passes: 0,
            max_tokens: 0,
            is_within_prompt: false,
            passes: Passes::default(),
        }
    }
}

impl ModelState {
    pub(crate) fn new(
        model: Model,
        layout: ModelLayout,
        line: Line,
        at: Time,
        started: u64,
    ) -> ModelState {
        ModelState {
            ram: RamHistory::new(layout.pages(), layout.page_bytes),
            tensors: layout
                .tensors
                .iter()
                .map(|_| TensorState::default())
                .collect(),
            access: layout.tensors.iter().map(|_| 0).collect(),
            model,
            layout,
            read_ahead_bytes: None,
            line,
            found_at: at,
            load_state: LoadState::Loaded,
            state_since: at,
            unloaded_at: (0, Time(0)),
            coexisting: BTreeSet::new(),
            pass_counter: started,
            graphs: Vec::new(),
            contexts: Vec::new(),
            main: None,
            pending_drafts: VecDeque::new(),
            is_draft: false,
            rank: None,
            current_graph: None,
            unlisted_pages: Vec::new(),
            first_snapshot: None,
            first_folio_info: None,
            intervals: Intervals::default(),
            last_interval_end: None,
            replaced: VecDeque::new(),
            replaced_bytes: 0,
            history_start: 0,
            pass_activity: None,
            accessed: None,
            loaded_at: Time(0),
        }
    }

    /// The passes of the main context.
    pub(crate) fn passes(&self) -> Option<&Passes> {
        self.contexts.get(self.main?).map(|context| &context.passes)
    }

    pub(crate) fn record(&self, id: PassId) -> Option<&PassRecord> {
        self.contexts.get(id.context)?.passes.get(id.index)
    }

    /// Returns a pass and the draft passes that are a part of it.
    pub(crate) fn parts<'a>(
        &'a self,
        pass: &'a PassRecord,
    ) -> impl Iterator<Item = &'a PassRecord> {
        let drafts = pass.drafts.iter().filter_map(|id| self.record(*id));
        std::iter::once(pass).chain(drafts)
    }

    pub(crate) fn rank(&self) -> Option<Rank> {
        self.rank
    }

    /// Total size of the tensors in the largest graph of the model.
    pub(crate) fn max_graph_bytes(&self) -> u64 {
        self.rank.map_or(0, |(Reverse(bytes), _)| bytes)
    }

    /// Records the size of a graph of this context. Returns whether that improved the rank of the
    /// model.
    pub(crate) fn record_graph_size(&mut self, context: usize, bytes: u64) -> bool {
        let Some(context) = self.contexts.get_mut(context) else {
            return false;
        };
        context.max_graph_bytes = context.max_graph_bytes.max(bytes);
        let rank = Some((Reverse(context.max_graph_bytes), context.line));
        let is_first = self.rank.is_none() || rank < self.rank;
        if is_first {
            self.rank = rank;
        }
        is_first
    }

    /// Sets whether this is a draft model.
    pub(crate) fn set_draft(&mut self, is_draft: bool) {
        if self.is_draft != is_draft {
            self.is_draft = is_draft;
            for context in &mut self.contexts {
                context.passes.set_draft(is_draft);
            }
        }
    }

    /// Returns the value of the pass counter from which draft passes for this context are
    /// counted. That's the last pass of this context or the main one, or the time at which the
    /// model was loaded if that's later.
    pub(crate) fn draft_count_start(&self, context: usize) -> u64 {
        let started = |context: usize| self.contexts.get(context)?.pass_counter;
        let last = started(context).max(self.main.and_then(started));
        last.map_or(self.pass_counter, |last| last.max(self.pass_counter))
    }

    /// Handles the start of the latest pass of a context. For the main one, the draft passes since
    /// the previous pass become a part of it. For any other, the pass may be a draft pass for the
    /// next pass of the main one.
    pub(crate) fn assign_drafts(&mut self, context: usize) {
        let Some(passes) = self.contexts.get(context).map(|state| &state.passes) else {
            return;
        };
        let Some(line) = passes.last().map(|pass| pass.line) else {
            return;
        };
        let this = PassId {
            context,
            index: passes.kept().end - 1,
        };
        if Some(context) != self.main {
            self.pending_drafts.push_back((line, this));
            if self.pending_drafts.len() > index(MAX_DRAFT_PASSES) {
                self.pending_drafts.pop_front();
            }
            return;
        }
        let mut drafts: Vec<PassId> = self.pending_drafts.drain(..).map(|(_, id)| id).collect();
        // If this context has just become the main one, its own last pass is the previous one.
        let previous = drafts.iter().rposition(|id| id.context == context);
        drafts.drain(..previous.map_or(0, |previous| previous + 1));
        if !drafts.is_empty() {
            self.add_drafts(this, drafts);
        }
    }

    /// Makes draft passes a part of a pass that has just begun.
    fn add_drafts(&mut self, this: PassId, drafts: Vec<PassId>) {
        let mut passes = std::mem::take(&mut self.contexts[this.context].passes);
        let (mut graphs, mut open_parts, mut intervals) = (Vec::new(), 0, BTreeSet::new());
        for id in &drafts {
            let Some(state) = self.contexts.get_mut(id.context) else {
                continue;
            };
            if let Some(draft) = state.passes.get(id.index) {
                state.separate_passes -= u64::from(draft.pass.tokens > 0);
                if !graphs.contains(&draft.graph) {
                    graphs.push(draft.graph);
                }
                match &draft.end {
                    Some(end) => passes.add_to_summaries(this.index, draft.graph, end),
                    None => open_parts += 1,
                }
                if let Some((first, last)) = draft.intervals {
                    intervals.extend(first..=last);
                }
            }
            state
                .passes
                .change(id.index, |draft| draft.part_of = Some(this));
        }
        passes.change(this.index, |pass| {
            (pass.drafts, pass.draft_graphs) = (drafts.into(), graphs.into());
            pass.open_parts += open_parts;
        });
        self.contexts[this.context].passes = passes;
        for interval in intervals {
            self.record_sharing(interval);
        }
    }

    /// Whether the oldest pass of a context can't be dropped yet, because it's a part of a pass
    /// that is still kept, or will be a part of the next one.
    pub(crate) fn is_oldest_needed(&self, context: usize) -> bool {
        let passes = self.contexts.get(context);
        let Some(oldest) = passes.and_then(|context| context.passes.first()) else {
            return false;
        };
        match oldest.part_of {
            Some(whole) => {
                let whole_passes = self.contexts.get(whole.context);
                whole_passes.is_some_and(|state| state.passes.kept().contains(&whole.index))
            }
            None => {
                let first = self.pending_drafts.front();
                Some(context) != self.main && first.is_some_and(|(line, _)| oldest.line >= *line)
            }
        }
    }

    /// Updates the main context when a pass of `context` begins. Isn't called for a compute call
    /// that only prepares a pass.
    ///
    /// An engine can create a new context for the same model and never use the old one again, as
    /// `llama-bench` does for every test. The passes of the new one would be mistaken for draft
    /// passes if it didn't become the main one.
    pub(crate) fn update_main(&mut self, context: usize) {
        let main = self.main.and_then(|main| self.contexts.get(main));
        let (last, most_bytes) =
            main.map_or((None, 0), |main| (main.pass_counter, main.max_graph_bytes));
        let Some(this) = self.contexts.get_mut(context) else {
            return;
        };
        if Some(context) != self.main && last.is_some() {
            if this.consecutive_passes.0 != last {
                this.consecutive_passes = (last, 0);
            }
            this.consecutive_passes.1 += 1;
            let max_passes = match this.max_graph_bytes.cmp(&most_bytes) {
                Ordering::Greater => 1,
                // Two contexts that read the same amount may be taking turns.
                Ordering::Equal => 2,
                Ordering::Less => MAX_DRAFT_PASSES + 1,
            };
            if this.consecutive_passes.1 < max_passes {
                return;
            }
        }
        this.was_main = true;
        self.main = Some(context);
    }

    /// Returns how many passes used another context than the main one and aren't draft passes.
    ///
    /// While the engine can continue, this excludes the passes since the last one of the main
    /// context, because they can become draft passes of the next one. It always excludes contexts
    /// that read less than the main one and never were the main one, such as that of a prediction
    /// head. Their last passes before an unload don't become a part of any other pass.
    pub(crate) fn passes_left_out(&self, can_continue: bool) -> u64 {
        let main = self.main.and_then(|main| self.contexts.get(main));
        let main_bytes = main.map_or(0, |main| main.max_graph_bytes);
        let is_counted = |number: usize| {
            let context = self.contexts.get(number);
            let context = context.filter(|_| Some(number) != self.main);
            context.filter(|context| context.was_main || context.max_graph_bytes >= main_bytes)
        };
        let others = (0..self.contexts.len()).filter_map(is_counted);
        let separate: u64 = others.map(|context| context.separate_passes).sum();
        if !can_continue {
            return separate;
        }
        let pending = self.pending_drafts.iter().map(|(_, id)| *id);
        let pending = pending.filter(|id| is_counted(id.context).is_some());
        let pending = pending.filter_map(|id| self.record(id));
        separate - count(pending.filter(|pass| pass.pass.tokens > 0).count())
    }

    /// Updates the load state. `started` is the current value of the session's pass counter.
    pub(crate) fn set_load_state(
        &mut self,
        line: Line,
        load_state: LoadState,
        at: Time,
        started: u64,
    ) {
        (self.load_state, self.state_since, self.pass_counter) = (load_state, at, started);
        self.pending_drafts.clear();
        if load_state == LoadState::Loaded {
            return;
        }
        // The copies were freed, and the next load can put the tensors somewhere else.
        self.unloaded_at = (line, at);
        self.pass_activity = None;
        self.accessed = None;
        self.forget_locations(line);
    }

    /// Handles the end of a load. The accesses until then don't show what a pass uses, because
    /// llama.cpp reads every tensor that it repacks.
    pub(crate) fn finish_load(&mut self, at: Time) {
        (self.loaded_at, self.accessed) = (at, None);
    }

    /// Discards the current locations of the tensors. The passes so far keep theirs.
    pub(crate) fn forget_locations(&mut self, line: Line) {
        self.current_graph = None;
        self.access = self.access.iter().map(|_| 0).collect();
        for tensor in 0..self.tensors.len() {
            self.tensors[tensor].has_copy = false;
            self.set_copy(line, tensor, CopyResidency::Unknown);
        }
    }

    /// Whether a pass that began at this time belongs to the current load of the model and not to
    /// an earlier one.
    pub(crate) fn is_current_load(&self, start: Time) -> bool {
        start >= self.unloaded_at.1
    }

    // Compute graphs.

    pub(crate) fn add_graph(&mut self, graph: Graph) {
        for (state, access) in self.tensors.iter_mut().zip(&graph.access) {
            state.in_graph |= *access != 0;
            state.read_by_row |= access & ROWS != 0;
        }
        self.graphs.push(graph);
        self.use_graph(self.graphs.len() - 1);
    }

    /// Marks a graph as current: the engine now reads its tensors from the locations in it.
    pub(crate) fn use_graph(&mut self, graph: usize) {
        let Some(named) = self.graphs.get(graph) else {
            return;
        };
        // Most passes use the same graph as the one before.
        if self.current_graph.replace(graph) == Some(graph) {
            return;
        }
        for (state, access) in self.tensors.iter_mut().zip(&named.access) {
            state.has_copy |= access & COPY != 0;
        }
        let after = |(before, named): (&u16, &u16)| {
            if before & SCAN_ONLY != 0 && *named != 0 {
                return *named;
            }
            let access_of = |bits: u16| match named & bits {
                0 => before & bits,
                named => named,
            };
            access_of(WHOLE) | access_of(ROWS) | access_of(EXPERTS) | before & SCAN_ONLY
        };
        let access: Arc<[u16]> = self.access.iter().zip(&named.access).map(after).collect();
        // Keep the old array if nothing changed, so that passes can share it.
        if access != self.access {
            self.access = access;
        }
    }

    /// Sets the locations found by a memory search. Fails if the model doesn't have one of the
    /// tensors.
    pub(crate) fn set_found_locations(
        &mut self,
        locations: &[(TensorId, Location)],
    ) -> Result<(), &'static str> {
        let mut found: BTreeMap<usize, u16> = BTreeMap::new();
        for (tensor, location) in locations {
            let tensor = index(tensor.0);
            if tensor >= self.tensors.len() {
                return Err("unknown tensor");
            }
            *found.entry(tensor).or_insert(SCAN_ONLY) |= location_bits(*location) & WHOLE;
        }
        for (tensor, bits) in &found {
            self.tensors[*tensor].has_copy |= bits & COPY != 0;
        }
        // The location in a graph takes precedence.
        found.retain(|tensor, _| {
            let access = self.access[*tensor];
            access == 0 || access & SCAN_ONLY != 0
        });
        if found.is_empty() {
            return Ok(());
        }
        let mut access = self.access.to_vec();
        for (tensor, bits) in found {
            access[tensor] = bits;
        }
        self.access = access.into();
        Ok(())
    }

    // What is in RAM.

    /// Converts page runs, which are relative to a file, to page numbers that count through all
    /// files.
    fn folio_runs(&self, runs: &[PageRun]) -> Result<Vec<FolioRun>, &'static str> {
        let one = |run: &PageRun| {
            let file = self.layout.files.get(index(run.file.0));
            let (first, end) = file.ok_or("unknown file")?;
            let pages = u64::from(end - first);
            let nothing = run.pages.start == run.pages.end;
            if run.pages.start > run.pages.end || (!nothing && run.pages.start >= pages) {
                return Err("pages past the end of the file");
            }
            if run.folio_order > 30 {
                return Err("invalid folio size");
            }
            // The last folio can extend past the end of the file.
            let within = |page: u64| first + u32::try_from(page.min(pages)).unwrap_or(0);
            Ok(FolioRun {
                first: within(run.pages.start),
                end: within(run.pages.end),
                folio_order: run.folio_order,
            })
        };
        let pages: Result<Vec<FolioRun>, &str> = runs.iter().map(one).collect();
        pages.map(merge_runs)
    }

    /// Checks a snapshot. Fails if it contains something that the model doesn't have.
    pub(crate) fn check_snapshot(
        &self,
        snapshot: &RamSnapshot,
    ) -> Result<CheckedSnapshot, &'static str> {
        let pages = self.folio_runs(&snapshot.pages)?;
        let mut copies: BTreeMap<usize, Vec<(u64, u64)>> = BTreeMap::new();
        for copy in &snapshot.copies {
            let tensor = self.layout.tensors.get(index(copy.tensor.0));
            let size_bytes = tensor.ok_or("unknown tensor")?.size_bytes;
            if copy.start > copy.end || copy.end > size_bytes {
                return Err("the copy is larger than its tensor");
            }
            let ranges = copies.entry(index(copy.tensor.0)).or_default();
            ranges.push((copy.start, copy.end));
        }
        for ranges in copies.values_mut() {
            ranges.sort_unstable();
            ranges.dedup_by(|next, last| {
                let is_adjacent = next.0 <= last.1;
                if is_adjacent {
                    last.1 = last.1.max(next.1);
                }
                is_adjacent
            });
        }
        let mut unlisted: BTreeMap<usize, u64> = BTreeMap::new();
        for table in &snapshot.tables {
            let tensor = self.layout.tensors.get(index(table.tensor.0));
            let (start, end) = tensor.ok_or("unknown tensor")?.own_pages;
            let sum = unlisted.entry(index(table.tensor.0)).or_default();
            *sum = sum.saturating_add(table.bytes);
            if *sum > end - start {
                return Err("more bytes than the table has");
            }
        }
        Ok(CheckedSnapshot {
            pages,
            copies,
            unlisted,
        })
    }

    pub(crate) fn add_snapshot(&mut self, line: Line, mut snapshot: CheckedSnapshot) {
        self.first_snapshot.get_or_insert(line);
        if !snapshot.pages.is_empty() {
            self.first_folio_info.get_or_insert(line);
        }
        let old = &mut self.replaced;
        let on_replaced = |block| old.push_back((line, Replaced::Block(block)));
        self.ram.add_snapshot(line, &snapshot.pages, on_replaced);
        self.unlisted_pages.clear();
        let mut copies = Vec::with_capacity(self.tensors.len());
        let tensors = self.tensors.iter_mut().zip(&self.layout.tensors);
        for (number, (state, layout)) in tensors.enumerate() {
            // A stacked expert tensor is never an embedding table. Anything else could be one until
            // a graph shows how it's read.
            let may_be_table = !state.in_graph && layout.set.is_none();
            let own = OwnPages {
                only_total: layout.has_rows || state.read_by_row || may_be_table,
                bytes: snapshot.unlisted.remove(&number).unwrap_or(0),
            };
            let (start, end) = layout.own_pages;
            if own.only_total && start < end {
                self.unlisted_pages
                    .push(self.layout.pages_of(layout, start, end));
            }
            if state.own_pages.latest().copied().unwrap_or_default() != own
                && state.own_pages.set(line, own)
            {
                self.replaced.push_back((line, Replaced::OwnPages(number)));
            }
            copies.push(match snapshot.copies.remove(&number) {
                // No copy is known, so none was checked.
                None if !state.has_copy => CopyResidency::Unknown,
                ranges if own.only_total => {
                    let ranges = ranges.unwrap_or_default();
                    CopyResidency::Total(ranges.iter().map(|(start, end)| end - start).sum())
                }
                ranges => CopyResidency::Ranges(ranges.unwrap_or_default().into()),
            });
        }
        for (tensor, copy) in copies.into_iter().enumerate() {
            self.set_copy(line, tensor, copy);
        }
    }

    /// Sets which part of a tensor's copy is in RAM from this line on.
    fn set_copy(&mut self, line: Line, tensor: usize, copy: CopyResidency) {
        let history = &mut self.tensors[tensor].copy;
        if history.latest().unwrap_or(&CopyResidency::Unknown) == &copy {
            return;
        }
        self.replaced_bytes += copy_bytes(&copy);
        if history.set(line, copy) {
            self.replaced.push_back((line, Replaced::Copy(tensor)));
        }
    }

    /// Checks an interval. Fails if it contains something that the model doesn't have.
    pub(crate) fn check_interval(
        &self,
        line: Line,
        recorded: &DiskInterval,
        mut passes: Vec<PassId>,
    ) -> Result<(Interval, Vec<FolioRun>, Vec<FolioRun>), &'static str> {
        let read = self.folio_runs(&recorded.read)?;
        let evicted = self.folio_runs(&recorded.evicted)?;
        let direct = self.folio_runs(&recorded.direct)?;
        let is_counted = |run: &FolioRun| {
            let next = self
                .unlisted_pages
                .partition_point(|(_, end)| *end <= run.first);
            let next = self.unlisted_pages.get(next);
            next.is_some_and(|(first, _)| *first < run.end)
        };
        if read.iter().chain(&evicted).chain(&direct).any(is_counted) {
            return Err("it lists pages of a tensor that may only have a total");
        }
        let mut tables: BTreeMap<usize, UnlistedActivity> = BTreeMap::new();
        let add = |sum: &mut u64, bytes: u64| {
            *sum = sum.saturating_add(bytes).min(MAX_INTERVAL_BYTES);
        };
        for table in &recorded.tables {
            let activity = tables.entry(index(table.tensor.0)).or_default();
            add(&mut activity.read_bytes, table.read_bytes);
            add(&mut activity.evicted_bytes, table.evicted_bytes);
        }
        for table in &recorded.direct_tables {
            let activity = tables.entry(index(table.tensor.0)).or_default();
            add(&mut activity.direct_bytes, table.bytes);
        }
        if tables
            .keys()
            .any(|tensor| *tensor >= self.layout.tensors.len())
        {
            return Err("unknown tensor");
        }
        tables.retain(|_, activity| *activity != UnlistedActivity::default());
        let began = self.last_interval_end.unwrap_or(self.found_at);
        if self.last_interval_end.is_some() && recorded.end < began {
            return Err("the interval ends before the previous one");
        }
        let line_of = |pass: &PassId| {
            let context = self.contexts.get(pass.context);
            context
                .and_then(|context| context.passes.get(pass.index))
                .map(|record| record.line)
        };
        passes.sort_unstable_by_key(line_of);
        passes.dedup();
        if passes.len() > MAX_INTERVAL_PASSES {
            return Err("too many passes in one interval");
        }
        let ranges_of = |runs: &[FolioRun]| {
            // Merge adjacent runs, which only differ in their folio size.
            let mut ranges: Vec<(u32, u32)> = runs.iter().map(|run| (run.first, run.end)).collect();
            ranges.dedup_by(|next, last| {
                let is_adjacent = next.0 == last.1;
                if is_adjacent {
                    last.1 = next.1;
                }
                is_adjacent
            });
            ranges.into_boxed_slice()
        };
        let interval = Interval {
            line,
            began: began.min(recorded.end),
            end: recorded.end,
            uncertain: recorded.uncertain,
            read: ranges_of(&merge_runs([&read[..], &direct].concat())),
            evicted: ranges_of(&evicted),
            tables: tables.into_iter().collect(),
            reread_bytes: recorded.reread_bytes,
            other_bytes: recorded.other_bytes,
            passes: passes.into(),
        };
        Ok((interval, read, evicted))
    }

    pub(crate) fn add_interval(
        &mut self,
        interval: Interval,
        read: &[FolioRun],
        evicted: &[FolioRun],
    ) {
        let line = interval.line;
        self.last_interval_end = Some(interval.end);
        if !read.is_empty() || !evicted.is_empty() {
            self.first_folio_info.get_or_insert(line);
        }
        let old = &mut self.replaced;
        let mut on_replaced = |block| old.push_back((line, Replaced::Block(block)));
        self.ram.change(line, read, true, &mut on_replaced);
        self.ram.change(line, evicted, false, &mut on_replaced);
        for (tensor, activity) in &interval.tables {
            let state = self.tensors.get_mut(*tensor);
            let layout = self.layout.tensors.get(*tensor);
            let (Some(state), Some(layout)) = (state, layout) else {
                continue;
            };
            let before = state.own_pages.latest().copied().unwrap_or_default();
            let bytes = (before.bytes + activity.read_bytes).saturating_sub(activity.evicted_bytes);
            let bytes = bytes.min(layout.own_pages.1 - layout.own_pages.0);
            let after = OwnPages { bytes, ..before };
            if after != before && state.own_pages.set(line, after) {
                self.replaced.push_back((line, Replaced::OwnPages(*tensor)));
            }
        }
        if self.is_redundant(&interval) {
            return;
        }
        let passes = interval.passes.clone();
        let number = self.intervals.push(interval);
        for pass in &passes {
            let Some(context) = self.contexts.get_mut(pass.context) else {
                continue;
            };
            context.passes.change(pass.index, |record| {
                let first = record.intervals.map_or(number, |(first, _)| first);
                record.intervals = Some((first, number));
                record.last_interval = Some(line);
            });
        }
        self.record_sharing(number);
    }

    /// Records for each pass which other ones share an interval with it. A draft pass also stands
    /// for the pass that it's a part of.
    fn record_sharing(&mut self, interval: u64) {
        let Some(interval) = self.intervals.get(interval) else {
            return;
        };
        let mut passes = interval.passes.to_vec();
        let part_of = |id: &PassId| self.record(*id)?.part_of;
        passes.extend(interval.passes.iter().filter_map(part_of));
        passes.sort_unstable();
        passes.dedup();
        for passes in passes.chunk_by(|one, other| one.context == other.context) {
            if passes.len() < 2 {
                continue;
            }
            for pass in passes {
                let others = passes.iter().filter(|other| other.index != pass.index);
                let others = others.map(|other| PassNumber(other.index + 1));
                let Some(context) = self.contexts.get_mut(pass.context) else {
                    continue;
                };
                context.passes.change(pass.index, |record| {
                    let shared = &mut record.pass.disk_shared_with;
                    shared.extend(others);
                    shared.sort_unstable();
                    shared.dedup();
                });
            }
        }
    }

    /// Whether an interval adds no information. While the engine is idle, an empty interval is
    /// reported every second. The first one after a pass shows that nothing was read since, and the
    /// others only repeat that.
    fn is_redundant(&self, interval: &Interval) -> bool {
        let Some(last) = self.intervals.last().filter(|last| last.passes.is_empty()) else {
            return false;
        };
        let began_since = self.contexts.iter().any(|context| {
            let latest = context.passes.last();
            latest.is_some_and(|pass| pass.line > last.line || pass.pass.began >= last.end)
        });
        let read_nothing = (interval.reread_bytes, interval.other_bytes) == (0, 0);
        interval.passes.is_empty() && interval.is_quiet() && read_nothing && !began_since
    }

    // History.

    /// Memory used by everything that can be dropped.
    pub(crate) fn bytes(&self) -> usize {
        let passes: usize = self
            .contexts
            .iter()
            .map(|context| context.passes.bytes())
            .sum();
        let old = self.replaced_bytes + self.replaced.len() * size_of::<(Line, Replaced)>();
        passes + self.ram.bytes() + self.intervals.bytes() + old
    }

    /// Frees everything that is only needed for queries about dropped passes.
    pub(crate) fn free(&mut self) {
        // Check all contexts, because another one can still become the main one. Its earlier
        // passes count then.
        let first = |context: &ContextState| Some(context.passes.first()?.line);
        let first = self.contexts.iter().filter_map(first).min();
        self.drop_before(first.unwrap_or(0));
    }

    /// Drops the oldest change, even if a pass that is still kept needs it. Returns false if there
    /// is nothing left to drop.
    pub(crate) fn drop_oldest_change(&mut self) -> bool {
        let oldest = self.replaced.front().map(|(line, _)| *line);
        let oldest = oldest.into_iter().chain(self.intervals.first_line()).min();
        match oldest {
            Some(line) => self.drop_before(line + 1),
            None => return false,
        }
        true
    }

    fn drop_before(&mut self, line: Line) {
        self.history_start = self.history_start.max(line);
        self.intervals.drop_before(self.history_start);
        while let Some((line, old)) = self.replaced.front().copied() {
            if line > self.history_start {
                break;
            }
            self.replaced.pop_front();
            match old {
                Replaced::Block(block) => self.ram.drop_oldest_part(block),
                Replaced::OwnPages(number) => _ = self.tensors[number].own_pages.drop_oldest(),
                Replaced::Copy(number) => {
                    let copy = self.tensors[number].copy.drop_oldest();
                    self.replaced_bytes -= copy.as_ref().map_or(0, copy_bytes);
                }
            }
        }
        for context in &mut self.contexts {
            context.passes.free(self.history_start);
        }
    }

    /// Same as `bytes`, but recomputed from scratch.
    #[cfg(test)]
    pub(crate) fn recount(&self) -> usize {
        let passes: usize = self
            .contexts
            .iter()
            .map(|context| context.passes.recount())
            .sum();
        let copies: usize = self
            .tensors
            .iter()
            .map(|state| state.copy.sum(copy_bytes))
            .sum();
        let old = copies + self.replaced.len() * size_of::<(Line, Replaced)>();
        passes + self.ram.recount() + self.intervals.recount() + old
    }
}

fn copy_bytes(copy: &CopyResidency) -> usize {
    let ranges = match copy {
        CopyResidency::Ranges(ranges) => size_of_val(&**ranges),
        CopyResidency::Unknown | CopyResidency::Total(_) => 0,
    };
    size_of::<(Line, CopyResidency)>() + ranges
}
