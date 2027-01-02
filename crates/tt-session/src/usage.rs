//! Computes what one or more passes used.

use std::collections::BTreeMap;

use crate::graph::{ALL_LOCATIONS, EXPERTS, Graph, ROWS, WHOLE, WITHOUT_GPU, location_bits};
use crate::history::Line;
use crate::layout::{
    Query, TensorLayout, TensorQuery, expert_bytes, for_each_expert_range, has_expert, total_ones,
};
use crate::model_state::ModelState;
use crate::numbers::count;
use crate::passes::{Entry, PassRecord, PassResult, Summary};
use crate::ram::count_pages;
use crate::{Amount, CacheLookups, Location, PassNumber, Reason, Usage, UseCount, WorkingSet};

pub(crate) static NOT_ENDED: Reason = Reason::NotEnded;
static ROWS_REVEAL_TEXT: Reason = Reason::RowsRevealText;

impl ModelState {
    /// Returns the bytes of a tensor that a pass definitely used from these locations, and why it may
    /// have used more. Includes its draft passes.
    fn definitely_used<'a>(
        &'a self,
        pass: &'a PassRecord,
        query: &TensorQuery,
        location_mask: u16,
    ) -> (u64, Option<&'a Reason>) {
        let used = self.used_by_part(pass, query, location_mask);
        let is_read = |graph: &usize| {
            let graph = self.graphs.get(*graph);
            graph.is_some_and(|graph| graph.access(query.index) & location_mask != 0)
        };
        if (used.0 > 0 && used.0 == query.bytes) || !pass.draft_graphs.iter().any(is_read) {
            return used;
        }
        let groups = self.group_by_graph(self.parts(pass));
        let read = self.combined_reads(&groups, query, location_mask);
        let mut reasons = self
            .parts(pass)
            .filter_map(|part| self.unknown_reason(part, query, location_mask));
        let reason = read.may_be_more(query).then(|| reasons.next());
        (read.bytes(query), reason.flatten())
    }

    /// Same as `definitely_used`, but only for the pass itself.
    fn used_by_part<'a>(
        &self,
        pass: &'a PassRecord,
        query: &TensorQuery,
        location_mask: u16,
    ) -> (u64, Option<&'a Reason>) {
        let Some(graph) = self.graphs.get(pass.graph) else {
            return (0, None);
        };
        let access = graph.access(query.index) & location_mask;
        if access == 0 {
            return (0, None);
        }
        let Some(end) = &pass.end else {
            return (0, Some(&NOT_ENDED));
        };
        if access & WHOLE != 0 {
            return (query.bytes, None);
        }
        if access & ROWS != 0 {
            let rows = rows_of(graph, end, query.index);
            return match rows {
                0 => (0, None),
                _ if query.is_whole() => (row_bytes(query.layout, rows), None),
                _ => (0, Some(&ROWS_REVEAL_TEXT)),
            };
        }
        let mut certain_bytes =
            expert_bytes(query, self.layout.set_bits(query.layout, &end.experts));
        let Some(reason) = end.reason(query.layout.set) else {
            return (certain_bytes, None);
        };
        let per_token = u64::from(graph.used_per_token(query.layout.set));
        if query.is_whole() && per_token > 0 {
            // Every token uses this many experts, and they all have the same size.
            certain_bytes = certain_bytes.max(per_token * query.layout.slice_bytes);
            if pass.pass.tokens == 1 {
                return (certain_bytes, None);
            }
        }
        (
            certain_bytes,
            (certain_bytes < query.bytes).then_some(reason),
        )
    }

    /// Returns why it isn't completely known what one part of a pass used of a tensor.
    fn unknown_reason<'a>(
        &self,
        part: &'a PassRecord,
        query: &TensorQuery,
        location_mask: u16,
    ) -> Option<&'a Reason> {
        let graph = self.graphs.get(part.graph)?;
        let access = graph.access(query.index) & location_mask;
        match &part.end {
            _ if access == 0 => None,
            None => Some(&NOT_ENDED),
            Some(_) if access & WHOLE != 0 => None,
            Some(end) if access & ROWS != 0 => {
                let has_rows = rows_of(graph, end, query.index) > 0;
                (has_rows && !query.is_whole()).then_some(&ROWS_REVEAL_TEXT)
            }
            Some(end) => end.reason(query.layout.set),
        }
    }

    pub(crate) fn usage(&self, pass: &PassRecord, query: &Query) -> Usage {
        let (mut sum, mut cause) = (0, None);
        for tensor in query.tensors(&self.layout) {
            let (certain_bytes, uncertain_reason) =
                self.definitely_used(pass, &tensor, ALL_LOCATIONS);
            sum += certain_bytes;
            cause = cause.or(uncertain_reason);
        }
        match (sum, cause) {
            (0, None) => Usage::No,
            (0, Some(reason)) => Usage::Unknown(reason.clone()),
            (bytes, uncertain_reason) => Usage::Yes(Amount::new(bytes, uncertain_reason.is_some())),
        }
    }

    /// Returns what a pass found in the engine's expert cache. `None` if it didn't look up any of these
    /// experts, or if the result is unknown. Biases are ignored, because the cache has none.
    pub(crate) fn cache_lookups(&self, pass: &PassRecord, query: &Query) -> Option<CacheLookups> {
        let end = pass.end.as_ref()?;
        let cached = end.cached.as_ref()?;
        let was_looked_up = |set: &usize| has_expert(&cached.sets, count(*set));
        // The queried experts of each set, one bit per expert.
        let mut sets: BTreeMap<usize, Vec<u64>> = BTreeMap::new();
        let mut lookups = CacheLookups::default();
        for tensor in query.tensors(&self.layout) {
            let set = tensor.layout.set.filter(was_looked_up);
            let Some(set) = set.filter(|_| !tensor.layout.is_bias) else {
                continue;
            };
            if end.reason(Some(set)).is_some() {
                return None;
            }
            let in_cache = self.layout.set_bits(tensor.layout, &cached.experts);
            lookups.cached_bytes += expert_bytes(&tensor, in_cache);
            let queried = sets.entry(set).or_insert_with(|| vec![0; in_cache.len()]);
            let experts = tensor.parts.iter().map(|part| part.experts);
            for expert in experts.flat_map(|(first, last)| first..=last) {
                let word = usize::try_from(expert / 64).ok();
                if let Some(word) = word.and_then(|word| queried.get_mut(word)) {
                    *word |= 1 << (expert % 64);
                }
            }
        }
        for (set, queried) in &sets {
            let words = self.layout.sets.get(*set)?.words;
            let used = end.experts.get(words.0..words.1)?;
            let in_cache = cached.experts.get(words.0..words.1)?;
            for ((queried, used), in_cache) in queried.iter().zip(used).zip(in_cache) {
                lookups.experts += u64::from(queried.count_ones());
                lookups.used += u64::from((queried & used).count_ones());
                lookups.hits += u64::from((queried & used & in_cache).count_ones());
                lookups.cached += u64::from((queried & in_cache).count_ones());
            }
        }
        (!sets.is_empty()).then_some(lookups)
    }

    /// Adds up what each of these passes used, except for what it read from GPU memory.
    pub(crate) fn total_usage_without_gpu(&self, run: &[u64], query: &Query) -> Amount {
        let (mut total_bytes, mut may_be_more) = (0u64, false);
        for pass in self.records(run) {
            for tensor in query.tensors(&self.layout) {
                let (certain_bytes, uncertain_reason) =
                    self.definitely_used(pass, &tensor, WITHOUT_GPU);
                total_bytes = total_bytes.saturating_add(certain_bytes);
                may_be_more |= uncertain_reason.is_some();
            }
        }
        Amount::new(total_bytes, may_be_more)
    }

    /// Whether any of these passes may have used one of the tensors, according to their summary.
    /// This can be true even if none of them did.
    fn may_have_used<'a>(&'a self, passes: &Summary, tensors: &mut GraphQueries<'a>) -> bool {
        passes.graphs.iter().any(|number| {
            let tensors = tensors.in_graphs(self, [*number].into_iter());
            tensors.iter().any(|tensor| {
                let access = self
                    .graphs
                    .get(*number)
                    .map_or(0, |graph| graph.access(tensor.index));
                let experts = self.layout.set_bits(tensor.layout, &passes.experts);
                access & (WHOLE | ROWS) != 0
                    || passes.is_incomplete
                    || expert_bytes(tensor, experts) > 0
            })
        })
    }

    pub(crate) fn count_uses(&self, run: &[u64], query: &Query) -> UseCount {
        let mut count = UseCount::default();
        let Some(passes) = self.passes() else {
            return count;
        };
        let mut tensors = GraphQueries::new(query);
        passes.for_each(run, |entry| {
            let pass = match entry {
                Entry::Summary(passes) => return self.may_have_used(passes, &mut tensors),
                Entry::Pass(pass) => pass,
            };
            let mut is_unknown = false;
            let is_used = tensors.in_graphs(self, pass.graphs()).iter().any(|tensor| {
                let (certain_bytes, uncertain_reason) =
                    self.definitely_used(pass, tensor, ALL_LOCATIONS);
                is_unknown |= uncertain_reason.is_some();
                certain_bytes > 0
            });
            count.used += u32::from(is_used);
            count.unknown += u32::from(is_unknown && !is_used);
            is_used
        });
        count
    }

    /// Returns the latest pass up to `up_to` that definitely used any of the queried pieces.
    pub(crate) fn last_use(&self, up_to: u64, query: &Query) -> Option<PassNumber> {
        let mut tensors = GraphQueries::new(query);
        let last = self.passes()?.latest(up_to, |entry| match entry {
            Entry::Summary(passes) => self.may_have_used(passes, &mut tensors),
            Entry::Pass(pass) => {
                let mut tensors = tensors.in_graphs(self, pass.graphs()).iter();
                tensors.any(|tensor| self.definitely_used(pass, tensor, ALL_LOCATIONS).0 > 0)
            }
        })?;
        Some(PassNumber(last + 1))
    }

    pub(crate) fn records(&self, run: &[u64]) -> impl Iterator<Item = &PassRecord> {
        let passes = self.passes();
        run.iter().filter_map(move |number| passes?.get(*number))
    }

    // Queries about several passes.

    pub(crate) fn working_set(&self, run: &[u64], query: &Query, line: Option<Line>) -> WorkingSet {
        let parts = self.records(run).flat_map(|pass| self.parts(pass));
        let groups = self.group_by_graph(parts);
        let is_known = |line: &Line| self.first_folio_info.is_some_and(|first| first <= *line);
        let line = line.filter(is_known);
        let (mut used, mut used_without_gpu) = ((0, false), (0, false));
        let add_to = |sum: &mut (u64, bool), read: &CombinedReads, tensor: &TensorQuery| {
            sum.0 += read.bytes(tensor);
            sum.1 |= read.may_be_more(tensor);
        };
        let (mut unit_pages, mut need_bytes) = (Vec::new(), 0);
        for tensor in query.tensors(&self.layout) {
            let all = self.combined_reads(&groups, &tensor, ALL_LOCATIONS);
            add_to(&mut used, &all, &tensor);
            let mut graphs = groups.iter().map(|group| group.graph);
            if graphs.any(|graph| graph.access(tensor.index) & !WITHOUT_GPU != 0) {
                let without_gpu = self.combined_reads(&groups, &tensor, WITHOUT_GPU);
                add_to(&mut used_without_gpu, &without_gpu, &tensor);
            } else {
                add_to(&mut used_without_gpu, &all, &tensor);
            }
            let Some(line) = line else { continue };
            for location in [
                Location::File,
                Location::Repacked,
                Location::Copied,
                Location::Unknown,
            ] {
                if all.access & location_bits(location) == 0 {
                    continue;
                }
                let read = self.combined_reads(&groups, &tensor, location_bits(location));
                let state = self.tensors.get(tensor.index);
                let own = state.and_then(|state| state.own_pages.at(line));
                if location != Location::File || own.is_some_and(|own| own.only_total) {
                    need_bytes += read.bytes(&tensor);
                    continue;
                }
                let mut add =
                    |start, end| self.add_folios(line, &tensor, start, end, &mut unit_pages);
                if read.is_whole {
                    tensor
                        .parts
                        .iter()
                        .for_each(|part| add(part.start, part.end));
                } else {
                    for_each_expert_range(&tensor, &read.experts, add);
                    // It's unknown where the rows and the other experts are, so only count their
                    // size.
                    need_bytes += read.bytes(&tensor) - expert_bytes(&tensor, &read.experts);
                }
            }
        }
        WorkingSet {
            used: Amount::new(used.0, used.1),
            used_without_gpu: Amount::new(used_without_gpu.0, used_without_gpu.1),
            need_bytes: line.map(|_| count_pages(unit_pages) * self.layout.page_bytes + need_bytes),
        }
    }

    /// Returns the folio sizes in which the model files are cached, each with the number of bytes in
    /// RAM.
    pub(crate) fn folio_sizes(&self, line: Line) -> Vec<(u64, u64)> {
        let page_bytes = self.layout.page_bytes;
        let mut sizes: BTreeMap<u64, u64> = BTreeMap::new();
        self.ram
            .for_each_run(line, 0, self.layout.pages(), |run, in_ram| {
                if in_ram {
                    let pages = u64::from(run.end - run.first);
                    *sizes.entry(page_bytes << run.folio_order).or_default() += pages * page_bytes;
                }
            });
        sizes.into_iter().collect()
    }

    /// Groups the parts of one or more passes by compute graph.
    fn group_by_graph<'a>(
        &'a self,
        parts: impl Iterator<Item = &'a PassRecord>,
    ) -> Vec<GraphGroup<'a>> {
        let mut groups: Vec<GraphGroup> = Vec::new();
        for pass in parts {
            let Some(graph) = self.graphs.get(pass.graph) else {
                continue;
            };
            let known = groups
                .iter()
                .position(|group| std::ptr::eq(group.graph, graph));
            let known = known.unwrap_or_else(|| {
                groups.push(GraphGroup::new(graph, self.layout.words));
                groups.len() - 1
            });
            let group = &mut groups[known];
            let Some(end) = &pass.end else {
                group.has_open = true;
                continue;
            };
            group.has_ended = true;
            for (all, experts) in group.experts.iter_mut().zip(&end.experts) {
                *all |= experts;
            }
            for (all, rows) in group.rows.iter_mut().zip(&end.rows) {
                *all = all.saturating_add(*rows);
            }
            for (number, set) in self.layout.sets.iter().enumerate() {
                if end.incomplete.is_empty() || end.reason(Some(number)).is_none() {
                    continue;
                }
                let per_token = u64::from(graph.used_per_token(Some(number)));
                let experts = end
                    .experts
                    .get(set.words.0..set.words.1)
                    .map_or(0, total_ones);
                let more = match pass.pass.tokens {
                    1 if per_token > 0 => per_token.saturating_sub(experts),
                    _ => u64::from(set.experts),
                };
                group
                    .unobserved
                    .resize(self.layout.sets.len(), Unobserved::default());
                let unobserved = &mut group.unobserved[number];
                unobserved.min_used = per_token;
                unobserved.max_additional = unobserved.max_additional.saturating_add(more);
            }
        }
        groups
    }

    /// Returns what several passes read of a tensor at the given locations.
    fn combined_reads(
        &self,
        groups: &[GraphGroup],
        tensor: &TensorQuery,
        location_mask: u16,
    ) -> CombinedReads {
        let mut read = CombinedReads::default();
        for group in groups {
            let access = group.graph.access(tensor.index) & location_mask;
            read.has_open |= access != 0 && group.has_open;
            if !group.has_ended {
                continue;
            }
            read.access |= access;
            read.is_whole |= access & WHOLE != 0;
            if access & ROWS != 0 {
                let table = group.graph.tables.binary_search(&tensor.index).ok();
                let rows = table.and_then(|table| group.rows.get(table));
                read.rows = read.rows.saturating_add(rows.copied().unwrap_or(0));
            }
            if access & EXPERTS != 0 {
                let experts = self.layout.set_bits(tensor.layout, &group.experts);
                read.experts.resize(experts.len(), 0);
                for (all, experts) in read.experts.iter_mut().zip(experts) {
                    *all |= experts;
                }
                let set = tensor.layout.set.and_then(|set| group.unobserved.get(set));
                let unobserved = set.copied().unwrap_or_default();
                read.unobserved.min_used = read.unobserved.min_used.max(unobserved.min_used);
                read.unobserved.max_additional = read
                    .unobserved
                    .max_additional
                    .saturating_add(unobserved.max_additional);
            }
        }
        read
    }

    /// Adds the pages of all folios that contain these bytes of a tensor.
    fn add_folios(
        &self,
        line: Line,
        tensor: &TensorQuery,
        start: u64,
        end: u64,
        pages: &mut Vec<(u32, u32)>,
    ) {
        let (first, last) = tensor.layout.file;
        let (from, to) = self.layout.pages_of(tensor.layout, start, end);
        self.ram.for_each_run(line, from, to, |run, _| {
            // Folios are aligned relative to the start of the file. The last one can extend past
            // the end of the file.
            let size = 1u64 << run.folio_order;
            let start = u64::from(run.first - first) / size * size;
            let end = u64::from(run.end - first).next_multiple_of(size);
            let page = |page: u64| u32::try_from(u64::from(first) + page).unwrap_or(last);
            pages.push((page(start), page(end).min(last)));
        });
    }
}

/// The queried tensors that a pass reads, without duplicates. An expert has slices in several
/// tensors. If they are all read in the same way, the first one is enough to tell whether the
/// expert was used. The tensors are cached, because consecutive passes almost always have the same
/// graphs.
struct GraphQueries<'a> {
    query: &'a Query,
    graphs: Vec<usize>,
    tensors: Vec<TensorQuery<'a>>,
}

impl<'a> GraphQueries<'a> {
    fn new(query: &'a Query) -> GraphQueries<'a> {
        GraphQueries {
            query,
            graphs: Vec::new(),
            tensors: Vec::new(),
        }
    }

    /// Returns the tensors that any of these graphs reads.
    fn in_graphs(
        &mut self,
        model: &'a ModelState,
        graphs: impl Iterator<Item = usize> + Clone,
    ) -> &[TensorQuery<'a>] {
        if !self.graphs.iter().copied().eq(graphs.clone()) {
            self.graphs.clear();
            self.graphs.extend(graphs);
            let graphs = || {
                self.graphs
                    .iter()
                    .filter_map(|graph| model.graphs.get(*graph))
            };
            let read = self.query.tensors(&model.layout);
            self.tensors.clear();
            self.tensors.extend(
                read.filter(|tensor| graphs().any(|graph| graph.access(tensor.index) != 0)),
            );
            self.tensors.dedup_by(|next, last| {
                next.has_same_experts(last)
                    && graphs().all(|graph| graph.access(next.index) == graph.access(last.index))
            });
        }
        &self.tensors
    }
}

/// Parts of passes that have the same compute graph.
struct GraphGroup<'a> {
    graph: &'a Graph,
    has_open: bool,
    has_ended: bool,
    experts: Vec<u64>,
    rows: Vec<u64>,
    /// One entry per expert set. Empty if all experts are known.
    unobserved: Vec<Unobserved>,
}

/// Experts that must or may have been used although they weren't observed.
#[derive(Clone, Copy, Default)]
struct Unobserved {
    /// Minimum number of experts used by a single pass, including the observed ones.
    min_used: u64,
    /// Maximum number of additional experts used by all passes together.
    max_additional: u64,
}

impl GraphGroup<'_> {
    fn new(graph: &Graph, words: usize) -> GraphGroup<'_> {
        GraphGroup {
            graph,
            has_open: false,
            has_ended: false,
            experts: vec![0; words],
            rows: vec![0; graph.tables.len()],
            unobserved: Vec::new(),
        }
    }
}

/// What several passes read of a tensor.
#[derive(Default)]
struct CombinedReads {
    access: u16,
    has_open: bool,
    is_whole: bool,
    rows: u64,
    experts: Vec<u64>,
    unobserved: Unobserved,
}

impl CombinedReads {
    /// Returns the bytes that were definitely used. Rows count as if none was looked up twice.
    fn bytes(&self, tensor: &TensorQuery) -> u64 {
        if self.is_whole {
            return tensor.bytes;
        }
        let experts = expert_bytes(tensor, &self.experts) + self.unobserved_bytes(tensor);
        let rows = if tensor.is_whole() {
            row_bytes(tensor.layout, self.rows)
        } else {
            0
        };
        experts.max(rows)
    }

    /// Size of the experts that must have been used in addition to the observed ones.
    fn unobserved_bytes(&self, tensor: &TensorQuery) -> u64 {
        if self.is_whole || !tensor.is_whole() {
            return 0;
        }
        self.unobserved
            .min_used
            .saturating_sub(total_ones(&self.experts))
            * tensor.layout.slice_bytes
    }

    /// Whether the passes may have used more than `bytes`.
    fn may_be_more(&self, tensor: &TensorQuery) -> bool {
        if self.bytes(tensor) >= tensor.bytes {
            return false;
        }
        let experts = total_ones(&self.experts);
        let surely = if tensor.is_whole() {
            experts.max(self.unobserved.min_used)
        } else {
            experts
        };
        let max_experts = (experts + self.unobserved.max_additional).min(tensor.layout.experts);
        self.has_open || max_experts > surely || (self.rows > 0 && !tensor.is_whole())
    }
}

/// Returns how many rows of an embedding table a pass looked up.
pub(crate) fn rows_of(graph: &Graph, end: &PassResult, tensor: usize) -> u64 {
    let table = graph.tables.binary_search(&tensor).ok();
    table
        .and_then(|table| end.rows.get(table))
        .copied()
        .unwrap_or(0)
}

/// Returns the size of this many rows, but no more than the size of the table.
pub(crate) fn row_bytes(table: &TensorLayout, rows: u64) -> u64 {
    rows.saturating_mul(table.row_bytes).min(table.size_bytes)
}
