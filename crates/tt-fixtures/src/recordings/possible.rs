//! Checks that the synthetic recordings are possible. Expected answers for a sequence of events
//! that can't occur would prove nothing.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use super::scenarios;
use crate::event::{
    Access, AccessedWindow, Begin, DiskInterval, End, Event, Graph, Location, Model, PageRun,
    RamSnapshot, Tensor,
};
use crate::{ExpectedSourceState, UnknownReason};

const PAGE: u64 = 4096;
/// Smallest amount that can be read from a disk.
const MIN_READ_BYTES: u64 = 512;

/// File number, and page number within that file.
type Page = (u32, u64);

/// Pages that are already in RAM when a line says that they were read. This is only possible if
/// they were evicted and read again within the same interval.
fn reread_pages(label: &str) -> Vec<Page> {
    match label {
        "passes" => vec![(0, 7)],
        _ => Vec::new(),
    }
}

#[test]
fn synthetic_recordings_are_possible() {
    for scenario in scenarios() {
        let mut so_far = ReplayState {
            has_text: scenario
                .header
                .sources
                .contains(&("text", ExpectedSourceState::Working)),
            ..ReplayState::default()
        };
        for (index, event) in scenario.events.iter().enumerate() {
            // Line 1 is the header.
            let line = index + 2;
            if let Err(reason) = so_far.apply(event) {
                panic!("{}, line {line}: {reason}", scenario.label);
            }
        }
        if let Err(reason) = so_far.finish() {
            panic!("{}: {reason}", scenario.label);
        }
        assert_eq!(
            so_far.reread,
            reread_pages(scenario.label),
            "{}",
            scenario.label
        );
    }
}

#[derive(Default)]
struct ReplayState<'a> {
    /// Whether the text source is on.
    has_text: bool,
    at: u64,
    /// CPU time, and bytes read from disk.
    counters: [u64; 2],
    models: BTreeMap<u32, &'a Model>,
    /// Models that are being loaded, and models that were unloaded.
    loading: BTreeSet<u32>,
    unloaded: BTreeSet<u32>,
    graphs: BTreeMap<u32, &'a Graph>,
    /// Tensors of each model that are known to have a copy.
    copies: BTreeSet<(u32, usize)>,
    /// What is in RAM of each model: the listed pages, and the number of bytes for tensors whose
    /// pages are hidden.
    memory: BTreeMap<u32, (BTreeSet<Page>, BTreeMap<usize, u64>)>,
    begins: BTreeMap<u64, &'a Begin>,
    ends: BTreeMap<u64, &'a End>,
    /// Tensors of each model whose pages the last snapshot only reported as a total.
    totals_only: BTreeMap<u32, BTreeSet<usize>>,
    /// Pages that were in RAM when a pass began, or that were read while it ran. A pass has no
    /// entry if its interval wasn't reported.
    available: BTreeMap<u64, BTreeSet<Page>>,
    /// Tensors whose pages were only reported as a total during a pass.
    uncertain: BTreeMap<u64, BTreeSet<usize>>,
    /// Pages that were read although they were already in RAM.
    reread: Vec<Page>,
    /// End of the last window in which accessed bits were checked.
    window_end: u64,
    has_exited: bool,
}

fn ensure(is_so: bool, reason: &str) -> Result<(), String> {
    match is_so {
        true => Ok(()),
        false => Err(reason.to_owned()),
    }
}

impl<'a> ReplayState<'a> {
    fn apply(&mut self, event: &'a Event) -> Result<(), String> {
        ensure(!self.has_exited, "an event after the engine has exited")?;
        match event {
            Event::Model(model) => {
                self.clock(model.found_ns)?;
                ensure(
                    !self.models.contains_key(&model.number),
                    "the model number is taken",
                )?;
                check_offsets(model)?;
                self.models.insert(model.number, model);
            }
            Event::ModelLoading { model, at } => {
                self.clock(*at)?;
                self.model(*model)?;
                self.unloaded.remove(model);
                ensure(
                    self.loading.insert(*model),
                    "the model is already being loaded",
                )?;
            }
            Event::ModelLoaded { model, at } => {
                self.clock(*at)?;
                self.loaded_model(*model)?;
                self.loading.remove(model);
            }
            Event::ModelUnloaded { model, at } => {
                self.clock(*at)?;
                self.loaded_model(*model)?;
                self.loading.remove(model);
                self.unloaded.insert(*model);
            }
            Event::Graph(graph) => {
                self.check_graph(graph)?;
                let read = graph.reads.iter().map(|read| (read.tensor, read.location));
                self.add_copies(graph.model, read);
                ensure(
                    self.graphs.insert(graph.number, graph).is_none(),
                    "the graph number is taken",
                )?;
            }
            Event::LocationsFound(found) => {
                self.clock(found.at)?;
                let model = self.loaded_model(found.model)?;
                let is_loaded = !self.loading.contains(&found.model);
                ensure(is_loaded, "a location while the model is being loaded")?;
                let mut tensors = found.tensors.iter();
                let is_present = tensors.all(|(tensor, _)| *tensor < model.tensors.len());
                ensure(is_present, "no such tensor")?;
                self.add_copies(found.model, found.tensors.iter().copied());
            }
            Event::Begin(begin) => {
                self.clock(begin.at)?;
                let graph = self.graphs.get(&begin.graph).ok_or("unknown graph")?;
                self.loaded_model(graph.model)?;
                // The first pass proves that loading has finished.
                self.loading.remove(&graph.model);
                ensure(begin.outputs <= begin.tokens, "more outputs than tokens")?;
                // Calls without input tokens have a separate scheduler number.
                let has_other_kind = self.begins.values().any(|other| {
                    let other_graph = self.graphs.get(&other.graph);
                    other_graph.is_some_and(|other| other.scheduler == graph.scheduler)
                        && (other.tokens > 0) != (begin.tokens > 0)
                });
                ensure(
                    !has_other_kind,
                    "calls of the same scheduler with and without tokens",
                )?;
                ensure(
                    self.begins.keys().all(|call| *call < begin.call),
                    "the call numbers are not ascending",
                )?;
                self.begins.insert(begin.call, begin);
            }
            Event::End(end) => {
                ensure(
                    self.has_text || end.text.is_none(),
                    "text although the text source is off",
                )?;
                self.check_end(end)?;
                ensure(
                    self.ends.insert(end.call, end).is_none(),
                    "the pass ends twice",
                )?;
            }
            Event::Ram(ram) => {
                self.clock(ram.at)?;
                self.check_snapshot(ram)?;
            }
            Event::Disk(disk) => {
                self.clock(disk.at)?;
                self.check_interval(disk)?;
            }
            Event::Accessed(window) => {
                self.clock(window.at)?;
                self.check_accessed_window(window)?;
            }
            Event::Counters {
                at,
                cpu_ns,
                read_bytes,
                ..
            } => {
                self.clock(*at)?;
                let now = [*cpu_ns, *read_bytes];
                let is_ascending = self.counters.iter().zip(&now).all(|(old, new)| old <= new);
                ensure(is_ascending, "a counter decreases")?;
                self.counters = now;
            }
            Event::Lost { at, .. } | Event::Source { at, .. } => {
                self.clock(*at)?;
            }
            Event::TargetExited { at } => {
                self.clock(*at)?;
                self.has_exited = true;
            }
            Event::Unknown(_) => {}
        }
        Ok(())
    }

    fn clock(&mut self, at: u64) -> Result<(), String> {
        ensure(self.at <= at, "the time decreases")?;
        self.at = at;
        Ok(())
    }

    fn model(&self, model: u32) -> Result<&'a Model, String> {
        Ok(self.models.get(&model).copied().ok_or("unknown model")?)
    }

    /// Returns the model if it's loaded or being loaded.
    fn loaded_model(&self, model: u32) -> Result<&'a Model, String> {
        ensure(!self.unloaded.contains(&model), "the model is not loaded")?;
        self.model(model)
    }

    fn add_copies(&mut self, model: u32, tensors: impl Iterator<Item = (usize, Location)>) {
        let copies = tensors
            .filter(|(_, location)| matches!(location, Location::Repacked | Location::Copied));
        self.copies
            .extend(copies.map(|(tensor, _)| (model, tensor)));
    }

    fn check_graph(&self, graph: &Graph) -> Result<(), String> {
        let model = self.loaded_model(graph.model)?;
        for read in &graph.reads {
            let is_stack = model.tensors[read.tensor].experts.is_some();
            ensure(
                is_stack == (read.access == Access::Experts),
                "the wrong kind of read for this tensor",
            )?;
        }
        for tensor in graph.selections.iter().flat_map(|set| &set.tensors) {
            let is_read = graph.reads.iter().any(|read| read.tensor == *tensor);
            ensure(is_read, "an expert set contains a tensor that is not read")?;
        }
        Ok(())
    }

    fn check_end(&self, end: &End) -> Result<(), String> {
        let begin = self.begins.get(&end.call).ok_or("the pass never began")?;
        let graph = self.graphs[&begin.graph];
        let model = self.models[&graph.model];
        ensure(
            end.experts.len() == graph.selections.len(),
            "wrong number of expert sets",
        )?;
        for (experts, set) in end.experts.iter().zip(&graph.selections) {
            let all = model.tensors[set.tensors[0]].experts.unwrap_or(0);
            let count = u32::try_from(experts.experts.len()).unwrap_or(u32::MAX);
            let used = set.used_per_token;
            ensure(
                experts.experts.is_sorted_by(|a, b| a < b),
                "the expert numbers are not ascending",
            )?;
            ensure(
                experts.experts.iter().all(|expert| *expert < all),
                "unknown expert",
            )?;
            let fits = match &experts.incomplete {
                // If no logits are requested, the last layer has nothing to compute.
                None if count == 0 => begin.outputs == 0,
                None => used <= count && count <= all.min(used.saturating_mul(begin.tokens)),
                Some(UnknownReason::LongPass { traced }) => *traced < begin.tokens && count >= used,
                Some(_) => count < all.min(used.saturating_mul(begin.tokens)),
            };
            ensure(fits, "impossible number of experts")?;
        }
        let looked_up: Vec<usize> = end.rows.iter().map(|(table, _)| *table).collect();
        let by_row = graph
            .reads
            .iter()
            .filter(|read| read.access == Access::Rows);
        let by_row: Vec<usize> = by_row.map(|read| read.tensor).collect();
        ensure(
            looked_up == by_row,
            "the embedding tables differ from those in the graph",
        )?;
        let one_each = |(_, rows): &(usize, u64)| *rows == u64::from(begin.tokens);
        ensure(end.rows.iter().all(one_each), "not one row per token")
    }

    /// Tensors whose pages a snapshot would only report as a total now: the embedding tables, and
    /// tensors without experts that no graph has contained yet.
    fn unlisted_tensors(&self, model: &Model) -> BTreeSet<usize> {
        let graphs = self.graphs.values();
        let reads = graphs
            .filter(|graph| graph.model == model.number)
            .flat_map(|graph| &graph.reads);
        let by_row = reads.clone().filter(|read| read.access == Access::Rows);
        let tables: BTreeSet<usize> = by_row.map(|read| read.tensor).collect();
        let named: BTreeSet<usize> = reads.map(|read| read.tensor).collect();
        let is_counted = |tensor: &usize| {
            let info = &model.tensors[*tensor];
            let may_be_table = info.experts.is_none() && !named.contains(tensor);
            info.name == "token_embd.weight" || tables.contains(tensor) || may_be_table
        };
        (0..model.tensors.len()).filter(is_counted).collect()
    }

    /// Tensors whose pages the last snapshot only reported as a total. If there was none yet, those
    /// that a snapshot would treat that way now.
    fn totals_only(&self, model: &Model) -> BTreeSet<usize> {
        let counted = self.totals_only.get(&model.number).cloned();
        counted.unwrap_or_else(|| self.unlisted_tensors(model))
    }

    /// Whether this page is only included in a total instead of being listed.
    fn is_unlisted(&self, model: &Model, page: Page) -> bool {
        self.totals_only(model).iter().any(|number| {
            let tensor = &model.tensors[*number];
            tensor.file == page.0 && own_pages(tensor).contains(&page.1)
        })
    }

    /// Checks the pages listed in one line and returns them individually.
    fn check_pages(&self, model: &Model, runs: &[PageRun]) -> Result<BTreeSet<Page>, String> {
        let mut folios = BTreeMap::new();
        for run in runs {
            let file = usize::try_from(run.file).unwrap_or(usize::MAX);
            let (_, size_bytes) = model.files.get(file).ok_or("no such file")?;
            for number in run.first..run.first + run.pages {
                let page = (run.file, number);
                ensure(
                    number * PAGE < *size_bytes,
                    "a page past the end of the file",
                )?;
                ensure(
                    !self.is_unlisted(model, page),
                    "a page is listed that should be hidden",
                )?;
                ensure(
                    folios.insert(page, run.folio_order).is_none(),
                    "a page is listed twice",
                )?;
            }
        }
        // The kernel reads, keeps and evicts a folio as a whole.
        for ((file, number), folio) in &folios {
            let first = number >> folio << folio;
            for other in first..first + (1 << folio) {
                let page = (*file, other);
                let is_known = folios.get(&page) == Some(folio) || self.is_unlisted(model, page);
                ensure(is_known, &format!("page {other} of the folio is missing"))?;
            }
        }
        Ok(folios.into_keys().collect())
    }

    fn check_snapshot(&mut self, ram: &RamSnapshot) -> Result<(), String> {
        // The page cache is also checked while the model isn't loaded.
        let model = self.model(ram.model)?;
        ensure(
            ram.copies.is_empty() || !self.unloaded.contains(&ram.model),
            "a copy of a model that is not loaded",
        )?;
        self.totals_only
            .insert(ram.model, self.unlisted_tensors(model));
        let pages = self.check_pages(model, &ram.pages)?;
        for (tensor, start, end) in &ram.copies {
            let is_known = self.copies.contains(&(ram.model, *tensor));
            ensure(is_known, "unknown copy")?;
            let size_bytes = model.tensors[*tensor].size_bytes;
            ensure(
                start < end && *end <= size_bytes,
                "a range outside the copy",
            )?;
        }
        let mut unlisted = BTreeMap::new();
        for (tensor, bytes) in &ram.tables {
            self.check_total(model, *tensor, *bytes)?;
            unlisted.insert(*tensor, *bytes);
        }
        self.memory.insert(ram.model, (pages, unlisted));
        Ok(())
    }

    /// Checks whether the hidden pages of a tensor can have this many bytes in RAM.
    fn check_total(&self, model: &Model, tensor: usize, bytes: u64) -> Result<(), String> {
        let tensor = &model.tensors[tensor];
        let pages = own_pages(tensor);
        let is_hidden = !pages.is_empty() && self.is_unlisted(model, (tensor.file, pages.start));
        ensure(is_hidden, "a total for a tensor whose pages are listed")?;
        let all_bytes = (pages.end - pages.start) * PAGE;
        ensure(
            bytes.is_multiple_of(PAGE) && bytes <= all_bytes,
            "impossible number of hidden bytes",
        )
    }

    fn check_accessed_window(&mut self, window: &AccessedWindow) -> Result<(), String> {
        let model = self.loaded_model(window.model)?;
        let is_loaded = !self.loading.contains(&window.model);
        ensure(is_loaded, "a window while the model is being loaded")?;
        ensure(
            self.window_end <= window.from && window.from <= window.at,
            "a window that overlaps the previous one",
        )?;
        self.window_end = window.at;
        let unchecked = window.unchecked.iter();
        let unchecked = unchecked.map(|(reason, pieces)| (*reason, pieces));
        for (reason, pieces) in unchecked.chain([("", &window.accessed)]) {
            for tensor in &pieces.tensors {
                let tensor = model.tensors.get(*tensor).ok_or("no such tensor")?;
                ensure(tensor.experts.is_none(), "an expert tensor as a whole")?;
                let is_table = tensor.name == "token_embd.weight";
                let is_reason = reason == "rows_are_text";
                ensure(is_table == is_reason, "a checked embedding table")?;
            }
            for (tensor, experts) in &pieces.experts {
                let tensor = model.tensors.get(*tensor).ok_or("no such tensor")?;
                let is_known = |expert: &u32| Some(*expert) < tensor.experts;
                ensure(experts.iter().all(is_known), "no such expert")?;
            }
        }
        Ok(())
    }

    fn check_interval(&mut self, disk: &DiskInterval) -> Result<(), String> {
        let model = self.model(disk.model)?;
        let read = self.check_pages(model, &disk.read)?;
        let evicted = self.check_pages(model, &disk.evicted)?;
        let direct = self.check_pages(model, &disk.direct)?;
        ensure(direct.is_disjoint(&read), "a page is in two lists of reads")?;
        let mut direct_folios = disk.direct.iter().map(|run| run.folio_order);
        ensure(
            direct_folios.all(|order| order == 0),
            "direct I/O with a folio",
        )?;
        for call in &disk.calls {
            ensure(
                self.begins.contains_key(call),
                "an interval with a pass that never began",
            )?;
        }
        let (mut pages, mut unlisted) = self.memory.remove(&disk.model).unwrap_or_default();
        let counted = self.totals_only(model);
        for call in &disk.calls {
            if self.graphs[&self.begins[call].graph].model == disk.model {
                let available = self.available.entry(*call).or_insert_with(|| pages.clone());
                available.extend(read.union(&direct));
                self.uncertain.entry(*call).or_default().extend(&counted);
            }
        }
        self.reread.extend(pages.intersection(&read));
        pages.extend(&read);
        ensure(evicted.is_subset(&pages), "an evicted page was not in RAM")?;
        pages.retain(|page| !evicted.contains(page));
        for (tensor, read, evicted) in &disk.tables {
            let bytes = unlisted.entry(*tensor).or_default();
            ensure(
                *read + *evicted > 0 && *evicted <= *bytes + *read,
                "an empty entry, or more bytes evicted than were in RAM",
            )?;
            *bytes = *bytes + read - evicted;
            self.check_total(model, *tensor, *bytes)?;
        }
        for (tensor, bytes) in &disk.direct_tables {
            ensure(*bytes > 0, "an empty entry")?;
            self.check_total(model, *tensor, *bytes)?;
        }
        self.memory.insert(disk.model, (pages, unlisted));
        let has_cached_reads = disk.tables.iter().any(|(_, read, _)| *read > 0);
        let has_direct_reads = !direct.is_empty() || !disk.direct_tables.is_empty();
        let has_reads = !read.is_empty() || has_cached_reads || has_direct_reads;
        ensure(
            disk.reread_bytes == 0 || has_reads,
            "pages were read again, but none was read before",
        )?;
        ensure(
            disk.reread_bytes.is_multiple_of(PAGE)
                && disk.other_bytes.is_multiple_of(MIN_READ_BYTES),
            "not a multiple of the page or block size",
        )
    }

    /// Checks that everything a pass used from the file was in RAM or was read while the pass ran,
    /// and that other schedulers read less than the main one.
    fn finish(&self) -> Result<(), String> {
        for (call, end) in &self.ends {
            let (Some(available), begin) = (self.available.get(call), self.begins[call]) else {
                continue;
            };
            let graph = self.graphs[&begin.graph];
            let model = self.models[&graph.model];
            for read in graph
                .reads
                .iter()
                .filter(|read| read.location == Location::File)
            {
                let tensor = &model.tensors[read.tensor];
                let mut needed: BTreeSet<Page> = match read.access {
                    Access::Rows => BTreeSet::new(),
                    Access::Whole => overlapping_pages(tensor, 0, tensor.size_bytes).collect(),
                    Access::Experts => {
                        let set = graph
                            .selections
                            .iter()
                            .position(|set| set.tensors.contains(&read.tensor));
                        let experts = set.map(|set| &end.experts[set].experts);
                        let slice_bytes = tensor.slice_bytes();
                        experts
                            .into_iter()
                            .flatten()
                            .map(|expert| u64::from(*expert) * slice_bytes)
                            .flat_map(|start| overlapping_pages(tensor, start, start + slice_bytes))
                            .collect()
                    }
                };
                let own_pages = match self.uncertain[call].contains(&read.tensor) {
                    true => own_pages(tensor),
                    false => 0..0,
                };
                needed.retain(|page| !available.contains(page) && !own_pages.contains(&page.1));
                ensure(
                    needed.is_empty(),
                    &format!(
                        "call {call} used pages {needed:?} of {}, which were not in RAM",
                        tensor.name
                    ),
                )?;
            }
        }
        // A scheduler whose graphs read less computes draft passes, unless the recording makes it
        // the main one later.
        let bytes = |graph: &Graph| -> u64 {
            let tensors: BTreeSet<usize> = graph.reads.iter().map(|read| read.tensor).collect();
            let sizes = tensors
                .iter()
                .map(|tensor| self.models[&graph.model].tensors[*tensor].size_bytes);
            sizes.sum()
        };
        let never_counts_later = |graph: &&Graph| {
            let later = &self.models[&graph.model].scheduler_changes;
            !later.iter().any(|(_, main)| *main == graph.scheduler)
        };
        let graphs = self.graphs.values().copied().filter(never_counts_later);
        let (draft_graphs, main): (Vec<&Graph>, Vec<&Graph>) = graphs.partition(|graph| {
            let model = self.models[&graph.model];
            model.is_draft || graph.scheduler != model.scheduler
        });
        let min_bytes = main
            .iter()
            .map(|graph| bytes(graph))
            .min()
            .unwrap_or(u64::MAX);
        ensure(
            draft_graphs.iter().all(|graph| bytes(graph) < min_bytes),
            "a draft model reads as much as the main scheduler",
        )
    }
}

/// Checks that the tensors are in ascending order, don't overlap, and are inside their files.
fn check_offsets(model: &Model) -> Result<(), String> {
    let mut end = (0, 0);
    for tensor in &model.tensors {
        ensure(end <= (tensor.file, tensor.offset_bytes), "tensors overlap")?;
        end = (tensor.file, tensor.offset_bytes + tensor.size_bytes);
        let file = usize::try_from(tensor.file).unwrap_or(usize::MAX);
        let (_, size_bytes) = model.files.get(file).ok_or("no such file")?;
        ensure(
            end.1 <= *size_bytes,
            "a tensor extends past the end of the file",
        )?;
    }
    Ok(())
}

/// The pages that are entirely inside this tensor.
fn own_pages(tensor: &Tensor) -> Range<u64> {
    tensor.offset_bytes.div_ceil(PAGE)..(tensor.offset_bytes + tensor.size_bytes) / PAGE
}

/// The pages that contain at least one byte of this range of a tensor.
fn overlapping_pages(tensor: &Tensor, start: u64, end: u64) -> impl Iterator<Item = Page> + use<> {
    let (file, first) = (tensor.file, tensor.offset_bytes);
    ((first + start) / PAGE..(first + end).div_ceil(PAGE)).map(move |page| (file, page))
}
