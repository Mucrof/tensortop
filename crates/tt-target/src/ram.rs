//! Decides when to query which pages are in RAM, and what to report.
//!
//! All pages are queried at the start and whenever a model is added. After that, page events keep
//! the state up to date. The query is repeated once a minute, and whenever events were lost.

use std::{
    collections::{BTreeMap, BTreeSet},
    mem,
    sync::mpsc::Sender,
    time::Duration,
};

use tt_model::{Model, PageSize, ReadPattern, TensorId};
use tt_probe::PageInterval;
use tt_session::{Access, CopyRange, PageRun, Reason, TableBytes};

use crate::{
    memory::Address,
    page_cache::{BlockResult, CacheChanges, PageCache},
    query::{ByteOffsets, RamQuery, RamResult},
};

/// Events and query results can disagree for a moment. If they still do after this time, an event
/// was lost.
const MISMATCH_TIMEOUT_NS: u64 = 1_000_000_000;
/// Delay before the pages for which they disagree are queried again.
const RETRY_DELAY: Duration = Duration::from_millis(50);
/// Interval between two routine queries of all pages.
const QUERY_INTERVAL_NS: u64 = 60_000_000_000;

struct TensorState {
    /// Size in the model file.
    size_bytes: u64,
    /// The engine reads the tensor by row, according to the model file or a compute graph. Which
    /// rows were read would reveal the text.
    by_row: bool,
    has_experts: bool,
    /// The tensor was in a compute graph at some point.
    in_graph: bool,
}

impl TensorState {
    /// Returns whether the tensor's pages in RAM may be listed. For an embedding table, they would
    /// show which rows were read. A tensor that no compute graph has named yet could be one, unless
    /// it contains experts.
    fn is_listed(&self) -> bool {
        (self.in_graph || self.has_experts) && !self.by_row
    }
}

/// A copy of a tensor in the engine's anonymous memory.
struct TensorCopy {
    tensor: TensorId,
    address: Address,
    bytes: u64,
    /// Found by a memory search. No compute graph has named it yet.
    from_search: bool,
    /// The parts that are in RAM. `None` until they have been queried.
    in_ram: Option<Vec<ByteOffsets>>,
}

struct ModelRam {
    tensors: Vec<TensorState>,
    copies: Vec<TensorCopy>,
    /// There are changes that haven't been reported yet.
    has_changes: bool,
    /// The last reported interval had no page events for this model, and no pass of it ran.
    last_was_empty: bool,
}

/// Everything of a model that is in RAM: file pages, copies, and total sizes for tensors whose
/// pages aren't listed.
pub type Snapshot = (Vec<PageRun>, Vec<CopyRange>, Vec<TableBytes>);

/// What is known about the traced models, in the order in which they were added.
pub struct RamTracker {
    cache: PageCache,
    models: Vec<ModelRam>,
    /// Number of models whose pages are all known, counting from the first one. A model that is
    /// added during a query isn't part of that query.
    known_models: usize,
    /// `None` during shutdown, or if queries don't work on this system.
    queries: Option<Sender<RamQuery>>,
    /// A page query is running.
    is_querying: bool,
    /// Number of models in the last page query.
    queried_models: usize,
    /// Start of the last page query.
    query_start_ns: u64,
    /// End of the last interval that was handled.
    last_interval_ns: u64,
    /// Result of the page query, until all older events have been handled.
    result: Option<Vec<BlockResult>>,
    /// When the query results and the events were first found to disagree.
    mismatch_since_ns: Option<u64>,
    /// Events were lost during the query, so it has to be repeated.
    must_repeat: bool,
    /// When the last query of all pages was completed.
    last_query_ns: Option<u64>,
    lost_events: u64,
    /// Number of the last query about copies.
    copies_query_id: u32,
    /// Start of that query. `None` if it has finished.
    copies_query_start_ns: Option<u64>,
    /// Earliest time of the next query about copies. These queries take CPU time away from the
    /// engine, so there is a pause between them.
    next_copies_query_ns: u64,
    /// How much of the engine was swapped out at the last query about copies. `None` if that query
    /// failed.
    swap_bytes: Option<u64>,
}

impl RamTracker {
    pub fn new(page: PageSize, queries: Sender<RamQuery>) -> RamTracker {
        RamTracker {
            cache: PageCache::new(page),
            models: Vec::new(),
            known_models: 0,
            queries: Some(queries),
            is_querying: false,
            queried_models: 0,
            query_start_ns: 0,
            last_interval_ns: 0,
            result: None,
            mismatch_since_ns: None,
            must_repeat: false,
            last_query_ns: None,
            lost_events: 0,
            copies_query_id: 0,
            copies_query_start_ns: None,
            next_copies_query_ns: 0,
            swap_bytes: Some(0),
        }
    }

    /// Adds a model. Nothing is reported for it until the next query of all pages has finished.
    pub fn add(&mut self, model: &Model) {
        let tensor = |tensor: &tt_model::Tensor| TensorState {
            size_bytes: tensor.range.len_bytes(),
            by_row: matches!(
                tensor.read_pattern,
                ReadPattern::ByRow { .. } | ReadPattern::ByRowAndWhole { .. }
            ),
            has_experts: tensor.expert_set.is_some(),
            in_graph: false,
        };
        self.cache.add(model);
        self.models.push(ModelRam {
            tensors: model.tensors().map(|(_, info)| tensor(info)).collect(),
            copies: Vec::new(),
            has_changes: true,
            last_was_empty: false,
        });
    }

    /// Number of traced models.
    pub fn model_count(&self) -> usize {
        self.models.len()
    }

    fn send(&self, query: RamQuery) {
        if let Some(queries) = &self.queries {
            // Sending only fails during shutdown, when the receiver is gone.
            let _ = queries.send(query);
        }
    }

    pub fn stop_queries(&mut self) {
        self.queries = None;
    }

    /// Queries all pages. `wait_for_rcu` is set if an event may just have been missed, see
    /// `RamQuery::Pages`.
    pub fn query_all_pages(&mut self, wait_for_rcu: bool, now_ns: u64) {
        if mem::replace(&mut self.is_querying, true) {
            self.must_repeat |= wait_for_rcu;
            return;
        }
        (self.queried_models, self.query_start_ns) = (self.models.len(), now_ns);
        let query = RamQuery::Pages {
            blocks: self.cache.start_query(),
            delay: Duration::ZERO,
            wait_for_rcu,
        };
        self.send(query);
    }

    /// Handles a query result. Returns the reason if queries don't work on this system.
    pub fn handle_result(&mut self, result: RamResult, now_ns: u64) -> Option<Reason> {
        match result {
            RamResult::Pages(blocks) => self.result = Some(blocks),
            RamResult::Copies { id: round, in_ram } if round == self.copies_query_id => {
                if let Some(since) = self.copies_query_start_ns.take() {
                    self.next_copies_query_ns = now_ns + 10 * now_ns.saturating_sub(since);
                }
                let Some(in_ram) = in_ram else {
                    self.swap_bytes = None;
                    return None;
                };
                let mut in_ram = in_ram.into_iter();
                for model in &mut self.models {
                    for (copy, in_ram) in model.copies.iter_mut().zip(&mut in_ram) {
                        let in_ram = Some(in_ram);
                        model.has_changes |= copy.in_ram != in_ram;
                        copy.in_ram = in_ram;
                    }
                }
            }
            RamResult::Copies { .. } => {}
            RamResult::Unknown(reason) => {
                (self.known_models, self.last_query_ns) = (0, None);
                self.queries = None;
                return Some(reason);
            }
        }
        None
    }

    /// Compares the result of the page query with the events. All intervals that began before the
    /// result must have been handled. Returns the number of pages whose state was wrong.
    pub fn compare_result(&mut self, now_ns: u64) -> u64 {
        let Some(pages) = self.result.take() else {
            return 0;
        };
        let since = *self.mismatch_since_ns.get_or_insert(now_ns);
        let compared = self
            .cache
            .compare(&pages, now_ns.saturating_sub(since) >= MISMATCH_TIMEOUT_NS);
        for model in compared.changed_models {
            self.models[model].has_changes = true;
        }
        if !compared.retry.is_empty() {
            self.query_start_ns = now_ns;
            self.send(RamQuery::Pages {
                blocks: compared.retry,
                delay: RETRY_DELAY,
                wait_for_rcu: false,
            });
            return compared.corrected_pages;
        }
        (self.is_querying, self.mismatch_since_ns) = (false, None);
        (self.known_models, self.last_query_ns) = (self.queried_models, Some(now_ns));
        if mem::take(&mut self.must_repeat) {
            self.query_all_pages(true, now_ns);
        }
        compared.corrected_pages
    }

    /// Takes the total number of lost events, and returns how many of them are new.
    pub fn new_losses(&mut self, lost_events: u64) -> u64 {
        let lost = lost_events.saturating_sub(self.lost_events);
        self.lost_events += lost;
        lost
    }

    /// Called once a second. Like [`RamTracker::new_losses`], but also starts the queries that are
    /// due.
    pub fn tick(&mut self, lost_events: u64, swap_bytes: u64, now_ns: u64) -> u64 {
        let lost = self.new_losses(lost_events);
        let is_old = |known| now_ns.saturating_sub(known) >= QUERY_INTERVAL_NS;
        if lost > 0 {
            self.query_all_pages(true, now_ns);
        } else if self.last_query_ns.is_some_and(is_old) {
            self.query_all_pages(false, now_ns);
        }
        // Copies can only leave RAM through swap, so query them again only if the swap usage has
        // changed.
        let can_query = self.copies_query_start_ns.is_none() && now_ns >= self.next_copies_query_ns;
        if self.swap_bytes != Some(swap_bytes) && can_query {
            self.swap_bytes = Some(swap_bytes);
            self.query_copies(now_ns);
        }
        lost
    }

    /// Queries which parts of the copies are in RAM.
    fn query_copies(&mut self, now_ns: u64) {
        let copies = self.models.iter().flat_map(|model| &model.copies);
        let pieces: Vec<(Address, u64)> = copies.map(|copy| (copy.address, copy.bytes)).collect();
        if pieces.is_empty() {
            return;
        }
        self.copies_query_id = self.copies_query_id.wrapping_add(1);
        self.copies_query_start_ns = Some(now_ns);
        let round = self.copies_query_id;
        self.send(RamQuery::Copies { id: round, pieces });
    }

    /// Handles the tensors that a compute graph reads. If the engine reads a copy, its address and
    /// size are included.
    pub fn handle_graph(
        &mut self,
        model: usize,
        tensors: impl Iterator<Item = (TensorId, Access, Option<(Address, u64)>)>,
        now_ns: u64,
    ) {
        let Some(model_ram) = self.models.get_mut(model) else {
            return;
        };
        let (mut named, mut copies) = (BTreeSet::new(), BTreeMap::new());
        for (id, access, copy) in tensors {
            let Some(tensor) = index(id).and_then(|index| model_ram.tensors.get_mut(index)) else {
                continue;
            };
            model_ram.has_changes |= !mem::replace(&mut tensor.in_graph, true);
            if access == Access::Rows && !mem::replace(&mut tensor.by_row, true) {
                // Its pages would reveal the text. Hide them right away, because the next report
                // may have to wait for a query about copies.
                self.cache.unlist(model, id);
                model_ram.has_changes = true;
            }
            named.insert(id.0);
            copies.extend(copy.map(|(at, bytes)| ((id.0, at), bytes.min(tensor.size_bytes))));
        }
        let before = model_ram.copies.len();
        model_ram.copies.retain_mut(|copy| {
            if copies.remove(&(copy.tensor.0, copy.address)).is_some() {
                copy.from_search = false;
                return true;
            }
            // The compute graph reads the tensor from another address, so drop the search result.
            !(copy.from_search && named.contains(&copy.tensor.0))
        });
        let has_dropped = model_ram.copies.len() < before;
        model_ram.has_changes |= has_dropped;
        let new = copies.into_iter().map(|((number, at), bytes)| TensorCopy {
            tensor: TensorId(number),
            address: at,
            bytes,
            from_search: false,
            in_ram: None,
        });
        let new: Vec<TensorCopy> = new.collect();
        if has_dropped && new.is_empty() {
            self.restart_copies_query();
        }
        self.add_copies(model, new, now_ns);
    }

    /// Adds copies that a memory search has found. No compute graph has named these tensors since
    /// the model was loaded.
    pub fn add_found_copies(
        &mut self,
        model: usize,
        copies: impl Iterator<Item = (TensorId, (Address, u64))>,
        now_ns: u64,
    ) {
        let Some(model_ram) = self.models.get(model) else {
            return;
        };
        let copies = copies.filter_map(|(tensor, (at, bytes))| {
            Some(TensorCopy {
                tensor,
                address: at,
                bytes: bytes.min(model_ram.tensors.get(index(tensor)?)?.size_bytes),
                from_search: true,
                in_ram: None,
            })
        });
        let copies = copies.collect();
        self.add_copies(model, copies, now_ns);
    }

    fn add_copies(&mut self, model: usize, copies: Vec<TensorCopy>, now_ns: u64) {
        if !copies.is_empty() {
            self.models[model].has_changes = true;
            self.models[model].copies.extend(copies);
            self.query_copies(now_ns);
        }
    }

    /// Restarts a running query after copies were removed, because its result would still include
    /// them.
    fn restart_copies_query(&mut self) {
        if let Some(since_ns) = self.copies_query_start_ns {
            self.query_copies(since_ns);
        }
    }

    /// Drops the copies of a model that was unloaded. The pages of its files can stay in the page
    /// cache.
    pub fn drop_copies(&mut self, model: usize) {
        if let Some(model) = self.models.get_mut(model) {
            model.copies.clear();
            (model.has_changes, model.last_was_empty) = (true, false);
        }
        self.restart_copies_query();
    }

    /// Forgets which tensors of a model were in compute graphs, because the session has forgotten
    /// the model as well.
    pub fn forget_graphs(&mut self, model: usize) {
        if let Some(model) = self.models.get_mut(model) {
            model
                .tensors
                .iter_mut()
                .for_each(|tensor| tensor.in_graph = false);
            model.has_changes = true;
        }
    }

    /// Forgets the pages of a model whose files were deleted or overwritten. Copies of its tensors
    /// can still be in use.
    pub fn clear_pages(&mut self, model: usize) {
        self.cache.clear(model);
        if let Some(model) = self.models.get_mut(model) {
            model.has_changes = true;
        }
    }

    /// Applies the events of an interval. Returns the changes of each model.
    pub fn apply_interval(&mut self, interval: &PageInterval) -> Vec<CacheChanges> {
        // An interval begins when the previous one ends.
        let is_new = self.last_interval_ns >= self.query_start_ns;
        self.last_interval_ns = interval.ended_ns;
        self.cache.apply(interval, is_new)
    }

    /// Marks the changed models for a complete report. Used if the interval itself isn't reported.
    pub fn mark_changed(&mut self, changes: &[CacheChanges]) {
        for (model, changes) in self.models.iter_mut().zip(changes) {
            model.has_changes |= !changes.is_empty();
        }
    }

    /// Returns whether an interval should be reported. While the engine is idle, an empty interval
    /// ends every second, and only the first one is reported. `own` is set if a pass of this model
    /// ran in the interval.
    pub fn must_report(&mut self, model: usize, changes: &CacheChanges, own: bool) -> bool {
        let is_quiet = !own && changes.is_empty();
        let was_quiet = self
            .models
            .get_mut(model)
            .map(|model| mem::replace(&mut model.last_was_empty, is_quiet));
        !(is_quiet && was_quiet == Some(true))
    }

    /// Returns everything of a model that is in RAM. Returns `None` if nothing has changed since
    /// the last report, or if a query is still missing. Intervals after this report list the same
    /// tensors as the report.
    pub fn take_snapshot(&mut self, model: usize) -> Option<Snapshot> {
        let known = self.models.get_mut(..self.known_models)?;
        let model_ram = known.get_mut(model).filter(|model| model.has_changes)?;
        // If a tensor has two copies, only bytes that are in RAM in both of them count.
        let mut found: BTreeMap<u32, Vec<ByteOffsets>> = BTreeMap::new();
        for copy in &model_ram.copies {
            let in_ram = copy.in_ram.as_ref()?;
            found
                .entry(copy.tensor.0)
                .and_modify(|other| *other = intersection(other, in_ram))
                .or_insert_with(|| in_ram.clone());
        }
        model_ram.has_changes = false;
        let tensors = &model_ram.tensors;
        let tensor = |id: TensorId| index(id).and_then(|index| tensors.get(index));
        let is_listed = |id: TensorId| tensor(id).is_some_and(TensorState::is_listed);
        self.cache.set_listed(model, is_listed);
        let (pages, tables) = self.cache.in_ram(model);
        let mut copies = Vec::new();
        for (number, in_ram) in found {
            let id = TensorId(number);
            let copied = |(start, end)| CopyRange {
                tensor: id,
                start,
                end,
            };
            if is_listed(id) {
                copies.extend(in_ram.into_iter().map(copied));
            } else {
                // The ranges that weren't swapped out would show which rows were read. Only report
                // the total, as a range that starts at 0.
                let bytes = in_ram.iter().map(|(start, end)| end - start).sum();
                copies.extend((bytes > 0).then(|| copied((0, bytes))));
            }
        }
        Some((pages, copies, tables))
    }
}

fn index(id: TensorId) -> Option<usize> {
    usize::try_from(id.0).ok()
}

/// Returns the intersection of two lists of byte ranges. Both must be in ascending order.
fn intersection(one: &[ByteOffsets], other: &[ByteOffsets]) -> Vec<ByteOffsets> {
    let (mut one, mut other) = (one.iter().peekable(), other.iter().peekable());
    let mut both = Vec::new();
    while let (Some(a), Some(b)) = (one.peek(), other.peek()) {
        let (start, end) = (a.0.max(b.0), a.1.min(b.1));
        if start < end {
            both.push((start, end));
        }
        if a.1 < b.1 {
            one.next();
        } else {
            other.next();
        }
    }
    both
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "panicking is fine in tests")]
mod tests {
    use std::sync::mpsc::{Receiver, TryRecvError, channel};

    use tt_probe::{FileEvents, PageWord};

    use super::*;
    use crate::page_cache::{
        QueriedPages,
        tests::{MATRIX, PAGE, SCORES, TABLE, model},
    };

    const SECOND: u64 = 1_000_000_000;

    /// Has one model of 200 pages.
    fn ram() -> (RamTracker, Receiver<RamQuery>) {
        let (queries, query_receiver) = channel();
        let mut ram = RamTracker::new(PageSize::new(PAGE).unwrap(), queries);
        ram.add(&model());
        (ram, query_receiver)
    }

    /// Query result for the only block: which of the first 64 pages are in the page cache, and
    /// which of those have been read.
    fn first_pages(present: u64, uptodate: u64) -> RamResult {
        let mut pages = [QueriedPages::default(); 64];
        pages[0] = QueriedPages {
            resident: uptodate,
            present,
            uptodate,
            folio_starts: present,
        };
        RamResult::Pages(vec![((0, 0), pages)])
    }

    fn about_pages(delay: Duration, wait_for_rcu: bool) -> RamQuery {
        RamQuery::Pages {
            blocks: vec![(0, 0)],
            delay,
            wait_for_rcu,
        }
    }

    /// The state after the first query, with the first eight pages in RAM.
    fn after_first_query(now_ns: u64) -> (RamTracker, Receiver<RamQuery>) {
        let (mut ram, query_receiver) = ram();
        ram.query_all_pages(true, 0);
        query_receiver.recv().unwrap();
        ram.handle_result(first_pages(0xff, 0xff), now_ns);
        assert_eq!(
            ram.take_snapshot(0),
            None,
            "older events may still be missing"
        );
        assert_eq!(ram.compare_result(now_ns), 0);
        (ram, query_receiver)
    }

    fn pages(snapshot: &Snapshot) -> Vec<(u64, u64)> {
        let pages = snapshot
            .0
            .iter()
            .map(|run| (run.pages.start, run.pages.end));
        pages.collect()
    }

    /// The result has one entry for each copy that existed when the query was sent, so it can't be
    /// used once copies have been removed.
    #[test]
    fn outdated_copies_result_is_ignored_after_an_unload() {
        let (mut ram, query_receiver) = after_first_query(0);
        ram.add(&model());
        for (index, at) in [(0, 1 << 32), (1, 2 << 32)] {
            let copy = Some((Address(at), PAGE));
            ram.handle_graph(index, one_tensor(MATRIX, Access::Whole, copy), 0);
        }
        ram.drop_copies(0);
        let pieces = vec![(Address(2 << 32), PAGE)];
        let last = query_receiver.try_iter().last();
        assert_eq!(last, Some(RamQuery::Copies { id: 3, pieces }));
        let in_ram = Some(vec![vec![(0, 100)], Vec::new()]);
        ram.handle_result(RamResult::Copies { id: 2, in_ram }, 0);
        assert_eq!(ram.models[1].copies[0].in_ram, None);
    }

    #[test]
    fn ram_is_reported_once_pages_and_copies_are_known() {
        let (mut ram, query_receiver) = after_first_query(0);
        // No tensor has been in a compute graph yet, so only page 0 is listed, which the first
        // tensor shares with the header.
        let snapshot = ram.take_snapshot(0).unwrap();
        assert_eq!(pages(&snapshot), [(0, 1)]);
        assert_eq!((snapshot.1.len(), snapshot.2[0].bytes), (0, 7 * PAGE));
        assert_eq!(ram.take_snapshot(0), None, "no changes");

        // A graph reads a tensor from the file. Seeing the same graph again changes nothing.
        let matrix = || one_tensor(MATRIX, Access::Whole, None);
        ram.handle_graph(0, matrix(), 0);
        assert!(ram.take_snapshot(0).is_some());
        ram.handle_graph(0, matrix(), 0);
        assert_eq!(ram.take_snapshot(0), None);

        // Two copies of the output matrix and one of the embedding table. Their sizes are limited
        // to those in the file.
        let bytes = 70 * PAGE;
        let copies = [(SCORES, Access::Whole, 1), (SCORES, Access::Whole, 2)];
        let copies = copies.into_iter().chain([(TABLE, Access::Rows, 3)]);
        let copies =
            copies.map(|(id, access, at)| (id, access, Some((Address(at << 32), 2 * bytes))));
        ram.handle_graph(0, copies, 0);
        let size = bytes - PAGE / 2;
        let pieces = [(3, bytes), (1, size), (2, size)];
        let pieces = pieces
            .map(|(at, bytes)| (Address(at << 32), bytes))
            .to_vec();
        assert_eq!(
            query_receiver.try_recv(),
            Ok(RamQuery::Copies { id: 1, pieces })
        );
        assert_eq!(
            ram.take_snapshot(0),
            None,
            "the copies haven't been queried yet"
        );
        let result = |round| RamResult::Copies {
            id: round,
            in_ram: Some(vec![
                vec![(8, 16), (32, 40)],
                vec![(0, 100), (200, 300)],
                vec![(50, 250)],
            ]),
        };
        ram.handle_result(result(0), 0);
        assert_eq!(ram.take_snapshot(0), None, "result of an older query");
        ram.handle_result(result(1), 0);
        let snapshot = ram.take_snapshot(0).unwrap();
        let copied = snapshot.1.iter().map(|c| (c.tensor, c.start, c.end));
        // For the embedding table, only the total is reported.
        let expected = [(TABLE, 0, 16), (SCORES, 50, 100), (SCORES, 200, 250)];
        assert_eq!(copied.collect::<Vec<_>>(), expected);

        // The engine unloads the model, which frees the copies.
        ram.drop_copies(0);
        let snapshot = ram.take_snapshot(0).unwrap();
        assert_eq!((pages(&snapshot), snapshot.1), (vec![(0, 1)], vec![]));
    }

    /// Query result with only this page in RAM.
    fn only_page(page: u32) -> RamResult {
        let mut pages = [QueriedPages::default(); 64];
        let bit = 1 << (page % 64);
        pages[usize::try_from(page / 64).unwrap()] = QueriedPages {
            resident: bit,
            present: bit,
            uptodate: bit,
            folio_starts: bit,
        };
        RamResult::Pages(vec![((0, 0), pages)])
    }

    /// The listed pages, and the number of bytes for tensors that aren't listed.
    fn listed(ram: &mut RamTracker) -> (Vec<(u64, u64)>, u64) {
        let snapshot = ram.take_snapshot(0).unwrap();
        (
            pages(&snapshot),
            snapshot.2.iter().map(|table| table.bytes).sum(),
        )
    }

    #[test]
    fn tensor_usage_is_kept_until_the_model_is_forgotten() {
        let (mut ram, query_receiver) = ram();
        ram.query_all_pages(true, 0);
        query_receiver.recv().unwrap();
        ram.handle_result(only_page(80), 0);
        ram.compare_result(0);
        assert_eq!(listed(&mut ram), (vec![], PAGE), "may be read by row");
        ram.handle_graph(0, one_tensor(MATRIX, Access::Whole, None), 0);
        assert_eq!(listed(&mut ram), (vec![(80, 81)], 0));
        ram.drop_copies(0);
        assert_eq!(listed(&mut ram), (vec![(80, 81)], 0), "after an unload");
        ram.forget_graphs(0);
        assert_eq!(listed(&mut ram), (vec![], PAGE));
    }

    #[test]
    fn expert_tensors_are_listed_before_any_graph() {
        let mut table = model().table().clone();
        table.entries[1].name = "blk.0.ffn_up_exps.weight".to_owned();
        table.entries[1].shape = vec![64, 240, 4];
        let (queries, query_receiver) = channel();
        let mut ram = RamTracker::new(PageSize::new(PAGE).unwrap(), queries);
        ram.add(&Model::new(table).unwrap());
        ram.query_all_pages(true, 0);
        query_receiver.recv().unwrap();
        ram.handle_result(only_page(80), 0);
        ram.compare_result(0);
        assert_eq!(listed(&mut ram), (vec![(80, 81)], 0));
    }

    #[test]
    fn copies_from_a_search_are_replaced_by_the_compute_graph() {
        let (mut ram, query_receiver) = after_first_query(0);
        let at = |number: u64| (Address(number << 32), PAGE);
        let round = |number| match query_receiver.try_iter().last() {
            Some(RamQuery::Copies { id: round, pieces }) => {
                assert_eq!(round, number);
                pieces
            }
            other => panic!("expected a query about copies, got {other:?}"),
        };
        let answer = |ram: &mut RamTracker, round, in_ram: &[ByteOffsets]| {
            let in_ram = Some(in_ram.iter().map(|bytes| vec![*bytes]).collect());
            ram.handle_result(RamResult::Copies { id: round, in_ram }, 0);
        };
        let copies = |ram: &mut RamTracker| {
            let copies = ram.take_snapshot(0).unwrap().1.into_iter();
            copies
                .map(|c| (c.tensor, c.start, c.end))
                .collect::<Vec<_>>()
        };

        ram.add_found_copies(0, [(MATRIX, at(1)), (SCORES, at(2))].into_iter(), 0);
        assert_eq!(round(1), [at(1), at(2)]);
        assert_eq!(
            ram.take_snapshot(0),
            None,
            "the copies haven't been queried yet"
        );
        answer(&mut ram, 1, &[(100, 200), (300, 500)]);
        // These may be embedding tables, so only the total is reported.
        assert_eq!(copies(&mut ram), [(MATRIX, 0, 100), (SCORES, 0, 200)]);

        // The graph confirms the address, so no new query is needed.
        ram.handle_graph(0, one_tensor(MATRIX, Access::Whole, Some(at(1))), 0);
        assert_eq!(copies(&mut ram), [(MATRIX, 100, 200), (SCORES, 0, 200)]);
        // Another graph reads the tensor from a second address. Both copies count.
        ram.handle_graph(0, one_tensor(MATRIX, Access::Whole, Some(at(3))), 0);
        assert_eq!(round(2), [at(1), at(2), at(3)]);
        // Before the result arrives, a graph reads this tensor from the file instead.
        ram.handle_graph(0, one_tensor(SCORES, Access::Whole, None), 0);
        assert_eq!(round(3), [at(1), at(3)]);
        answer(&mut ram, 2, &[(0, 1), (0, 2), (0, 3)]);
        assert_eq!(
            ram.take_snapshot(0),
            None,
            "outdated result with three copies"
        );
        answer(&mut ram, 3, &[(100, 200), (150, 250)]);
        assert_eq!(copies(&mut ram), [(MATRIX, 150, 200)]);

        // A copy that the graph reads elsewhere replaces the one from the search.
        ram.drop_copies(0);
        ram.add_found_copies(0, [(SCORES, at(4))].into_iter(), 0);
        ram.handle_graph(0, one_tensor(SCORES, Access::Whole, Some(at(5))), 0);
        assert_eq!(round(5), [at(5)]);

        // A graph that reads the tensor from the file removes its copy from the report, even if
        // the tensor was already in a graph before the model was reloaded.
        ram.drop_copies(0);
        ram.add_found_copies(0, [(MATRIX, at(6)), (SCORES, at(7))].into_iter(), 0);
        assert_eq!(round(6), [at(6), at(7)]);
        answer(&mut ram, 6, &[(0, 100), (0, 200)]);
        assert_eq!(copies(&mut ram), [(MATRIX, 0, 100), (SCORES, 0, 200)]);
        ram.handle_graph(0, one_tensor(SCORES, Access::Whole, None), 0);
        assert_eq!(copies(&mut ram), [(MATRIX, 0, 100)]);
    }

    fn one_tensor(
        id: TensorId,
        access: Access,
        copy: Option<(Address, u64)>,
    ) -> impl Iterator<Item = (TensorId, Access, Option<(Address, u64)>)> {
        [(id, access, copy)].into_iter()
    }

    /// During the interval in which the query starts, a page is read and evicted again, but the
    /// eviction event is lost.
    #[test]
    fn event_older_than_the_query_does_not_override_its_result() {
        let (mut ram, query_receiver) = after_first_query(SECOND);
        ram.take_snapshot(0);
        assert_eq!(ram.tick(1, 0, 2 * SECOND), 1);
        query_receiver.recv().unwrap();
        ram.handle_result(first_pages(0xff, 0xff), 3 * SECOND);
        let word = PageWord {
            index: 0,
            read: 1 << 9,
            evicted: 0,
            folio_starts: 1 << 9,
        };
        ram.apply_interval(&PageInterval {
            files: vec![FileEvents {
                words: vec![word],
                ..FileEvents::default()
            }],
            ended_ns: 3 * SECOND,
            ..PageInterval::default()
        });
        // The events and the result disagree, so the page is queried again until the result is
        // accepted.
        assert_eq!(ram.compare_result(3 * SECOND), 0);
        assert_eq!(
            query_receiver.try_recv(),
            Ok(about_pages(RETRY_DELAY, false))
        );
        ram.handle_result(first_pages(0xff, 0xff), 5 * SECOND);
        assert_eq!(ram.compare_result(5 * SECOND), 1);
        ram.models[0].has_changes = true;
        assert_eq!(ram.take_snapshot(0).unwrap().2[0].bytes, 7 * PAGE);
    }

    #[test]
    fn page_that_is_still_being_read_is_queried_again() {
        let (mut ram, query_receiver) = ram();
        ram.query_all_pages(true, 0);
        assert_eq!(
            query_receiver.try_recv(),
            Ok(about_pages(Duration::ZERO, true))
        );
        // Its data doesn't arrive for a whole second.
        for now_ns in [0, SECOND / 2] {
            ram.handle_result(first_pages(1, 0), now_ns);
            ram.compare_result(now_ns);
            assert_eq!(
                query_receiver.try_recv(),
                Ok(about_pages(RETRY_DELAY, false))
            );
            assert_eq!(ram.take_snapshot(0), None);
        }
        ram.handle_result(first_pages(1, 0), SECOND);
        ram.compare_result(SECOND);
        assert!(query_receiver.try_recv().is_err());
        assert_eq!(pages(&ram.take_snapshot(0).unwrap()), [(0, 1)]);
    }

    #[test]
    fn all_pages_are_queried_every_minute_and_after_lost_events() {
        let (mut ram, query_receiver) = after_first_query(SECOND);
        assert_eq!(ram.tick(0, 0, 60 * SECOND), 0);
        assert!(query_receiver.try_recv().is_err());
        assert_eq!(ram.tick(0, 0, 61 * SECOND), 0);
        assert_eq!(
            query_receiver.try_recv(),
            Ok(about_pages(Duration::ZERO, false))
        );

        // Two events are lost during that query, so it is repeated.
        assert_eq!(ram.tick(2, 0, 62 * SECOND), 2);
        assert_eq!(ram.tick(2, 0, 63 * SECOND), 0);
        assert!(query_receiver.try_recv().is_err());
        ram.handle_result(first_pages(0xff, 0xff), 63 * SECOND);
        ram.compare_result(63 * SECOND);
        assert_eq!(
            query_receiver.try_recv(),
            Ok(about_pages(Duration::ZERO, true))
        );

        // A page was evicted, and its event was among the lost ones.
        for now in [64, 65] {
            ram.handle_result(first_pages(0xfe, 0xfe), now * SECOND);
            assert_eq!(ram.compare_result(now * SECOND), now - 64);
        }
        assert_eq!(pages(&ram.take_snapshot(0).unwrap()), []);
    }

    #[test]
    fn model_added_during_a_query_waits_for_the_next_one() {
        let (mut ram, query_receiver) = ram();
        ram.query_all_pages(true, 0);
        query_receiver.recv().unwrap();
        ram.add(&model());
        ram.query_all_pages(true, 1);
        assert!(
            query_receiver.try_recv().is_err(),
            "only one query at a time"
        );

        // A page of the second model is read in the meantime. That isn't enough to report the
        // model.
        let page = |bit: u32| FileEvents {
            words: vec![PageWord {
                index: 0,
                read: 1 << bit,
                evicted: 0,
                folio_starts: 1 << bit,
            }],
            ..FileEvents::default()
        };
        ram.apply_interval(&PageInterval {
            files: vec![page(8), page(9)],
            ended_ns: 2,
            ..PageInterval::default()
        });
        ram.handle_result(first_pages(0xff, 0xff), 3);
        ram.compare_result(3);
        // The page that was just read, and seven others that are entirely inside the embedding
        // table.
        assert_eq!(ram.take_snapshot(0).unwrap().2[0].bytes, 8 * PAGE);
        assert_eq!(ram.take_snapshot(1), None);

        // The next query covers both models.
        let Ok(RamQuery::Pages {
            blocks,
            wait_for_rcu,
            ..
        }) = query_receiver.try_recv()
        else {
            panic!("expected a query about both models");
        };
        assert_eq!((blocks, wait_for_rcu), (vec![(0, 0), (1, 0)], true));
        let block = |file: usize, pages: u64| match first_pages(pages, pages) {
            RamResult::Pages(blocks) => ((file, 0), blocks[0].1),
            _ => unreachable!(),
        };
        let both = vec![block(0, 0x1ff), block(1, 0x20f)];
        ram.handle_result(RamResult::Pages(both), 4);
        assert_eq!(
            ram.take_snapshot(1),
            None,
            "older events may still be missing"
        );
        ram.compare_result(4);
        assert_eq!(ram.take_snapshot(1).unwrap().2[0].bytes, 4 * PAGE);
        assert_eq!(ram.take_snapshot(0), None, "no changes");
    }

    #[test]
    fn copies_are_queried_again_when_swap_usage_changes() {
        let (mut ram, query_receiver) = after_first_query(0);
        ram.tick(0, 1, SECOND);
        assert!(query_receiver.try_recv().is_err(), "there are no copies");
        let copy = Some((Address(PAGE), PAGE));
        ram.handle_graph(0, one_tensor(SCORES, Access::Whole, copy), SECOND);
        // The first query takes a second, so the next one has to wait for ten.
        let result = |round| RamResult::Copies {
            id: round,
            in_ram: Some(vec![vec![]]),
        };
        assert!(is_copies(query_receiver.try_recv()));
        ram.tick(0, 2, 2 * SECOND);
        ram.handle_result(result(1), 2 * SECOND);
        ram.tick(0, 2, 11 * SECOND);
        assert!(query_receiver.try_recv().is_err());
        ram.tick(0, 2, 12 * SECOND);
        assert!(is_copies(query_receiver.try_recv()));
        ram.handle_result(result(2), 12 * SECOND);
        ram.tick(0, 2, 40 * SECOND);
        assert!(
            query_receiver.try_recv().is_err(),
            "swap usage hasn't changed"
        );
    }

    fn is_copies(query: Result<RamQuery, TryRecvError>) -> bool {
        matches!(query, Ok(RamQuery::Copies { .. }))
    }

    #[test]
    fn failed_copies_query_is_retried() {
        let (mut ram, query_receiver) = after_first_query(0);
        let copy = Some((Address(PAGE), PAGE));
        ram.handle_graph(0, one_tensor(SCORES, Access::Whole, copy), 0);
        for round in 1..4 {
            assert!(is_copies(query_receiver.try_recv()));
            let in_ram = (round == 3).then(|| vec![vec![(0, PAGE)]]);
            ram.handle_result(RamResult::Copies { id: round, in_ram }, 0);
            assert_eq!(ram.take_snapshot(0).is_some(), round == 3);
            ram.tick(0, 0, u64::from(round) * SECOND);
        }
        assert!(query_receiver.try_recv().is_err());
    }

    #[test]
    fn queries_stop_if_the_kernel_does_not_support_them() {
        // All pages are known, and there are unreported changes.
        let (mut ram, query_receiver) = after_first_query(0);
        ram.query_all_pages(true, 0);
        query_receiver.recv().unwrap();
        let reason = Reason::KernelLacks("table".to_owned());
        assert_eq!(
            ram.handle_result(RamResult::Unknown(reason.clone()), 0),
            Some(reason)
        );
        assert_eq!(ram.tick(1, 1, 100 * SECOND), 1);
        assert!(query_receiver.try_recv().is_err());
        assert_eq!(ram.take_snapshot(0), None);
    }

    #[test]
    fn empty_interval_is_reported_once() {
        let (mut ram, _questions) = ram();
        let nothing = CacheChanges::default();
        let is_reported = [true, false, false].map(|own| ram.must_report(0, &nothing, own));
        assert_eq!(is_reported, [true, true, false]);
        let changes = &ram.apply_interval(&PageInterval {
            files: vec![FileEvents {
                words: vec![PageWord {
                    index: 0,
                    read: 1,
                    evicted: 0,
                    folio_starts: 1,
                }],
                ..FileEvents::default()
            }],
            ..PageInterval::default()
        })[0];
        let is_reported =
            [changes, &nothing, &nothing].map(|changes| ram.must_report(0, changes, false));
        assert_eq!(is_reported, [true, true, false]);
    }

    #[test]
    fn in_both_returns_the_intersection() {
        let table = [
            (vec![], vec![(0, 9)], vec![]),
            (vec![(0, 9)], vec![(0, 9)], vec![(0, 9)]),
            (vec![(0, 2), (4, 6)], vec![(2, 4), (6, 9)], vec![]),
            (
                vec![(0, 5), (6, 9)],
                vec![(1, 2), (3, 7)],
                vec![(1, 2), (3, 5), (6, 7)],
            ),
        ];
        for (one, other, both) in table {
            assert_eq!(intersection(&one, &other), both);
            assert_eq!(intersection(&other, &one), both);
        }
    }
}
