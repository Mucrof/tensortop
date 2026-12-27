//! Which pages of a model's files are in RAM, now and as of earlier lines.
//!
//! Page numbers count through all files. The pages are divided into blocks, and each block has its
//! own change log. The log is split into parts that each start with the complete state of the
//! block, so a query only has to look at a single part.

use std::collections::{BTreeMap, VecDeque};

use crate::history::Line;
use crate::numbers::index;

/// A run of consecutive pages, excluding `end`, that are cached in folios of the same size.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct FolioRun {
    pub first: u32,
    pub end: u32,
    /// Folio order: a folio has `2^unit` pages.
    pub folio_order: u8,
}

/// Sorts the runs and removes overlaps. If two runs contain the same page, the later one wins.
pub(crate) fn merge_runs(mut runs: Vec<FolioRun>) -> Vec<FolioRun> {
    runs.retain(|run| run.first < run.end);
    if runs.windows(2).all(|two| two[0].end <= two[1].first) {
        return runs;
    }
    let mut run_ends: BTreeMap<u32, (u32, u8)> = BTreeMap::new();
    for run in runs {
        // Existing runs only keep the pages before and after the new one.
        if let Some((first, (end, order))) = run_ends.range(..run.first).next_back().map(cloned)
            && end > run.first
        {
            run_ends.insert(first, (run.first, order));
            if end > run.end {
                run_ends.insert(run.end, (end, order));
            }
        }
        while let Some((first, (end, order))) =
            run_ends.range(run.first..run.end).next().map(cloned)
        {
            run_ends.remove(&first);
            if end > run.end {
                run_ends.insert(run.end, (end, order));
            }
        }
        run_ends.insert(run.first, (run.end, run.folio_order));
    }
    let run = |(first, (end, order))| FolioRun {
        first,
        end,
        folio_order: order,
    };
    run_ends.into_iter().map(run).collect()
}

fn cloned<K: Copy, V: Copy>((key, value): (&K, &V)) -> (K, V) {
    (*key, *value)
}

/// State of a page.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub(crate) struct PageState {
    pub in_ram: bool,
    /// Folio order, as last seen.
    pub folio_order: u8,
}

/// Pages of a block, relative to its start, that have the same state from a line on.
#[derive(Clone, Copy, Debug)]
struct StateChange {
    line: Line,
    first: u16,
    last: u16,
    state: PageState,
    /// Number of pages of the whole block that are in RAM after this change. With this, a query for
    /// a large tensor doesn't have to add them up.
    block_in_ram: u16,
}

/// A section of a block's change log. The first changes describe the whole block.
#[derive(Default, Debug)]
struct LogPart {
    /// Line of its first change.
    line: Line,
    changes: Vec<StateChange>,
    /// Number of changes that fit before a new part is started.
    capacity: usize,
}

/// The change log of a block. Almost all queries and changes only need the newest part, so it's
/// stored inline to avoid a pointer lookup. It's empty until something is reported about the block.
#[derive(Default, Debug)]
struct Block {
    newest: LogPart,
    /// Oldest first.
    older: VecDeque<LogPart>,
}

/// Minimum block size and maximum number of blocks. Smaller blocks have fewer changes each, but a
/// large model would need too many of them.
const MIN_BLOCK_PAGES: u32 = 512;
const MAX_BLOCKS: u32 = 65_536;
/// Limits for the changes in a part. With fewer of them, the complete state of a block would be
/// stored too often. With more, queries would be slow.
const MIN_PART_CHANGES: usize = 16;
const MAX_PART_CHANGES: usize = 1_024;

#[derive(Debug)]
pub(crate) struct RamHistory {
    /// A page has `2^page_shift` bytes.
    page_shift: u32,
    /// A block has `2^shift` pages.
    shift: u32,
    blocks: Vec<Block>,
    bytes: usize,
}

impl RamHistory {
    /// Supports up to 2^31 pages. A block then has at most 2^15 of them, so offsets fit into `u16`.
    pub(crate) fn new(pages: u32, page_bytes: u64) -> RamHistory {
        let block = pages.div_ceil(MAX_BLOCKS).next_power_of_two();
        let block = block.max(MIN_BLOCK_PAGES);
        let shift = block.trailing_zeros();
        let blocks = pages.div_ceil(block);
        RamHistory {
            page_shift: page_bytes.trailing_zeros(),
            shift,
            blocks: (0..blocks).map(|_| Block::default()).collect(),
            bytes: 0,
        }
    }

    /// Memory used by the changes.
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }

    /// Calls `visit` with the state of these pages as of a line, run by run in ascending order.
    pub(crate) fn for_each_run(
        &self,
        line: Line,
        first: u32,
        end: u32,
        mut visit: impl FnMut(FolioRun, bool),
    ) {
        let mut from = first;
        while from < end {
            let block = from >> self.shift;
            let start = block << self.shift;
            let last = (end - 1).min(start | self.last_offset());
            let mut visit = |first: u16, last: u16, state: PageState| {
                let run = FolioRun {
                    first: start + u32::from(first),
                    end: start + u32::from(last) + 1,
                    folio_order: state.folio_order,
                };
                visit(run, state.in_ram);
            };
            visit_states(
                self.changes(block, line),
                offset(from - start),
                offset(last - start),
                &mut visit,
            );
            match last.checked_add(1) {
                Some(next) => from = next,
                None => return,
            }
        }
    }

    /// Returns how many of the bytes from `start` to `end` are in RAM as of a line. Offsets count
    /// through all files.
    pub(crate) fn bytes_in_ram(&self, line: Line, start: u64, end: u64) -> u64 {
        let block_shift = self.page_shift + self.shift;
        let (mut bytes, mut from) = (0, start);
        while from < end {
            let index = from >> block_shift;
            let (first, next) = (index << block_shift, (index + 1) << block_shift);
            let to = end.min(next);
            let changes = u32::try_from(index).map_or(&[][..], |index| self.changes(index, line));
            if from == first && to == next {
                let pages = changes.last().map_or(0, |change| change.block_in_ram);
                bytes += u64::from(pages) << self.page_shift;
            } else {
                let page = |byte: u64| {
                    u16::try_from((byte - first) >> self.page_shift).unwrap_or(u16::MAX)
                };
                let start_of = |page: u64| first + (page << self.page_shift);
                visit_states(
                    changes,
                    page(from),
                    page(to - 1),
                    &mut |one, last, state| {
                        if state.in_ram {
                            let end = start_of(u64::from(last) + 1).min(to);
                            bytes += end - start_of(u64::from(one)).max(from);
                        }
                    },
                );
            }
            from = to;
        }
        bytes
    }

    fn changes(&self, block: u32, line: Line) -> &[StateChange] {
        self.blocks
            .get(index(block))
            .map_or(&[], |block| block.changes(line))
    }

    /// Records pages that were read or evicted. Calls `on_replaced` for each block in which a new
    /// part replaced an older one.
    pub(crate) fn change(
        &mut self,
        line: Line,
        runs: &[FolioRun],
        in_ram: bool,
        mut on_replaced: impl FnMut(u32),
    ) {
        for run in runs {
            let state = PageState {
                in_ram,
                folio_order: run.folio_order,
            };
            let mut from = run.first;
            while from < run.end {
                let block = from >> self.shift;
                let start = block << self.shift;
                let last = (run.end - 1).min(start | self.last_offset());
                let change = StateChange {
                    line,
                    first: offset(from - start),
                    last: offset(last - start),
                    state,
                    block_in_ram: 0,
                };
                if self.add(block, change) {
                    on_replaced(block);
                }
                match last.checked_add(1) {
                    Some(next) => from = next,
                    None => return,
                }
            }
        }
    }

    /// Records a snapshot of all pages that are in RAM. All other pages are marked as not in RAM,
    /// but keep their last known folio size.
    pub(crate) fn add_snapshot(
        &mut self,
        line: Line,
        in_ram: &[FolioRun],
        mut on_replaced: impl FnMut(u32),
    ) {
        let mut rest = in_ram;
        for block in (0..).take(self.blocks.len()) {
            let start = block << self.shift;
            let last = start | self.last_offset();
            let of_block = rest.partition_point(|run| run.first <= last);
            let listed_runs = &rest[..of_block];
            // The last run may continue in the next block.
            let done = rest.partition_point(|run| run.end - 1 <= last);
            rest = &rest[done..];
            let old = self.state(block);
            if old.is_empty() && listed_runs.is_empty() {
                continue;
            }
            let mut new: Vec<StateChange> = Vec::new();
            for change in &old {
                let order = change.state.folio_order;
                new.push(StateChange {
                    line,
                    state: PageState {
                        in_ram: false,
                        folio_order: order,
                    },
                    ..*change
                });
            }
            for run in listed_runs {
                new.push(StateChange {
                    line,
                    first: offset(run.first.max(start) - start),
                    last: offset((run.end - 1).min(last) - start),
                    state: PageState {
                        in_ram: true,
                        folio_order: run.folio_order,
                    },
                    block_in_ram: 0,
                });
            }
            let new = merge_changes(&new, line, offset(self.last_offset()));
            let is_same = |(old, new): (&StateChange, &StateChange)| {
                (old.first, old.last, old.state) == (new.first, new.last, new.state)
            };
            if old.len() == new.len() && old.iter().zip(&new).all(is_same) {
                continue;
            }
            if self.begin_part(block, new) {
                on_replaced(block);
            }
        }
    }

    /// Drops the oldest part of a block.
    pub(crate) fn drop_oldest_part(&mut self, block: u32) {
        let block = self.blocks.get_mut(index(block));
        if let Some(part) = block.and_then(|block| block.older.pop_front()) {
            self.bytes = self.bytes.saturating_sub(part.bytes());
        }
    }

    /// Offset of the last page in a block.
    fn last_offset(&self) -> u32 {
        (1 << self.shift) - 1
    }

    /// Returns the current runs of a block in ascending order. Empty if nothing was ever reported.
    fn state(&self, block: u32) -> Vec<StateChange> {
        let newest = &self.blocks[index(block)].newest;
        if newest.changes.is_empty() {
            return Vec::new();
        }
        merge_changes(&newest.changes, Line::MAX, offset(self.last_offset()))
    }

    /// Adds a change to a block. Returns whether this replaced an older part with a new one.
    fn add(&mut self, block: u32, mut change: StateChange) -> bool {
        let last = offset(self.last_offset());
        let Some(Block { newest: part, .. }) = self.blocks.get_mut(index(block)) else {
            return false;
        };
        if part.changes.len() < part.capacity {
            if part.changes.len() == part.changes.capacity() {
                let more = part.changes.len().max(4);
                let before = part.bytes();
                part.changes
                    .reserve_exact(more.min(part.capacity - part.changes.len()));
                self.bytes += part.bytes() - before;
            }
            let before = part.changes.last().map_or(0, |last| last.block_in_ram);
            let in_ram = count_in_ram(&part.changes, change.first, change.last);
            let now = count_in_ram(&[change], change.first, change.last);
            change.block_in_ram = before - in_ram + now;
            part.changes.push(change);
            return false;
        }
        // Start the new part with the state after this change.
        let mut changes = part.changes.clone();
        changes.push(change);
        let state = merge_changes(&changes, change.line, last);
        self.begin_part(block, state)
    }

    /// Starts a new part with the given state. Returns whether it replaced an older one.
    fn begin_part(&mut self, block: u32, mut state: Vec<StateChange>) -> bool {
        // `visit_states` starts with the last change. In reverse order, each run continues where
        // the previous one ended.
        state.reverse();
        state.shrink_to_fit();
        let in_ram = count_in_ram(&state, 0, offset(self.last_offset()));
        for change in &mut state {
            change.block_in_ram = in_ram;
        }
        let part = LogPart {
            line: state.first().map_or(0, |change| change.line),
            capacity: state.len() + state.len().clamp(MIN_PART_CHANGES, MAX_PART_CHANGES),
            changes: state,
        };
        self.bytes += part.bytes();
        let block = &mut self.blocks[index(block)];
        let before = std::mem::replace(&mut block.newest, part);
        let is_first = before.changes.is_empty();
        if !is_first {
            block.older.push_back(before);
        }
        !is_first
    }

    /// Same as `bytes`, but recomputed from scratch.
    #[cfg(test)]
    pub(crate) fn recount(&self) -> usize {
        let of_block = |block: &Block| {
            let older: usize = block.older.iter().map(LogPart::bytes).sum();
            older + block.newest.bytes()
        };
        self.blocks.iter().map(of_block).sum()
    }
}

impl LogPart {
    fn bytes(&self) -> usize {
        match self.changes.capacity() {
            0 => 0,
            changes => size_of::<LogPart>() + changes * size_of::<StateChange>(),
        }
    }
}

impl Block {
    /// Returns the changes that apply as of a line.
    fn changes(&self, line: Line) -> &[StateChange] {
        let mut part = &self.newest;
        if part.line > line {
            let next_index = self.older.partition_point(|part| part.line <= line);
            match next_index
                .checked_sub(1)
                .and_then(|index| self.older.get(index))
            {
                Some(older) => part = older,
                None => return &[],
            }
        }
        let index = match part.changes.last() {
            Some(newest) if newest.line > line => {
                part.changes.partition_point(|change| change.line <= line)
            }
            _ => part.changes.len(),
        };
        &part.changes[..index]
    }
}

/// Calls `visit` with the state of these pages in ascending order. Later changes override earlier
/// ones.
fn visit_states(
    mut changes: &[StateChange],
    mut first: u16,
    last: u16,
    visit: &mut impl FnMut(u16, u16, PageState),
) {
    while let Some((change, before)) = changes.split_last() {
        changes = before;
        if change.last < first || last < change.first {
            continue;
        }
        if first < change.first {
            // The number of changes in a part limits the recursion depth.
            visit_states(before, first, change.first - 1, visit);
        }
        visit(first.max(change.first), last.min(change.last), change.state);
        if last <= change.last {
            return;
        }
        first = change.last + 1;
    }
    visit(first, last, PageState::default());
}

/// Combines all of these changes into as few runs as possible, in ascending order.
fn merge_changes(changes: &[StateChange], line: Line, last: u16) -> Vec<StateChange> {
    let mut runs: Vec<StateChange> = Vec::new();
    visit_states(
        changes,
        0,
        last,
        &mut |first, last, state| match runs.last_mut() {
            Some(before) if before.state == state => before.last = last,
            _ => runs.push(StateChange {
                line,
                first,
                last,
                state,
                block_in_ram: 0,
            }),
        },
    );
    runs
}

/// Returns how many of these pages are in RAM after all of the changes.
fn count_in_ram(changes: &[StateChange], first: u16, last: u16) -> u16 {
    let mut pages = 0;
    visit_states(changes, first, last, &mut |first, last, state| {
        if state.in_ram {
            pages += last - first + 1;
        }
    });
    pages
}

fn offset(page: u32) -> u16 {
    u16::try_from(page).unwrap_or(u16::MAX)
}

/// Sorted runs of pages (excluding their end), used to look up how many bytes of a tensor they
/// contain. Tensors are usually looked up in file order, so each search starts where the previous
/// one ended.
pub(crate) struct RangeLookup<'a> {
    runs: &'a [(u32, u32)],
    page_shift: u32,
    /// The first run that doesn't end before the previous lookup.
    next: usize,
}

/// Number of runs to check one by one before switching to a binary search.
const LINEAR_SEARCH_LIMIT: usize = 8;

impl RangeLookup<'_> {
    pub(crate) fn new(runs: &[(u32, u32)], page_bytes: u64) -> RangeLookup<'_> {
        RangeLookup {
            runs,
            page_shift: page_bytes.trailing_zeros(),
            next: 0,
        }
    }

    /// Returns how many of the bytes from `start` to `end` are in these pages.
    pub(crate) fn bytes(&mut self, start: u64, end: u64) -> u64 {
        let byte = |page: u32| u64::from(page) << self.page_shift;
        let is_before = |(_, last): &(u32, u32)| byte(*last) <= start;
        let last = self
            .next
            .checked_sub(1)
            .and_then(|last| self.runs.get(last));
        if !last.is_none_or(is_before) {
            self.next = 0;
        }
        let rest = self.runs.get(self.next..).unwrap_or(&[]);
        let nearest = rest
            .iter()
            .take(LINEAR_SEARCH_LIMIT)
            .position(|run| !is_before(run));
        self.next += nearest.unwrap_or_else(|| rest.partition_point(is_before));
        let mut bytes = 0;
        for (first, last) in self.runs.get(self.next..).unwrap_or(&[]) {
            if byte(*first) >= end {
                break;
            }
            bytes += byte(*last).min(end) - byte(*first).max(start);
        }
        bytes
    }
}

/// Returns the number of distinct pages in these runs.
pub(crate) fn count_pages(mut runs: Vec<(u32, u32)>) -> u64 {
    runs.sort_unstable();
    let (mut pages, mut counted_end) = (0, 0);
    for (first, end) in runs {
        let first = first.max(counted_end);
        pages += u64::from(end.saturating_sub(first));
        counted_end = counted_end.max(end);
    }
    pages
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(first: u32, end: u32, order: u8) -> FolioRun {
        FolioRun {
            first,
            end,
            folio_order: order,
        }
    }

    fn states(ram: &RamHistory, line: Line, first: u32, end: u32) -> Vec<(u32, u32, u8, bool)> {
        let mut states = Vec::new();
        ram.for_each_run(line, first, end, |pages, in_ram| {
            states.push((pages.first, pages.end, pages.folio_order, in_ram));
        });
        states
    }

    #[test]
    fn later_run_wins_if_runs_overlap() {
        let runs = vec![
            run(5, 9, 1),
            run(0, 6, 2),
            run(3, 4, 3),
            run(9, 9, 7),
            run(8, 12, 0),
        ];
        let wanted = vec![
            run(0, 3, 2),
            run(3, 4, 3),
            run(4, 6, 2),
            run(6, 8, 1),
            run(8, 12, 0),
        ];
        assert_eq!(merge_runs(runs), wanted);
    }

    #[test]
    fn earlier_states_survive_later_changes() {
        let mut ram = RamHistory::new(2_000, 4_096);
        ram.add_snapshot(1, &[run(100, 700, 0)], |_| {});
        ram.change(2, &[run(300, 600, 2)], false, |_| {});
        ram.change(3, &[run(400, 401, 0)], true, |_| {});
        let first = [
            (0, 100, 0, false),
            (100, 512, 0, true),
            (512, 700, 0, true),
            (700, 800, 0, false),
        ];
        assert_eq!(states(&ram, 1, 0, 800), first);
        assert_eq!(
            states(&ram, 2, 299, 301),
            [(299, 300, 0, true), (300, 301, 2, false)]
        );
        assert_eq!(
            states(&ram, 9, 399, 402),
            [
                (399, 400, 2, false),
                (400, 401, 0, true),
                (401, 402, 2, false)
            ]
        );
        assert_eq!(states(&ram, 0, 100, 101), [(100, 101, 0, false)]);
    }

    /// Compares `RamHistory` with a simple model that stores the state of every page after every
    /// line.
    #[test]
    fn random_changes_match_a_page_by_page_model() {
        let mut ram = RamHistory::new(1_500, 4_096);
        let mut simple = vec![PageState::default(); 1_500];
        let mut history = Vec::new();
        let mut number = 7u32;
        let mut next = |max: u32| {
            number = number.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (number >> 8) % max
        };
        for line in 1..=600 {
            let first = next(1_500);
            let pages = run(
                first,
                (first + 1 + next(300)).min(1_500),
                u8::try_from(next(4)).unwrap(),
            );
            let is_evicted = next(50) == 0;
            let in_ram = is_evicted || next(2) == 0;
            if is_evicted {
                simple.iter_mut().for_each(|state| state.in_ram = false);
                ram.add_snapshot(line, &[pages], |_| {});
            } else {
                ram.change(line, &[pages], in_ram, |_| {});
            }
            for page in pages.first..pages.end {
                simple[index(page)] = PageState {
                    in_ram,
                    folio_order: pages.folio_order,
                };
            }
            history.push(simple.clone());
        }
        for (line, simple) in (1..).zip(&history) {
            let mut pages = 0;
            ram.for_each_run(line, 0, 1_500, |run, in_ram| {
                for page in run.first..run.end {
                    assert_eq!(
                        simple[index(page)],
                        PageState {
                            in_ram,
                            folio_order: run.folio_order
                        },
                        "page {page} after line {line}"
                    );
                    pages += 1;
                }
            });
            assert_eq!(pages, 1_500);
            for _ in 0..20 {
                let (one, other) = (next(1_500 * 4_096), next(1_500 * 4_096));
                let (start, end) = (one.min(other), one.max(other));
                let bytes_in_page = |page: u32| {
                    let in_ram = simple[index(page)].in_ram;
                    let (first, next) = (page * 4_096, (page + 1) * 4_096);
                    u64::from(next.min(end).saturating_sub(first.max(start))) * u64::from(in_ram)
                };
                let wanted: u64 = (0..1_500).map(bytes_in_page).sum();
                let found = ram.bytes_in_ram(line, u64::from(start), u64::from(end));
                assert_eq!(found, wanted, "bytes {start} to {end} after line {line}");
            }
        }
        assert_eq!(ram.bytes(), ram.recount());
    }
}
