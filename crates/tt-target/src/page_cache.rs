//! Tracks which pages of the model files are in the page cache. Page events update the state, and
//! queries verify it. Reads with direct I/O are only passed on, because they don't change the state.
//!
//! A page counts as "in RAM" as soon as it is in the page cache, even if its data hasn't been read
//! from disk yet, because that is when the kernel raises the event.
//!
//! The rows that the engine reads from an embedding table reveal the text. A page that is entirely
//! inside one tensor is therefore only listed if the engine is known not to read that tensor by
//! row. For all other tensors, only the number of bytes is reported. Pages that contain parts of
//! two tensors are always listed.

use tt_model::{FileIndex, Model, PageRange, PageSize, TensorId};
use tt_probe::{PageInterval, PageProbes, PageWord};
use tt_session::{PageRun, TableBytes, TableTraffic};

/// Number of 64-page words in a block. The page cache is queried one block at a time.
const BLOCK_WORDS: usize = 64;
const _: () = assert!(
    PageProbes::PAGES_PER_BLOCK == 64 * BLOCK_WORDS as u64,
    "a block has 64 words"
);

/// State of 64 consecutive pages, one bit per page.
#[derive(Clone, Copy, Default)]
struct PageBits {
    in_ram: u64,
    /// The state of the page is known from an event or a query.
    known: u64,
    /// The page is the first of its folio. Only valid for pages in RAM.
    folio_starts: u64,
    /// The page is only counted, not listed, because its tensor may be read by row.
    unlisted: u64,
    /// The running query hasn't returned a reliable result for the page yet.
    pending: u64,
}

/// One file of a model.
struct CachedFile {
    /// Index of the model, in the order in which the models were added.
    model: usize,
    index: FileIndex,
    /// The pages of the model. They begin at 0, unless it's inside a llamafile.
    pages: PageRange,
    /// Covers the file from its start to the end of the model, in whole blocks. So the last words can
    /// be past the end.
    words: Vec<PageBits>,
    /// For each tensor, the pages that contain nothing else. In ascending order.
    own_pages: Vec<OwnPages>,
}

struct OwnPages {
    tensor: TensorId,
    pages: PageRange,
    listed: bool,
}

/// Query result for 64 pages, one bit per page.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct QueriedPages {
    /// According to `mincore`, the page is resident and its data has been read.
    pub resident: u64,
    /// The page is in the page cache (the `i_pages` XArray of the file).
    pub present: u64,
    /// The page is in the page cache and its data has been read.
    pub uptodate: u64,
    pub folio_starts: u64,
}

/// Index of a file among all traced files, and index of a block of 4,096 pages in that file.
pub type BlockId = (usize, u64);

/// Query result for one block.
pub type BlockResult = (BlockId, [QueriedPages; BLOCK_WORDS]);

/// Result of [`PageCache::compare`].
#[derive(Clone, PartialEq, Eq, Default, Debug)]
pub struct Comparison {
    /// Blocks with pages that have to be queried again.
    pub retry: Vec<BlockId>,
    /// Number of pages whose state was wrong because an event was lost. They have been corrected.
    pub corrected_pages: u64,
    /// Models for which the query has shown something new.
    pub changed_models: Vec<usize>,
}

/// Page cache changes and direct I/O of one model during an interval.
#[derive(Clone, PartialEq, Eq, Default, Debug)]
pub struct Activity {
    pub read: Vec<PageRun>,
    pub evicted: Vec<PageRun>,
    pub tables: Vec<TableTraffic>,
    /// Pages that were read with direct I/O, and not through the page cache as well.
    pub direct: Vec<PageRun>,
    pub direct_tables: Vec<TableBytes>,
    /// Bytes of pages that were read more than once in the interval, without the first time.
    pub reread_bytes: u64,
    /// Some of the pages may have been read by another process than the engine.
    pub by_others: bool,
}

impl Activity {
    /// Whether any page was added to the page cache or evicted.
    pub fn has_changed_ram(&self) -> bool {
        !self.read.is_empty() || !self.evicted.is_empty() || !self.tables.is_empty()
    }

    pub fn has_reads(&self) -> bool {
        let mut tables = self.tables.iter();
        let has_direct_reads = !self.direct.is_empty() || !self.direct_tables.is_empty();
        !self.read.is_empty() || tables.any(|table| table.read_bytes > 0) || has_direct_reads
    }
}

/// The page cache state of all traced model files.
pub struct PageCache {
    page: PageSize,
    models: usize,
    files: Vec<CachedFile>,
}

impl CachedFile {
    fn new(model: usize, id: FileIndex, info: &Model, page: PageSize) -> CachedFile {
        let on_disk = usize::try_from(id.0)
            .ok()
            .and_then(|index| info.files().get(index));
        let pages = on_disk.map_or(NO_PAGES, |file| PageRange {
            start: file.model_start / page.bytes(),
            end: file.size_bytes.div_ceil(page.bytes()),
        });
        let blocks = usize::try_from(pages.end.div_ceil(PageProbes::PAGES_PER_BLOCK)).unwrap_or(0);
        let own = info.tensors().filter(|(_, t)| t.range.file == id);
        let inner = own.map(|(tensor, t)| OwnPages {
            tensor,
            pages: page.contained(&t.range),
            listed: false,
        });
        let mut inner: Vec<OwnPages> = inner.filter(|i| !i.pages.is_empty()).collect();
        inner.sort_by_key(|i| i.pages.start);
        let mut file = CachedFile {
            model,
            index: id,
            pages,
            words: vec![PageBits::default(); blocks * BLOCK_WORDS],
            own_pages: inner,
        };
        file.update_unlisted();
        file
    }

    /// Updates which pages are hidden, after a change of `OwnPages::listed`.
    fn update_unlisted(&mut self) {
        self.words.iter_mut().for_each(|word| word.unlisted = 0);
        for inner in self.own_pages.iter().filter(|inner| !inner.listed) {
            for (at, mask) in page_masks(inner.pages) {
                self.words[at].unlisted |= mask;
            }
        }
    }

    /// Applies the events for 64 pages. Adds the bytes of unlisted pages that were read or evicted
    /// to the tables in `activity`, per tensor. `is_new` is set if all events are from after the
    /// start of the running query.
    fn apply(&mut self, word: &PageWord, is_new: bool, activity: &mut Activity, page_bytes: u64) {
        // Only fails for a direct read behind the model in a llamafile.
        let Some(state) = self.words.get_mut(word.index) else {
            return;
        };
        let (before, known) = (state.in_ram, state.known);
        let after = (before | word.read) & !word.evicted;
        state.in_ram = after;
        state.known |= word.read | word.evicted;
        state.folio_starts = state.folio_starts & !word.read | word.folio_starts & word.read;
        // An event from after the start of the query is newer than its result. After an older
        // event, there may have been another one that was lost, so the result still counts.
        if is_new {
            state.pending &= !(word.read | word.evicted);
        }
        if (word.read | word.evicted | word.direct) & state.unlisted == 0 {
            return;
        }
        let bytes = |pages: u64| u64::from(pages.count_ones()) * page_bytes;
        let word_pages = PageRange {
            start: first_page(word.index),
            end: first_page(word.index + 1),
        };
        let from = self
            .own_pages
            .partition_point(|i| i.pages.end <= word_pages.start);
        let inside = self.own_pages[from..]
            .iter()
            .take_while(|i| i.pages.start < word_pages.end);
        for inner in inside.filter(|i| !i.listed) {
            let mask = page_mask(inner.pages, word.index);
            let direct_bytes = bytes(only_direct(word) & mask);
            if direct_bytes > 0 {
                match activity.direct_tables.last_mut() {
                    Some(last) if last.tensor == inner.tensor => last.bytes += direct_bytes,
                    _ => activity.direct_tables.push(TableBytes {
                        tensor: inner.tensor,
                        bytes: direct_bytes,
                    }),
                }
            }
            // A page that was evicted and read again counts in both numbers. If the previous state
            // of a page is unknown, only its events count.
            let read_bytes = bytes(word.read & mask);
            let evicted_bytes = bytes(before & known & mask) + bytes(word.read & known & mask)
                - bytes(after & known & mask)
                + bytes(word.evicted & !known & mask);
            if read_bytes == 0 && evicted_bytes == 0 {
                continue;
            }
            match activity.tables.last_mut() {
                Some(last) if last.tensor == inner.tensor => {
                    last.read_bytes += read_bytes;
                    last.evicted_bytes += evicted_bytes;
                }
                _ => activity.tables.push(TableTraffic {
                    tensor: inner.tensor,
                    read_bytes,
                    evicted_bytes,
                }),
            }
        }
    }

    /// Groups the pages into runs of folios of the same size, without the unlisted pages. `words`
    /// must be in ascending order.
    fn runs(&self, words: impl Iterator<Item = (usize, u64)>) -> Vec<PageRun> {
        let mut runs = Vec::new();
        // The folio that is being assembled.
        let mut folio: Option<PageRange> = None;
        for (at, pages) in words {
            let Some(state) = self.words.get(at) else {
                break;
            };
            let mut rest = pages;
            while rest != 0 {
                let from = rest.trailing_zeros();
                let side_by_side = (rest >> from).trailing_ones();
                let next = (state.folio_starts >> from >> 1).trailing_zeros() + 1;
                let count = side_by_side.min(next);
                let start = first_page(at) + u64::from(from);
                let end = start + u64::from(count);
                match &mut folio {
                    Some(folio) if folio.end == start && state.folio_starts >> from & 1 == 0 => {
                        folio.end = end;
                    }
                    _ => {
                        if let Some(folio) = folio.replace(PageRange { start, end }) {
                            self.add_folio(folio, &mut runs);
                        }
                    }
                }
                rest &= u64::MAX.checked_shl(from + count).unwrap_or(0);
            }
        }
        if let Some(folio) = folio {
            self.add_folio(folio, &mut runs);
        }
        runs
    }

    /// Groups the pages that were read with direct I/O into runs, without the unlisted pages. There
    /// are no folios, so all runs have order 0.
    fn direct_runs(&self, words: &[PageWord]) -> Vec<PageRun> {
        let mut runs = Vec::new();
        for word in words {
            let mut rest = only_direct(word);
            while rest != 0 {
                let from = rest.trailing_zeros();
                let count = (rest >> from).trailing_ones();
                let start = first_page(word.index) + u64::from(from);
                self.add_listed(start..start + u64::from(count), 0, &mut runs);
                rest &= u64::MAX.checked_shl(from + count).unwrap_or(0);
            }
        }
        runs
    }

    /// Adds a folio to the runs. After a lost event, the range may not be a valid folio. It is then
    /// split into aligned powers of two.
    fn add_folio(&self, folio: PageRange, runs: &mut Vec<PageRun>) {
        let mut at = folio.start;
        while at < folio.end {
            let size = at.trailing_zeros().min((folio.end - at).ilog2()).min(30);
            let next = at + (1 << size);
            self.add_listed(at..next, size, runs);
            at = next;
        }
    }

    /// Adds these pages to the runs, except for unlisted ones and those outside of the model.
    fn add_listed(&self, pages: std::ops::Range<u64>, size: u32, runs: &mut Vec<PageRun>) {
        let order = u8::try_from(size).unwrap_or(0);
        let end = pages.end.min(self.pages.end);
        let mut at = pages.start.max(self.pages.start);
        while at < end {
            let (word, bit) = (index(at / 64), at % 64);
            let unlisted = self.words.get(word).map_or(0, |word| word.unlisted) >> bit;
            let left = 64 - bit;
            if unlisted & 1 == 1 {
                at += u64::from(unlisted.trailing_ones());
                continue;
            }
            let next = (at + u64::from(unlisted.trailing_zeros()).min(left)).min(end);
            match runs.last_mut() {
                Some(last) if last.pages.end == at && last.folio_order == order => {
                    last.pages.end = next
                }
                _ => runs.push(PageRun {
                    file: self.index,
                    pages: PageRange {
                        start: at,
                        end: next,
                    },
                    folio_order: order,
                }),
            }
            at = next;
        }
    }

    /// Returns the bits of a word that aren't pages of the model. A folio can contain both, also past
    /// the end of the file.
    fn outside(&self, at: usize) -> u64 {
        !page_mask(self.pages, at)
    }
}

impl PageCache {
    pub fn new(page: PageSize) -> PageCache {
        PageCache {
            page,
            models: 0,
            files: Vec::new(),
        }
    }

    /// Adds the files of a model after the existing ones. The state of their pages is unknown until
    /// they are queried.
    pub fn add(&mut self, model: &Model) {
        for (number, _) in (0..).zip(model.files()) {
            let file = CachedFile::new(self.models, FileIndex(number), model, self.page);
            self.files.push(file);
        }
        self.models += 1;
    }

    /// Forgets the pages of a model whose files were deleted or overwritten. The files keep their
    /// numbers, but have no pages.
    pub fn clear(&mut self, model: usize) {
        for file in self.files.iter_mut().filter(|file| file.model == model) {
            (file.pages, file.words, file.own_pages) = (NO_PAGES, Vec::new(), Vec::new());
        }
    }

    /// Sets which tensors of a model are listed page by page.
    pub fn set_listed(&mut self, model: usize, is_listed: impl Fn(TensorId) -> bool) {
        for file in self.files.iter_mut().filter(|file| file.model == model) {
            let mut changed = false;
            for inner in &mut file.own_pages {
                let is_listed = is_listed(inner.tensor);
                changed |= inner.listed != is_listed;
                inner.listed = is_listed;
            }
            if changed {
                file.update_unlisted();
            }
        }
    }

    /// Stops listing the pages of this tensor.
    pub fn unlist(&mut self, model: usize, tensor: TensorId) {
        for file in self.files.iter_mut().filter(|file| file.model == model) {
            for inner in file.own_pages.iter_mut().filter(|i| i.tensor == tensor) {
                inner.listed = false;
            }
            file.update_unlisted();
        }
    }

    /// Applies the events of an interval and returns the activity of each model. `is_new` is set if
    /// the interval began after the start of the running query. `interval` doesn't contain files
    /// that were added after it was collected.
    pub fn apply(&mut self, interval: &PageInterval, is_new: bool) -> Vec<Activity> {
        let mut all = vec![Activity::default(); self.models];
        for (file, taken) in self.files.iter_mut().zip(&interval.files) {
            let (activity, words) = (&mut all[file.model], &taken.words);
            activity.by_others |= taken.added_by_others > 0 || taken.direct_by_others > 0;
            // A direct read can begin or end inside a page. The whole page is listed then, so this
            // difference would be negative.
            let read_bytes = taken.added * self.page.bytes() + taken.direct_bytes;
            let listed = words.iter().map(|w| (w.read | w.direct).count_ones());
            let listed_bytes = u64::from(listed.sum::<u32>()) * self.page.bytes();
            activity.reread_bytes += read_bytes.saturating_sub(listed_bytes);
            for word in words {
                file.apply(word, is_new, activity, self.page.bytes());
            }
            // Evicted pages are reported with the folio size that they had before.
            activity
                .read
                .extend(file.runs(words.iter().map(|word| (word.index, word.read))));
            activity
                .evicted
                .extend(file.runs(words.iter().map(|word| (word.index, word.evicted))));
            activity.direct.extend(file.direct_runs(words));
        }
        all
    }

    /// Returns the pages of a model that are in RAM, and the number of bytes for tensors whose
    /// pages aren't listed.
    pub fn in_ram(&self, model: usize) -> (Vec<PageRun>, Vec<TableBytes>) {
        let (mut pages, mut tables) = (Vec::new(), Vec::new());
        for file in self.files.iter().filter(|file| file.model == model) {
            let words = file.words.iter().map(|word| word.in_ram);
            pages.extend(file.runs(words.enumerate()));
            for inner in file.own_pages.iter().filter(|inner| !inner.listed) {
                let in_ram = |(at, mask): (usize, u64)| {
                    let word = file.words.get(at).map_or(0, |word: &PageBits| word.in_ram);
                    u64::from((word & mask).count_ones())
                };
                let count: u64 = page_masks(inner.pages).map(in_ram).sum();
                if count > 0 {
                    tables.push(TableBytes {
                        tensor: inner.tensor,
                        bytes: count * self.page.bytes(),
                    });
                }
            }
        }
        (pages, tables)
    }

    /// Starts a query for all pages. Returns the blocks to query.
    pub fn start_query(&mut self) -> Vec<BlockId> {
        let mut blocks = Vec::new();
        for (index, file) in self.files.iter_mut().enumerate() {
            file.words
                .iter_mut()
                .for_each(|word| word.pending = u64::MAX);
            let first = file.pages.start / PageProbes::PAGES_PER_BLOCK;
            let end = file.pages.end.div_ceil(PageProbes::PAGES_PER_BLOCK);
            blocks.extend((first..end).map(|block| (index, block)));
        }
        blocks
    }

    /// Compares a query result with the state from the events. All intervals that began before the
    /// query finished must have been applied already.
    ///
    /// The result for a page is used if there was no event for it since the query started, and if
    /// `mincore`, the page cache and the known state agree. Some differences resolve themselves, so
    /// these pages are queried again:
    ///
    /// - The page was just added and is still being read. It is in the page cache, but `mincore`
    ///   doesn't report it yet.
    /// - The page is about to be evicted. The event comes shortly before the removal, so the query
    ///   still finds the page.
    /// - The page was just added, and its event hasn't arrived yet.
    ///
    /// If `last` is set, the result is used for all remaining pages, because a difference that
    /// persists was caused by a lost event.
    pub fn compare(&mut self, pages: &[BlockResult], last: bool) -> Comparison {
        let mut result = Comparison::default();
        for ((number, block), pages) in pages {
            let Some(file) = self.files.get_mut(*number) else {
                continue;
            };
            let (mut needs_retry, mut has_changes) = (false, false);
            for (at, pages) in (index(*block) * BLOCK_WORDS..).zip(pages) {
                let outside = file.outside(at);
                let Some(state) = file.words.get_mut(at) else {
                    break;
                };
                // `mincore` doesn't report pages past the end of the file.
                let ram = pages.resident | pages.uptodate & outside;
                // There are no events for folios that are completely outside.
                let known = state.known & !outside;
                let matching = !(ram ^ pages.present)
                    & !(ram ^ pages.uptodate)
                    & !(known & (state.in_ram ^ pages.present));
                let reliable = if last {
                    state.pending
                } else {
                    state.pending & matching
                };
                let present = (pages.present | ram) & reliable;
                let differs = known & reliable & (state.in_ram ^ present);
                result.corrected_pages += u64::from(differs.count_ones());
                has_changes |= reliable & !state.known != 0 || differs != 0;
                has_changes |= present & (state.folio_starts ^ pages.folio_starts) != 0;
                state.in_ram = state.in_ram & !reliable | present;
                state.folio_starts = state.folio_starts & !reliable | pages.folio_starts & reliable;
                state.known |= reliable;
                state.pending &= !reliable;
                needs_retry |= state.pending != 0;
            }
            if needs_retry {
                result.retry.push((*number, *block));
            }
            if has_changes && !result.changed_models.contains(&file.model) {
                result.changed_models.push(file.model);
            }
        }
        result
    }
}

const NO_PAGES: PageRange = PageRange { start: 0, end: 0 };

fn index(number: u64) -> usize {
    usize::try_from(number).unwrap_or(usize::MAX)
}

/// Returns the pages that were read with direct I/O, and not through the page cache as well.
fn only_direct(word: &PageWord) -> u64 {
    word.direct & !word.read
}

/// Returns the number of the first page in a word.
fn first_page(word: usize) -> u64 {
    word as u64 * 64
}

/// Returns the bits of these pages in one word.
fn page_mask(pages: PageRange, word: usize) -> u64 {
    let bits = |page: u64| page.saturating_sub(first_page(word)).min(64);
    let mask_below = |bits: u64| match bits {
        64 => u64::MAX,
        bits => (1 << bits) - 1,
    };
    mask_below(bits(pages.end)) & !mask_below(bits(pages.start))
}

/// Returns the words that contain these pages, with the bits of the pages in each.
fn page_masks(pages: PageRange) -> impl Iterator<Item = (usize, u64)> {
    let words = index(pages.start / 64)..index(pages.end.div_ceil(64));
    words.map(move |word| (word, page_mask(pages, word)))
}

#[cfg(test)]
pub mod tests {
    use std::collections::BTreeSet;

    use tt_model::{ModelFile, TableEntry, TensorTable, TensorType};
    use tt_probe::FileEvents;

    use super::*;

    pub const PAGE: u64 = 4096;
    pub const TABLE: TensorId = TensorId(0);
    pub const MATRIX: TensorId = TensorId(1);
    pub const SCORES: TensorId = TensorId(2);

    /// A file of 200 pages with three tensors. Pages 1 to 69 are entirely inside the first one, 71
    /// to 129 inside the second and 131 to 199 inside the third. Page 0 is shared with the header,
    /// 70 and 130 by two tensors.
    pub fn model() -> Model {
        let half = PAGE / 2;
        let ends = [half, 70 * PAGE + half, 130 * PAGE + half, 200 * PAGE];
        let names = ["token_embd.weight", "blk.0.attn_q.weight", "output.weight"];
        let entry = |(name, ends): (&str, &[u64])| TableEntry {
            name: name.to_owned(),
            ty: TensorType(0),
            shape: vec![64, (ends[1] - ends[0]) / 256],
            file: FileIndex(0),
            offset_bytes: ends[0],
            size_bytes: ends[1] - ends[0],
        };
        let table = TensorTable {
            name: "Made up".to_owned(),
            architecture: "llama".to_owned(),
            files: vec![ModelFile {
                name: "synthetic.gguf".to_owned(),
                size_bytes: 200 * PAGE,
                model_start: 0,
            }],
            entries: names.into_iter().zip(ends.windows(2)).map(entry).collect(),
            experts_used: Vec::new(),
            value_experts_used: Vec::new(),
        };
        Model::new(table).unwrap()
    }

    fn cache() -> PageCache {
        let mut cache = PageCache::new(PageSize::new(PAGE).unwrap());
        cache.add(&model());
        cache
    }

    fn word(at: usize, read: u64, evicted: u64, first: u64) -> PageWord {
        let (read, evicted, first) = (read, evicted, first & read);
        PageWord {
            index: at,
            read,
            evicted,
            folio_starts: first,
            direct: 0,
        }
    }

    fn apply(cache: &mut PageCache, words: &[PageWord]) -> Activity {
        let interval = PageInterval {
            files: vec![FileEvents {
                words: words.to_vec(),
                ..FileEvents::default()
            }],
            ..PageInterval::default()
        };
        cache.apply(&interval, true).remove(0)
    }

    /// Start page, end page (exclusive) and folio order of each run.
    fn tuples(runs: &[PageRun]) -> Vec<(u64, u64, u8)> {
        let one = |run: &PageRun| (run.pages.start, run.pages.end, run.folio_order);
        runs.iter().map(one).collect()
    }

    fn traffic(tables: &[TableTraffic]) -> Vec<(TensorId, u64, u64)> {
        let one = |t: &TableTraffic| (t.tensor, t.read_bytes / PAGE, t.evicted_bytes / PAGE);
        tables.iter().map(one).collect()
    }

    fn page_counts(tables: &[TableBytes]) -> Vec<(TensorId, u64)> {
        tables.iter().map(|t| (t.tensor, t.bytes / PAGE)).collect()
    }

    #[test]
    fn only_shared_pages_and_listed_tensors_are_listed() {
        let mut cache = cache();
        let all = u64::MAX;
        let words = [word(0, all, 0, all), word(1, all, 0, all)];
        let changes = apply(&mut cache, &words);
        assert_eq!(tuples(&changes.read), [(0, 1, 0), (70, 71, 0)]);
        assert_eq!(traffic(&changes.tables), [(TABLE, 69, 0), (MATRIX, 57, 0)]);
        // A graph has shown that the matrix isn't read by row.
        cache.set_listed(0, |tensor| tensor == MATRIX);
        let (pages, tables) = cache.in_ram(0);
        assert_eq!(tuples(&pages), [(0, 1, 0), (70, 128, 0)]);
        assert_eq!(page_counts(&tables), [(TABLE, 69)]);
        let changes = apply(&mut cache, &[word(1, 0, all, 0)]);
        assert_eq!(tuples(&changes.evicted), [(70, 128, 0)]);
        assert_eq!(traffic(&changes.tables), [(TABLE, 0, 6)]);
    }

    #[test]
    fn repeated_reads_are_only_counted_in_again_bytes() {
        let mut cache = cache();
        let interval = PageInterval {
            files: vec![FileEvents {
                words: vec![word(0, 0b1111, 0b1000, 1)],
                added: 7,
                ..FileEvents::default()
            }],
            ..PageInterval::default()
        };
        let changes = cache.apply(&interval, true).remove(0);
        assert_eq!(tuples(&changes.read), [(0, 1, 2)]);
        assert_eq!(traffic(&changes.tables), [(TABLE, 3, 1)]);
        assert_eq!(changes.reread_bytes, 3 * PAGE);
    }

    /// Pages 0 to 3 and 60 to 72 are read with direct I/O. Page 2 is also read through the page
    /// cache, and page 72 only in part.
    #[test]
    fn direct_reads_are_reported_without_changing_the_state() {
        let mut cache = cache();
        let direct = |at, direct, read| PageWord {
            direct,
            ..word(at, read, 0, read)
        };
        let interval = PageInterval {
            files: vec![FileEvents {
                words: vec![direct(0, 0b1111 | 0b1111 << 60, 0b100), direct(1, 0x1ff, 0)],
                added: 1,
                direct_bytes: 16 * PAGE + 512,
                ..FileEvents::default()
            }],
            ..PageInterval::default()
        };
        let activity = cache.apply(&interval, true).remove(0);
        assert_eq!(tuples(&activity.direct), [(0, 1, 0), (70, 71, 0)]);
        let of_tables = page_counts(&activity.direct_tables);
        assert_eq!(of_tables, [(TABLE, 12), (MATRIX, 2)]);
        assert_eq!(traffic(&activity.tables), [(TABLE, 1, 0)]);
        assert_eq!(tuples(&activity.read), []);
        assert_eq!((activity.reread_bytes, activity.by_others), (512, false));
        // Only the page that was read through the page cache is there.
        let (pages, tables) = cache.in_ram(0);
        assert_eq!(
            (tuples(&pages), page_counts(&tables)),
            (vec![], vec![(TABLE, 1)])
        );

        cache.set_listed(0, |_| true);
        let activity = cache.apply(&interval, true).remove(0);
        let all = [(0, 2, 0), (3, 4, 0), (60, 73, 0)];
        assert_eq!(tuples(&activity.direct), all);
        assert_eq!(activity.direct_tables, []);
        assert!(activity.has_changed_ram() && activity.has_reads());
    }

    #[test]
    fn folio_sizes_are_derived_from_the_first_pages() {
        let mut cache = cache();
        cache.set_listed(0, |_| true);
        let all = u64::MAX;
        // For each word: its index, the pages that were read and the first pages of folios. Then
        // the expected runs.
        let table = [
            // One folio that spans both words.
            (vec![(0, all, 1), (1, all, 0)], vec![(0, 128, 7)]),
            // Two folios of 32 pages, then one of 64.
            (
                vec![(0, all, 1 | 1 << 32), (1, all, 1)],
                vec![(0, 64, 5), (64, 128, 6)],
            ),
            // Four single pages, then a folio of four.
            (vec![(0, 0xff, 0b1_1111)], vec![(0, 4, 0), (4, 8, 2)]),
            // A gap ends a folio, even if no first page is marked after it.
            (vec![(0, 0b1111_0011, 1)], vec![(0, 2, 1), (4, 8, 2)]),
            // Seven pages can't be one folio, so they are split into valid sizes.
            (
                vec![(0, 0b1111_1110, 0)],
                vec![(1, 2, 0), (2, 4, 1), (4, 8, 2)],
            ),
            // The file ends inside the folio.
            (vec![(3, all, 1)], vec![(192, 200, 6)]),
        ];
        for (words, runs) in table {
            let words = words.into_iter();
            let words: Vec<PageWord> = words
                .map(|(at, read, first)| word(at, read, 0, first))
                .collect();
            assert_eq!(tuples(&apply(&mut cache, &words).read), runs, "{words:?}");
            // Evicting the pages gives the same runs.
            let evicted: Vec<PageWord> =
                words.iter().map(|w| word(w.index, 0, w.read, 0)).collect();
            assert_eq!(
                tuples(&apply(&mut cache, &evicted).evicted),
                runs,
                "{evicted:?}"
            );
        }
        // The pages of the embedding table are hidden, but the folio size of the others is still
        // correct.
        cache.set_listed(0, |tensor| tensor != TABLE);
        let words = [word(0, all, 0, 1), word(1, all, 0, 0)];
        assert_eq!(
            tuples(&apply(&mut cache, &words).read),
            [(0, 1, 7), (70, 128, 7)]
        );
    }

    #[test]
    fn resident_bytes_equal_previous_plus_read_minus_evicted() {
        // Whether the page was in RAM before, was read, and was evicted at the end. Then the
        // expected number of pages read and evicted.
        let table = [
            (false, 1, 0, (1, 0)),
            (false, 1, 1, (1, 1)),
            // The event for reading it was lost.
            (false, 0, 1, (0, 0)),
            (true, 0, 1, (0, 1)),
            // It was evicted and read again.
            (true, 1, 0, (1, 1)),
            (true, 1, 1, (1, 2)),
        ];
        for (before, read, evicted, (expected_read, left)) in table {
            let mut cache = cache();
            let blocks = cache.start_query();
            let ram = u64::from(before) << 5;
            let mut pages = [QueriedPages::default(); BLOCK_WORDS];
            (pages[0].resident, pages[0].present, pages[0].uptodate) = (ram, ram, ram);
            cache.compare(&[(blocks[0], pages)], false);
            let changes = apply(&mut cache, &[word(0, read << 5, evicted << 5, 0)]);
            let expected =
                Vec::from_iter((expected_read + left > 0).then_some((TABLE, expected_read, left)));
            assert_eq!(
                traffic(&changes.tables),
                expected,
                "{before} {read} {evicted}"
            );
            let (_, tables) = cache.in_ram(0);
            let after = u64::from(before) + expected_read - left;
            assert_eq!(page_counts(&tables).first().map_or(0, |t| t.1), after);
        }
    }

    /// Query result for the only block, with these pages in word 1 and no others.
    fn query_result(resident: u64, present: u64, uptodate: u64, first: u64) -> Vec<BlockResult> {
        let mut pages = [QueriedPages::default(); BLOCK_WORDS];
        pages[1] = QueriedPages {
            resident,
            present,
            uptodate,
            folio_starts: first,
        };
        vec![((0, 0), pages)]
    }

    #[test]
    fn query_result_is_used_if_all_sources_agree() {
        let mut cache = cache();
        cache.set_listed(0, |_| true);
        assert_eq!(cache.start_query(), [(0, 0)]);
        // Page 65 is still being read.
        let result = cache.compare(&query_result(0b01, 0b11, 0b01, 0b11), false);
        assert_eq!(result.retry, [(0, 0)]);
        // The read has finished. All other pages were settled by the first result.
        let result = cache.compare(&query_result(0b11, 0b11, 0b11, 0b11), false);
        assert_eq!((result.retry.len(), result.corrected_pages), (0, 0));
        assert_eq!(tuples(&cache.in_ram(0).0), [(64, 66, 0)]);
        // The same result again changes nothing.
        cache.start_query();
        let result = cache.compare(&query_result(0b11, 0b11, 0b11, 0b11), false);
        assert_eq!(result, Comparison::default());
        // The kernel has merged the two pages into one folio without raising an event.
        cache.start_query();
        let result = cache.compare(&query_result(0b11, 0b11, 0b11, 0b01), false);
        assert_eq!(
            (result.changed_models, result.corrected_pages),
            (vec![0], 0)
        );
        assert_eq!(tuples(&cache.in_ram(0).0), [(64, 66, 1)]);
    }

    #[test]
    fn events_after_the_query_started_override_its_result() {
        let mut cache = cache();
        cache.set_listed(0, |_| true);
        cache.start_query();
        apply(&mut cache, &[word(1, 0b10, 0, 0b10)]);
        // The result is older than the event.
        let result = cache.compare(&query_result(0b01, 0b01, 0b01, 0b01), false);
        assert_eq!((result.retry.len(), result.corrected_pages), (0, 0));
        assert_eq!(tuples(&cache.in_ram(0).0), [(64, 66, 0)]);
    }

    #[test]
    fn lost_event_is_detected_and_corrected() {
        let mut cache = cache();
        cache.set_listed(0, |_| true);
        cache.start_query();
        cache.compare(&query_result(0b11, 0b11, 0b11, 0b11), false);
        cache.start_query();
        let pages = query_result(0b10, 0b10, 0b10, 0b10);
        // The event may still arrive, so the page is queried again.
        let result = cache.compare(&pages, false);
        assert_eq!((result.retry.len(), result.corrected_pages), (1, 0));
        let result = cache.compare(&pages, true);
        assert_eq!((result.retry.len(), result.corrected_pages), (0, 1));
        assert_eq!(result.changed_models, [0]);
        assert_eq!(tuples(&cache.in_ram(0).0), [(65, 66, 0)]);
    }

    /// Events and query results can still arrive after a file was overwritten.
    #[test]
    fn cleared_model_ignores_later_events_and_results() {
        let mut cache = cache();
        cache.add(&model());
        cache.set_listed(0, |_| true);
        cache.start_query();
        cache.clear(0);
        let late = PageWord {
            direct: 0b100,
            ..word(1, 0b10, 0, 0b10)
        };
        assert_eq!(apply(&mut cache, &[late]), Activity::default());
        let result = cache.compare(&query_result(0b11, 0b11, 0b11, 0b11), true);
        assert_eq!(result, Comparison::default());
        assert_eq!(cache.in_ram(0), (Vec::new(), Vec::new()));
        // The other model keeps its file number.
        assert_eq!(cache.start_query(), [(1, 0)]);
    }

    #[test]
    fn files_of_a_new_model_are_added_after_the_existing_ones() {
        let mut cache = cache();
        cache.set_listed(0, |_| true);
        assert_eq!(cache.start_query(), [(0, 0)]);
        cache.add(&model());
        // This interval was collected before that, so it only contains one file.
        let page = |bit: u32| FileEvents {
            words: vec![word(1, 1 << bit, 0, 1 << bit)],
            ..FileEvents::default()
        };
        let mut interval = PageInterval {
            files: vec![page(3)],
            ..PageInterval::default()
        };
        let read =
            |changes: &[Activity]| -> Vec<_> { changes.iter().map(|m| tuples(&m.read)).collect() };
        let changes = cache.apply(&interval, true);
        assert_eq!(read(&changes), [vec![(67, 68, 0)], vec![]]);
        assert_eq!(changes[1], Activity::default());
        // The same goes for the result of the running query.
        let result = cache.compare(&query_result(0b1001, 0b1001, 0b1001, 0b1001), false);
        assert_eq!((result.changed_models, result.retry), (vec![0], vec![]));
        assert_eq!(tuples(&cache.in_ram(1).0), []);

        cache.set_listed(1, |_| true);
        interval.files.push(page(4));
        let changes = cache.apply(&interval, true);
        assert_eq!(read(&changes), [vec![(67, 68, 0)], vec![(68, 69, 0)]]);
        assert_eq!(cache.start_query(), [(0, 0), (1, 0)]);
        assert_eq!(tuples(&cache.in_ram(0).0), [(64, 65, 0), (67, 68, 0)]);
        assert_eq!(tuples(&cache.in_ram(1).0), [(68, 69, 0)]);
    }

    #[test]
    fn folio_can_extend_past_the_end_of_the_file() {
        let mut cache = cache();
        cache.set_listed(0, |_| true);
        let blocks = cache.start_query();
        let mut pages = [QueriedPages::default(); BLOCK_WORDS];
        // The last word has eight pages of the file. `mincore` doesn't report the others.
        pages[3] = QueriedPages {
            resident: 0xff,
            present: u64::MAX,
            uptodate: u64::MAX,
            folio_starts: 1,
        };
        let result = cache.compare(&[(blocks[0], pages)], false);
        assert_eq!((result.retry.len(), result.corrected_pages), (0, 0));
        assert_eq!(tuples(&cache.in_ram(0).0), [(192, 200, 6)]);
    }

    /// In a llamafile, the same file also contains the program and can contain other models.
    #[test]
    fn pages_outside_of_the_model_are_ignored() {
        // The model begins at page 40 of the third block.
        const FIRST: u64 = 2 * 4096 + 40;
        let mut table = model().table().clone();
        table.files[0].model_start = FIRST * PAGE;
        table.files[0].size_bytes += FIRST * PAGE;
        for entry in &mut table.entries {
            entry.offset_bytes += FIRST * PAGE;
        }
        let mut cache = PageCache::new(PageSize::new(PAGE).unwrap());
        cache.add(&Model::new(table).unwrap());
        cache.set_listed(0, |_| true);

        // Both folios have 64 pages. Only a part of them belongs to the model.
        let (first, last) = (2 * 64, 2 * 64 + 3);
        let words = [word(first, u64::MAX, 0, 1), word(last, u64::MAX, 0, 1)];
        let runs = [(FIRST, 2 * 4096 + 64, 6), (2 * 4096 + 192, FIRST + 200, 6)];
        assert_eq!(tuples(&apply(&mut cache, &words).read), runs);
        assert_eq!(tuples(&cache.in_ram(0).0), runs);

        // Blocks without pages of the model aren't queried.
        assert_eq!(cache.start_query(), [(0, 2)]);
        // There was no event for the eviction of the pages before the model, and that is no error.
        let mut pages = [QueriedPages::default(); BLOCK_WORDS];
        let of_model = u64::MAX << 40;
        for (at, present) in [(0, of_model), (3, u64::MAX)] {
            pages[at] = QueriedPages {
                resident: present,
                present,
                uptodate: present,
                folio_starts: 1 << 40 & present | present & 1,
            };
        }
        let result = cache.compare(&[((0, 2), pages)], false);
        assert_eq!((result.retry.len(), result.corrected_pages), (0, 0));
        let (pages, _) = cache.in_ram(0);
        assert_eq!(pages[0].pages.start, FIRST);
        // Reads with direct I/O are reported for the whole file.
        let direct = |at, direct| PageWord {
            direct,
            ..word(at, 0, 0, 0)
        };
        let words = [direct(0, 1), direct(first, 0b11 << 39), direct(3 * 64, 1)];
        let activity = apply(&mut cache, &words);
        assert_eq!(tuples(&activity.direct), [(FIRST, FIRST + 1, 0)]);
    }

    /// Applying all reported changes must give the same state as `in_ram`.
    #[test]
    fn reported_changes_add_up_to_the_reported_state() {
        let mut number = 1u64;
        let mut random = || {
            number ^= number << 13;
            number ^= number >> 7;
            number ^= number << 17;
            number
        };
        let mut cache = cache();
        cache.set_listed(0, |tensor| tensor == SCORES);
        cache.start_query();
        cache.compare(&query_result(0, 0, 0, 0), false);
        let mut cached: BTreeSet<u64> = BTreeSet::new();
        let mut counted = [0u64; 3];
        for round in 0..500 {
            // Each bit is set with a probability of 1/4.
            let mut words: Vec<PageWord> = Vec::new();
            for at in 0..4 {
                let (read, evicted) = (random() & random(), random() & random());
                words.push(word(at, read, evicted, random()));
            }
            let changes = apply(&mut cache, &words);
            for run in &changes.read {
                cached.extend(run.pages.start..run.pages.end);
            }
            for run in &changes.evicted {
                (run.pages.start..run.pages.end).for_each(|page| _ = cached.remove(&page));
            }
            for (tensor, read, evicted) in traffic(&changes.tables) {
                let count = &mut counted[index(u64::from(tensor.0))];
                *count = *count + read - evicted;
            }
            let (pages, tables) = cache.in_ram(0);
            let now = pages.iter().flat_map(|run| run.pages.start..run.pages.end);
            assert!(now.eq(cached.iter().copied()), "round {round}");
            let mut now = [0; 3];
            for (tensor, pages) in page_counts(&tables) {
                now[index(u64::from(tensor.0))] = pages;
            }
            assert_eq!(now, counted, "round {round}");
        }
        assert!(!cached.is_empty() && counted[0] > 0 && counted[1] > 0);
    }
}
