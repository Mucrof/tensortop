//! Tracks which pages of the model files are in the page cache. Page events update the state, and
//! queries verify it.
//!
//! A page counts as "in RAM" as soon as it is in the page cache, even if its data hasn't been read
//! from disk yet, because that is when the kernel raises the event.
//!
//! The rows that the engine reads from an embedding table reveal the text. A page that is entirely
//! inside one tensor is therefore only listed if the engine is known not to read that tensor by
//! row. For all other tensors, only the number of bytes is reported. Pages that contain parts of
//! two tensors are always listed.

use tt_model::{FileNo, Model, PageRange, PageSize, TensorNo};
use tt_probe::{Pages, Taken, Word};
use tt_session::{PageRun, TableBytes, TableTraffic};

/// Number of 64-page words in a block. The page cache is queried one block at a time.
const BLOCK_WORDS: usize = 64;
const _: () = assert!(
    Pages::IN_BLOCK == 64 * BLOCK_WORDS as u64,
    "a block has 64 words"
);

/// State of 64 consecutive pages, one bit per page.
#[derive(Clone, Copy, Default)]
struct State {
    in_ram: u64,
    /// The state of the page is known from an event or a query.
    known: u64,
    /// The page is the first of its folio. Only valid for pages in RAM.
    first: u64,
    /// The page is only counted, not listed, because its tensor may be read by row.
    hidden: u64,
    /// The running query hasn't returned a reliable result for the page yet.
    open: u64,
}

/// One file of a model.
struct File {
    /// Index of the model, in the order in which the models were added.
    model: usize,
    no: FileNo,
    pages: u64,
    /// Covers whole blocks, so the last words can be past the end of the file.
    words: Vec<State>,
    /// For each tensor, the pages that contain nothing else. In ascending order.
    inner: Vec<Inner>,
}

struct Inner {
    tensor: TensorNo,
    pages: PageRange,
    listed: bool,
}

/// Query result for 64 pages, one bit per page.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct Seen {
    /// According to `mincore`, the page is resident and its data has been read.
    pub ram: u64,
    /// The page is in the page cache (the `i_pages` XArray of the file).
    pub present: u64,
    /// The page is in the page cache and its data has been read.
    pub ready: u64,
    pub first: u64,
}

/// Index of a file among all traced files, and index of a block of 4,096 pages in that file.
pub type BlockAt = (usize, u64);

/// Query result for one block.
pub type Block = (BlockAt, [Seen; BLOCK_WORDS]);

/// Result of [`Cache::compare`].
#[derive(Clone, PartialEq, Eq, Default, Debug)]
pub struct Compared {
    /// Blocks with pages that have to be queried again.
    pub again: Vec<BlockAt>,
    /// Number of pages whose state was wrong because an event was lost. They have been corrected.
    pub differed: u64,
    /// Models for which the query has shown something new.
    pub news: Vec<usize>,
}

/// Page cache changes of one model during an interval.
#[derive(Clone, PartialEq, Eq, Default, Debug)]
pub struct Moved {
    pub read: Vec<PageRun>,
    pub gone: Vec<PageRun>,
    pub tables: Vec<TableTraffic>,
    /// Bytes of pages that were read more than once in the interval, without the first time.
    pub again_bytes: u64,
    /// Some of the pages were read by another process than the engine.
    pub by_others: bool,
}

impl Moved {
    pub fn is_nothing(&self) -> bool {
        self.read.is_empty() && self.gone.is_empty() && self.tables.is_empty()
    }
}

/// The page cache state of all traced model files.
pub struct Cache {
    page: PageSize,
    models: usize,
    files: Vec<File>,
}

impl File {
    fn new(model: usize, no: FileNo, of: &Model, page: PageSize) -> File {
        let size_bytes = usize::try_from(no.0).ok().and_then(|no| of.files().get(no));
        let pages = size_bytes.map_or(0, |file| file.size_bytes.div_ceil(page.bytes()));
        let blocks = usize::try_from(pages.div_ceil(Pages::IN_BLOCK)).unwrap_or(0);
        let own = of.tensors().filter(|(_, t)| t.range.file == no);
        let inner = own.map(|(tensor, t)| Inner {
            tensor,
            pages: page.filled(&t.range),
            listed: false,
        });
        let mut inner: Vec<Inner> = inner.filter(|i| !i.pages.is_empty()).collect();
        inner.sort_by_key(|i| i.pages.start);
        let mut file = File {
            model,
            no,
            pages,
            words: vec![State::default(); blocks * BLOCK_WORDS],
            inner,
        };
        file.hide();
        file
    }

    /// Updates which pages are hidden, after a change of `Inner::listed`.
    fn hide(&mut self) {
        self.words.iter_mut().for_each(|word| word.hidden = 0);
        for inner in self.inner.iter().filter(|inner| !inner.listed) {
            for (at, mask) in masks(inner.pages) {
                self.words[at].hidden |= mask;
            }
        }
    }

    /// Applies the events for 64 pages. Adds the bytes of hidden pages that were read or evicted to
    /// `moved`, per tensor. `is_new` is set if all events are from after the start of the running
    /// query.
    fn apply(&mut self, word: &Word, is_new: bool, moved: &mut Vec<TableTraffic>, page_bytes: u64) {
        // Can't fail, because the eBPF map also consists of whole blocks.
        let Some(state) = self.words.get_mut(word.at) else {
            return;
        };
        let (before, known) = (state.in_ram, state.known);
        let after = (before | word.read) & !word.gone;
        state.in_ram = after;
        state.known |= word.read | word.gone;
        state.first = state.first & !word.read | word.first & word.read;
        // An event from after the start of the query is newer than its result. After an older
        // event, there may have been another one that was lost, so the result still counts.
        if is_new {
            state.open &= !(word.read | word.gone);
        }
        if (word.read | word.gone) & state.hidden == 0 {
            return;
        }
        let bytes = |pages: u64| u64::from(pages.count_ones()) * page_bytes;
        let here = PageRange {
            start: at_page(word.at),
            end: at_page(word.at + 1),
        };
        let from = self.inner.partition_point(|i| i.pages.end <= here.start);
        let inside = self.inner[from..]
            .iter()
            .take_while(|i| i.pages.start < here.end);
        for inner in inside.filter(|i| !i.listed) {
            let mask = mask_in(inner.pages, word.at);
            // A page that was evicted and read again counts in both numbers. If the previous state
            // of a page is unknown, only its events count.
            let read_bytes = bytes(word.read & mask);
            let gone_bytes = bytes(before & known & mask) + bytes(word.read & known & mask)
                - bytes(after & known & mask)
                + bytes(word.gone & !known & mask);
            if read_bytes == 0 && gone_bytes == 0 {
                continue;
            }
            match moved.last_mut().filter(|last| last.tensor == inner.tensor) {
                Some(last) => {
                    last.read_bytes += read_bytes;
                    last.gone_bytes += gone_bytes;
                }
                None => moved.push(TableTraffic {
                    tensor: inner.tensor,
                    read_bytes,
                    gone_bytes,
                }),
            }
        }
    }

    /// Groups the pages into runs of folios of the same size, without the hidden pages. `words`
    /// must be in ascending order.
    fn runs(&self, words: impl Iterator<Item = (usize, u64)>) -> Vec<PageRun> {
        let mut runs = Vec::new();
        // The folio that is being assembled.
        let mut unit: Option<PageRange> = None;
        for (at, pages) in words {
            let Some(state) = self.words.get(at) else {
                break;
            };
            let mut rest = pages;
            while rest != 0 {
                let from = rest.trailing_zeros();
                let side_by_side = (rest >> from).trailing_ones();
                let next = (state.first >> from >> 1).trailing_zeros() + 1;
                let count = side_by_side.min(next);
                let start = at_page(at) + u64::from(from);
                let end = start + u64::from(count);
                match &mut unit {
                    Some(unit) if unit.end == start && state.first >> from & 1 == 0 => {
                        unit.end = end;
                    }
                    _ => {
                        if let Some(whole) = unit.replace(PageRange { start, end }) {
                            self.tell(whole, &mut runs);
                        }
                    }
                }
                rest &= u64::MAX.checked_shl(from + count).unwrap_or(0);
            }
        }
        if let Some(whole) = unit {
            self.tell(whole, &mut runs);
        }
        runs
    }

    /// Adds a folio to the runs. After a lost event, the range may not be a valid folio. It is then
    /// split into aligned powers of two.
    fn tell(&self, unit: PageRange, runs: &mut Vec<PageRun>) {
        let mut at = unit.start;
        while at < unit.end {
            let size = at.trailing_zeros().min((unit.end - at).ilog2()).min(30);
            let next = at + (1 << size);
            self.listed(at..next.min(self.pages), size, runs);
            at = next;
        }
    }

    fn listed(&self, pages: std::ops::Range<u64>, size: u32, runs: &mut Vec<PageRun>) {
        let unit = u8::try_from(size).unwrap_or(0);
        let mut at = pages.start;
        while at < pages.end {
            let (word, bit) = (place(at / 64), at % 64);
            let hidden = self.words.get(word).map_or(0, |word| word.hidden) >> bit;
            let left = 64 - bit;
            if hidden & 1 == 1 {
                at += u64::from(hidden.trailing_ones());
                continue;
            }
            let end = (at + u64::from(hidden.trailing_zeros()).min(left)).min(pages.end);
            match runs.last_mut() {
                Some(last) if last.pages.end == at && last.unit == unit => last.pages.end = end,
                _ => runs.push(PageRun {
                    file: self.no,
                    pages: PageRange { start: at, end },
                    unit,
                }),
            }
            at = end;
        }
    }

    /// Returns the bits of a word that are past the end of the file. A folio can extend beyond it.
    fn behind(&self, at: usize) -> u64 {
        match self.pages.saturating_sub(at_page(at)) {
            left @ 0..64 => u64::MAX << left,
            _ => 0,
        }
    }
}

impl Cache {
    pub fn new(page: PageSize) -> Cache {
        Cache {
            page,
            models: 0,
            files: Vec::new(),
        }
    }

    /// Adds the files of a model after the existing ones. The state of their pages is unknown until
    /// they are queried.
    pub fn add(&mut self, model: &Model) {
        for (no, _) in (0..).zip(model.files()) {
            let file = File::new(self.models, FileNo(no), model, self.page);
            self.files.push(file);
        }
        self.models += 1;
    }

    /// Sets which tensors of a model are listed page by page.
    pub fn list(&mut self, model: usize, is_listed: impl Fn(TensorNo) -> bool) {
        for file in self.files.iter_mut().filter(|file| file.model == model) {
            let mut changed = false;
            for inner in &mut file.inner {
                let listed = is_listed(inner.tensor);
                changed |= inner.listed != listed;
                inner.listed = listed;
            }
            if changed {
                file.hide();
            }
        }
    }

    /// Stops listing the pages of this tensor.
    pub fn hide(&mut self, model: usize, tensor: TensorNo) {
        for file in self.files.iter_mut().filter(|file| file.model == model) {
            for inner in file.inner.iter_mut().filter(|i| i.tensor == tensor) {
                inner.listed = false;
            }
            file.hide();
        }
    }

    /// Applies the events of an interval and returns the changes for each model. `is_new` is set if
    /// the interval began after the start of the running query. `taken` doesn't contain files that
    /// were added after it was collected.
    pub fn apply(&mut self, taken: &Taken, is_new: bool) -> Vec<Moved> {
        let mut all = vec![Moved::default(); self.models];
        for (file, taken) in self.files.iter_mut().zip(&taken.files) {
            let (moved, words) = (&mut all[file.model], &taken.words);
            moved.by_others |= taken.added_by_others > 0;
            let once: u32 = words.iter().map(|word| word.read.count_ones()).sum();
            let again = taken.added.saturating_sub(once.into());
            moved.again_bytes += again * self.page.bytes();
            for word in words {
                file.apply(word, is_new, &mut moved.tables, self.page.bytes());
            }
            // Evicted pages are reported with the folio size that they had before.
            moved
                .read
                .extend(file.runs(words.iter().map(|word| (word.at, word.read))));
            moved
                .gone
                .extend(file.runs(words.iter().map(|word| (word.at, word.gone))));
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
            for inner in file.inner.iter().filter(|inner| !inner.listed) {
                let in_ram = |(at, mask): (usize, u64)| {
                    let word = file.words.get(at).map_or(0, |word: &State| word.in_ram);
                    u64::from((word & mask).count_ones())
                };
                let count: u64 = masks(inner.pages).map(in_ram).sum();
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
    pub fn ask(&mut self) -> Vec<BlockAt> {
        let mut blocks = Vec::new();
        for (no, file) in self.files.iter_mut().enumerate() {
            file.words.iter_mut().for_each(|word| word.open = u64::MAX);
            blocks.extend((0..file.pages.div_ceil(Pages::IN_BLOCK)).map(|block| (no, block)));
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
    pub fn compare(&mut self, answer: &[Block], last: bool) -> Compared {
        let mut result = Compared::default();
        for ((no, block), seen) in answer {
            let Some(file) = self.files.get_mut(*no) else {
                continue;
            };
            let (mut again, mut news) = (false, false);
            for (at, seen) in (place(*block) * BLOCK_WORDS..).zip(seen) {
                let behind = file.behind(at);
                let Some(state) = file.words.get_mut(at) else {
                    break;
                };
                // `mincore` doesn't report pages past the end of the file.
                let ram = seen.ram | seen.ready & behind;
                let agreed = !(ram ^ seen.present)
                    & !(ram ^ seen.ready)
                    & !(state.known & (state.in_ram ^ seen.present));
                let settled = if last {
                    state.open
                } else {
                    state.open & agreed
                };
                let there = (seen.present | ram) & settled;
                let differs = state.known & settled & (state.in_ram ^ there);
                result.differed += u64::from((differs & !behind).count_ones());
                news |= settled & !state.known != 0 || differs != 0;
                news |= there & (state.first ^ seen.first) != 0;
                state.in_ram = state.in_ram & !settled | there;
                state.first = state.first & !settled | seen.first & settled;
                state.known |= settled;
                state.open &= !settled;
                again |= state.open != 0;
            }
            if again {
                result.again.push((*no, *block));
            }
            if news && !result.news.contains(&file.model) {
                result.news.push(file.model);
            }
        }
        result
    }
}

fn place(number: u64) -> usize {
    usize::try_from(number).unwrap_or(usize::MAX)
}

/// Returns the number of the first page in a word.
fn at_page(word: usize) -> u64 {
    word as u64 * 64
}

/// Returns the bits of these pages in one word.
fn mask_in(pages: PageRange, word: usize) -> u64 {
    let bits = |page: u64| page.saturating_sub(at_page(word)).min(64);
    let below = |bits: u64| match bits {
        64 => u64::MAX,
        bits => (1 << bits) - 1,
    };
    below(bits(pages.end)) & !below(bits(pages.start))
}

/// Returns the words that contain these pages, with the bits of the pages in each.
fn masks(pages: PageRange) -> impl Iterator<Item = (usize, u64)> {
    let words = place(pages.start / 64)..place(pages.end.div_ceil(64));
    words.map(move |word| (word, mask_in(pages, word)))
}

#[cfg(test)]
pub mod tests {
    use std::collections::BTreeSet;

    use tt_model::{ModelFile, Table, TableEntry, TensorType};
    use tt_probe::InFile;

    use super::*;

    pub const PAGE: u64 = 4096;
    pub const TABLE: TensorNo = TensorNo(0);
    pub const MATRIX: TensorNo = TensorNo(1);
    pub const SCORES: TensorNo = TensorNo(2);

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
            file: FileNo(0),
            offset_bytes: ends[0],
            size_bytes: ends[1] - ends[0],
        };
        let table = Table {
            name: "Made up".to_owned(),
            architecture: "llama".to_owned(),
            files: vec![ModelFile {
                name: "made-up.gguf".to_owned(),
                size_bytes: 200 * PAGE,
            }],
            entries: names.into_iter().zip(ends.windows(2)).map(entry).collect(),
            experts_used: Vec::new(),
            value_experts_used: Vec::new(),
        };
        Model::new(table).unwrap()
    }

    fn cache() -> Cache {
        let mut cache = Cache::new(PageSize::new(PAGE).unwrap());
        cache.add(&model());
        cache
    }

    fn word(at: usize, read: u64, gone: u64, first: u64) -> Word {
        let (read, gone, first) = (read, gone, first & read);
        Word {
            at,
            read,
            gone,
            first,
        }
    }

    fn apply(cache: &mut Cache, words: &[Word]) -> Moved {
        let taken = Taken {
            files: vec![InFile {
                words: words.to_vec(),
                ..InFile::default()
            }],
            ..Taken::default()
        };
        cache.apply(&taken, true).remove(0)
    }

    /// Start page, end page (exclusive) and folio order of each run.
    fn tuples(runs: &[PageRun]) -> Vec<(u64, u64, u8)> {
        let one = |run: &PageRun| (run.pages.start, run.pages.end, run.unit);
        runs.iter().map(one).collect()
    }

    fn traffic(tables: &[TableTraffic]) -> Vec<(TensorNo, u64, u64)> {
        let one = |t: &TableTraffic| (t.tensor, t.read_bytes / PAGE, t.gone_bytes / PAGE);
        tables.iter().map(one).collect()
    }

    fn page_counts(tables: &[TableBytes]) -> Vec<(TensorNo, u64)> {
        tables.iter().map(|t| (t.tensor, t.bytes / PAGE)).collect()
    }

    #[test]
    fn only_shared_pages_and_listed_tensors_are_listed() {
        let mut cache = cache();
        let all = u64::MAX;
        let words = [word(0, all, 0, all), word(1, all, 0, all)];
        let moved = apply(&mut cache, &words);
        assert_eq!(tuples(&moved.read), [(0, 1, 0), (70, 71, 0)]);
        assert_eq!(traffic(&moved.tables), [(TABLE, 69, 0), (MATRIX, 57, 0)]);
        // A graph has shown that the matrix isn't read by row.
        cache.list(0, |tensor| tensor == MATRIX);
        let (pages, tables) = cache.in_ram(0);
        assert_eq!(tuples(&pages), [(0, 1, 0), (70, 128, 0)]);
        assert_eq!(page_counts(&tables), [(TABLE, 69)]);
        let moved = apply(&mut cache, &[word(1, 0, all, 0)]);
        assert_eq!(tuples(&moved.gone), [(70, 128, 0)]);
        assert_eq!(traffic(&moved.tables), [(TABLE, 0, 6)]);
    }

    #[test]
    fn repeated_reads_are_only_counted_in_again_bytes() {
        let mut cache = cache();
        let taken = Taken {
            files: vec![InFile {
                words: vec![word(0, 0b1111, 0b1000, 1)],
                added: 7,
                added_by_others: 0,
            }],
            ..Taken::default()
        };
        let moved = cache.apply(&taken, true).remove(0);
        assert_eq!(tuples(&moved.read), [(0, 1, 2)]);
        assert_eq!(traffic(&moved.tables), [(TABLE, 3, 1)]);
        assert_eq!(moved.again_bytes, 3 * PAGE);
    }

    #[test]
    fn folio_sizes_are_derived_from_the_first_pages() {
        let mut cache = cache();
        cache.list(0, |_| true);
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
            let words: Vec<Word> = words
                .map(|(at, read, first)| word(at, read, 0, first))
                .collect();
            assert_eq!(tuples(&apply(&mut cache, &words).read), runs, "{words:?}");
            // Evicting the pages gives the same runs.
            let gone: Vec<Word> = words.iter().map(|w| word(w.at, 0, w.read, 0)).collect();
            assert_eq!(tuples(&apply(&mut cache, &gone).gone), runs, "{gone:?}");
        }
        // The pages of the embedding table are hidden, but the folio size of the others is still
        // correct.
        cache.list(0, |tensor| tensor != TABLE);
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
        for (before, read, gone, (came, left)) in table {
            let mut cache = cache();
            let blocks = cache.ask();
            let ram = u64::from(before) << 5;
            let mut answer = [Seen::default(); BLOCK_WORDS];
            (answer[0].ram, answer[0].present, answer[0].ready) = (ram, ram, ram);
            cache.compare(&[(blocks[0], answer)], false);
            let moved = apply(&mut cache, &[word(0, read << 5, gone << 5, 0)]);
            let expected = Vec::from_iter((came + left > 0).then_some((TABLE, came, left)));
            assert_eq!(traffic(&moved.tables), expected, "{before} {read} {gone}");
            let (_, tables) = cache.in_ram(0);
            let after = u64::from(before) + came - left;
            assert_eq!(page_counts(&tables).first().map_or(0, |t| t.1), after);
        }
    }

    /// Query result for the only block, with these pages in word 1 and no others.
    fn query_result(ram: u64, present: u64, ready: u64, first: u64) -> Vec<Block> {
        let mut seen = [Seen::default(); BLOCK_WORDS];
        seen[1] = Seen {
            ram,
            present,
            ready,
            first,
        };
        vec![((0, 0), seen)]
    }

    #[test]
    fn query_result_is_used_if_all_sources_agree() {
        let mut cache = cache();
        cache.list(0, |_| true);
        assert_eq!(cache.ask(), [(0, 0)]);
        // Page 65 is still being read.
        let result = cache.compare(&query_result(0b01, 0b11, 0b01, 0b11), false);
        assert_eq!(result.again, [(0, 0)]);
        // The read has finished. All other pages were settled by the first result.
        let result = cache.compare(&query_result(0b11, 0b11, 0b11, 0b11), false);
        assert_eq!((result.again.len(), result.differed), (0, 0));
        assert_eq!(tuples(&cache.in_ram(0).0), [(64, 66, 0)]);
        // The same result again changes nothing.
        cache.ask();
        let result = cache.compare(&query_result(0b11, 0b11, 0b11, 0b11), false);
        assert_eq!(result, Compared::default());
        // The kernel has merged the two pages into one folio without raising an event.
        cache.ask();
        let result = cache.compare(&query_result(0b11, 0b11, 0b11, 0b01), false);
        assert_eq!((result.news, result.differed), (vec![0], 0));
        assert_eq!(tuples(&cache.in_ram(0).0), [(64, 66, 1)]);
    }

    #[test]
    fn events_after_the_query_started_override_its_result() {
        let mut cache = cache();
        cache.list(0, |_| true);
        cache.ask();
        apply(&mut cache, &[word(1, 0b10, 0, 0b10)]);
        // The result is older than the event.
        let result = cache.compare(&query_result(0b01, 0b01, 0b01, 0b01), false);
        assert_eq!((result.again.len(), result.differed), (0, 0));
        assert_eq!(tuples(&cache.in_ram(0).0), [(64, 66, 0)]);
    }

    #[test]
    fn lost_event_is_detected_and_corrected() {
        let mut cache = cache();
        cache.list(0, |_| true);
        cache.ask();
        cache.compare(&query_result(0b11, 0b11, 0b11, 0b11), false);
        cache.ask();
        let answer = query_result(0b10, 0b10, 0b10, 0b10);
        // The event may still arrive, so the page is queried again.
        let result = cache.compare(&answer, false);
        assert_eq!((result.again.len(), result.differed), (1, 0));
        let result = cache.compare(&answer, true);
        assert_eq!((result.again.len(), result.differed), (0, 1));
        assert_eq!(result.news, [0]);
        assert_eq!(tuples(&cache.in_ram(0).0), [(65, 66, 0)]);
    }

    #[test]
    fn files_of_a_new_model_are_added_after_the_existing_ones() {
        let mut cache = cache();
        cache.list(0, |_| true);
        assert_eq!(cache.ask(), [(0, 0)]);
        cache.add(&model());
        // This interval was collected before that, so it only contains one file.
        let page = |bit: u32| InFile {
            words: vec![word(1, 1 << bit, 0, 1 << bit)],
            ..InFile::default()
        };
        let mut taken = Taken {
            files: vec![page(3)],
            ..Taken::default()
        };
        let read = |moved: &[Moved]| -> Vec<_> { moved.iter().map(|m| tuples(&m.read)).collect() };
        let moved = cache.apply(&taken, true);
        assert_eq!(read(&moved), [vec![(67, 68, 0)], vec![]]);
        assert!(moved[1].is_nothing());
        // The same goes for the result of the running query.
        let result = cache.compare(&query_result(0b1001, 0b1001, 0b1001, 0b1001), false);
        assert_eq!((result.news, result.again), (vec![0], vec![]));
        assert_eq!(tuples(&cache.in_ram(1).0), []);

        cache.list(1, |_| true);
        taken.files.push(page(4));
        let moved = cache.apply(&taken, true);
        assert_eq!(read(&moved), [vec![(67, 68, 0)], vec![(68, 69, 0)]]);
        assert_eq!(cache.ask(), [(0, 0), (1, 0)]);
        assert_eq!(tuples(&cache.in_ram(0).0), [(64, 65, 0), (67, 68, 0)]);
        assert_eq!(tuples(&cache.in_ram(1).0), [(68, 69, 0)]);
    }

    #[test]
    fn folio_can_extend_past_the_end_of_the_file() {
        let mut cache = cache();
        cache.list(0, |_| true);
        let blocks = cache.ask();
        let mut answer = [Seen::default(); BLOCK_WORDS];
        // The last word has eight pages of the file. `mincore` doesn't report the others.
        answer[3] = Seen {
            ram: 0xff,
            present: u64::MAX,
            ready: u64::MAX,
            first: 1,
        };
        let result = cache.compare(&[(blocks[0], answer)], false);
        assert_eq!((result.again.len(), result.differed), (0, 0));
        assert_eq!(tuples(&cache.in_ram(0).0), [(192, 200, 6)]);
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
        cache.list(0, |tensor| tensor == SCORES);
        cache.ask();
        cache.compare(&query_result(0, 0, 0, 0), false);
        let mut listed: BTreeSet<u64> = BTreeSet::new();
        let mut counted = [0u64; 3];
        for round in 0..500 {
            // Each bit is set with a probability of 1/4.
            let mut words: Vec<Word> = Vec::new();
            for at in 0..4 {
                let (read, gone) = (random() & random(), random() & random());
                words.push(word(at, read, gone, random()));
            }
            let moved = apply(&mut cache, &words);
            for run in &moved.read {
                listed.extend(run.pages.start..run.pages.end);
            }
            for run in &moved.gone {
                (run.pages.start..run.pages.end).for_each(|page| _ = listed.remove(&page));
            }
            for (tensor, read, gone) in traffic(&moved.tables) {
                let count = &mut counted[place(u64::from(tensor.0))];
                *count = *count + read - gone;
            }
            let (pages, tables) = cache.in_ram(0);
            let now = pages.iter().flat_map(|run| run.pages.start..run.pages.end);
            assert!(now.eq(listed.iter().copied()), "round {round}");
            let mut now = [0; 3];
            for (tensor, pages) in page_counts(&tables) {
                now[place(u64::from(tensor.0))] = pages;
            }
            assert_eq!(now, counted, "round {round}");
        }
        assert!(!listed.is_empty() && counted[0] > 0 && counted[1] > 0);
    }
}
