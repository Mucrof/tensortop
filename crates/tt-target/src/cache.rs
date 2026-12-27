//! Which pages of the model files are in RAM. The kernel's events and its answers are joined here,
//! and told in the words of the session.
//!
//! "In RAM" is said here of every page that the kernel's table holds, also while its bytes are still
//! on their way, because that is what the events tell.
//!
//! Which rows of a table were read is the text itself. So a page that lies wholly in one tensor is
//! listed only when it is known that the engine does not read this tensor by row. Of all others the
//! bytes are counted. A page with bytes of two tensors is always listed.

use tt_model::{FileNo, Model, PageRange, PageSize, TensorNo};
use tt_probe::{Pages, Taken, Word};
use tt_session::{PageRun, TableBytes, TableTraffic};

/// The kernel answers for so many words of 64 pages at once.
const BLOCK_WORDS: usize = 64;
const _: () = assert!(
    Pages::IN_BLOCK == 64 * BLOCK_WORDS as u64,
    "a block has 64 words"
);

/// What is known about 64 pages that lie side by side.
#[derive(Clone, Copy, Default)]
struct State {
    in_ram: u64,
    /// An event or an answer has told something about the page.
    known: u64,
    /// The page is the first of the unit in which the kernel keeps it. It holds for pages in RAM.
    first: u64,
    /// Only counted, never listed.
    hidden: u64,
    /// No answer to the running question counts for the page yet.
    open: u64,
}

/// One file of a model.
struct File {
    /// The place of its model among those that are followed.
    model: usize,
    no: FileNo,
    pages: u64,
    /// Whole blocks, so the last ones can lie behind the end of the file.
    words: Vec<State>,
    /// The pages that hold nothing but one tensor, in ascending order.
    inner: Vec<Inner>,
}

struct Inner {
    tensor: TensorNo,
    pages: PageRange,
    listed: bool,
}

/// What a question found out about 64 pages.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct Seen {
    /// `mincore`: the page is in RAM with its bytes.
    pub ram: u64,
    /// The kernel's table holds the page.
    pub present: u64,
    /// And its bytes have arrived.
    pub ready: u64,
    pub first: u64,
}

/// The place of a file among all files that are followed, and the number of 4,096 pages in it.
pub type BlockAt = (usize, u64);

/// The answer about one block.
pub type Block = (BlockAt, [Seen; BLOCK_WORDS]);

/// What a comparison with an answer has shown.
#[derive(Clone, PartialEq, Eq, Default, Debug)]
pub struct Compared {
    /// The blocks with pages that have to be asked for again.
    pub again: Vec<BlockAt>,
    /// How many pages the events were wrong about. They are right now.
    pub differed: u64,
    /// The models about which something is known that was not known before.
    pub news: Vec<usize>,
}

/// What a period did to the files of one model.
#[derive(Clone, PartialEq, Eq, Default, Debug)]
pub struct Moved {
    pub read: Vec<PageRun>,
    pub gone: Vec<PageRun>,
    pub tables: Vec<TableTraffic>,
    /// What was read of pages that had been read before in the same period.
    pub again_bytes: u64,
    /// Another process than the engine has added some of the pages.
    pub by_others: bool,
}

impl Moved {
    pub fn is_nothing(&self) -> bool {
        self.read.is_empty() && self.gone.is_empty() && self.tables.is_empty()
    }
}

/// The pages of all model files that are followed.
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

    /// Marks the pages that are only counted.
    fn hide(&mut self) {
        self.words.iter_mut().for_each(|word| word.hidden = 0);
        for inner in self.inner.iter().filter(|inner| !inner.listed) {
            for (at, mask) in masks(inner.pages) {
                self.words[at].hidden |= mask;
            }
        }
    }

    /// Notes what happened to 64 pages, and gives how many of the hidden ones came and left for each
    /// tensor. `is_new` says that all of it has happened since the question.
    fn apply(&mut self, word: &Word, is_new: bool, moved: &mut Vec<TableTraffic>, page_bytes: u64) {
        // The array of the kernel has room for whole blocks, and so has this one.
        let Some(state) = self.words.get_mut(word.at) else {
            return;
        };
        let (before, known) = (state.in_ram, state.known);
        let after = (before | word.read) & !word.gone;
        state.in_ram = after;
        state.known |= word.read | word.gone;
        state.first = state.first & !word.read | word.first & word.read;
        // Of what has happened since the question the events know better than any answer. After an
        // older one, another can have come that was lost, and then the answer knows better.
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
            // A page that left and came back within the period counts in both numbers. How it was
            // before is not known of a page that nobody has told anything about.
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

    /// These pages as runs of units of the same size, without those that are hidden. The words have
    /// to be in ascending order.
    fn runs(&self, words: impl Iterator<Item = (usize, u64)>) -> Vec<PageRun> {
        let mut runs = Vec::new();
        // The unit that is being put together.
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

    /// Adds a unit to the runs. An event that nobody saw can leave pages that are no unit. They are
    /// cut into parts that could be some.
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

    /// The pages of a word that lie behind the end of the file. A unit can reach there.
    fn behind(&self, at: usize) -> u64 {
        match self.pages.saturating_sub(at_page(at)) {
            left @ 0..64 => u64::MAX << left,
            _ => 0,
        }
    }
}

impl Cache {
    /// No model is followed yet.
    pub fn new(page: PageSize) -> Cache {
        Cache {
            page,
            models: 0,
            files: Vec::new(),
        }
    }

    /// All files of this model are followed as well, behind those of the others. Nothing is known about
    /// them yet.
    pub fn add(&mut self, model: &Model) {
        for (no, _) in (0..).zip(model.files()) {
            let file = File::new(self.models, FileNo(no), model, self.page);
            self.files.push(file);
        }
        self.models += 1;
    }

    /// From here on, exactly those tensors of this model are listed that are named here.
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

    /// From here on this tensor is not listed.
    pub fn hide(&mut self, model: usize, tensor: TensorNo) {
        for file in self.files.iter_mut().filter(|file| file.model == model) {
            for inner in file.inner.iter_mut().filter(|i| i.tensor == tensor) {
                inner.listed = false;
            }
            file.hide();
        }
    }

    /// Takes in a period, and says for each model what it did. `is_new` says that it began after the
    /// question whose answer is still to come. A period says nothing about files that were added after
    /// it was taken.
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
            // The units of pages that have gone are those in which they were before.
            moved
                .read
                .extend(file.runs(words.iter().map(|word| (word.at, word.read))));
            moved
                .gone
                .extend(file.runs(words.iter().map(|word| (word.at, word.gone))));
        }
        all
    }

    /// Everything of a model that is in RAM.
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

    /// Begins a question about all pages. It names the blocks to ask for.
    pub fn ask(&mut self) -> Vec<BlockAt> {
        let mut blocks = Vec::new();
        for (no, file) in self.files.iter_mut().enumerate() {
            file.words.iter_mut().for_each(|word| word.open = u64::MAX);
            blocks.extend((0..file.pages.div_ceil(Pages::IN_BLOCK)).map(|block| (no, block)));
        }
        blocks
    }

    /// Compares an answer with the events. All periods that had begun before the answer was
    /// complete have to be here. It counts for a page to which nothing has happened since the
    /// question, and only when everybody agrees: `mincore`, the kernel's table, and what is known.
    /// For the others, these differences pass by themselves:
    ///
    /// - The page is there, and its bytes are not. Then `mincore` says no and the table yes.
    /// - The event of its removal comes shortly before the removal. Then both say yes, the events no.
    /// - The page is there, and its event is still to come. Then the table says yes, the events no.
    ///
    /// With `last` nothing stays open. What differs then is an event that was lost, and the answer is
    /// right.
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
                // `mincore` does not know pages behind the end.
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

/// The first page of a word.
fn at_page(word: usize) -> u64 {
    word as u64 * 64
}

/// The bits of these pages in one word.
fn mask_in(pages: PageRange, word: usize) -> u64 {
    let bits = |page: u64| page.saturating_sub(at_page(word)).min(64);
    let below = |bits: u64| match bits {
        64 => u64::MAX,
        bits => (1 << bits) - 1,
    };
    below(bits(pages.end)) & !below(bits(pages.start))
}

/// The words that hold these pages, each with their bits.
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

    /// A file of 200 pages with three tensors. For itself the first one has the pages 1 to 69, the
    /// second 71 to 129, the third 131 to 199. The pages 0, 70 and 130 belong to two.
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

    /// First page, page behind the last one, unit.
    fn plain(runs: &[PageRun]) -> Vec<(u64, u64, u8)> {
        let one = |run: &PageRun| (run.pages.start, run.pages.end, run.unit);
        runs.iter().map(one).collect()
    }

    fn traffic(tables: &[TableTraffic]) -> Vec<(TensorNo, u64, u64)> {
        let one = |t: &TableTraffic| (t.tensor, t.read_bytes / PAGE, t.gone_bytes / PAGE);
        tables.iter().map(one).collect()
    }

    fn bytes(tables: &[TableBytes]) -> Vec<(TensorNo, u64)> {
        tables.iter().map(|t| (t.tensor, t.bytes / PAGE)).collect()
    }

    #[test]
    fn a_page_is_listed_when_its_tensor_is_or_when_it_has_two() {
        let mut cache = cache();
        let all = u64::MAX;
        let words = [word(0, all, 0, all), word(1, all, 0, all)];
        let moved = apply(&mut cache, &words);
        assert_eq!(plain(&moved.read), [(0, 1, 0), (70, 71, 0)]);
        assert_eq!(traffic(&moved.tables), [(TABLE, 69, 0), (MATRIX, 57, 0)]);
        // A list has named the matrix.
        cache.list(0, |tensor| tensor == MATRIX);
        let (pages, tables) = cache.in_ram(0);
        assert_eq!(plain(&pages), [(0, 1, 0), (70, 128, 0)]);
        assert_eq!(bytes(&tables), [(TABLE, 69)]);
        let moved = apply(&mut cache, &[word(1, 0, all, 0)]);
        assert_eq!(plain(&moved.gone), [(70, 128, 0)]);
        assert_eq!(traffic(&moved.tables), [(TABLE, 0, 6)]);
    }

    #[test]
    fn a_page_that_comes_twice_is_listed_once_and_its_bytes_are_counted() {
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
        assert_eq!(plain(&moved.read), [(0, 1, 2)]);
        assert_eq!(traffic(&moved.tables), [(TABLE, 3, 1)]);
        assert_eq!(moved.again_bytes, 3 * PAGE);
    }

    #[test]
    fn a_unit_is_told_by_its_size() {
        let mut cache = cache();
        cache.list(0, |_| true);
        let all = u64::MAX;
        // Which pages were read, the first pages of units, and the runs.
        let table = [
            // One unit in both words.
            (vec![(0, all, 1), (1, all, 0)], vec![(0, 128, 7)]),
            // Two of them, and one of 64.
            (
                vec![(0, all, 1 | 1 << 32), (1, all, 1)],
                vec![(0, 64, 5), (64, 128, 6)],
            ),
            // Four side by side, each of its own, then one of four.
            (vec![(0, 0xff, 0b1_1111)], vec![(0, 4, 0), (4, 8, 2)]),
            // A gap ends a unit, although nobody said that a new one begins.
            (vec![(0, 0b1111_0011, 1)], vec![(0, 2, 1), (4, 8, 2)]),
            // Seven pages are no unit. They are told as those that could be.
            (
                vec![(0, 0b1111_1110, 0)],
                vec![(1, 2, 0), (2, 4, 1), (4, 8, 2)],
            ),
            // The file ends within the unit.
            (vec![(3, all, 1)], vec![(192, 200, 6)]),
        ];
        for (words, runs) in table {
            let words = words.into_iter();
            let words: Vec<Word> = words
                .map(|(at, read, first)| word(at, read, 0, first))
                .collect();
            assert_eq!(plain(&apply(&mut cache, &words).read), runs, "{words:?}");
            // A unit leaves as it was.
            let gone: Vec<Word> = words.iter().map(|w| word(w.at, 0, w.read, 0)).collect();
            assert_eq!(plain(&apply(&mut cache, &gone).gone), runs, "{gone:?}");
        }
        // The pages of the table are not told, but the size of the unit is.
        cache.list(0, |tensor| tensor != TABLE);
        let words = [word(0, all, 0, 1), word(1, all, 0, 0)];
        assert_eq!(
            plain(&apply(&mut cache, &words).read),
            [(0, 1, 7), (70, 128, 7)]
        );
    }

    #[test]
    fn what_was_there_and_what_came_less_what_left_is_there() {
        // Whether the page was there, came, left at last; then the pages that came and that left.
        let table = [
            (false, 1, 0, (1, 0)),
            (false, 1, 1, (1, 1)),
            // Its coming was lost.
            (false, 0, 1, (0, 0)),
            (true, 0, 1, (0, 1)),
            // It left and came back.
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
            assert_eq!(bytes(&tables).first().map_or(0, |t| t.1), after);
        }
    }

    /// The answer about the one block. The pages of word 1 are given, no others are there.
    fn seen(ram: u64, present: u64, ready: u64, first: u64) -> Vec<Block> {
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
    fn an_answer_counts_when_all_agree() {
        let mut cache = cache();
        cache.list(0, |_| true);
        assert_eq!(cache.ask(), [(0, 0)]);
        // The bytes of page 65 are on their way.
        let result = cache.compare(&seen(0b01, 0b11, 0b01, 0b11), false);
        assert_eq!(result.again, [(0, 0)]);
        // Then they are there. The first question has settled all the others.
        let result = cache.compare(&seen(0b11, 0b11, 0b11, 0b11), false);
        assert_eq!((result.again.len(), result.differed), (0, 0));
        assert_eq!(plain(&cache.in_ram(0).0), [(64, 66, 0)]);
        // The same answer once more tells nothing new.
        cache.ask();
        let result = cache.compare(&seen(0b11, 0b11, 0b11, 0b11), false);
        assert_eq!(result, Compared::default());
        // The kernel has joined the two pages without an event.
        cache.ask();
        let result = cache.compare(&seen(0b11, 0b11, 0b11, 0b01), false);
        assert_eq!((result.news, result.differed), (vec![0], 0));
        assert_eq!(plain(&cache.in_ram(0).0), [(64, 66, 1)]);
    }

    #[test]
    fn events_since_the_question_count_more_than_the_answer() {
        let mut cache = cache();
        cache.list(0, |_| true);
        cache.ask();
        apply(&mut cache, &[word(1, 0b10, 0, 0b10)]);
        // The answer is older than the event.
        let result = cache.compare(&seen(0b01, 0b01, 0b01, 0b01), false);
        assert_eq!((result.again.len(), result.differed), (0, 0));
        assert_eq!(plain(&cache.in_ram(0).0), [(64, 66, 0)]);
    }

    #[test]
    fn a_lost_event_is_noticed_and_repaired() {
        let mut cache = cache();
        cache.list(0, |_| true);
        cache.ask();
        cache.compare(&seen(0b11, 0b11, 0b11, 0b11), false);
        cache.ask();
        let answer = seen(0b10, 0b10, 0b10, 0b10);
        // An event can come a moment later, so the page is asked for again.
        let result = cache.compare(&answer, false);
        assert_eq!((result.again.len(), result.differed), (1, 0));
        let result = cache.compare(&answer, true);
        assert_eq!((result.again.len(), result.differed), (0, 1));
        assert_eq!(result.news, [0]);
        assert_eq!(plain(&cache.in_ram(0).0), [(65, 66, 0)]);
    }

    #[test]
    fn a_model_that_comes_later_has_the_files_behind_the_others() {
        let mut cache = cache();
        cache.list(0, |_| true);
        assert_eq!(cache.ask(), [(0, 0)]);
        cache.add(&model());
        // This period was taken before, so it has one file only.
        let page = |bit: u32| InFile {
            words: vec![word(1, 1 << bit, 0, 1 << bit)],
            ..InFile::default()
        };
        let mut taken = Taken {
            files: vec![page(3)],
            ..Taken::default()
        };
        let read = |moved: &[Moved]| -> Vec<_> { moved.iter().map(|m| plain(&m.read)).collect() };
        let moved = cache.apply(&taken, true);
        assert_eq!(read(&moved), [vec![(67, 68, 0)], vec![]]);
        assert!(moved[1].is_nothing());
        // So has the answer to the question from before.
        let result = cache.compare(&seen(0b1001, 0b1001, 0b1001, 0b1001), false);
        assert_eq!((result.news, result.again), (vec![0], vec![]));
        assert_eq!(plain(&cache.in_ram(1).0), []);

        cache.list(1, |_| true);
        taken.files.push(page(4));
        let moved = cache.apply(&taken, true);
        assert_eq!(read(&moved), [vec![(67, 68, 0)], vec![(68, 69, 0)]]);
        assert_eq!(cache.ask(), [(0, 0), (1, 0)]);
        assert_eq!(plain(&cache.in_ram(0).0), [(64, 65, 0), (67, 68, 0)]);
        assert_eq!(plain(&cache.in_ram(1).0), [(68, 69, 0)]);
    }

    #[test]
    fn a_unit_can_reach_behind_the_end_of_the_file() {
        let mut cache = cache();
        cache.list(0, |_| true);
        let blocks = cache.ask();
        let mut answer = [Seen::default(); BLOCK_WORDS];
        // The file has eight pages in its last word, and `mincore` knows no others.
        answer[3] = Seen {
            ram: 0xff,
            present: u64::MAX,
            ready: u64::MAX,
            first: 1,
        };
        let result = cache.compare(&[(blocks[0], answer)], false);
        assert_eq!((result.again.len(), result.differed), (0, 0));
        assert_eq!(plain(&cache.in_ram(0).0), [(192, 200, 6)]);
    }

    /// Whoever keeps a list of what is told knows at any time what is in RAM.
    #[test]
    fn the_told_periods_lead_to_the_told_state() {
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
        cache.compare(&seen(0, 0, 0, 0), false);
        let mut listed: BTreeSet<u64> = BTreeSet::new();
        let mut counted = [0u64; 3];
        for round in 0..500 {
            // Each bit is set in a quarter of the cases.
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
            for (tensor, pages) in bytes(&tables) {
                now[place(u64::from(tensor.0))] = pages;
            }
            assert_eq!(now, counted, "round {round}");
        }
        assert!(!listed.is_empty() && counted[0] > 0 && counted[1] > 0);
    }
}
