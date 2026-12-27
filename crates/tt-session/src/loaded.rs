//! One model: its work lists, its passes, and what is in RAM of it. All of it can be asked for as it
//! was after an earlier line, back to a line before which the past is forgotten. It stays when the
//! engine gives the model back and loads it again.

use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use tt_model::{Model, TensorNo};

use crate::list::{COPY, EXPERTS, List, ONLY_PLACED, ROWS, WHOLE, at};
use crate::numbers::place;
use crate::passes::Passes;
use crate::past::{Line, Past};
use crate::periods::{Moved, PassOf, Period, Periods};
use crate::places::Places;
use crate::ram::{Pages, Ram, in_order};
use crate::{DiskPeriod, Home, InRam, ModelNo, PageRun, PassNo, Presence, SchedulerNo, Time};

/// What is in RAM of a copy.
#[derive(Clone, PartialEq, Eq, Default, Debug)]
pub(crate) enum InCopy {
    /// Nobody has looked for it.
    #[default]
    NotKnown,
    These(Box<[(u64, u64)]>),
    /// So many bytes of a table. Which ones says which rows were read, so nobody tells it.
    SoMany(u64),
}

/// What is known about one tensor.
#[derive(Default, Debug)]
pub(crate) struct Known {
    pub own: Past<Own>,
    pub copy: Past<InCopy>,
    /// What a list has named: the tensor, and rows of it.
    is_named: bool,
    by_row: bool,
    /// Somebody has told of a copy of it since the model came.
    has_copy: bool,
}

/// What is told about the pages that hold nothing but one tensor.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub(crate) struct Own {
    /// They are not listed. Which of them are in RAM would say which rows were read, or nobody knows
    /// yet how the tensor is read.
    pub is_counted: bool,
    /// So many bytes of those that are not listed are in RAM.
    pub bytes: u64,
}

/// Something that a newer value has replaced. It is there only for questions about the past.
#[derive(Clone, Copy, Debug)]
enum Old {
    Block(u32),
    Own(usize),
    Copy(usize),
}

/// The passes of one scheduler over the model.
#[derive(Debug)]
pub(crate) struct Stream {
    pub scheduler: SchedulerNo,
    /// The line of its first list.
    pub line: Line,
    /// The size of the tensors that its largest list names.
    pub most_bytes: u64,
    /// So many passes of all schedulers had begun when its last one had.
    pub begun: Option<u64>,
    /// So many of its passes have begun since a pass of the main scheduler, which is named as in
    /// `begun`.
    in_a_row: (Option<u64>, u32),
    pub passes: Passes,
}

/// A scheduler that reads less than the main one works for it, as that of a prediction head does.
/// But no helper has more passes than these before the next one of the main scheduler.
const MOST_OF_A_HELPER: u32 = 64;

#[derive(Debug)]
pub(crate) struct Loaded {
    pub model: Model,
    pub places: Places,
    pub read_ahead_bytes: Option<u64>,
    pub line: Line,
    pub presence: Presence,
    /// Since when that is so.
    pub since: Time,
    /// The line and the time at which it last went away or was loaded again. A pass that began before
    /// cannot run any more, and no list from before says where the engine reads it now.
    pub left: (Line, Time),
    /// The models that the engine had at the same time at some moment.
    pub met: BTreeSet<ModelNo>,
    /// So many passes of all schedulers had begun when `presence` changed last.
    pub begun: u64,
    pub lists: Vec<List>,
    pub streams: Vec<Stream>,
    /// The place of the scheduler whose passes count.
    pub main: usize,
    /// It works for another model, of which more is read.
    pub helps: bool,
    /// How much the scheduler reads that reads most of it, and the line of its first list.
    rank: Option<Rank>,
    pub tensors: Vec<Known>,
    /// For every tensor how the engine reads it now, and from where. For each way, the latest list that
    /// names it counts. Where none does, it is noted where the tensor was seen. A pass keeps the one of
    /// its time.
    pub ways: Arc<[u16]>,
    /// The list that was told or used last. None before the first one since the model came.
    named: Option<usize>,
    pub ram: Ram,
    /// The pages that the last look only counted, in ascending order.
    counted: Vec<(u32, u32)>,
    /// The first line that told everything that is in RAM.
    pub told_ram: Option<Line>,
    /// The first line that told the unit of any page.
    pub told_units: Option<Line>,
    pub periods: Periods,
    /// When the last period ended.
    watched: Time,
    /// Each with the line that replaced it, oldest first.
    old: VecDeque<(Line, Old)>,
    old_bytes: usize,
    /// Nothing is known any more about how it was before this line.
    pub forgotten: Line,
    /// The last time at which a pass began or ended, and since when no pause was longer than some
    /// seconds. None before the first pass since the model came.
    pub sign: Option<Sign>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Sign {
    pub last: u64,
    pub since: u64,
}

/// Bytes read and dropped twice over would not fit into a sum. No disk is so fast.
const MOST_BYTES: u64 = 1 << 50;
/// Every pass of a period is told all the others.
const MOST_PASSES: usize = 1_000;

/// An answer of a query that fits this model.
pub(crate) struct Look {
    pages: Vec<Pages>,
    copies: BTreeMap<usize, Vec<(u64, u64)>>,
    hidden: BTreeMap<usize, u64>,
}

/// What is read most comes first. Of two schedulers that read as much it is the one whose list came
/// first.
pub(crate) type Rank = (Reverse<u64>, Line);

impl Stream {
    pub(crate) fn new(scheduler: SchedulerNo, line: Line) -> Stream {
        Stream {
            scheduler,
            line,
            most_bytes: 0,
            begun: None,
            in_a_row: (None, 0),
            passes: Passes::default(),
        }
    }
}

impl Loaded {
    pub(crate) fn new(model: Model, places: Places, line: Line, at: Time, begun: u64) -> Loaded {
        Loaded {
            ram: Ram::new(places.pages(), places.page_bytes),
            tensors: places.tensors.iter().map(|_| Known::default()).collect(),
            ways: places.tensors.iter().map(|_| 0).collect(),
            model,
            places,
            read_ahead_bytes: None,
            line,
            presence: Presence::Loaded,
            since: at,
            left: (0, Time(0)),
            met: BTreeSet::new(),
            begun,
            lists: Vec::new(),
            streams: Vec::new(),
            main: 0,
            helps: false,
            rank: None,
            named: None,
            counted: Vec::new(),
            told_ram: None,
            told_units: None,
            periods: Periods::default(),
            watched: Time(0),
            old: VecDeque::new(),
            old_bytes: 0,
            forgotten: 0,
            sign: None,
        }
    }

    /// The passes that the numbers count.
    pub(crate) fn passes(&self) -> Option<&Passes> {
        self.streams.get(self.main).map(|stream| &stream.passes)
    }

    pub(crate) fn rank(&self) -> Option<Rank> {
        self.rank
    }

    /// The size of the tensors that its largest list names.
    pub(crate) fn most_bytes(&self) -> u64 {
        self.rank.map_or(0, |(Reverse(bytes), _)| bytes)
    }

    /// A list of this scheduler names so many bytes. Says whether no list of the model has ever named
    /// more.
    pub(crate) fn names(&mut self, stream: usize, bytes: u64) -> bool {
        let Some(stream) = self.streams.get_mut(stream) else {
            return false;
        };
        stream.most_bytes = stream.most_bytes.max(bytes);
        let rank = Some((Reverse(stream.most_bytes), stream.line));
        let is_first = self.rank.is_none() || rank < self.rank;
        if is_first {
            self.rank = rank;
        }
        is_first
    }

    /// Whether it works for another model.
    pub(crate) fn say_helps(&mut self, helps: bool) {
        if self.helps != helps {
            self.helps = helps;
            for stream in &mut self.streams {
                stream.passes.say_helpers(helps);
            }
        }
    }

    /// How many passes of all schedulers had begun when the last one did that is no helper of this
    /// scheduler: one of its own, or one of the main scheduler. What ran before the model came did not
    /// help it.
    pub(crate) fn begun_before(&self, stream: usize) -> u64 {
        let begun = |stream: usize| self.streams.get(stream)?.begun;
        let last = begun(stream).max(begun(self.main));
        last.map_or(self.begun, |last| last.max(self.begun))
    }

    /// Decides whose passes count, when one of this scheduler begins.
    ///
    /// An engine can make a new context over the same model and never come back to the old one, as
    /// `llama-bench` does for every test. The new one has a scheduler of its own, whose passes would
    /// be taken for those of a helper. So it takes the place of the main one.
    pub(crate) fn choose_main(&mut self, stream: usize) {
        let main = self.streams.get(self.main);
        let (last, most_bytes) = main.map_or((None, 0), |main| (main.begun, main.most_bytes));
        let Some(this) = self.streams.get_mut(stream) else {
            return;
        };
        if stream != self.main && last.is_some() {
            if this.in_a_row.0 != last {
                this.in_a_row = (last, 0);
            }
            this.in_a_row.1 += 1;
            let enough = match this.most_bytes.cmp(&most_bytes) {
                Ordering::Greater => 1,
                // Two contexts that read as much can work in turns.
                Ordering::Equal => 2,
                Ordering::Less => MOST_OF_A_HELPER + 1,
            };
            if this.in_a_row.1 < enough {
                return;
            }
        }
        self.main = stream;
    }

    /// The engine loads the model, has loaded it, or gives it back. `begun` passes of all schedulers
    /// have begun so far.
    pub(crate) fn becomes(&mut self, line: Line, presence: Presence, at: Time, begun: u64) {
        (self.presence, self.since, self.begun) = (presence, at, begun);
        if presence == Presence::Loaded {
            return;
        }
        // Its memory is given back, and the next load can put everything elsewhere.
        self.left = (line, at);
        self.sign = None;
        self.named = None;
        self.ways = self.ways.iter().map(|_| 0).collect();
        for tensor in 0..self.tensors.len() {
            self.tensors[tensor].has_copy = false;
            self.tell_copy(line, tensor, InCopy::NotKnown);
        }
    }

    /// Whether a pass that began at this time did so after the model last went away or was loaded
    /// again.
    pub(crate) fn is_of_now(&self, began: Time) -> bool {
        began >= self.left.1
    }

    // Work lists.

    pub(crate) fn add_list(&mut self, list: List) {
        for (known, ways) in self.tensors.iter_mut().zip(&list.ways) {
            known.is_named |= *ways != 0;
            known.by_row |= ways & ROWS != 0;
        }
        self.lists.push(list);
        self.name(self.lists.len() - 1);
    }

    /// From now on the engine reads what the list names from where it says.
    pub(crate) fn name(&mut self, list: usize) {
        let Some(named) = self.lists.get(list) else {
            return;
        };
        // Most passes use the list of the one before.
        if self.named.replace(list) == Some(list) {
            return;
        }
        for (known, ways) in self.tensors.iter_mut().zip(&named.ways) {
            known.has_copy |= ways & COPY != 0;
        }
        let after = |(before, named): (&u16, &u16)| {
            if before & ONLY_PLACED != 0 && *named != 0 {
                return *named;
            }
            let of = |way: u16| match named & way {
                0 => before & way,
                named => named,
            };
            of(WHOLE) | of(ROWS) | of(EXPERTS) | before & ONLY_PLACED
        };
        let ways: Arc<[u16]> = self.ways.iter().zip(&named.ways).map(after).collect();
        // Passes that read everything from the same places share them.
        if ways != self.ways {
            self.ways = ways;
        }
    }

    /// The engine keeps these tensors there. Fails when the model does not have one of them.
    pub(crate) fn place(&mut self, told: &[(TensorNo, Home)]) -> Result<(), &'static str> {
        let mut placed: BTreeMap<usize, u16> = BTreeMap::new();
        for (tensor, home) in told {
            let tensor = place(tensor.0);
            if tensor >= self.tensors.len() {
                return Err("no such tensor");
            }
            *placed.entry(tensor).or_insert(ONLY_PLACED) |= at(*home) & WHOLE;
        }
        for (tensor, placed) in &placed {
            self.tensors[*tensor].has_copy |= placed & COPY != 0;
        }
        // What a list has said counts more.
        placed.retain(|tensor, _| {
            let ways = self.ways[*tensor];
            ways == 0 || ways & ONLY_PLACED != 0
        });
        if placed.is_empty() {
            return Ok(());
        }
        let mut ways = self.ways.to_vec();
        for (tensor, placed) in placed {
            ways[tensor] = placed;
        }
        self.ways = ways.into();
        Ok(())
    }

    // What is in RAM.

    /// The pages of these runs, counted through all files.
    fn pages(&self, runs: &[PageRun]) -> Result<Vec<Pages>, &'static str> {
        let one = |run: &PageRun| {
            let file = self.places.files.get(place(run.file.0));
            let (first, end) = file.ok_or("no such file")?;
            let pages = u64::from(end - first);
            let nothing = run.pages.start == run.pages.end;
            if run.pages.start > run.pages.end || (!nothing && run.pages.start >= pages) {
                return Err("pages behind the end of the file");
            }
            if run.unit > 30 {
                return Err("a unit that no kernel has");
            }
            // The file ends the last run.
            let within = |page: u64| first + u32::try_from(page.min(pages)).unwrap_or(0);
            Ok(Pages {
                first: within(run.pages.start),
                end: within(run.pages.end),
                unit: run.unit,
            })
        };
        let pages: Result<Vec<Pages>, &str> = runs.iter().map(one).collect();
        pages.map(in_order)
    }

    /// Fails when the answer names something that the model does not have.
    pub(crate) fn check_look(&self, told: &InRam) -> Result<Look, &'static str> {
        let pages = self.pages(&told.pages)?;
        let mut copies: BTreeMap<usize, Vec<(u64, u64)>> = BTreeMap::new();
        for copy in &told.copies {
            let tensor = self.places.tensors.get(place(copy.tensor.0));
            let size_bytes = tensor.ok_or("no such tensor")?.size_bytes;
            if copy.start > copy.end || copy.end > size_bytes {
                return Err("a copy larger than its tensor");
            }
            let ranges = copies.entry(place(copy.tensor.0)).or_default();
            ranges.push((copy.start, copy.end));
        }
        for ranges in copies.values_mut() {
            ranges.sort_unstable();
            ranges.dedup_by(|next, last| {
                let joins = next.0 <= last.1;
                if joins {
                    last.1 = last.1.max(next.1);
                }
                joins
            });
        }
        let mut hidden: BTreeMap<usize, u64> = BTreeMap::new();
        for table in &told.tables {
            let tensor = self.places.tensors.get(place(table.tensor.0));
            let (start, end) = tensor.ok_or("no such tensor")?.own_pages;
            let sum = hidden.entry(place(table.tensor.0)).or_default();
            *sum = sum.saturating_add(table.bytes);
            if *sum > end - start {
                return Err("more of a table than there is");
            }
        }
        Ok(Look {
            pages,
            copies,
            hidden,
        })
    }

    pub(crate) fn look(&mut self, line: Line, mut look: Look) {
        self.told_ram.get_or_insert(line);
        if !look.pages.is_empty() {
            self.told_units.get_or_insert(line);
        }
        let old = &mut self.old;
        let over = |block| old.push_back((line, Old::Block(block)));
        self.ram.look(line, &look.pages, over);
        self.counted.clear();
        let mut copies = Vec::with_capacity(self.tensors.len());
        let tensors = self.tensors.iter_mut().zip(&self.places.tensors);
        for (no, (known, of)) in tensors.enumerate() {
            // A stack of experts is no table. Of anything else nobody knows it before a list says how it
            // is read.
            let may_be_table = !known.is_named && of.set.is_none();
            let own = Own {
                is_counted: of.has_rows || known.by_row || may_be_table,
                bytes: look.hidden.remove(&no).unwrap_or(0),
            };
            let (start, end) = of.own_pages;
            if own.is_counted && start < end {
                self.counted.push(self.places.touched(of, start, end));
            }
            if known.own.now().copied().unwrap_or_default() != own && known.own.set(line, own) {
                self.old.push_back((line, Old::Own(no)));
            }
            copies.push(match look.copies.remove(&no) {
                // Where no copy was named, nobody has looked for one.
                None if !known.has_copy => InCopy::NotKnown,
                ranges if own.is_counted => {
                    let ranges = ranges.unwrap_or_default();
                    InCopy::SoMany(ranges.iter().map(|(start, end)| end - start).sum())
                }
                ranges => InCopy::These(ranges.unwrap_or_default().into()),
            });
        }
        for (tensor, copy) in copies.into_iter().enumerate() {
            self.tell_copy(line, tensor, copy);
        }
    }

    /// What is in RAM of the copy of a tensor from this line on.
    fn tell_copy(&mut self, line: Line, tensor: usize, copy: InCopy) {
        let told = &mut self.tensors[tensor].copy;
        if told.now().unwrap_or(&InCopy::NotKnown) == &copy {
            return;
        }
        self.old_bytes += copy_bytes(&copy);
        if told.set(line, copy) {
            self.old.push_back((line, Old::Copy(tensor)));
        }
    }

    /// Fails when the period names something that the model does not have.
    pub(crate) fn check_period(
        &self,
        line: Line,
        told: &DiskPeriod,
        mut passes: Vec<PassOf>,
    ) -> Result<(Period, Vec<Pages>, Vec<Pages>), &'static str> {
        let read = self.pages(&told.read)?;
        let gone = self.pages(&told.gone)?;
        let is_counted = |run: &Pages| {
            let next = self.counted.partition_point(|(_, end)| *end <= run.first);
            let next = self.counted.get(next);
            next.is_some_and(|(first, _)| *first < run.end)
        };
        if read.iter().chain(&gone).any(is_counted) {
            return Err("listed pages of a tensor that is only counted");
        }
        let mut tables: BTreeMap<usize, Moved> = BTreeMap::new();
        for table in &told.tables {
            let tensor = place(table.tensor.0);
            if tensor >= self.places.tensors.len() {
                return Err("no such tensor");
            }
            let moved = tables.entry(tensor).or_insert(Moved {
                tensor,
                read_bytes: 0,
                gone_bytes: 0,
            });
            let sum = |one: u64, other: u64| one.saturating_add(other).min(MOST_BYTES);
            moved.read_bytes = sum(moved.read_bytes, table.read_bytes);
            moved.gone_bytes = sum(moved.gone_bytes, table.gone_bytes);
        }
        tables.retain(|_, moved| moved.read_bytes > 0 || moved.gone_bytes > 0);
        if told.at < self.watched {
            return Err("a period that goes back");
        }
        let began = |of: &PassOf| {
            let stream = self.streams.get(of.stream);
            stream
                .and_then(|stream| stream.passes.get(of.no))
                .map(|record| record.line)
        };
        passes.sort_unstable_by_key(began);
        passes.dedup();
        if passes.len() > MOST_PASSES {
            return Err("too many passes in one period");
        }
        let ends = |runs: &[Pages]| {
            // Neighbours can differ in the size of their units only.
            let mut ends: Vec<(u32, u32)> = runs.iter().map(|run| (run.first, run.end)).collect();
            ends.dedup_by(|next, last| {
                let joins = next.0 == last.1;
                if joins {
                    last.1 = next.1;
                }
                joins
            });
            ends.into_boxed_slice()
        };
        let period = Period {
            line,
            at: told.at,
            uncertain: told.uncertain,
            read: ends(&read),
            gone: ends(&gone),
            tables: tables.into_values().collect(),
            again_bytes: told.again_bytes,
            other_bytes: told.other_bytes,
            passes: passes.into(),
        };
        Ok((period, read, gone))
    }

    pub(crate) fn add_period(&mut self, period: Period, read: &[Pages], gone: &[Pages]) {
        let line = period.line;
        self.watched = period.at;
        if !read.is_empty() || !gone.is_empty() {
            self.told_units.get_or_insert(line);
        }
        let old = &mut self.old;
        let mut over = |block| old.push_back((line, Old::Block(block)));
        self.ram.change(line, read, true, &mut over);
        self.ram.change(line, gone, false, &mut over);
        for moved in &period.tables {
            let known = self.tensors.get_mut(moved.tensor);
            let of = self.places.tensors.get(moved.tensor);
            let (Some(known), Some(of)) = (known, of) else {
                continue;
            };
            let before = known.own.now().copied().unwrap_or_default();
            let bytes = (before.bytes + moved.read_bytes).saturating_sub(moved.gone_bytes);
            let bytes = bytes.min(of.own_pages.1 - of.own_pages.0);
            let after = Own { bytes, ..before };
            if after != before && known.own.set(line, after) {
                self.old.push_back((line, Old::Own(moved.tensor)));
            }
        }
        if self.says_nothing_new(&period) {
            return;
        }
        let passes = period.passes.clone();
        let no = self.periods.push(period);
        for of in &passes {
            let others = passes
                .iter()
                .filter(|other| other.stream == of.stream && other.no != of.no);
            let others: Vec<PassNo> = others.map(|other| PassNo(other.no + 1)).collect();
            let Some(stream) = self.streams.get_mut(of.stream) else {
                continue;
            };
            stream.passes.change(of.no, |record| {
                let first = record.periods.map_or(no, |(first, _)| first);
                record.periods = Some((first, no));
                record.last_period = Some(line);
                let shared = &mut record.pass.disk_shared_with;
                if !others.is_empty() {
                    shared.extend(others);
                    shared.sort_unstable();
                    shared.dedup();
                }
            });
        }
    }

    /// While the engine idles, every second brings a period in which nothing happens. The first one
    /// after a pass says that nobody read anything since then, and the others say it again.
    fn says_nothing_new(&self, period: &Period) -> bool {
        let Some(last) = self.periods.last().filter(|last| last.passes.is_empty()) else {
            return false;
        };
        let began_since = self.streams.iter().any(|stream| {
            let latest = stream.passes.last();
            latest.is_some_and(|pass| pass.line > last.line || pass.pass.began >= last.at)
        });
        let read_nothing = (period.again_bytes, period.other_bytes) == (0, 0);
        period.passes.is_empty() && period.is_quiet() && read_nothing && !began_since
    }

    // The past.

    /// The memory for everything that can be forgotten.
    pub(crate) fn bytes(&self) -> usize {
        let passes: usize = self
            .streams
            .iter()
            .map(|stream| stream.passes.bytes())
            .sum();
        let old = self.old_bytes + self.old.len() * size_of::<(Line, Old)>();
        passes + self.ram.bytes() + self.periods.bytes() + old
    }

    /// Frees what is needed only for questions about passes that are forgotten.
    pub(crate) fn free(&mut self) {
        // Another scheduler can still take the place of the main one, with the passes that it had.
        let first = |stream: &Stream| Some(stream.passes.first()?.line);
        let first = self.streams.iter().filter_map(first).min();
        self.forget_before(first.unwrap_or(0));
    }

    /// Forgets the oldest thing that happened, though a pass that is kept needs it. False when
    /// there is none.
    pub(crate) fn forget_more(&mut self) -> bool {
        let oldest = self.old.front().map(|(line, _)| *line);
        let oldest = oldest.into_iter().chain(self.periods.first_line()).min();
        match oldest {
            Some(line) => self.forget_before(line + 1),
            None => return false,
        }
        true
    }

    fn forget_before(&mut self, line: Line) {
        self.forgotten = self.forgotten.max(line);
        self.periods.forget(self.forgotten);
        while let Some((line, old)) = self.old.front().copied() {
            if line > self.forgotten {
                break;
            }
            self.old.pop_front();
            match old {
                Old::Block(block) => self.ram.forget_part(block),
                Old::Own(no) => _ = self.tensors[no].own.forget_oldest(),
                Old::Copy(no) => {
                    let copy = self.tensors[no].copy.forget_oldest();
                    self.old_bytes -= copy.as_ref().map_or(0, copy_bytes);
                }
            }
        }
        for stream in &mut self.streams {
            stream.passes.free(self.forgotten);
        }
    }

    /// The same as `bytes`, counted again.
    #[cfg(test)]
    pub(crate) fn counted(&self) -> usize {
        let passes: usize = self
            .streams
            .iter()
            .map(|stream| stream.passes.counted())
            .sum();
        let copies: usize = self
            .tensors
            .iter()
            .map(|known| known.copy.sum(copy_bytes))
            .sum();
        let old = copies + self.old.len() * size_of::<(Line, Old)>();
        passes + self.ram.counted() + self.periods.counted() + old
    }
}

fn copy_bytes(copy: &InCopy) -> usize {
    let ranges = match copy {
        InCopy::These(ranges) => size_of_val(&**ranges),
        InCopy::NotKnown | InCopy::SoMany(_) => 0,
    };
    size_of::<(Line, InCopy)>() + ranges
}
