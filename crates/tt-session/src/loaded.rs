//! State of one model: its compute graphs, its passes and what is in RAM. It can be queried as of
//! any earlier line that is still in the history. The state is kept when the engine unloads the
//! model, so a model that is loaded again keeps its history.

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

/// Which part of a tensor's copy in anonymous memory is in RAM.
#[derive(Clone, PartialEq, Eq, Default, Debug)]
pub(crate) enum InCopy {
    /// Not checked yet.
    #[default]
    NotKnown,
    These(Box<[(u64, u64)]>),
    /// Total number of bytes, for a tensor that is or could be an embedding table. The ranges
    /// aren't reported, because they would show which rows were read.
    SoMany(u64),
}

/// What we know about one tensor.
#[derive(Default, Debug)]
pub(crate) struct Known {
    pub own: Past<Own>,
    pub copy: Past<InCopy>,
    /// Whether a graph has named the tensor, and whether one has read it by row.
    is_named: bool,
    by_row: bool,
    /// A copy of it was reported since the model was loaded.
    has_copy: bool,
}

/// State of the pages that contain nothing but one tensor.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub(crate) struct Own {
    /// The pages aren't listed, only their total size is reported. That's the case for an embedding
    /// table, because the pages would show which rows were read. It's also the case for a tensor
    /// that could be one because no graph has named it yet.
    pub is_counted: bool,
    /// Total size of the unlisted pages that are in RAM.
    pub bytes: u64,
}

/// Refers to a value that was replaced by a newer one. It's only kept for queries about the past.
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
    /// Line of its first graph.
    pub line: Line,
    /// Total size of the tensors in its largest graph.
    pub most_bytes: u64,
    /// The session's pass counter, which counts all schedulers, after its latest pass began.
    pub begun: Option<u64>,
    /// Number of its passes since the last pass of the main scheduler. The first field is that
    /// pass's `begun`.
    in_a_row: (Option<u64>, u32),
    pub passes: Passes,
}

/// A scheduler that reads less of the model than the main one is assumed to be a helper, such as a
/// multi-token prediction head. No helper runs more passes than this between two passes of the main
/// scheduler.
const MOST_OF_A_HELPER: u32 = 64;

#[derive(Debug)]
pub(crate) struct Loaded {
    pub model: Model,
    pub places: Places,
    pub read_ahead_bytes: Option<u64>,
    pub line: Line,
    pub presence: Presence,
    /// When `presence` last changed.
    pub since: Time,
    /// Line and time at which the model was last unloaded or started to load again. A pass that
    /// began before that can't be running anymore, and locations from earlier graphs are outdated.
    pub left: (Line, Time),
    /// All models that have been loaded at the same time as this one.
    pub met: BTreeSet<ModelNo>,
    /// The session's pass counter when `presence` last changed.
    pub begun: u64,
    pub lists: Vec<List>,
    pub streams: Vec<Stream>,
    /// Index of the main scheduler, whose passes count.
    pub main: usize,
    /// Set if this is a draft model, that is, if the engine reads more of another model.
    pub helps: bool,
    /// Rank of the scheduler that reads the most of the model.
    rank: Option<Rank>,
    pub tensors: Vec<Known>,
    /// How the engine currently reads each tensor, and from which location. For each way of
    /// reading, the latest graph that contains the tensor wins. If there is none, this is the
    /// location found by a memory search. Each pass keeps the version from when it ran.
    pub ways: Arc<[u16]>,
    /// The graph that was last reported or used. Reset when the model is unloaded or reloaded.
    named: Option<usize>,
    pub ram: Ram,
    /// The pages for which the last snapshot only reported a total, in ascending order.
    counted: Vec<(u32, u32)>,
    /// Line of the first snapshot of what is in RAM.
    pub told_ram: Option<Line>,
    /// The first line that contained the folio size of any page.
    pub told_units: Option<Line>,
    pub periods: Periods,
    /// End of the latest interval.
    watched: Time,
    /// Replaced values with the line that replaced them, oldest first.
    old: VecDeque<(Line, Old)>,
    old_bytes: usize,
    /// The state before this line is no longer available.
    pub forgotten: Line,
    /// Recent pass activity. `None` until the first pass after a load.
    pub sign: Option<Sign>,
}

/// Time of recent passes, used to determine whether the engine is active.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Sign {
    /// Latest time at which a pass began or ended.
    pub last: u64,
    /// Start of the current activity. All gaps between passes since then were shorter than
    /// `SOME_SECONDS`.
    pub since: u64,
}

/// Limit for the bytes read or evicted in one interval, so that sums can't overflow. No disk is
/// fast enough to reach it.
const MOST_BYTES: u64 = 1 << 50;
/// Maximum number of passes per interval. Each of them stores the numbers of all others.
const MOST_PASSES: usize = 1_000;

/// A snapshot that has been checked against the model.
pub(crate) struct Look {
    pages: Vec<Pages>,
    copies: BTreeMap<usize, Vec<(u64, u64)>>,
    hidden: BTreeMap<usize, u64>,
}

/// Sort key for schedulers. The one that reads the most comes first. If two read the same amount,
/// it's the one whose first graph came earlier.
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

    /// The passes of the main scheduler.
    pub(crate) fn passes(&self) -> Option<&Passes> {
        self.streams.get(self.main).map(|stream| &stream.passes)
    }

    pub(crate) fn rank(&self) -> Option<Rank> {
        self.rank
    }

    /// Total size of the tensors in the largest graph of the model.
    pub(crate) fn most_bytes(&self) -> u64 {
        self.rank.map_or(0, |(Reverse(bytes), _)| bytes)
    }

    /// Records the size of a graph of this scheduler. Returns whether that improved the rank of the
    /// model.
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

    /// Sets whether this is a draft model.
    pub(crate) fn say_helps(&mut self, helps: bool) {
        if self.helps != helps {
            self.helps = helps;
            for stream in &mut self.streams {
                stream.passes.say_helpers(helps);
            }
        }
    }

    /// Returns the value of the pass counter from which helper passes of this scheduler are
    /// counted. That's the last pass of this scheduler or the main one, or the time at which the
    /// model was loaded if that's later.
    pub(crate) fn begun_before(&self, stream: usize) -> u64 {
        let begun = |stream: usize| self.streams.get(stream)?.begun;
        let last = begun(stream).max(begun(self.main));
        last.map_or(self.begun, |last| last.max(self.begun))
    }

    /// Updates the main scheduler when a pass of the scheduler `stream` begins.
    ///
    /// An engine can create a new context for the same model and never use the old one again, as
    /// `llama-bench` does for every test. The new context has its own scheduler, and its passes
    /// would be mistaken for helper passes if it didn't become the main one.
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
                // Two contexts that read the same amount may be taking turns.
                Ordering::Equal => 2,
                Ordering::Less => MOST_OF_A_HELPER + 1,
            };
            if this.in_a_row.1 < enough {
                return;
            }
        }
        self.main = stream;
    }

    /// Updates the load state. `begun` is the current value of the session's pass counter.
    pub(crate) fn becomes(&mut self, line: Line, presence: Presence, at: Time, begun: u64) {
        (self.presence, self.since, self.begun) = (presence, at, begun);
        if presence == Presence::Loaded {
            return;
        }
        // The copies were freed, and the next load can put the tensors somewhere else.
        self.left = (line, at);
        self.sign = None;
        self.named = None;
        self.ways = self.ways.iter().map(|_| 0).collect();
        for tensor in 0..self.tensors.len() {
            self.tensors[tensor].has_copy = false;
            self.tell_copy(line, tensor, InCopy::NotKnown);
        }
    }

    /// Whether a pass that began at this time belongs to the current load of the model and not to
    /// an earlier one.
    pub(crate) fn is_of_now(&self, began: Time) -> bool {
        began >= self.left.1
    }

    // Compute graphs.

    pub(crate) fn add_list(&mut self, list: List) {
        for (known, ways) in self.tensors.iter_mut().zip(&list.ways) {
            known.is_named |= *ways != 0;
            known.by_row |= ways & ROWS != 0;
        }
        self.lists.push(list);
        self.name(self.lists.len() - 1);
    }

    /// Marks a graph as current: the engine now reads its tensors from the locations in it.
    pub(crate) fn name(&mut self, list: usize) {
        let Some(named) = self.lists.get(list) else {
            return;
        };
        // Most passes use the same graph as the one before.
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
        // Keep the old array if nothing changed, so that passes can share it.
        if ways != self.ways {
            self.ways = ways;
        }
    }

    /// Sets the locations found by a memory search. Fails if the model doesn't have one of the
    /// tensors.
    pub(crate) fn place(&mut self, told: &[(TensorNo, Home)]) -> Result<(), &'static str> {
        let mut placed: BTreeMap<usize, u16> = BTreeMap::new();
        for (tensor, home) in told {
            let tensor = place(tensor.0);
            if tensor >= self.tensors.len() {
                return Err("unknown tensor");
            }
            *placed.entry(tensor).or_insert(ONLY_PLACED) |= at(*home) & WHOLE;
        }
        for (tensor, placed) in &placed {
            self.tensors[*tensor].has_copy |= placed & COPY != 0;
        }
        // The location in a graph takes precedence.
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

    /// Converts page runs, which are relative to a file, to page numbers that count through all
    /// files.
    fn pages(&self, runs: &[PageRun]) -> Result<Vec<Pages>, &'static str> {
        let one = |run: &PageRun| {
            let file = self.places.files.get(place(run.file.0));
            let (first, end) = file.ok_or("unknown file")?;
            let pages = u64::from(end - first);
            let nothing = run.pages.start == run.pages.end;
            if run.pages.start > run.pages.end || (!nothing && run.pages.start >= pages) {
                return Err("pages past the end of the file");
            }
            if run.unit > 30 {
                return Err("invalid folio size");
            }
            // The last folio can extend past the end of the file.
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

    /// Checks a snapshot. Fails if it contains something that the model doesn't have.
    pub(crate) fn check_look(&self, told: &InRam) -> Result<Look, &'static str> {
        let pages = self.pages(&told.pages)?;
        let mut copies: BTreeMap<usize, Vec<(u64, u64)>> = BTreeMap::new();
        for copy in &told.copies {
            let tensor = self.places.tensors.get(place(copy.tensor.0));
            let size_bytes = tensor.ok_or("unknown tensor")?.size_bytes;
            if copy.start > copy.end || copy.end > size_bytes {
                return Err("the copy is larger than its tensor");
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
            let (start, end) = tensor.ok_or("unknown tensor")?.own_pages;
            let sum = hidden.entry(place(table.tensor.0)).or_default();
            *sum = sum.saturating_add(table.bytes);
            if *sum > end - start {
                return Err("more bytes than the table has");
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
            // A stacked expert tensor is never an embedding table. Anything else could be one until
            // a graph shows how it's read.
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
                // No copy is known, so none was checked.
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

    /// Sets which part of a tensor's copy is in RAM from this line on.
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

    /// Checks an interval. Fails if it contains something that the model doesn't have.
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
            return Err("it lists pages of a tensor that may only have a total");
        }
        let mut tables: BTreeMap<usize, Moved> = BTreeMap::new();
        for table in &told.tables {
            let tensor = place(table.tensor.0);
            if tensor >= self.places.tensors.len() {
                return Err("unknown tensor");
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
            return Err("the interval ends before the previous one");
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
            return Err("too many passes in one interval");
        }
        let ends = |runs: &[Pages]| {
            // Merge adjacent runs, which only differ in their folio size.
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

    /// Whether an interval adds no information. While the engine is idle, an empty interval is
    /// reported every second. The first one after a pass shows that nothing was read since, and the
    /// others only repeat that.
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

    // History.

    /// Memory used by everything that can be dropped.
    pub(crate) fn bytes(&self) -> usize {
        let passes: usize = self
            .streams
            .iter()
            .map(|stream| stream.passes.bytes())
            .sum();
        let old = self.old_bytes + self.old.len() * size_of::<(Line, Old)>();
        passes + self.ram.bytes() + self.periods.bytes() + old
    }

    /// Frees everything that is only needed for queries about dropped passes.
    pub(crate) fn free(&mut self) {
        // Check all schedulers, because another one can still become the main one. Its earlier
        // passes count then.
        let first = |stream: &Stream| Some(stream.passes.first()?.line);
        let first = self.streams.iter().filter_map(first).min();
        self.forget_before(first.unwrap_or(0));
    }

    /// Drops the oldest change, even if a pass that is still kept needs it. Returns false if there
    /// is nothing left to drop.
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

    /// Same as `bytes`, but recomputed from scratch.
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
