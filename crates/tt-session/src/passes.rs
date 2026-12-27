//! The passes of one scheduler. They stand in small groups, and each group knows what its passes used
//! together. So a search for the last use of something that was not used for a long time looks at few
//! of them.

use std::cmp::Ordering;
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::Arc;

use crate::numbers::count;
use crate::past::Line;
use crate::{CallNo, Pass, PassEnd, PassNo, Reason, Time};

/// So many passes stand in a group.
const GROUP: u64 = 16;
/// Many groups together know it once more.
const LARGE_GROUP: u64 = 64 * GROUP;

/// A pass and what it takes to answer questions about it.
#[derive(Debug)]
pub(crate) struct Record {
    pub pass: Pass,
    /// The line of its start.
    pub line: Line,
    /// The place of its list among those of the model.
    pub list: usize,
    /// For every tensor how the engine read it, and from where. Nearly always it is that of the pass
    /// before.
    pub ways: Arc<[u16]>,
    /// The memory that `ways` takes, when no pass that was kept had it before.
    pub ways_bytes: usize,
    /// How many passes of other schedulers began since the pass before this one.
    pub others: u32,
    pub end: Option<End>,
    /// The first and the last period that names it.
    pub periods: Option<(u64, u64)>,
    /// The line of the last one.
    pub last_period: Option<Line>,
}

/// What the end of a pass told.
#[derive(Debug)]
pub(crate) struct End {
    pub line: Line,
    /// One bit for every expert of every set.
    pub seen: Box<[u64]>,
    /// The sets of which others may have been used as well.
    pub unsure: Box<[Unsure]>,
    /// For each table of the list, how many rows were looked up.
    pub rows: Box<[u64]>,
}

/// Neighbouring sets of which something is missing for the same reason.
#[derive(Debug)]
pub(crate) struct Unsure {
    pub sets: (usize, usize),
    pub reason: Reason,
}

impl End {
    /// Why others than the seen experts of this set may have been used.
    pub(crate) fn reason(&self, set: Option<usize>) -> Option<&Reason> {
        let set = set?;
        let of_set = |unsure: &&Unsure| unsure.sets.0 <= set && set <= unsure.sets.1;
        self.unsure.iter().find(of_set).map(|unsure| &unsure.reason)
    }
}

impl Record {
    pub(crate) fn bytes(&self) -> usize {
        let pass = &self.pass;
        let end = self.end.as_ref().map_or(0, |end| {
            size_of_val(&*end.seen) + size_of_val(&*end.unsure) + size_of_val(&*end.rows)
        });
        let text = pass.text.as_ref().map_or(0, String::capacity);
        let shared = pass.disk_shared_with.capacity() * size_of::<PassNo>();
        size_of::<Record>() + self.ways_bytes + end + text + shared
    }
}

/// What some passes used, all of them together.
#[derive(Default, Debug)]
pub(crate) struct Together {
    /// The lists of those that ended.
    pub lists: Vec<usize>,
    pub seen: Vec<u64>,
    /// Some experts that they used are not known.
    pub is_unsure: bool,
}

impl Together {
    fn add(&mut self, list: usize, end: &End) {
        if !self.lists.contains(&list) {
            self.lists.push(list);
        }
        self.seen.resize(end.seen.len().max(self.seen.len()), 0);
        for (all, seen) in self.seen.iter_mut().zip(&end.seen) {
            *all |= seen;
        }
        self.is_unsure |= !end.unsure.is_empty();
    }

    fn bytes(&self) -> usize {
        size_of::<Together>()
            + self.lists.capacity() * size_of::<usize>()
            + self.seen.capacity() * size_of::<u64>()
    }
}

/// One pass, or several together.
pub(crate) enum Of<'a> {
    One(&'a Record),
    Several(&'a Together),
}

#[derive(Debug)]
struct Group {
    /// The number of its first pass. When everything before it was forgotten, others can be missing in
    /// front of it.
    first: u64,
    records: Vec<Record>,
    /// So many of them have ended.
    ended: usize,
    together: Together,
}

impl Group {
    fn place(&self, no: u64) -> usize {
        no.checked_sub(self.first).map_or(usize::MAX, at)
    }
}

/// The passes of a scheduler, counted from 0. The number of a pass is one more.
#[derive(Default, Debug)]
pub(crate) struct Passes {
    groups: VecDeque<Group>,
    large: VecDeque<Together>,
    /// The first one whose record is still there, and the first one that can be asked for.
    stored: u64,
    kept: u64,
    end: u64,
    /// The call and the start of the last pass that is not stored any more.
    forgotten: Option<(CallNo, Time)>,
    bytes: usize,
}

impl Passes {
    /// The passes that can be asked for, up to, but not including, the second number.
    pub(crate) fn kept(&self) -> Range<u64> {
        self.kept..self.end
    }

    /// The passes that can be asked for, oldest first.
    pub(crate) fn iter(&self) -> impl DoubleEndedIterator<Item = &Record> {
        self.kept().filter_map(|no| self.get(no))
    }

    pub(crate) fn first(&self) -> Option<&Record> {
        self.get(self.kept)
    }

    pub(crate) fn last(&self) -> Option<&Record> {
        self.get(self.end.checked_sub(1)?)
    }

    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }

    /// Also finds a pass that cannot be asked for any more, as long as a period names it.
    pub(crate) fn get(&self, no: u64) -> Option<&Record> {
        let (_, group) = self.group_of(no)?;
        group.records.get(group.place(no))
    }

    fn get_mut(&mut self, no: u64) -> Option<&mut Record> {
        let group = (no / GROUP).checked_sub(self.stored / GROUP)?;
        let group = self.groups.get_mut(at(group))?;
        let place = group.place(no);
        group.records.get_mut(place)
    }

    /// The pass of a compute call. The calls of one scheduler are in ascending order.
    pub(crate) fn find(&self, call: CallNo) -> Option<u64> {
        let last = self.last()?;
        // Nearly every observation is about the latest pass.
        if last.pass.call <= call {
            return (last.pass.call == call).then_some(self.end - 1);
        }
        let (mut from, mut to) = (self.stored, self.end);
        while from < to {
            let middle = from + (to - from) / 2;
            match self.get(middle)?.pass.call.cmp(&call) {
                Ordering::Less => from = middle + 1,
                Ordering::Equal => return Some(middle),
                Ordering::Greater => to = middle,
            }
        }
        None
    }

    /// The call and the start of the last pass, also when nothing else is known about it any more.
    pub(crate) fn last_start(&self) -> Option<(CallNo, Time)> {
        let last = self.last().map(|last| &last.pass);
        last.map(|last| (last.call, last.began)).or(self.forgotten)
    }

    /// Whether so old a call can have been a pass that nobody remembers.
    pub(crate) fn may_have_forgotten(&self, call: CallNo) -> bool {
        self.forgotten.is_some_and(|(last, _)| call <= last)
    }

    pub(crate) fn push(&mut self, record: Record) {
        self.bytes += record.bytes();
        if self.large.is_empty() || self.end.is_multiple_of(LARGE_GROUP) {
            self.large.push_back(Together::default());
            self.bytes += size_of::<Together>();
        }
        if self.groups.is_empty() || self.end.is_multiple_of(GROUP) {
            self.bytes += size_of::<Together>();
            self.groups.push_back(Group {
                first: self.end,
                records: Vec::with_capacity(at(GROUP)),
                ended: 0,
                together: Together::default(),
            });
        }
        if let Some(group) = self.groups.back_mut() {
            group.records.push(record);
        }
        self.end += 1;
    }

    /// Changes what is known about a pass.
    pub(crate) fn change(&mut self, no: u64, change: impl FnOnce(&mut Record)) {
        let Some(record) = self.get_mut(no) else {
            return;
        };
        let before = record.bytes();
        change(record);
        let after = record.bytes();
        self.bytes = (self.bytes + after).saturating_sub(before);
    }

    pub(crate) fn has_ended(&mut self, no: u64, end: End, took_ns: u64, text: Option<String>) {
        let Some(list) = self.get(no).map(|record| record.list) else {
            return;
        };
        let group = (no / GROUP).checked_sub(self.stored / GROUP);
        let large = (no / LARGE_GROUP).checked_sub(self.stored / LARGE_GROUP);
        let bytes = &mut self.bytes;
        let mut add = |together: &mut Together| {
            let before = together.bytes();
            together.add(list, &end);
            *bytes += together.bytes() - before;
        };
        if let Some(group) = group.and_then(|group| self.groups.get_mut(at(group))) {
            add(&mut group.together);
            group.ended += 1;
        }
        if let Some(large) = large.and_then(|large| self.large.get_mut(at(large))) {
            add(large);
        }
        self.change(no, |record| {
            record.pass.end = PassEnd::Took { ns: took_ns };
            record.pass.text = text;
            record.end = Some(end);
        });
    }

    /// Says of every pass whether it helps another model. That changes when a model comes that
    /// reads more.
    pub(crate) fn say_helpers(&mut self, helps: bool) {
        for record in self.groups.iter_mut().flat_map(|group| &mut group.records) {
            record.pass.helpers = if helps { 0 } else { record.others };
        }
    }

    /// The latest pass up to this one of which `is_it` is true. It is asked about groups as well,
    /// and none of the passes of one is looked at when it says no.
    pub(crate) fn latest(&self, up_to: u64, mut is_it: impl FnMut(Of) -> bool) -> Option<u64> {
        let mut end = up_to.saturating_add(1).min(self.end);
        while end > self.kept {
            let large = (end - 1) / LARGE_GROUP;
            let passes = self.large.get(at(large - self.stored / LARGE_GROUP))?;
            if !is_it(Of::Several(passes)) {
                end = large * LARGE_GROUP;
                continue;
            }
            let (no, group) = self.group_of(end - 1)?;
            let first = (no * GROUP).max(self.kept);
            if is_it(Of::Several(&group.together)) {
                let records = group
                    .records
                    .get(group.place(first)..=group.place(end - 1))?;
                if let Some(found) = records.iter().rposition(|pass| is_it(Of::One(pass))) {
                    return Some(first + count(found));
                }
            }
            end = first;
        }
        None
    }

    /// Tells these passes, which stand in ascending order. Before those of a group come, `tell` is
    /// asked whether it wants them. When some of them have not ended, it gets them in any case.
    pub(crate) fn each(&self, run: &[u64], mut tell: impl FnMut(Of) -> bool) {
        for run in run.chunk_by(|one, other| one / GROUP == other / GROUP) {
            let Some((_, group)) = run.first().and_then(|no| self.group_of(*no)) else {
                continue;
            };
            if group.ended == group.records.len() && !tell(Of::Several(&group.together)) {
                continue;
            }
            for no in run {
                if let Some(pass) = group.records.get(group.place(*no)) {
                    tell(Of::One(pass));
                }
            }
        }
    }

    /// The group in which a pass stands, and its number.
    fn group_of(&self, no: u64) -> Option<(u64, &Group)> {
        let group = no / GROUP;
        let stored = group.checked_sub(self.stored / GROUP)?;
        Some((group, self.groups.get(at(stored))?))
    }

    /// The oldest pass cannot be asked for any more.
    pub(crate) fn forget_oldest(&mut self) {
        self.kept = (self.kept + 1).min(self.end);
    }

    /// Frees the passes that cannot be asked for and that no period names from this line on.
    pub(crate) fn free(&mut self, line: Line) {
        if self.stored == self.end {
            return;
        }
        while self.stored < self.kept {
            let Some(record) = self.get_mut(self.stored) else {
                return;
            };
            if record.last_period.is_some_and(|last| last >= line) {
                return;
            }
            let (start, bytes) = ((record.pass.call, record.pass.began), record.bytes());
            record.end = None;
            record.ways = Arc::default();
            record.pass.text = None;
            record.pass.disk_shared_with = Vec::new();
            self.bytes = self.bytes.saturating_sub(bytes);
            self.forgotten = Some(start);
            self.stored += 1;
            let mut gone = 0;
            if self.stored.is_multiple_of(GROUP) {
                gone += self
                    .groups
                    .pop_front()
                    .map_or(0, |group| group.together.bytes());
            }
            if self.stored.is_multiple_of(LARGE_GROUP) {
                gone += self.large.pop_front().map_or(0, |large| large.bytes());
            }
            self.bytes = self.bytes.saturating_sub(gone);
        }
        if self.stored == self.end {
            // Nothing is left of this scheduler but its number of passes.
            self.groups.clear();
            self.large.clear();
            self.bytes = 0;
        }
    }

    /// The memory of all passes, counted again.
    #[cfg(test)]
    pub(crate) fn counted(&self) -> usize {
        let stored = (self.stored..self.end).filter_map(|no| self.get(no));
        let records: usize = stored.map(Record::bytes).sum();
        let groups = self.groups.iter().map(|group| &group.together);
        let together: usize = groups.chain(&self.large).map(Together::bytes).sum();
        records + together
    }
}

fn at(no: u64) -> usize {
    usize::try_from(no).unwrap_or(usize::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ModelNo, PassKind};

    fn record(no: u64) -> Record {
        Record {
            pass: Pass {
                no: PassNo(no + 1),
                call: CallNo(3 * no),
                model: ModelNo(1),
                kind: PassKind::Generating,
                began: Time(no),
                end: PassEnd::Running,
                tokens: 1,
                outputs: 1,
                helpers: 0,
                disk_shared_with: Vec::new(),
                text: None,
            },
            line: no,
            list: 0,
            ways: Arc::default(),
            ways_bytes: 0,
            others: 0,
            end: None,
            periods: None,
            last_period: None,
        }
    }

    /// More passes than a large group has, and most of the 64 things are used rarely.
    #[test]
    fn the_last_use_is_found_across_all_groups() {
        let mut passes = Passes::default();
        let used_in = |no: u64| {
            let rare = (0..64).filter(|thing| no % (thing * thing * 7 + 1) == *thing);
            rare.fold(0u64, |bits, thing| bits | 1 << thing)
        };
        let used: Vec<u64> = (0..9_000).map(used_in).collect();
        for (no, used) in (0..).zip(&used) {
            passes.push(record(no));
            let end = End {
                line: no,
                seen: [*used].into(),
                unsure: Box::default(),
                rows: Box::default(),
            };
            passes.has_ended(no, end, 1, None);
        }
        for first in [0, 1, 15, 16, 773, 1_023, 1_024, 5_000] {
            while passes.kept().start < first {
                passes.forget_oldest();
            }
            // Pass 771 used something that 773 did not. It is still there, but not found any more.
            if first != 773 {
                passes.free(0);
            }
            assert_eq!(passes.first().map(|pass| pass.line), Some(first));
            assert_eq!(passes.bytes(), passes.counted());
            for up_to in [first, 5_001, 5_119, 5_120, 8_207, 20_000] {
                for thing in (0..64).step_by(3) {
                    let is_used = |seen: &[u64]| seen.iter().any(|bits| bits >> thing & 1 == 1);
                    let found = passes.latest(up_to, |of| match of {
                        Of::Several(passes) => is_used(&passes.seen),
                        Of::One(pass) => pass.end.as_ref().is_some_and(|end| is_used(&end.seen)),
                    });
                    let all = first..=up_to.min(8_999);
                    let wanted = all.rev().find(|no| used[at(*no)] >> thing & 1 == 1);
                    assert_eq!(found, wanted, "thing {thing} from {first} to {up_to}");
                }
            }
            for call in [3 * first, 3 * first + 1, 15_003, 26_997, 26_998] {
                let wanted = (call % 3 == 0 && call >= 3 * first).then_some(call / 3);
                assert_eq!(passes.find(CallNo(call)), wanted, "call {call}");
            }
        }
    }
}
