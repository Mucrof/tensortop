//! Page cache activity and direct I/O for the files of a model, by interval.

use std::collections::VecDeque;

use crate::Time;
use crate::history::Line;
use crate::numbers::count;

#[derive(Debug)]
pub(crate) struct Interval {
    pub line: Line,
    /// End of the previous interval, or the time when the model was found.
    pub began: Time,
    pub end: Time,
    pub uncertain: bool,
    /// Page ranges in ascending order, without overlaps. `read` includes direct I/O.
    pub read: Box<[(u32, u32)]>,
    pub evicted: Box<[(u32, u32)]>,
    /// What was read and evicted in unlisted pages, with the index of the embedding table. Sorted by
    /// that index.
    pub tables: Box<[(usize, UnlistedActivity)]>,
    /// Bytes that can't be assigned to a piece of the model.
    pub reread_bytes: u64,
    pub other_bytes: u64,
    /// The passes of this model that ran during the interval, in the order in which they began.
    pub passes: Box<[PassId]>,
}

#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub(crate) struct UnlistedActivity {
    /// Bytes that were added to the page cache.
    pub read_bytes: u64,
    pub evicted_bytes: u64,
    /// Bytes that were read with direct I/O.
    pub direct_bytes: u64,
}

/// Identifies a pass by the index of its scheduler in the model and its index in that scheduler.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(crate) struct PassId {
    pub scheduler: usize,
    pub index: u64,
}

impl Interval {
    /// Whether nothing of the model was read or evicted.
    pub(crate) fn is_quiet(&self) -> bool {
        self.read.is_empty() && self.evicted.is_empty() && self.tables.is_empty()
    }

    fn bytes(&self) -> usize {
        size_of::<Box<Interval>>()
            + size_of::<Interval>()
            + size_of_val(&*self.read)
            + size_of_val(&*self.evicted)
            + size_of_val(&*self.tables)
            + size_of_val(&*self.passes)
    }
}

/// The intervals of a model, numbered from 0.
#[derive(Default, Debug)]
pub(crate) struct Intervals {
    /// Boxed, so that growing the deque doesn't move the intervals themselves.
    all: VecDeque<Box<Interval>>,
    dropped: u64,
    bytes: usize,
}

impl Intervals {
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }

    pub(crate) fn last(&self) -> Option<&Interval> {
        self.latest_first().next()
    }

    pub(crate) fn latest_first(&self) -> impl Iterator<Item = &Interval> {
        self.all.iter().rev().map(|interval| &**interval)
    }

    pub(crate) fn first_line(&self) -> Option<Line> {
        self.all.front().map(|interval| interval.line)
    }

    /// Adds an interval and returns its number.
    pub(crate) fn push(&mut self, interval: Interval) -> u64 {
        self.bytes += interval.bytes();
        self.all.push_back(Box::new(interval));
        self.dropped + count(self.all.len()) - 1
    }

    pub(crate) fn get(&self, number: u64) -> Option<&Interval> {
        let index = usize::try_from(number.checked_sub(self.dropped)?).ok()?;
        self.all.get(index).map(|interval| &**interval)
    }

    /// Returns the intervals with these numbers. `None` if any of them has been dropped.
    pub(crate) fn between(
        &self,
        first: u64,
        last: u64,
    ) -> Option<impl Iterator<Item = (u64, &Interval)>> {
        let from = usize::try_from(first.checked_sub(self.dropped)?).ok()?;
        let to = usize::try_from(last.checked_sub(self.dropped)?).ok()?;
        if from > to || to >= self.all.len() {
            return None;
        }
        let intervals = self.all.range(from..=to);
        Some((first..).zip(intervals.map(|interval| &**interval)))
    }

    /// Returns the intervals that ended after `after` and no later than `up_to`.
    pub(crate) fn ended(
        &self,
        after: Option<Time>,
        up_to: Option<Time>,
    ) -> impl Iterator<Item = &Interval> {
        let from = after.map_or(0, |after| {
            self.all.partition_point(|interval| interval.end <= after)
        });
        let to = up_to.map_or(self.all.len(), |up_to| {
            self.all.partition_point(|interval| interval.end <= up_to)
        });
        self.all
            .range(from..to.max(from))
            .map(|interval| &**interval)
    }

    /// Drops the intervals that were reported before this line.
    pub(crate) fn drop_before(&mut self, line: Line) {
        while self
            .all
            .front()
            .is_some_and(|interval| interval.line < line)
        {
            if let Some(interval) = self.all.pop_front() {
                self.bytes = self.bytes.saturating_sub(interval.bytes());
                self.dropped += 1;
            }
        }
    }

    /// Same as `bytes`, but recomputed from scratch.
    #[cfg(test)]
    pub(crate) fn recount(&self) -> usize {
        self.all.iter().map(|interval| interval.bytes()).sum()
    }
}
