//! Page cache activity for the files of a model, by interval.

use std::collections::VecDeque;

use crate::Time;
use crate::numbers::count;
use crate::past::Line;

#[derive(Debug)]
pub(crate) struct Period {
    pub line: Line,
    /// End of the interval.
    pub at: Time,
    pub uncertain: bool,
    /// Page ranges in ascending order, without overlaps.
    pub read: Box<[(u32, u32)]>,
    pub gone: Box<[(u32, u32)]>,
    /// Bytes that were read and evicted in unlisted pages, for each embedding table. Sorted by
    /// tensor.
    pub tables: Box<[Moved]>,
    /// Bytes that can't be assigned to a piece of the model.
    pub again_bytes: u64,
    pub other_bytes: u64,
    /// The passes of this model that ran during the interval, in the order in which they began.
    pub passes: Box<[PassOf]>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Moved {
    pub tensor: usize,
    pub read_bytes: u64,
    pub gone_bytes: u64,
}

/// Identifies a pass by the index of its scheduler in the model and its index in that scheduler.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(crate) struct PassOf {
    pub stream: usize,
    pub no: u64,
}

impl Period {
    /// Whether nothing of the model was read or evicted.
    pub(crate) fn is_quiet(&self) -> bool {
        self.read.is_empty() && self.gone.is_empty() && self.tables.is_empty()
    }

    fn bytes(&self) -> usize {
        size_of::<Box<Period>>()
            + size_of::<Period>()
            + size_of_val(&*self.read)
            + size_of_val(&*self.gone)
            + size_of_val(&*self.tables)
            + size_of_val(&*self.passes)
    }
}

/// The intervals of a model, numbered from 0.
#[derive(Default, Debug)]
pub(crate) struct Periods {
    /// Boxed, so that growing the deque doesn't move the intervals themselves.
    all: VecDeque<Box<Period>>,
    forgotten: u64,
    bytes: usize,
}

impl Periods {
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }

    pub(crate) fn last(&self) -> Option<&Period> {
        self.all.back().map(|period| &**period)
    }

    pub(crate) fn first_line(&self) -> Option<Line> {
        self.all.front().map(|period| period.line)
    }

    /// Adds an interval and returns its number.
    pub(crate) fn push(&mut self, period: Period) -> u64 {
        self.bytes += period.bytes();
        self.all.push_back(Box::new(period));
        self.forgotten + count(self.all.len()) - 1
    }

    pub(crate) fn get(&self, no: u64) -> Option<&Period> {
        let place = usize::try_from(no.checked_sub(self.forgotten)?).ok()?;
        self.all.get(place).map(|period| &**period)
    }

    /// Returns the intervals with these numbers. `None` if any of them has been dropped.
    pub(crate) fn between(
        &self,
        first: u64,
        last: u64,
    ) -> Option<impl Iterator<Item = (u64, &Period)>> {
        let from = usize::try_from(first.checked_sub(self.forgotten)?).ok()?;
        let to = usize::try_from(last.checked_sub(self.forgotten)?).ok()?;
        if from > to || to >= self.all.len() {
            return None;
        }
        let periods = self.all.range(from..=to);
        Some((first..).zip(periods.map(|period| &**period)))
    }

    /// Returns the intervals that ended after `after` and no later than `up_to`.
    pub(crate) fn ended(
        &self,
        after: Option<Time>,
        up_to: Option<Time>,
    ) -> impl Iterator<Item = &Period> {
        let from = after.map_or(0, |after| {
            self.all.partition_point(|period| period.at <= after)
        });
        let to = up_to.map_or(self.all.len(), |up_to| {
            self.all.partition_point(|period| period.at <= up_to)
        });
        self.all.range(from..to.max(from)).map(|period| &**period)
    }

    /// Drops the intervals that were reported before this line.
    pub(crate) fn forget(&mut self, line: Line) {
        while self.all.front().is_some_and(|period| period.line < line) {
            if let Some(period) = self.all.pop_front() {
                self.bytes = self.bytes.saturating_sub(period.bytes());
                self.forgotten += 1;
            }
        }
    }

    /// Same as `bytes`, but recomputed from scratch.
    #[cfg(test)]
    pub(crate) fn counted(&self) -> usize {
        self.all.iter().map(|period| period.bytes()).sum()
    }
}
