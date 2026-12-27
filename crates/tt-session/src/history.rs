//! Values that change occasionally, with their history.

use std::collections::VecDeque;

/// Number of an observation, counted from 1. History is indexed by line instead of time, because
/// two observations can have the same timestamp.
pub(crate) type Line = u64;

/// A value and its previous versions.
#[derive(Debug)]
pub(crate) struct History<T> {
    /// Each version with the line at which it was set, oldest first.
    versions: VecDeque<(Line, T)>,
}

impl<T> Default for History<T> {
    fn default() -> History<T> {
        History {
            versions: VecDeque::new(),
        }
    }
}

impl<T: PartialEq> History<T> {
    pub(crate) fn latest(&self) -> Option<&T> {
        self.versions.back().map(|(_, value)| value)
    }

    /// Returns the value as of this line. `None` if it hadn't been set yet.
    pub(crate) fn at(&self, line: Line) -> Option<&T> {
        // Most queries are about the latest state.
        let (newest, value) = self.versions.back()?;
        if *newest <= line {
            return Some(value);
        }
        let index = self.versions.partition_point(|(from, _)| *from <= line);
        let (_, value) = self.versions.get(index.checked_sub(1)?)?;
        Some(value)
    }

    /// Sets the value from this line on. Returns whether it replaced a different one.
    pub(crate) fn set(&mut self, line: Line, value: T) -> bool {
        if self.latest() == Some(&value) {
            return false;
        }
        self.versions.push_back((line, value));
        self.versions.len() > 1
    }

    pub(crate) fn drop_oldest(&mut self) -> Option<T> {
        self.versions.pop_front().map(|(_, value)| value)
    }

    #[cfg(test)]
    pub(crate) fn sum(&self, bytes: impl Fn(&T) -> usize) -> usize {
        self.versions.iter().map(|(_, value)| bytes(value)).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn value_is_valid_until_replaced() {
        let mut past = History::default();
        assert!(!past.set(3, 'a'));
        assert!(!past.set(5, 'a'));
        assert!(past.set(7, 'b'));
        let at = |line| past.at(line).copied();
        assert_eq!(
            [at(2), at(3), at(6), at(7), at(99)].map(|v| v.unwrap_or('-')),
            ['-', 'a', 'a', 'b', 'b']
        );
    }
}
