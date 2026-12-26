//! Values that change now and then, and what they were after earlier lines.

use std::collections::VecDeque;

/// The number of an observation, counted from 1. The past is asked for by line and not by time,
/// because two observations can bring the same time.
pub(crate) type Line = u64;

/// A value and what it was before.
#[derive(Debug)]
pub(crate) struct Past<T> {
    /// Each with the line that brought it, oldest first.
    versions: VecDeque<(Line, T)>,
}

impl<T> Default for Past<T> {
    fn default() -> Past<T> {
        Past {
            versions: VecDeque::new(),
        }
    }
}

impl<T: PartialEq> Past<T> {
    pub(crate) fn now(&self) -> Option<&T> {
        self.versions.back().map(|(_, value)| value)
    }

    /// The value after this line. None when it had none yet.
    pub(crate) fn at(&self, line: Line) -> Option<&T> {
        // Most questions are about the present.
        let (newest, value) = self.versions.back()?;
        if *newest <= line {
            return Some(value);
        }
        let later = self.versions.partition_point(|(from, _)| *from <= line);
        let (_, value) = self.versions.get(later.checked_sub(1)?)?;
        Some(value)
    }

    /// Gives the value from this line on. Whether an older one stays behind it.
    pub(crate) fn set(&mut self, line: Line, value: T) -> bool {
        if self.now() == Some(&value) {
            return false;
        }
        self.versions.push_back((line, value));
        self.versions.len() > 1
    }

    pub(crate) fn forget_oldest(&mut self) -> Option<T> {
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
    fn a_value_holds_until_the_next_one_comes() {
        let mut past = Past::default();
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
