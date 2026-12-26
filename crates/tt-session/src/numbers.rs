//! Conversions of numbers that always fit on the machines on which this runs.

/// A number as a place in a list.
pub(crate) fn place(no: u32) -> usize {
    usize::try_from(no).unwrap_or(usize::MAX)
}

/// A length as a count.
pub(crate) fn count(length: usize) -> u64 {
    u64::try_from(length).unwrap_or(u64::MAX)
}
