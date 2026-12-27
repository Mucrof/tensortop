//! Integer conversions that can't fail on any platform we support. They saturate, so callers don't
//! have to handle an error.

/// Converts a number, such as that of a tensor or an expert, to an index.
pub(crate) fn index(index: u32) -> usize {
    usize::try_from(index).unwrap_or(usize::MAX)
}

/// Converts a length to a count.
pub(crate) fn count(length: usize) -> u64 {
    u64::try_from(length).unwrap_or(u64::MAX)
}
