//! Conversion between byte ranges and pages.

use crate::ByteRange;

/// Page size in bytes. It has to come from the system or from a recording, because it isn't always
/// 4 KiB.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct PageSize(u64);

/// Range of pages in a file. `end` is exclusive.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct PageRange {
    pub start: u64,
    pub end: u64,
}

impl PageRange {
    pub fn is_empty(&self) -> bool {
        self.end <= self.start
    }
}

impl PageSize {
    /// Returns `None` unless `bytes` is a power of two from 512 bytes to 1 GiB. Larger pages don't
    /// exist, and could overflow the conversion from pages to bytes.
    pub fn new(bytes: u64) -> Option<PageSize> {
        let is_size = bytes.is_power_of_two() && (512..=1 << 30).contains(&bytes);
        is_size.then_some(PageSize(bytes))
    }

    pub fn bytes(self) -> u64 {
        self.0
    }

    /// Returns the pages that contain at least one of these bytes.
    pub fn overlapping(self, bytes: &ByteRange) -> PageRange {
        if bytes.is_empty() {
            let page = bytes.start / self.0;
            return PageRange {
                start: page,
                end: page,
            };
        }
        PageRange {
            start: bytes.start / self.0,
            end: bytes.end.div_ceil(self.0),
        }
    }

    /// Returns the pages that contain only these bytes.
    pub fn contained(self, bytes: &ByteRange) -> PageRange {
        let start = bytes.start.div_ceil(self.0);
        PageRange {
            start,
            end: (bytes.end / self.0).max(start),
        }
    }

    /// Returns how many of these bytes are in `pages`.
    pub fn shared_bytes(self, pages: PageRange, bytes: &ByteRange) -> u64 {
        let start = pages.start.saturating_mul(self.0).max(bytes.start);
        let end = pages.end.saturating_mul(self.0).min(bytes.end);
        end.saturating_sub(start)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FileIndex;

    fn bytes(start: u64, end: u64) -> ByteRange {
        let file = FileIndex(0);
        ByteRange { file, start, end }
    }

    #[test]
    fn invalid_page_sizes_are_rejected() {
        for wrong in [0, 1, 256, 4095, 4097, 12288, 2 << 30, 1 << 63] {
            assert_eq!(PageSize::new(wrong), None, "{wrong}");
        }
        for right in [512, 4096, 16384, 65536, 2 << 20, 1 << 30] {
            assert_eq!(PageSize::new(right).map(PageSize::bytes), Some(right));
        }
    }

    #[test]
    fn overlapping_rounds_outward_and_contained_rounds_inward() {
        let size = PageSize::new(4096).unwrap();
        // Byte range, overlapping pages, contained pages (`None` if there are none).
        let table = [
            ((0, 4096), (0, 1), Some((0, 1))),
            ((0, 1), (0, 1), None),
            ((4095, 4097), (0, 2), None),
            ((1, 4096), (0, 1), None),
            ((1, 8192), (0, 2), Some((1, 2))),
            ((4096, 12287), (1, 3), Some((1, 2))),
            ((4096, 12289), (1, 4), Some((1, 3))),
        ];
        for ((start, end), overlapping, contained) in table {
            let bytes = bytes(start, end);
            let pages = size.overlapping(&bytes);
            assert_eq!((pages.start, pages.end), overlapping, "{bytes:?}");
            let pages = size.contained(&bytes);
            let pages = (!pages.is_empty()).then_some((pages.start, pages.end));
            assert_eq!(pages, contained, "{bytes:?}");
        }
    }

    #[test]
    fn empty_range_covers_no_pages() {
        let size = PageSize::new(4096).unwrap();
        for offset in [0, 1, 4096, 5000, u64::MAX] {
            let nothing = bytes(offset, offset);
            assert!(size.overlapping(&nothing).is_empty(), "{offset}");
            assert!(size.contained(&nothing).is_empty(), "{offset}");
        }
    }

    #[test]
    fn shared_bytes_splits_a_page_between_adjacent_tensors() {
        let size = PageSize::new(4096).unwrap();
        let tensors = [bytes(0, 100), bytes(100, 5000), bytes(5000, 12288)];
        // One row per page, with the number of bytes from each tensor.
        let table = [[100, 3996, 0], [0, 904, 3192], [0, 0, 4096]];
        for (page, expected) in (0..).zip(table) {
            let pages = PageRange {
                start: page,
                end: page + 1,
            };
            let shared = tensors.map(|tensor| size.shared_bytes(pages, &tensor));
            assert_eq!(shared, expected, "page {page}");
        }
    }
}
