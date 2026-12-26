//! From bytes to pages and back.

use crate::ByteRange;

/// The size of a page in bytes. It is asked from the system or read from a recording, never
/// assumed.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct PageSize(u64);

/// Pages of one file, from `start` up to, but not including, `end`.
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
    /// None when it is no power of two from 512 bytes to 1 GiB. Larger pages do not exist, and bytes
    /// counted by them would not fit into a number.
    pub fn new(bytes: u64) -> Option<PageSize> {
        let is_size = bytes.is_power_of_two() && (512..=1 << 30).contains(&bytes);
        is_size.then_some(PageSize(bytes))
    }

    pub fn bytes(self) -> u64 {
        self.0
    }

    /// The pages that hold at least one of these bytes.
    pub fn touched(self, bytes: &ByteRange) -> PageRange {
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

    /// The pages that hold nothing but these bytes.
    pub fn filled(self, bytes: &ByteRange) -> PageRange {
        let start = bytes.start.div_ceil(self.0);
        PageRange {
            start,
            end: (bytes.end / self.0).max(start),
        }
    }

    /// How many of these bytes lie in the pages.
    pub fn shared_bytes(self, pages: PageRange, bytes: &ByteRange) -> u64 {
        let start = pages.start.saturating_mul(self.0).max(bytes.start);
        let end = pages.end.saturating_mul(self.0).min(bytes.end);
        end.saturating_sub(start)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FileNo;

    fn bytes(start: u64, end: u64) -> ByteRange {
        let file = FileNo(0);
        ByteRange { file, start, end }
    }

    #[test]
    fn a_size_that_no_page_has_is_refused() {
        for wrong in [0, 1, 256, 4095, 4097, 12288, 2 << 30, 1 << 63] {
            assert_eq!(PageSize::new(wrong), None, "{wrong}");
        }
        for right in [512, 4096, 16384, 65536, 2 << 20, 1 << 30] {
            assert_eq!(PageSize::new(right).map(PageSize::bytes), Some(right));
        }
    }

    #[test]
    fn a_page_is_touched_by_one_byte_and_filled_by_all_of_them() {
        let size = PageSize::new(4096).unwrap();
        // Bytes from, to: pages touched from, to; pages filled, None for no page.
        let table = [
            ((0, 4096), (0, 1), Some((0, 1))),
            ((0, 1), (0, 1), None),
            ((4095, 4097), (0, 2), None),
            ((1, 4096), (0, 1), None),
            ((1, 8192), (0, 2), Some((1, 2))),
            ((4096, 12287), (1, 3), Some((1, 2))),
            ((4096, 12289), (1, 4), Some((1, 3))),
        ];
        for ((start, end), touched, filled) in table {
            let bytes = bytes(start, end);
            let pages = size.touched(&bytes);
            assert_eq!((pages.start, pages.end), touched, "{bytes:?}");
            let pages = size.filled(&bytes);
            let pages = (!pages.is_empty()).then_some((pages.start, pages.end));
            assert_eq!(pages, filled, "{bytes:?}");
        }
    }

    #[test]
    fn no_bytes_are_in_no_page() {
        let size = PageSize::new(4096).unwrap();
        for place in [0, 1, 4096, 5000, u64::MAX] {
            let nothing = bytes(place, place);
            assert!(size.touched(&nothing).is_empty(), "{place}");
            assert!(size.filled(&nothing).is_empty(), "{place}");
        }
    }

    #[test]
    fn neighbours_share_a_page_and_every_byte_counts_once() {
        let size = PageSize::new(4096).unwrap();
        let tensors = [bytes(0, 100), bytes(100, 5000), bytes(5000, 12288)];
        // One line for each page: how many bytes of each tensor it holds.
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
