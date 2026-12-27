//! How much RAM the used bytes need if the page cache has folios of 1, 16 and 512 pages.

use tt_fixtures::Part;

use crate::at_pass;

const STACK: &str = "blk.0.ffn_down_exps.weight";

/// Pass 1 used experts 0 and 6, which are pages 449 to 458 and 509 to 518. They need the folio of
/// 512 pages and the one of 16 pages after it. The output matrix has eight single pages, and a row
/// has 512 bytes.
#[test]
fn needed_ram_counts_whole_folios() {
    let after_pass = |pass| at_pass("units", 1, pass, &Part::WholeModel);
    let need_bytes = (512 + 16 + 8) * 4096 + 512;
    assert_eq!(after_pass(1).window.need_bytes, Some(need_bytes));
    // Pass 2 used another row, and experts 4 and 5, which are in the first folio too.
    assert_eq!(after_pass(2).window.need_bytes, Some(need_bytes + 512));
}

/// Pass 2 used expert 4. The large folio had been evicted before, and the pages that the pass
/// needed were read in folios of 16 pages. Later the kernel merges them into a large one again.
#[test]
fn needed_ram_uses_most_recent_folio_size() {
    let few = Part::Bytes {
        tensor: STACK.to_owned(),
        start: 163_940,
        end: 164_040,
    };
    let need_bytes = |pass| at_pass("units", 1, pass, &few).window.need_bytes;
    assert_eq!(need_bytes(1), Some(0));
    assert_eq!(need_bytes(2), Some(16 * 4096));
    assert_eq!(need_bytes(4), Some(512 * 4096));
}
