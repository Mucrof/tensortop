//! What the used bytes really take in RAM, when the kernel keeps pages in units of 1, 16 and 512.

use tt_fixtures::Part;

use crate::after;

const STACK: &str = "blk.0.ffn_down_exps.weight";

/// Pass 1 used experts 0 and 6, pages 449 to 458 and 509 to 518: the unit of 512 pages, and the one
/// of 16 behind it. The output matrix has eight pages alone, and a row has 512 bytes.
#[test]
fn a_used_byte_holds_its_whole_unit() {
    let after_pass = |pass| after("units", 1, pass, &Part::Everything);
    let held_bytes = (512 + 16 + 8) * 4096 + 512;
    assert_eq!(after_pass(1).window.held_bytes, Some(held_bytes));
    // Pass 2 used experts 4 and 5, which lie in the first unit as well, and another row.
    assert_eq!(after_pass(2).window.held_bytes, Some(held_bytes + 512));
}

/// Pass 2 used expert 4. The large unit had left RAM before, and what the pass needed of it came in
/// units of 16 pages. Later the kernel joins them again.
#[test]
fn a_byte_lies_in_the_unit_that_was_seen_last() {
    let few = Part::Bytes {
        tensor: STACK.to_owned(),
        start: 163_940,
        end: 164_040,
    };
    let held_bytes = |pass| after("units", 1, pass, &few).window.held_bytes;
    assert_eq!(held_bytes(1), Some(0));
    assert_eq!(held_bytes(2), Some(16 * 4096));
    assert_eq!(held_bytes(4), Some(512 * 4096));
}
