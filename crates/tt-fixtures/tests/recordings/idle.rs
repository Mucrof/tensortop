//! An engine whose tensors somebody has seen in its memory before it computed anything. In "asked" it
//! computes two passes then, sleeps, and loads its model again.

use tt_fixtures::{InMemory, Part};

use crate::{NOWHERE, after, at_the_end, in_ram, tensor, unknown};

const TABLE: &str = "token_embd.weight";
const FIRST_NORM: &str = "blk.0.attn_norm.weight";
const ATTENTION: &str = "blk.0.attn_output.weight";
const STACK: &str = "blk.0.ffn_up_exps.weight";
const LAST_NORM: &str = "output_norm.weight";

/// The table is in two places, and counts at both. The norm that nobody has found counts at the file.
#[test]
fn what_was_seen_in_memory_is_known_without_a_pass() {
    let everything = at_the_end("idle", 1, 0, &Part::Everything);
    let (file, converted) = (2 * 16384, 16384 + 12288);
    assert_eq!(
        everything.homes,
        [
            in_ram(file, 256),
            in_ram(converted, 4096),
            in_ram(0, 256),
            NOWHERE,
            NOWHERE
        ]
    );
    assert_eq!(everything.unnamed_bytes, 256);
    assert_eq!(everything.only_placed_bytes, 3 * 16384 + 256);
}

/// Where a tensor is after a pass, and whether that was only seen in memory.
fn places(pass: u64, name: &str) -> ([InMemory; 5], bool) {
    let answer = after("asked", 1, pass, &tensor(name));
    assert_eq!(answer.unnamed_bytes, 0);
    (answer.homes, answer.only_placed_bytes > 0)
}

/// The list of the first pass says that it reads the table at the file, and nothing about a copy of it
/// or about the last norm.
#[test]
fn a_list_replaces_what_was_seen_of_its_tensors() {
    let at = |file: InMemory, converted: InMemory, copied: InMemory| {
        [file, converted, copied, NOWHERE, NOWHERE]
    };
    let table = in_ram(16384, 0);
    assert_eq!(places(1, TABLE), (at(table, NOWHERE, NOWHERE), false));
    assert_eq!(places(2, TABLE), (at(table, table, NOWHERE), false));
    let copy = in_ram(12288, 4096);
    for pass in [1, 2] {
        assert_eq!(places(pass, ATTENTION), (at(NOWHERE, copy, NOWHERE), false));
        let norm = at(NOWHERE, NOWHERE, in_ram(0, 256));
        assert_eq!(places(pass, LAST_NORM), (norm, pass == 1));
        let norm = at(in_ram(256, 0), NOWHERE, NOWHERE);
        assert_eq!(places(pass, FIRST_NORM), (norm, false));
    }
}

/// The second line says something else about the attention than the first, and nothing about the norm.
/// Nobody has looked for the new copies yet.
#[test]
fn after_a_load_only_what_was_seen_since_then_counts() {
    let of = |name: &str| at_the_end("asked", 1, 2, &tensor(name));
    let file = |bytes| [in_ram(bytes, 0), NOWHERE, NOWHERE, NOWHERE, NOWHERE];
    assert_eq!(
        (of(TABLE).homes, of(TABLE).unnamed_bytes),
        (file(16384), 16384)
    );
    assert_eq!(of(FIRST_NORM).unnamed_bytes, 256);
    assert_eq!(of(ATTENTION).homes[..3], [NOWHERE, unknown(16384), NOWHERE]);
    assert_eq!(of(LAST_NORM).homes[2..], [NOWHERE, in_ram(256, 0), NOWHERE]);
    assert_eq!(of(STACK).homes[4], unknown(16384));
    assert_eq!(of(STACK).only_placed_bytes, 16384);
    // The engine may read them at the file after all.
    assert_eq!(
        (of(STACK).beside_copy_bytes, of(STACK).beside_at_least),
        (0, true)
    );
}
