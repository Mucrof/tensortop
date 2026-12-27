//! An engine whose tensors were located by a memory scan before its first pass. In "asked" it then
//! computes two passes, goes to sleep, and loads its model again.

use tt_fixtures::{InMemory, Part};

use crate::{NOWHERE, after, at_the_end, in_ram, tensor, unknown};

const TABLE: &str = "token_embd.weight";
const FIRST_NORM: &str = "blk.0.attn_norm.weight";
const ATTENTION: &str = "blk.0.attn_output.weight";
const STACK: &str = "blk.0.ffn_up_exps.weight";
const LAST_NORM: &str = "output_norm.weight";

/// The embedding table is in two locations and counts in both. The first norm wasn't found, so it's
/// assumed to be read from the file.
#[test]
fn locations_from_memory_scan_are_known_without_a_pass() {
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

/// Locations of a tensor after a pass, and whether they are only known from the memory scan.
fn locations(pass: u64, name: &str) -> ([InMemory; 5], bool) {
    let answer = after("asked", 1, pass, &tensor(name));
    assert_eq!(answer.unnamed_bytes, 0);
    (answer.homes, answer.only_placed_bytes > 0)
}

/// According to its graph, the first pass reads the embedding table from the file. The graph
/// contains neither a copy of the table nor the last norm.
#[test]
fn graph_overrides_locations_from_memory_scan() {
    let at = |file: InMemory, converted: InMemory, copied: InMemory| {
        [file, converted, copied, NOWHERE, NOWHERE]
    };
    let table = in_ram(16384, 0);
    assert_eq!(locations(1, TABLE), (at(table, NOWHERE, NOWHERE), false));
    assert_eq!(locations(2, TABLE), (at(table, table, NOWHERE), false));
    let copy = in_ram(12288, 4096);
    for pass in [1, 2] {
        assert_eq!(
            locations(pass, ATTENTION),
            (at(NOWHERE, copy, NOWHERE), false)
        );
        let norm = at(NOWHERE, NOWHERE, in_ram(0, 256));
        assert_eq!(locations(pass, LAST_NORM), (norm, pass == 1));
        let norm = at(in_ram(256, 0), NOWHERE, NOWHERE);
        assert_eq!(locations(pass, FIRST_NORM), (norm, false));
    }
}

/// After the reload, a memory scan reports locations twice. The second report has another location
/// for the attention matrix and doesn't contain the last norm. No snapshot has covered the new
/// copies yet.
#[test]
fn reload_discards_previously_known_locations() {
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
    // The engine might still read them from the file.
    assert_eq!(
        (of(STACK).beside_copy_bytes, of(STACK).beside_at_least),
        (0, true)
    );
}
