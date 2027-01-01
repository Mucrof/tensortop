//! An engine whose tensors were located by a memory scan before its first pass. In "asked" it then
//! computes three passes, goes to sleep, and loads its model again.

use tt_fixtures::{Part, RamBytes};

use crate::{NO_BYTES, at_end, at_pass, in_ram, recording, tensor, unknown};

const TABLE: &str = "token_embd.weight";
const FIRST_NORM: &str = "blk.0.attn_norm.weight";
const ATTENTION: &str = "blk.0.attn_output.weight";
const STACK: &str = "blk.0.ffn_up_exps.weight";
const LAST_NORM: &str = "output_norm.weight";

/// The embedding table is in two locations and counts in both. The first norm wasn't found, so it's
/// assumed to be read from the file.
#[test]
fn locations_from_memory_scan_are_known_without_a_pass() {
    let everything = at_end("idle", 1, 0, &Part::WholeModel);
    let (file, converted) = (2 * 16384, 16384 + 12288);
    assert_eq!(
        everything.locations,
        [
            in_ram(file, 256),
            in_ram(converted, 4096),
            in_ram(0, 256),
            NO_BYTES,
            NO_BYTES
        ]
    );
    assert_eq!(everything.assumed_file_bytes, 256);
    assert_eq!(everything.scan_only_bytes, 3 * 16384 + 256);
}

/// Locations of a tensor after a pass, and whether they are only known from the memory scan.
fn locations(pass: u64, name: &str) -> ([RamBytes; 5], bool) {
    let expected = at_pass("asked", 1, pass, &tensor(name));
    assert_eq!(expected.assumed_file_bytes, 0);
    (expected.locations, expected.scan_only_bytes > 0)
}

/// According to its graph, the first pass reads the embedding table from the file. The graph
/// contains neither a copy of the table nor the last norm.
#[test]
fn graph_overrides_locations_from_memory_scan() {
    let at = |file: RamBytes, converted: RamBytes, copied: RamBytes| {
        [file, converted, copied, NO_BYTES, NO_BYTES]
    };
    let table = in_ram(16384, 0);
    assert_eq!(locations(1, TABLE), (at(table, NO_BYTES, NO_BYTES), false));
    assert_eq!(locations(2, TABLE), (at(table, table, NO_BYTES), false));
    let copy = in_ram(12288, 4096);
    for pass in [1, 2] {
        assert_eq!(
            locations(pass, ATTENTION),
            (at(NO_BYTES, copy, NO_BYTES), false)
        );
        let norm = at(NO_BYTES, NO_BYTES, in_ram(0, 256));
        assert_eq!(locations(pass, LAST_NORM), (norm, pass == 1));
        let norm = at(in_ram(256, 0), NO_BYTES, NO_BYTES);
        assert_eq!(locations(pass, FIRST_NORM), (norm, false));
    }
}

/// The prompt has three tokens, and the second pass only processes the last one.
#[test]
fn last_token_of_the_prompt_isnt_generated() {
    let passes = recording("asked").passes.iter();
    let generates: Vec<bool> = passes.map(|pass| pass.generates).collect();
    assert_eq!(generates, [false, false, true]);
}

/// After the reload, a memory scan reports locations twice. The second report has another location
/// for the attention matrix and doesn't contain the last norm. No snapshot has covered the new
/// copies yet.
#[test]
fn reload_discards_previously_known_locations() {
    let stats_of = |name: &str| at_end("asked", 1, 3, &tensor(name));
    let file = |bytes| [in_ram(bytes, 0), NO_BYTES, NO_BYTES, NO_BYTES, NO_BYTES];
    assert_eq!(
        (
            stats_of(TABLE).locations,
            stats_of(TABLE).assumed_file_bytes
        ),
        (file(16384), 16384)
    );
    assert_eq!(stats_of(FIRST_NORM).assumed_file_bytes, 256);
    assert_eq!(
        stats_of(ATTENTION).locations[..3],
        [NO_BYTES, unknown(16384), NO_BYTES]
    );
    assert_eq!(
        stats_of(LAST_NORM).locations[2..],
        [NO_BYTES, in_ram(256, 0), NO_BYTES]
    );
    assert_eq!(stats_of(STACK).locations[4], unknown(16384));
    assert_eq!(stats_of(STACK).scan_only_bytes, 16384);
    // The engine might still read them from the file.
    assert_eq!(
        (
            stats_of(STACK).unused_cache_bytes,
            stats_of(STACK).unused_cache_at_least
        ),
        (0, true)
    );
}
