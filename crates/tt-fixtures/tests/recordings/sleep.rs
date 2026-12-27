//! A server that unloads its model and loads it again. After each load the whole file is in RAM.
//! While the server is asleep, some of it is evicted.

use tt_fixtures::{Part, RamBytes};

use crate::{NO_BYTES, at_end, at_pass, expert, in_ram, pass, recording, tensor, unknown};

const ATTENTION: &str = "blk.0.attn_output.weight";
const STACK: &str = "blk.0.ffn_up_exps.weight";

/// Bytes of the attention matrix after a pass, in the file and in the repacked copy.
fn attention(pass: u64) -> [RamBytes; 2] {
    let locations = at_pass("sleep", 1, pass, &tensor(ATTENTION)).locations;
    assert_eq!(locations[2..], [NO_BYTES; 3]);
    [locations[0], locations[1]]
}

#[test]
fn passes_continue_after_model_is_reloaded() {
    let sleep = recording("sleep");
    let passes: Vec<(u32, u64)> = sleep
        .passes
        .iter()
        .map(|pass| (pass.model, pass.pass))
        .collect();
    assert_eq!(
        passes,
        (1..=6).map(|number| (1, number)).collect::<Vec<_>>()
    );
    assert!(sleep.passes.iter().all(|pass| pass.draft_passes == 0));
}

/// Pass 3 is the first one after a reload. According to its graph, the attention matrix is repacked
/// again, but it's unknown whether the new copy is in RAM until the next snapshot. That one is
/// taken before the last interval of pass 4 is reported. The model is reloaded once more for pass
/// 6.
#[test]
fn residency_of_copy_is_unknown_after_reload() {
    let [all, none] = [in_ram(16384, 0), NO_BYTES];
    assert_eq!(attention(1), [none, all]);
    assert_eq!(attention(2), [none, all]);
    assert_eq!(attention(3), [none, unknown(16384)]);
    assert_eq!(attention(4), [none, all]);
    assert_eq!(attention(5), [none, all]);
    assert_eq!(attention(6), [none, unknown(16384)]);
}

/// While the server was asleep, pages 7 to 10 were evicted (two of the attention matrix, and two
/// experts), and so were two pages of the embedding table. Loading the model read all of them
/// again.
#[test]
fn reads_during_load_are_not_attributed_to_a_pass() {
    let between = pass("sleep", 1, 2).traffic_after_pass.unwrap();
    assert_eq!(
        (between.read_bytes, between.evicted_bytes),
        (6 * 4096, 6 * 4096)
    );
    let third = at_pass("sleep", 1, 3, &Part::WholeModel);
    assert_eq!(third.traffic.unwrap().read_bytes, 0);
    assert_eq!(
        at_pass("sleep", 1, 3, &expert(&[STACK], 0)).locations[0],
        in_ram(4096, 0)
    );
}

/// The four pages of the attention matrix in the file were evicted. While the model is loaded, the
/// engine reads a copy of that matrix. While the server is asleep there are no copies, so all
/// tensors are assumed to be read from the file.
#[test]
fn locations_are_unknown_while_server_sleeps() {
    let total = at_end("sleep", 1, 6, &Part::WholeModel);
    assert_eq!(total.locations[0], in_ram(3 * 16384, 16384));
    assert_eq!(total.locations[1..], [NO_BYTES; 4]);
    assert_eq!(total.assumed_file_bytes, 4 * 16384);
    assert_eq!(recording("sleep").models, [1]);
}
