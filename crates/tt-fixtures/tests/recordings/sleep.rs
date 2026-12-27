//! A server that gives its model back and loads it again. Everything is in RAM after each load, and
//! while the server sleeps, other programs take some of it.

use tt_fixtures::{InMemory, Part};

use crate::{NOWHERE, after, at_the_end, expert, in_ram, pass, recording, tensor, unknown};

const ATTENTION: &str = "blk.0.attn_output.weight";
const STACK: &str = "blk.0.ffn_up_exps.weight";

/// Where the attention is after a pass: at the file, or as a converted copy.
fn attention(pass: u64) -> [InMemory; 2] {
    let homes = after("sleep", 1, pass, &tensor(ATTENTION)).homes;
    assert_eq!(homes[2..], [NOWHERE; 3]);
    [homes[0], homes[1]]
}

#[test]
fn the_passes_before_and_after_a_sleep_are_those_of_one_model() {
    let sleep = recording("sleep");
    let passes: Vec<(u32, u64)> = sleep.passes.iter().map(|of| (of.model, of.pass)).collect();
    assert_eq!(passes, (1..=6).map(|no| (1, no)).collect::<Vec<_>>());
    assert!(sleep.passes.iter().all(|pass| pass.helpers == 0));
}

/// Pass 3 is the first one after a load, and its list says that the attention is read from a copy
/// again. Somebody looks for that one in RAM before the last period of pass 4 is told. The server is
/// loaded once more for pass 6.
#[test]
fn a_copy_that_was_given_back_is_not_the_new_one() {
    let [all, none] = [in_ram(16384, 0), NOWHERE];
    assert_eq!(attention(1), [none, all]);
    assert_eq!(attention(2), [none, all]);
    assert_eq!(attention(3), [none, unknown(16384)]);
    assert_eq!(attention(4), [none, all]);
    assert_eq!(attention(5), [none, all]);
    assert_eq!(attention(6), [none, unknown(16384)]);
}

/// Pages 7 to 10 left while the server slept: two of the attention and those of two experts. So did
/// two pages of the token table. All of them came back with the load.
#[test]
fn what_a_load_reads_belongs_to_no_pass() {
    let between = pass("sleep", 1, 2).read_afterwards.unwrap();
    assert_eq!(
        (between.read_bytes, between.dropped_bytes),
        (6 * 4096, 6 * 4096)
    );
    let third = after("sleep", 1, 3, &Part::Everything);
    assert_eq!(third.traffic.unwrap().read_bytes, 0);
    assert_eq!(
        after("sleep", 1, 3, &expert(&[STACK], 0)).homes[0],
        in_ram(4096, 0)
    );
}

/// The four pages of the attention at the file have left. Nobody reads them there, but while the
/// server sleeps no list says so.
#[test]
fn a_sleeping_server_reads_its_model_nowhere() {
    let whole = at_the_end("sleep", 1, 6, &Part::Everything);
    assert_eq!(whole.homes[0], in_ram(3 * 16384, 16384));
    assert_eq!(whole.homes[1..], [NOWHERE; 4]);
    assert_eq!(whole.unnamed_bytes, 4 * 16384);
    assert_eq!(recording("sleep").models, [1]);
}
