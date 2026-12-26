//! An engine without a pass. The lines list pages 0 and 6 as in RAM, and page 12 as dropped.

use tt_fixtures::{Answer, InMemory, Part, Used};

use crate::{NO_PASSES, NOWHERE, at_the_end, expert, in_ram, recording};

const STACK: &str = "blk.0.ffn_down_exps.weight";

/// Nothing has been used yet, and a tensor counts at the file as long as no list says where it is
/// read.
#[test]
fn before_the_first_pass_only_memory_is_known() {
    let waiting = recording("waiting");
    assert_eq!((waiting.passes.len(), waiting.answers.len()), (0, 0));
    // The table: 8,192 less 4,096. The attention: page 5 and half of page 6. The stack: the other
    // half of page 6, and 20,480 less 8,192. The norm was in page 12.
    let in_ram_bytes = 4096 + 6144 + 14336;
    assert_eq!(
        at_the_end("waiting", 1, 0, &Part::Everything),
        Answer {
            model: 1,
            pass: 0,
            part: Part::Everything,
            size_bytes: 47360,
            homes: [
                in_ram(in_ram_bytes, 47360 - in_ram_bytes),
                NOWHERE,
                NOWHERE,
                NOWHERE,
                NOWHERE
            ],
            beside_copy_bytes: 0,
            used: Used::No,
            traffic: None,
            last_use: None,
            window: NO_PASSES,
            prompt: NO_PASSES,
        }
    );
}

/// Expert 0 has half of page 6 and all of page 7, expert 3 all of page 11 and half of page 12. Of
/// pages 7 to 11 only the sum is known.
#[test]
fn of_an_expert_only_the_listed_pages_are_known() {
    let first = at_the_end("waiting", 1, 0, &expert(&[STACK], 0));
    let expected = InMemory {
        in_ram_bytes: 2048,
        not_in_ram_bytes: 0,
        unknown_bytes: 4096,
    };
    assert_eq!(first.homes[0], expected);
    let last = at_the_end("waiting", 1, 0, &expert(&[STACK], 3));
    let expected = InMemory {
        in_ram_bytes: 0,
        not_in_ram_bytes: 2048,
        unknown_bytes: 4096,
    };
    assert_eq!(last.homes[0], expected);
}
