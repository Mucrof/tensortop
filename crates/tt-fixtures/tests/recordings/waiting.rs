//! An engine whose first pass was not seen yet, or has just been. In "waiting" the lines list pages 0
//! and 6 as in RAM, and page 12 as dropped.

use tt_fixtures::{Answer, InMemory, Part, Used};

use crate::{NO_PASSES, NOWHERE, after, at_the_end, expert, in_ram, recording, tensor};

const STACK: &str = "blk.0.ffn_down_exps.weight";
const ATTENTION: &str = "blk.0.attn_output.weight";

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
            unnamed_bytes: 47360,
            only_placed_bytes: 0,
            beside_copy_bytes: 0,
            beside_at_least: false,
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

/// A list has named the attention and the stack, but the last look came before it. Two of pages 7 to
/// 11 have left since then.
#[test]
fn what_the_last_look_counted_is_not_taken_for_listed() {
    let homes = |part: &Part| after("attached", 1, 1, part).homes[0];
    // Page 5, which is only counted, and half of page 6.
    assert_eq!(homes(&tensor(ATTENTION)), in_ram(4096 + 2048, 0));
    // Its parts of pages 6 and 12 are listed.
    let in_ram_bytes = 2048 + 3 * 4096 + 2048;
    assert_eq!(homes(&tensor(STACK)), in_ram(in_ram_bytes, 2 * 4096));
    let first = InMemory {
        in_ram_bytes: 2048,
        not_in_ram_bytes: 0,
        unknown_bytes: 4096,
    };
    assert_eq!(homes(&expert(&[STACK], 0)), first);
    // A row, the attention, two experts and the norm: nobody has said in which units they lie.
    let need = after("attached", 1, 1, &Part::Everything).window.need_bytes;
    assert_eq!(need, Some(256 + 6144 + 2 * 6144 + 256));
}

/// The second look has listed the attention. The list of pass 2 reads two of its rows.
#[test]
fn what_the_last_look_listed_is_known_page_by_page() {
    let of = |part: &Part| after("attached", 1, 2, part);
    let attention = of(&tensor(ATTENTION));
    assert_eq!(attention.homes[0], in_ram(6144, 0));
    let first_rows = Part::Bytes {
        tensor: ATTENTION.to_owned(),
        start: 0,
        end: 1024,
    };
    assert_eq!(of(&first_rows).homes[0], in_ram(1024, 0));
    // Page 8, which was there, and page 9, which the pass has read.
    assert_eq!(of(&expert(&[STACK], 1)).homes[0], in_ram(6144, 0));
    assert_eq!(attention.prompt.need_bytes, Some(2 * 128));
    // Pass 1 has read all of it, and its units are known by now: pages 5 and 6.
    assert_eq!(attention.window.need_bytes, Some(2 * 4096));
}
