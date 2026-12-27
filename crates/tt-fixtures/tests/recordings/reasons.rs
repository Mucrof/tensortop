//! Passes for which it's unknown whether some of the experts were used. An expert has 4,096 bytes
//! in each tensor.

use tt_fixtures::{Ended, Part, Used, Why};

use crate::{after, at_least, exactly, expert, moved, moved_at_least, pass, tensor};

const FIRST: [&str; 2] = ["blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"];
const SECOND: &str = "blk.1.ffn_down_exps.weight";

/// Pass 1 has 5,000 tokens, but only the experts of the first 4,096 were recorded. These used all
/// four experts of the first layer, and seven of the eight in the second layer.
#[test]
fn long_pass_is_exact_only_if_all_experts_were_seen() {
    let used = |part: &Part| after("reasons", 1, 1, part).used;
    assert_eq!(used(&tensor(FIRST[0])), exactly(4 * 4096));
    assert_eq!(used(&tensor(SECOND)), at_least(7 * 4096));
    assert_eq!(
        used(&expert(&[SECOND], 7)),
        Used::Unknown(Why::LongPass { followed: 4096 })
    );
    // There are more tokens than rows, so the size of the embedding table is the limit.
    assert_eq!(used(&tensor("token_embd.weight")), exactly(8192));
}

/// In pass 2 the GPU computed the first layer, so it's unknown which experts were used. A token
/// uses two experts of that layer.
#[test]
fn single_token_pass_has_exact_bytes_without_expert_ids() {
    let stack = after("reasons", 1, 2, &tensor(FIRST[0]));
    assert_eq!(stack.used, exactly(2 * 4096));
    assert_eq!(stack.window.used_bytes, 2 * 4096);
    assert_eq!(stack.window.need_bytes, Some(2 * 4096));
    let one = after("reasons", 1, 2, &expert(&FIRST, 1));
    assert_eq!(one.used, Used::Unknown(Why::OnGpu));
    assert_eq!((one.window.used_in, one.window.unknown_in), (0, 1));
    // In pass 3 the GPU computed the second layer. Each of the two tokens used three experts, but
    // they may have been the same ones.
    let stack = after("reasons", 1, 3, &tensor(SECOND));
    assert_eq!(stack.used, at_least(3 * 4096));
}

/// Pass 4 used expert 1 and another one, whose event was lost. Experts 1 and 3 were read from disk.
#[test]
fn lost_event_makes_unseen_experts_unknown() {
    let of = |number| after("reasons", 1, 4, &expert(&FIRST, number));
    assert_eq!(of(1).used, exactly(2 * 4096));
    assert_eq!(of(1).last_use, Some(4));
    assert_eq!(of(3).used, Used::Unknown(Why::Lost { records: 1 }));
    // Pass 3 is the last one that is known to have used it.
    assert_eq!(of(3).last_use, Some(3));
    let stack = after("reasons", 1, 4, &tensor(FIRST[0]));
    assert_eq!(stack.used, exactly(2 * 4096));
    // Two experts were used, and two were read from disk. Only expert 1 is known to be both.
    assert_eq!(stack.traffic, moved_at_least(2 * 4096, 4096, 0));
    assert_eq!(of(1).traffic, moved(4096, 4096, 0));
    assert_eq!(of(3).traffic, moved_at_least(4096, 0, 0));
}

#[test]
fn use_is_unknown_when_pass_end_is_missing() {
    assert_eq!(pass("reasons", 1, 6).ended, Ended::BrokenOff);
    let used = |part: &Part| after("reasons", 1, 6, part).used;
    assert_eq!(used(&Part::Everything), Used::Unknown(Why::NotEnded));
    assert_eq!(used(&expert(&FIRST, 3)), Used::Unknown(Why::NotEnded));
}
