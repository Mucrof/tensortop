//! Experts of which nobody knows whether they were used. Each has 4,096 bytes in each tensor.

use tt_fixtures::{Ended, Part, Used, Why};

use crate::{after, at_least, exactly, expert, moved, moved_at_least, pass, tensor};

const FIRST: [&str; 2] = ["blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"];
const SECOND: &str = "blk.1.ffn_down_exps.weight";

/// Pass 1 has 5,000 tokens, and the experts of the first 4,096 were seen: all four of the first
/// layer, and seven of eight of the second one.
#[test]
fn all_experts_seen_leaves_nothing_to_guess() {
    let used = |part: &Part| after("reasons", 1, 1, part).used;
    assert_eq!(used(&tensor(FIRST[0])), exactly(4 * 4096));
    assert_eq!(used(&tensor(SECOND)), at_least(7 * 4096));
    assert_eq!(
        used(&expert(&[SECOND], 7)),
        Used::Unknown(Why::LongPass { followed: 4096 })
    );
    // More tokens than rows.
    assert_eq!(used(&tensor("token_embd.weight")), exactly(8192));
}

/// The GPU computed the first layer in pass 2. A token uses two of its experts.
#[test]
fn one_token_uses_a_known_number_of_unknown_experts() {
    let stack = after("reasons", 1, 2, &tensor(FIRST[0]));
    assert_eq!(stack.used, exactly(2 * 4096));
    assert_eq!(stack.window.used_bytes, 2 * 4096);
    assert_eq!(stack.window.held_bytes, Some(2 * 4096));
    let one = after("reasons", 1, 2, &expert(&FIRST, 1));
    assert_eq!(one.used, Used::Unknown(Why::OnGpu));
    assert_eq!((one.window.used_in, one.window.unknown_in), (0, 1));
    // The GPU computed the second layer in pass 3. Each of the two tokens used three experts, and
    // both can have used the same ones.
    let stack = after("reasons", 1, 3, &tensor(SECOND));
    assert_eq!(stack.used, at_least(3 * 4096));
}

/// Pass 4 used expert 1 and another one, whose number is lost. Experts 1 and 3 came from the disk.
#[test]
fn a_lost_record_leaves_one_expert_open() {
    let of = |number| after("reasons", 1, 4, &expert(&FIRST, number));
    assert_eq!(of(1).used, exactly(2 * 4096));
    assert_eq!(of(1).last_use, Some(4));
    assert_eq!(of(3).used, Used::Unknown(Why::Lost { records: 1 }));
    // Pass 3 is the last that surely used it.
    assert_eq!(of(3).last_use, Some(3));
    let stack = after("reasons", 1, 4, &tensor(FIRST[0]));
    assert_eq!(stack.used, exactly(2 * 4096));
    // Two experts were used and two came from the disk. Only one is known to be in both.
    assert_eq!(stack.traffic, moved_at_least(2 * 4096, 4096, 0));
    assert_eq!(of(1).traffic, moved(4096, 4096, 0));
    assert_eq!(of(3).traffic, moved_at_least(4096, 0, 0));
}

#[test]
fn a_pass_without_an_end_may_have_used_everything() {
    assert_eq!(pass("reasons", 1, 6).ended, Ended::BrokenOff);
    let used = |part: &Part| after("reasons", 1, 6, part).used;
    assert_eq!(used(&Part::Everything), Used::Unknown(Why::NotEnded));
    assert_eq!(used(&expert(&FIRST, 3)), Used::Unknown(Why::NotEnded));
}
