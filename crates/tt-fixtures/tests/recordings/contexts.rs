//! Only the passes of one scheduler count, and it is not always the first one.

use tt_fixtures::{MadePass, Part};

use crate::{after, moved, recording, tensor};

/// The numbers and the calls of the passes that count at the end, and the helpers of each.
fn passes(label: &str) -> Vec<(u64, u64, u32)> {
    let made = recording(label);
    let told = |pass: &MadePass| (pass.pass, pass.call, pass.helpers);
    made.passes.iter().map(told).collect()
}

/// Calls 1, 2 and 4 belong to the first context. The passes of the second one count from call 6 on,
/// also those before it.
#[test]
fn a_context_that_is_used_twice_in_a_row_takes_the_place_of_the_other() {
    assert_eq!(
        passes("contexts"),
        [(1, 3, 0), (2, 5, 0), (3, 6, 0), (4, 7, 0)]
    );
    // Three lines before the first pass, three for each of them, and one for the second list. Call
    // 6 begins behind the five passes before it.
    let lines: Vec<u64> = recording("contexts")
        .passes
        .iter()
        .map(|pass| pass.last_line)
        .collect();
    let call_6 = 4 + 5 * 3 + 1 + 1;
    assert_eq!(lines, [call_6, call_6, call_6 + 2, call_6 + 5]);
}

/// Page 6 left RAM during call 3 and came back during call 4, which does not count. Page 3 left it
/// during call 5 and came back during call 6.
#[test]
fn what_was_read_belongs_to_the_pass_that_read_it() {
    let output = |pass| after("contexts", 1, pass, &tensor("output.weight"));
    assert_eq!(output(1).traffic, moved(0, 0, 4096));
    assert_eq!(output(2).traffic, moved(0, 0, 0));
    assert_eq!(output(1).homes[0].not_in_ram_bytes, 4096);
    assert_eq!(output(2).homes[0].not_in_ram_bytes, 0);
    let attention = |pass| after("contexts", 1, pass, &tensor("blk.0.attn_output.weight"));
    assert_eq!(attention(2).traffic, moved(0, 0, 4096));
    assert_eq!(attention(3).traffic, moved(4096, 4096, 0));
    // What the call of the other context read stands between the passes.
    let first = recording("contexts").passes[0].clone();
    assert_eq!(first.read_afterwards, moved(4096, 4096, 0));
}

/// The second context has calls 3 to 69, and with call 67 it has more than a helper ever has.
#[test]
fn a_context_that_reads_less_counts_when_it_does_not_look_like_a_helper() {
    let made = passes("smaller");
    let wanted: Vec<(u64, u64, u32)> = (1..=67).map(|pass| (pass, pass + 2, 0)).collect();
    assert_eq!(made, wanted);
    // It never uses the output.
    let output = after("smaller", 1, 67, &tensor("output.weight"));
    assert_eq!(output.last_use, None);
    let whole = after("smaller", 1, 67, &Part::Everything);
    assert_eq!((whole.last_use, whole.window.passes), (Some(67), 64));
}

/// The passes between are not taken for those of a helper, because they counted themselves.
#[test]
fn the_larger_context_counts_again_as_soon_as_it_is_used() {
    assert_eq!(passes("back"), [(1, 1, 0), (2, 2, 0), (3, 70, 0)]);
}
