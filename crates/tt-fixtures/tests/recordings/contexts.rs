//! Only the passes of the main scheduler count, which isn't always the first one.

use tt_fixtures::{ExpectedPass, Part};

use crate::{at_pass, recording, tensor, traffic};

/// Pass number, call number and number of draft passes for each pass that counts at the end.
fn passes(label: &str) -> Vec<(u64, u64, u32)> {
    let recording = recording(label);
    let numbers = |pass: &ExpectedPass| (pass.pass, pass.call, pass.draft_passes);
    recording.passes.iter().map(numbers).collect()
}

/// Calls 1, 2 and 4 belong to the first context, the others to the second. With call 6 the second
/// context has run two passes in a row, so it becomes the main one, and its earlier passes count as
/// well.
#[test]
fn context_with_two_consecutive_passes_becomes_main() {
    assert_eq!(
        passes("contexts"),
        [(1, 3, 0), (2, 5, 0), (3, 6, 0), (4, 7, 0)]
    );
    // Before call 6 there are four lines at the start (header, model, graph and snapshot), three
    // for each of the five earlier passes, and one for the second graph. Call 6 begins on the line
    // after these.
    let lines: Vec<u64> = recording("contexts")
        .passes
        .iter()
        .map(|pass| pass.last_line)
        .collect();
    let call_6 = 4 + 5 * 3 + 1 + 1;
    assert_eq!(lines, [call_6, call_6, call_6 + 2, call_6 + 5]);
}

/// Page 6 was evicted during call 3 and read again during call 4, which doesn't count. Page 3 was
/// evicted during call 5 and read again during call 6.
#[test]
fn traffic_is_attributed_to_the_pass_that_caused_it() {
    let output = |pass| at_pass("contexts", 1, pass, &tensor("output.weight"));
    assert_eq!(output(1).traffic, traffic(0, 0, 4096));
    assert_eq!(output(2).traffic, traffic(0, 0, 0));
    assert_eq!(output(1).locations[0].not_in_ram_bytes, 4096);
    assert_eq!(output(2).locations[0].not_in_ram_bytes, 0);
    let attention = |pass| at_pass("contexts", 1, pass, &tensor("blk.0.attn_output.weight"));
    assert_eq!(attention(2).traffic, traffic(0, 0, 4096));
    assert_eq!(attention(3).traffic, traffic(4096, 4096, 0));
    // What was read during the call of the other context is reported as traffic between the passes.
    let first = recording("contexts").passes[0].clone();
    assert_eq!(first.traffic_after_pass, traffic(4096, 4096, 0));
}

/// The second context has calls 3 to 69. Call 67 is its 65th pass in a row, and there are never that
/// many draft passes.
#[test]
fn smaller_context_becomes_main_after_65_consecutive_passes() {
    let made = passes("smaller");
    let wanted: Vec<(u64, u64, u32)> = (1..=67).map(|pass| (pass, pass + 2, 0)).collect();
    assert_eq!(made, wanted);
    // It never uses the output matrix.
    let output = at_pass("smaller", 1, 67, &tensor("output.weight"));
    assert_eq!(output.last_use, None);
    let total = at_pass("smaller", 1, 67, &Part::WholeModel);
    assert_eq!((total.last_use, total.window.passes), (Some(67), 64));
}

/// The passes in between don't count as draft passes, because their context was the main one at that
/// time.
#[test]
fn larger_context_becomes_main_again_with_its_first_pass() {
    assert_eq!(passes("back"), [(1, 1, 0), (2, 2, 0), (3, 70, 0)]);
}

/// The encoder has calls 2 and 6, which are a part of calls 3 and 7. The main model has calls 1 and
/// 5, and two draft passes in between.
#[test]
fn encoder_is_a_part_of_the_next_pass() {
    assert_eq!(
        passes("encoder"),
        [(1, 1, 0), (1, 3, 0), (2, 4, 0), (2, 5, 2), (3, 7, 0)]
    );
    // Only the encoder uses this tensor. It's evicted during call 4.
    let tensor = |pass| at_pass("encoder", 2, pass, &tensor("fc.weight"));
    assert_eq!(tensor(1).traffic, traffic(4096, 4096, 0));
    assert_eq!(tensor(2).traffic, traffic(0, 0, 4096));
    assert_eq!(tensor(3).traffic, traffic(4096, 4096, 0));
    let last_uses = [1, 2, 3].map(|pass| tensor(pass).last_use);
    assert_eq!(last_uses, [Some(1), Some(1), Some(3)]);
}
