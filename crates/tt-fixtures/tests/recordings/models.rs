//! Two models that work together, and the first one alone with a head that proposes tokens.

use tt_fixtures::{Ended, MadeState, Part, Used};

use crate::{NO_PASSES, after, at_the_end, exactly, in_ram, moved, pass, recording, tensor};

const HEAD: &str = "blk.1.nextn.eh_proj.weight";

/// Call 1 reads the prompt in the first model, calls 2 to 4 are passes of the helper, and call 5
/// checks what it has proposed.
#[test]
fn a_helper_counts_its_own_passes() {
    let calls: Vec<(u64, u32, u64, u32)> = recording("models")
        .passes
        .iter()
        .map(|pass| (pass.call, pass.model, pass.pass, pass.helpers))
        .collect();
    let expected = [
        (1, 1, 1, 0),
        (2, 2, 1, 0),
        (3, 2, 2, 0),
        (4, 2, 3, 0),
        (5, 1, 2, 3),
        // The model has come back under a new number. Calls 7 and 9 are passes of its head.
        (6, 3, 1, 0),
        (8, 3, 2, 1),
        (10, 3, 3, 1),
        (11, 3, 4, 0),
        (12, 3, 5, 0),
    ];
    assert_eq!(calls, expected);
    // Every token of call 5 asks for an output.
    assert!(pass("models", 1, 2).generates);
    assert_eq!(pass("models", 1, 2).disk_shared_with, []);
}

/// The prompt read three rows of 256 bytes and three matrices, one of them from the disk. The last
/// tensor stands in no list, and half of it is in RAM.
#[test]
fn a_model_can_have_two_files() {
    let everything = after("models", 1, 1, &Part::Everything);
    assert_eq!(everything.size_bytes, 73728);
    assert_eq!(everything.homes[0], in_ram(73728 - 4096, 4096));
    assert_eq!(everything.used, exactly(3 * 256 + 3 * 16384));
    assert_eq!(everything.traffic, moved(16384, 16384, 0));
    // Between the two passes a page of the first file left RAM, and the second one read it again.
    assert_eq!(pass("models", 1, 1).read_afterwards, moved(0, 0, 4096));
    let attention = after("models", 1, 2, &tensor("blk.0.attn_output.weight"));
    assert_eq!(attention.traffic, moved(4096, 4096, 0));
    // The helper has read its own output matrix.
    let output = after("models", 2, 1, &tensor("output.weight"));
    assert_eq!(output.traffic, moved(4096, 4096, 0));
}

/// Calls 6 and 7 share a period. Only the head uses the last tensor, but its passes are no passes of
/// the model.
#[test]
fn a_head_uses_what_was_read_with_it() {
    let last = after("models", 3, 1, &tensor(HEAD));
    assert_eq!((last.used, last.last_use), (Used::No, None));
    assert_eq!(last.traffic, moved(8192, 8192, 0));
    // Two rows for call 6, one for call 7.
    let table = after("models", 3, 1, &tensor("token_embd.weight"));
    assert_eq!(table.used, exactly(2 * 256));
    assert_eq!(table.traffic, moved(4096, 3 * 256, 0));
    // Call 9 has a period of its own, between two passes of the model.
    assert_eq!(pass("models", 3, 2).read_afterwards, moved(4096, 4096, 0));
    assert_eq!(
        after("models", 3, 2, &tensor(HEAD)).traffic,
        moved(0, 0, 4096)
    );
}

/// The line of the period that calls 11 and 12 share stands before the end of call 12.
#[test]
fn the_end_of_the_next_pass_can_change_an_answer() {
    let (last, slow) = (pass("models", 3, 4), pass("models", 3, 5));
    assert_eq!(
        (&last.disk_shared_with[..], &slow.disk_shared_with[..]),
        (&[5][..], &[4][..])
    );
    let table = |pass| after("models", 3, pass, &tensor("token_embd.weight")).traffic;
    assert_eq!(table(4), moved(4096, 3 * 256, 0));
    assert_eq!(table(5), moved(4096, 3 * 256, 0));
    assert_eq!(slow.ended, Ended::Took { ns: 2_000_900_000 });
    // Behind the end of call 12 stand its last period, the counters, and the end of the target.
    let lines = recording("models").text.lines().count();
    assert_eq!(last.last_line, u64::try_from(lines).unwrap() - 3);
}

#[test]
fn only_what_is_left_counts_at_the_end() {
    let models = recording("models");
    assert_eq!(models.models, [3]);
    let sources = ["tensors", "experts", "ram", "disk"].map(|source| (source, MadeState::Working));
    let others = [("touched", MadeState::Off), ("text", MadeState::Working)];
    let expected = sources.into_iter().chain(others);
    let expected: Vec<(String, MadeState)> = expected
        .map(|(source, state)| (source.to_owned(), state))
        .collect();
    assert_eq!(models.sources, expected);
    assert_eq!(
        models.lost,
        [("tensors".to_owned(), 1), ("disk".to_owned(), 2 + 3)]
    );
    // Three passes of the model have generated since it came back, and nobody has seen the disk in
    // one of them. The last pass reads a prompt.
    let now = at_the_end("models", 3, 5, &tensor("output.weight"));
    assert_eq!((now.window.passes, now.window.used_in), (3, 3));
    assert_eq!(now.window.traffic, None);
    assert_eq!((now.prompt.passes, now.prompt.used_bytes), (1, 16384));
    assert_eq!(after("models", 3, 4, &tensor(HEAD)).prompt, NO_PASSES);
}

#[test]
fn text_comes_through_as_it_was() {
    let text = pass("models", 3, 1).text.as_deref();
    assert_eq!(text, Some("\"\\ \u{1}\r\n\t\u{7f}/ µ \u{2028}\u{1f600}"));
    let line = r#""text":"\"\\ \u0001\u000d\u000a\u0009"#;
    assert!(recording("models").text.contains(line));
}
