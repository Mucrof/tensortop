//! A main model with a draft model, and then the main model alone with an MTP head.

use tt_fixtures::{ExpectedEnd, ExpectedSourceState, ExpectedUsage, Part};

use crate::{EMPTY_RANGE, at_end, at_pass, exactly, in_ram, pass, recording, tensor, traffic};

const HEAD: &str = "blk.1.nextn.eh_proj.weight";

/// Call 1 processes the prompt in the main model, calls 2 to 4 are passes of the draft model, and
/// call 5 checks the tokens that it proposed.
#[test]
fn draft_model_passes_are_numbered_separately() {
    let calls: Vec<(u64, u32, u64, u32)> = recording("models")
        .passes
        .iter()
        .map(|pass| (pass.call, pass.model, pass.pass, pass.draft_passes))
        .collect();
    let expected = [
        (1, 1, 1, 0),
        (2, 2, 1, 0),
        (3, 2, 2, 0),
        (4, 2, 3, 0),
        (5, 1, 2, 3),
        // The model was loaded again and got a new number. Calls 7 and 9 are passes of its MTP
        // head.
        (6, 3, 1, 0),
        (8, 3, 2, 1),
        (10, 3, 3, 1),
        (11, 3, 4, 0),
        (12, 3, 5, 0),
    ];
    assert_eq!(calls, expected);
    // Every token of call 5 requests logits.
    assert!(pass("models", 1, 2).generates);
    assert_eq!(pass("models", 1, 2).disk_shared_with, []);
}

/// The prompt pass used three rows of 256 bytes and three matrices, one of which it read from disk.
/// The last tensor isn't in any graph, and half of it is in RAM.
#[test]
fn split_model_counts_both_files() {
    let everything = at_pass("models", 1, 1, &Part::WholeModel);
    assert_eq!(everything.size_bytes, 73728);
    assert_eq!(everything.locations[0], in_ram(73728 - 4096, 4096));
    assert_eq!(everything.usage, exactly(3 * 256 + 3 * 16384));
    assert_eq!(everything.traffic, traffic(16384, 16384, 0));
    // Between the two passes, a page of the first file was evicted. The second pass read it again.
    assert_eq!(pass("models", 1, 1).traffic_after_pass, traffic(0, 0, 4096));
    let attention = at_pass("models", 1, 2, &tensor("blk.0.attn_output.weight"));
    assert_eq!(attention.traffic, traffic(4096, 4096, 0));
    // The draft model read its own output matrix.
    let output = at_pass("models", 2, 1, &tensor("output.weight"));
    assert_eq!(output.traffic, traffic(4096, 4096, 0));
}

/// Calls 6 and 7 share an interval. Only the MTP head uses the last tensor, but its passes don't
/// count as passes of the model.
#[test]
fn mtp_head_pass_counts_as_user_of_shared_traffic() {
    let last = at_pass("models", 3, 1, &tensor(HEAD));
    assert_eq!((last.usage, last.last_use), (ExpectedUsage::No, None));
    assert_eq!(last.traffic, traffic(8192, 8192, 0));
    // Two rows for call 6, one for call 7.
    let table = at_pass("models", 3, 1, &tensor("token_embd.weight"));
    assert_eq!(table.usage, exactly(2 * 256));
    assert_eq!(table.traffic, traffic(4096, 3 * 256, 0));
    // Call 9 has its own interval, between two passes of the model.
    assert_eq!(
        pass("models", 3, 2).traffic_after_pass,
        traffic(4096, 4096, 0)
    );
    assert_eq!(
        at_pass("models", 3, 2, &tensor(HEAD)).traffic,
        traffic(0, 0, 4096)
    );
}

/// Calls 11 and 12 share an interval, which is reported before call 12 ends.
#[test]
fn answer_can_change_when_next_pass_of_shared_interval_ends() {
    let (last, slow) = (pass("models", 3, 4), pass("models", 3, 5));
    assert_eq!(
        (&last.disk_shared_with[..], &slow.disk_shared_with[..]),
        (&[5][..], &[4][..])
    );
    let table = |pass| at_pass("models", 3, pass, &tensor("token_embd.weight")).traffic;
    assert_eq!(table(4), traffic(4096, 3 * 256, 0));
    assert_eq!(table(5), traffic(4096, 3 * 256, 0));
    assert_eq!(slow.ended, ExpectedEnd::Completed { ns: 2_000_900_000 });
    // After the end of call 12 there are three more lines: its last interval, the counters, and the
    // end of the process.
    let lines = recording("models").text.lines().count();
    assert_eq!(last.last_line, u64::try_from(lines).unwrap() - 3);
}

#[test]
fn final_state_covers_only_loaded_model() {
    let models = recording("models");
    assert_eq!(models.models, [3]);
    let sources =
        ["tensors", "experts", "ram", "disk"].map(|source| (source, ExpectedSourceState::Working));
    let others = [
        ("accessed", ExpectedSourceState::Off),
        ("text", ExpectedSourceState::Working),
    ];
    let expected = sources.into_iter().chain(others);
    let expected: Vec<(String, ExpectedSourceState)> = expected
        .map(|(source, state)| (source.to_owned(), state))
        .collect();
    assert_eq!(models.sources, expected);
    assert_eq!(
        models.lost,
        [("tensors".to_owned(), 1), ("disk".to_owned(), 2 + 3)]
    );
    // Three passes have generated tokens since the model was loaded again, and the disk traffic of
    // one of them is unknown. The last pass processes a prompt.
    let now = at_end("models", 3, 5, &tensor("output.weight"));
    assert_eq!((now.window.passes, now.window.used_in), (3, 3));
    assert_eq!(now.window.traffic, None);
    assert_eq!((now.prompt.passes, now.prompt.used_bytes), (1, 16384));
    assert_eq!(at_pass("models", 3, 4, &tensor(HEAD)).prompt, EMPTY_RANGE);
}

#[test]
fn special_characters_in_text_are_escaped() {
    let text = pass("models", 3, 1).text.as_deref();
    assert_eq!(text, Some("\"\\ \u{1}\r\n\t\u{7f}/ µ \u{2028}\u{1f600}"));
    let line = r#""text":"\"\\ \u0001\u000d\u000a\u0009"#;
    assert!(recording("models").text.contains(line));
}
