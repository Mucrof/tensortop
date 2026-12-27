//! A small model whose experts share pages.

use tt_fixtures::{Answer, Ended, MadePass, OfNoPiece, Part, PassRun, Used};

use crate::{NO_PASSES, NOWHERE, after, exactly, in_ram, moved, recording, tensor};

/// An expert has 6,144 bytes (one and a half pages) in each of two tensors. In the first tensor,
/// expert 0 ends in the middle of page 9, expert 1 at the end of page 10, and expert 2 in the
/// middle of page 12.
#[test]
fn shared_pages_are_split_between_neighbouring_experts() {
    let expert = |expert| Part::Expert {
        tensors: vec![
            "blk.0.ffn_gate_exps.weight".to_owned(),
            "blk.0.ffn_down_exps.weight".to_owned(),
        ],
        expert,
    };
    // Pass 2 used experts 1 and 2 and read pages 11 to 13, 17 and 18. This also read the last 2,048
    // bytes of pages 12 and 18 and all of page 13, which belong to expert 3.
    assert_eq!(
        after("first", 1, 2, &expert(3)),
        Answer {
            model: 1,
            pass: 2,
            part: expert(3),
            size_bytes: 12288,
            homes: [in_ram(8192, 4096), NOWHERE, NOWHERE, NOWHERE, NOWHERE],
            unnamed_bytes: 0,
            only_placed_bytes: 0,
            beside_copy_bytes: 0,
            beside_at_least: false,
            used: Used::No,
            traffic: moved(8192, 0, 0),
            last_use: None,
            window: PassRun {
                passes: 1,
                traffic: moved(8192, 0, 0),
                ..NO_PASSES
            },
            prompt: NO_PASSES,
        }
    );
    // Expert 1 was already in RAM. It's on pages 9, 10, 15 and 16.
    assert_eq!(
        after("first", 1, 2, &expert(1)),
        Answer {
            model: 1,
            pass: 2,
            part: expert(1),
            size_bytes: 12288,
            homes: [in_ram(12288, 0), NOWHERE, NOWHERE, NOWHERE, NOWHERE],
            unnamed_bytes: 0,
            only_placed_bytes: 0,
            beside_copy_bytes: 0,
            beside_at_least: false,
            used: exactly(12288),
            traffic: moved(0, 0, 0),
            last_use: Some(2),
            window: PassRun {
                passes: 1,
                used_in: 1,
                used_bytes: 12288,
                need_bytes: Some(4 * 4096),
                ..NO_PASSES
            },
            prompt: NO_PASSES,
        }
    );
    // Together, passes 2 and 3 used experts 1, 2 and 3, which are on pages 9 to 13 in this tensor.
    // Expert 3 was read during pass 2, which didn't use it. Pass 3 did, but it was already in RAM
    // by then, so its bytes count as read but not as used.
    let gate = tensor("blk.0.ffn_gate_exps.weight");
    assert_eq!(
        after("first", 1, 3, &gate).window,
        PassRun {
            passes: 2,
            used_in: 2,
            unknown_in: 0,
            used_bytes: 3 * 6144,
            at_least: false,
            need_bytes: Some(5 * 4096),
            traffic: moved(12288, 6144, 0),
        }
    );
}

/// The prompt pass used three rows of 256 bytes, experts 0 and 1, and all of the other tensors.
#[test]
fn whole_model_answer_sums_all_tensors() {
    let read_bytes = 2 * 12288 + 256 + 16384;
    let used_bytes = 3 * 256 + 12288 + read_bytes;
    assert_eq!(
        after("first", 1, 1, &Part::Everything),
        Answer {
            model: 1,
            pass: 1,
            part: Part::Everything,
            size_bytes: 94464,
            // One page of the embedding table, the attention matrix, half of each expert tensor,
            // the last norm and the output matrix.
            homes: [in_ram(57600, 36864), NOWHERE, NOWHERE, NOWHERE, NOWHERE],
            unnamed_bytes: 0,
            only_placed_bytes: 0,
            beside_copy_bytes: 0,
            beside_at_least: false,
            used: exactly(used_bytes),
            traffic: moved(read_bytes, read_bytes, 0),
            last_use: Some(1),
            // Only passes that generate a token are part of the window.
            window: NO_PASSES,
            prompt: PassRun {
                passes: 1,
                used_in: 1,
                unknown_in: 0,
                used_bytes,
                at_least: false,
                // Pages 5 to 10, 14 to 16 and 20 to 24. The last norm and the output matrix share
                // page 20.
                need_bytes: Some(14 * 4096 + 3 * 256),
                traffic: moved(read_bytes, read_bytes, 0),
            },
        }
    );
}

/// The recording starts with the header, the model, its graph and a RAM snapshot. Then there are
/// three lines per pass.
#[test]
fn pass_fields_match_the_recording() {
    let first = recording("first");
    let pass = |pass: u64, tokens: u32| MadePass {
        model: 1,
        pass,
        call: pass,
        last_line: 4 + 3 * pass,
        began_ns: pass * 1_000_000,
        ended: Ended::Took { ns: 900_000 },
        tokens,
        outputs: 1,
        generates: tokens == 1,
        helpers: 0,
        disk_shared_with: Vec::new(),
        read_of_no_piece: Some(OfNoPiece::default()),
        read_afterwards: None,
        of_no_piece_afterwards: None,
        cache_bytes: Some(65536),
        read_ahead_bytes: None,
        text: None,
    };
    assert_eq!(first.passes, [pass(1, 3), pass(2, 1), pass(3, 1)]);
}
