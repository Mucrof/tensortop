//! A small model whose experts share pages.

use tt_fixtures::{Answer, Ended, MadePass, OfNoPiece, Part, PassRun, Used};

use crate::{NO_PASSES, NOWHERE, after, exactly, in_ram, moved, recording, tensor};

/// Every expert of this recording has 6,144 bytes in each of two tensors. In the first, expert 0
/// ends in the middle of page 9, expert 1 with page 10, and expert 2 in the middle of page 12.
#[test]
fn bytes_of_neighbouring_experts_are_counted_apart() {
    let expert = |expert| Part::Expert {
        tensors: vec![
            "blk.0.ffn_gate_exps.weight".to_owned(),
            "blk.0.ffn_down_exps.weight".to_owned(),
        ],
        expert,
    };
    // Pass 2 used experts 1 and 2. It read pages 11 to 13, 17 and 18. The last 2,048 bytes of
    // page 12 and all of page 13 belong to expert 3, and so do the last 2,048 of page 18.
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
    // Expert 1 was in RAM already. It lies on pages 9, 10, 15 and 16.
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
    // Passes 2 and 3 together used experts 1, 2 and 3, which lie on pages 9 to 13 of this tensor.
    // Pass 2 read what belongs to expert 3 as well, and did not use it. Pass 3 did, but by then it
    // was in RAM.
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

/// The prompt read three rows of 256 bytes, experts 0 and 1, and everything else.
#[test]
fn the_whole_model_adds_up() {
    let read_bytes = 2 * 12288 + 256 + 16384;
    let used_bytes = 3 * 256 + 12288 + read_bytes;
    assert_eq!(
        after("first", 1, 1, &Part::Everything),
        Answer {
            model: 1,
            pass: 1,
            part: Part::Everything,
            size_bytes: 94464,
            // One page of the table, all of the attention, half of each stack, and the output.
            homes: [in_ram(57600, 36864), NOWHERE, NOWHERE, NOWHERE, NOWHERE],
            unnamed_bytes: 0,
            only_placed_bytes: 0,
            beside_copy_bytes: 0,
            beside_at_least: false,
            used: exactly(used_bytes),
            traffic: moved(read_bytes, read_bytes, 0),
            last_use: Some(1),
            // A prompt does not generate, so it is in no window.
            window: NO_PASSES,
            prompt: PassRun {
                passes: 1,
                used_in: 1,
                unknown_in: 0,
                used_bytes,
                at_least: false,
                // Pages 5 to 10, 14 to 16 and 20 to 24. The last norm and the output share page 20.
                need_bytes: Some(14 * 4096 + 3 * 256),
                traffic: moved(read_bytes, read_bytes, 0),
            },
        }
    );
}

/// The first line is the head. The model, its list and what is in RAM follow. Every pass has three
/// lines.
#[test]
fn a_pass_is_told_by_its_lines() {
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
