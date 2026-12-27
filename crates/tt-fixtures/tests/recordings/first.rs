//! A small model whose experts share pages.

use tt_fixtures::{
    ExpectedEnd, ExpectedPass, ExpectedRange, ExpectedStats, ExpectedUsage, Part,
    UnattributedTraffic,
};

use crate::{EMPTY_RANGE, NO_BYTES, at_pass, exactly, in_ram, recording, tensor, traffic};

/// An expert has 6,144 bytes (one and a half pages) in each of two tensors. In the first tensor,
/// expert 0 ends in the middle of page 9, expert 1 at the end of page 10, and expert 2 in the
/// middle of page 12.
#[test]
fn shared_pages_are_split_between_neighboring_experts() {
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
        at_pass("first", 1, 2, &expert(3)),
        ExpectedStats {
            model: 1,
            pass: 2,
            part: expert(3),
            size_bytes: 12288,
            locations: [in_ram(8192, 4096), NO_BYTES, NO_BYTES, NO_BYTES, NO_BYTES],
            assumed_file_bytes: 0,
            scan_only_bytes: 0,
            unused_cache_bytes: 0,
            unused_cache_at_least: false,
            usage: ExpectedUsage::No,
            traffic: traffic(8192, 0, 0),
            last_use: None,
            window: ExpectedRange {
                passes: 1,
                traffic: traffic(8192, 0, 0),
                ..EMPTY_RANGE
            },
            prompt: EMPTY_RANGE,
        }
    );
    // Expert 1 was already in RAM. It's on pages 9, 10, 15 and 16.
    assert_eq!(
        at_pass("first", 1, 2, &expert(1)),
        ExpectedStats {
            model: 1,
            pass: 2,
            part: expert(1),
            size_bytes: 12288,
            locations: [in_ram(12288, 0), NO_BYTES, NO_BYTES, NO_BYTES, NO_BYTES],
            assumed_file_bytes: 0,
            scan_only_bytes: 0,
            unused_cache_bytes: 0,
            unused_cache_at_least: false,
            usage: exactly(12288),
            traffic: traffic(0, 0, 0),
            last_use: Some(2),
            window: ExpectedRange {
                passes: 1,
                used_in: 1,
                used_bytes: 12288,
                need_bytes: Some(4 * 4096),
                ..EMPTY_RANGE
            },
            prompt: EMPTY_RANGE,
        }
    );
    // Together, passes 2 and 3 used experts 1, 2 and 3, which are on pages 9 to 13 in this tensor.
    // Expert 3 was read during pass 2, which didn't use it. Pass 3 did, but it was already in RAM
    // by then, so its bytes count as read but not as used.
    let gate = tensor("blk.0.ffn_gate_exps.weight");
    assert_eq!(
        at_pass("first", 1, 3, &gate).window,
        ExpectedRange {
            passes: 2,
            used_in: 2,
            unknown_in: 0,
            used_bytes: 3 * 6144,
            at_least: false,
            need_bytes: Some(5 * 4096),
            traffic: traffic(12288, 6144, 0),
        }
    );
}

/// The prompt pass used three rows of 256 bytes, experts 0 and 1, and all of the other tensors.
#[test]
fn whole_model_answer_sums_all_tensors() {
    let read_bytes = 2 * 12288 + 256 + 16384;
    let used_bytes = 3 * 256 + 12288 + read_bytes;
    assert_eq!(
        at_pass("first", 1, 1, &Part::WholeModel),
        ExpectedStats {
            model: 1,
            pass: 1,
            part: Part::WholeModel,
            size_bytes: 94464,
            // One page of the embedding table, the attention matrix, half of each expert tensor,
            // the last norm and the output matrix.
            locations: [in_ram(57600, 36864), NO_BYTES, NO_BYTES, NO_BYTES, NO_BYTES],
            assumed_file_bytes: 0,
            scan_only_bytes: 0,
            unused_cache_bytes: 0,
            unused_cache_at_least: false,
            usage: exactly(used_bytes),
            traffic: traffic(read_bytes, read_bytes, 0),
            last_use: Some(1),
            // Only passes that generate a token are part of the window.
            window: EMPTY_RANGE,
            prompt: ExpectedRange {
                passes: 1,
                used_in: 1,
                unknown_in: 0,
                used_bytes,
                at_least: false,
                // Pages 5 to 10, 14 to 16 and 20 to 24. The last norm and the output matrix share
                // page 20.
                need_bytes: Some(14 * 4096 + 3 * 256),
                traffic: traffic(read_bytes, read_bytes, 0),
            },
        }
    );
}

/// The recording starts with the header, the model, its graph and a RAM snapshot. Then there are
/// three lines per pass.
#[test]
fn pass_fields_match_the_recording() {
    let first = recording("first");
    let pass = |pass: u64, tokens: u32| ExpectedPass {
        model: 1,
        pass,
        call: pass,
        last_line: 4 + 3 * pass,
        began_ns: pass * 1_000_000,
        ended: ExpectedEnd::Completed { ns: 900_000 },
        tokens,
        outputs: 1,
        generates: tokens == 1,
        draft_passes: 0,
        disk_shared_with: Vec::new(),
        unattributed_reads: Some(UnattributedTraffic::default()),
        traffic_after_pass: None,
        unattributed_reads_after_pass: None,
        cache_bytes: Some(65536),
        read_ahead_bytes: None,
        text: None,
    };
    assert_eq!(first.passes, [pass(1, 3), pass(2, 1), pass(3, 1)]);
}
