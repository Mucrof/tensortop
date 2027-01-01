//! Tensors that are read from the file, repacked, copied to anonymous memory, on the GPU, or at an
//! unknown location.

use tt_fixtures::{ExpectedRange, ExpectedStats, ExpectedUsage, Part, UnknownReason};

use crate::{
    EMPTY_RANGE, NO_BYTES, at_pass, exactly, expert, in_ram, recording, rows, tensor, traffic,
    unknown,
};

/// Pass 3 used experts 1 and 3. According to the snapshot before it, pages 0, 8, 10, 13, 14, 18 to
/// 22 and 32 of the file were in RAM. While the pass was running, pages 23 to 30 were read, and
/// pages 13, 14 and 18 were evicted.
#[test]
fn bytes_are_counted_per_location() {
    // Half of pages 0 and 8, and four of the seven pages between them.
    let table = in_ram(2048 + 16384 + 2048, 12288);
    // It starts in the middle of page 18, which was evicted.
    let second_stack = in_ram(22528, 2048);
    // The norm, and the tensor that isn't in any graph. The latter covers the rest of page 32,
    // pages 33 to 35 (two of them in RAM), and the start of page 36 (not in RAM).
    let last_two = in_ram(256 + 3840 + 8192, 4096 + 256);
    let at_the_file = in_ram(
        table.in_ram_bytes + second_stack.in_ram_bytes + last_two.in_ram_bytes,
        table.not_in_ram_bytes + second_stack.not_in_ram_bytes + last_two.not_in_ram_bytes,
    );
    // The last 2,048 bytes of page 24 don't belong to a tensor. Expert 3 used the rest of that
    // page, and page 23. The engine reads copies of the tensors on the other six pages.
    let traffic = traffic(8 * 4096 - 2048, 6144, 3 * 4096);
    // The output matrix is a copy of the whole embedding table, so the row that was looked up isn't
    // counted again.
    let used_bytes = 16384 + 4 * 6144 + 16384 + 12288 + 256 + 32768;
    assert_eq!(
        at_pass("locations", 1, 3, &Part::WholeModel),
        ExpectedStats {
            model: 1,
            pass: 3,
            part: Part::WholeModel,
            size_bytes: 143616,
            locations: [
                at_the_file,
                // The first expert tensor and the output matrix.
                in_ram(24576 + 32768, 0),
                // The attention matrices. One page of the second one is swapped out.
                in_ram(16384 + 12288, 4096),
                in_ram(12288, 0),
                NO_BYTES,
            ],
            assumed_file_bytes: 3840 + 8192 + 4096 + 256,
            scan_only_bytes: 0,
            // Half of page 8, page 10, and pages 25 to 30.
            unused_cache_bytes: 2048 + 4096 + 6 * 4096,
            unused_cache_at_least: false,
            usage: exactly(used_bytes),
            traffic,
            last_use: Some(3),
            window: ExpectedRange {
                passes: 1,
                used_in: 1,
                unknown_in: 0,
                used_bytes,
                at_least: false,
                // From the file: a row, pages 20, 21, 23 and 24 of the experts, and page 32. Folios
                // only matter for the file, so the copies count with their used bytes. The tensor on
                // the GPU doesn't count.
                need_bytes: Some(256 + 5 * 4096 + 16384 + 2 * 6144 + 16384 + 32768),
                traffic,
            },
            prompt: EMPTY_RANGE,
        }
    );
}

/// Before pass 1, the first half of the copy was in RAM, and so were pages 8, 9 and 10 of the file.
#[test]
fn file_pages_of_copied_tensor_are_counted_separately() {
    let attention = at_pass("locations", 1, 1, &tensor("blk.0.attn_output.weight"));
    assert_eq!(
        attention.locations,
        [NO_BYTES, NO_BYTES, in_ram(8192, 8192), NO_BYTES, NO_BYTES]
    );
    // The first half of page 8 belongs to the embedding table.
    assert_eq!(attention.unused_cache_bytes, 2048 + 8192);
    assert_eq!(attention.usage, exactly(16384));
}

/// Pass 1 used experts 0 and 2 of both expert tensors. For expert 2 of the second one, it read page
/// 21, whose first half belongs to expert 1.
#[test]
fn expert_can_be_split_between_file_and_repacked_memory() {
    let stacks = ["blk.0.ffn_gate_exps.weight", "blk.0.ffn_down_exps.weight"];
    assert_eq!(
        at_pass("locations", 1, 1, &expert(&stacks, 1)),
        ExpectedStats {
            model: 1,
            pass: 1,
            part: expert(&stacks, 1),
            size_bytes: 12288,
            locations: [
                in_ram(6144, 0),
                in_ram(0, 6144),
                NO_BYTES,
                NO_BYTES,
                NO_BYTES
            ],
            assumed_file_bytes: 0,
            scan_only_bytes: 0,
            // Page 14 is in RAM, but the first half of page 15 isn't.
            unused_cache_bytes: 4096,
            unused_cache_at_least: false,
            usage: ExpectedUsage::No,
            traffic: traffic(2048, 0, 0),
            last_use: None,
            window: EMPTY_RANGE,
            prompt: ExpectedRange {
                passes: 1,
                traffic: traffic(2048, 0, 0),
                ..EMPTY_RANGE
            },
        }
    );
}

#[test]
fn location_is_unknown_until_a_graph_contains_it() {
    let locations =
        |pass| at_pass("locations", 1, pass, &tensor("blk.1.attn_output.weight")).locations;
    let none = [NO_BYTES; 5];
    assert_eq!(
        locations(1),
        [none[0], none[1], none[2], none[3], unknown(16384)]
    );
    // According to the second graph, the engine reads a copy. No snapshot has covered that copy
    // yet.
    assert_eq!(
        locations(2),
        [none[0], none[1], unknown(16384), none[3], none[4]]
    );
    assert_eq!(
        locations(3),
        [none[0], none[1], in_ram(12288, 4096), none[3], none[4]]
    );
}

/// Page 26 of the file is in RAM and belongs to the second attention matrix. While the location of
/// that matrix is unknown, the engine might be reading this page.
#[test]
fn redundant_file_bytes_are_lower_bound_while_location_is_unknown() {
    let beside = |pass, part: &Part| {
        let expected = at_pass("locations", 1, pass, part);
        (expected.unused_cache_bytes, expected.unused_cache_at_least)
    };
    let attention = tensor("blk.1.attn_output.weight");
    assert_eq!(beside(1, &attention), (0, true));
    assert_eq!(beside(2, &attention), (4096, false));
    // Pages 9, 10, 13 and 14, and half of pages 8 and 18. The engine is known to read copies of
    // these tensors.
    assert_eq!(beside(1, &Part::WholeModel), (5 * 4096, true));
}

/// The graph of pass 4 contains the embedding table, but not the output matrix that was repacked
/// from it.
#[test]
fn tied_embedding_table_is_counted_in_both_locations() {
    let table = |pass| at_pass("locations", 1, pass, &tensor("token_embd.weight"));
    assert_eq!(
        table(3).locations[..2],
        [in_ram(20480, 12288), in_ram(32768, 0)]
    );
    assert_eq!(
        table(4).locations[..2],
        [in_ram(24576, 8192), in_ram(8192, 24576)]
    );
    assert_eq!(table(3).usage, exactly(32768));
    assert_eq!(table(4).usage, exactly(2 * 256));
}

/// Rows 8 to 23 are page 1, and only the total of pages 1 to 7 is known. Rows 0 to 7 are in page 0,
/// which is listed because it also contains the header.
#[test]
fn use_of_individual_table_rows_is_unknown() {
    let hidden = at_pass("locations", 1, 1, &rows("token_embd.weight", 8, 16));
    assert_eq!(hidden.locations[0], unknown(4096));
    assert_eq!(
        hidden.usage,
        ExpectedUsage::Unknown(UnknownReason::RowsRevealText)
    );
    assert_eq!(hidden.traffic, None);
    let listed = at_pass("locations", 1, 1, &rows("token_embd.weight", 0, 8));
    assert_eq!(listed.locations[0], in_ram(2048, 0));
    assert_eq!(
        listed.usage,
        ExpectedUsage::Unknown(UnknownReason::RowsRevealText)
    );
    // The same applies to the copy. After pass 3 all of it is in RAM. After pass 4 only a quarter
    // of it is, and it's unknown which rows these are.
    let of_the_copy = |pass, rows| at_pass("locations", 1, pass, &rows).locations[1];
    let first = || rows("token_embd.weight", 0, 8);
    assert_eq!(of_the_copy(3, first()), in_ram(2048, 0));
    assert_eq!(of_the_copy(4, first()), unknown(2048));
    let others = rows("token_embd.weight", 120, 8);
    assert_eq!(of_the_copy(4, others), unknown(2048));
}

#[test]
fn passes_without_logits_are_prompt_passes() {
    let generates: Vec<bool> = recording("locations")
        .passes
        .iter()
        .map(|pass| pass.generates)
        .collect();
    assert_eq!(generates, [false, false, true, false]);
}
