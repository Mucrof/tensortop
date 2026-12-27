//! An engine shortly before and after its first pass. In "waiting", pages 0 and 9 to 12 are listed
//! as being in RAM, and pages 13 to 15 as evicted.

use tt_fixtures::{ExpectedStats, ExpectedUsage, Part};

use crate::{EMPTY_RANGE, NO_BYTES, at_end, at_pass, expert, in_ram, recording, tensor, unknown};

const STACK: &str = "blk.0.ffn_down_exps.weight";
const ATTENTION: &str = "blk.0.attn_output.weight";

/// Nothing has been used yet. As long as no graph shows how the tensors are read, they are assumed
/// to be read from the file.
#[test]
fn before_first_pass_only_residency_is_known() {
    let waiting = recording("waiting");
    assert_eq!((waiting.passes.len(), waiting.answers.len()), (0, 0));
    // Embedding table: 8,192 - 4,096. Attention matrix: 8,192 and half of page 9. Experts: the
    // other half of page 9, and pages 10 to 12. The norm was on page 15.
    let in_ram_bytes = 4096 + 10240 + 14336;
    assert_eq!(
        at_end("waiting", 1, 0, &Part::WholeModel),
        ExpectedStats {
            model: 1,
            pass: 0,
            part: Part::WholeModel,
            size_bytes: 59648,
            locations: [
                in_ram(in_ram_bytes, 59648 - in_ram_bytes),
                NO_BYTES,
                NO_BYTES,
                NO_BYTES,
                NO_BYTES
            ],
            assumed_file_bytes: 59648,
            scan_only_bytes: 0,
            unused_cache_bytes: 0,
            unused_cache_at_least: false,
            usage: ExpectedUsage::No,
            traffic: None,
            last_use: None,
            window: EMPTY_RANGE,
            prompt: EMPTY_RANGE,
        }
    );
}

/// Rows 0 to 7 of the attention matrix, on page 5.
fn first_rows() -> Part {
    Part::Bytes {
        tensor: ATTENTION.to_owned(),
        start: 0,
        end: 1024,
    }
}

/// Expert 0 has half of page 9 and all of page 10, expert 3 all of page 14 and half of page 15. The
/// attention matrix could still turn out to be an embedding table, so its pages are only known as a
/// total.
#[test]
fn resident_experts_are_known_before_first_graph() {
    let locations = |part: &Part| at_end("waiting", 1, 0, part).locations[0];
    assert_eq!(locations(&expert(&[STACK], 0)), in_ram(6144, 0));
    assert_eq!(locations(&expert(&[STACK], 3)), in_ram(0, 6144));
    assert_eq!(locations(&tensor(ATTENTION)), in_ram(10240, 8192));
    assert_eq!(locations(&first_rows()), unknown(1024));
}

/// The graph contains the attention matrix, but the last snapshot was taken before the graph was
/// known. Since then, two pages of the matrix were read and two were evicted.
#[test]
fn tensor_is_only_known_as_total_until_next_snapshot() {
    let locations = |part: &Part| at_pass("attached", 1, 1, part).locations[0];
    // Two of pages 5 to 8, and half of page 9.
    assert_eq!(locations(&tensor(ATTENTION)), in_ram(8192 + 2048, 8192));
    assert_eq!(locations(&first_rows()), unknown(1024));
    // Pages 12 and 13 were evicted.
    let in_ram_bytes = 2048 + 3 * 4096 + 2048;
    assert_eq!(locations(&tensor(STACK)), in_ram(in_ram_bytes, 2 * 4096));
    // The folios of the row, the attention matrix and the norm are unknown. The two experts are on
    // pages 9, 10, 14 and 15.
    let need = at_pass("attached", 1, 1, &Part::WholeModel)
        .window
        .need_bytes;
    assert_eq!(need, Some(256 + 18432 + 256 + 4 * 4096));
}

/// The second snapshot lists the pages of the attention matrix: 5, 6 and 9. The graph of pass 2
/// reads two rows of that matrix.
#[test]
fn next_snapshot_lists_individual_pages_of_tensor() {
    let stats_of = |part: &Part| at_pass("attached", 1, 2, part);
    let attention = stats_of(&tensor(ATTENTION));
    assert_eq!(attention.locations[0], in_ram(2 * 4096 + 2048, 2 * 4096));
    assert_eq!(stats_of(&first_rows()).locations[0], in_ram(1024, 0));
    // Page 11 was already in RAM, and pass 2 read page 12.
    assert_eq!(stats_of(&expert(&[STACK], 1)).locations[0], in_ram(6144, 0));
    assert_eq!(attention.prompt.need_bytes, Some(2 * 128));
    // Pass 1 used all of it: pages 5 to 9.
    assert_eq!(attention.window.need_bytes, Some(5 * 4096));
}
