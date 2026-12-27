//! Tensors at the file, converted, copied, on the GPU, and at a place that nobody has found.

use tt_fixtures::{Answer, Part, PassRun, Used, Why};

use crate::{
    NO_PASSES, NOWHERE, after, exactly, expert, in_ram, moved, recording, rows, tensor, unknown,
};

/// Pass 3 used experts 1 and 3. Before it, somebody had looked: pages 0, 8, 10, 13, 14, 18 to 22 and
/// 32 of the file were in RAM. While it ran, pages 23 to 30 came, and 13, 14 and 18 left.
#[test]
fn every_byte_counts_at_its_home() {
    let table = in_ram(2048 + 16384 + 2048, 12288);
    // It begins in the middle of page 18, which has left.
    let second_stack = in_ram(22528, 2048);
    // The norm, and the tensor that no list names: the rest of page 32, two of three pages, and the
    // start of page 36, which is not in RAM.
    let last_two = in_ram(256 + 3840 + 8192, 4096 + 256);
    let at_the_file = in_ram(
        table.in_ram_bytes + second_stack.in_ram_bytes + last_two.in_ram_bytes,
        table.not_in_ram_bytes + second_stack.not_in_ram_bytes + last_two.not_in_ram_bytes,
    );
    // Page 24 ends with 2,048 bytes that belong to no tensor. Expert 3 used the rest of it, and
    // page 23. The other six pages belong to tensors that are read elsewhere.
    let traffic = moved(8 * 4096 - 2048, 6144, 3 * 4096);
    // One row of the table and all of its copy are the same bytes.
    let used_bytes = 16384 + 4 * 6144 + 16384 + 12288 + 256 + 32768;
    assert_eq!(
        after("homes", 1, 3, &Part::Everything),
        Answer {
            model: 1,
            pass: 3,
            part: Part::Everything,
            size_bytes: 143616,
            homes: [
                at_the_file,
                // The first stack, and the output matrix.
                in_ram(24576 + 32768, 0),
                // The attention matrices. A page of the second one is swapped out.
                in_ram(16384 + 12288, 4096),
                in_ram(12288, 0),
                NOWHERE,
            ],
            unnamed_bytes: 3840 + 8192 + 4096 + 256,
            only_placed_bytes: 0,
            // Half of page 8, page 10, and pages 25 to 30.
            beside_copy_bytes: 2048 + 4096 + 6 * 4096,
            beside_at_least: false,
            used: exactly(used_bytes),
            traffic,
            last_use: Some(3),
            window: PassRun {
                passes: 1,
                used_in: 1,
                unknown_in: 0,
                used_bytes,
                at_least: false,
                // At the file: a row, pages 20, 21, 23 and 24 of the experts, and page 32.
                need_bytes: Some(256 + 5 * 4096 + 16384 + 2 * 6144 + 16384 + 12288 + 32768),
                traffic,
            },
            prompt: NO_PASSES,
        }
    );
}

/// Before pass 1 the first half of the copy was in RAM, and so were pages 8, 9 and 10 of the file.
#[test]
fn a_copy_is_not_the_file() {
    let attention = after("homes", 1, 1, &tensor("blk.0.attn_output.weight"));
    assert_eq!(
        attention.homes,
        [NOWHERE, NOWHERE, in_ram(8192, 8192), NOWHERE, NOWHERE]
    );
    // The first half of page 8 belongs to the token table.
    assert_eq!(attention.beside_copy_bytes, 2048 + 8192);
    assert_eq!(attention.used, exactly(16384));
}

/// Pass 1 used experts 0 and 2 of both stacks. For expert 2 it read page 21 of the second one, which
/// begins with the end of expert 1.
#[test]
fn an_expert_can_lie_at_two_homes() {
    let stacks = ["blk.0.ffn_gate_exps.weight", "blk.0.ffn_down_exps.weight"];
    assert_eq!(
        after("homes", 1, 1, &expert(&stacks, 1)),
        Answer {
            model: 1,
            pass: 1,
            part: expert(&stacks, 1),
            size_bytes: 12288,
            homes: [in_ram(6144, 0), in_ram(0, 6144), NOWHERE, NOWHERE, NOWHERE],
            unnamed_bytes: 0,
            only_placed_bytes: 0,
            // Page 14 is in RAM, the first half of page 15 is not.
            beside_copy_bytes: 4096,
            beside_at_least: false,
            used: Used::No,
            traffic: moved(2048, 0, 0),
            last_use: None,
            window: NO_PASSES,
            prompt: PassRun {
                passes: 1,
                traffic: moved(2048, 0, 0),
                ..NO_PASSES
            },
        }
    );
}

#[test]
fn a_home_can_be_found_later_than_the_tensor() {
    let homes = |pass| after("homes", 1, pass, &tensor("blk.1.attn_output.weight")).homes;
    let none = [NOWHERE; 5];
    assert_eq!(
        homes(1),
        [none[0], none[1], none[2], none[3], unknown(16384)]
    );
    // The second list says that it is a copy. Nobody has looked for that in RAM yet.
    assert_eq!(
        homes(2),
        [none[0], none[1], unknown(16384), none[3], none[4]]
    );
    assert_eq!(
        homes(3),
        [none[0], none[1], in_ram(12288, 4096), none[3], none[4]]
    );
}

/// Page 26 of the file is in RAM, and it belongs to the last attention matrix. As long as nobody has
/// found where the engine reads that one, the page can be in use.
#[test]
fn what_lies_unused_beside_a_copy_can_be_unknown() {
    let beside = |pass, part: &Part| {
        let answer = after("homes", 1, pass, part);
        (answer.beside_copy_bytes, answer.beside_at_least)
    };
    let attention = tensor("blk.1.attn_output.weight");
    assert_eq!(beside(1, &attention), (0, true));
    assert_eq!(beside(2, &attention), (4096, false));
    // Pages 9, 10, 13 and 14 and the halves of pages 8 and 18 belong to matrices that are known to be
    // read elsewhere.
    assert_eq!(beside(1, &Part::Everything), (5 * 4096, true));
}

/// The list of pass 4 names only the table and not the output matrix that is made from it.
#[test]
fn a_shared_table_keeps_both_homes() {
    let table = |pass| after("homes", 1, pass, &tensor("token_embd.weight"));
    assert_eq!(
        table(3).homes[..2],
        [in_ram(20480, 12288), in_ram(32768, 0)]
    );
    assert_eq!(
        table(4).homes[..2],
        [in_ram(24576, 8192), in_ram(8192, 24576)]
    );
    assert_eq!(table(3).used, exactly(32768));
    assert_eq!(table(4).used, exactly(2 * 256));
}

/// Rows 8 to 23 fill page 1, and only the sum of pages 1 to 7 is known. Rows 0 to 7 lie in page 0,
/// which is listed because it holds more than the table.
#[test]
fn nobody_says_which_rows() {
    let hidden = after("homes", 1, 1, &rows("token_embd.weight", 8, 16));
    assert_eq!(hidden.homes[0], unknown(4096));
    assert_eq!(hidden.used, Used::Unknown(Why::RowsAreText));
    assert_eq!(hidden.traffic, None);
    let listed = after("homes", 1, 1, &rows("token_embd.weight", 0, 8));
    assert_eq!(listed.homes[0], in_ram(2048, 0));
    assert_eq!(listed.used, Used::Unknown(Why::RowsAreText));
    // Of the copy the same holds. After pass 4 a quarter of it is in RAM, and before that all of it.
    let of_the_copy = |pass, rows| after("homes", 1, pass, &rows).homes[1];
    let first = || rows("token_embd.weight", 0, 8);
    assert_eq!(of_the_copy(3, first()), in_ram(2048, 0));
    assert_eq!(of_the_copy(4, first()), unknown(2048));
    let others = rows("token_embd.weight", 120, 8);
    assert_eq!(of_the_copy(4, others), unknown(2048));
}

#[test]
fn passes_without_an_output_read_a_prompt() {
    let generates: Vec<bool> = recording("homes")
        .passes
        .iter()
        .map(|pass| pass.generates)
        .collect();
    assert_eq!(generates, [false, false, true, false]);
}
