//! Tensors in all kinds of locations.

use super::{Head, Story, Teller, all_parts, known, pages, quiet, reads, stack, tensor};
use crate::Part;
use crate::story::{Disk, Home, How, List, Model, Ram, Set};

/// The embedding table is also the output matrix. Its rows are looked up in the file, but as the
/// output matrix it's read from a repacked copy. Neighbouring tensors share a page unless noted
/// otherwise.
pub(super) fn homes() -> Story {
    let model = Model {
        number: 1,
        at: 0,
        name: "Homes",
        architecture: "llama",
        experts_used: vec![2],
        value_experts_used: Vec::new(),
        read_ahead_bytes: Some(8 << 20),
        files: vec![("homes.gguf", 147712)],
        tensors: vec![
            // The second half of page 0, pages 1 to 7, and the first half of page 8.
            tensor("token_embd.weight", &[64, 128], 2048),
            // Up to the middle of page 12.
            tensor("blk.0.attn_output.weight", &[64, 64], 34816),
            // Up to the middle of page 18. An expert has one and a half pages.
            stack("blk.0.ffn_gate_exps.weight", [64, 24], 4, 51200),
            // Up to the middle of page 24.
            stack("blk.0.ffn_down_exps.weight", [24, 64], 4, 75776),
            // Pages 25 to 28.
            tensor("blk.1.attn_output.weight", &[64, 64], 102400),
            // Pages 29 to 31.
            tensor("blk.1.ffn_down.weight", &[64, 48], 118784),
            // The start of page 32.
            tensor("output_norm.weight", &[64], 131072),
            // The rest of page 32, pages 33 to 35, and the start of page 36. No pass reads it.
            tensor("blk.2.nextn.eh_proj.weight", &[64, 64], 131328),
        ],
        scheduler: 1,
        later: Vec::new(),
        helps: false,
    };
    let sets = vec![Set {
        tensors: vec![2, 3],
        used_per_token: 2,
    }];
    let mut parts = all_parts(&model, &sets);
    parts.extend(pieces());

    // If no logits are requested, the last layer doesn't need its feed-forward matrix, and the
    // output matrix isn't read.
    let without_output = |number: u32, last_attention: Home| List {
        number,
        model: 1,
        scheduler: 1,
        reads: reads(&[
            (0, How::Rows, Home::File),
            (1, How::Whole, Home::Copied),
            (2, How::Experts, Home::Converted),
            (3, How::Experts, Home::File),
            (4, How::Whole, last_attention),
        ]),
        sets: sets.clone(),
        cache_bytes: Some(1 << 20),
    };

    let mut tell = Teller::new();
    tell.model(model);
    // There is no graph yet that shows how the tensors are read, so only a total is reported for
    // those without experts. The whole file is in RAM after loading.
    tell.ram(Ram {
        model: 1,
        at: 0,
        pages: vec![
            pages(0, 1),
            pages(8, 1),
            pages(12, 13),
            pages(32, 1),
            pages(36, 1),
        ],
        copies: Vec::new(),
        tables: vec![(0, 28672), (1, 12288), (4, 16384), (5, 12288), (7, 12288)],
    });
    // The location of the last attention matrix can't be determined.
    tell.list(without_output(1, Home::Unknown));
    // Half of one copy is swapped out, and so is expert 1 of the other. Pages 9, 10, 13 and 14 are
    // in RAM although the engine reads copies of them. Page 26 belongs to the last attention
    // matrix.
    tell.ram(Ram {
        model: 1,
        at: 0,
        pages: vec![
            pages(0, 1),
            pages(8, 3),
            pages(13, 2),
            pages(18, 3),
            pages(22, 1),
            pages(26, 1),
            pages(32, 1),
        ],
        copies: vec![(1, 0, 8192), (2, 0, 6144), (2, 12288, 24576)],
        tables: vec![(0, 16384), (7, 8192)],
    });
    // The first part of a prompt. Page 21 contains the end of expert 1 and the start of expert 2.
    let first = tell.begin(1, 3, 0);
    tell.end(first, vec![known(&[0, 2])], vec![(0, 3)]);
    // The last part of the prompt. Now the location of the last attention matrix is known. This
    // graph contains two copies that no snapshot has covered yet.
    tell.list(List {
        number: 2,
        model: 1,
        scheduler: 1,
        reads: reads(&[
            (0, How::Rows, Home::File),
            (1, How::Whole, Home::Copied),
            (2, How::Experts, Home::Converted),
            (3, How::Experts, Home::File),
            (4, How::Whole, Home::Copied),
            (5, How::Whole, Home::Gpu),
            (6, How::Whole, Home::File),
            (0, How::Whole, Home::Converted),
        ]),
        sets: sets.clone(),
        cache_bytes: Some(1 << 20),
    });
    let last = tell.begin(2, 2, 1);
    tell.disk(Disk {
        read: vec![pages(21, 1)],
        tables: vec![(0, 4096, 0)],
        ..quiet(1, &[first])
    });
    tell.end(last, vec![known(&[0, 1, 2])], vec![(0, 2)]);
    tell.wait();
    tell.disk(Disk {
        gone: vec![pages(9, 1)],
        tables: vec![(0, 0, 4096)],
        ..quiet(1, &[last])
    });
    // A new snapshot covers all copies.
    tell.ram(Ram {
        model: 1,
        at: 0,
        pages: vec![
            pages(0, 1),
            pages(8, 1),
            pages(10, 1),
            pages(13, 2),
            pages(18, 5),
            pages(32, 1),
        ],
        copies: vec![
            (0, 0, 32768),
            (1, 0, 16384),
            (2, 0, 24576),
            (4, 4096, 16384),
        ],
        tables: vec![(0, 16384), (7, 8192)],
    });
    let answer = tell.begin(2, 1, 1);
    tell.end(answer, vec![known(&[1, 3])], vec![(0, 1)]);
    // Another prompt. Its graph doesn't contain the copy of the embedding table, but the copy still
    // exists.
    tell.list(without_output(3, Home::Copied));
    let again = tell.begin(3, 2, 0);
    // Expert 3 needs pages 23 and 24. The kernel's read-ahead continues up to page 30.
    tell.disk(Disk {
        read: vec![pages(23, 8)],
        gone: vec![pages(13, 2), pages(18, 1)],
        ..quiet(1, &[answer])
    });
    tell.end(again, vec![known(&[1, 2])], vec![(0, 2)]);
    // Without logits, the copy of the embedding table isn't read, and most of it is swapped out.
    tell.ram(Ram {
        model: 1,
        at: 0,
        pages: vec![
            pages(0, 1),
            pages(8, 1),
            pages(10, 1),
            pages(19, 12),
            pages(32, 1),
        ],
        copies: vec![(0, 0, 8192), (1, 0, 16384), (2, 0, 24576), (4, 4096, 16384)],
        tables: vec![(0, 16384), (7, 8192)],
    });
    tell.wait();
    tell.disk(Disk {
        tables: vec![(0, 4096, 0)],
        ..quiet(1, &[again])
    });
    Story {
        label: "homes",
        head: Head::plain(),
        events: tell.story,
        engine: tell.engine,
        parts: vec![(1, parts)],
        after: Vec::new(),
        odd_keys: false,
    }
}

/// Parts that are neither a whole tensor nor an expert.
fn pieces() -> Vec<Part> {
    let rows = |first, rows| Part::Rows {
        tensor: "token_embd.weight".to_owned(),
        first,
        rows,
    };
    let bytes = |tensor: &str, start, end| Part::Bytes {
        tensor: tensor.to_owned(),
        start,
        end,
    };
    vec![
        // Page 0. It also contains the header, so it's listed and the answer is known.
        rows(0, 8),
        // Page 1. It's entirely inside the tensor, so it's only included in a total and the answer
        // is unknown.
        rows(8, 16),
        // Page 8, which is listed because it also contains the start of the next tensor.
        rows(120, 8),
        bytes("token_embd.weight", 1000, 5000),
        // The end of expert 0 and the start of expert 1.
        bytes("blk.0.ffn_down_exps.weight", 3000, 9000),
        Part::Several(vec![
            Part::Expert {
                tensors: vec![
                    "blk.0.ffn_gate_exps.weight".to_owned(),
                    "blk.0.ffn_down_exps.weight".to_owned(),
                ],
                expert: 0,
            },
            Part::Tensor("blk.0.ffn_down_exps.weight".to_owned()),
            rows(0, 20),
            bytes("token_embd.weight", 4096, 8192),
        ]),
    ]
}
