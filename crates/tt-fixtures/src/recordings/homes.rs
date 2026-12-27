//! Tensors that the engine reads at all kinds of places.

use super::{Head, Story, Teller, all_parts, known, pages, quiet, reads, stack, tensor};
use crate::Part;
use crate::story::{Disk, Home, How, List, Model, Ram, Set};

/// The token table is the output matrix as well: by row it is read at the file, and whole as a
/// converted copy. Neighbours share a page, except where the text says something else.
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

    // Without an output, the last layer has no use for its feed-forward matrix, and nobody reads
    // the output matrix.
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
    // No list says yet how a tensor is read, so of all of them only the bytes are told. The whole
    // file is in RAM after the load.
    tell.ram(Ram {
        model: 1,
        at: 0,
        pages: [0, 8, 12, 18, 24, 32, 36]
            .map(|page| pages(page, 1))
            .to_vec(),
        copies: Vec::new(),
        tables: vec![
            (0, 28672),
            (1, 12288),
            (2, 20480),
            (3, 20480),
            (4, 16384),
            (5, 12288),
            (7, 12288),
        ],
    });
    // Nobody finds out where the last attention matrix is.
    tell.list(without_output(1, Home::Unknown));
    // Half of a copy is swapped out, and so is expert 1 of the other one. Pages 9, 10, 13 and 14
    // are in RAM although nobody reads them there. Page 26 belongs to the last attention matrix.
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
    // The first part of a prompt. Page 21 holds the end of expert 1 and the start of expert 2.
    let first = tell.begin(1, 3, 0);
    tell.end(first, vec![known(&[0, 2])], vec![(0, 3)]);
    // The last part of it. Now the last attention matrix is found. Two copies stand in this list
    // that nobody has looked for in RAM yet.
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
    // Somebody looks again, and finds all copies.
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
    // Another prompt. Its list does not name the copy of the token table, which is there all the
    // same.
    tell.list(without_output(3, Home::Copied));
    let again = tell.begin(3, 2, 0);
    // Expert 3 needs pages 23 and 24. The kernel reads on up to page 30.
    tell.disk(Disk {
        read: vec![pages(23, 8)],
        gone: vec![pages(13, 2), pages(18, 1)],
        ..quiet(1, &[answer])
    });
    tell.end(again, vec![known(&[1, 2])], vec![(0, 2)]);
    // Without an output nobody reads the copy of the token table, and most of it is swapped out.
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

/// Questions about pieces that are neither a tensor nor an expert.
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
        // These lie in page 0, which holds more than rows. So it is listed, and they are known.
        rows(0, 8),
        rows(8, 16),
        // And these in page 8.
        rows(120, 8),
        bytes("token_embd.weight", 1000, 5000),
        // From expert 0 to expert 1.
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
