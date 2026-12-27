//! The smallest recording.

use super::{Head, Story, Teller, all_parts, known, pages, quiet, reads, stack, tensor};
use crate::story::{Disk, Home, How, List, Model, Ram, Set};

/// One layer with four experts. A prompt of three tokens is followed by two generating passes. An
/// expert has one and a half pages in each of two tensors, so experts 0 and 1 share a page, and so
/// do experts 2 and 3.
pub(super) fn first() -> Story {
    let model = Model {
        number: 1,
        at: 0,
        name: "First",
        architecture: "llama",
        experts_used: vec![2],
        value_experts_used: Vec::new(),
        read_ahead_bytes: None,
        files: vec![("first.gguf", 98560)],
        tensors: vec![
            // Pages 1 to 4.
            tensor("token_embd.weight", &[64, 64], 4096),
            // Pages 5 to 7.
            tensor("blk.0.attn_output.weight", &[64, 48], 20480),
            // Pages 8 to 13.
            stack("blk.0.ffn_gate_exps.weight", [64, 24], 4, 32768),
            // Pages 14 to 19.
            stack("blk.0.ffn_down_exps.weight", [24, 64], 4, 57344),
            // The start of page 20.
            tensor("output_norm.weight", &[64], 81920),
            // The rest of page 20, and pages 21 to 24.
            tensor("output.weight", &[64, 64], 82176),
        ],
        scheduler: 1,
        later: Vec::new(),
        helps: false,
    };
    let sets = vec![Set {
        tensors: vec![2, 3],
        used_per_token: 2,
    }];
    let parts = all_parts(&model, &sets);

    let mut tell = Teller::new();
    tell.model(model);
    tell.list(List {
        number: 1,
        model: 1,
        scheduler: 1,
        reads: reads(&[
            (0, How::Rows, Home::File),
            (1, How::Whole, Home::File),
            (2, How::Experts, Home::File),
            (3, How::Experts, Home::File),
            (4, How::Whole, Home::File),
            (5, How::Whole, Home::File),
        ]),
        sets,
        cache_bytes: Some(65536),
    });
    tell.ram(Ram {
        model: 1,
        at: 0,
        pages: vec![pages(0, 1), pages(5, 3)],
        copies: Vec::new(),
        tables: vec![(0, 4096)],
    });
    let pass = tell.begin(1, 3, 1);
    tell.end(pass, vec![known(&[0, 1])], vec![(0, 3)]);
    tell.disk(Disk {
        read: vec![pages(8, 3), pages(14, 3), pages(20, 5)],
        ..quiet(1, &[pass])
    });
    let pass = tell.begin(1, 1, 1);
    tell.end(pass, vec![known(&[1, 2])], vec![(0, 1)]);
    // Page 13 belongs to expert 3, which this pass doesn't use. Page 5 is evicted after it was
    // used.
    tell.disk(Disk {
        read: vec![pages(11, 3), pages(17, 2)],
        gone: vec![pages(5, 1)],
        ..quiet(1, &[pass])
    });
    let pass = tell.begin(1, 1, 1);
    tell.end(pass, vec![known(&[2, 3])], vec![(0, 1)]);
    tell.disk(Disk {
        read: vec![pages(5, 1), pages(19, 1)],
        ..quiet(1, &[pass])
    });
    Story {
        label: "first",
        head: Head::plain(),
        events: tell.story,
        engine: tell.engine,
        parts: vec![(1, parts)],
        after: Vec::new(),
        odd_keys: false,
    }
}
