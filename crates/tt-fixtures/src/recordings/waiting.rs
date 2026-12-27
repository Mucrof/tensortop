//! An engine that hasn't received a request yet, and its first passes.

use super::{Head, Story, Teller, known, pages, quiet, reads, stack, tensor};
use crate::Part;
use crate::story::{Disk, Home, How, List, Model, Ram, Set};

/// A loaded model without a compute graph. It's unknown how its tensors are read, so the only pages
/// listed are those of the experts and those that aren't entirely inside one tensor: 0, 9 and 15.
pub(super) fn waiting() -> Story {
    let mut tell = Teller::new();
    first_snapshot(&mut tell);
    tell.wait();
    tell.alive(2_000_000, 53248, 0);
    // Other programs need memory, so pages are evicted.
    tell.disk(Disk {
        gone: vec![pages(13, 3)],
        tables: vec![(0, 0, 4096)],
        ..quiet(1, &[])
    });
    tell.wait();
    tell.alive(2_000_000, 53248, 0);
    Story {
        label: "waiting",
        head: Head::plain(),
        events: tell.story,
        engine: tell.engine,
        parts: vec![(1, parts())],
        after: Vec::new(),
        odd_keys: false,
    }
}

/// The first request arrives. The graph of the first pass shows how the tensors are read, but until
/// the next snapshot their pages are still only reported as a total. That snapshot lists the pages
/// of the attention matrix. The lines after it do the same, although the next graph reads the
/// matrix by row.
pub(super) fn attached() -> Story {
    let mut tell = Teller::new();
    first_snapshot(&mut tell);
    let list = |number, how| List {
        number,
        model: 1,
        scheduler: 1,
        reads: reads(&[
            (0, How::Rows, Home::File),
            (1, how, Home::File),
            (2, How::Experts, Home::File),
            (3, How::Whole, Home::File),
        ]),
        sets: vec![Set {
            tensors: vec![2],
            used_per_token: 2,
        }],
        cache_bytes: None,
    };
    tell.list(list(1, How::Whole));
    let word = tell.begin(1, 1, 1);
    tell.end(word, vec![known(&[0, 3])], vec![(0, 1)]);
    // The pass uses the whole attention matrix. Some of its pages are evicted again.
    tell.disk(Disk {
        gone: vec![pages(12, 2)],
        tables: vec![(0, 4096, 0), (1, 8192, 8192)],
        ..quiet(1, &[word])
    });
    tell.ram(Ram {
        model: 1,
        at: 0,
        pages: vec![pages(0, 1), pages(5, 2), pages(9, 3), pages(14, 2)],
        copies: Vec::new(),
        tables: vec![(0, 12288)],
    });
    tell.list(list(2, How::Rows));
    let prompt = tell.begin(2, 2, 0);
    tell.end(prompt, vec![known(&[1, 2])], vec![(0, 2), (1, 2)]);
    tell.disk(Disk {
        read: vec![pages(12, 2)],
        ..quiet(1, &[prompt])
    });
    Story {
        label: "attached",
        head: Head::plain(),
        events: tell.story,
        engine: tell.engine,
        parts: vec![(1, parts())],
        after: Vec::new(),
        odd_keys: false,
    }
}

/// Adds the model and a RAM snapshot from before the first pass.
fn first_snapshot(tell: &mut Teller) {
    tell.model(Model {
        number: 1,
        at: 0,
        name: "Waiting",
        architecture: "llama",
        experts_used: vec![2],
        value_experts_used: Vec::new(),
        read_ahead_bytes: None,
        files: vec![("waiting.gguf", 63744)],
        tensors: vec![
            // Pages 1 to 4.
            tensor("token_embd.weight", &[64, 64], 4096),
            // Pages 5 to 8 and the first half of page 9.
            tensor("blk.0.attn_output.weight", &[32, 144], 20480),
            // One and a half pages for each expert, up to the middle of page 15.
            stack("blk.0.ffn_down_exps.weight", [32, 48], 4, 38912),
            tensor("output_norm.weight", &[64], 63488),
        ],
        scheduler: 1,
        later: Vec::new(),
        helps: false,
    });
    tell.ram(Ram {
        model: 1,
        at: 0,
        pages: vec![pages(0, 1), pages(9, 7)],
        copies: Vec::new(),
        tables: vec![(0, 8192), (1, 8192)],
    });
}

fn parts() -> Vec<Part> {
    let tensor = |name: &str| Part::Tensor(name.to_owned());
    let expert = |expert| Part::Expert {
        tensors: vec!["blk.0.ffn_down_exps.weight".to_owned()],
        expert,
    };
    vec![
        Part::Everything,
        tensor("token_embd.weight"),
        tensor("blk.0.attn_output.weight"),
        // The first eight rows of the attention matrix.
        Part::Bytes {
            tensor: "blk.0.attn_output.weight".to_owned(),
            start: 0,
            end: 1024,
        },
        tensor("blk.0.ffn_down_exps.weight"),
        expert(0),
        expert(1),
        expert(3),
    ]
}
