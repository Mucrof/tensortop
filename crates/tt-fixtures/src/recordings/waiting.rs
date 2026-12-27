//! An engine that nobody has asked anything yet, and its first passes.

use super::{Head, Story, Teller, known, pages, quiet, reads, stack, tensor};
use crate::Part;
use crate::story::{Disk, Home, How, List, Model, Ram, Set};

/// A loaded model without a work list. So nobody knows how a tensor is read, and the lines list only
/// the pages that no tensor has for itself: 0, 6 and 12.
pub(super) fn waiting() -> Story {
    let mut tell = Teller::new();
    first_look(&mut tell);
    tell.wait();
    tell.alive(2_000_000, 53248, 0);
    // Another program needs memory.
    tell.disk(Disk {
        gone: vec![pages(12, 1)],
        tables: vec![(0, 0, 4096), (2, 0, 8192)],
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

/// Then somebody asks for a word. The list of the first pass says how the tensors are read, but until
/// the next look their pages are only counted. That look lists those of the attention, and so do the
/// lines after it, although the next list reads some of its rows.
pub(super) fn attached() -> Story {
    let mut tell = Teller::new();
    first_look(&mut tell);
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
    tell.disk(Disk {
        tables: vec![(0, 4096, 0), (2, 0, 8192)],
        ..quiet(1, &[word])
    });
    tell.ram(Ram {
        model: 1,
        at: 0,
        pages: vec![pages(0, 1), pages(5, 4), pages(11, 2)],
        copies: Vec::new(),
        tables: vec![(0, 12288)],
    });
    tell.list(list(2, How::Rows));
    let prompt = tell.begin(2, 2, 0);
    tell.end(prompt, vec![known(&[1, 2])], vec![(0, 2), (1, 2)]);
    tell.disk(Disk {
        read: vec![pages(9, 2)],
        ..quiet(1, &[prompt])
    });
    let mut parts = parts();
    // The first eight of its rows.
    parts.push(Part::Bytes {
        tensor: "blk.0.attn_output.weight".to_owned(),
        start: 0,
        end: 1024,
    });
    Story {
        label: "attached",
        head: Head::plain(),
        events: tell.story,
        engine: tell.engine,
        parts: vec![(1, parts)],
        after: Vec::new(),
        odd_keys: false,
    }
}

/// The model, and what is in RAM of it before the first pass.
fn first_look(tell: &mut Teller) {
    tell.model(Model {
        number: 1,
        at: 0,
        name: "Waiting",
        architecture: "llama",
        experts_used: vec![2],
        value_experts_used: Vec::new(),
        read_ahead_bytes: None,
        files: vec![("waiting.gguf", 51456)],
        tensors: vec![
            // Pages 1 to 4.
            tensor("token_embd.weight", &[64, 64], 4096),
            // Page 5 and the first half of page 6.
            tensor("blk.0.attn_output.weight", &[32, 48], 20480),
            // One and a half pages for each expert, up to the middle of page 12.
            stack("blk.0.ffn_down_exps.weight", [32, 48], 4, 26624),
            tensor("output_norm.weight", &[64], 51200),
        ],
        scheduler: 1,
        later: Vec::new(),
        helps: false,
    });
    tell.ram(Ram {
        model: 1,
        at: 0,
        pages: vec![pages(0, 1), pages(6, 1), pages(12, 1)],
        copies: Vec::new(),
        tables: vec![(0, 8192), (1, 4096), (2, 20480)],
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
        tensor("blk.0.ffn_down_exps.weight"),
        expert(0),
        expert(1),
        expert(3),
    ]
}
