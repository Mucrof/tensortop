//! An engine that nobody has asked anything yet.

use super::{Head, Story, Teller, pages, quiet, stack, tensor};
use crate::Part;
use crate::story::{Disk, Model, Ram};

/// A loaded model without a work list. So nobody knows how a tensor is read, and the lines list only
/// the pages that no tensor has for itself: 0, 6 and 12.
pub(super) fn waiting() -> Story {
    let mut tell = Teller::new();
    tell.model(Model {
        number: 1,
        at: 0,
        name: "Waiting",
        architecture: "llama",
        experts_used: vec![2],
        value_experts_used: Vec::new(),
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

    let tensor = |name: &str| Part::Tensor(name.to_owned());
    let expert = |expert| Part::Expert {
        tensors: vec!["blk.0.ffn_down_exps.weight".to_owned()],
        expert,
    };
    Story {
        label: "waiting",
        head: Head::plain(),
        events: tell.story,
        parts: vec![(
            1,
            vec![
                Part::Everything,
                tensor("token_embd.weight"),
                tensor("blk.0.attn_output.weight"),
                tensor("blk.0.ffn_down_exps.weight"),
                expert(0),
                expert(3),
            ],
        )],
        after: Vec::new(),
        odd_keys: false,
    }
}
