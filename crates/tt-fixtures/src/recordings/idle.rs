//! An engine that hasn't received a request since tensortop was attached. A memory scan has found
//! the locations of its tensors.

use super::{Head, Story, Teller, all_parts, known, pages, quiet, reads, stack, tensor};
use crate::story::{Disk, Home, How, List, Model, Ram, Set};

/// The embedding table is also the output matrix, and the engine has repacked it for that purpose.
/// The scan didn't find the first norm. The engine has a copy of the last norm, which the kernel
/// has swapped out.
pub(super) fn idle() -> Story {
    let mut tell = Teller::new();
    first_snapshot(&mut tell);
    story("idle", tell)
}

/// Then a request arrives. The first pass requests no logits, so its graph doesn't contain the last
/// norm. Later the server unloads the model and loads it again, and the tensors end up in other
/// locations.
pub(super) fn asked() -> Story {
    let mut tell = Teller::new();
    first_snapshot(&mut tell);
    let list = |number, with_output: bool| {
        let mut read = vec![
            (0, How::Rows, Home::File),
            (1, How::Whole, Home::File),
            (2, How::Whole, Home::Converted),
            (3, How::Experts, Home::File),
        ];
        if with_output {
            read.push((4, How::Whole, Home::Copied));
            read.push((0, How::Whole, Home::Converted));
        }
        List {
            number,
            model: 1,
            scheduler: 1,
            reads: reads(&read),
            sets: sets(),
            cache_bytes: None,
        }
    };
    tell.list(list(1, false));
    let prompt = tell.begin(1, 2, 0);
    tell.end(prompt, vec![known(&[0, 1])], vec![(0, 2)]);
    tell.disk(Disk {
        read: vec![pages(5, 1)],
        ..quiet(1, &[prompt])
    });
    tell.list(list(2, true));
    let word = tell.begin(2, 1, 1);
    tell.end(word, vec![known(&[1, 2])], vec![(0, 1)]);
    tell.disk(quiet(1, &[word]));
    (0..3).for_each(|_| tell.wait());
    tell.gone(1);
    tell.wait();
    tell.loading(1);
    tell.wait();
    tell.loaded(1);
    tell.placed(1, &[(2, Home::Copied), (4, Home::Gpu)]);
    tell.placed(1, &[(2, Home::Converted), (3, Home::Unknown)]);
    story("asked", tell)
}

fn first_snapshot(tell: &mut Teller) {
    tell.model(model());
    tell.placed(
        1,
        &[
            (0, Home::File),
            (0, Home::Converted),
            (2, Home::Converted),
            (3, Home::File),
            (4, Home::Copied),
        ],
    );
    tell.ram(Ram {
        model: 1,
        at: 0,
        // The experts are read from the file. Their pages are listed from the first snapshot on.
        pages: vec![pages(0, 1), pages(10, 4)],
        copies: vec![(0, 0, 16384), (2, 0, 12288)],
        tables: vec![(0, 16384)],
    });
    tell.wait();
    tell.alive(2_000_000, 86016, 0);
}

fn story(label: &'static str, tell: Teller) -> Story {
    Story {
        label,
        head: Head::plain(),
        events: tell.story,
        engine: tell.engine,
        parts: vec![(1, all_parts(&model(), &sets()))],
        after: Vec::new(),
        odd_keys: false,
    }
}

fn sets() -> Vec<Set> {
    vec![Set {
        tensors: vec![3],
        used_per_token: 2,
    }]
}

fn model() -> Model {
    Model {
        number: 1,
        at: 0,
        name: "Idle",
        architecture: "llama",
        experts_used: vec![2],
        value_experts_used: Vec::new(),
        read_ahead_bytes: None,
        files: vec![("idle.gguf", 57344 + 256)],
        tensors: vec![
            // Pages 1 to 4.
            tensor("token_embd.weight", &[64, 64], 4096),
            // The start of page 5.
            tensor("blk.0.attn_norm.weight", &[64], 20480),
            // Pages 6 to 9.
            tensor("blk.0.attn_output.weight", &[64, 64], 24576),
            // One page for each expert, pages 10 to 13.
            stack("blk.0.ffn_up_exps.weight", [32, 32], 4, 40960),
            // The start of page 14.
            tensor("output_norm.weight", &[64], 57344),
        ],
        scheduler: 1,
        later: Vec::new(),
        helps: false,
    }
}
