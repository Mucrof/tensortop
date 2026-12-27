//! More generating passes than fit into a window.

use super::{Head, Story, Teller, known, pages, quiet, reads, stack, tensor};
use crate::Part;
use crate::story::{Chosen, Disk, Home, How, List, Model, Ram, Set};

const PASSES: u64 = 80;

/// Passes 1 and 40 process a prompt, all others generate. Only pass 10 uses expert 7. The window of
/// 64 generating passes that ends with pass 74 begins with pass 10, and the one that ends with pass
/// 75 begins with pass 11.
pub(super) fn long() -> Story {
    let model = Model {
        number: 1,
        at: 0,
        name: "Long",
        architecture: "llama",
        experts_used: vec![2],
        value_experts_used: Vec::new(),
        read_ahead_bytes: None,
        files: vec![("long.gguf", 53248)],
        tensors: vec![
            // Pages 1 and 2. A row has 128 bytes.
            tensor("token_embd.weight", &[32, 64], 4096),
            // Pages 3 to 10, one per expert.
            stack("blk.0.ffn_down_exps.weight", [32, 32], 8, 12288),
            // Pages 11 and 12.
            tensor("output.weight", &[32, 64], 45056),
        ],
        scheduler: 1,
        later: Vec::new(),
        helps: false,
    };
    let expert = |expert| Part::Expert {
        tensors: vec!["blk.0.ffn_down_exps.weight".to_owned()],
        expert,
    };

    let mut tell = Teller::new();
    tell.model(model);
    tell.list(List {
        number: 1,
        model: 1,
        scheduler: 1,
        reads: reads(&[
            (0, How::Rows, Home::File),
            (1, How::Experts, Home::File),
            (2, How::Whole, Home::File),
        ]),
        sets: vec![Set {
            tensors: vec![1],
            used_per_token: 2,
        }],
        cache_bytes: None,
    });
    // Everything except expert 7 is in RAM.
    tell.ram(Ram {
        model: 1,
        at: 0,
        pages: vec![pages(0, 1), pages(3, 7), pages(11, 2)],
        copies: Vec::new(),
        tables: vec![(0, 8192)],
    });
    for pass in 1..=PASSES {
        let tokens = match pass {
            1 => 4,
            40 => 3,
            _ => 1,
        };
        let call = tell.begin(1, tokens, 1);
        if pass > 1 {
            tell.disk(period(pass - 1));
        }
        tell.end(call, vec![experts(pass)], vec![(0, u64::from(tokens))]);
    }
    tell.wait();
    tell.disk(period(PASSES));
    Story {
        label: "long",
        head: Head::plain(),
        events: tell.story,
        engine: tell.engine,
        parts: vec![(1, vec![Part::Everything, expert(0), expert(7)])],
        after: vec![2, 39, 40, 74, 75, 78, 79, PASSES],
        odd_keys: false,
    }
}

fn experts(pass: u64) -> Chosen {
    match pass {
        1 => known(&[0, 1, 2, 3, 4, 5, 6]),
        10 => known(&[4, 7]),
        40 => known(&[1, 3, 5]),
        // The other passes cycle through the first seven experts. Expert 0 is used if `pass % 7` is
        // 0 or 2.
        _ => match pass % 7 {
            0 => known(&[0, 3]),
            1 => known(&[2, 5]),
            2 => known(&[0, 4]),
            3 => known(&[2, 6]),
            4 => known(&[1, 4]),
            5 => known(&[3, 6]),
            _ => known(&[1, 5]),
        },
    }
}

/// Disk traffic during a pass.
fn period(pass: u64) -> Disk {
    let quiet = quiet(1, &[pass]);
    match pass {
        // Reading expert 7 evicts expert 0, which is needed again four passes later.
        10 => Disk {
            read: vec![pages(10, 1)],
            gone: vec![pages(3, 1)],
            ..quiet
        },
        12 => Disk {
            gone: vec![pages(10, 1)],
            ..quiet
        },
        14 => Disk {
            read: vec![pages(3, 1)],
            ..quiet
        },
        _ => quiet,
    }
}
