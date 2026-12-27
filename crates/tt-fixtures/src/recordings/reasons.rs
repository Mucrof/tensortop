//! Experts of which nobody knows whether they were used, with every reason for it.

use super::{Head, Story, Teller, known, pages, quiet, reads, stack, tensor};
use crate::story::{Chosen, Disk, Home, How, List, Model, Ram, Set};
use crate::{MadeState, Part, Why};

/// The first layer has four experts and uses two of them for a token, the second one uses three of
/// eight. An expert has one page in each of its tensors.
pub(super) fn reasons() -> Story {
    let model = Model {
        number: 1,
        at: 0,
        name: "Reasons",
        architecture: "llama",
        experts_used: vec![2, 3],
        value_experts_used: Vec::new(),
        read_ahead_bytes: None,
        files: vec![("reasons.gguf", 86016)],
        tensors: vec![
            // Pages 1 and 2. A row has 128 bytes.
            tensor("token_embd.weight", &[32, 64], 4096),
            // Pages 3 to 6.
            stack("blk.0.ffn_up_exps.weight", [32, 32], 4, 12288),
            // Pages 7 to 10.
            stack("blk.0.ffn_down_exps.weight", [32, 32], 4, 28672),
            // Pages 11 to 18.
            stack("blk.1.ffn_down_exps.weight", [32, 32], 8, 45056),
            // Pages 19 and 20.
            tensor("output.weight", &[32, 64], 77824),
        ],
        scheduler: 1,
        later: Vec::new(),
        helps: false,
    };
    let list = List {
        number: 1,
        model: 1,
        scheduler: 1,
        reads: reads(&[
            (0, How::Rows, Home::File),
            (1, How::Experts, Home::File),
            (2, How::Experts, Home::File),
            (3, How::Experts, Home::File),
            (4, How::Whole, Home::File),
        ]),
        sets: vec![
            Set {
                tensors: vec![1, 2],
                used_per_token: 2,
            },
            Set {
                tensors: vec![3],
                used_per_token: 3,
            },
        ],
        cache_bytes: None,
    };

    let mut tell = Teller::new();
    tell.model(model);
    tell.list(list);
    tell.ram(Ram {
        model: 1,
        at: 0,
        pages: vec![pages(0, 1), pages(3, 18)],
        copies: Vec::new(),
        tables: vec![(0, 8192)],
    });
    // A prompt with more tokens than anybody follows. Those that are followed use all experts of
    // the first layer, so there is no other one that the rest could have used. The table has fewer
    // rows than the prompt has tokens.
    let long = Why::LongPass { followed: 4096 };
    pass(
        &mut tell,
        5000,
        [
            partly(&[0, 1, 2, 3], &long),
            partly(&[0, 1, 2, 3, 4, 5, 6], &long),
        ],
    );
    // With one token the bytes are known, without the numbers of the experts.
    pass(&mut tell, 1, [partly(&[], &Why::OnGpu), known(&[1, 4, 7])]);
    let call = tell.begin(1, 2, 2);
    let on_gpu = partly(&[], &Why::OnGpu);
    tell.end(call, vec![known(&[0, 1, 3]), on_gpu], vec![(0, 2)]);
    tell.disk(Disk {
        gone: vec![pages(4, 1), pages(6, 1)],
        ..quiet(1, &[call])
    });
    // One of two experts was seen. Expert 1 is read from the disk, and so is expert 3, which can be
    // the other one or not.
    let call = tell.begin(1, 1, 1);
    let one_lost = partly(&[1], &Why::Lost { records: 1 });
    tell.end(call, vec![one_lost, known(&[0, 1, 2])], vec![(0, 1)]);
    tell.disk(Disk {
        read: vec![pages(4, 1), pages(6, 1)],
        ..quiet(1, &[call])
    });
    let some_lost = partly(&[0, 5, 6, 7], &Why::Lost { records: 2 });
    pass(&mut tell, 2, [known(&[2, 3]), some_lost]);
    // An error breaks this one off.
    let broken_off = tell.begin(1, 1, 1);
    let next = tell.begin(1, 1, 1);
    tell.disk(quiet(1, &[broken_off]));
    tell.end(next, vec![known(&[0, 1]), known(&[2, 3, 4])], vec![(0, 1)]);
    tell.disk(quiet(1, &[next]));

    // No real session goes through all of these.
    let missing = [
        (1, Why::NeedsRoot),
        (2, Why::KernelLacks("uprobes".to_owned())),
        (1, Why::KernelRefused("the program on_begin".to_owned())),
        (
            1,
            Why::EngineLacks("ggml_compute_forward_get_rows".to_owned()),
        ),
        (2, Why::UnknownLayout("names of \"tensors\"".to_owned())),
        (1, Why::OtherFile("another-model.gguf".to_owned())),
        (2, Why::NoFile),
        (
            1,
            Why::BadFile("cut-off.gguf: it ends too early".to_owned()),
        ),
        (1, Why::NotAsked),
    ];
    for (tokens, why) in missing {
        tell.source("experts", MadeState::Missing(why.clone()));
        pass(&mut tell, tokens, [partly(&[], &why), partly(&[], &why)]);
    }
    Story {
        label: "reasons",
        head: Head::plain(),
        events: tell.story,
        engine: tell.engine,
        parts: vec![(1, parts())],
        after: Vec::new(),
        odd_keys: false,
    }
}

/// A pass that asks for one output if it has more than two tokens, and otherwise for all of them.
/// Nothing comes from the disk.
fn pass(tell: &mut Teller, tokens: u32, experts: [Chosen; 2]) -> u64 {
    let outputs = if tokens > 2 { 1 } else { tokens };
    let call = tell.begin(1, tokens, outputs);
    tell.end(call, experts.to_vec(), vec![(0, u64::from(tokens))]);
    tell.disk(quiet(1, &[call]));
    call
}

/// These were seen, and nobody knows whether there were others.
fn partly(seen: &[u32], why: &Why) -> Chosen {
    Chosen {
        seen: seen.to_vec(),
        missing: Some(why.clone()),
    }
}

fn parts() -> Vec<Part> {
    let tensor = |name: &str| Part::Tensor(name.to_owned());
    let expert = |tensors: &[&str], expert| Part::Expert {
        tensors: tensors.iter().map(|name| (*name).to_owned()).collect(),
        expert,
    };
    let first = ["blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"];
    let second = ["blk.1.ffn_down_exps.weight"];
    vec![
        Part::Everything,
        tensor("token_embd.weight"),
        tensor(first[0]),
        tensor(second[0]),
        expert(&first, 1),
        expert(&first, 3),
        expert(&second, 7),
        Part::Several(vec![expert(&first, 0), expert(&second, 0)]),
        Part::Rows {
            tensor: "token_embd.weight".to_owned(),
            first: 8,
            rows: 4,
        },
    ]
}
