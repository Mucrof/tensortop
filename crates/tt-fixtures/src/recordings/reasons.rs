//! Passes whose experts aren't all known, with every possible reason.

use super::{
    Header, RecordingBuilder, Scenario, expert_tensor, idle_interval, known_experts, pages, reads,
    tensor,
};
use crate::event::{
    Access, DiskInterval, ExpertSelection, Graph, Location, Model, RamSnapshot, UsedExperts,
};
use crate::{ExpectedSourceState, Part, UnknownReason};

/// The first layer has four experts and uses two per token, the second one has eight and uses
/// three. An expert has one page in each of its tensors.
pub(super) fn reasons() -> Scenario {
    let model = Model {
        number: 1,
        found_ns: 0,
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
            expert_tensor("blk.0.ffn_up_exps.weight", [32, 32], 4, 12288),
            // Pages 7 to 10.
            expert_tensor("blk.0.ffn_down_exps.weight", [32, 32], 4, 28672),
            // Pages 11 to 18.
            expert_tensor("blk.1.ffn_down_exps.weight", [32, 32], 8, 45056),
            // Pages 19 and 20.
            tensor("output.weight", &[32, 64], 77824),
        ],
        scheduler: 1,
        scheduler_changes: Vec::new(),
        is_draft: false,
    };
    let graph = Graph {
        number: 1,
        model: 1,
        scheduler: 1,
        reads: reads(&[
            (0, Access::Rows, Location::File),
            (1, Access::Experts, Location::File),
            (2, Access::Experts, Location::File),
            (3, Access::Experts, Location::File),
            (4, Access::Whole, Location::File),
        ]),
        selections: vec![
            ExpertSelection {
                tensors: vec![1, 2],
                used_per_token: 2,
            },
            ExpertSelection {
                tensors: vec![3],
                used_per_token: 3,
            },
        ],
        cache_bytes: None,
    };

    let mut recording = RecordingBuilder::new();
    recording.model(model);
    recording.graph(graph);
    recording.ram(RamSnapshot {
        model: 1,
        at: 0,
        pages: vec![pages(0, 1), pages(3, 18)],
        copies: Vec::new(),
        tables: vec![(0, 8192)],
    });
    // A prompt with more tokens than are traced. The traced ones already use all experts of the
    // first layer, so the others can't add any. The prompt also has more tokens than the embedding
    // table has rows.
    let long = UnknownReason::LongPass { traced: 4096 };
    pass(
        &mut recording,
        5000,
        [
            incomplete(&[0, 1, 2, 3], &long),
            incomplete(&[0, 1, 2, 3, 4, 5, 6], &long),
        ],
    );
    // For a single token, the number of bytes is known even if the expert numbers aren't.
    pass(
        &mut recording,
        1,
        [
            incomplete(&[], &UnknownReason::OnGpu),
            known_experts(&[1, 4, 7]),
        ],
    );
    let call = recording.begin(1, 2, 2);
    let on_gpu = incomplete(&[], &UnknownReason::OnGpu);
    recording.end(call, vec![known_experts(&[0, 1, 3]), on_gpu], vec![(0, 2)]);
    recording.disk(DiskInterval {
        evicted: vec![pages(4, 1), pages(6, 1)],
        ..idle_interval(1, &[call])
    });
    // Only one of the two experts is known. Expert 1 is read from disk, and so is expert 3, which
    // may or may not be the other one.
    let call = recording.begin(1, 1, 1);
    let one_lost = incomplete(&[1], &UnknownReason::Lost { events: 1 });
    recording.end(
        call,
        vec![one_lost, known_experts(&[0, 1, 2])],
        vec![(0, 1)],
    );
    recording.disk(DiskInterval {
        read: vec![pages(4, 1), pages(6, 1)],
        ..idle_interval(1, &[call])
    });
    let some_lost = incomplete(&[0, 5, 6, 7], &UnknownReason::Lost { events: 2 });
    pass(&mut recording, 2, [known_experts(&[2, 3]), some_lost]);
    // This pass fails.
    let broken_off = recording.begin(1, 1, 1);
    let next = recording.begin(1, 1, 1);
    recording.disk(idle_interval(1, &[broken_off]));
    recording.end(
        next,
        vec![known_experts(&[0, 1]), known_experts(&[2, 3, 4])],
        vec![(0, 1)],
    );
    recording.disk(idle_interval(1, &[next]));

    // A real session would never go through all of these.
    let missing = [
        (1, UnknownReason::NeedsRoot),
        (2, UnknownReason::KernelLacks("uprobes".to_owned())),
        (
            1,
            UnknownReason::KernelRejected("the probe on_begin".to_owned()),
        ),
        (
            1,
            UnknownReason::EngineLacks("ggml_compute_forward_get_rows".to_owned()),
        ),
        (
            2,
            UnknownReason::UnknownLayout("names of \"tensors\"".to_owned()),
        ),
        (
            1,
            UnknownReason::UnsupportedEngine("it has no symbols of ggml".to_owned()),
        ),
        (1, UnknownReason::OtherFile("another-model.gguf".to_owned())),
        (2, UnknownReason::NoFile),
        (
            1,
            UnknownReason::BadFile("cut-off.gguf: it ends too early".to_owned()),
        ),
        (1, UnknownReason::Disabled),
    ];
    for (tokens, reason) in missing {
        recording.source("experts", ExpectedSourceState::Unavailable(reason.clone()));
        pass(
            &mut recording,
            tokens,
            [incomplete(&[], &reason), incomplete(&[], &reason)],
        );
    }
    Scenario {
        label: "reasons",
        header: Header::default_header(),
        events: recording.events,
        engine_states: recording.engine_states,
        parts: vec![(1, parts())],
        after: Vec::new(),
        add_unknown_keys: false,
    }
}

/// Adds a pass that reads nothing from disk. If it has more than two tokens, it requests logits for
/// one of them, otherwise for all.
fn pass(recording: &mut RecordingBuilder, tokens: u32, experts: [UsedExperts; 2]) -> u64 {
    let outputs = if tokens > 2 { 1 } else { tokens };
    let call = recording.begin(1, tokens, outputs);
    recording.end(call, experts.to_vec(), vec![(0, u64::from(tokens))]);
    recording.disk(idle_interval(1, &[call]));
    call
}

/// These experts were used, and possibly others.
fn incomplete(experts: &[u32], reason: &UnknownReason) -> UsedExperts {
    UsedExperts {
        experts: experts.to_vec(),
        incomplete: Some(reason.clone()),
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
        Part::WholeModel,
        tensor("token_embd.weight"),
        tensor(first[0]),
        tensor(second[0]),
        expert(&first, 1),
        expert(&first, 3),
        expert(&second, 7),
        Part::Union(vec![expert(&first, 0), expert(&second, 0)]),
        Part::Rows {
            tensor: "token_embd.weight".to_owned(),
            first: 8,
            rows: 4,
        },
    ]
}
