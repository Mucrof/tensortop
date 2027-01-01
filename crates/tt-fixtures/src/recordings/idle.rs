//! An engine that hasn't received a request since tensortop was attached. A memory scan has found
//! the locations of its tensors.

use super::{
    Header, RecordingBuilder, Scenario, all_parts, expert_tensor, idle_interval, known_experts,
    pages, reads, tensor,
};
use crate::event::{Access, DiskInterval, ExpertSelection, Graph, Location, Model, RamSnapshot};

/// The embedding table is also the output matrix, and the engine has repacked it for that purpose.
/// The scan didn't find the first norm. The engine has a copy of the last norm, which the kernel
/// has swapped out.
pub(super) fn idle() -> Scenario {
    let mut recording = RecordingBuilder::new();
    first_snapshot(&mut recording);
    scenario("idle", recording)
}

/// Then a request arrives. The first pass requests no logits, so its graph doesn't contain the last
/// norm. The second one processes the last token of the prompt, and the third one a generated token.
/// Later the server unloads the model and loads it again, and the tensors end up in other locations.
pub(super) fn asked() -> Scenario {
    let mut recording = RecordingBuilder::new();
    first_snapshot(&mut recording);
    let graph = |number, with_output: bool| {
        let mut read = vec![
            (0, Access::Rows, Location::File),
            (1, Access::Whole, Location::File),
            (2, Access::Whole, Location::Repacked),
            (3, Access::Experts, Location::File),
        ];
        if with_output {
            read.push((4, Access::Whole, Location::Copied));
            read.push((0, Access::Whole, Location::Repacked));
        }
        Graph {
            number,
            model: 1,
            context: 1,
            reads: reads(&read),
            selections: sets(),
            cache_bytes: None,
        }
    };
    recording.graph(graph(1, false));
    let prompt = recording.begin(1, 2, 0);
    recording.end(prompt, vec![known_experts(&[0, 1])], vec![(0, 2)]);
    recording.disk(DiskInterval {
        read: vec![pages(5, 1)],
        ..idle_interval(1, &[prompt])
    });
    recording.graph(graph(2, true));
    for _ in 0..2 {
        let word = recording.begin(2, 1, 1);
        recording.end(word, vec![known_experts(&[1, 2])], vec![(0, 1)]);
        recording.disk(idle_interval(1, &[word]));
    }
    (0..3).for_each(|_| recording.wait());
    recording.unloaded(1);
    recording.wait();
    recording.loading(1);
    recording.wait();
    recording.loaded(1);
    recording.locations_found(1, &[(2, Location::Copied), (4, Location::Gpu)]);
    recording.locations_found(1, &[(2, Location::Repacked), (3, Location::Unknown)]);
    scenario("asked", recording)
}

fn first_snapshot(recording: &mut RecordingBuilder) {
    recording.model(model());
    recording.locations_found(
        1,
        &[
            (0, Location::File),
            (0, Location::Repacked),
            (2, Location::Repacked),
            (3, Location::File),
            (4, Location::Copied),
        ],
    );
    recording.ram(RamSnapshot {
        model: 1,
        at: 0,
        // The experts are read from the file. Their pages are listed from the first snapshot on.
        pages: vec![pages(0, 1), pages(10, 4)],
        copies: vec![(0, 0, 16384), (2, 0, 12288)],
        tables: vec![(0, 16384)],
    });
    recording.wait();
    recording.counters(2_000_000, 86016, 0);
}

fn scenario(label: &'static str, recording: RecordingBuilder) -> Scenario {
    Scenario {
        label,
        header: Header::default_header(),
        events: recording.events,
        engine_states: recording.engine_states,
        parts: vec![(1, all_parts(&model(), &sets()))],
        after: Vec::new(),
        add_unknown_keys: false,
    }
}

fn sets() -> Vec<ExpertSelection> {
    vec![ExpertSelection {
        tensors: vec![3],
        used_per_token: 2,
    }]
}

fn model() -> Model {
    Model {
        number: 1,
        found_ns: 0,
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
            expert_tensor("blk.0.ffn_up_exps.weight", [32, 32], 4, 40960),
            // The start of page 14.
            tensor("output_norm.weight", &[64], 57344),
        ],
        context: 1,
        context_changes: Vec::new(),
        is_draft: false,
    }
}
