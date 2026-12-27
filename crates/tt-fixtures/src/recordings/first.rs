//! The smallest recording.

use super::{
    Header, RecordingBuilder, Scenario, all_parts, expert_tensor, idle_interval, known_experts,
    pages, reads, tensor,
};
use crate::event::{Access, DiskInterval, ExpertSelection, Graph, Location, Model, RamSnapshot};

/// One layer with four experts. A prompt of three tokens is followed by two generating passes. An
/// expert has one and a half pages in each of two tensors, so experts 0 and 1 share a page, and so
/// do experts 2 and 3.
pub(super) fn first() -> Scenario {
    let model = Model {
        number: 1,
        found_ns: 0,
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
            expert_tensor("blk.0.ffn_gate_exps.weight", [64, 24], 4, 32768),
            // Pages 14 to 19.
            expert_tensor("blk.0.ffn_down_exps.weight", [24, 64], 4, 57344),
            // The start of page 20.
            tensor("output_norm.weight", &[64], 81920),
            // The rest of page 20, and pages 21 to 24.
            tensor("output.weight", &[64, 64], 82176),
        ],
        scheduler: 1,
        scheduler_changes: Vec::new(),
        is_draft: false,
    };
    let sets = vec![ExpertSelection {
        tensors: vec![2, 3],
        used_per_token: 2,
    }];
    let parts = all_parts(&model, &sets);

    let mut recording = RecordingBuilder::new();
    recording.model(model);
    recording.graph(Graph {
        number: 1,
        model: 1,
        scheduler: 1,
        reads: reads(&[
            (0, Access::Rows, Location::File),
            (1, Access::Whole, Location::File),
            (2, Access::Experts, Location::File),
            (3, Access::Experts, Location::File),
            (4, Access::Whole, Location::File),
            (5, Access::Whole, Location::File),
        ]),
        selections: sets,
        cache_bytes: Some(65536),
    });
    recording.ram(RamSnapshot {
        model: 1,
        at: 0,
        pages: vec![pages(0, 1), pages(5, 3)],
        copies: Vec::new(),
        tables: vec![(0, 4096)],
    });
    let pass = recording.begin(1, 3, 1);
    recording.end(pass, vec![known_experts(&[0, 1])], vec![(0, 3)]);
    recording.disk(DiskInterval {
        read: vec![pages(8, 3), pages(14, 3), pages(20, 5)],
        ..idle_interval(1, &[pass])
    });
    let pass = recording.begin(1, 1, 1);
    recording.end(pass, vec![known_experts(&[1, 2])], vec![(0, 1)]);
    // Page 13 belongs to expert 3, which this pass doesn't use. Page 5 is evicted after it was
    // used.
    recording.disk(DiskInterval {
        read: vec![pages(11, 3), pages(17, 2)],
        evicted: vec![pages(5, 1)],
        ..idle_interval(1, &[pass])
    });
    let pass = recording.begin(1, 1, 1);
    recording.end(pass, vec![known_experts(&[2, 3])], vec![(0, 1)]);
    recording.disk(DiskInterval {
        read: vec![pages(5, 1), pages(19, 1)],
        ..idle_interval(1, &[pass])
    });
    Scenario {
        label: "first",
        header: Header::default_header(),
        events: recording.events,
        engine_states: recording.engine_states,
        parts: vec![(1, parts)],
        after: Vec::new(),
        add_unknown_keys: false,
    }
}
