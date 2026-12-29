//! Disk reads of every kind of tensor.

use super::{
    Header, RecordingBuilder, Scenario, all_parts, expert_tensor, idle_interval, known_experts,
    pages, reads, tensor,
};
use crate::UnknownReason;
use crate::event::{
    Access, DiskInterval, ExpertSelection, Graph, Location, Model, RamSnapshot, UsedExperts,
};

/// A dense layer, and a layer with four experts that also has shared experts. Four passes generate
/// text. The first one reads everything from disk. The second one lost some of its experts, the
/// disk reads of the third one may have another cause, and those of the last one are unknown.
pub(super) fn kinds() -> Scenario {
    let model = Model {
        number: 1,
        found_ns: 0,
        name: "Kinds",
        architecture: "llama",
        experts_used: vec![2],
        value_experts_used: Vec::new(),
        read_ahead_bytes: None,
        files: vec![("kinds.gguf", 65536)],
        tensors: vec![
            // Pages 1 and 2. A row has 128 bytes.
            tensor("token_embd.weight", &[32, 64], 4096),
            // Pages 3 and 4.
            tensor("blk.0.attn_q.weight", &[32, 64], 12288),
            // Pages 5 and 6.
            tensor("blk.0.ffn_up.weight", &[32, 64], 20480),
            // Page 7 contains these two.
            tensor("blk.1.ffn_norm.weight", &[32], 28672),
            tensor("blk.1.ffn_gate_inp.weight", &[32, 4], 28800),
            // Pages 8 to 11, one for each expert.
            expert_tensor("blk.1.ffn_down_exps.weight", [32, 32], 4, 32768),
            // Pages 12 and 13.
            tensor("blk.1.ffn_down_shexp.weight", &[32, 64], 49152),
            // Pages 14 and 15.
            tensor("output.weight", &[32, 64], 57344),
        ],
        scheduler: 1,
        scheduler_changes: Vec::new(),
        is_draft: false,
    };
    let sets = vec![ExpertSelection {
        tensors: vec![5],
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
            (2, Access::Whole, Location::File),
            (3, Access::Whole, Location::File),
            (4, Access::Whole, Location::File),
            (5, Access::Experts, Location::File),
            (6, Access::Whole, Location::File),
            (7, Access::Whole, Location::File),
        ]),
        selections: sets,
        cache_bytes: None,
    });
    recording.ram(RamSnapshot {
        model: 1,
        at: 0,
        pages: vec![pages(0, 1)],
        copies: Vec::new(),
        tables: vec![(0, 4096)],
    });
    // Expert 1 is read as well, but not used.
    let pass = recording.begin(1, 1, 1);
    recording.end(pass, vec![known_experts(&[0, 2])], vec![(0, 1)]);
    recording.disk(DiskInterval {
        read: vec![pages(3, 8), pages(12, 4)],
        evicted: vec![pages(3, 1), pages(9, 1)],
        tables: vec![(0, 4096, 0)],
        ..idle_interval(1, &[pass])
    });
    // Expert 3 is read as well. It's unknown whether it was used.
    let pass = recording.begin(1, 2, 2);
    let some_lost = UsedExperts {
        experts: vec![1],
        incomplete: Some(UnknownReason::Lost { events: 3 }),
    };
    recording.end(pass, vec![some_lost], vec![(0, 2)]);
    recording.disk(DiskInterval {
        read: vec![pages(3, 1), pages(9, 1), pages(11, 1)],
        evicted: vec![pages(4, 1)],
        ..idle_interval(1, &[pass])
    });
    let pass = recording.begin(1, 1, 1);
    recording.end(pass, vec![known_experts(&[1, 3])], vec![(0, 1)]);
    recording.disk(DiskInterval {
        read: vec![pages(4, 1)],
        uncertain: true,
        ..idle_interval(1, &[pass])
    });
    let pass = recording.begin(1, 1, 1);
    recording.end(pass, vec![known_experts(&[0, 1])], vec![(0, 1)]);
    Scenario {
        label: "kinds",
        header: Header::default_header(),
        events: recording.events,
        engine_states: recording.engine_states,
        parts: vec![(1, parts)],
        after: Vec::new(),
        add_unknown_keys: false,
    }
}
