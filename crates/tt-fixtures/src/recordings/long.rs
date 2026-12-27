//! More generating passes than fit into a window.

use super::{
    Header, RecordingBuilder, Scenario, expert_tensor, idle_interval, known_experts, pages, reads,
    tensor,
};
use crate::Part;
use crate::event::{
    Access, DiskInterval, ExpertSelection, Graph, Location, Model, RamSnapshot, UsedExperts,
};

const PASSES: u64 = 80;

/// Passes 1 and 40 process a prompt, all others generate. Only pass 10 uses expert 7. The window of
/// 64 generating passes that ends with pass 74 begins with pass 10, and the one that ends with pass
/// 75 begins with pass 11.
pub(super) fn long() -> Scenario {
    let model = Model {
        number: 1,
        found_ns: 0,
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
            expert_tensor("blk.0.ffn_down_exps.weight", [32, 32], 8, 12288),
            // Pages 11 and 12.
            tensor("output.weight", &[32, 64], 45056),
        ],
        scheduler: 1,
        scheduler_changes: Vec::new(),
        is_draft: false,
    };
    let expert = |expert| Part::Expert {
        tensors: vec!["blk.0.ffn_down_exps.weight".to_owned()],
        expert,
    };

    let mut recording = RecordingBuilder::new();
    recording.model(model);
    recording.graph(Graph {
        number: 1,
        model: 1,
        scheduler: 1,
        reads: reads(&[
            (0, Access::Rows, Location::File),
            (1, Access::Experts, Location::File),
            (2, Access::Whole, Location::File),
        ]),
        selections: vec![ExpertSelection {
            tensors: vec![1],
            used_per_token: 2,
        }],
        cache_bytes: None,
    });
    // Everything except expert 7 is in RAM.
    recording.ram(RamSnapshot {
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
        let call = recording.begin(1, tokens, 1);
        if pass > 1 {
            recording.disk(period(pass - 1));
        }
        recording.end(call, vec![experts(pass)], vec![(0, u64::from(tokens))]);
    }
    recording.wait();
    recording.disk(period(PASSES));
    Scenario {
        label: "long",
        header: Header::default_header(),
        events: recording.events,
        engine_states: recording.engine_states,
        parts: vec![(1, vec![Part::WholeModel, expert(0), expert(7)])],
        after: vec![2, 39, 40, 74, 75, 78, 79, PASSES],
        add_unknown_keys: false,
    }
}

fn experts(pass: u64) -> UsedExperts {
    match pass {
        1 => known_experts(&[0, 1, 2, 3, 4, 5, 6]),
        10 => known_experts(&[4, 7]),
        40 => known_experts(&[1, 3, 5]),
        // The other passes cycle through the first seven experts. Expert 0 is used if `pass % 7` is
        // 0 or 2.
        _ => match pass % 7 {
            0 => known_experts(&[0, 3]),
            1 => known_experts(&[2, 5]),
            2 => known_experts(&[0, 4]),
            3 => known_experts(&[2, 6]),
            4 => known_experts(&[1, 4]),
            5 => known_experts(&[3, 6]),
            _ => known_experts(&[1, 5]),
        },
    }
}

/// Disk traffic during a pass.
fn period(pass: u64) -> DiskInterval {
    let quiet = idle_interval(1, &[pass]);
    match pass {
        // Reading expert 7 evicts expert 0, which is needed again four passes later.
        10 => DiskInterval {
            read: vec![pages(10, 1)],
            evicted: vec![pages(3, 1)],
            ..quiet
        },
        12 => DiskInterval {
            evicted: vec![pages(10, 1)],
            ..quiet
        },
        14 => DiskInterval {
            read: vec![pages(3, 1)],
            ..quiet
        },
        _ => quiet,
    }
}
