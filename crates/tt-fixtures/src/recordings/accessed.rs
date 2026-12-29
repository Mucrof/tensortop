//! An engine without ggml that has mapped its model file. Its passes can't be traced, so the
//! recording only shows what is in RAM, what is read from disk, and what the CPU accessed.

use super::{
    Header, RecordingBuilder, Scenario, all_parts, expert_tensor, idle_interval, pages, tensor,
};
use crate::event::{AccessedWindow, DiskInterval, ExpertSelection, Model, PieceList, RamSnapshot};
use crate::{ExpectedSourceState, UnknownReason};

/// In the first window, expert 2 is read from disk and expert 0 is evicted. The two small tensors
/// at the start of a page can't be told apart. Then the engine unmaps the last norm.
pub(super) fn accessed() -> Scenario {
    let mut recording = RecordingBuilder::new();
    recording.model(model());
    recording.ram(RamSnapshot {
        model: 1,
        at: 0,
        pages: vec![pages(0, 1), pages(5, 1), pages(10, 2), pages(14, 1)],
        copies: Vec::new(),
        tables: vec![(0, 8192), (3, 16384)],
    });
    recording.wait();
    recording.disk(DiskInterval {
        read: vec![pages(12, 1)],
        evicted: vec![pages(10, 1)],
        ..idle_interval(1, &[])
    });
    let table = ("rows_are_text", tensors(&[0]));
    let small = ("shared", tensors(&[1, 2]));
    recording.accessed(AccessedWindow {
        accessed: with_experts(&[3, 5], &[1]),
        unchecked: vec![
            table.clone(),
            small.clone(),
            ("changed", with_experts(&[], &[0, 2])),
        ],
        ..AccessedWindow::of(1)
    });
    recording.wait();
    recording.counters(1_900_000_000, 4096, 0);
    recording.disk(idle_interval(1, &[]));
    recording.accessed(AccessedWindow {
        accessed: with_experts(&[3], &[1, 2]),
        unchecked: vec![table, small, ("not_mapped", tensors(&[5]))],
        ..AccessedWindow::of(1)
    });

    let mut header = Header::default_header();
    for (source, state) in &mut header.sources {
        match *source {
            "tensors" | "experts" => {
                let reason = UnknownReason::UnsupportedEngine("it has no symbols of ggml".into());
                *state = ExpectedSourceState::Unavailable(reason);
            }
            "accessed" => *state = ExpectedSourceState::Working,
            _ => {}
        }
    }
    let sets = vec![ExpertSelection {
        tensors: vec![4],
        used_per_token: 2,
    }];
    Scenario {
        label: "accessed",
        header,
        events: recording.events,
        engine_states: recording.engine_states,
        parts: vec![(1, all_parts(&model(), &sets))],
        after: Vec::new(),
        add_unknown_keys: false,
    }
}

fn tensors(tensors: &[usize]) -> PieceList {
    PieceList {
        tensors: tensors.to_vec(),
        experts: Vec::new(),
    }
}

fn with_experts(tensors: &[usize], experts: &[u32]) -> PieceList {
    PieceList {
        tensors: tensors.to_vec(),
        experts: vec![(4, experts.to_vec())],
    }
}

fn model() -> Model {
    Model {
        number: 1,
        found_ns: 0,
        name: "Accessed",
        architecture: "llama",
        experts_used: vec![2],
        value_experts_used: Vec::new(),
        read_ahead_bytes: None,
        files: vec![("accessed.gguf", 57344 + 256)],
        tensors: vec![
            // Pages 1 to 4.
            tensor("token_embd.weight", &[64, 64], 4096),
            // Page 5 contains these two.
            tensor("blk.0.attn_norm.weight", &[64], 20480),
            tensor("blk.0.ffn_gate_inp.weight", &[32, 4], 20736),
            // Pages 6 to 9.
            tensor("blk.0.attn_output.weight", &[64, 64], 24576),
            // One page for each expert, pages 10 to 13.
            expert_tensor("blk.0.ffn_up_exps.weight", [32, 32], 4, 40960),
            // The start of page 14.
            tensor("output_norm.weight", &[64], 57344),
        ],
        scheduler: 1,
        scheduler_changes: Vec::new(),
        is_draft: false,
    }
}
