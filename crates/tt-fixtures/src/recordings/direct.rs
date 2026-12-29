//! An engine that reads the model with direct I/O, so almost nothing of it gets into the page
//! cache.

use super::{
    Header, RecordingBuilder, Scenario, all_parts, expert_tensor, idle_interval, known_experts,
    pages, reads, tensor,
};
use crate::event::{Access, DiskInterval, ExpertSelection, Graph, Location, Model, RamSnapshot};

/// The engine copies everything except the experts when it loads the model. It reads an expert from
/// the file whenever a pass needs it. An expert has one and a half pages, so experts 0 and 1 share a
/// page, and so do experts 2 and 3.
pub(super) fn direct() -> Scenario {
    let sets = vec![ExpertSelection {
        tensors: vec![2],
        used_per_token: 2,
    }];
    let parts = all_parts(&model(), &sets);
    let mut recording = RecordingBuilder::new();
    recording.model(model());
    recording.loading(1);
    // The engine has read the metadata through the page cache.
    recording.ram(snapshot(Vec::new()));
    // The last page is read twice. Until a graph shows how a tensor without experts is read, its
    // pages are only reported as a total.
    recording.wait();
    recording.disk(DiskInterval {
        direct: vec![pages(15, 1)],
        direct_tables: vec![(0, 16384), (1, 16384)],
        reread_bytes: 4096,
        ..idle_interval(1, &[])
    });
    recording.loaded(1);
    recording.graph(Graph {
        number: 1,
        model: 1,
        scheduler: 1,
        reads: reads(&[
            (0, Access::Rows, Location::Copied),
            (1, Access::Whole, Location::Copied),
            (2, Access::Experts, Location::File),
            (3, Access::Whole, Location::Copied),
        ]),
        selections: sets,
        cache_bytes: None,
    });
    recording.ram(snapshot(vec![(0, 0, 16384), (1, 0, 16384), (3, 0, 256)]));

    let one = recording.begin(1, 1, 1);
    recording.end(one, vec![known_experts(&[0, 1])], vec![(0, 1)]);
    // Expert 1 is read again, because it isn't in RAM.
    let two = recording.begin(1, 1, 1);
    recording.disk(DiskInterval {
        direct: vec![pages(9, 3)],
        ..idle_interval(1, &[one])
    });
    recording.end(two, vec![known_experts(&[1, 3])], vec![(0, 1)]);
    // This pass reads expert 2 through the page cache, where it stays, and the rest of expert 3 with
    // direct I/O.
    let three = recording.begin(1, 1, 1);
    recording.disk(DiskInterval {
        direct: vec![pages(10, 2), pages(13, 2)],
        ..idle_interval(1, &[two])
    });
    recording.end(three, vec![known_experts(&[2, 3])], vec![(0, 1)]);
    recording.wait();
    recording.disk(DiskInterval {
        read: vec![pages(12, 2)],
        direct: vec![pages(14, 1)],
        ..idle_interval(1, &[three])
    });
    // Another process copies the file with direct I/O.
    recording.wait();
    recording.disk(DiskInterval {
        direct: vec![pages(0, 1), pages(5, 11)],
        direct_tables: vec![(0, 16384)],
        uncertain: true,
        ..idle_interval(1, &[])
    });
    let four = recording.begin(1, 1, 1);
    recording.end(four, vec![known_experts(&[0, 2])], vec![(0, 1)]);
    recording.wait();
    recording.disk(DiskInterval {
        direct: vec![pages(9, 2)],
        ..idle_interval(1, &[four])
    });
    Scenario {
        label: "direct",
        header: Header::default_header(),
        events: recording.events,
        engine_states: recording.engine_states,
        parts: vec![(1, parts)],
        after: Vec::new(),
        add_unknown_keys: false,
    }
}

/// Only the metadata of the file is in RAM, and these byte ranges of copies.
fn snapshot(copies: Vec<(usize, u64, u64)>) -> RamSnapshot {
    RamSnapshot {
        model: 1,
        at: 0,
        pages: vec![pages(0, 1)],
        copies,
        tables: Vec::new(),
    }
}

fn model() -> Model {
    Model {
        number: 1,
        found_ns: 0,
        name: "Direct",
        architecture: "llama",
        experts_used: vec![2],
        value_experts_used: Vec::new(),
        read_ahead_bytes: None,
        files: vec![("direct.gguf", 61440 + 256)],
        tensors: vec![
            // Pages 1 to 4.
            tensor("token_embd.weight", &[64, 64], 4096),
            // Pages 5 to 8.
            tensor("blk.0.attn_output.weight", &[64, 64], 20480),
            // Pages 9 to 14.
            expert_tensor("blk.0.ffn_down_exps.weight", [32, 48], 4, 36864),
            // The start of page 15.
            tensor("output_norm.weight", &[64], 61440),
        ],
        scheduler: 1,
        scheduler_changes: Vec::new(),
        is_draft: false,
    }
}
