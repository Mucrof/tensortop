//! A server that is traced from the start. It loads its model, unloads it when there are no
//! requests, and loads it again.

use super::{
    Header, RecordingBuilder, Scenario, all_parts, expert_tensor, idle_interval, known_experts,
    pages, reads, tensor,
};
use crate::EngineActivity;
use crate::event::{Access, DiskInterval, ExpertSelection, Graph, Location, Model, RamSnapshot};

/// The attention matrix is repacked, everything else is read from the file. When the model is
/// loaded again, it keeps its number, its graph and its passes. At the end the server is asleep.
pub(super) fn sleep() -> Scenario {
    let sets = vec![ExpertSelection {
        tensors: vec![2],
        used_per_token: 2,
    }];
    let parts = all_parts(&model(), &sets);
    let mut recording = RecordingBuilder::new();
    recording.counters(1_000_000, 0, 0);
    recording.expect_state(EngineActivity::NoModel, 0);

    // Only the start of the file is in RAM, because the engine has read the metadata. Until a graph
    // shows how a tensor without experts is read, its pages are only reported as a total.
    recording.wait();
    recording.model(model());
    recording.loading(1);
    let asked = recording.now();
    recording.expect_state(EngineActivity::Loading, asked);
    recording.ram(RamSnapshot {
        model: 1,
        at: 0,
        pages: vec![pages(0, 1)],
        copies: Vec::new(),
        tables: Vec::new(),
    });
    recording.wait();
    recording.disk(DiskInterval {
        tables: vec![(0, 16384, 0), (1, 8192, 0)],
        ..idle_interval(1, &[])
    });
    recording.counters(1_200_000_000, 28672, 0);
    recording.expect_state(EngineActivity::Loading, asked);
    recording.wait();
    recording.disk(DiskInterval {
        read: vec![pages(9, 4)],
        tables: vec![(1, 8192, 0), (3, 16384, 0)],
        ..idle_interval(1, &[])
    });
    recording.loaded(1);
    recording.counters(2_300_000_000, 69632, 0);
    recording.expect_state(EngineActivity::Waiting, recording.now());

    recording.graph(Graph {
        number: 1,
        model: 1,
        scheduler: 1,
        reads: reads(&[
            (0, Access::Rows, Location::File),
            (1, Access::Whole, Location::Repacked),
            (2, Access::Experts, Location::File),
            (3, Access::Whole, Location::File),
        ]),
        selections: sets,
        cache_bytes: Some(1 << 20),
    });
    recording.ram(snapshot(vec![pages(0, 1), pages(5, 12)], true, 16384));
    let first = recording.begin(1, 1, 1);
    let live = recording.at;
    recording.expect_state(EngineActivity::Live, live);
    recording.end(first, vec![known_experts(&[0, 1])], vec![(0, 1)]);
    let second = recording.begin(1, 1, 1);
    recording.disk(idle_interval(1, &[first]));
    recording.end(second, vec![known_experts(&[1, 2])], vec![(0, 1)]);
    recording.wait();
    recording.disk(idle_interval(1, &[second]));

    // There are no requests, so the server unloads the model. The file stays in RAM until other
    // programs need the memory.
    (0..3).for_each(|_| recording.wait());
    recording.unloaded(1);
    let slept = recording.now();
    recording.expect_state(EngineActivity::NoModel, slept);
    recording.wait();
    recording.disk(DiskInterval {
        evicted: vec![pages(7, 4)],
        tables: vec![(0, 0, 8192)],
        ..idle_interval(1, &[])
    });
    recording.ram(snapshot(
        vec![pages(0, 1), pages(5, 2), pages(11, 6)],
        false,
        8192,
    ));
    recording.counters(2_310_000_000, 69632, 0);
    recording.expect_state(EngineActivity::NoModel, slept);

    // The next request wakes the server up. Now the pages of every tensor in an earlier graph are
    // listed.
    recording.wait();
    recording.loading(1);
    let woken = recording.now();
    recording.expect_state(EngineActivity::Loading, woken);
    recording.wait();
    recording.disk(DiskInterval {
        read: vec![pages(7, 4)],
        tables: vec![(0, 8192, 0)],
        ..idle_interval(1, &[])
    });
    recording.loaded(1);
    recording.expect_state(EngineActivity::Waiting, recording.now());
    // No snapshot has covered the new copy yet.
    let third = recording.begin(1, 1, 1);
    recording.expect_state(EngineActivity::Live, recording.at);
    recording.end(third, vec![known_experts(&[0, 3])], vec![(0, 1)]);
    let fourth = recording.begin(1, 1, 1);
    recording.disk(idle_interval(1, &[third]));
    recording.end(fourth, vec![known_experts(&[2, 3])], vec![(0, 1)]);
    recording.ram(snapshot(vec![pages(0, 1), pages(5, 12)], true, 16384));
    let fifth = recording.begin(1, 1, 1);
    recording.disk(idle_interval(1, &[fourth]));
    recording.end(fifth, vec![known_experts(&[0, 1])], vec![(0, 1)]);
    recording.wait();
    recording.disk(idle_interval(1, &[fifth]));

    // The next load is so fast that a pass begins before the end of the load is noticed.
    (0..3).for_each(|_| recording.wait());
    recording.unloaded(1);
    recording.wait();
    recording.loading(1);
    let sixth = recording.begin(1, 1, 1);
    let live = recording.at;
    recording.expect_state(EngineActivity::Live, live);
    recording.loaded(1);
    recording.expect_state(EngineActivity::Live, live);
    recording.end(sixth, vec![known_experts(&[0, 1])], vec![(0, 1)]);
    recording.wait();
    recording.disk(idle_interval(1, &[sixth]));
    recording.ram(snapshot(vec![pages(0, 1), pages(5, 12)], true, 16384));
    (0..3).for_each(|_| recording.wait());
    recording.unloaded(1);
    let slept = recording.now();
    recording.wait();
    recording.disk(DiskInterval {
        evicted: vec![pages(5, 4)],
        ..idle_interval(1, &[])
    });
    recording.counters(2_900_000_000, 94208, 0);
    recording.expect_state(EngineActivity::NoModel, slept);
    Scenario {
        label: "sleep",
        header: Header::default_header(),
        events: recording.events,
        engine_states: recording.engine_states,
        parts: vec![(1, parts)],
        after: Vec::new(),
        add_unknown_keys: false,
    }
}

/// A RAM snapshot with these pages, the copy if `copy` is set, and this part of the embedding
/// table.
fn snapshot(pages: Vec<crate::event::PageRun>, copy: bool, table_bytes: u64) -> RamSnapshot {
    RamSnapshot {
        model: 1,
        at: 0,
        pages,
        copies: copy.then_some((1, 0, 16384)).into_iter().collect(),
        tables: vec![(0, table_bytes)],
    }
}

fn model() -> Model {
    Model {
        number: 1,
        found_ns: 0,
        name: "Sleep",
        architecture: "llama",
        experts_used: vec![2],
        value_experts_used: Vec::new(),
        read_ahead_bytes: None,
        files: vec![("sleep.gguf", 69632)],
        tensors: vec![
            // Pages 1 to 4, and pages 5 to 8.
            tensor("token_embd.weight", &[64, 64], 4096),
            tensor("blk.0.attn_output.weight", &[64, 64], 20480),
            // One page per expert, pages 9 to 12.
            expert_tensor("blk.0.ffn_up_exps.weight", [32, 32], 4, 36864),
            // Pages 13 to 16.
            tensor("output.weight", &[64, 64], 53248),
        ],
        scheduler: 1,
        scheduler_changes: Vec::new(),
        is_draft: false,
    }
}
