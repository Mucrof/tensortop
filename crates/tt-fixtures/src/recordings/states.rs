//! Every state that an engine can be in.

use super::{Header, RecordingBuilder, Scenario, all_parts, idle_interval, pages, reads, tensor};
use crate::EngineActivity;
use crate::event::{Access, Graph, Location, Model, RamSnapshot};

/// Goes through all engine states, one after the other. The process counters are only sampled from
/// time to time, and a sample describes the time since the previous one.
pub(super) fn states() -> Scenario {
    let parts = all_parts(&model(), &[]);
    let mut recording = RecordingBuilder::new();
    recording.counters(1_000_000, 0, 0);
    recording.expect_state(EngineActivity::NoModel, 0);
    recording.wait();
    let loaded = recording.now();
    load(&mut recording);
    recording.expect_state(EngineActivity::Waiting, loaded);

    // The engine uses the CPU for something that isn't a pass, and stops again.
    recording.wait();
    recording.wait();
    recording.counters(2_000_000_000, 0, 0);
    recording.expect_state(EngineActivity::Waiting, loaded);
    recording.wait();
    recording.counters(3_000_000_000, 0, 0);
    recording.expect_state(EngineActivity::NoPasses, loaded);
    recording.wait();
    recording.counters(3_000_000_000, 0, 0);
    recording.expect_state(EngineActivity::Waiting, loaded);

    // There is only one second between these passes, so the engine stays live.
    let first = recording.begin(1, 1, 1);
    let live = recording.at;
    recording.expect_state(EngineActivity::Live, live);
    recording.end(first, Vec::new(), vec![(0, 1)]);
    recording.disk(idle_interval(1, &[first]));
    recording.wait();
    let long = recording.begin(1, 2, 2);
    let start = recording.at;
    recording.expect_state(EngineActivity::Live, live);
    // This pass takes slightly more than three seconds, so it counts as long.
    (0..3).for_each(|_| recording.wait());
    recording.disk(idle_interval(1, &[long]));
    recording.counters(6_000_000_000, 0, 0);
    recording.expect_state(EngineActivity::Working, start);
    recording.end(long, Vec::new(), vec![(0, 2)]);
    let answered = recording.now();
    recording.expect_state(EngineActivity::Live, live);

    // No more requests arrive. The engine only counts as idle after three seconds.
    (0..3).for_each(|_| recording.wait());
    recording.disk(idle_interval(1, &[long]));
    recording.counters(6_001_000_000, 0, 0);
    recording.expect_state(EngineActivity::Live, live);
    recording.wait();
    recording.counters(6_002_000_000, 0, 0);
    recording.expect_state(EngineActivity::Idle, answered);
    let busy = recording.now();
    (0..3).for_each(|_| recording.wait());
    recording.counters(9_000_000_000, 0, 0);
    recording.expect_state(EngineActivity::NoPasses, busy);

    // This pass fails right away, so its end is never reported. Until the next pass begins, only
    // the process counters show that it's no longer running.
    let broken_off = recording.begin(1, 1, 1);
    let start = recording.at;
    recording.expect_state(EngineActivity::Live, start);
    (0..3).for_each(|_| recording.wait());
    recording.counters(9_000_000_000, 0, 0);
    recording.expect_state(EngineActivity::Idle, start);
    let next = recording.begin(1, 1, 1);
    recording.expect_state(EngineActivity::Live, recording.at);
    recording.disk(idle_interval(1, &[broken_off]));
    recording.end(next, Vec::new(), vec![(0, 1)]);
    recording.disk(idle_interval(1, &[next]));
    recording.counters(9_001_000_000, 0, 0);

    // The engine unloads the model. Later it uses the CPU for something else.
    recording.wait();
    recording.unloaded(1);
    let unloaded = recording.now();
    recording.expect_state(EngineActivity::NoModel, unloaded);
    recording.wait();
    recording.counters(9_001_000_000, 0, 0);
    recording.expect_state(EngineActivity::NoModel, unloaded);
    let busy = recording.now();
    (0..3).for_each(|_| recording.wait());
    recording.counters(12_000_000_000, 0, 0);
    recording.expect_state(EngineActivity::NoPasses, busy);

    // The next request makes the engine load the model again.
    recording.loading(1);
    let asked = recording.now();
    recording.expect_state(EngineActivity::Loading, asked);
    (0..4).for_each(|_| recording.wait());
    recording.counters(16_000_000_000, 36864, 0);
    recording.expect_state(EngineActivity::Loading, asked);
    recording.loaded(1);
    let loaded = recording.now();
    recording.expect_state(EngineActivity::Waiting, loaded);
    recording.wait();
    // The engine uses the same graph as before, so it isn't reported again.
    let woken = recording.begin(1, 1, 1);
    recording.expect_state(EngineActivity::Live, recording.at);
    recording.end(woken, Vec::new(), vec![(0, 1)]);
    recording.exited();
    recording.expect_state(EngineActivity::Ended, recording.now());
    Scenario {
        label: "states",
        header: Header::default_header(),
        events: recording.events,
        engine_states: recording.engine_states,
        parts: vec![(1, parts)],
        after: Vec::new(),
        add_unknown_keys: false,
    }
}

/// Adds the model and its graph. The whole file is in RAM.
fn load(recording: &mut RecordingBuilder) {
    recording.model(model());
    recording.graph(Graph {
        number: 1,
        model: 1,
        scheduler: 1,
        reads: reads(&[
            (0, Access::Rows, Location::File),
            (1, Access::Whole, Location::File),
        ]),
        selections: Vec::new(),
        cache_bytes: None,
    });
    recording.ram(RamSnapshot {
        model: 1,
        at: 0,
        pages: vec![pages(0, 1), pages(5, 4)],
        copies: Vec::new(),
        tables: vec![(0, 16384)],
    });
}

fn model() -> Model {
    Model {
        number: 1,
        found_ns: 0,
        name: "States",
        architecture: "llama",
        experts_used: Vec::new(),
        value_experts_used: Vec::new(),
        read_ahead_bytes: None,
        files: vec![("states.gguf", 36864)],
        tensors: vec![
            // Pages 1 to 4, and pages 5 to 8.
            tensor("token_embd.weight", &[64, 64], 4096),
            tensor("output.weight", &[64, 64], 20480),
        ],
        scheduler: 1,
        scheduler_changes: Vec::new(),
        is_draft: false,
    }
}
