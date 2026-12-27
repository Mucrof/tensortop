//! Every state that an engine can be in.

use super::{Head, Story, Teller, all_parts, pages, quiet, reads, tensor};
use crate::Doing;
use crate::story::{Home, How, List, Model, Ram};

/// Goes through all engine states, one after the other. The process counters are only sampled from
/// time to time, and a sample describes the time since the previous one.
pub(super) fn states() -> Story {
    let parts = all_parts(&model(), &[]);
    let mut tell = Teller::new();
    tell.alive(1_000_000, 0, 0);
    tell.does(Doing::NoModel, 0);
    tell.wait();
    let loaded = tell.now();
    load(&mut tell);
    tell.does(Doing::Waiting, loaded);

    // The engine uses the CPU for something that isn't a pass, and stops again.
    tell.wait();
    tell.wait();
    tell.alive(2_000_000_000, 0, 0);
    tell.does(Doing::Waiting, loaded);
    tell.wait();
    tell.alive(3_000_000_000, 0, 0);
    tell.does(Doing::NoPasses, loaded);
    tell.wait();
    tell.alive(3_000_000_000, 0, 0);
    tell.does(Doing::Waiting, loaded);

    // There is only one second between these passes, so the engine stays live.
    let first = tell.begin(1, 1, 1);
    let live = tell.at;
    tell.does(Doing::Live, live);
    tell.end(first, Vec::new(), vec![(0, 1)]);
    tell.disk(quiet(1, &[first]));
    tell.wait();
    let long = tell.begin(1, 2, 2);
    let began = tell.at;
    tell.does(Doing::Live, live);
    // This pass takes slightly more than three seconds, so it counts as long.
    (0..3).for_each(|_| tell.wait());
    tell.disk(quiet(1, &[long]));
    tell.alive(6_000_000_000, 0, 0);
    tell.does(Doing::Working, began);
    tell.end(long, Vec::new(), vec![(0, 2)]);
    let answered = tell.now();
    tell.does(Doing::Live, live);

    // No more requests arrive. The engine only counts as idle after three seconds.
    (0..3).for_each(|_| tell.wait());
    tell.disk(quiet(1, &[long]));
    tell.alive(6_001_000_000, 0, 0);
    tell.does(Doing::Live, live);
    tell.wait();
    tell.alive(6_002_000_000, 0, 0);
    tell.does(Doing::Idle, answered);
    let busy = tell.now();
    (0..3).for_each(|_| tell.wait());
    tell.alive(9_000_000_000, 0, 0);
    tell.does(Doing::NoPasses, busy);

    // This pass fails right away, so its end is never reported. Until the next pass begins, only
    // the process counters show that it's no longer running.
    let broken_off = tell.begin(1, 1, 1);
    let began = tell.at;
    tell.does(Doing::Live, began);
    (0..3).for_each(|_| tell.wait());
    tell.alive(9_000_000_000, 0, 0);
    tell.does(Doing::Idle, began);
    let next = tell.begin(1, 1, 1);
    tell.does(Doing::Live, tell.at);
    tell.disk(quiet(1, &[broken_off]));
    tell.end(next, Vec::new(), vec![(0, 1)]);
    tell.disk(quiet(1, &[next]));
    tell.alive(9_001_000_000, 0, 0);

    // The engine unloads the model. Later it uses the CPU for something else.
    tell.wait();
    tell.gone(1);
    let gone = tell.now();
    tell.does(Doing::NoModel, gone);
    tell.wait();
    tell.alive(9_001_000_000, 0, 0);
    tell.does(Doing::NoModel, gone);
    let busy = tell.now();
    (0..3).for_each(|_| tell.wait());
    tell.alive(12_000_000_000, 0, 0);
    tell.does(Doing::NoPasses, busy);

    // The next request makes the engine load the model again.
    tell.loading(1);
    let asked = tell.now();
    tell.does(Doing::Loading, asked);
    (0..4).for_each(|_| tell.wait());
    tell.alive(16_000_000_000, 36864, 0);
    tell.does(Doing::Loading, asked);
    tell.loaded(1);
    let loaded = tell.now();
    tell.does(Doing::Waiting, loaded);
    tell.wait();
    // The engine uses the same graph as before, so it isn't reported again.
    let woken = tell.begin(1, 1, 1);
    tell.does(Doing::Live, tell.at);
    tell.end(woken, Vec::new(), vec![(0, 1)]);
    tell.ended();
    tell.does(Doing::Ended, tell.now());
    Story {
        label: "states",
        head: Head::plain(),
        events: tell.story,
        engine: tell.engine,
        parts: vec![(1, parts)],
        after: Vec::new(),
        odd_keys: false,
    }
}

/// Adds the model and its graph. The whole file is in RAM.
fn load(tell: &mut Teller) {
    tell.model(model());
    tell.list(List {
        number: 1,
        model: 1,
        scheduler: 1,
        reads: reads(&[(0, How::Rows, Home::File), (1, How::Whole, Home::File)]),
        sets: Vec::new(),
        cache_bytes: None,
    });
    tell.ram(Ram {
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
        at: 0,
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
        later: Vec::new(),
        helps: false,
    }
}
