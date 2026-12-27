//! What an engine does while no pass ends.

use super::{Head, Story, Teller, all_parts, pages, quiet, reads, tensor};
use crate::Doing;
use crate::story::{Home, How, List, Model, Ram};

/// Everything that can be said about an engine, one after the other. Somebody looks at its counters
/// from time to time, and what they say is about the time since the look before.
pub(super) fn states() -> Story {
    let parts = all_parts(&model(1), &[]);
    let mut tell = Teller::new();
    tell.alive(1_000_000, 0, 0);
    tell.does(Doing::NoModel, 0);
    tell.wait();
    let loaded = tell.now();
    load(&mut tell, 1);
    tell.does(Doing::Waiting, loaded);

    // It computes something that is no pass, and stops again.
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

    // One second lies between these passes, so they follow each other.
    let first = tell.begin(1, 1, 1);
    let live = tell.at;
    tell.does(Doing::Live, live);
    tell.end(first, Vec::new(), vec![(0, 1)]);
    tell.disk(quiet(1, &[first]));
    tell.wait();
    let long = tell.begin(1, 2, 2);
    let began = tell.at;
    tell.does(Doing::Live, live);
    // This one takes a little more than three seconds.
    (0..3).for_each(|_| tell.wait());
    tell.disk(quiet(1, &[long]));
    tell.alive(6_000_000_000, 0, 0);
    tell.does(Doing::Working, began);
    tell.end(long, Vec::new(), vec![(0, 2)]);
    let answered = tell.now();
    tell.does(Doing::Live, live);

    // Nobody asks for anything. That takes three seconds to see.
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

    // An error ends this pass at once, and nobody sees an end. Before the next one begins, only the
    // counters tell that it does not run any more.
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

    // The engine gives the memory back. For the next question it reads the model again.
    tell.wait();
    tell.gone(1);
    let gone = tell.now();
    tell.does(Doing::NoModel, gone);
    tell.wait();
    tell.alive(9_001_000_000, 0, 0);
    tell.does(Doing::NoModel, gone);
    let asked = tell.now();
    tell.wait();
    tell.alive(9_010_000_000, 36864, 0);
    tell.does(Doing::Loading, asked);
    tell.wait();
    let loaded = tell.now();
    load(&mut tell, 2);
    tell.does(Doing::Waiting, loaded);
    tell.wait();
    tell.ended();
    tell.does(Doing::Ended, tell.now());
    Story {
        label: "states",
        head: Head::plain(),
        events: tell.story,
        engine: tell.engine,
        parts: vec![(1, parts.clone()), (2, parts)],
        after: Vec::new(),
        odd_keys: false,
    }
}

/// All of the file is in RAM afterwards.
fn load(tell: &mut Teller, number: u32) {
    tell.model(model(number));
    tell.list(List {
        number,
        model: number,
        scheduler: number,
        reads: reads(&[(0, How::Rows, Home::File), (1, How::Whole, Home::File)]),
        sets: Vec::new(),
        cache_bytes: None,
    });
    tell.ram(Ram {
        model: number,
        at: 0,
        pages: vec![pages(0, 1), pages(5, 4)],
        copies: Vec::new(),
        tables: vec![(0, 16384)],
    });
}

fn model(number: u32) -> Model {
    Model {
        number,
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
        scheduler: number,
        later: Vec::new(),
        helps: false,
    }
}
