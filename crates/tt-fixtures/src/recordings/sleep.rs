//! A server that is traced from the start. It loads its model, unloads it when there are no
//! requests, and loads it again.

use super::{Head, Story, Teller, all_parts, known, pages, quiet, reads, stack, tensor};
use crate::Doing;
use crate::story::{Disk, Home, How, List, Model, Ram, Set};

/// The attention matrix is repacked, everything else is read from the file. When the model is
/// loaded again, it keeps its number, its graph and its passes. At the end the server is asleep.
pub(super) fn sleep() -> Story {
    let sets = vec![Set {
        tensors: vec![2],
        used_per_token: 2,
    }];
    let parts = all_parts(&model(), &sets);
    let mut tell = Teller::new();
    tell.alive(1_000_000, 0, 0);
    tell.does(Doing::NoModel, 0);

    // Only the start of the file is in RAM, because the engine has read the metadata. Until a graph
    // shows how a tensor without experts is read, its pages are only reported as a total.
    tell.wait();
    tell.model(model());
    tell.loading(1);
    let asked = tell.now();
    tell.does(Doing::Loading, asked);
    tell.ram(Ram {
        model: 1,
        at: 0,
        pages: vec![pages(0, 1)],
        copies: Vec::new(),
        tables: Vec::new(),
    });
    tell.wait();
    tell.disk(Disk {
        tables: vec![(0, 16384, 0), (1, 8192, 0)],
        ..quiet(1, &[])
    });
    tell.alive(1_200_000_000, 28672, 0);
    tell.does(Doing::Loading, asked);
    tell.wait();
    tell.disk(Disk {
        read: vec![pages(9, 4)],
        tables: vec![(1, 8192, 0), (3, 16384, 0)],
        ..quiet(1, &[])
    });
    tell.loaded(1);
    tell.alive(2_300_000_000, 69632, 0);
    tell.does(Doing::Waiting, tell.now());

    tell.list(List {
        number: 1,
        model: 1,
        scheduler: 1,
        reads: reads(&[
            (0, How::Rows, Home::File),
            (1, How::Whole, Home::Converted),
            (2, How::Experts, Home::File),
            (3, How::Whole, Home::File),
        ]),
        sets,
        cache_bytes: Some(1 << 20),
    });
    tell.ram(snapshot(vec![pages(0, 1), pages(5, 12)], true, 16384));
    let first = tell.begin(1, 1, 1);
    let live = tell.at;
    tell.does(Doing::Live, live);
    tell.end(first, vec![known(&[0, 1])], vec![(0, 1)]);
    let second = tell.begin(1, 1, 1);
    tell.disk(quiet(1, &[first]));
    tell.end(second, vec![known(&[1, 2])], vec![(0, 1)]);
    tell.wait();
    tell.disk(quiet(1, &[second]));

    // There are no requests, so the server unloads the model. The file stays in RAM until other
    // programs need the memory.
    (0..3).for_each(|_| tell.wait());
    tell.gone(1);
    let slept = tell.now();
    tell.does(Doing::NoModel, slept);
    tell.wait();
    tell.disk(Disk {
        gone: vec![pages(7, 4)],
        tables: vec![(0, 0, 8192)],
        ..quiet(1, &[])
    });
    tell.ram(snapshot(
        vec![pages(0, 1), pages(5, 2), pages(11, 6)],
        false,
        8192,
    ));
    tell.alive(2_310_000_000, 69632, 0);
    tell.does(Doing::NoModel, slept);

    // The next request wakes the server up. Now the pages of every tensor in an earlier graph are
    // listed.
    tell.wait();
    tell.loading(1);
    let woken = tell.now();
    tell.does(Doing::Loading, woken);
    tell.wait();
    tell.disk(Disk {
        read: vec![pages(7, 4)],
        tables: vec![(0, 8192, 0)],
        ..quiet(1, &[])
    });
    tell.loaded(1);
    tell.does(Doing::Waiting, tell.now());
    // No snapshot has covered the new copy yet.
    let third = tell.begin(1, 1, 1);
    tell.does(Doing::Live, tell.at);
    tell.end(third, vec![known(&[0, 3])], vec![(0, 1)]);
    let fourth = tell.begin(1, 1, 1);
    tell.disk(quiet(1, &[third]));
    tell.end(fourth, vec![known(&[2, 3])], vec![(0, 1)]);
    tell.ram(snapshot(vec![pages(0, 1), pages(5, 12)], true, 16384));
    let fifth = tell.begin(1, 1, 1);
    tell.disk(quiet(1, &[fourth]));
    tell.end(fifth, vec![known(&[0, 1])], vec![(0, 1)]);
    tell.wait();
    tell.disk(quiet(1, &[fifth]));

    // The next load is so fast that a pass begins before the end of the load is noticed.
    (0..3).for_each(|_| tell.wait());
    tell.gone(1);
    tell.wait();
    tell.loading(1);
    let sixth = tell.begin(1, 1, 1);
    let live = tell.at;
    tell.does(Doing::Live, live);
    tell.loaded(1);
    tell.does(Doing::Live, live);
    tell.end(sixth, vec![known(&[0, 1])], vec![(0, 1)]);
    tell.wait();
    tell.disk(quiet(1, &[sixth]));
    tell.ram(snapshot(vec![pages(0, 1), pages(5, 12)], true, 16384));
    (0..3).for_each(|_| tell.wait());
    tell.gone(1);
    let slept = tell.now();
    tell.wait();
    tell.disk(Disk {
        gone: vec![pages(5, 4)],
        ..quiet(1, &[])
    });
    tell.alive(2_900_000_000, 94208, 0);
    tell.does(Doing::NoModel, slept);
    Story {
        label: "sleep",
        head: Head::plain(),
        events: tell.story,
        engine: tell.engine,
        parts: vec![(1, parts)],
        after: Vec::new(),
        odd_keys: false,
    }
}

/// A RAM snapshot with these pages, the copy if `copy` is set, and this part of the embedding
/// table.
fn snapshot(pages: Vec<crate::story::Run>, copy: bool, table_bytes: u64) -> Ram {
    Ram {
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
        at: 0,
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
            stack("blk.0.ffn_up_exps.weight", [32, 32], 4, 36864),
            // Pages 13 to 16.
            tensor("output.weight", &[64, 64], 53248),
        ],
        scheduler: 1,
        later: Vec::new(),
        helps: false,
    }
}
