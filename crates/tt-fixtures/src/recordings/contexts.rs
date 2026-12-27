//! Several contexts of the engine over one model, each with a scheduler of its own.

use super::{Head, Story, Teller, all_parts, pages, quiet, reads, tensor};
use crate::Part;
use crate::story::{Disk, Home, How, List, Model, Ram, Read};

/// Pages 1 and 2 hold the table, pages 3 to 5 the attention, pages 6 and 7 the output.
fn model(later: Vec<(u64, u32)>) -> Model {
    Model {
        number: 1,
        at: 0,
        name: "Contexts",
        architecture: "llama",
        experts_used: Vec::new(),
        value_experts_used: Vec::new(),
        read_ahead_bytes: None,
        files: vec![("contexts.gguf", 32768)],
        tensors: vec![
            // A row has 128 bytes.
            tensor("token_embd.weight", &[32, 64], 4096),
            tensor("blk.0.attn_output.weight", &[32, 96], 12288),
            tensor("output.weight", &[32, 64], 24576),
        ],
        scheduler: 1,
        later,
        helps: false,
    }
}

fn list(scheduler: u32, reads: Vec<Read>) -> List {
    List {
        number: scheduler,
        model: 1,
        scheduler,
        reads,
        sets: Vec::new(),
        cache_bytes: None,
    }
}

fn everything() -> Vec<Read> {
    reads(&[
        (0, How::Rows, Home::File),
        (1, How::Whole, Home::File),
        (2, How::Whole, Home::File),
    ])
}

/// All of the file is in RAM.
fn start(tell: &mut Teller, later: Vec<(u64, u32)>) {
    tell.model(model(later));
    tell.list(list(1, everything()));
    tell.ram(Ram {
        model: 1,
        at: 0,
        pages: vec![pages(0, 1), pages(3, 5)],
        copies: Vec::new(),
        tables: vec![(0, 8192)],
    });
}

/// A whole pass of a scheduler, with what happened to the file meanwhile.
fn pass(tell: &mut Teller, scheduler: u32, tokens: u32, file: Disk) {
    let call = tell.begin(scheduler, tokens, 1);
    tell.end(call, Vec::new(), vec![(0, u64::from(tokens))]);
    tell.disk(Disk {
        calls: vec![call],
        ..file
    });
}

/// Two contexts that read the same work in turns, as calls 2, 3 and 4 do. Then the first one is not
/// used any more: with call 6 the second one has two passes in a row.
pub(super) fn contexts() -> Story {
    let mut tell = Teller::new();
    start(&mut tell, vec![(6, 2)]);
    let nothing = || quiet(1, &[]);
    pass(&mut tell, 1, 4, nothing());
    pass(&mut tell, 1, 1, nothing());
    tell.list(list(2, everything()));
    // Another program needs memory.
    let drops = |page| Disk {
        gone: vec![pages(page, 1)],
        ..nothing()
    };
    let reads = |page| Disk {
        read: vec![pages(page, 1)],
        ..nothing()
    };
    pass(&mut tell, 2, 3, drops(6));
    pass(&mut tell, 1, 1, reads(6));
    pass(&mut tell, 2, 1, drops(3));
    pass(&mut tell, 2, 1, reads(3));
    pass(&mut tell, 2, 1, nothing());
    Story {
        label: "contexts",
        head: Head::plain(),
        parts: vec![(1, all_parts(&model(Vec::new()), &[]))],
        events: tell.story,
        engine: tell.engine,
        after: Vec::new(),
        odd_keys: false,
    }
}

/// A second context leaves the output out, so it could be one that helps the first. With call 67 it
/// has 65 passes in a row, and no helper has so many.
pub(super) fn smaller() -> Story {
    let mut tell = Teller::new();
    start(&mut tell, vec![(67, 2)]);
    alone(&mut tell);
    Story {
        label: "smaller",
        head: Head::plain(),
        events: tell.story,
        engine: tell.engine,
        parts: vec![(1, vec![Part::Everything, output()])],
        after: vec![1, 2, 64, 65, 67],
        odd_keys: false,
    }
}

/// The same, and then the first context comes back. It reads more, so its passes count at once.
pub(super) fn back() -> Story {
    let mut tell = Teller::new();
    start(&mut tell, vec![(67, 2), (70, 1)]);
    alone(&mut tell);
    pass(&mut tell, 1, 1, quiet(1, &[]));
    Story {
        label: "back",
        head: Head::plain(),
        events: tell.story,
        engine: tell.engine,
        parts: vec![(1, vec![Part::Everything, output()])],
        after: Vec::new(),
        odd_keys: false,
    }
}

fn output() -> Part {
    Part::Tensor("output.weight".to_owned())
}

/// Two passes of the first context, and 67 of the second.
fn alone(tell: &mut Teller) {
    pass(tell, 1, 4, quiet(1, &[]));
    pass(tell, 1, 1, quiet(1, &[]));
    let mut less = everything();
    less.pop();
    tell.list(list(2, less));
    for _ in 0..67 {
        pass(tell, 2, 1, quiet(1, &[]));
    }
}
