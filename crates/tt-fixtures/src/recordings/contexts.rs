//! Several llama.cpp contexts for one model, each with its own scheduler.

use super::{Header, RecordingBuilder, Scenario, all_parts, idle_interval, pages, reads, tensor};
use crate::Part;
use crate::event::{Access, DiskInterval, Graph, Location, Model, RamSnapshot, Read};

/// Pages 1 and 2 contain the embedding table, pages 3 to 5 the attention matrix, and pages 6 and 7
/// the output matrix.
fn model(later: Vec<(u64, u32)>) -> Model {
    Model {
        number: 1,
        found_ns: 0,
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
        scheduler_changes: later,
        is_draft: false,
    }
}

fn list(scheduler: u32, reads: Vec<Read>) -> Graph {
    Graph {
        number: scheduler,
        model: 1,
        scheduler,
        reads,
        selections: Vec::new(),
        cache_bytes: None,
    }
}

fn everything() -> Vec<Read> {
    reads(&[
        (0, Access::Rows, Location::File),
        (1, Access::Whole, Location::File),
        (2, Access::Whole, Location::File),
    ])
}

/// Adds the model and the graph of the first context. The whole file is in RAM.
fn start(recording: &mut RecordingBuilder, later: Vec<(u64, u32)>) {
    recording.model(model(later));
    recording.graph(list(1, everything()));
    recording.ram(RamSnapshot {
        model: 1,
        at: 0,
        pages: vec![pages(0, 1), pages(3, 5)],
        copies: Vec::new(),
        tables: vec![(0, 8192)],
    });
}

/// Adds a complete pass of a scheduler, and the disk traffic during that pass.
fn pass(recording: &mut RecordingBuilder, scheduler: u32, tokens: u32, file: DiskInterval) {
    let call = recording.begin(scheduler, tokens, 1);
    recording.end(call, Vec::new(), vec![(0, u64::from(tokens))]);
    recording.disk(DiskInterval {
        calls: vec![call],
        ..file
    });
}

/// Two contexts that read the same tensors take turns, as in calls 2, 3 and 4. Then the first one
/// is no longer used. With call 6, the second one has run two passes in a row.
pub(super) fn contexts() -> Scenario {
    let mut recording = RecordingBuilder::new();
    start(&mut recording, vec![(6, 2)]);
    let nothing = || idle_interval(1, &[]);
    pass(&mut recording, 1, 4, nothing());
    pass(&mut recording, 1, 1, nothing());
    recording.graph(list(2, everything()));
    // Other programs need memory.
    let drops = |page| DiskInterval {
        evicted: vec![pages(page, 1)],
        ..nothing()
    };
    let reads = |page| DiskInterval {
        read: vec![pages(page, 1)],
        ..nothing()
    };
    pass(&mut recording, 2, 3, drops(6));
    pass(&mut recording, 1, 1, reads(6));
    pass(&mut recording, 2, 1, drops(3));
    pass(&mut recording, 2, 1, reads(3));
    pass(&mut recording, 2, 1, nothing());
    Scenario {
        label: "contexts",
        header: Header::default_header(),
        parts: vec![(1, all_parts(&model(Vec::new()), &[]))],
        events: recording.events,
        engine_states: recording.engine_states,
        after: Vec::new(),
        add_unknown_keys: false,
    }
}

/// The second context doesn't read the output matrix, so its passes could be draft passes for the
/// first one. With call 67, it has run 65 passes in a row, which is too many for that.
pub(super) fn smaller() -> Scenario {
    let mut recording = RecordingBuilder::new();
    start(&mut recording, vec![(67, 2)]);
    alone(&mut recording);
    Scenario {
        label: "smaller",
        header: Header::default_header(),
        events: recording.events,
        engine_states: recording.engine_states,
        parts: vec![(1, vec![Part::WholeModel, output()])],
        after: vec![1, 2, 64, 65, 67],
        add_unknown_keys: false,
    }
}

/// The same, but then the first context is used again. It reads more of the model, so it becomes
/// the main one right away.
pub(super) fn back() -> Scenario {
    let mut recording = RecordingBuilder::new();
    start(&mut recording, vec![(67, 2), (70, 1)]);
    alone(&mut recording);
    pass(&mut recording, 1, 1, idle_interval(1, &[]));
    Scenario {
        label: "back",
        header: Header::default_header(),
        events: recording.events,
        engine_states: recording.engine_states,
        parts: vec![(1, vec![Part::WholeModel, output()])],
        after: Vec::new(),
        add_unknown_keys: false,
    }
}

/// A draft model with an encoder, which prepares the drafts after each pass of the main model. Both
/// run on the same context. But the encoder has no input tokens (calls 2 and 6), so its graph has a
/// separate scheduler number. Page 1 contains the only tensor that it reads.
pub(super) fn encoder() -> Scenario {
    let draft = Model {
        number: 2,
        name: "Encoder",
        files: vec![("encoder.gguf", 16384)],
        tensors: vec![
            tensor("fc.weight", &[32, 32], 4096),
            tensor("blk.0.attn_output.weight", &[32, 64], 8192),
        ],
        scheduler: 3,
        is_draft: true,
        ..model(Vec::new())
    };
    let mut recording = RecordingBuilder::new();
    start(&mut recording, Vec::new());
    recording.model(draft.clone());
    for (scheduler, tensor) in [(2, 0), (3, 1)] {
        let reads = reads(&[(tensor, Access::Whole, Location::File)]);
        recording.graph(Graph {
            model: 2,
            ..list(scheduler, reads)
        });
    }
    recording.ram(RamSnapshot {
        model: 2,
        at: 0,
        pages: vec![pages(2, 2)],
        copies: Vec::new(),
        tables: Vec::new(),
    });
    let mut call = |scheduler, tokens: u32, outputs, disk: DiskInterval| {
        let call = recording.begin(scheduler, tokens, outputs);
        // Only the main model has an embedding table.
        let rows = (scheduler == 1).then_some((0, u64::from(tokens)));
        recording.end(call, Vec::new(), rows.into_iter().collect());
        recording.disk(DiskInterval {
            calls: vec![call],
            ..disk
        });
    };
    let nothing = |model| idle_interval(model, &[]);
    let reads_page_1 = || DiskInterval {
        read: vec![pages(1, 1)],
        ..nothing(2)
    };
    call(1, 3, 1, nothing(1));
    call(2, 0, 0, reads_page_1());
    call(3, 3, 0, nothing(2));
    // Other programs need memory.
    let evicts_page_1 = DiskInterval {
        evicted: vec![pages(1, 1)],
        ..nothing(2)
    };
    call(3, 1, 1, evicts_page_1);
    call(1, 2, 2, nothing(1));
    call(2, 0, 0, reads_page_1());
    call(3, 2, 0, nothing(2));
    Scenario {
        label: "encoder",
        header: Header::default_header(),
        parts: vec![
            (1, all_parts(&model(Vec::new()), &[])),
            (2, all_parts(&draft, &[])),
        ],
        events: recording.events,
        engine_states: recording.engine_states,
        after: Vec::new(),
        add_unknown_keys: false,
    }
}

fn output() -> Part {
    Part::Tensor("output.weight".to_owned())
}

/// Two passes of the first context, and 67 of the second.
fn alone(recording: &mut RecordingBuilder) {
    pass(recording, 1, 4, idle_interval(1, &[]));
    pass(recording, 1, 1, idle_interval(1, &[]));
    let mut less = everything();
    less.pop();
    recording.graph(list(2, less));
    for _ in 0..67 {
        pass(recording, 2, 1, idle_interval(1, &[]));
    }
}
