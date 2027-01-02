//! Tests the engine probes with this process as the engine. It calls its own functions, which have
//! the same arguments as the engine's, with tensors made by the test, so the expected events are
//! known.
//!
//! These tests need root: `./check --root`. After changing the eBPF programs, run them in a virtual
//! machine first.

#![allow(clippy::unwrap_used, reason = "panicking is fine in tests")]

mod common;

use std::{
    cell::RefCell,
    hint::black_box,
    mem::offset_of,
    sync::atomic::{AtomicI32, Ordering},
    thread,
};

use common::{attach, attach_inside};
use tt_probe::{
    EngineLayout, EntryStack, Event, EventCounts, EventKind, Probe, Programs, RowIds, TokenIds,
    with_programs,
};

/// Different from the real values, to catch hard-coded ones.
const LAYOUT: EngineLayout = EngineLayout {
    sources: 40,
    sizes: 8,
    strides: 72,
    data: 104,
    name: 128,
    tensor_distance: 192,
    operation: 112,
    none: 6,
    mul_mat_id: 7,
    nodes: 8,
    n_nodes: 4,
    n_backends: 12,
    backends: Some(16),
};
const BUFFER_BYTES: u32 = 1 << 20;
/// Numbers of two types in ggml.
const F32: u32 = 0;
const I32: u32 = 26;
/// Number of an operation that no probe looks for.
const MULTIPLY: u32 = 5;

/// A `ggml_tensor` of 128 bytes with the layout above.
#[repr(C)]
struct Tensor([u64; 16]);

impl Tensor {
    fn new(sizes: [u64; 2], stride: u64, data: u64) -> Tensor {
        let mut tokens = [0; 16];
        (tokens[1], tokens[2]) = (sizes[0], sizes[1]);
        (tokens[10], tokens[13]) = (stride, data);
        Tensor(tokens)
    }

    /// Sets the distance between the values of a row, in bytes.
    fn with_stride(mut self, stride: u64) -> Tensor {
        self.0[9] = stride;
        self
    }

    fn with_sources(mut self, sources: [&Tensor; 2]) -> Tensor {
        (self.0[5], self.0[6]) = (sources[0].address(), sources[1].address());
        self
    }

    fn with_operation(mut self, operation: u32) -> Tensor {
        self.0[14] = operation.into();
        self
    }

    fn with_type(mut self, ty: u32) -> Tensor {
        self.0[0] = ty.into();
        self
    }

    /// Makes this tensor the result of a `MUL_MAT_ID` with these expert IDs.
    fn with_experts(mut self, ids: &Tensor) -> Tensor {
        self.0[7] = ids.address();
        self.with_operation(LAYOUT.mul_mat_id)
    }

    fn address(&self) -> u64 {
        std::ptr::from_ref(self) as u64
    }
}

/// Stands in for `ggml_cgraph`.
#[repr(C)]
struct Graph {
    leafs: u32,
    nodes: u32,
    first_node: *const u64,
}

#[inline(never)]
extern "C" fn compute_on_cpu(graph: &Graph, threads: u64) -> u64 {
    black_box(u64::from(graph.nodes) + threads)
}

#[inline(never)]
extern "C" fn download(backend: u64, ids: &Tensor, to: *const i32, offset: u64, bytes: u64) -> u64 {
    black_box(backend + ids.address() + to as u64 + offset + bytes)
}

#[inline(never)]
extern "C" fn upload(backend: u64, tensor: u64, from: u64, offset: u64, bytes: u64) -> u64 {
    black_box(backend ^ tensor ^ from ^ offset ^ bytes)
}

/// Downloads the IDs of experts and uploads two of the experts, from the same stack frame.
#[inline(never)]
fn copy_experts(ids: &Tensor, to: &[i32], offset: u64, before_upload: &dyn Fn()) {
    black_box(download(1, ids, to.as_ptr(), offset, 64));
    before_upload();
    black_box(upload(1, 2, 3, 4, 5));
    black_box(upload(1, 2, 3, 6, 7));
}

#[inline(never)]
extern "C" fn flush_uploads(cache: u64, backend: u64) -> u64 {
    black_box(cache ^ backend)
}

/// Does the same if all experts are in the engine's expert cache: there is nothing to upload.
#[inline(never)]
fn copy_cached_experts(ids: &Tensor, to: &[i32]) {
    black_box(download(1, ids, to.as_ptr(), 0, 64));
    black_box(flush_uploads(2, 1));
}

/// A `ggml_tensor` with a name, and the header that the engine puts in front of the next struct.
#[repr(C)]
struct NamedTensor {
    tensor: Tensor,
    name: [u8; 32],
    next_header: [u64; 4],
}

const _: () = assert!(
    offset_of!(NamedTensor, name) == LAYOUT.name as usize
        && size_of::<NamedTensor>() == LAYOUT.tensor_distance as usize
);

impl NamedTensor {
    fn new(name: &str, tensor: Tensor) -> NamedTensor {
        let mut bytes = [0; 32];
        bytes[..name.len()].copy_from_slice(name.as_bytes());
        NamedTensor {
            tensor,
            name: bytes,
            next_header: [0; 4],
        }
    }
}

/// The content of a slot map, with more entries than an event can have.
static SLOTS: [AtomicI32; 1025] = [const { AtomicI32::new(0) }; 1025];

/// Stands in for the function that looks up experts in the expert cache. Like the engine, it changes the
/// slot map before it copies it.
#[inline(never)]
extern "C" fn look_up_slots(
    cache: u64,
    backend: u64,
    slot_map: &Tensor,
    copy: &Tensor,
    graph: u64,
) -> u64 {
    for slot in &SLOTS {
        slot.fetch_add(1, Ordering::Relaxed);
    }
    black_box(cache ^ backend ^ slot_map.address() ^ copy.address() ^ graph)
}

/// Stands in for `ggml_compute_params`. The first field is the index of the compute thread.
#[repr(C)]
struct Parameters {
    thread: i32,
    threads: i32,
}

#[inline(never)]
extern "C" fn look_up_rows(parameters: &Parameters, result: &Tensor) -> u64 {
    black_box(result.address() + u64::from(parameters.threads.unsigned_abs()))
}

#[inline(never)]
extern "C" fn reset(scheduler: u64) -> u64 {
    black_box(scheduler + 1)
}

/// Stands in for `ggml_backend_sched`, with the layout above.
#[repr(C)]
struct Scheduler {
    other_fields: [u32; 3],
    n_backends: u32,
    backends: [u64; 2],
}

impl Scheduler {
    fn new(n_backends: u32) -> Scheduler {
        Scheduler {
            other_fields: [7; 3],
            n_backends,
            backends: [0xba_c0, 0xba_c1],
        }
    }

    fn address(&self) -> u64 {
        std::ptr::from_ref(self) as u64
    }
}

#[inline(never)]
extern "C" fn synchronize(scheduler: &Scheduler) -> i32 {
    black_box(-i32::try_from(scheduler.n_backends).unwrap())
}

/// Calls the function from the same place every time.
#[inline(never)]
fn wait_for_gpu(scheduler: &Scheduler) {
    black_box(synchronize(scheduler));
}

/// The `GET_ROWS` operations of a pass, with the thread that runs them.
struct Lookups<'a>(&'a [(Parameters, &'a Tensor)]);

#[inline(never)]
extern "C" fn compute(scheduler: u64, graph: u64, look_ups: &Lookups<'_>) -> i32 {
    for (parameters, result) in look_ups.0 {
        look_up_rows(parameters, result);
    }
    black_box(scheduler + graph);
    -3
}

/// Calls the compute function from the same place in every pass, like an engine.
#[inline(never)]
fn pass(look_ups: &[(Parameters, &Tensor)]) {
    black_box(compute(5, 6, &Lookups(look_ups)));
}

/// Formats an event, including the experts of each token.
fn describe(event: &Event<'_>) -> String {
    match event.kind {
        EventKind::RowLookup(e) => {
            let ids: Vec<Vec<i32>> = e.by_token().map(Iterator::collect).collect();
            let shape = (e.ids_per_token, e.tokens, e.first_token);
            format!("call {} look-up {} {shape:?} {ids:?}", event.call, e.lookup)
        }
        EventKind::Return { status, .. } => format!("call {} return {status}", event.call),
        EventKind::Begin {
            scheduler,
            graph,
            resets,
            ..
        } => {
            format!(
                "call {} {} {graph} after {resets} resets",
                event.call, scheduler.address
            )
        }
        EventKind::Reset { scheduler } => format!("reset {}", scheduler.address),
        EventKind::Wait { scheduler, .. } => format!("wait {}", scheduler.address),
        EventKind::Expert { matrix, inputs } => format!("expert {matrix} with {inputs} inputs"),
        EventKind::SlotMap(map) => format!("slots {:?}", map.slots().collect::<Vec<_>>()),
    }
}

/// Row indices for `tokens` tokens with two experts each. The rows are four values apart, like in
/// an engine that has sorted all four experts of each token.
fn row_ids(tokens: i32) -> Vec<i32> {
    (0..tokens)
        .flat_map(|t| [t % 4, (t + 1) % 4, 80, 90])
        .collect()
}

const FIRST: Parameters = Parameters {
    thread: 0,
    threads: 2,
};
const SECOND: Parameters = Parameters {
    thread: 1,
    threads: 2,
};

#[test]
#[ignore = "needs root"]
fn root_passes_and_their_experts_are_reported() {
    let (few, many) = (row_ids(1), row_ids(300));
    let gates = Tensor::new([1, 4], 4, 0);
    let tokens = Tensor::new([64, 1000], 256, 0);
    let one = Tensor::new([2, 1], 16, few.as_ptr() as u64);
    let prompt = Tensor::new([2, 300], 16, many.as_ptr() as u64);
    let result = |from: &Tensor, ids: &Tensor| Tensor::new([1, 1], 4, 0).with_sources([from, ids]);
    let (word, one, prompt) = (
        result(&tokens, &one),
        result(&gates, &one),
        result(&gates, &prompt),
    );

    let (log, passes_back) = (RefCell::new(Vec::new()), RefCell::new(0));
    let counts = with_programs(LAYOUT, TokenIds::Ignore, BUFFER_BYTES, |programs| {
        let events = programs.events().unwrap();
        let reader = events.reader(|event| {
            if let EventKind::Begin { returns_to, .. } = event.kind {
                *passes_back.borrow_mut() = returns_to;
            }
            log.borrow_mut().push(describe(&event));
        });
        let reader = reader.unwrap();
        let mut attached = vec![
            attach(programs, Probe::RowLookup, look_up_rows as *const () as u64),
            attach(programs, Probe::Reset, reset as *const () as u64),
            attach(programs, Probe::Compute, compute as *const () as u64),
        ];
        pass(&[
            (FIRST, &word),
            (SECOND, &one),
            (FIRST, &one),
            (SECOND, &prompt),
        ]);
        reader.read().unwrap();
        // Now the return address of the compute call is known.
        attached.push(attach(programs, Probe::Return, *passes_back.borrow()));
        let resets = programs.resets().unwrap();
        assert!(resets.is_unchanged_since(0));
        black_box(reset(5));
        assert!(resets.is_unchanged_since(1) && !resets.is_unchanged_since(0));
        pass(&[(FIRST, &prompt)]);
        drop(attached);
        pass(&[(FIRST, &one)]);
        reader.read().unwrap();
        programs.counts()
    });

    let log = log.into_inner();
    let one = "call 1 look-up 2 (2, 1, 0) [[0, 1]]";
    let begin = [
        "call 1 5 6 after 0 resets",
        one,
        "reset 5",
        "call 2 5 6 after 1 resets",
    ];
    assert_eq!(log[..4], begin);
    // 300 tokens are split into two events. Together they contain all of the engine's indices.
    let pieces: Vec<&str> = log[4..6]
        .iter()
        .map(|s| s.split(") ").next().unwrap())
        .collect();
    assert_eq!(
        pieces,
        [0, 256].map(|first| format!("call 2 look-up 1 (2, 300, {first}"))
    );
    let received: Vec<&str> = log[4..6]
        .iter()
        .map(|s| s.split(") ").nth(1).unwrap())
        .collect();
    let received = received.join("").replace("]][[", "], [");
    let known: Vec<[i32; 2]> = many.chunks(4).map(|t| [t[0], t[1]]).collect();
    assert_eq!(received, format!("{known:?}"));
    assert_eq!(log[6..], ["call 2 return -3"]);
    let known = EventCounts {
        compute_calls: 2,
        lookups: 3,
        other_lookups: 1,
        ..EventCounts::default()
    };
    assert_eq!(counts.unwrap(), known);
}

/// If a GPU has chosen the experts, the graph on the CPU uses a copy of their IDs, which isn't the
/// result of an operation.
#[test]
#[ignore = "needs root"]
fn root_experts_chosen_by_a_gpu_are_reported() {
    let numbers = row_ids(300);
    let ids = |tokens, operation| {
        let ids = Tensor::new([2, tokens], 16, numbers.as_ptr() as u64);
        ids.with_operation(operation)
    };
    let (one, two, many) = (
        ids(1, LAYOUT.none),
        ids(2, LAYOUT.none),
        ids(300, LAYOUT.none),
    );
    let computed = ids(2, MULTIPLY);
    let [one, two, many, computed] =
        [&one, &two, &many, &computed].map(|ids| Tensor::new([1, 1], 4, 0).with_experts(ids));
    let other = Tensor::new([1, 1], 4, 0);

    let log = RefCell::new(Vec::new());
    let counts = with_programs(LAYOUT, TokenIds::Ignore, BUFFER_BYTES, |programs| {
        let events = programs.events().unwrap();
        let reader = events.reader(|event| log.borrow_mut().push(describe(&event)));
        let reader = reader.unwrap();
        let function = compute_on_cpu as *const () as u64;
        let attached = attach(programs, Probe::CpuGraph, function);
        let compute = |nodes: &[&Tensor], count: u32| {
            let nodes: Vec<u64> = nodes.iter().map(|node| node.address()).collect();
            let graph = Graph {
                leafs: 99,
                nodes: count,
                first_node: nodes.as_ptr(),
            };
            black_box(compute_on_cpu(black_box(&graph), 3));
        };
        // Only the first multiplication counts, because the others use the same experts.
        compute(&[&other, &other, &two, &one], 4);
        // The graph computes these IDs itself, so they aren't there yet.
        compute(&[&other, &computed, &two], 3);
        // The third node doesn't belong to the graph.
        compute(&[&other, &other, &two], 2);
        // Only 16 nodes are checked.
        let others = [&other; 16];
        compute(&[&others[..], &[&two]].concat(), 17);
        compute(&[&others[..15], &[&one]].concat(), 16);
        compute(&[], 0);
        compute(&[&many], 1);
        reader.read().unwrap();
        drop(attached);
        programs.counts()
    });

    let log = log.into_inner();
    let expected = [
        "call 0 look-up 1 (2, 2, 0) [[0, 1], [1, 2]]",
        "call 0 look-up 2 (2, 1, 0) [[0, 1]]",
    ];
    assert_eq!(log[..2], expected);
    let pieces = log[2..].iter().map(|s| s.split(") ").next().unwrap());
    let pieces: Vec<&str> = pieces.collect();
    let expected = [0, 256].map(|first| format!("call 0 look-up 3 (2, 300, {first}"));
    assert_eq!(pieces, expected);
    let expected = EventCounts {
        lookups: 3,
        ..EventCounts::default()
    };
    assert_eq!(counts.unwrap(), expected);
}

/// If a GPU computes experts that are in main memory, the engine downloads their IDs before it
/// uploads the first of them. The `ggml_tensor` of the IDs contains an address on the GPU.
#[test]
#[ignore = "needs root"]
fn root_experts_uploaded_to_a_gpu_are_reported() {
    let numbers = row_ids(300);
    let on_gpu = |used, tokens| Tensor::new([used, tokens], 16, 0x1000);
    let (two, many, logits) = (on_gpu(2, 2), on_gpu(2, 300), on_gpu(33, 2));
    // With an expert cache, the IDs are a vector. The tensor that it was made from has no gaps
    // between the tokens.
    let dense_numbers = numbers.chunks(4).flat_map(|token| &token[..2]);
    let dense_numbers: Vec<i32> = dense_numbers.copied().collect();
    let dense = |tokens| Tensor::new([2, tokens], 8, 0x1000);
    let (dense_two, dense_many) = (dense(2), dense(300));
    let vector_of = |tensor, count| {
        let vector = Tensor::new([count, 1], 4 * count, 0x1000);
        vector.with_sources([tensor, tensor])
    };
    let two_as_vector = vector_of(&dense_two, 4);
    let many_as_vector = vector_of(&dense_many, 600);
    let logits_as_vector = vector_of(&logits, 66);
    let no_nodes = Graph {
        leafs: 0,
        nodes: 0,
        first_node: std::ptr::null(),
    };
    let download_others = || {
        black_box(download(1, &two, numbers[4..].as_ptr(), 0, 64));
    };

    let received = RefCell::new(Vec::new());
    let counts = with_programs(LAYOUT, TokenIds::Ignore, BUFFER_BYTES, |programs| {
        let events = programs.events().unwrap();
        let reader = events.reader(|event| {
            if let EventKind::RowLookup(e) = event.kind {
                let ids: Vec<Vec<i32>> = e.by_token().map(Iterator::collect).collect();
                let event = (e.lookup, e.tensor, e.first_token, ids);
                received.borrow_mut().push(event);
            }
        });
        let reader = reader.unwrap();
        let functions = [
            (Probe::Compute, compute as *const ()),
            (Probe::CpuGraph, compute_on_cpu as *const ()),
            (Probe::Download, download as *const ()),
            (Probe::Upload, upload as *const ()),
            (Probe::Upload, flush_uploads as *const ()),
        ];
        let attached = functions.map(|(program, at)| attach(programs, program, at as u64));
        copy_experts(&two, &numbers, 0, &|| ());
        copy_experts(&many, &numbers, 0, &|| ());
        copy_experts(&two, &numbers, 0, &|| {
            thread::scope(|scope| scope.spawn(download_others).join().unwrap());
        });
        copy_experts(&two_as_vector, &dense_numbers, 0, &|| ());
        copy_experts(&many_as_vector, &dense_numbers, 0, &|| ());
        copy_cached_experts(&two, &numbers);
        // The last download comes from a different function, like those that the scheduler starts
        // ahead of time.
        copy_experts(&two, &numbers, 0, &download_others);
        // The CPU may overwrite the downloaded numbers in the meantime.
        copy_experts(&two, &numbers, 0, &|| {
            black_box(compute_on_cpu(black_box(&no_nodes), 3));
        });
        copy_experts(&two, &numbers, 0, &|| pass(&[]));
        // The first numbers are missing.
        copy_experts(&two, &numbers, 8, &|| ());
        // No known model uses 33 experts per token.
        copy_experts(&logits, &numbers, 0, &|| ());
        copy_experts(&logits_as_vector, &numbers, 0, &|| ());
        reader.read().unwrap();
        drop(attached);
        programs.counts()
    });

    let mut expected = Vec::new();
    let copies = [
        (&two, 2),
        (&many, 300),
        (&two, 2),
        (&two_as_vector, 2),
        (&many_as_vector, 300),
        (&two, 2),
    ];
    for (lookup, (ids, tokens)) in (1..).zip(copies) {
        // An event contains up to 256 tokens.
        for (event, numbers) in (0..).zip(dense_numbers[..2 * tokens].chunks(2 * 256)) {
            let numbers: Vec<Vec<i32>> = numbers.chunks(2).map(<[i32]>::to_vec).collect();
            expected.push((lookup, ids.address(), 256 * event, numbers));
        }
    }
    assert_eq!(received.into_inner(), expected);
    let expected = EventCounts {
        compute_calls: 1,
        lookups: 6,
        ..EventCounts::default()
    };
    assert_eq!(counts.unwrap(), expected);
}

/// An event has room for 2,048 IDs of at most 256 tokens. Events that would begin after 16,384 tokens
/// aren't sent.
#[test]
#[ignore = "needs root"]
fn root_number_of_experts_per_token_determines_the_events() {
    const TOTAL: usize = 40;
    let cases: [(usize, usize, Vec<u32>); 8] = [
        // Few tokens fit into a small event, which has room for 32 IDs.
        (32, 1, vec![0]),
        (22, 1, vec![0]),
        (22, 2, vec![0]),
        (22, 200, vec![0, 93, 186]),
        (32, 65, vec![0, 64]),
        (4, 257, vec![0, 256]),
        (22, 20_000, (0..177).map(|event| 93 * event).collect()),
        (33, 1, vec![]),
    ];
    // Each token has the IDs of all experts, sorted by their probability.
    let ids: Vec<i32> = (0..).take(20_000 * TOTAL).collect();
    let gates = Tensor::new([1, TOTAL as u64], 4, 0);
    let received = RefCell::new(Vec::new());
    let counts = with_programs(LAYOUT, TokenIds::Ignore, 1 << 22, |programs| {
        let events = programs.events().unwrap();
        let reader = events.reader(|event| {
            if let EventKind::RowLookup(e) = event.kind {
                let ids: Vec<Vec<i32>> = e.by_token().map(Iterator::collect).collect();
                received.borrow_mut().push((e.lookup, e.first_token, ids));
            }
        });
        let reader = reader.unwrap();
        let rows = attach(programs, Probe::RowLookup, look_up_rows as *const () as u64);
        for (used, tokens, _) in &cases {
            let sizes = [*used, *tokens].map(|size| size as u64);
            let ids = Tensor::new(sizes, 4 * TOTAL as u64, ids.as_ptr() as u64);
            let look_up = Tensor::new([1, sizes[0]], 4, 0).with_sources([&gates, &ids]);
            pass(&[(FIRST, &look_up)]);
        }
        reader.read().unwrap();
        drop(rows);
        programs.counts()
    });
    let received = received.into_inner();
    for (lookup, (used, tokens, first_tokens)) in (1..).zip(&cases) {
        let events: Vec<_> = received.iter().filter(|event| event.0 == lookup).collect();
        let first: Vec<u32> = events.iter().map(|event| event.1).collect();
        assert_eq!(first, *first_tokens, "{used} experts, {tokens} tokens");
        let traced = match first.is_empty() {
            true => 0,
            false => (*tokens).min(16_384_usize.next_multiple_of(93)),
        };
        let expected = (0..traced).map(|token| &ids[token * TOTAL..][..*used]);
        let read = events.iter().flat_map(|event| &event.2);
        assert!(read.eq(expected), "{used} experts, {tokens} tokens");
    }
    let known = EventCounts {
        lookups: 8,
        ..EventCounts::default()
    };
    assert_eq!(counts.unwrap(), known);
}

/// Granite Switch looks up the LoRA adapters of some tokens in a table that contains those of all
/// tokens. Other lookups of an integer per row differ in where the table and the row numbers come
/// from.
#[test]
#[ignore = "needs root"]
fn root_adapters_of_all_tokens_are_reported() {
    const INPUT: u32 = LAYOUT.none;
    let adapters: Vec<i32> = (0..300).map(|token| token / 100).collect();
    let row_numbers = [299, 7];
    let table = |(ty, operation)| {
        let table = Tensor::new([1, 300], 4, adapters.as_ptr() as u64);
        table.with_type(ty).with_operation(operation)
    };
    let rows = |operation| {
        let rows = Tensor::new([2, 1], 8, row_numbers.as_ptr() as u64);
        rows.with_operation(operation)
    };
    let cases = [
        (table((I32, MULTIPLY)), rows(INPUT), true),
        // The engine's expert cache has a table with the slot of each expert.
        (table((I32, INPUT)), rows(INPUT), false),
        // The candidates of a sampler, which are token IDs.
        (table((I32, MULTIPLY)), rows(MULTIPLY), false),
        // Router probabilities, if an option replaces the router's choice.
        (table((F32, MULTIPLY)), rows(INPUT), false),
    ];
    let received = RefCell::new(Vec::new());
    let result = with_programs(LAYOUT, TokenIds::Ignore, BUFFER_BYTES, |programs| {
        let events = programs.events().unwrap();
        let reader = events.reader(|event| {
            if let EventKind::RowLookup(e) = event.kind {
                let ids: Vec<i32> = e.by_token().flatten().collect();
                let shape = (e.ids_per_token, e.tokens, e.first_token);
                received.borrow_mut().push((e.tensor, shape, ids));
            }
        });
        let lookups = look_up_rows as *const () as u64;
        let attached = attach(programs, Probe::RowLookup, lookups);
        for (table, rows, _) in &cases {
            let look_up = Tensor::new([1, 2], 4, 0).with_sources([table, rows]);
            pass(&[(FIRST, &look_up)]);
        }
        reader.unwrap().read().unwrap();
        drop(attached);
    });
    result.unwrap();
    let mut expected = Vec::new();
    for (table, rows, has_adapters) in &cases {
        if *has_adapters {
            let parts = [(0, &adapters[..256]), (256, &adapters[256..])];
            let parts =
                parts.map(|(first, part)| (table.address(), (1, 300, first), part.to_vec()));
            expected.extend(parts);
        } else {
            expected.push((rows.address(), (2, 1, 0), row_numbers.to_vec()));
        }
    }
    assert_eq!(received.into_inner(), expected);
}

/// A sampler or a draft model can look up the most likely tokens in the logits. These have one value
/// per row, like router probabilities, but there are more tokens than experts.
#[test]
#[ignore = "needs root"]
fn root_row_numbers_of_logits_are_not_sent() {
    let tokens = [1000, 2000, 3000];
    let ids = Tensor::new([3, 1], 12, tokens.as_ptr() as u64);
    let logits = [4096, 4097].map(|rows| Tensor::new([1, rows], 4, 0));
    let sent = logits.map(|logits| {
        let sent = RefCell::new(Vec::new());
        let counts = with_programs(LAYOUT, TokenIds::Ignore, BUFFER_BYTES, |programs| {
            let events = programs.events().unwrap();
            let reader = events.reader(|event| {
                if let EventKind::RowLookup(row_ids) = event.kind {
                    sent.borrow_mut().extend(row_ids.by_token().flatten());
                }
            });
            let rows = look_up_rows as *const () as u64;
            let attached = attach(programs, Probe::RowLookup, rows);
            let look_up = Tensor::new([1, 3], 4, 0).with_sources([&logits, &ids]);
            pass(&[(FIRST, &look_up)]);
            reader.unwrap().read().unwrap();
            drop(attached);
            programs.counts()
        });
        (sent.into_inner(), counts.unwrap().other_lookups)
    });
    assert_eq!(sent, [(tokens.to_vec(), 0), (vec![], 1)]);
}

/// Token IDs are one row index per token. They are only sent with text enabled.
#[test]
#[ignore = "needs root"]
fn root_token_ids_are_only_sent_with_text_enabled() {
    let tokens: Vec<i32> = (1000..1300).collect();
    let table = Tensor::new([64, 32000], 4, 0);
    let ids = Tensor::new([300, 1], 1200, tokens.as_ptr() as u64).with_stride(4);
    let look_up = Tensor::new([64, 300], 4, 0).with_sources([&table, &ids]);
    let received = |text| {
        let received = RefCell::new(Vec::new());
        with_programs(LAYOUT, text, BUFFER_BYTES, |programs| {
            let events = programs.events().unwrap();
            let reader = events.reader(|event| {
                if let EventKind::RowLookup(row_ids) = event.kind {
                    assert_eq!((row_ids.tensor, row_ids.tokens), (ids.address(), 300));
                    received.borrow_mut().extend(row_ids.by_token().flatten());
                }
            });
            let rows = look_up_rows as *const () as u64;
            let rows = attach(programs, Probe::RowLookup, rows);
            pass(&[(SECOND, &look_up), (FIRST, &look_up)]);
            reader.unwrap().read().unwrap();
            drop(rows);
        })
        .unwrap();
        received.into_inner()
    };
    assert_eq!(received(TokenIds::Ignore), []);
    assert_eq!(received(TokenIds::Read), tokens);
}

/// Has the arguments of ik_llama.cpp's `iqk_mul_mat_moe`. The unused ones get the value 1, which
/// would be reported if the program read the wrong argument.
#[allow(
    clippy::too_many_arguments,
    reason = "the program reads the 15th argument"
)]
#[inline(never)]
extern "C" fn multiply_expert(
    _rows: i64,
    inputs: i64,
    _columns: i64,
    _inputs_per_token: i32,
    _type_a: i32,
    matrix: u64,
    _stride_a: i64,
    _type_b: i32,
    _b: u64,
    _stride_b: i64,
    _result: u64,
    _nb1: i64,
    _nb2: i64,
    _mapping: u64,
    part: i32,
    parts: i32,
) -> bool {
    black_box(matrix + inputs.unsigned_abs() + u64::from((part + parts).unsigned_abs())) != 0
}

/// The same function, starting like the one that GCC generates for a CPU with AVX: it realigns its
/// stack before the first `push` of a register.
#[allow(unsafe_code, reason = "Rust doesn't generate such code")]
mod realigned {
    pub const FIRST_PUSH: u64 = 17;

    std::arch::global_asm!(
        ".text",
        ".globl multiply_expert_realigned",
        "multiply_expert_realigned:",
        "endbr64",
        "lea r10, [rsp + 8]",
        "and rsp, -32",
        "push qword ptr [r10 - 8]",
        "push rbp",
        "pop rbp",
        "lea rsp, [r10 - 8]",
        "mov eax, 1",
        "ret",
    );

    unsafe extern "C" {
        pub safe fn multiply_expert_realigned(
            rows: i64,
            inputs: i64,
            columns: i64,
            inputs_per_token: i32,
            type_a: i32,
            matrix: u64,
            stride_a: i64,
            type_b: i32,
            b: u64,
            stride_b: i64,
            result: u64,
            nb1: i64,
            nb2: i64,
            mapping: u64,
            part: i32,
            parts: i32,
        ) -> bool;
    }
}

/// The stack pointer shows that a return belongs to a wait, because the instruction at the return
/// address can also be reached in other ways.
#[test]
#[ignore = "needs root"]
fn root_waits_are_only_reported_with_a_gpu() {
    let [cpu, gpu] = [1, 2].map(Scheduler::new);
    let (log, last) = (RefCell::new(Vec::new()), RefCell::new((0, 0)));
    let result = with_programs(LAYOUT, TokenIds::Ignore, BUFFER_BYTES, |programs| {
        let events = programs.events().unwrap();
        let reader = events.reader(|event| {
            log.borrow_mut().push(describe(&event));
            let mut last = last.borrow_mut();
            match event.kind {
                EventKind::Wait { returns_to, .. } => *last = (returns_to, event.stack),
                EventKind::Return { address, .. } => {
                    assert_eq!((address, event.stack), (last.0, last.1 + 8));
                }
                _ => {}
            }
        });
        let reader = reader.unwrap();
        let entry = attach(
            programs,
            Probe::Synchronize,
            synchronize as *const () as u64,
        );
        wait_for_gpu(&cpu);
        wait_for_gpu(&gpu);
        reader.read().unwrap();
        let end = attach(programs, Probe::Return, last.borrow().0);
        wait_for_gpu(&gpu);
        reader.read().unwrap();
        drop((entry, end));
    });
    result.unwrap();
    let wait = format!("wait {}", gpu.address());
    let expected = [wait.clone(), wait, "call 0 return -2".to_owned()];
    assert_eq!(log.into_inner(), expected);
}

#[test]
#[ignore = "needs root"]
fn root_events_contain_the_first_backend_of_the_scheduler() {
    let scheduler = Scheduler::new(2);
    let address = scheduler.address();
    const UNREADABLE: u64 = 5;
    for (backends, known) in [(LAYOUT.backends, scheduler.backends[0]), (None, 0)] {
        let log = RefCell::new(Vec::new());
        let layout = EngineLayout { backends, ..LAYOUT };
        let result = with_programs(layout, TokenIds::Ignore, BUFFER_BYTES, |programs| {
            let events = programs.events().unwrap();
            let reader = events.reader(|event| {
                log.borrow_mut().push(match event.kind {
                    EventKind::Begin { scheduler, .. } => ("begin", scheduler),
                    EventKind::Reset { scheduler } => ("reset", scheduler),
                    EventKind::Wait { scheduler, .. } => ("wait", scheduler),
                    other => panic!("{other:?}"),
                });
            });
            let reader = reader.unwrap();
            let attached = [
                (Probe::Reset, reset as *const ()),
                (Probe::Compute, compute as *const ()),
                (Probe::Synchronize, synchronize as *const ()),
            ]
            .map(|(probe, function)| attach(programs, probe, function as u64));
            black_box(reset(address));
            black_box(compute(address, 6, &Lookups(&[])));
            wait_for_gpu(&scheduler);
            black_box(reset(UNREADABLE));
            reader.read().unwrap();
            drop(attached);
        });
        result.unwrap();
        let expected = [
            ("reset", address, known),
            ("begin", address, known),
            ("wait", address, known),
            ("reset", UNREADABLE, 0),
        ]
        .map(|(event, address, first_backend)| {
            let scheduler = tt_probe::Scheduler {
                address,
                first_backend,
            };
            (event, scheduler)
        });
        assert_eq!(log.into_inner(), expected);
    }
}

/// The threads of ik_llama.cpp divide each expert into parts. Only the first part is reported.
#[test]
#[ignore = "needs root"]
fn root_each_expert_matrix_is_reported_once() {
    use realigned::{FIRST_PUSH, multiply_expert_realigned};
    let at_entry = multiply_expert as *const () as u64;
    let after_realignment = multiply_expert_realigned as *const () as u64 + FIRST_PUSH;
    let log = RefCell::new(Vec::new());
    let counts = with_programs(LAYOUT, TokenIds::Ignore, BUFFER_BYTES, |programs| {
        let events = programs.events().unwrap();
        let reader = events.reader(|event| log.borrow_mut().push(describe(&event)));
        let reader = reader.unwrap();
        let attached = [
            (at_entry, EntryStack::Rsp),
            (after_realignment, EntryStack::R10),
        ]
        .map(|(address, stack)| attach_inside(programs, Probe::ExpertMatrix, address, stack));
        for (matrix, inputs, part) in [(5000, 3, 0), (5000, 3, 1), (7000, 1, 1), (7000, 1, 0)] {
            let matrix = black_box(matrix);
            multiply_expert(1, inputs, 1, 1, 1, matrix, 1, 1, 1, 1, 1, 1, 1, 1, part, 2);
            let matrix = matrix + 1;
            multiply_expert_realigned(1, inputs, 1, 1, 1, matrix, 1, 1, 1, 1, 1, 1, 1, 1, part, 2);
        }
        reader.read().unwrap();
        drop(attached);
        programs.counts()
    });
    let expected = [
        "expert 5000 with 3 inputs",
        "expert 5001 with 3 inputs",
        "expert 7000 with 1 inputs",
        "expert 7001 with 1 inputs",
    ];
    assert_eq!(log.into_inner(), expected);
    assert_eq!(counts.unwrap().lookups, 4);
}

/// The engine changes a slot map when it looks up experts, so the event has to contain the slots from
/// before.
#[test]
#[ignore = "needs root"]
fn root_slots_before_a_lookup_in_the_expert_cache_are_reported() {
    for (slot, expert) in SLOTS.iter().zip(0..) {
        slot.store(3 * expert, Ordering::Relaxed);
    }
    let vector = |sizes| Tensor::new(sizes, 4, SLOTS.as_ptr() as u64).with_type(I32);
    let invalid = [-1; 3];
    let of_cpu = Tensor::new([1, 3], 4, invalid.as_ptr() as u64).with_type(I32);
    let (usual, cpu) = ("moe_cache.slot_map-7", "moe_cache.slot_map_cpu-7");
    // The expected number of slots, and whether the engine was started with `--moe-cache-cpu-share`.
    let maps = [
        (usual, vector([1, 3]), Some((3, false))),
        (usual, vector([1, 128]), Some((128, false))),
        (usual, vector([1, 129]), Some((129, false))),
        (usual, vector([1, 1024]), Some((1024, false))),
        (usual, vector([1, 3]).with_type(F32), None),
        (usual, vector([2, 3]), None),
        (usual, vector([1, 1025]), None),
        // The address can't be read.
        (
            usual,
            Tensor::new([1, 3], 4, 8).with_type(I32),
            Some((0, false)),
        ),
        // The layer has a second slot map, and the slots are always in the first one.
        (usual, vector([1, 3]), Some((3, true))),
        (cpu, of_cpu, Some((3, true))),
    ];
    let expected_slots = maps.each_ref().map(|(_, _, expected)| *expected);
    let maps = maps.map(|(name, tensor, _)| NamedTensor::new(name, tensor));
    let copies = maps.each_ref().map(|_| Tensor::new([1, 3], 4, 0));
    let look_up = |programs: &Programs<'_>| {
        let attached = attach(programs, Probe::SlotMap, look_up_slots as *const () as u64);
        for (map, copy) in maps.iter().zip(&copies) {
            look_up_slots(1, 2, &map.tensor, copy, 3);
        }
        drop(attached);
        programs.counts()
    };

    let received = RefCell::new(Vec::new());
    let counts = with_programs(LAYOUT, TokenIds::Ignore, BUFFER_BYTES, |programs| {
        let events = programs.events().unwrap();
        let reader = events.reader(|event| match event.kind {
            EventKind::SlotMap(map) => {
                let slots: Vec<i32> = map.slots().collect();
                received
                    .borrow_mut()
                    .push((map.copy, map.has_cpu_share, slots));
            }
            other => panic!("{other:?}"),
        });
        let reader = reader.unwrap();
        let counts = look_up(programs);
        reader.read().unwrap();
        counts
    });
    assert_eq!(counts.unwrap(), EventCounts::default());
    let mut expected = Vec::new();
    for (earlier_lookups, (slots, copy)) in (0..).zip(expected_slots.iter().zip(&copies)) {
        if let Some((experts, has_cpu_share)) = *slots {
            let slots = (0..experts).map(|expert| 3 * expert + earlier_lookups);
            expected.push((copy.address(), has_cpu_share, slots.collect()));
        }
    }
    assert_eq!(received.into_inner(), expected);

    // The large events don't fit into a buffer of one page.
    let counts = with_programs(LAYOUT, TokenIds::Ignore, 4096, |programs| look_up(programs));
    let expected = EventCounts {
        lost_lookups: 2,
        ..EventCounts::default()
    };
    assert_eq!(counts.unwrap(), expected);
}

#[test]
#[ignore = "needs root"]
fn root_events_dropped_from_a_full_buffer_are_counted() {
    let ids = row_ids(1);
    let gates = Tensor::new([1, 4], 4, 0);
    let one = Tensor::new([2, 1], 16, ids.as_ptr() as u64);
    let one = Tensor::new([1, 1], 4, 0).with_sources([&gates, &one]);
    let received = RefCell::new((0, 0, (0, 0)));
    // The smallest possible ring buffer: one page.
    let counts = with_programs(LAYOUT, TokenIds::Ignore, 4096, |programs| {
        let events = programs.events().unwrap();
        let reader = events.reader(|event| {
            let mut received = received.borrow_mut();
            match event.kind {
                EventKind::RowLookup(_) => received.0 += 1,
                _ => received.1 += 1,
            }
            received.2 = (event.lost_events, event.lost_lookups);
        });
        let reader = reader.unwrap();
        let rows = attach(programs, Probe::RowLookup, look_up_rows as *const () as u64);
        let calls = attach(programs, Probe::Compute, compute as *const () as u64);
        for _ in 0..100 {
            pass(&[(FIRST, &one)]);
        }
        reader.read().unwrap();
        // Now there is room again, and the next event contains the numbers of lost ones.
        pass(&[]);
        reader.read().unwrap();
        drop((rows, calls));
        programs.counts()
    });
    let (counts, (experts, started, lost)) = (counts.unwrap(), received.into_inner());
    assert!(counts.lost > 0 && counts.lost_lookups > 0, "{counts:?}");
    assert_eq!((counts.compute_calls, counts.lookups), (101, 100));
    let expected = (101 - started, 100 - experts);
    assert_eq!((counts.lost, counts.lost_lookups), expected);
    assert_eq!((u64::from(lost.0), u64::from(lost.1)), expected);
}

#[test]
#[ignore = "needs root"]
fn root_expert_events_leave_room_for_call_events() {
    const PASSES: u64 = 40;
    const LAYERS: u64 = 8;
    let id_lists = row_ids(1);
    let gates = Tensor::new([1, 4], 4, 0);
    let ids = Tensor::new([2, 1], 16, id_lists.as_ptr() as u64);
    let layer = Tensor::new([1, 1], 4, 0).with_sources([&gates, &ids]);
    let received = RefCell::new((0, 0));
    // The buffer is too small for the experts of all these passes, and it isn't read until the end.
    let counts = with_programs(LAYOUT, TokenIds::Ignore, 1 << 16, |programs| {
        let events = programs.events().unwrap();
        let reader = events.reader(|event| {
            let mut received = received.borrow_mut();
            match event.kind {
                EventKind::RowLookup(_) => received.0 += 1,
                _ => received.1 += 1,
            }
        });
        let reader = reader.unwrap();
        let rows = look_up_rows as *const () as u64;
        let rows = attach(programs, Probe::RowLookup, rows);
        let calls = attach(programs, Probe::Compute, compute as *const () as u64);
        let layers: Vec<_> = (0..LAYERS).map(|_| (FIRST, &layer)).collect();
        for _ in 0..PASSES {
            pass(&layers);
        }
        reader.read().unwrap();
        drop((rows, calls));
        programs.counts()
    });
    let (counts, (experts, started)) = (counts.unwrap(), received.into_inner());
    assert_eq!((started, counts.lost), (PASSES, 0));
    assert!(counts.lost_lookups > 0, "{counts:?}");
    assert_eq!(experts + counts.lost_lookups, PASSES * LAYERS);
}

#[test]
fn loading_without_root_returns_not_allowed() {
    // As root, the programs load successfully, which is fine too.
    if let Err(error) = with_programs(LAYOUT, TokenIds::Ignore, BUFFER_BYTES, |_| ()) {
        assert_eq!(error, tt_probe::Error::PermissionDenied);
    }
    assert_eq!(RowIds::MAX_EXPERTS_PER_TOKEN, 32);
}
