//! Traces an engine that does strange things with its memory. The input is a list of steps, which
//! change the tensors, buffers and graphs in the memory or call a traced function.

use std::{
    array,
    cell::{Cell, RefCell},
    mem,
    path::Path,
    sync::{Once, atomic::AtomicBool, mpsc},
};

use tt_model::PageSize;
use tt_probe::{Event, EventKind, FileEvents, PageInterval, PageWord, RowIds, Scheduler, SlotMap};
use tt_session::{
    Access, Observation, Reason, Session, Source, SourceState, Start,
    recording::{from_line, to_line},
};

use super::{EngineMemory, as_u64, this_process};
use crate::{
    calls::{Calls, GraphSource, Message},
    expert_probe::ExpertStatus,
    files::{Files, ModelOnDisk},
    ggml::{IK_LLAMA_CPP, LLAMA_CPP, Layout, Operations, TYPE_I32, USAGE_WEIGHTS, tensor},
    graph::{Graph, GraphReader, Selection, WeightChanges, WeightId},
    memory::{Address, Mappings},
    page_cache::QueriedPages,
    query::{RamQuery, RamResult},
    ram::RamTracker,
    raw_struct::Weight,
    reporter::{PageTracer, Reporter},
    search::{MAX_SCAN_BYTES, SearchResult, Searcher},
    system::map_anonymous,
};

/// Maximum number of events for one input.
const MAX_EVENTS: u64 = 64;
/// Number of events in each interval of page events.
const INTERVAL_EVENTS: u64 = 4;
/// Time between two events. With 64 of them, all timeouts of the reporter can expire.
const EVENT_NS: u64 = 250_000_000;

/// The names and sizes of the tensors in the engine's model file. Their type is F32. The first graph
/// reads all of them.
pub const MODEL: [(&str, [u64; 4]); 4] = [
    ("token_embd.weight", [8, 100, 1, 1]),
    ("blk.0.ffn_gate_exps.weight", [8, 4, 16, 1]),
    ("blk.0.ffn_up_exps.weight", [8, 4, 16, 1]),
    ("output.weight", [8, 100, 1, 1]),
];

/// The engine's memory consists of these parts. The structs of the graphs are far away from those of
/// the model, as in a real engine.
const MEMORY_BYTES: usize = 0x3_0000;
const CODE: usize = 0;
const PRIVATE_STRUCT: usize = 0x800;
const HEAP: usize = 0x1000;
const BUFFERS: usize = HEAP;
const MODEL_TENSORS: usize = 0x2000;
const GRAPH_TENSORS: usize = 0x2_0000;
const GRAPHS: usize = 0x2_8000;

const BUFFER_DISTANCE: usize = 64;
/// The largest size of a tensor struct, and the `ggml_object` in front of it.
const TENSOR_DISTANCE: usize = 384 + 32;
const GRAPH_DISTANCE: usize = 0x1000;
const BUFFER_COUNT: usize = 8;
/// The only buffer with tensors of the expert cache.
const EXPERT_CACHE_BUFFER: usize = 6;
/// The only buffer with the matrices of LoRA adapters.
const ADAPTER_BUFFER: usize = 7;
/// The first tensors belong to the model, and the others to the graphs.
const MODEL_TENSOR_COUNT: usize = 24;
const TENSOR_COUNT: usize = 48;
const GRAPH_COUNT: usize = 3;
const SOURCE_COUNT: usize = 6;

/// The data of most tensors.
const DATA: u64 = 0x1000;
/// The data of the others, which is in the same buffers. Only these addresses are mapped, as anonymous
/// memory, so the engine seems to have copied these tensors.
const OTHER_DATA: u64 = DATA + COPIED_BYTES as u64;
const COPIED_BYTES: usize = 1 << 16;
/// The size of an expert in the engine's model file.
const EXPERT_BYTES: u64 = 4 * 8 * 4;

/// The first two belong to the same context.
const SCHEDULERS: [Scheduler; 3] = [
    Scheduler {
        address: 0x10,
        first_backend: 0x60,
    },
    Scheduler {
        address: 0x11,
        first_backend: 0x60,
    },
    Scheduler {
        address: 0x12,
        first_backend: 0x61,
    },
];
/// Compute calls return to this address.
const AFTER_COMPUTE: u64 = 0x40;
/// Calls that wait for the GPU return to this address.
const AFTER_WAIT: u64 = 0x50;
/// The stack pointer at the start of all traced functions.
const STACK: u64 = 0x1000;

/// Offsets in a buffer struct. They differ between versions of the engine.
const BUFFER_CONTEXT: usize = 24;
const BUFFER_SIZE: usize = 32;
const BUFFER_USAGE: usize = 40;

/// Machine code of `get_base` for a CPU, CUDA and Vulkan.
const GET_BASE: [&[u8]; 3] = [
    &[0x48, 0x8b, 0x47, 0x18, 0x48, 0x8d, 0x50, 0x1f, 0xc3],
    &[0x48, 0x8b, 0x47, 0x18, 0x48, 0x8b, 0x40, 0x08, 0xc3],
    &[0xb8, 0, 0x10, 0, 0, 0xc3],
];

const NONE: u32 = 0;
const GET_ROWS: u32 = 1;
const MUL_MAT_ID: u32 = 2;
const VIEW: u32 = 4;
const MUL_MAT: u32 = 5;
const OPERATIONS: Operations = Operations {
    count: 12,
    none: NONE,
    get_rows: GET_ROWS,
    mul_mat_id: MUL_MAT_ID,
    add_id: Some(3),
    moe_up_gate: Some(6),
    views: [VIEW, 7, VIEW, VIEW],
    same_values: [7, 8],
    copy: 10,
    scale: 11,
};

const NAMES: [&[u8]; 36] = [
    b"",
    b"token_embd.weight",
    b"blk.0.ffn_gate_exps.weight",
    b"blk.0.ffn_up_exps.weight",
    b"blk.1.ffn_gate_exps.weight",
    b"blk.1.ffn_up_exps.weight",
    b"blk.1.ffn_up_chexps.weight",
    b"blk.0.ffn_up_exps.bias",
    b"blk.0.ffn_down.lora_a",
    b"blk.0.ffn_down.lora_b",
    b"output.weight",
    b"cache_k_l0",
    b"cache_r_l1 (view)",
    b"inp_tokens",
    b"inp_embd",
    b"out_ids",
    b"inp_out_ids",
    b"ffn_moe_topk-0",
    b"ffn_moe_topk-1",
    b"result_norm",
    b"result_embd",
    b"result_embd_pooled",
    b"result_output",
    b"CUDA0#blk.0.ffn_gate_exps.weight#0",
    b"CUDA0#blk.1.ffn_up_exps.weight#1",
    b"CUDA0#token_embd.weight#0",
    b"CPU#ffn_moe_topk-0#0",
    b"CPU#inp_tokens#0",
    b"CPU#a name that was cut off",
    b"#",
    b"moe_cache.blk.0.ffn_up_exps.weight",
    b"moe_cache.1.blk.0.ffn_up_exps.weight",
    b"moe_cache.slot_map",
    b"ffn_moe_slots-1",
    b"ffn_moe_slots-x",
    b"\xff\xfe.\x1b[2J.\xf0",
];

/// The rest of the fuzzer's input. After its end, all numbers are 0.
#[derive(Default)]
struct Input<'a>(&'a [u8]);

impl Input<'_> {
    fn byte(&mut self) -> u8 {
        let Some((first, rest)) = self.0.split_first() else {
            return 0;
        };
        self.0 = rest;
        *first
    }

    fn below(&mut self, max: usize) -> usize {
        usize::from(self.byte()) % max
    }

    fn pick<T: Copy>(&mut self, values: &[T]) -> T {
        values[self.below(values.len())]
    }
}

/// The fields of a tensor struct.
#[derive(Clone, Copy)]
struct Tensor {
    name: &'static [u8],
    ty: u32,
    operation: u32,
    scale: f32,
    flags: u32,
    sizes: [u64; 4],
    /// The number of its buffer.
    buffer: Option<usize>,
    data: u64,
    /// The numbers of other tensors.
    view_of: Option<usize>,
    sources: [Option<usize>; SOURCE_COUNT],
}

impl Default for Tensor {
    fn default() -> Tensor {
        Tensor {
            name: b"",
            ty: 0,
            operation: NONE,
            scale: 0.5,
            flags: 16,
            sizes: [1; 4],
            buffer: None,
            data: DATA,
            view_of: None,
            sources: [None; SOURCE_COUNT],
        }
    }
}

impl Tensor {
    fn from_input(input: &mut Input<'_>) -> Tensor {
        const SIZES: [u64; 12] = [1, 2, 3, 4, 8, 16, 32, 64, 0, 1 << 20, 1 << 33, u64::MAX];
        let usual = Tensor::default();
        let name = input.pick(&NAMES);
        let operation = input.pick(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 5, 12, u32::MAX]);
        // Each bit says whether a field has an unusual value.
        let unusual = input.byte();
        let is_unusual = |bit: u32| unusual >> bit & 1 == 1;
        let sizes = array::from_fn(|i| match is_unusual(i as u32) {
            true => input.pick(&SIZES),
            false => 1,
        });
        // A buffer contains either weights or other tensors. Usually its usage flag shows which ones,
        // but not in these two cases.
        // ENGINE(llama.cpp b13710): src/llama-adapter.cpp llama_adapter_lora_init_impl,
        // src/llama-moe-cache.cpp llama_moe_cache::impl::impl, init_dev
        let is_adapter = operation == NONE && name.starts_with(b"blk.0.ffn_down.lora_");
        let buffer = match input.below(BUFFER_COUNT + 1).checked_sub(1) {
            _ if is_adapter => Some(ADAPTER_BUFFER),
            _ if name.starts_with(b"moe_cache.") => Some(EXPERT_CACHE_BUFFER),
            other => other.filter(|buffer| *buffer < EXPERT_CACHE_BUFFER),
        };
        let mut source = || input.below(TENSOR_COUNT + 16);
        Tensor {
            name,
            operation,
            sizes,
            buffer,
            ty: if is_unusual(4) { TYPE_I32 } else { usual.ty },
            scale: if is_unusual(4) {
                1.0 / 3.0
            } else {
                usual.scale
            },
            flags: if is_unusual(5) { 0 } else { usual.flags },
            data: if is_unusual(6) { OTHER_DATA } else { DATA },
            view_of: is_unusual(7).then(|| source() % TENSOR_COUNT),
            sources: match operation {
                NONE => usual.sources,
                _ => array::from_fn(|_| Some(source()).filter(|tensor| *tensor < TENSOR_COUNT)),
            },
        }
    }
}

/// An engine whose memory the fuzzer changes.
struct Engine {
    memory: EngineMemory,
    layout: Layout,
    /// What was written to the structs.
    tensors: [Tensor; TENSOR_COUNT],
    /// The tensor that each graph computes.
    results: [Option<usize>; GRAPH_COUNT],
    /// Whether this is still the memory of an engine that works correctly.
    is_valid: bool,
}

impl Engine {
    /// Returns an engine with a model and a graph that uses it. Otherwise it would take the fuzzer
    /// long to find a graph that can be read.
    fn new(input: &mut Input<'_>) -> Engine {
        let variant = match input.below(2 * IK_LLAMA_CPP.len()) {
            old if old < IK_LLAMA_CPP.len() => &IK_LLAMA_CPP[old],
            _ => &LLAMA_CPP,
        };
        let layout = Layout {
            variant,
            tensor_bytes: *variant.tensor_bytes.start(),
            buffer_usage: BUFFER_USAGE,
            buffer_size: BUFFER_SIZE,
            buffer_context: BUFFER_CONTEXT,
            n_backends: None,
            backends: None,
            operations: OPERATIONS,
            version: None,
        };
        let mut engine = Engine {
            memory: EngineMemory::new(vec![0; MEMORY_BYTES]),
            layout,
            tensors: [Tensor::default(); TENSOR_COUNT],
            results: [None; GRAPH_COUNT],
            is_valid: true,
        };
        for (i, code) in GET_BASE.iter().enumerate() {
            engine.memory.write(CODE + 64 * i, code);
        }
        // The second field of CUDA's private struct is the address of the buffer.
        engine.memory.write(PRIVATE_STRUCT + 8, &DATA.to_le_bytes());
        for buffer in 0..BUFFER_COUNT {
            engine.write_buffer(buffer, &mut Input::default());
        }
        engine.add_graph();
        engine
    }

    fn add_graph(&mut self) {
        const TABLE: usize = 0;
        const GATE: usize = 1;
        const UP: usize = 2;
        const OUTPUT: usize = 3;
        const CACHE: usize = 4;
        const FIRST: usize = MODEL_TENSOR_COUNT;
        for (number, (name, sizes)) in MODEL.into_iter().enumerate() {
            let has_experts = [GATE, UP].contains(&number);
            let new = Tensor {
                name: name.as_bytes(),
                sizes,
                buffer: Some(number / 2),
                data: if has_experts { DATA } else { OTHER_DATA },
                ..Tensor::default()
            };
            self.write_tensor(number, new);
        }
        let others: [(usize, &[u8], [u64; 4], usize); 4] = [
            (CACHE, b"cache_k_l0", [64, 1, 1, 1], 4),
            (FIRST, b"inp_tokens", [5, 1, 1, 1], 5),
            (FIRST + 1, b"out_ids", [2, 1, 1, 1], 5),
            (FIRST + 2, b"ffn_moe_topk-0", [3, 5, 1, 1], 5),
        ];
        for (number, name, sizes, buffer) in others {
            let new = Tensor {
                name,
                sizes,
                buffer: Some(buffer),
                ..Tensor::default()
            };
            self.write_tensor(number, new);
        }
        let view = Tensor {
            name: b"cache_k_l0 (view)",
            operation: VIEW,
            view_of: Some(CACHE),
            ..self.tensors[CACHE]
        };
        self.write_tensor(FIRST + 3, view);
        let operations = [
            (GET_ROWS, [TABLE, FIRST, FIRST]),
            (MUL_MAT, [FIRST + 3, FIRST + 4, FIRST + 4]),
            (MUL_MAT_ID, [GATE, FIRST + 5, FIRST + 2]),
            (MUL_MAT_ID, [UP, FIRST + 6, FIRST + 2]),
            (GET_ROWS, [FIRST + 7, FIRST + 1, FIRST + 1]),
            (MUL_MAT, [OUTPUT, FIRST + 8, FIRST + 8]),
        ];
        for (number, (operation, sources)) in (FIRST + 4..).zip(operations) {
            let new = Tensor {
                name: if number == FIRST + 9 {
                    b"result_output"
                } else {
                    b"node"
                },
                operation,
                sizes: [8, 5, 1, 1],
                buffer: Some(5),
                sources: array::from_fn(|i| sources.get(i).copied()),
                ..Tensor::default()
            };
            self.write_tensor(number, new);
        }
        self.write_graph(0, FIRST + 9);
    }

    fn tensor_address(&self, tensor: usize) -> Address {
        self.memory.address(Engine::tensor_at(tensor))
    }

    fn tensor_at(tensor: usize) -> usize {
        match tensor.checked_sub(MODEL_TENSOR_COUNT) {
            None => MODEL_TENSORS + TENSOR_DISTANCE * tensor,
            Some(tensor) => GRAPH_TENSORS + TENSOR_DISTANCE * tensor,
        }
    }

    fn graph_address(&self, graph: usize) -> Address {
        self.memory.address(GRAPHS + GRAPH_DISTANCE * graph)
    }

    /// Writes a buffer. Usually the first half of the buffers contains weights.
    fn write_buffer(&self, buffer: usize, input: &mut Input<'_>) {
        let usual = match buffer < BUFFER_COUNT / 2 {
            true => USAGE_WEIGHTS,
            false => 0,
        };
        let usage = input.pick(&[usual, usual, USAGE_WEIGHTS, 0, 2, u32::MAX]);
        let size = input.pick(&[1 << 17, 1 << 17, 1 << 18, 64, 0, u64::MAX]);
        let kind = input.pick(&[0, 0, 0, 1, 2, 3]);
        let private = self.memory.address(PRIVATE_STRUCT).0;
        let context = input.pick(&[[DATA, private, private, 0][kind], DATA, 0, u64::MAX]);
        let code = |kind: usize| self.memory.address(CODE + 64 * kind).0;
        let get_base = if kind < GET_BASE.len() { code(kind) } else { 0 };
        let [free_buffer_at, get_base_at] = self.layout.variant.buffer_functions;
        let at = BUFFERS + BUFFER_DISTANCE * buffer;
        for (field, value) in [
            (free_buffer_at, code(0)),
            (get_base_at, get_base),
            (BUFFER_CONTEXT, context),
            (BUFFER_SIZE, size),
            (BUFFER_USAGE, usage.into()),
        ] {
            self.memory.write(at + field, &value.to_le_bytes());
        }
    }

    fn write_tensor(&mut self, number: usize, mut new: Tensor) {
        if new.view_of.is_some() {
            // ENGINE(llama.cpp b13710): ggml/src/ggml.c ggml_view_impl
            new.sources[0] = new.view_of;
        }
        let variant = self.layout.variant;
        let mut bytes = vec![0; self.layout.tensor_bytes];
        let mut set = |at: usize, value: &[u8]| bytes[at..][..value.len()].copy_from_slice(value);
        set(tensor::TYPE, &new.ty.to_le_bytes());
        set(tensor::OPERATION, &new.operation.to_le_bytes());
        set(tensor::PARAMETERS, &new.scale.to_le_bytes());
        set(tensor::FLAGS, &new.flags.to_le_bytes());
        let mut stride = 4_u64;
        for (i, size) in new.sizes.into_iter().enumerate() {
            set(tensor::SIZES + 8 * i, &size.to_le_bytes());
            set(tensor::STRIDES + 8 * i, &stride.to_le_bytes());
            stride = stride.saturating_mul(size);
        }
        let buffer = |number: usize| self.memory.address(BUFFERS + BUFFER_DISTANCE * number).0;
        set(tensor::BUFFER, &new.buffer.map_or(0, buffer).to_le_bytes());
        set(variant.data, &new.data.to_le_bytes());
        set(variant.name_at, new.name);
        let address = |tensor: Option<usize>| tensor.map_or(0, |one| self.tensor_address(one).0);
        set(variant.view_of, &address(new.view_of).to_le_bytes());
        for (i, source) in new.sources.into_iter().enumerate() {
            set(variant.sources + 8 * i, &address(source).to_le_bytes());
        }
        self.memory.write(Engine::tensor_at(number), &bytes);
        self.tensors[number] = new;
    }

    /// Writes the graph that computes this tensor.
    fn write_graph(&mut self, graph: usize, result: usize) {
        self.results[graph] = Some(result);
        let (mut nodes, mut leafs) = (Vec::new(), Vec::new());
        self.visit_parents(result, &mut nodes, &mut leafs);
        let (variant, at) = (self.layout.variant, GRAPHS + GRAPH_DISTANCE * graph);
        self.memory
            .write(at + variant.graph_size, &64_u32.to_le_bytes());
        for (tensors, count_at, address_at, list_at) in [
            (nodes, variant.n_nodes, variant.nodes, at + 0x400),
            (leafs, variant.n_leafs, variant.leafs, at + 0x800),
        ] {
            let count = u32::try_from(tensors.len()).unwrap();
            self.memory.write(at + count_at, &count.to_le_bytes());
            let list = self.memory.address(list_at).0;
            self.memory.write(at + address_at, &list.to_le_bytes());
            for (i, tensor) in tensors.into_iter().enumerate() {
                let address = self.tensor_address(tensor).0;
                self.memory.write(list_at + 8 * i, &address.to_le_bytes());
            }
        }
    }

    /// Adds a tensor and everything that it is computed from to a graph, in the order of ggml.
    /// ENGINE(llama.cpp b13710): ggml/src/ggml.c ggml_visit_parents_graph
    fn visit_parents(&self, tensor: usize, nodes: &mut Vec<usize>, leafs: &mut Vec<usize>) {
        fn visit(
            engine: &Engine,
            tensor: usize,
            visited: &mut Vec<usize>,
            all: [&mut Vec<usize>; 2],
        ) {
            if visited.contains(&tensor) {
                return;
            }
            visited.push(tensor);
            let [nodes, leafs] = all;
            for source in engine.tensors[tensor].sources.into_iter().flatten() {
                visit(engine, source, visited, [nodes, leafs]);
            }
            match engine.tensors[tensor].operation {
                NONE => leafs.push(tensor),
                _ => nodes.push(tensor),
            }
        }
        visit(self, tensor, &mut Vec::new(), [nodes, leafs]);
    }

    /// Changes the memory as the input says.
    fn change(&mut self, input: &mut Input<'_>) {
        match input.below(8) {
            0..=3 => {
                let number = input.below(TENSOR_COUNT);
                self.write_tensor(number, Tensor::from_input(input));
                // A graph has separate lists for tensors with and without an operation.
                for (graph, result) in self.results.into_iter().enumerate() {
                    if let Some(result) = result {
                        self.write_graph(graph, result);
                    }
                }
            }
            4 => {
                let buffer = input.below(BUFFER_COUNT);
                self.write_buffer(buffer, input);
            }
            5 | 6 => {
                let graph = input.below(GRAPH_COUNT);
                self.write_graph(graph, input.below(TENSOR_COUNT));
            }
            _ => {
                let at = input.below(MEMORY_BYTES >> 11) << 11 | usize::from(input.byte()) << 3;
                let value: u64 = match input.below(4) {
                    0 => input.byte().into(),
                    1 => u64::MAX,
                    2 => self.memory.address(input.below(64) << 12).0,
                    _ => u64::from_le_bytes(array::from_fn(|_| input.byte())),
                };
                self.memory.write(at, &value.to_le_bytes());
                self.is_valid = false;
            }
        }
    }

    /// Returns an event that the probes can send. `ids` is the memory for the row numbers of a
    /// `GET_ROWS` or for the slots of the expert cache.
    fn event<'a>(
        &self,
        number: u64,
        input: &mut Input<'_>,
        ids: &'a mut Vec<[u8; 4]>,
    ) -> Event<'a> {
        let scheduler = input.pick(&SCHEDULERS);
        let interval = number / INTERVAL_EVENTS;
        let mut stack = STACK;
        let kind = match input.below(11) {
            0..=2 => EventKind::Begin {
                scheduler,
                graph: self.graph_address(input.below(GRAPH_COUNT)).0,
                returns_to: AFTER_COMPUTE,
                resets: 0,
                interval,
                ended_interval: number.is_multiple_of(INTERVAL_EVENTS),
            },
            3 | 4 => {
                // The `ret` instruction has removed the return address.
                stack += 8;
                EventKind::Return {
                    address: input.pick(&[AFTER_COMPUTE, AFTER_WAIT]),
                    status: input.pick(&[0, 0, 1]),
                    interval,
                }
            }
            5 | 6 => EventKind::RowLookup(self.lookup(input, ids)),
            7 => EventKind::Expert {
                matrix: DATA + EXPERT_BYTES * as_u64(input.below(20)),
                inputs: input.pick(&[1, 5, u32::MAX]),
            },
            8 => EventKind::Wait {
                scheduler,
                returns_to: AFTER_WAIT,
            },
            9 => EventKind::Reset { scheduler },
            _ => EventKind::SlotMap(self.slot_map(input, ids)),
        };
        let thread = input.pick(&[1, 2]);
        // Both counters only grow.
        let counter = u32::try_from(number).unwrap();
        let (lost_events, lost_lookups) = match input.byte() {
            255 => (counter, 0),
            254 => (0, counter),
            _ => (0, 0),
        };
        Event {
            at_ns: number * EVENT_NS,
            thread,
            call: number,
            stack,
            lost_events,
            lost_lookups,
            kind,
        }
    }

    /// Returns the slots of some experts in the expert cache. After the end of the input, none of them is
    /// in the cache.
    fn slot_map<'a>(&self, input: &mut Input<'_>, slots: &'a mut Vec<[u8; 4]>) -> SlotMap<'a> {
        let copy = MODEL_TENSOR_COUNT + input.below(TENSOR_COUNT - MODEL_TENSOR_COUNT);
        let has_cpu_share = input.below(4) == 3;
        let experts = input.pick(&[16, 16, 4, 0]);
        let slot = |_| input.pick(&[i32::MAX, 0, 1, 2, 3, 4, 5, 6, 7, 15, 16, -1]);
        slots.extend((0..experts).map(slot).map(i32::to_le_bytes));
        SlotMap::new(self.tensor_address(copy).0, has_cpu_share, slots)
    }

    /// Returns some of the rows that a `GET_ROWS` reads. Like the eBPF program, this gets their
    /// number from the struct of the tensor that contains them.
    fn lookup<'a>(&self, input: &mut Input<'_>, ids: &'a mut Vec<[u8; 4]>) -> RowIds<'a> {
        const GRAPH_TENSOR_COUNT: usize = TENSOR_COUNT - MODEL_TENSOR_COUNT;
        // For a 0, this is the tensor with the experts in the first graph.
        let tensor = (input.below(GRAPH_TENSOR_COUNT) + 2) % GRAPH_TENSOR_COUNT;
        let tensor = MODEL_TENSOR_COUNT + tensor;
        let lower_half = |size: u64| u32::try_from(size & u64::from(u32::MAX)).unwrap();
        let sizes = self.tensors[tensor].sizes.map(lower_half);
        // Token IDs are a vector.
        let (ids_per_token, tokens) = match input.below(4) {
            3 => (1, sizes[0]),
            _ => (sizes[0], sizes[1]),
        };
        let tokens_read = match ids_per_token {
            0..=RowIds::MAX_EXPERTS_PER_TOKEN => tokens.min(16),
            _ => 0,
        };
        let id = |_| input.pick(&[0, 1, 2, 3, 4, 5, 6, 7, 14, 15, 16, -1, i32::MAX]);
        ids.extend(
            (0..ids_per_token * tokens_read)
                .map(id)
                .map(i32::to_le_bytes),
        );
        let first_token = input.pick(&[0, 0, tokens_read]);
        let (number, address) = (input.pick(&[1, 1, 2]), self.tensor_address(tensor).0);
        let shape = (ids_per_token, tokens, first_token);
        RowIds::new((number, address), shape, ids)
    }
}

/// Reads the graphs for the compute calls. What a reader remembers from earlier graphs must not make a
/// difference, so a second reader without a memory has to give the same results.
struct Graphs<'a, 'i> {
    state: &'a RefCell<(Engine, Input<'i>)>,
    reader: &'a mut GraphReader,
    fresh: &'a mut GraphReader,
    weights: Vec<Weight>,
}

impl GraphSource for Graphs<'_, '_> {
    fn read(&mut self, at: Address, _resets: u32) -> (Option<Graph>, WeightChanges) {
        // The engine can go on while the reader works. `change_at` is the number of the check before
        // which it does, if there are that many. The reader only learns of new graphs.
        let (change_at, is_reset) = {
            let (_, input) = &mut *self.state.borrow_mut();
            (input.byte(), input.below(2) == 0)
        };
        let (checks, has_changed) = (Cell::new(0), Cell::new(false));
        let whole = || {
            checks.set(checks.get() + 1);
            if checks.get() == change_at {
                let (engine, input) = &mut *self.state.borrow_mut();
                engine.change(input);
                has_changed.set(true);
            }
            !has_changed.get() || !is_reset
        };
        let (graph, changes) = self.reader.read(at, whole);
        if !changes.removed.is_empty() {
            let is_known = |id: &WeightId| id.0 < self.weights.len();
            assert!(changes.removed.iter().all(is_known));
            self.weights.clear();
        }
        self.weights.extend(changes.added.iter().cloned());
        let engine = &self.state.borrow().0;
        if engine.is_valid && !has_changed.get() {
            self.fresh.reset(engine.layout.clone());
            let (expected, changes) = self.fresh.read(at, || true);
            let expected = expected.map(|graph| resolved(graph, &changes.added));
            let graph = graph.clone().map(|graph| resolved(graph, &self.weights));
            assert_eq!(graph, expected);
        }
        (graph.ok(), changes)
    }
}

thread_local! {
    /// The readers are used for all inputs, because creating one takes milliseconds.
    static READERS: RefCell<Option<[GraphReader; 2]>> = const { RefCell::new(None) };
}

/// Stands in for the probes of the page cache.
struct PageSource;

impl PageTracer for PageSource {
    fn add(&self, _models: &mut [ModelOnDisk]) -> Result<u64, Reason> {
        Ok(0)
    }

    fn remove(&self, _model: &ModelOnDisk) {}
}

/// Returns one bit for each page of the model file, which has three.
fn pages(input: &mut Input<'_>) -> u64 {
    as_u64(input.below(8))
}

/// Returns an interval in which pages of the model file were read and evicted.
fn interval(number: u64, ended_ns: u64, input: &mut Input<'_>) -> PageInterval {
    let read = pages(input);
    let word = PageWord {
        index: 0,
        read,
        evicted: pages(input),
        folio_starts: read,
        direct: pages(input),
    };
    let file = FileEvents {
        words: vec![word],
        added: read.count_ones().into(),
        ..FileEvents::default()
    };
    PageInterval {
        number,
        ended_ns,
        files: vec![file],
    }
}

/// Answers a query about what is in RAM.
fn answer(query: RamQuery, input: &mut Input<'_>) -> RamResult {
    match query {
        RamQuery::Pages { blocks, .. } => {
            let in_ram = pages(input);
            let mut block = [QueriedPages::default(); 64];
            block[0] = QueriedPages {
                resident: in_ram,
                present: in_ram,
                uptodate: in_ram,
                folio_starts: in_ram,
            };
            RamResult::Pages(blocks.into_iter().map(|at| (at, block)).collect())
        }
        RamQuery::Copies { id, pieces } => {
            // The rest is swapped out.
            let in_ram = |(_, bytes): (Address, u64)| match input.below(4) {
                0 | 1 => vec![(0, bytes)],
                2 => vec![(0, bytes / 4), (bytes / 2, bytes)],
                _ => Vec::new(),
            };
            let in_ram = pieces.into_iter().map(in_ram).collect();
            RamResult::Copies {
                id,
                in_ram: (input.below(4) < 3).then_some(in_ram),
            }
        }
    }
}

/// Traces an engine that changes its memory between the calls and during them. `model` is a file with
/// the tensors of [`MODEL`]. Even if the engine is crafted, a session must accept everything that is
/// reported, and a recording of it must be readable.
pub fn trace_engine(data: &[u8], model: &Path) {
    static COPIES: Once = Once::new();
    COPIES.call_once(|| map_anonymous(Address(OTHER_DATA), COPIED_BYTES).unwrap());

    let mut session = Session::new(1 << 20);
    let files = Files::new(this_process(), &[model.to_owned()]).unwrap();
    let report = |observation: Observation| {
        let line = to_line(&observation);
        let read = from_line(&line);
        assert_eq!(read.as_ref(), Ok(&Some(observation.clone())), "{line}");
        session.observe(observation).unwrap();
    };
    let ((queries, queried), (searches, wanted)) = (mpsc::channel(), mpsc::channel());
    let ram = RamTracker::new(PageSize::new(4096).unwrap(), queries);
    let reporter = Reporter::new(this_process(), files, 0, report);
    let reporter = reporter.with_ram(ram, &PageSource).with_search(searches);
    let reporter = RefCell::new(reporter);
    reporter.borrow_mut().start(start(), 0);

    let mut input = Input(data);
    let engine = Engine::new(&mut input);
    let layout = engine.layout.clone();
    let new_reader = |()| GraphReader::new(this_process(), layout.clone());
    let mut readers = READERS.take().unwrap_or_else(|| [(); 2].map(new_reader));
    let [reader, fresh] = &mut readers;
    reader.reset(layout.clone());
    let state = RefCell::new((engine, input));
    let graphs = Graphs {
        state: &state,
        reader,
        fresh,
        weights: Vec::new(),
    };
    let (expert_status, now_ns) = (ExpertStatus::default(), Cell::new(0));
    let send = |message| reporter.borrow_mut().handle(message, now_ns.get());
    let mut calls = Calls::new(graphs, &expert_status, send);
    let mut is_swapped = false;
    for number in 1..=MAX_EVENTS {
        let mut ids = Vec::new();
        let event = {
            let (engine, input) = &mut *state.borrow_mut();
            while !input.0.is_empty() && input.below(4) > 0 {
                engine.change(input);
            }
            if number > 1 && input.0.is_empty() {
                break;
            }
            // If two threads call a function at the same time, their events can be in the wrong order.
            if number.is_multiple_of(2) {
                is_swapped = input.below(8) == 7;
            }
            engine.event(number ^ u64::from(is_swapped), input, &mut ids)
        };
        let now = now_ns.get().max(event.at_ns);
        now_ns.set(now);
        calls.handle_event(&event);

        let (engine, input) = &mut *state.borrow_mut();
        // All events of an interval are handled before its pages.
        if (number + 1).is_multiple_of(INTERVAL_EVENTS) {
            calls.end_interval(interval(number / INTERVAL_EVENTS, now, input), 0);
        }
        if input.below(8) == 7 {
            calls.end_unneeded_calls(now);
            let lost_events = number * as_u64(input.below(2));
            let swap_bytes = as_u64(input.below(4));
            let mut reporter = reporter.borrow_mut();
            reporter.poll(|| now);
            reporter.tick(lost_events, swap_bytes, now);
        }
        if let Ok(query) = queried.try_recv() {
            let result = Message::RamResult(answer(query, input));
            reporter.borrow_mut().handle(result, now);
            calls.flush_intervals();
        }
        if wanted.try_recv().is_ok() {
            let found = Message::SearchResult(SearchResult {
                buffers: search(engine),
                is_complete: input.below(2) == 0,
            });
            reporter.borrow_mut().handle(found, now);
        }
    }
    calls.end_unneeded_calls(u64::MAX);
    drop(calls);
    let found = search(&state.borrow().0);
    // libFuzzer begins with an empty input, which doesn't change the engine.
    if data.is_empty() {
        assert_eq!(found.iter().flatten().count(), MODEL.len(), "{found:?}");
    }
    READERS.set(Some(readers));
}

/// The start of a session.
fn start() -> Start {
    Start {
        version: String::new(),
        date: None,
        is_synthetic: true,
        page: PageSize::new(4096).unwrap(),
        machine: None,
        target: None,
        engine: None,
        sources: [Source::Tensors, Source::Ram, Source::Disk]
            .map(|source| (source, SourceState::Working))
            .into(),
    }
}

/// A graph, and the weights that its numbers stand for.
type Resolved = (
    Graph,
    Vec<(Weight, Access)>,
    Vec<(Weight, u64)>,
    Vec<Weight>,
);

/// Replaces the numbers of the weights. Panics if one is unknown.
fn resolved(mut graph: Graph, weights: &[Weight]) -> Resolved {
    let weight = |id: WeightId| weights[id.0].clone();
    let reads = mem::take(&mut graph.reads).into_iter();
    let reads = reads.map(|(id, access)| (weight(id), access)).collect();
    let rows = mem::take(&mut graph.rows).into_iter();
    let mut rows: Vec<(Weight, u64)> = rows.map(|(id, rows)| (weight(id), rows)).collect();
    // They are in the order of their numbers, which depends on the earlier graphs.
    rows.sort_unstable();
    let number =
        |selection: &mut Selection| weight(mem::replace(&mut selection.weight, WeightId(0)));
    let of_selections = graph.selections.iter_mut().map(number).collect();
    (graph, reads, rows, of_selections)
}

/// Searches the engine's memory for weights. Returns those of each buffer.
fn search(engine: &Engine) -> Vec<Vec<Weight>> {
    let memory = &engine.memory;
    // Sorted by address, like in /proc/PID/maps.
    let maps = [
        // The data of the tensors. Only a part of it exists, so it isn't writable here, and the search
        // skips it.
        format!("{DATA:x}-{:x} r--p 00000000 00:00 0\n", DATA + (1 << 17)),
        memory.mapping(CODE, HEAP, "r-xp 00000000 00:01 7 /libggml.so"),
        memory.mapping(HEAP, MEMORY_BYTES, "rw-p 00000000 00:00 0 [heap]"),
    ];
    let searcher = Searcher {
        process: this_process(),
        layout: engine.layout.clone(),
        page_bytes: 4096,
        max_bytes: MAX_SCAN_BYTES,
        cancelled: &AtomicBool::new(false),
    };
    let found = searcher.all_tensors(&Mappings::parse(&maps.concat()));
    for weights in &found {
        let mut end = 0;
        for weight in weights {
            assert!(
                weight.memory.is_some() && weight.data.0 >= end,
                "{weight:?}"
            );
            end = weight.data.0.saturating_add(weight.size_bytes);
        }
    }
    found
}
