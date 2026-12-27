//! Copies compute graphs out of the engine's memory and determines which weights a pass reads, and
//! how.
//!
//! The engine keeps computing in the meantime. The `ggml_tensor` structs of a graph are allocated
//! one after the other, so we can copy them with a single read. Structs outside of that block
//! belong to the model or the KV cache. They are the same in every graph, so each of them is only
//! read once.

use std::{
    collections::{HashMap, HashSet},
    hash::{BuildHasherDefault, Hasher},
    io,
};

use tt_session::How;

use crate::{
    ggml::{HOLDS_WEIGHTS, Layout, graph, tensor},
    memory::{Address, Piece, Process},
    record::{Record, Weight, small},
};

/// The inputs of a graph are allocated right before its nodes. Leafs at most this far before the
/// first node are taken for inputs and copied together with the nodes.
const NEAR_BYTES: u64 = 64 << 10;
/// Structs that are closer together than this are read in one piece, including the gap between
/// them.
const JOIN_BYTES: u64 = 1024;
/// Size limits for a graph, because any process can pretend to be an engine. Real graphs have a few
/// thousand nodes.
const MOST_RECORDS: usize = 1 << 17;
const MOST_BYTES: usize = 64 << 20;
/// Maximum number of structs to remember outside of the graphs, for the model and the KV cache.
/// This is twice the maximum number of tensors in a model file.
const MOST_KNOWN: usize = 1 << 17;
/// Maximum number of steps from a view to the tensor that owns the memory. In a real graph, one
/// step is enough.
/// ENGINE(llama.cpp b13710): ggml/src/ggml.c ggml_new_tensor_impl
const MOST_VIEWS: usize = 8;

/// Number of a weight, in the order in which the weights were first seen.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct WeightNo(pub usize);

/// The stacked expert tensors of a graph that are used with the same choice of experts, usually
/// those of one layer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Product {
    /// Address of the tensor that contains the numbers of the chosen experts (`ids` in
    /// `ggml_mul_mat_id`).
    pub numbers: Address,
    /// The first weight that is used with this choice.
    pub weight: WeightNo,
    /// Number of experts that each token uses.
    pub used: u32,
    /// Total number of experts.
    pub experts: u32,
    /// Number of tokens that experts are chosen for.
    pub tokens: u32,
}

/// The information about a pass that we extract from its compute graph.
#[derive(Clone, PartialEq, Eq, Default, Debug)]
pub struct List {
    /// The weights that are read, in graph order. A weight that is read in two ways has two
    /// entries.
    pub reads: Vec<(WeightNo, How)>,
    pub products: Vec<Product>,
    /// Number of rows that `GET_ROWS` reads from each embedding table.
    pub rows: Vec<(WeightNo, u64)>,
    /// The tensor with the input token IDs (`inp_tokens`).
    pub words: Option<Address>,
    /// Number of input tokens. `None` if the graph doesn't have this input.
    pub tokens: Option<u32>,
    /// Number of tokens that request logits. `None` if the graph doesn't have this input.
    pub outputs: Option<u32>,
}

/// What was learned while reading a graph.
#[derive(Clone, PartialEq, Eq, Default, Debug)]
pub struct News {
    /// Weights whose structs are gone, one for each buffer that was freed. If there are any,
    /// everything that was known before is invalid, and the numbers start from 0 again.
    pub gone: Vec<WeightNo>,
    /// Weights that no graph contained before, in the order of their numbers.
    pub weights: Vec<Weight>,
    /// Size of the KV cache, if it was determined.
    pub cache_bytes: Option<u64>,
}

/// Cheap hasher for struct addresses. One multiplication spreads them well enough.
#[derive(Default)]
struct AddressHasher(u64);

impl Hasher for AddressHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.write_u64(self.0 ^ u64::from(*byte));
        }
    }

    fn write_u64(&mut self, address: u64) {
        let mixed = address.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.0 = mixed ^ mixed >> 32;
    }
}

/// Copy of a weight's struct, to notice when the engine changes it.
struct Sample {
    weight: WeightNo,
    at: Address,
    record: Vec<u8>,
}

/// What is known about the structs outside of the graphs.
#[derive(Default)]
struct Known {
    /// The weight that a struct describes or is a view of. `None` if it isn't a weight, for example
    /// part of the KV cache.
    records: HashMap<Address, Option<WeightNo>, BuildHasherDefault<AddressHasher>>,
    /// Number of experts in each weight, indexed by `WeightNo`.
    experts: Vec<u32>,
    /// One weight per buffer. As long as these structs don't change, the same models are loaded.
    samples: Vec<Sample>,
    /// The buffers of the KV cache and their sizes.
    cache: HashMap<Address, u64>,
    /// The buffers that contain graph inputs.
    inputs: HashSet<Address>,
}

/// Reads the compute graphs of an engine and remembers the structs that they refer to.
pub struct Lists {
    process: Process,
    layout: Layout,
    /// Buffer for the structs of a graph. It is reused, so that copying a graph doesn't have to
    /// wait for page faults.
    room: Vec<u8>,
    known: Known,
}

/// Contiguous copy of the structs of one graph.
struct Block<'a> {
    low: Address,
    bytes: &'a [u8],
    record_bytes: usize,
}

impl<'a> Block<'a> {
    fn record(&self, at: Address) -> Option<Record<'a>> {
        let start = usize::try_from(at.0.checked_sub(self.low.0)?).ok()?;
        self.bytes
            .get(start..start.checked_add(self.record_bytes)?)
            .map(Record)
    }
}

impl Lists {
    pub fn new(process: Process, layout: Layout) -> Lists {
        // Fill the buffer with a non-zero value, so that its memory is allocated now. A graph with
        // 48 layers takes 1.3 MB.
        Lists {
            process,
            layout,
            room: vec![1; 8 << 20],
            known: Known::default(),
        }
    }

    /// Reads the compute graph at this address. `whole` is called right after copying it and
    /// returns whether the engine has left the graph alone until then. The rest isn't
    /// time-critical, because the structs of the model don't change.
    ///
    /// Returns an error if the graph can't be read or is inconsistent, which happens if the engine
    /// is already writing the next one. The returned [`News`] is valid even then.
    pub fn read(
        &mut self,
        at: Address,
        whole: impl FnOnce() -> bool,
    ) -> (Result<List, String>, News) {
        let mut news = News::default();
        (self.read_at(at, whole, &mut news), news)
    }

    fn read_at(
        &mut self,
        at: Address,
        whole: impl FnOnce() -> bool,
        news: &mut News,
    ) -> Result<List, String> {
        let (nodes, leafs) = self.head(at)?;
        let bytes = self.layout.tensor_bytes;
        let (Some(first), Some(last)) = (nodes.iter().min(), nodes.iter().max()) else {
            return Err("the graph is empty".into());
        };
        let near = |a: &&Address| **a < *first && first.0 - a.0 < NEAR_BYTES;
        let low = *leafs.iter().filter(near).min().unwrap_or(first);
        let size = usize::try_from(last.0 - low.0)
            .ok()
            .and_then(|s| s.checked_add(bytes));
        let size = size
            .filter(|s| *s <= MOST_BYTES)
            .ok_or("the tensor structs are not contiguous")?;
        if self.room.len() < size {
            self.room.resize(size, 0);
        }
        let mut room = std::mem::take(&mut self.room);
        let read = self.process.read_pieces(&[(low, size)], &mut room[..size]);
        let read = read.map_err(|why| format!("cannot read the graph's tensors: {why}"));
        let list = read.and_then(|()| {
            if !whole() {
                return Err("the engine has started a new graph".into());
            }
            news.gone = self.forget_what_is_gone();
            let block = Block {
                low,
                bytes: &room[..size],
                record_bytes: bytes,
            };
            self.in_block(&block, &nodes, &leafs, news)
        });
        self.room = room;
        list
    }

    fn in_block(
        &mut self,
        block: &Block<'_>,
        nodes: &[Address],
        leafs: &[Address],
        news: &mut News,
    ) -> Result<List, String> {
        let record = |at: &Address| {
            let record = block
                .record(*at)
                .ok_or("an operation is outside of the copied memory")?;
            // A node without a data address hasn't been allocated yet.
            let sound = record.operation() < self.layout.operations.count;
            let ready = record.address(tensor::DATA) != Address::NONE;
            if sound && ready {
                Ok(record)
            } else {
                Err("an operation is not allocated yet")
            }
        };
        let nodes: Vec<Record<'_>> = nodes.iter().map(record).collect::<Result<_, _>>()?;
        let (mut list, strange) = self.reads(block, &nodes);
        if !strange.is_empty() {
            self.learn(block, strange, news)?;
            list = self.reads(block, &nodes).0;
        }
        // ENGINE(llama.cpp b13710): src/llama-graph.cpp build_inp_embd, build_inp_out_ids
        let input = |name: &[u8]| {
            let mut own = leafs
                .iter()
                .filter_map(|leaf| Some((*leaf, block.record(*leaf)?)));
            let (at, record) = own.find(|(_, record)| record.name() == name)?;
            Some((at, small(record.sizes()[0])))
        };
        (list.words, list.tokens) = input(b"inp_tokens").unzip();
        list.outputs = input(b"out_ids").map(|(_, outputs)| outputs);
        Ok(list)
    }

    /// Reads the addresses of a graph's nodes and leafs.
    fn head(&self, at: Address) -> Result<(Vec<Address>, Vec<Address>), String> {
        let head: [u8; graph::BYTES] = self
            .process
            .read(at)
            .map_err(|why| format!("cannot read the graph: {why}"))?;
        let head = Record(&head);
        let number = |at: usize| usize::try_from(head.u32(at)).unwrap_or(usize::MAX);
        let (room, n_nodes) = (number(graph::ROOM), number(graph::N_NODES));
        let n_leafs = number(graph::N_LEAFS);
        // llama.cpp clears the graph before it builds a new one at the same address. A complete
        // graph always has nodes and leafs.
        let empty = n_nodes == 0 || n_leafs == 0;
        let most = room.min(MOST_RECORDS);
        if empty || n_nodes > most || n_leafs > most {
            return Err(format!(
                "invalid graph with {n_nodes} nodes and {n_leafs} leafs"
            ));
        }
        let read = |at: Address, count: usize| {
            let mut bytes = vec![0; 8 * count];
            self.process
                .read_pieces(&[(at, 8 * count)], &mut bytes)
                .map_err(|why| format!("cannot read the graph's nodes: {why}"))?;
            let address = |b: &[u8; 8]| Address(u64::from_le_bytes(*b));
            Ok::<Vec<Address>, String>(bytes.as_chunks().0.iter().map(address).collect())
        };
        Ok((
            read(head.address(graph::NODES), n_nodes)?,
            read(head.address(graph::LEAFS), n_leafs)?,
        ))
    }

    /// Returns what these nodes read, and the addresses of structs outside of the graph that are
    /// still unknown.
    fn reads(&self, block: &Block<'_>, nodes: &[Record<'_>]) -> (List, Vec<Address>) {
        let operations = &self.layout.operations;
        let (mut list, mut strange) = (List::default(), Vec::new());
        // The kinds of access found so far for each weight, one bit per kind.
        let mut named = vec![0_u8; self.known.experts.len()];
        let marked = nodes.iter().any(Record::switched_on);
        for node in nodes {
            let operation = node.operation();
            // ggml skips nodes without the compute flag, and nodes with an empty result, as in the
            // last layer if no token requests logits.
            // ENGINE(llama.cpp b13710): ggml/src/ggml-cpu/ggml-cpu.c ggml_graph_compute_thread,
            // ggml_compute_forward
            let off = marked && !node.switched_on();
            if off || node.sizes().contains(&0) || operations.views.contains(&operation) {
                continue;
            }
            for (i, source) in node.sources().enumerate().filter(|(_, s)| !s.is_none()) {
                // If the source is a view in the graph, its `view_src` is the tensor that owns the
                // memory.
                let inside = block.record(source);
                let base = inside
                    .map(|r| r.view_of())
                    .filter(|v| !v.is_none())
                    .unwrap_or(source);
                if block.record(base).is_some_and(|r| !self.may_be_weight(&r)) {
                    continue;
                }
                let weight = match self.known.records.get(&base) {
                    Some(Some(weight)) => *weight,
                    Some(None) => continue,
                    None => {
                        strange.push(base);
                        continue;
                    }
                };
                let how = match i {
                    0 if operation == operations.look_up_rows => How::Rows,
                    0 if operation == operations.multiply_experts => How::Experts,
                    1 if Some(operation) == operations.add_experts => How::Experts,
                    _ => How::Whole,
                };
                let bit = match how {
                    How::Whole => 1,
                    How::Rows => 2,
                    How::Experts => 4,
                };
                if named[weight.0] & bit == 0 {
                    named[weight.0] |= bit;
                    list.reads.push((weight, how));
                }
                let other = |i: usize| block.record(node.source(i)).map(|r| r.sizes());
                match how {
                    How::Whole => {}
                    How::Rows => {
                        let all = |sizes: [u64; 4]| sizes.into_iter().fold(1, u64::saturating_mul);
                        let rows: u64 = other(1).map_or(0, all);
                        match list.rows.iter_mut().find(|r| r.0 == weight) {
                            Some(known) => known.1 = known.1.saturating_add(rows),
                            None => list.rows.push((weight, rows)),
                        }
                    }
                    How::Experts => {
                        let numbers = node.source(2);
                        if list.products.iter().rev().any(|p| p.numbers == numbers) {
                            continue;
                        }
                        let [used, tokens, ..] = other(2).unwrap_or_default().map(small);
                        let experts = self.known.experts[weight.0];
                        list.products.push(Product {
                            numbers,
                            weight,
                            used,
                            experts,
                            tokens,
                        });
                    }
                }
            }
        }
        (list, strange)
    }

    /// Returns whether a struct in the block can be a weight. The model's structs can be right
    /// before those of the graph, and then some of them are taken for graph inputs.
    fn may_be_weight(&self, inside: &Record<'_>) -> bool {
        let buffer = inside.address(tensor::BUFFER);
        let is_input = buffer.is_none() || self.known.inputs.contains(&buffer);
        inside.operation() == self.layout.operations.none && !is_input
    }

    /// Reads the unknown structs that a graph refers to, and finds out which of them are weights.
    fn learn(
        &mut self,
        block: &Block<'_>,
        mut strange: Vec<Address>,
        news: &mut News,
    ) -> Result<(), String> {
        let bytes = self.layout.tensor_bytes;
        let mut found: HashMap<Address, Vec<u8>> = HashMap::new();
        strange.sort_unstable();
        strange.dedup();
        let asked = strange.clone();
        let mut known = self.known.records.len() + self.known.inputs.len();
        if known + strange.len() > MOST_KNOWN {
            // Forget everything that isn't a weight, because it can be looked up again. An engine
            // that keeps creating KV caches leaves many outdated entries behind.
            self.known.records.retain(|_, weight| weight.is_some());
            self.known.inputs.clear();
            self.known.cache.clear();
            known = self.known.records.len();
        }
        // Also read the tensors that these structs are views of.
        for _ in 0..MOST_VIEWS {
            strange.retain(|a| !a.is_none() && !found.contains_key(a));
            strange.sort_unstable();
            strange.dedup();
            if strange.is_empty() {
                break;
            }
            if known + found.len() + strange.len() > MOST_KNOWN {
                return Err("too many tensors".to_owned());
            }
            let read = self
                .records(&strange)
                .map_err(|why| format!("cannot read the weights: {why}"))?;
            let records = strange
                .iter()
                .copied()
                .zip(read.chunks_exact(bytes).map(<[u8]>::to_vec));
            found.extend(records);
            strange = found.values().map(|r| Record(r).view_of()).collect();
        }
        let buffers = self
            .buffers(&found)
            .map_err(|why| format!("cannot read the buffers: {why}"))?;

        for at in asked {
            let mut base = at;
            // Limited like the loop above, because the views of an invalid graph can form a cycle.
            for _ in 0..MOST_VIEWS {
                let view_of = found.get(&base).map(|r| Record(r).view_of());
                let Some(next) = view_of.filter(|v| !v.is_none()) else {
                    break;
                };
                base = next;
            }
            let known = self.known.records.get(&base).copied();
            let weight = known.unwrap_or_else(|| {
                let bytes = found.get(&base)?;
                self.new_weight(base, bytes, &buffers, news)
            });
            if weight.is_none()
                && let Some(input) = block.record(at)
            {
                // The next graph can have another struct at this address, so remember the buffer
                // instead.
                self.known.inputs.insert(input.address(tensor::BUFFER));
                continue;
            }
            self.known.records.insert(base, weight);
            self.known.records.insert(at, weight);
        }
        let sizes = self.known.cache.values().copied();
        news.cache_bytes = Some(sizes.fold(0, u64::saturating_add));
        Ok(())
    }

    /// Assigns a number to the tensor if it is a weight.
    fn new_weight(
        &mut self,
        at: Address,
        bytes: &[u8],
        buffers: &HashMap<Address, (u32, u64)>,
        news: &mut News,
    ) -> Option<WeightNo> {
        let record = Record(bytes);
        let buffer = record.address(tensor::BUFFER);
        let (usage, size_bytes) = buffers.get(&buffer).copied().unwrap_or_default();
        let name = record.name();
        // The buffers of LoRA adapters don't have the usage flag, so their weights are recognized
        // by name.
        // ENGINE(llama.cpp b13710): src/llama-adapter.cpp llama_adapter_lora_init_impl
        let adapter = name.ends_with(b".lora_a") || name.ends_with(b".lora_b");
        let marked = usage == HOLDS_WEIGHTS || adapter;
        if record.operation() != self.layout.operations.none || !marked {
            // ENGINE(llama.cpp b13710): src/llama-kv-cache.cpp "cache_k_l%d", "cache_v_l%d"
            if name.starts_with(b"cache_") {
                self.known.cache.insert(buffer, size_bytes);
            }
            return None;
        }
        let number = WeightNo(self.known.experts.len());
        let weight = record.weight();
        self.known.experts.push(weight.experts);
        let is_new = |known: &Sample| Record(&known.record).address(tensor::BUFFER) != buffer;
        if self.known.samples.iter().all(is_new) {
            self.known.samples.push(Sample {
                weight: number,
                at,
                record: bytes.to_vec(),
            });
        }
        news.weights.push(weight);
        Some(number)
    }

    /// Checks whether a model was unloaded since the last graph. The engine may have loaded another
    /// one at the same addresses, so everything that is known about addresses is discarded then.
    /// Returns the sampled weights whose structs have changed.
    fn forget_what_is_gone(&mut self) -> Vec<WeightNo> {
        let samples = &self.known.samples;
        if samples.is_empty() {
            return Vec::new();
        }
        let piece = |sample: &Sample| (sample.at, sample.record.len());
        let pieces: Vec<Piece> = samples.iter().map(piece).collect();
        let mut now = vec![0; pieces.iter().map(|p| p.1).sum()];
        let whole = self.process.read_pieces(&pieces, &mut now);
        let bytes = self.layout.tensor_bytes;
        if whole.is_err() {
            // At least one of the structs is no longer mapped. Read them one by one, because the
            // others may be unchanged.
            for (piece, now) in pieces.iter().zip(now.chunks_exact_mut(bytes)) {
                if self.process.read_pieces(&[*piece], now).is_err() {
                    now.fill(0);
                }
            }
        }
        let samples = samples.iter().zip(now.chunks_exact(bytes));
        let is_gone =
            |(sample, now): (&Sample, &[u8])| (sample.record != now).then_some(sample.weight);
        let gone: Vec<WeightNo> = samples.filter_map(is_gone).collect();
        if !gone.is_empty() {
            self.known = Known::default();
        }
        gone
    }

    /// Reads the structs at these addresses and returns them one after the other. The addresses
    /// must be in ascending order.
    fn records(&self, addresses: &[Address]) -> io::Result<Vec<u8>> {
        let bytes = self.layout.tensor_bytes;
        let mut pieces: Vec<Piece> = Vec::new();
        for at in addresses {
            match pieces.last_mut() {
                Some((start, length)) if at.0 - start.0 <= as_u64(*length) + JOIN_BYTES => {
                    let to =
                        usize::try_from(at.0 - start.0).map_err(|_| io::ErrorKind::InvalidData)?;
                    *length = to + bytes;
                }
                _ => pieces.push((*at, bytes)),
            }
        }
        let mut joined = vec![0; pieces.iter().map(|p| p.1).sum()];
        if self.process.read_pieces(&pieces, &mut joined).is_err() {
            // The gap between two structs may not be mapped, so read each one on its own.
            let alone: Vec<Piece> = addresses.iter().map(|at| (*at, bytes)).collect();
            let mut records = vec![0; bytes * addresses.len()];
            self.process.read_pieces(&alone, &mut records)?;
            return Ok(records);
        }
        let mut records = Vec::with_capacity(bytes * addresses.len());
        let mut before = 0;
        let mut pieces = pieces.iter().peekable();
        for at in addresses {
            while let Some((start, length)) = pieces.peek()
                && at.0 - start.0 >= as_u64(*length)
            {
                before += length;
                pieces.next();
            }
            let start = pieces.peek().map_or(0, |p| p.0.0);
            let from = usize::try_from(at.0 - start).map_err(|_| io::ErrorKind::InvalidData)?;
            let record = joined.get(before + from..before + from + bytes);
            records.extend_from_slice(record.ok_or(io::ErrorKind::InvalidData)?);
        }
        Ok(records)
    }

    /// Returns the usage flag and the size of the buffers that these structs refer to.
    fn buffers(
        &self,
        records: &HashMap<Address, Vec<u8>>,
    ) -> io::Result<HashMap<Address, (u32, u64)>> {
        let of = |r: &Vec<u8>| Record(r).address(tensor::BUFFER);
        let mut buffers: Vec<Address> = records.values().map(of).filter(|b| !b.is_none()).collect();
        buffers.sort_unstable();
        buffers.dedup();
        let (usage, size) = (
            as_u64(self.layout.buffer_usage),
            as_u64(self.layout.buffer_size),
        );
        let one = |at: Address| {
            let sizes = self.process.u64(at.plus(size))?;
            Ok((at, (self.process.u32(at.plus(usage))?, sizes)))
        };
        buffers.into_iter().map(one).collect()
    }
}

fn as_u64(bytes: usize) -> u64 {
    u64::try_from(bytes).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml::{Operations, SWITCHED_ON};

    const NONE: u32 = 0;
    const LOOK_UP: u32 = 1;
    const EXPERTS: u32 = 2;
    const ADD_EXPERTS: u32 = 3;
    const VIEW: u32 = 4;
    const MULTIPLY: u32 = 5;
    /// Field offsets in the buffer struct that the tests use.
    const SIZE: usize = 0;
    const USAGE: usize = 8;

    fn lists() -> Lists {
        let operations = Operations {
            count: 6,
            none: NONE,
            look_up_rows: LOOK_UP,
            multiply_experts: EXPERTS,
            add_experts: Some(ADD_EXPERTS),
            views: vec![VIEW],
        };
        let layout = Layout {
            tensor_bytes: tensor::BYTES,
            buffer_usage: USAGE,
            buffer_size: SIZE,
            operations,
            version: None,
        };
        Lists::new(Process::own(), layout)
    }

    /// Fields of a `ggml_tensor` for a test.
    #[derive(Clone, Default)]
    struct New<'a> {
        name: &'a str,
        operation: u32,
        off: bool,
        sizes: [u64; 4],
        buffer: Address,
        view_of: Address,
        sources: &'a [Address],
    }

    /// Memory of the test process that plays the role of the engine's memory.
    struct Memory {
        bytes: Vec<u8>,
        used: usize,
    }

    impl Memory {
        fn new() -> Memory {
            Memory {
                bytes: vec![0; 256 << 10],
                used: 0,
            }
        }

        fn address(&self, at: usize) -> Address {
            Address(as_u64(self.bytes.as_ptr().addr() + at))
        }

        fn place(&self, address: Address) -> usize {
            usize::try_from(address.0).unwrap() - self.bytes.as_ptr().addr()
        }

        fn write(&mut self, at: usize, bytes: &[u8]) {
            self.bytes[at..at + bytes.len()].copy_from_slice(bytes);
        }

        fn put(&mut self, bytes: &[u8]) -> Address {
            let at = self.used;
            self.write(at, bytes);
            self.used += bytes.len().next_multiple_of(16);
            self.address(at)
        }

        fn buffer(&mut self, size: u64, usage: u32) -> Address {
            self.put(&[&size.to_le_bytes()[..], &usage.to_le_bytes()].concat())
        }

        fn record(&mut self, new: &New<'_>) -> Address {
            let mut bytes = vec![0; tensor::BYTES];
            let mut set =
                |at: usize, value: &[u8]| bytes[at..at + value.len()].copy_from_slice(value);
            set(tensor::OPERATION, &new.operation.to_le_bytes());
            set(
                tensor::FLAGS,
                &(if new.off { 0 } else { SWITCHED_ON }).to_le_bytes(),
            );
            let mut distance = 4_u64;
            for (i, size) in new.sizes.iter().enumerate() {
                set(tensor::SIZES + 8 * i, &size.to_le_bytes());
                set(tensor::STRIDES + 8 * i, &distance.to_le_bytes());
                distance *= size;
            }
            set(tensor::BUFFER, &new.buffer.0.to_le_bytes());
            set(tensor::VIEW_OF, &new.view_of.0.to_le_bytes());
            set(tensor::DATA, &0x1000_u64.to_le_bytes());
            set(tensor::NAME, new.name.as_bytes());
            for (i, source) in new.sources.iter().enumerate() {
                set(tensor::SOURCES + 8 * i, &source.0.to_le_bytes());
            }
            self.put(&bytes)
        }

        fn list(&mut self, nodes: &[Address], leafs: &[Address]) -> Address {
            let bytes = |list: &[Address]| {
                list.iter()
                    .flat_map(|a| a.0.to_le_bytes())
                    .collect::<Vec<u8>>()
            };
            let (n_nodes, n_leafs) = (small(as_u64(nodes.len())), small(as_u64(leafs.len())));
            let (nodes, leafs) = (self.put(&bytes(nodes)), self.put(&bytes(leafs)));
            let mut head = [0; graph::BYTES];
            let mut set =
                |at: usize, value: &[u8]| head[at..at + value.len()].copy_from_slice(value);
            set(graph::ROOM, &n_nodes.max(64).to_le_bytes());
            set(graph::N_NODES, &n_nodes.to_le_bytes());
            set(graph::N_LEAFS, &n_leafs.to_le_bytes());
            set(graph::NODES, &nodes.0.to_le_bytes());
            set(graph::LEAFS, &leafs.0.to_le_bytes());
            self.put(&head)
        }
    }

    /// A weight, directly followed by a graph with a single node that multiplies it with the
    /// tokens.
    struct Small {
        memory: Memory,
        weight: Address,
        node: Address,
        list: Address,
    }

    fn small_list() -> Small {
        let mut memory = Memory::new();
        let buffer = memory.buffer(1 << 20, HOLDS_WEIGHTS);
        let weight = memory.record(&New {
            name: "a.weight",
            sizes: [8, 4, 1, 1],
            buffer,
            ..New::default()
        });
        let (sizes, buffer) = ([3, 1, 1, 1], memory.buffer(4096, 0));
        let tokens = memory.record(&New {
            name: "inp_tokens",
            sizes,
            buffer,
            ..New::default()
        });
        let sources = &[weight, tokens];
        let node = memory.record(&New {
            operation: MULTIPLY,
            sizes,
            sources,
            ..New::default()
        });
        let list = memory.list(&[node], &[weight, tokens]);
        Small {
            memory,
            weight,
            node,
            list,
        }
    }

    #[test]
    fn weights_are_listed_once_per_kind_of_access() {
        let mut m = Memory::new();
        let (model, cache) = (m.buffer(1 << 20, HOLDS_WEIGHTS), m.buffer(4096, 0));
        let weight = |m: &mut Memory, name, sizes| {
            m.record(&New {
                name,
                sizes,
                buffer: model,
                ..New::default()
            })
        };
        let table = weight(&mut m, "table", [8, 100, 1, 1]);
        let gate = weight(&mut m, "gate_exps", [8, 4, 16, 1]);
        let up = weight(&mut m, "up_exps", [8, 4, 16, 1]);
        let bias = weight(&mut m, "bias_exps", [8, 16, 1, 1]);
        let unused = weight(&mut m, "unused", [8, 8, 1, 1]);
        let part = m.record(&New {
            operation: VIEW,
            view_of: table,
            ..New::default()
        });
        let kept = m.record(&New {
            name: "cache_k_l0",
            buffer: cache,
            ..New::default()
        });
        let shown = m.record(&New {
            operation: VIEW,
            view_of: kept,
            ..New::default()
        });
        // The graph isn't next to the structs that it refers to.
        m.used += 8192;
        let one = [1, 1, 1, 1];
        let input = |m: &mut Memory, name, sizes| {
            m.record(&New {
                name,
                sizes,
                ..New::default()
            })
        };
        let tokens = input(&mut m, "inp_tokens", [5, 1, 1, 1]);
        let outputs = input(&mut m, "out_ids", [2, 1, 1, 1]);
        let numbers = input(&mut m, "numbers", [3, 5, 1, 1]);
        let mut node = |operation, sizes, off, sources: &[Address]| {
            m.record(&New {
                operation,
                sizes,
                off,
                sources,
                ..New::default()
            })
        };
        let nodes = [
            node(LOOK_UP, one, false, &[table, tokens]),
            node(MULTIPLY, one, false, &[shown, tokens]),
            node(EXPERTS, one, false, &[gate, tokens, numbers]),
            node(ADD_EXPERTS, one, false, &[tokens, bias, numbers]),
            node(EXPERTS, one, false, &[up, tokens, numbers]),
            // The embedding table again, as a matrix and through a view.
            node(MULTIPLY, one, false, &[part, tokens]),
            node(MULTIPLY, one, false, &[part, tokens]),
            // The engine doesn't compute these three.
            node(MULTIPLY, one, true, &[unused, tokens]),
            node(MULTIPLY, [8, 0, 1, 1], false, &[unused, tokens]),
            node(VIEW, one, false, &[unused]),
        ];
        let list = m.list(&nodes, &[table, tokens, outputs, numbers]);
        let mut lists = lists();
        let (read, news) = lists.read(list, || true);

        let no = |name: &str| WeightNo(news.weights.iter().position(|w| w.name == name).unwrap());
        assert_eq!(news.weights.len(), 4);
        assert!(news.gone.is_empty() && news.cache_bytes == Some(4096));
        let expected = List {
            reads: vec![
                (no("table"), How::Rows),
                (no("gate_exps"), How::Experts),
                (no("bias_exps"), How::Experts),
                (no("up_exps"), How::Experts),
                (no("table"), How::Whole),
            ],
            products: vec![Product {
                numbers,
                weight: no("gate_exps"),
                used: 3,
                experts: 16,
                tokens: 5,
            }],
            rows: vec![(no("table"), 5)],
            words: Some(tokens),
            tokens: Some(5),
            outputs: Some(2),
        };
        assert_eq!(read.as_ref(), Ok(&expected));
        assert_eq!(news.weights[no("gate_exps").0].size_bytes, 4 * 8 * 4 * 16);
        // Nothing is new when the same graph is read again.
        assert_eq!(lists.read(list, || true), (Ok(expected), News::default()));
    }

    #[test]
    fn incomplete_graph_is_rejected() {
        type Spoil = fn(&mut Small);
        let refused: [(&str, Spoil); 6] = [
            ("cleared by the engine", |s| s.head(graph::N_NODES, 0)),
            ("no leafs", |s| s.head(graph::N_LEAFS, 0)),
            ("more nodes than capacity", |s| s.head(graph::N_NODES, 65)),
            ("unknown operation", |s| s.of_node(tensor::OPERATION, 6)),
            ("no data address", |s| s.of_node(tensor::DATA, 0)),
            ("unmapped source address", |s| {
                s.of_node(tensor::SOURCES, 0x10)
            }),
        ];
        for (what, spoil) in refused {
            let mut small = small_list();
            assert!(lists().read(small.list, || true).0.is_ok());
            spoil(&mut small);
            assert!(lists().read(small.list, || true).0.is_err(), "{what}");
        }
        // The graph looks valid, but the engine started a new one while it was being copied.
        let (list, news) = lists().read(small_list().list, || false);
        assert!(list.is_err() && news == News::default());
    }

    /// Any process can pretend to be an engine, and its memory is read by a thread with real-time
    /// priority. Invalid data must not cause an endless loop or an overflow.
    #[test]
    fn graph_with_cycles_and_overflowing_sizes_is_handled() {
        let mut m = Memory::new();
        let model = m.buffer(1 << 20, HOLDS_WEIGHTS);
        let huge = m.buffer(u64::MAX, 0);
        let new = |name, buffer, view_of| New {
            name,
            sizes: [8, 4, 1, 1],
            buffer,
            view_of,
            ..New::default()
        };
        // Two tensors that are views of each other.
        let one = m.record(&new("one", model, Address::NONE));
        let two = m.record(&new("two", model, one));
        let at = m.place(one) + tensor::VIEW_OF;
        m.write(at, &two.0.to_le_bytes());
        // KV cache buffers whose total size overflows.
        let of_cache = ["cache_k_l0", "cache_v_l0"].map(|name| new(name, huge, Address::NONE));
        let of_cache = of_cache.map(|new| m.record(&new));
        let cache = m.buffer(1, 0);
        let more = m.record(&new("cache_k_l1", cache, Address::NONE));
        // The graph is far away from these structs, like in a real engine.
        m.used += 100 << 10;
        // The number of rows overflows as well.
        let rows = m.record(&New::default());
        let at = m.place(rows) + tensor::SIZES;
        m.write(at, &[(1_u64 << 40).to_le_bytes(); 4].concat());
        let table = m.record(&new("table", model, Address::NONE));
        let looks_up = [table, rows];
        let multiplies = [&[one, two], &of_cache[..], &[more]].concat();
        let node = |operation, sources| New {
            operation,
            sizes: [1; 4],
            sources,
            ..New::default()
        };
        let look_up = m.record(&node(LOOK_UP, &looks_up));
        let multiply = m.record(&node(MULTIPLY, &multiplies));
        let list = m.list(&[look_up, multiply, look_up], &[rows]);
        let (list, news) = lists().read(list, || true);
        assert_eq!(list.unwrap().rows[0].1, u64::MAX);
        assert_eq!(news.cache_bytes, Some(u64::MAX));
    }

    /// Every struct that a graph refers to is read and remembered, so their number is limited.
    #[test]
    fn graph_with_too_many_unknown_structs_is_rejected() {
        let mut m = Memory {
            bytes: vec![0; 8 << 20],
            used: 1 << 20,
        };
        let one = |i: usize| m.address(i);
        let addresses: Vec<Address> = (0..=MOST_KNOWN).map(one).collect();
        let new = |sources| New {
            operation: MULTIPLY,
            sizes: [1; 4],
            sources,
            ..New::default()
        };
        let all = addresses.chunks(tensor::MOST_SOURCES).map(new);
        let nodes: Vec<Address> = all.map(|new| m.record(&new)).collect();
        let input = &nodes[..1];
        let (all, few) = (m.list(&nodes, input), m.list(input, input));
        assert!(lists().read(few, || true).0.is_ok());
        assert!(lists().read(all, || true).0.is_err());
        // These two graphs also exceed the limit together. But their structs aren't weights, so
        // those of the first graph are forgotten.
        let most = nodes.split_at(nodes.len() / 3);
        let mut lists = lists();
        for nodes in [most.1, most.0] {
            let list = m.list(nodes, input);
            assert!(lists.read(list, || true).0.is_ok());
        }
    }

    impl Small {
        fn head(&mut self, at: usize, value: u32) {
            let head = self.memory.place(self.list);
            self.memory.write(head + at, &value.to_le_bytes());
        }

        fn of_node(&mut self, at: usize, value: u32) {
            let node = self.memory.place(self.node);
            self.memory.write(
                node + at,
                &u64::from(value).to_le_bytes()[..if at == tensor::OPERATION { 4 } else { 8 }],
            );
        }
    }

    /// The next model can be loaded at the same addresses, so only the content of the structs shows
    /// the change.
    #[test]
    fn replaced_model_is_detected_at_the_same_address() {
        let mut small = small_list();
        let mut lists = lists();
        let (list, first) = lists.read(small.list, || true);
        assert_eq!(first.weights[0].name, "a.weight");
        assert_eq!(list.unwrap().reads, [(WeightNo(0), How::Whole)]);
        let name = small.memory.place(small.weight) + tensor::NAME;
        small.memory.write(name, b"b");
        let second = lists.read(small.list, || true).1;
        assert_eq!(second.gone, [WeightNo(0)]);
        assert_eq!(second.weights[0].name, "b.weight");
    }

    /// The engine unloads one of two models, and the structs of that model may no longer be mapped.
    #[test]
    fn only_the_unloaded_model_is_reported_as_gone() {
        let mut m = Memory::new();
        let buffers = [m.buffer(64, HOLDS_WEIGHTS), m.buffer(64, HOLDS_WEIGHTS)];
        let weight = |buffer| New {
            name: "a.weight",
            sizes: [2, 2, 1, 1],
            buffer,
            ..New::default()
        };
        let stays = m.record(&weight(buffers[0]));
        let mut other = Memory::new();
        let goes = other.record(&weight(buffers[1]));
        let both = [stays, goes];
        let node = m.record(&New {
            operation: MULTIPLY,
            sizes: [2, 1, 1, 1],
            sources: &both,
            ..New::default()
        });
        let list = m.list(&[node], &[node]);
        let mut lists = lists();
        assert_eq!(lists.read(list, || true).1.weights.len(), 2);
        lists.known.samples[1].at = Address(0x1000);
        let news = lists.read(list, || true).1;
        assert_eq!((news.gone, news.weights.len()), (vec![WeightNo(1)], 2));
    }
}
