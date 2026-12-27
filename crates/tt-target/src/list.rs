//! Reads the engine's work list out of its memory: which weights a pass reads, and how.
//!
//! The engine goes on computing meanwhile. It makes the records of a list one after the other in
//! memory of its own, so they are read in one piece. What they name outside of it belongs to the
//! model or to the cache, and is the same record in every list. So each of these is looked at only
//! once.

use std::{
    collections::{HashMap, HashSet},
    hash::{BuildHasherDefault, Hasher},
    io,
};

use tt_session::How;

use crate::{
    ggml::{HOLDS_WEIGHTS, Layout, SWITCHED_ON, graph, tensor},
    memory::{Address, Piece, Process},
};

/// The inputs of a pass are made before its first operation. A record that lies at most so many
/// bytes before it is one of them.
const NEAR_BYTES: u64 = 64 << 10;
/// Records that lie closer together than this are read in one piece, with what lies between them.
const JOIN_BYTES: u64 = 1024;
/// Bounds for what a list may claim, because any process can pretend to be an engine. A real list
/// has a few thousand records.
const MOST_RECORDS: usize = 1 << 17;
const MOST_BYTES: usize = 64 << 20;
/// The records outside of the lists: those of the model and of the cache. A model file may list half
/// as many tensors.
const MOST_KNOWN: usize = 1 << 17;
/// A view leads to the record that owns the memory, and in a real list one step does it.
/// ENGINE(llama.cpp b13710): ggml/src/ggml.c ggml_new_tensor_impl
const MOST_VIEWS: usize = 8;

/// The number of a weight, in the order in which they were first seen.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct WeightNo(pub usize);

/// A weight as the engine describes it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Weight {
    pub name: String,
    /// The number of its type.
    pub ty: u32,
    pub size_bytes: u64,
    pub data: Address,
    /// The engine has rearranged it for faster computing.
    pub converted: bool,
    /// How many experts it holds, when it holds experts.
    pub experts: u32,
}

/// The experts that a list multiplies with the numbers in one record. Usually these are the experts
/// of one layer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Product {
    /// The record that holds the numbers.
    pub numbers: Address,
    /// The first weight that is multiplied.
    pub weight: WeightNo,
    /// How many experts one token uses, and how many there are.
    pub used: u32,
    pub experts: u32,
    /// For how many tokens of the pass.
    pub tokens: u32,
}

/// What a list says about the pass that computes it.
#[derive(Clone, PartialEq, Eq, Default, Debug)]
pub struct List {
    /// Each weight that is read, once for each way, in the order of the list.
    pub reads: Vec<(WeightNo, How)>,
    pub products: Vec<Product>,
    /// How many rows of each table are looked up.
    pub rows: Vec<(WeightNo, u64)>,
    /// The record with the numbers of the words that go in.
    pub words: Option<Address>,
    /// How many tokens go in, and for how many a score is asked. None when there is no such input.
    pub tokens: Option<u32>,
    pub outputs: Option<u32>,
}

/// What came to light when a list was read.
#[derive(Clone, PartialEq, Eq, Default, Debug)]
pub struct News {
    /// The engine has given back the memory that these weights were described in. There is one for each
    /// buffer. When there is any, nothing holds that was known, and the numbers begin again.
    pub gone: Vec<WeightNo>,
    /// Weights that no list has named before, in the order of their numbers.
    pub weights: Vec<Weight>,
    /// The size of the engine's memory of the text, when it was seen.
    pub cache_bytes: Option<u64>,
}

/// One record in a copy of the engine's memory.
#[derive(Clone, Copy)]
struct Record<'a>(&'a [u8]);

impl<'a> Record<'a> {
    fn u32(&self, at: usize) -> u32 {
        u32::from_le_bytes([self.0[at], self.0[at + 1], self.0[at + 2], self.0[at + 3]])
    }

    fn u64(&self, at: usize) -> u64 {
        u64::from(self.u32(at)) | u64::from(self.u32(at + 4)) << 32
    }

    fn address(&self, at: usize) -> Address {
        Address(self.u64(at))
    }

    fn operation(&self) -> u32 {
        self.u32(tensor::OPERATION)
    }

    fn switched_on(&self) -> bool {
        self.u32(tensor::FLAGS) & SWITCHED_ON != 0
    }

    fn sizes(&self) -> [u64; 4] {
        [0, 1, 2, 3].map(|i| self.u64(tensor::SIZES + 8 * i))
    }

    /// All its bytes when no gaps lie between its rows, which holds for every weight: the last
    /// distance times the last size. This needs no table of the types.
    fn size_bytes(&self) -> u64 {
        self.u64(tensor::STRIDES + 24)
            .saturating_mul(self.sizes()[3])
    }

    fn sources(self) -> impl Iterator<Item = Address> + use<'a> {
        (0..tensor::MOST_SOURCES).map(move |i| self.address(tensor::SOURCES + 8 * i))
    }

    fn source(&self, i: usize) -> Address {
        self.address(tensor::SOURCES + 8 * i)
    }

    fn view_of(&self) -> Address {
        self.address(tensor::VIEW_OF)
    }

    fn converted(&self) -> bool {
        self.u64(self.0.len() - tensor::EXTRA_FROM_END) != 0
    }

    fn name(&self) -> &'a [u8] {
        let field = &self.0[tensor::NAME..self.0.len() - tensor::EXTRA_FROM_END];
        &field[..field.iter().position(|b| *b == 0).unwrap_or(field.len())]
    }
}

/// A size out of a record. What does not fit is no size of anything real.
fn small(size: u64) -> u32 {
    u32::try_from(size).unwrap_or(u32::MAX)
}

/// Addresses are far apart, and well spread after one multiplication.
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

/// The record of a weight, as it was.
struct Sample {
    weight: WeightNo,
    at: Address,
    record: Vec<u8>,
}

/// What is known about records outside of the lists.
#[derive(Default)]
struct Known {
    /// The weight that a record is or shows a part of. None for a part of the cache.
    records: HashMap<Address, Option<WeightNo>, BuildHasherDefault<AddressHasher>>,
    /// How many experts each weight holds.
    experts: Vec<u32>,
    /// One weight of each buffer. While their records are unchanged, so are the models.
    samples: Vec<Sample>,
    /// The buffers that hold the cache, and their sizes.
    cache: HashMap<Address, u64>,
    /// The buffers that hold inputs.
    inputs: HashSet<Address>,
}

/// Reads the lists of one engine, and remembers what they name.
pub struct Lists {
    process: Process,
    layout: Layout,
    /// Room for the records as they arrive. It is kept, so that no copy waits for fresh memory.
    room: Vec<u8>,
    known: Known,
}

/// The records of one list, in one piece.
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
        // Written once, so that the memory is there. A list of 48 layers has 1.3 MB.
        Lists {
            process,
            layout,
            room: vec![1; 8 << 20],
            known: Known::default(),
        }
    }

    /// Reads the list at this address. `whole` is asked as soon as there is a copy of it, and says
    /// whether the engine has left the list alone so far. All that follows can take its time,
    /// because the model stays as it is.
    ///
    /// An error means that some of the list could not be read, or makes no sense. That happens when
    /// the engine is writing a new one. What came to light about the model is true all the same.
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
            return Err("the list is empty".into());
        };
        let near = |a: &&Address| **a < *first && first.0 - a.0 < NEAR_BYTES;
        let low = *leafs.iter().filter(near).min().unwrap_or(first);
        let size = usize::try_from(last.0 - low.0)
            .ok()
            .and_then(|s| s.checked_add(bytes));
        let size = size
            .filter(|s| *s <= MOST_BYTES)
            .ok_or("the records do not lie side by side")?;
        if self.room.len() < size {
            self.room.resize(size, 0);
        }
        let mut room = std::mem::take(&mut self.room);
        let read = self.process.read_pieces(&[(low, size)], &mut room[..size]);
        let read = read.map_err(|why| format!("the records of the list: {why}"));
        let list = read.and_then(|()| {
            if !whole() {
                return Err("the engine has begun a new one".into());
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
                .ok_or("an operation lies outside of the list")?;
            // The engine has not prepared a record that has no address yet.
            let sound = record.operation() < self.layout.operations.count;
            let ready = record.address(tensor::DATA) != Address::NONE;
            if sound && ready {
                Ok(record)
            } else {
                Err("an operation is not ready yet")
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

    /// The addresses of the operations of a list and of its inputs.
    fn head(&self, at: Address) -> Result<(Vec<Address>, Vec<Address>), String> {
        let head: [u8; graph::BYTES] = self
            .process
            .read(at)
            .map_err(|why| format!("the head of the list: {why}"))?;
        let head = Record(&head);
        let number = |at: usize| usize::try_from(head.u32(at)).unwrap_or(usize::MAX);
        let (room, n_nodes) = (number(graph::ROOM), number(graph::N_NODES));
        let n_leafs = number(graph::N_LEAFS);
        // The engine clears the head before it does anything else to a list. Every list that is
        // whole has operations and something that they work on.
        let empty = n_nodes == 0 || n_leafs == 0;
        let most = room.min(MOST_RECORDS);
        if empty || n_nodes > most || n_leafs > most {
            return Err(format!(
                "the list claims {n_nodes} operations and {n_leafs} inputs"
            ));
        }
        let read = |at: Address, count: usize| {
            let mut bytes = vec![0; 8 * count];
            self.process
                .read_pieces(&[(at, 8 * count)], &mut bytes)
                .map_err(|why| format!("the addresses in the list: {why}"))?;
            let address = |b: &[u8; 8]| Address(u64::from_le_bytes(*b));
            Ok::<Vec<Address>, String>(bytes.as_chunks().0.iter().map(address).collect())
        };
        Ok((
            read(head.address(graph::NODES), n_nodes)?,
            read(head.address(graph::LEAFS), n_leafs)?,
        ))
    }

    /// What these operations read, and the records outside of the list that are not known yet.
    fn reads(&self, block: &Block<'_>, nodes: &[Record<'_>]) -> (List, Vec<Address>) {
        let operations = &self.layout.operations;
        let (mut list, mut strange) = (List::default(), Vec::new());
        // Which weights have been named so far, one bit for each way.
        let mut named = vec![0_u8; self.known.experts.len()];
        let marked = nodes.iter().any(Record::switched_on);
        for node in nodes {
            let operation = node.operation();
            // The engine skips an operation that is switched off, and one whose result is empty, as
            // in the last layer of a pass in which no token needs an output.
            // ENGINE(llama.cpp b13710): ggml/src/ggml-cpu/ggml-cpu.c ggml_graph_compute_thread,
            // ggml_compute_forward
            let off = marked && !node.switched_on();
            if off || node.sizes().contains(&0) || operations.views.contains(&operation) {
                continue;
            }
            for (i, source) in node.sources().enumerate().filter(|(_, s)| !s.is_none()) {
                // A view inside of the list leads straight to the record that owns the memory.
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

    /// The records of the model can lie right before those of a list, and then the first of the
    /// inputs that are looked for there is a weight.
    fn may_be_weight(&self, inside: &Record<'_>) -> bool {
        let buffer = inside.address(tensor::BUFFER);
        let is_input = buffer.is_none() || self.known.inputs.contains(&buffer);
        inside.operation() == self.layout.operations.none && !is_input
    }

    /// Looks up what these records are, which no operation of the list has made.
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
            // What is no weight can be looked up again. An engine that goes on making caches leaves
            // the records of old ones behind.
            self.known.records.retain(|_, weight| weight.is_some());
            self.known.inputs.clear();
            self.known.cache.clear();
            known = self.known.records.len();
        }
        // A view names the record that it shows a part of.
        for _ in 0..MOST_VIEWS {
            strange.retain(|a| !a.is_none() && !found.contains_key(a));
            strange.sort_unstable();
            strange.dedup();
            if strange.is_empty() {
                break;
            }
            if known + found.len() + strange.len() > MOST_KNOWN {
                return Err("it names more records than any model has".to_owned());
            }
            let read = self
                .records(&strange)
                .map_err(|why| format!("the weights: {why}"))?;
            let records = strange
                .iter()
                .copied()
                .zip(read.chunks_exact(bytes).map(<[u8]>::to_vec));
            found.extend(records);
            strange = found.values().map(|r| Record(r).view_of()).collect();
        }
        let buffers = self
            .buffers(&found)
            .map_err(|why| format!("the buffers of the model: {why}"))?;

        for at in asked {
            let mut base = at;
            // No longer than above: the records of a made-up list can lead in a circle.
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
                // The next list can have something else at this place, but not in this buffer.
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

    /// Gives a number to this record when it is a weight.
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
        // The weights of an adapter lie in a buffer that is not marked, and are known by their names.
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
        let experts = small(record.sizes()[2]);
        self.known.experts.push(experts);
        let is_new = |known: &Sample| Record(&known.record).address(tensor::BUFFER) != buffer;
        if self.known.samples.iter().all(is_new) {
            self.known.samples.push(Sample {
                weight: number,
                at,
                record: bytes.to_vec(),
            });
        }
        news.weights.push(Weight {
            name: String::from_utf8_lossy(name).into_owned(),
            ty: record.u32(tensor::TYPE),
            size_bytes: record.size_bytes(),
            data: record.address(tensor::DATA),
            converted: record.converted(),
            experts,
        });
        Some(number)
    }

    /// An engine can throw a model away and load another one at the same addresses. Then nothing that
    /// is known about addresses holds any more. The answer names the weights that show it.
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
            // One of them lies in memory that is not there any more, and the others may be as they were.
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

    /// Reads whole records, one behind the other. The addresses are in ascending order.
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
            // What lies between two records need not be readable. Each record alone has to be.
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

    /// What the buffers of these records are used for, and how many bytes they have.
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
    use crate::ggml::Operations;

    const NONE: u32 = 0;
    const LOOK_UP: u32 = 1;
    const EXPERTS: u32 = 2;
    const ADD_EXPERTS: u32 = 3;
    const VIEW: u32 = 4;
    const MULTIPLY: u32 = 5;
    /// In the record of a buffer.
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

    /// A record as a test describes it.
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

    /// The memory of an engine. Here it is a part of our own.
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

    /// One weight, and right behind it a list with one operation that multiplies it with the tokens.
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
    fn every_weight_is_named_once_for_each_way_of_reading_it() {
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
        // The list lies away from what it names.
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
            // The table once more, through a view, and as a matrix.
            node(MULTIPLY, one, false, &[part, tokens]),
            node(MULTIPLY, one, false, &[part, tokens]),
            // Three that the engine does not compute.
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
        // The second time nothing is new.
        assert_eq!(lists.read(list, || true), (Ok(expected), News::default()));
    }

    #[test]
    fn a_list_that_is_being_written_is_refused() {
        type Spoil = fn(&mut Small);
        let refused: [(&str, Spoil); 6] = [
            ("the engine has cleared it", |s| s.head(graph::N_NODES, 0)),
            ("without inputs", |s| s.head(graph::N_LEAFS, 0)),
            ("more operations than room", |s| s.head(graph::N_NODES, 65)),
            ("an operation that does not exist", |s| {
                s.of_node(tensor::OPERATION, 6)
            }),
            ("no address yet", |s| s.of_node(tensor::DATA, 0)),
            ("a source that is no memory", |s| {
                s.of_node(tensor::SOURCES, 0x10)
            }),
        ];
        for (what, spoil) in refused {
            let mut small = small_list();
            assert!(lists().read(small.list, || true).0.is_ok());
            spoil(&mut small);
            assert!(lists().read(small.list, || true).0.is_err(), "{what}");
        }
        // It looks right, but the engine has begun a new one before all of it was copied.
        let (list, news) = lists().read(small_list().list, || false);
        assert!(list.is_err() && news == News::default());
    }

    /// Any process can pretend to be an engine, and this one is read with the highest priority.
    #[test]
    fn a_made_up_list_does_no_harm() {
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
        // Two records that are views of each other.
        let one = m.record(&new("one", model, Address::NONE));
        let two = m.record(&new("two", model, one));
        let at = m.place(one) + tensor::VIEW_OF;
        m.write(at, &two.0.to_le_bytes());
        // Buffers of the cache whose sizes do not fit into a number together.
        let of_cache = ["cache_k_l0", "cache_v_l0"].map(|name| new(name, huge, Address::NONE));
        let of_cache = of_cache.map(|new| m.record(&new));
        let cache = m.buffer(1, 0);
        let more = m.record(&new("cache_k_l1", cache, Address::NONE));
        // The list lies far away from all of them, as in every engine.
        m.used += 100 << 10;
        // Numbers of rows that do not fit either.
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

    /// Everything that a list names is looked at and remembered.
    #[test]
    fn a_list_with_more_records_than_a_model_has_is_refused() {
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
        // Together these are too many as well. But none of them is a weight, so the first ones are
        // forgotten.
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

    /// The addresses can be the same for the next model, so only the records themselves tell.
    #[test]
    fn a_model_that_was_replaced_is_forgotten() {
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

    /// An engine with two models gives one of them back. The memory of that one can be gone altogether.
    #[test]
    fn of_two_models_the_one_that_is_gone_is_named() {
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
