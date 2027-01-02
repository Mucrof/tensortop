//! Searches the engine's memory for the tensors of a loaded model.
//!
//! llama.cpp keeps a `ggml_tensor` struct for every weight as long as the model is loaded. The
//! struct contains the name, type and shape of the tensor, which are also in the model file, so a
//! memory scan can find it. That way tensor locations are known even if the engine is idle and
//! there is no compute graph to read them from.
//!
//! Freed memory keeps its old content until it is reused, so a scan can also find structs of a
//! model that has been unloaded. A match only counts if the buffer it points to is still in use and
//! contains the tensor's data, and if it doesn't contradict the other tensors in that buffer.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    fs::File,
    iter,
    sync::atomic::{AtomicBool, Ordering},
};

use crate::{
    allocations::{HeapBlocks, Part, PartKind, split},
    buffer::{Buffer, BufferData},
    ggml::{Layout, USAGE_WEIGHTS},
    memory::{Address, Mapping, Mappings, Process},
    query::resident_ranges,
    raw_struct::{RawTensor, Weight},
    system,
};

/// Maximum amount of engine memory to scan, which takes about 0.2 seconds. The parts that are most
/// likely to contain the tensor structs come first, so the limit only matters if something can't be
/// found.
pub const MAX_SCAN_BYTES: u64 = 256 << 20;
/// llama.cpp allocates a block for the structs of all tensors, with 368 bytes for each. So a larger
/// block contains something else, unless the model has more than 2,800 tensors. If hundreds of saved
/// prompts are in smaller blocks, the structs of such a model can be missed, and the search still
/// counts as complete.
/// ENGINE(llama.cpp b13710): src/llama-model-loader.cpp llama_model_loader::create_tensor
const MAX_STRUCTS_BYTES: u64 = 1 << 20;
/// Maximum size of the `pagemap` entries to read. That covers 128 GiB of address space, for which
/// the kernel needs about a second. Larger mappings contain tensor data, or only reserve address
/// space.
const MAX_PAGEMAP_BYTES: u64 = 256 << 20;
/// Amount of memory to read at once.
pub const CHUNK_BYTES: usize = 4 << 20;
/// ggml allocates tensor structs at multiples of this.
/// ENGINE(llama.cpp b13710): ggml/include/ggml.h GGML_MEM_ALIGN
const STRUCT_ALIGNMENT: usize = 16;

/// Identifies a tensor by its properties in the model file.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct TensorKey {
    pub name: String,
    /// The `ggml_type` number, see [`type_before_repacking`](crate::ggml::type_before_repacking).
    pub ty: u32,
    pub size_bytes: u64,
}

/// The tensors to search for, from all loaded models.
#[derive(Clone, PartialEq, Eq, Default, Debug)]
pub struct SearchRequest {
    /// The search ends once all of these are found.
    pub required: Vec<TensorKey>,
    /// Tensors that llama.cpp doesn't load by default. They are reported if found, but the search
    /// doesn't continue just for them.
    pub optional: Vec<TensorKey>,
    /// Tensors that the engine may have created from several required ones. They are optional too,
    /// and ignored if the engine keeps the structs of the parts.
    pub merged: Vec<TensorKey>,
}

/// The tensors that a search has found.
#[derive(PartialEq, Debug)]
pub struct SearchResult {
    /// Grouped by buffer. A tensor that the engine keeps in two buffers is in both groups.
    pub buffers: Vec<Vec<Weight>>,
    /// False if the search can have missed some, because it has reached a limit.
    pub is_complete: bool,
}

pub struct Searcher<'a> {
    pub process: Process,
    pub layout: Layout,
    pub page_bytes: u64,
    /// The limit for one scan, which is [`MAX_SCAN_BYTES`] except in tests.
    pub max_bytes: u64,
    /// Set on shutdown to cancel a running search.
    pub cancelled: &'a AtomicBool,
}

/// Collects something from the engine's memory, which it gets in chunks.
pub trait Scan {
    /// Size of what it looks for. Consecutive chunks overlap by this many bytes, so that nothing on
    /// their boundary is missed.
    fn overlap_bytes(&self) -> usize;

    fn add_chunk(&mut self, chunk: &[u8]);

    /// Whether the rest of the memory doesn't matter. This is checked after every mapping, or after
    /// each of its parts if it was split.
    fn is_complete(&self) -> bool {
        false
    }
}

impl Searcher<'_> {
    /// Passes the engine's anonymous memory to `scan`, up to a limit. Returns whether everything was
    /// read that can contain tensor structs. If the engine has exited, this is false.
    pub fn read_memory(&self, maps: &Mappings, scan: &mut impl Scan) -> bool {
        let pagemap = match File::open(self.process.file("pagemap")) {
            Ok(pagemap) if !maps.is_empty() => pagemap,
            _ => return false,
        };
        let mut budget_bytes = self.max_bytes;
        let mut buffer = vec![0; CHUNK_BYTES + scan.overlap_bytes()];
        let (parts, with_structs) = self.searchable(maps);
        for (index, part) in parts.into_iter().enumerate() {
            // Only read resident pages. Reading the others would swap them back in.
            let resident = resident_ranges(&pagemap, part, self.page_bytes, self.cancelled);
            let Ok(resident) = resident else {
                return false;
            };
            for (start, end) in resident {
                for at in (start..end).step_by(CHUNK_BYTES) {
                    if budget_bytes == 0 || self.cancelled.load(Ordering::Relaxed) {
                        return with_structs.is_some_and(|count| index >= count);
                    }
                    let count = usize::try_from(end - at).unwrap_or(usize::MAX);
                    let count = count.min(buffer.len());
                    let chunk = &mut buffer[..count];
                    let read = system::read_up_to(self.process.0, part.0.0 + at, chunk);
                    let chunk = &chunk[..read.unwrap_or(0)];
                    budget_bytes = budget_bytes.saturating_sub(chunk.len() as u64);
                    scan.add_chunk(chunk);
                }
            }
            if scan.is_complete() {
                return true;
            }
        }
        with_structs.is_some()
    }

    /// Returns the writable anonymous memory in the order of the scan. Mappings are left out if their
    /// `pagemap` entries exceed the limit.
    ///
    /// The second value is the number of parts after which there are no more tensor structs, because
    /// glibc has allocated each of the others as one block that is too large. It's `None` if a mapping
    /// was left out.
    ///
    /// glibc puts small blocks into the heap of the thread that allocates them. A thread fills
    /// several heaps of 64 MiB one after the other, and llama.cpp allocates the structs when it loads
    /// the model, after the vocabulary, which can take more than one heap. Later the heaps grow with
    /// the prompts that the server saves. So the heaps are scanned in the order in which they were
    /// created, and the small blocks after the first heap of each thread. All other parts follow from
    /// small to large, because the largest ones contain tensor data.
    fn searchable(&self, maps: &Mappings) -> (Vec<(Address, u64)>, Option<usize>) {
        const ENTRY_BYTES: u64 = 8;
        /// A crafted chain of heaps can be endless.
        const MAX_HEAPS: usize = 16;
        let size = |mapping: &Mapping| mapping.end.0 - mapping.start.0;
        let is_heap = |mapping: &Mapping| mapping.path == "[heap]";
        let mut mappings: Vec<&Mapping> = maps
            .iter()
            .filter(|mapping| mapping.writable && mapping.file.is_none())
            .collect();
        mappings.sort_by_key(|mapping| (!is_heap(mapping), size(mapping)));
        let count = mappings.len();
        let mut pagemap_bytes = 0;
        mappings.retain(|mapping| {
            let total = pagemap_bytes + size(mapping) / self.page_bytes * ENTRY_BYTES;
            let fits = total <= MAX_PAGEMAP_BYTES;
            if fits {
                pagemap_bytes = total;
            }
            fits
        });
        let has_all = mappings.len() == count;
        let parts = mappings
            .into_iter()
            .flat_map(|mapping| split(self.process, mapping, self.page_bytes));
        let mut parts: Vec<Part> = parts.collect();
        let previous_of = |part: &Part| match part.kind {
            PartKind::Heap { previous } => Some(previous),
            PartKind::Block | PartKind::Other => None,
        };
        let previous = parts
            .iter()
            .filter_map(|part| Some((part.start, previous_of(part)?)));
        let previous: HashMap<Address, Address> = previous.collect();
        let order = |part: &Part| {
            // 1 for the first heap of a thread, and 0 if this isn't a heap.
            let chain = iter::successors(previous_of(part), |at| previous.get(at).copied());
            let rank = match chain.take(MAX_HEAPS).count() {
                0 if part.bytes < MAX_STRUCTS_BYTES => 1,
                0 => usize::MAX,
                1 => 0,
                number => number,
            };
            (rank, part.bytes, part.start)
        };
        parts.sort_by_cached_key(order);
        let can_contain_structs =
            |part: &Part| part.kind != PartKind::Block || part.bytes < MAX_STRUCTS_BYTES;
        let last = parts.iter().rposition(can_contain_structs);
        let with_structs = has_all.then_some(last.map_or(0, |last| last + 1));
        let parts = parts.into_iter().map(|part| (part.start, part.bytes));
        (parts.collect(), with_structs)
    }

    /// Returns the tensors that were found, or `None` if the search was cancelled.
    pub fn search(&self, request: SearchRequest) -> Option<SearchResult> {
        let maps = self.process.mappings().unwrap_or_default();
        let missing: HashSet<TensorKey> = request.required.into_iter().collect();
        let mut wanted = missing.clone();
        wanted.extend(request.optional);
        // A merged tensor and its parts overlap, and `without_leftovers` would remove all of them.
        if !self.layout.variant.keeps_merged_parts {
            wanted.extend(request.merged);
        }
        let found = self.find_tensors(&maps, Some(Wanted::new(wanted, missing)));
        let cancelled = self.cancelled.load(Ordering::Relaxed);
        (!cancelled).then_some(found)
    }

    /// Returns the tensors of all loaded models, grouped by buffer. If the engine has merged some of
    /// them, only the merged tensor is included.
    pub fn all_tensors(&self, maps: &Mappings) -> Vec<Vec<Weight>> {
        self.find_tensors(maps, None).buffers
    }

    fn find_tensors(&self, maps: &Mappings, wanted: Option<Wanted>) -> SearchResult {
        let mut scan = TensorScan {
            searcher: self,
            maps,
            wanted,
            heap: None,
            buffers: HashMap::new(),
            found: BTreeMap::new(),
        };
        let is_complete = self.read_memory(maps, &mut scan);
        let buffers = scan.found.into_values().map(without_overlaps).collect();
        SearchResult {
            buffers,
            is_complete,
        }
    }
}

/// Removes tensors that overlap others in the same buffer. The struct of a buffer is often
/// allocated at the address of the previous one, and then the tensors of an earlier model seem to
/// be in the new buffer. The live tensors of a buffer never overlap. If two of them do, one is
/// stale. We can't tell which one, so remove both.
fn without_overlaps(weights: BTreeSet<Weight>) -> Vec<Weight> {
    let mut weights: Vec<Weight> = weights.into_iter().collect();
    weights.sort_by_key(|weight| weight.data);
    let mut overlaps = vec![false; weights.len()];
    let (mut end, mut last) = (0, 0);
    for (index, weight) in weights.iter().enumerate() {
        if weight.data.0 < end {
            (overlaps[index], overlaps[last]) = (true, true);
        }
        let own_end = weight.data.0.saturating_add(weight.size_bytes);
        if own_end > end {
            (end, last) = (own_end, index);
        }
    }
    let kept = weights.into_iter().zip(overlaps);
    kept.filter_map(|(weight, overlaps)| (!overlaps).then_some(weight))
        .collect()
}

/// The tensors to search for.
struct Wanted {
    tensors: HashSet<TensorKey>,
    /// The distinct types in `tensors`, for a cheap first check.
    types: Vec<u32>,
    /// Required tensors that have not been found yet.
    missing: HashSet<TensorKey>,
}

impl Wanted {
    fn new(tensors: HashSet<TensorKey>, missing: HashSet<TensorKey>) -> Wanted {
        let types: BTreeSet<u32> = tensors.iter().map(|key| key.ty).collect();
        Wanted {
            tensors,
            types: types.into_iter().collect(),
            missing,
        }
    }
}

/// Collects the structs of weights.
struct TensorScan<'a> {
    searcher: &'a Searcher<'a>,
    maps: &'a Mappings,
    /// `None` to collect all weights.
    wanted: Option<Wanted>,
    /// The heap of the main thread. `None` until a buffer struct was found in it.
    heap: Option<HeapBlocks<'a>>,
    /// The buffers seen so far, or `None` for one that is not a live weight buffer.
    buffers: HashMap<Address, Option<BufferData>>,
    /// The tensors found in each buffer. A set, because the engine can have several copies of the
    /// same struct.
    found: BTreeMap<Address, BTreeSet<Weight>>,
}

impl Scan for TensorScan<'_> {
    fn overlap_bytes(&self) -> usize {
        self.searcher.layout.tensor_bytes
    }

    fn add_chunk(&mut self, chunk: &[u8]) {
        let layout = &self.searcher.layout;
        let (struct_bytes, variant) = (layout.tensor_bytes, layout.variant);
        let offsets = (0..CHUNK_BYTES).step_by(STRUCT_ALIGNMENT);
        let structs = offsets.map_while(|at| chunk.get(at..at + struct_bytes));
        for tensor in structs.map(|bytes| RawTensor::new(bytes, variant)) {
            if self.may_be_weight(&tensor) {
                self.check(&tensor);
            }
        }
    }

    /// A second model can contain a tensor with the same name, type and size. For this reason, the
    /// current part of the memory is always finished.
    fn is_complete(&self) -> bool {
        let wanted = self.wanted.as_ref();
        wanted.is_some_and(|wanted| wanted.missing.is_empty())
    }
}

impl TensorScan<'_> {
    /// Cheap check that rejects nearly everything that is not a weight.
    fn may_be_weight(&self, tensor: &RawTensor<'_>) -> bool {
        let operations = &self.searcher.layout.operations;
        let wanted = self.wanted.as_ref();
        let has_expected_operation = if tensor.view_of().is_none() {
            tensor.operation() == operations.none
        } else {
            // If ik_llama.cpp merges tensors, it loads each of them into a view of the merged one.
            // Both together would count as an overlap.
            wanted.is_some() && operations.views.contains(&tensor.operation())
        };
        has_expected_operation
            && !tensor.buffer().is_none()
            && !tensor.data().is_none()
            && wanted.is_none_or(|wanted| wanted.types.contains(&tensor.ty()))
    }

    /// Returns whether the struct at this address describes a repacked tensor.
    fn is_repacked(&self, tensor: Address) -> bool {
        let layout = &self.searcher.layout;
        let mut bytes = vec![0; layout.tensor_bytes];
        let range = [(tensor, bytes.len())];
        let read = self.searcher.process.read_pieces(&range, &mut bytes);
        read.is_ok() && RawTensor::new(&bytes, layout.variant).is_repacked()
    }

    /// Adds the tensor to `found` if it is wanted and its buffer is live.
    fn check(&mut self, tensor: &RawTensor<'_>) {
        let mut weight = tensor.weight(None);
        let key = TensorKey {
            name: weight.name.clone(),
            ty: weight.ty,
            size_bytes: weight.size_bytes,
        };
        let wanted = self.wanted.as_ref();
        if wanted.is_some_and(|wanted| !wanted.tensors.contains(&key)) {
            return;
        }
        let at = tensor.buffer();
        if !self.buffers.contains_key(&at) {
            let buffer = self.live_weight_buffer(at);
            self.buffers.insert(at, buffer);
        }
        // If the data is outside of the buffer, the tensor struct is a leftover of an earlier model.
        let buffer = self.buffers.get(&at).and_then(Option::as_ref);
        let buffer = buffer.filter(|buffer| buffer.contains(weight.data));
        let Some(memory) = buffer.and_then(|buffer| buffer.memory_of(weight.data)) else {
            return;
        };
        weight.memory = Some(memory);
        // Repacking a merged tensor doesn't change the structs of its views.
        if !tensor.view_of().is_none() {
            weight.is_repacked = self.is_repacked(tensor.view_of());
        }
        if let Some(wanted) = &mut self.wanted {
            wanted.missing.remove(&key);
        }
        self.found.entry(at).or_default().insert(weight);
    }

    /// Returns `None` for buffers without weights and for freed ones. The allocator often overwrites
    /// the function pointers in a freed struct. If it doesn't, the data is no longer mapped, unless it
    /// was on the heap as well. But other mappings can already be in its address range.
    fn live_weight_buffer(&mut self, at: Address) -> Option<BufferData> {
        // ggml allocates these structs on the heap, so an address in a mapped file is stale. Reading
        // it could load a page of the model into RAM.
        let mapping = self.maps.at(at)?;
        if mapping.file.is_some() {
            return None;
        }
        let (process, layout) = (self.searcher.process, &self.searcher.layout);
        let buffer = Buffer::read(process, layout, at).ok()?;
        let is_code = |at: Address| self.maps.at(at).is_some_and(|mapping| mapping.executable);
        let [free_buffer, get_base] = buffer.functions;
        let is_live = (free_buffer.is_none() || is_code(free_buffer)) && is_code(get_base);
        if !is_live || buffer.usage != USAGE_WEIGHTS {
            return None;
        }
        // Without `free_buffer`, the buffer doesn't own its data, which is in a mapped file. With
        // `-thp`, ik_llama.cpp uses huge pages instead. They are listed with an inode as well.
        // ENGINE(llama.cpp b13710): ggml/src/ggml-backend.cpp ggml_backend_cpu_buffer_from_ptr_i
        // ENGINE(ik_llama.cpp 34eb4f67): src/llama-mmap.cpp
        let can_contain_data = |mapping: &Mapping| !free_buffer.is_none() || mapping.file.is_some();
        let data = buffer.data(process, layout).ok()?;
        let is_mapped = data.cpu_range().is_none_or(|range| {
            let mappings = self.maps.containing(range);
            mappings.is_some_and(|mappings| mappings.iter().all(can_contain_data))
        });
        (is_mapped && !self.is_freed(at, mapping)).then_some(data)
    }

    /// Returns whether the allocator says that the struct at this address was freed. That's only known
    /// for the heap of the main thread.
    fn is_freed(&mut self, at: Address, mapping: &Mapping) -> bool {
        if mapping.path != "[heap]" {
            return false;
        }
        if self.heap.is_none() {
            let (searcher, cancelled) = (self.searcher, self.searcher.cancelled);
            let (process, page_bytes) = (searcher.process, searcher.page_bytes);
            self.heap = HeapBlocks::new(process, mapping, page_bytes, cancelled).ok();
        }
        let in_use = self.heap.as_mut().and_then(|heap| heap.is_in_use(at));
        in_use == Some(false)
    }
}

#[cfg(test)]
pub mod tests {
    use std::{
        fmt::Write,
        fs,
        sync::{Mutex, atomic::AtomicU64},
    };

    use super::*;
    use crate::{
        buffer::{
            self,
            tests::{CONTEXT, SIZE, USAGE, VULKAN, layout},
        },
        files::tests::{Directory, Shell},
        ggml::{LLAMA_CPP, Variant, tensor},
        system::{FreshMemory, map_code},
    };

    const PAGE: usize = 4096;
    const TENSOR_BYTES: usize = 336;
    const BUFFER_BYTES: usize = USAGE + 8;
    /// A buffer struct in the data section, which is a private mapping of the program's file.
    static IN_PROGRAM_FILE: [AtomicU64; BUFFER_BYTES / 8] =
        [const { AtomicU64::new(1) }; BUFFER_BYTES / 8];
    /// Like ik_llama.cpp, but with the offsets that these tests use.
    static KEEPS_PARTS: Variant = Variant {
        keeps_merged_parts: true,
        tensor_bytes: TENSOR_BYTES..=TENSOR_BYTES,
        ..LLAMA_CPP
    };
    /// These tests scan the memory of the test process, including memory that another test has just
    /// freed, so they can't run at the same time.
    static SERIAL: Mutex<()> = Mutex::new(());

    pub fn searcher(cancelled: &AtomicBool) -> Searcher<'_> {
        Searcher {
            process: Process::current(),
            layout: layout(),
            page_bytes: PAGE as u64,
            // All tests share the memory of this process, which can be larger than the usual limit.
            max_bytes: u64::MAX,
            cancelled,
        }
    }

    /// Memory of the test process that stands in for the engine's memory.
    struct Memory(FreshMemory);

    impl Memory {
        fn new(pages: usize) -> Memory {
            Memory(FreshMemory::new(pages * PAGE))
        }

        fn address(&self, at: usize) -> Address {
            Address((self.0.as_ptr().addr() + at) as u64)
        }

        fn write(&mut self, at: usize, bytes: &[u8]) {
            self.0[at..at + bytes.len()].copy_from_slice(bytes);
        }

        fn write_u64(&mut self, at: usize, number: u64) {
            self.write(at, &number.to_le_bytes());
        }

        /// Writes the struct of a live weight buffer with this data range.
        fn buffer(&mut self, at: usize, (start, bytes): (Address, u64)) {
            for function in LLAMA_CPP.buffer_functions {
                self.write_u64(at + function, code());
            }
            self.write_u64(at + CONTEXT, start.0);
            self.write_u64(at + SIZE, bytes);
            self.write_u64(at + USAGE, USAGE_WEIGHTS.into());
        }

        /// Writes the struct of a 64-byte tensor.
        fn weight(&mut self, at: usize, name: &str, buffer: Address, data: Address) {
            self.write(at + tensor::TYPE, &12_u32.to_le_bytes());
            self.write_u64(at + tensor::BUFFER, buffer.0);
            for i in 0..4 {
                self.write_u64(at + tensor::SIZES + 8 * i, 1);
                self.write_u64(at + tensor::STRIDES + 8 * i, 64);
            }
            self.write_u64(at + LLAMA_CPP.data, data.0);
            self.write(at + LLAMA_CPP.name_at, name.as_bytes());
        }
    }

    /// The address of a function that doesn't return a constant. Otherwise, the buffer would count as
    /// one of a GPU.
    fn code() -> u64 {
        (names as fn(&[Vec<Weight>]) -> Vec<&str> as *const ()).addr() as u64
    }

    fn keys(names: &[&str]) -> Vec<TensorKey> {
        let key = |name: &&str| TensorKey {
            name: (*name).to_owned(),
            ty: 12,
            size_bytes: 64,
        };
        names.iter().map(key).collect()
    }

    fn search(required: &[&str], optional: &[&str]) -> Vec<Vec<Weight>> {
        let request = SearchRequest {
            required: keys(required),
            optional: keys(optional),
            merged: Vec::new(),
        };
        let found = searcher(&AtomicBool::new(false)).search(request).unwrap();
        assert!(found.is_complete);
        found.buffers
    }

    fn names(found: &[Vec<Weight>]) -> Vec<&str> {
        found
            .iter()
            .flatten()
            .map(|weight| weight.name.as_str())
            .collect()
    }

    #[test]
    fn only_tensors_in_live_weight_buffers_are_found() {
        type Change = fn(&mut Memory, usize);
        // Every case has a page of its own with the tensor struct, its buffer struct and the data.
        const BUFFER: usize = 512;
        const DATA: usize = 1024;
        let _serial = SERIAL.lock();
        let cases: &[(&str, bool, Change)] = &[
            ("unchanged", true, |_, _| {}),
            ("buffer of a mapped file", true, |memory, at| {
                // The code is in a mapping of the program's file.
                memory.write_u64(at + BUFFER, 0);
                memory.write_u64(at + BUFFER + CONTEXT, code());
                memory.write_u64(at + LLAMA_CPP.data, code());
            }),
            ("other memory in place of the file", false, |memory, at| {
                memory.write_u64(at + BUFFER, 0)
            }),
            ("first function is not code", false, |memory, at| {
                memory.write_u64(at + BUFFER, memory.address(at).0)
            }),
            ("second function is not code", false, |memory, at| {
                memory.write_u64(at + BUFFER + 8, memory.address(at).0)
            }),
            ("second function is null", false, |memory, at| {
                memory.write_u64(at + BUFFER + 8, 0)
            }),
            ("buffer is not for weights", false, |memory, at| {
                memory.write_u64(at + BUFFER + USAGE, 0)
            }),
            ("data outside of its buffer", false, |memory, at| {
                memory.write_u64(at + LLAMA_CPP.data, memory.address(at + DATA).0 + 64);
            }),
            ("buffer no longer mapped", false, |memory, at| {
                memory.write_u64(at + LLAMA_CPP.data, 16);
                memory.write_u64(at + BUFFER + CONTEXT, 16);
            }),
            ("buffer partially mapped", false, |memory, at| {
                memory.write_u64(at + BUFFER + SIZE, 1 << 47)
            }),
            ("data is null", false, |memory, at| {
                memory.write_u64(at + LLAMA_CPP.data, 0)
            }),
            ("buffer is null", false, |memory, at| {
                memory.write_u64(at + tensor::BUFFER, 0)
            }),
            ("buffer address is invalid", false, |memory, at| {
                memory.write_u64(at + tensor::BUFFER, 16)
            }),
            ("buffer in a mapped file", false, |memory, at| {
                let (data, usage) = (memory.address(at + DATA).0, USAGE_WEIGHTS.into());
                let fields = [code(), code(), 0, data, 64, usage];
                for (field, value) in IN_PROGRAM_FILE.iter().zip(fields) {
                    field.store(value, Ordering::Relaxed);
                }
                let buffer = IN_PROGRAM_FILE.as_ptr().addr() as u64;
                memory.write_u64(at + tensor::BUFFER, buffer);
            }),
            ("other type", false, |memory, at| {
                memory.write(at + tensor::TYPE, &[8])
            }),
            ("repacked by ik_llama.cpp", true, |memory, at| {
                memory.write(at + tensor::TYPE, &[212])
            }),
            ("other size", false, |memory, at| {
                memory.write_u64(at + tensor::SIZES + 24, 2)
            }),
            ("result of an operation", false, |memory, at| {
                memory.write(at + tensor::OPERATION, &[1])
            }),
            ("view without an operation", false, |memory, at| {
                memory.write_u64(at + LLAMA_CPP.view_of, 16)
            }),
            ("view operation of nothing", false, |memory, at| {
                memory.write(at + tensor::OPERATION, &[2])
            }),
            ("view", true, |memory, at| {
                memory.write_u64(at + LLAMA_CPP.view_of, memory.address(at).0);
                memory.write(at + tensor::OPERATION, &[2]);
            }),
            ("other name", false, |memory, at| {
                memory.write(at + LLAMA_CPP.name_at, b"O")
            }),
        ];
        let mut memory = Memory::new(cases.len());
        for (index, (name, _, change)) in cases.iter().enumerate() {
            let at = index * PAGE;
            let data = memory.address(at + DATA);
            memory.buffer(at + BUFFER, (data, 64));
            memory.weight(at, name, memory.address(at + BUFFER), data);
            change(&mut memory, at);
        }
        let all: Vec<&str> = cases.iter().map(|(name, ..)| *name).collect();
        let expected = cases.iter().filter(|(_, is_found, _)| *is_found);
        let expected: Vec<&str> = expected.map(|(name, ..)| *name).collect();
        assert_eq!(names(&search(&all, &[])), expected);
    }

    /// With Vulkan, the data of a tensor is given as an offset.
    #[test]
    fn tensors_in_gpu_memory_are_found() {
        let _serial = SERIAL.lock();
        let dir = Directory::new("gpu-code");
        let path = dir.0.join("code");
        fs::write(&path, VULKAN).unwrap();
        let get_base = map_code(&File::open(&path).unwrap(), 0, None).unwrap();
        let mut memory = Memory::new(2);
        let (buffer, private) = (memory.address(0), memory.address(PAGE - 8));
        memory.buffer(0, (private, 128));
        memory.write_u64(LLAMA_CPP.buffer_functions[1], get_base.0);
        // The last one is a leftover of a larger model.
        let tensors = [("first", 0x1000), ("second", 0x1040), ("outside", 0x1080)];
        for ((name, data), at) in tensors.into_iter().zip((PAGE..).step_by(TENSOR_BYTES)) {
            memory.weight(at, name, buffer, Address(data));
        }
        let all = tensors.map(|(name, _)| name);
        let found = search(&all, &[]);
        assert_eq!(names(&found), ["first", "second"]);
        let is_offset = |weight: &Weight| weight.memory == Some(buffer::Memory::GpuOffset);
        assert!(found.iter().flatten().all(is_offset));
    }

    /// ik_llama.cpp has merged two tensors, and has repacked the result.
    #[test]
    fn views_of_a_repacked_tensor_are_repacked() {
        const REPACKED: usize = PAGE + TENSOR_BYTES;
        const BUFFER: usize = PAGE - BUFFER_BYTES;
        let _serial = SERIAL.lock();
        let mut memory = Memory::new(2);
        let (buffer, data) = (memory.address(BUFFER), memory.address(0));
        memory.buffer(BUFFER, (data, 128));
        memory.weight(PAGE, "merged", buffer, data);
        memory.weight(REPACKED, "repacked", buffer, data);
        memory.write(REPACKED + tensor::TYPE, &[212]);
        let views = [("plain", PAGE, data), ("fast", REPACKED, data.plus(64))];
        for ((name, of, data), at) in views
            .into_iter()
            .zip((REPACKED..).step_by(TENSOR_BYTES).skip(1))
        {
            memory.weight(at, name, buffer, data);
            memory.write_u64(at + LLAMA_CPP.view_of, memory.address(of).0);
            memory.write(at + tensor::OPERATION, &[2]);
        }
        let found = search(&["plain", "fast"], &[]).remove(0);
        let found: Vec<_> = found
            .iter()
            .map(|weight| (weight.name.as_str(), weight.is_repacked))
            .collect();
        assert_eq!(found, [("plain", false), ("fast", true)]);
    }

    /// ik_llama.cpp keeps the structs of the parts, so they are found instead of the merged tensor.
    #[test]
    fn merged_tensor_is_only_searched_if_its_parts_have_no_structs() {
        // The merged tensor and its first part have the same size here.
        const TENSORS: [(&str, u64); 3] = [("merged", 0), ("part", 0), ("other", 64)];
        let _serial = SERIAL.lock();
        let mut memory = Memory::new(2);
        let (buffer, data) = (memory.address(0), memory.address(512));
        memory.buffer(0, (data, 128));
        let mut found = |variant: &'static Variant, count: usize| {
            let from = TENSORS.len() - count;
            for (index, (name, offset)) in TENSORS.into_iter().enumerate() {
                let at = PAGE + index * TENSOR_BYTES;
                memory.weight(at, name, buffer, data.plus(offset));
                // Remove the struct of the part if the engine doesn't have it.
                let has_struct = index == 0 || index >= from;
                memory.write_u64(at + tensor::BUFFER, if has_struct { buffer.0 } else { 0 });
            }
            let cancelled = AtomicBool::new(false);
            let mut searcher = searcher(&cancelled);
            searcher.layout.variant = variant;
            let request = SearchRequest {
                required: keys(&["part", "other"]),
                merged: keys(&["merged"]),
                ..SearchRequest::default()
            };
            let found = searcher.search(request).unwrap();
            names(&found.buffers)
                .into_iter()
                .map(str::to_owned)
                .collect::<Vec<_>>()
        };
        assert_eq!(found(&LLAMA_CPP, 1), ["merged", "other"]);
        assert_eq!(found(&KEEPS_PARTS, 2), ["part", "other"]);
    }

    /// The engine has loaded models before. The buffer struct of the current one is at the address
    /// of an earlier one, and some of the earlier tensor structs still exist.
    #[test]
    fn leftover_tensors_in_a_reused_buffer_struct_are_skipped() {
        const DATA: usize = 2 * PAGE;
        let _serial = SERIAL.lock();
        let mut memory = Memory::new(3);
        let (buffer, data) = (memory.address(0), memory.address(DATA));
        memory.buffer(0, (data, 1024));
        // Each tensor has 64 bytes.
        let tensors = [
            ("first", data),
            ("unmapped", Address(16)),
            ("overlapped", data.plus(256)),
            ("overlapping", data.plus(288)),
            ("adjacent", data.plus(64)),
        ];
        for ((name, data), at) in tensors.into_iter().zip((PAGE..).step_by(TENSOR_BYTES)) {
            memory.weight(at, name, buffer, data);
        }
        let all = tensors.map(|(name, _)| name);
        assert_eq!(names(&search(&all, &[])), ["first", "adjacent"]);
    }

    #[test]
    fn scan_covers_chunk_boundaries_and_skips_nonresident_pages() {
        const STRUCTS_FROM: usize = 2 * PAGE;
        let _serial = SERIAL.lock();
        let count = 2 * CHUNK_BYTES / TENSOR_BYTES;
        let pages = (STRUCTS_FROM + count * TENSOR_BYTES).div_ceil(PAGE);
        let mut memory = Memory::new(pages);
        let (first, second) = (memory.address(0), memory.address(BUFFER_BYTES));
        // The second page stays untouched, so it must not become resident.
        let full_range = (memory.address(0), (pages * PAGE) as u64);
        memory.buffer(0, full_range);
        memory.buffer(BUFFER_BYTES, full_range);
        let mut name = String::new();
        for index in 0..count {
            let at = STRUCTS_FROM + index * TENSOR_BYTES;
            name.clear();
            write!(name, "tensor {index}").unwrap();
            let buffer = if index % 3 == 0 { second } else { first };
            memory.weight(at, &name, buffer, memory.address(at));
        }
        // A duplicate struct must be reported once.
        let data = memory.address(STRUCTS_FROM + 7 * TENSOR_BYTES);
        memory.weight(1024, "tensor 7", first, data);

        let all: Vec<String> = (0..count).map(|index| format!("tensor {index}")).collect();
        let all: Vec<&str> = all.iter().map(String::as_str).collect();
        let found = search(&all, &[]);
        let counts: Vec<usize> = found.iter().map(Vec::len).collect();
        assert_eq!(counts, [count - count.div_ceil(3), count.div_ceil(3)]);
        let pagemap = File::open("/proc/self/pagemap").unwrap();
        let start = (memory.address(0), 3 * PAGE as u64);
        let resident =
            resident_ranges(&pagemap, start, PAGE as u64, &AtomicBool::new(false)).unwrap();
        assert_eq!(
            resident,
            [(0, PAGE as u64), (2 * PAGE as u64, 3 * PAGE as u64)]
        );
    }

    #[test]
    fn search_ends_once_all_required_tensors_are_found() {
        const FENCES: [usize; 2] = [0, 3 * PAGE];
        const NEAR: usize = PAGE;
        const FAR: usize = 4 * PAGE;
        const DATA: usize = 1024;
        let _serial = SERIAL.lock();
        let mut memory = Memory::new(1000);
        for (at, name) in [(NEAR, "near"), (FAR, "far")] {
            let data = memory.address(at + DATA);
            memory.buffer(at + 512, (data, 64));
            memory.weight(at, name, memory.address(at + 512), data);
        }
        // Two read-only pages split the memory into a small mapping, which is scanned early, and a
        // large one.
        for at in FENCES {
            system::make_read_only(memory.address(at), PAGE).unwrap();
        }
        assert_eq!(names(&search(&["near"], &["far"])), ["near"]);
        assert_eq!(names(&search(&["near", "far"], &[])), ["near", "far"]);
        assert_eq!(names(&search(&["far"], &["near"])), ["near", "far"]);
    }

    /// A server has saved many prompts, in blocks of 2 MiB and in the heaps.
    #[test]
    fn heaps_are_scanned_in_the_order_of_their_creation() {
        const HEAP: u64 = 64 << 20;
        const IS_MMAPPED: u64 = 2;
        let mut memory = FreshMemory::new(usize::try_from(5 * HEAP).unwrap());
        let start = memory.as_ptr().addr() as u64;
        let end = start + 5 * HEAP;
        let first = start.next_multiple_of(HEAP);
        // The kernel usually places a new heap below the earlier ones.
        let (second, third) = (first + 2 * HEAP, first + HEAP);
        let blocks = first + 3 * HEAP;
        let (saved, small) = (2 << 20, PAGE as u64);
        let headers = [
            (first, [first + 48, 0, HEAP, HEAP]),
            (second, [first + 48, first, HEAP, HEAP]),
            (third, [first + 48, second, HEAP, HEAP]),
            (blocks, [0, saved | IS_MMAPPED, 1, 1]),
            (blocks + saved, [0, small | IS_MMAPPED, 1, 1]),
        ];
        for (at, words) in headers {
            let at = usize::try_from(at - start).unwrap();
            memory[at..at + 32].copy_from_slice(words.map(u64::to_le_bytes).as_flattened());
        }
        // The heap of the main thread is never read here.
        const MAIN: u64 = 0x1000;
        let maps = Mappings::parse(&format!(
            "{MAIN:x}-{:x} rw-p 00000000 00:00 0                          [heap]\n\
             {first:x}-{end:x} rw-p 00000000 00:00 0 \n",
            MAIN + HEAP + 4096
        ));
        let cancelled = AtomicBool::new(false);
        let (parts, _) = searcher(&cancelled).searchable(&maps);
        let starts: Vec<u64> = parts.iter().map(|(start, _)| start.0).collect();
        let rest = blocks + saved + small;
        let expected = [
            first,
            MAIN,
            blocks + saved,
            MAIN + HEAP,
            second,
            third,
            blocks,
            rest,
        ];
        let expected = expected.into_iter().filter(|at| *at < end);
        assert_eq!(starts, expected.collect::<Vec<_>>());
    }

    #[test]
    fn heap_is_scanned_first_then_mappings_up_to_a_total_size() {
        let maps = Mappings::parse(
            "100000-200000 rw-p 00000000 00:00 0 \n\
             300000-301000 r--p 00000000 00:00 0 \n\
             400000-402000 rw-p 00000000 00:00 0 \n\
             500000-900000 rw-p 00000000 00:00 0                          [heap]\n\
             a00000-a01000 rw-s 00000000 08:01 1234                       /a file\n\
             b00000-b01000 rw-p 00000000 00:00 0                          [stack]\n\
             10000000000-50000000000 rw-p 00000000 00:00 0 \n",
        );
        // The last mapping has 4 TiB, so reading its `pagemap` entries would take half a minute.
        let cancelled = AtomicBool::new(false);
        let (parts, with_structs) = searcher(&cancelled).searchable(&maps);
        let starts: Vec<u64> = parts.iter().map(|(start, _)| start.0).collect();
        assert_eq!(starts, [0x50_0000, 0xb0_0000, 0x40_0000, 0x10_0000]);
        assert_eq!(with_structs, None);
    }

    #[test]
    fn merged_allocations_are_scanned_from_small_to_large() {
        // Two blocks for which glibc would create a mapping. Each one begins with its size and a
        // flag.
        const IS_MMAPPED: usize = 2;
        let mut memory = FreshMemory::new(8 * PAGE);
        for (page, pages) in [(0, 6), (6, 2)] {
            let header = (pages * PAGE) | IS_MMAPPED;
            memory[page * PAGE + 8..][..8].copy_from_slice(&header.to_le_bytes());
        }
        let range = memory.as_ptr_range();
        let (start, end) = (range.start.addr(), range.end.addr());
        let maps = Mappings::parse(&format!("{start:x}-{end:x} rw-p 00000000 00:00 0 \n"));
        let cancelled = AtomicBool::new(false);
        let part = |page, pages| (Address((start + page * PAGE) as u64), (pages * PAGE) as u64);
        let (parts, _) = searcher(&cancelled).searchable(&maps);
        assert_eq!(parts, [part(6, 2), part(0, 6)]);
    }

    #[test]
    fn search_is_incomplete_if_the_engine_exits() {
        struct Killer(Shell);
        impl Scan for Killer {
            fn overlap_bytes(&self) -> usize {
                0
            }

            fn add_chunk(&mut self, _: &[u8]) {
                self.0.end();
            }
        }
        let engine = Shell::new(&[]);
        let cancelled = AtomicBool::new(false);
        let searcher = Searcher {
            process: engine.process(),
            ..searcher(&cancelled)
        };
        let maps = searcher.process.mappings().unwrap();
        let (parts, _) = searcher.searchable(&maps);
        assert!(parts.len() > 1);
        assert!(!searcher.read_memory(&maps, &mut Killer(engine)));
    }

    /// A copied model is usually larger than the limit, so the search can't read all of it. But the
    /// structs aren't in the blocks that glibc has allocated for the weights.
    #[test]
    fn limit_only_matters_if_the_rest_can_contain_structs() {
        struct Nothing;
        impl Scan for Nothing {
            fn overlap_bytes(&self) -> usize {
                0
            }

            fn add_chunk(&mut self, _: &[u8]) {}
        }
        const IS_MMAPPED: usize = 2;
        // One chunk is read before the limit is checked.
        let bytes = CHUNK_BYTES + PAGE;
        let mut memory = FreshMemory::new(bytes);
        // Make all pages resident.
        memory.fill(0);
        let start = memory.as_ptr().addr();
        let end = start + bytes;
        let maps = Mappings::parse(&format!("{start:x}-{end:x} rw-p 00000000 00:00 0 \n"));
        let cancelled = AtomicBool::new(false);
        let searcher = Searcher {
            max_bytes: CHUNK_BYTES as u64,
            ..searcher(&cancelled)
        };
        assert!(!searcher.read_memory(&maps, &mut Nothing));
        memory[8..16].copy_from_slice(&(bytes | IS_MMAPPED).to_le_bytes());
        assert!(searcher.read_memory(&maps, &mut Nothing));
    }

    #[test]
    fn cancelled_search_returns_none() {
        let cancelled = AtomicBool::new(true);
        let request = SearchRequest::default();
        assert_eq!(searcher(&cancelled).search(request), None);
    }
}
