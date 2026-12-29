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
    mem,
    ops::Range,
    sync::atomic::{AtomicBool, Ordering},
};

use crate::{
    ggml::{Layout, USAGE_WEIGHTS},
    memory::{Address, Mapping, Mappings, Process},
    query::resident_ranges,
    raw_struct::{RawStruct, RawTensor, Weight},
    system,
};

/// Maximum amount of engine memory to scan. The heap is scanned first, and llama.cpp's tensor
/// structs are near its start, so the limit only matters if a tensor can't be found.
const MAX_SCAN_BYTES: u64 = 256 << 20;
/// Maximum size of the `pagemap` entries to read. That covers 128 GiB of address space, for which
/// the kernel needs about a second. Larger mappings contain tensor data, or only reserve address
/// space.
const MAX_PAGEMAP_BYTES: u64 = 256 << 20;
/// Amount of memory to read at once.
const CHUNK_BYTES: usize = 4 << 20;
/// ggml allocates tensor structs at multiples of this.
/// ENGINE(llama.cpp b13710): ggml/include/ggml.h GGML_MEM_ALIGN
const STRUCT_ALIGNMENT: usize = 16;
/// The context pointer of a buffer is stored right before its size. For a CPU buffer, the context
/// is the address of the buffer's data.
/// ENGINE(llama.cpp b13710): ggml/src/ggml-backend.cpp ggml_backend_cpu_buffer_get_base
const CONTEXT_BEFORE_SIZE: usize = 8;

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

pub struct Searcher<'a> {
    pub process: Process,
    pub layout: Layout,
    pub page_bytes: u64,
    /// Set on shutdown to cancel a running search.
    pub cancelled: &'a AtomicBool,
}

impl Searcher<'_> {
    /// Returns the tensors that were found, grouped by buffer. A tensor that the engine keeps in
    /// two buffers is in both groups. Returns `None` if the search was cancelled.
    pub fn search(&self, request: SearchRequest) -> Option<Vec<Vec<Weight>>> {
        let pagemap = File::open(self.process.file("pagemap"));
        let (Ok(maps), Ok(pagemap)) = (self.process.mappings(), pagemap) else {
            return Some(Vec::new());
        };
        let missing: HashSet<TensorKey> = request.required.into_iter().collect();
        let mut wanted = missing.clone();
        wanted.extend(request.optional);
        // A merged tensor and its parts overlap, and `without_leftovers` would remove all of them.
        if !self.layout.variant.keeps_merged_parts {
            wanted.extend(request.merged);
        }
        let types: BTreeSet<u32> = wanted.iter().map(|key| key.ty).collect();
        let mut scan = Scan {
            searcher: self,
            maps: &maps,
            wanted,
            types: types.into_iter().collect(),
            missing,
            buffers: HashMap::new(),
            found: BTreeMap::new(),
            budget_bytes: MAX_SCAN_BYTES,
            scratch: vec![0; CHUNK_BYTES + self.layout.tensor_bytes],
        };
        for mapping in searchable(&maps, self.page_bytes) {
            // Only read resident pages. Reading the others would swap them back in.
            let size = mapping.end.0 - mapping.start.0;
            let full_range = (mapping.start, size);
            let resident = resident_ranges(&pagemap, full_range, self.page_bytes, self.cancelled);
            for (start, end) in resident.unwrap_or_default() {
                scan.read(mapping.start.0 + start..mapping.start.0 + end);
            }
            // Finish the current mapping even if nothing is missing. A second model can contain a
            // tensor with the same name, type and size.
            if scan.missing.is_empty() || scan.should_stop() {
                break;
            }
        }
        let cancelled = self.cancelled.load(Ordering::Relaxed);
        let found = scan.found.into_values();
        (!cancelled).then(|| {
            found
                .map(|weights| without_leftovers(weights, &maps))
                .collect()
        })
    }
}

/// Removes the tensors of an earlier load from those that were found in a buffer. The struct of a
/// buffer is often allocated at the address of the previous one, and then the old tensors seem to
/// be in the new buffer.
fn without_leftovers(weights: BTreeSet<Weight>, maps: &Mappings) -> Vec<Weight> {
    let mut weights: Vec<Weight> = weights.into_iter().collect();
    // Of a buffer in CPU memory, all tensors are mapped. Of a GPU buffer, none are.
    let is_mapped = |weight: &Weight| maps.at(weight.data).is_some();
    if weights.iter().any(is_mapped) {
        weights.retain(is_mapped);
    }
    // The tensors of a buffer don't overlap. If two of them do, one is stale. We can't tell which
    // one, so remove both.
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

/// Writable anonymous mappings: the heap first, then the others from small to large. The largest
/// ones contain tensor data and are the least likely to contain structs. They are left out if their
/// `pagemap` entries exceed the limit.
fn searchable(maps: &Mappings, page_bytes: u64) -> Vec<&Mapping> {
    const ENTRY_BYTES: u64 = 8;
    let size = |mapping: &Mapping| mapping.end.0 - mapping.start.0;
    let mut found: Vec<&Mapping> = maps
        .iter()
        .filter(|mapping| mapping.writable && mapping.file.is_none())
        .collect();
    found.sort_by_key(|mapping| (mapping.path != "[heap]", size(mapping)));
    let mut pagemap_bytes = 0;
    found.retain(|mapping| {
        let total = pagemap_bytes + size(mapping) / page_bytes * ENTRY_BYTES;
        let fits = total <= MAX_PAGEMAP_BYTES;
        if fits {
            pagemap_bytes = total;
        }
        fits
    });
    found
}

struct Scan<'a> {
    searcher: &'a Searcher<'a>,
    maps: &'a Mappings,
    wanted: HashSet<TensorKey>,
    /// The distinct types in `wanted`, for a cheap first check.
    types: Vec<u32>,
    /// Required tensors that have not been found yet.
    missing: HashSet<TensorKey>,
    /// Address range of each buffer seen so far, or `None` if the buffer is not a live weight
    /// buffer.
    buffers: HashMap<Address, Option<Range<u64>>>,
    /// The tensors found in each buffer. A set, because the engine can have several copies of the
    /// same struct.
    found: BTreeMap<Address, BTreeSet<Weight>>,
    budget_bytes: u64,
    scratch: Vec<u8>,
}

impl Scan<'_> {
    fn should_stop(&self) -> bool {
        self.budget_bytes == 0 || self.searcher.cancelled.load(Ordering::Relaxed)
    }

    /// Scans a range of resident memory for tensor structs.
    fn read(&mut self, range: Range<u64>) {
        let layout = &self.searcher.layout;
        let (struct_bytes, variant) = (layout.tensor_bytes, layout.variant);
        let mut scratch = mem::take(&mut self.scratch);
        for start in range.clone().step_by(CHUNK_BYTES) {
            if self.should_stop() {
                break;
            }
            // Chunks overlap by one struct, so that one on the boundary is not missed.
            let count = usize::try_from(range.end - start).unwrap_or(usize::MAX);
            let buffer = &mut scratch[..count.min(CHUNK_BYTES + struct_bytes)];
            let read = system::read_up_to(self.searcher.process.0, start, buffer);
            let bytes = &buffer[..read.unwrap_or(0)];
            self.budget_bytes = self.budget_bytes.saturating_sub(bytes.len() as u64);
            let offsets = (0..CHUNK_BYTES).step_by(STRUCT_ALIGNMENT);
            let structs = offsets.map_while(|at| bytes.get(at..at + struct_bytes));
            for tensor in structs.map(|bytes| RawTensor::new(bytes, variant)) {
                if self.may_be_weight(&tensor) {
                    self.check(&tensor);
                }
            }
        }
        self.scratch = scratch;
    }

    /// Cheap check that rejects nearly everything that is not a weight.
    fn may_be_weight(&self, tensor: &RawTensor<'_>) -> bool {
        let operations = &self.searcher.layout.operations;
        let has_expected_operation = if tensor.view_of().is_none() {
            tensor.operation() == operations.none
        } else {
            // If ik_llama.cpp merges tensors, it loads each of them into a view of the merged one.
            operations.views.contains(&tensor.operation())
        };
        has_expected_operation
            && !tensor.buffer().is_none()
            && !tensor.data().is_none()
            && self.types.contains(&tensor.ty())
    }

    /// Returns whether the struct at this address describes a repacked tensor.
    fn is_repacked(&self, tensor: Address) -> bool {
        let layout = &self.searcher.layout;
        let mut bytes = vec![0; layout.tensor_bytes];
        let range = [(tensor, bytes.len())];
        let read = self.searcher.process.read_pieces(&range, &mut bytes);
        read.is_ok() && RawTensor::new(&bytes, layout.variant).is_repacked()
    }

    /// Adds the tensor to `found` if it is one of the wanted ones and its buffer is live.
    fn check(&mut self, tensor: &RawTensor<'_>) {
        let mut weight = tensor.weight();
        let key = TensorKey {
            name: weight.name.clone(),
            ty: weight.ty,
            size_bytes: weight.size_bytes,
        };
        if !self.wanted.contains(&key) {
            return;
        }
        let buffer = tensor.buffer();
        let known = self.buffers.get(&buffer).cloned();
        let range = known.unwrap_or_else(|| {
            let range = self.buffer_range(buffer);
            self.buffers.insert(buffer, range.clone());
            range
        });
        // CPU buffers must contain the data. For GPU buffers the context is not an address, and the
        // data isn't mapped into the process. Data inside a buffer that is no longer mapped is
        // stale.
        let is_mapped = self.maps.at(weight.data).is_some();
        if range.is_some_and(|range| range.contains(&weight.data.0) == is_mapped) {
            // Repacking a merged tensor doesn't change the structs of its views.
            if !tensor.view_of().is_none() {
                weight.is_repacked = self.is_repacked(tensor.view_of());
            }
            self.missing.remove(&key);
            self.found.entry(buffer).or_default().insert(weight);
        }
    }

    /// Returns the address range of a weight buffer. Returns `None` for other buffers and for freed
    /// ones, whose function pointers have usually been overwritten.
    fn buffer_range(&self, buffer: Address) -> Option<Range<u64>> {
        // ggml allocates these structs on the heap, so an address in a mapped file is stale. Reading
        // it could load a page of the model into RAM.
        if self.maps.at(buffer)?.file.is_some() {
            return None;
        }
        let layout = &self.searcher.layout;
        let size = layout.buffer_size;
        let context = size.checked_sub(CONTEXT_BEFORE_SIZE)?;
        let mut bytes = vec![0; layout.buffer_usage.max(size) + 8];
        let full_range = [(buffer, bytes.len())];
        self.searcher
            .process
            .read_pieces(&full_range, &mut bytes)
            .ok()?;
        let fields = RawStruct(&bytes);
        let is_code = |at: Address| self.maps.at(at).is_some_and(|mapping| mapping.executable);
        let functions = layout.variant.buffer_functions;
        let [free_buffer, get_base] = functions.map(|at| fields.address(at));
        let is_live = (free_buffer.is_none() || is_code(free_buffer)) && is_code(get_base);
        let has_weights = fields.u32(layout.buffer_usage) == USAGE_WEIGHTS;
        let start = fields.u64(context);
        let end = start.saturating_add(fields.u64(size));
        (is_live && has_weights).then_some(start..end)
    }
}

#[cfg(test)]
mod tests {
    use std::{
        fmt::Write,
        sync::{Mutex, atomic::AtomicU64},
    };

    use super::*;
    use crate::{
        ggml::{LLAMA_CPP, Operations, Variant, tensor},
        system::FreshMemory,
    };

    const PAGE: usize = 4096;
    const TENSOR_BYTES: usize = 336;
    // Field offsets in the fake buffer struct.
    const CONTEXT: usize = 16;
    const SIZE: usize = 24;
    const USAGE: usize = 32;
    const BUFFER_BYTES: usize = 48;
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

    fn searcher(cancelled: &AtomicBool) -> Searcher<'_> {
        let operations = Operations {
            count: 3,
            none: 0,
            get_rows: 1,
            mul_mat_id: 1,
            add_id: None,
            moe_up_gate: None,
            views: vec![2],
        };
        Searcher {
            process: Process::current(),
            layout: Layout {
                variant: &LLAMA_CPP,
                tensor_bytes: TENSOR_BYTES,
                buffer_usage: USAGE,
                buffer_size: SIZE,
                operations,
                version: None,
            },
            page_bytes: PAGE as u64,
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

    /// An address in executable memory.
    fn code() -> u64 {
        (code as fn() -> u64 as *const ()).addr() as u64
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
        searcher(&AtomicBool::new(false)).search(request).unwrap()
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
            ("first function is null", true, |memory, at| {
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
            ("data on a GPU", true, |memory, at| {
                memory.write_u64(at + LLAMA_CPP.data, 16)
            }),
            ("buffer no longer mapped", false, |memory, at| {
                memory.write_u64(at + LLAMA_CPP.data, 16);
                memory.write_u64(at + BUFFER + CONTEXT, 16);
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
                let fields = [code(), code(), data, 64, usage];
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
            names(&found)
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
        let starts: Vec<u64> = searchable(&maps, PAGE as u64)
            .iter()
            .map(|mapping| mapping.start.0)
            .collect();
        assert_eq!(starts, [0x50_0000, 0xb0_0000, 0x40_0000, 0x10_0000]);
    }

    #[test]
    fn cancelled_search_returns_none() {
        let cancelled = AtomicBool::new(true);
        let request = SearchRequest::default();
        assert_eq!(searcher(&cancelled).search(request), None);
    }
}
