//! Splits a mapping into the parts that the engine has allocated separately.
//!
//! The kernel merges neighboring anonymous mappings. So the tensor structs of an engine can be in
//! the same mapping as gigabytes of tensor data, which would take too long to search. glibc stores
//! the size of everything that it maps at its start, so such a mapping can be split again.

use crate::memory::{Address, Mapping, Process};

/// Maximum size of the heap that glibc creates for a thread. Its address is a multiple of this.
/// GLIBC(2.31, 2.43): malloc/arena.c HEAP_MAX_SIZE
const HEAP_BYTES: u64 = 64 << 20;
/// A mapping isn't split into more parts than this. The rest of it is returned as one part. By
/// default, llama.cpp's server saves up to 8 GiB of earlier prompts, each in a separate block.
/// ENGINE(llama.cpp b13710): common/common.h common_params::cache_ram_mib
const MAX_PARTS: usize = 10_000;

/// A part of a mapping.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Part {
    pub start: Address,
    pub bytes: u64,
    pub kind: PartKind,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PartKind {
    /// A heap. `previous` is the one that glibc has created before it for the same threads, if any.
    Heap {
        previous: Address,
    },
    /// A single large block that glibc has allocated.
    Block,
    Other,
}

/// Returns the parts of a mapping. Neighboring parts that weren't allocated by glibc are returned as
/// one.
pub fn split(process: Process, mapping: &Mapping, page_bytes: u64) -> Vec<Part> {
    if mapping.path == "[heap]" {
        return split_main_heap(mapping, page_bytes);
    }
    let unknown_part = |from: u64, to: u64| Part {
        start: Address(from),
        bytes: to - from,
        kind: PartKind::Other,
    };
    let mut parts = Vec::new();
    let end = mapping.end.0;
    let (mut at, mut unknown) = (mapping.start.0, mapping.start.0);
    while at < end && parts.len() < MAX_PARTS {
        let Some(mut found) = allocation(process, Address(at), page_bytes) else {
            at = (at + 1).next_multiple_of(HEAP_BYTES);
            continue;
        };
        if unknown < at {
            parts.push(unknown_part(unknown, at));
        }
        found.bytes = found.bytes.min(end - at);
        parts.push(found);
        at += found.bytes;
        unknown = at;
    }
    if unknown < end {
        parts.push(unknown_part(unknown, end));
    }
    parts
}

/// The heap of the main thread has no header and grows without a limit. This divides it into parts
/// that look like the heaps of another thread. They overlap by a page, so that nothing on their
/// boundary is missed.
fn split_main_heap(mapping: &Mapping, page_bytes: u64) -> Vec<Part> {
    let starts = (mapping.start.0..mapping.end.0).step_by(HEAP_BYTES as usize);
    let part = |start: u64| Part {
        start: Address(start),
        bytes: (mapping.end.0 - start).min(HEAP_BYTES + page_bytes),
        kind: PartKind::Heap {
            previous: match start == mapping.start.0 {
                true => Address::NONE,
                false => Address(start - HEAP_BYTES),
            },
        },
    };
    starts.map(part).collect()
}

/// Returns what glibc has mapped at this address: a single large block or the heap of a thread.
/// Returns `None` if it's neither of them.
fn allocation(process: Process, at: Address, page_bytes: u64) -> Option<Part> {
    let word = |index: u64| process.u64(at.plus(index * 8)).ok();
    let is_valid = |bytes: u64| bytes > 0 && bytes.is_multiple_of(page_bytes);

    // A large block begins with its offset in the mapping, which is 0, and its size. Since 2.43,
    // the lowest bit of the offset is set if the block uses huge pages, and the size doesn't
    // include these two fields.
    // GLIBC(2.31, 2.43): malloc/malloc.c struct malloc_chunk, sysmalloc_mmap
    const FLAGS: u64 = 7;
    const IS_MMAPPED: u64 = 2;
    let (offset, size) = (word(0)?, word(1)?);
    if offset <= 1 && size & FLAGS == IS_MMAPPED {
        let bytes = size & !FLAGS;
        let possible = [bytes, bytes.saturating_add(16)];
        return Some(Part {
            start: at,
            bytes: possible.into_iter().find(|bytes| is_valid(*bytes))?,
            kind: PartKind::Block,
        });
    }

    // The heap of a thread begins with the address of its arena, the address of the previous heap
    // in this arena, the used size and the accessible size.
    // GLIBC(2.31, 2.43): malloc/arena.c heap_info
    let (arena, previous, used, accessible) = (offset, size, word(2)?, word(3)?);
    let is_heap = at.0.is_multiple_of(HEAP_BYTES)
        && arena != 0
        && previous.is_multiple_of(HEAP_BYTES)
        && used <= accessible
        && accessible <= HEAP_BYTES
        && is_valid(accessible);
    is_heap.then_some(Part {
        start: at,
        bytes: accessible,
        kind: PartKind::Heap {
            previous: Address(previous),
        },
    })
}

#[cfg(test)]
mod tests {
    use std::thread;

    use super::*;
    use crate::system::FreshMemory;

    const PAGE: u64 = 4096;

    fn allocated(at: u64) -> Option<Part> {
        allocation(Process::current(), Address(at), PAGE)
    }

    fn address_of<T>(memory: &[T]) -> u64 {
        u64::try_from(memory.as_ptr().addr()).unwrap()
    }

    /// This test uses the allocator of this system, so it fails if its glibc has another layout.
    #[test]
    fn memory_from_glibc_is_recognized() {
        // glibc always creates a mapping for a block of this size.
        // GLIBC(2.31, 2.43): malloc/malloc.c DEFAULT_MMAP_THRESHOLD_MAX
        const LARGE: u64 = 32 << 20;
        let block = vec![1_u8; usize::try_from(LARGE).unwrap()];
        let start = address_of(&block) / PAGE * PAGE;
        let expected = Part {
            start: Address(start),
            bytes: LARGE + PAGE,
            kind: PartKind::Block,
        };
        assert_eq!(allocated(start), Some(expected));
        assert_eq!(allocated(start + PAGE), None);

        // The main thread is the only one that uses the main heap.
        let small = thread::spawn(|| vec![1_u8; 100]).join().unwrap();
        let start = address_of(&small) / HEAP_BYTES * HEAP_BYTES;
        let heap = allocated(start).unwrap();
        assert!((start..start + heap.bytes).contains(&address_of(&small)));
        let previous = Address::NONE;
        assert_eq!(heap.kind, PartKind::Heap { previous });
    }

    fn split_mapping(start: u64, bytes: u64, path: &str) -> Vec<Part> {
        let mapping = Mapping {
            start: Address(start),
            end: Address(start + bytes),
            writable: true,
            executable: false,
            offset_bytes: 0,
            file: None,
            path: path.to_owned(),
        };
        split(Process::current(), &mapping, PAGE)
    }

    fn split_memory(memory: &[u8]) -> Vec<Part> {
        split_mapping(address_of(memory), memory.len() as u64, "")
    }

    #[test]
    fn merged_mapping_is_split() {
        let mut memory = FreshMemory::new(usize::try_from(4 * HEAP_BYTES).unwrap());
        let start = address_of(&memory);
        let mut write = |at: u64, words: [u64; 4]| {
            let at = usize::try_from(at - start).unwrap();
            memory[at..at + 32].copy_from_slice(words.map(u64::to_le_bytes).as_flattened());
        };
        // Two blocks of different versions of glibc, something else, the second heap of a thread and
        // something else.
        let heap = (start + HEAP_BYTES).next_multiple_of(HEAP_BYTES);
        write(start, [0, (70 * PAGE) | 2, 1, 1]);
        write(start + 70 * PAGE, [0, (3 * PAGE - 16) | 2, 1, 1]);
        write(heap, [heap + 48, HEAP_BYTES, 5 * PAGE, 6 * PAGE]);
        let starts = [
            start,
            start + 70 * PAGE,
            start + 73 * PAGE,
            heap,
            heap + 6 * PAGE,
            start + 4 * HEAP_BYTES,
        ];
        let previous = Address(HEAP_BYTES);
        let kinds = [
            PartKind::Block,
            PartKind::Block,
            PartKind::Other,
            PartKind::Heap { previous },
            PartKind::Other,
        ];
        let expected = starts.windows(2).zip(kinds).map(|(w, kind)| Part {
            start: Address(w[0]),
            bytes: w[1] - w[0],
            kind,
        });
        assert_eq!(split_memory(&memory), expected.collect::<Vec<_>>());
    }

    #[test]
    fn main_heap_is_divided_like_the_heaps_of_a_thread() {
        const START: u64 = 0x5555_0000_1000;
        let parts = split_mapping(START, 2 * HEAP_BYTES + 3 * PAGE, "[heap]");
        let parts = parts.iter().map(|part| {
            let PartKind::Heap { previous } = part.kind else {
                panic!("{part:?}")
            };
            (part.start.0, part.bytes, previous.0)
        });
        let (second, third) = (START + HEAP_BYTES, START + 2 * HEAP_BYTES);
        let expected = [
            (START, HEAP_BYTES + PAGE, 0),
            (second, HEAP_BYTES + PAGE, START),
            (third, 3 * PAGE, second),
        ];
        assert_eq!(parts.collect::<Vec<_>>(), expected);
    }

    #[test]
    fn number_of_parts_is_limited() {
        let page = usize::try_from(PAGE).unwrap();
        let mut memory = FreshMemory::new((MAX_PARTS + 10) * page);
        for block in memory.chunks_mut(page) {
            block[8..16].copy_from_slice(&(PAGE | 2).to_le_bytes());
        }
        let parts = split_memory(&memory);
        assert_eq!(parts.len(), MAX_PARTS + 1);
        assert_eq!(parts[MAX_PARTS].bytes, 10 * PAGE);
    }
}
