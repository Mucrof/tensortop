//! Splits a mapping into the parts that the engine has allocated separately.
//!
//! The kernel merges neighboring anonymous mappings. So the tensor structs of an engine can be in
//! the same mapping as gigabytes of tensor data, which would take too long to search. glibc stores
//! the size of everything that it maps at its start, so such a mapping can be split again.

use crate::memory::{Address, Mapping, Process};

/// Maximum size of the heap that glibc creates for a thread. Its address is a multiple of this.
/// GLIBC(2.31, 2.43): malloc/arena.c HEAP_MAX_SIZE
const HEAP_BYTES: u64 = 64 << 20;
/// A mapping isn't split into more parts than this. The rest of it is returned as one part.
const MAX_PARTS: usize = 1000;

/// Returns the address and the size of each part. Neighboring parts that weren't allocated by glibc
/// are returned as one.
pub fn split(process: Process, mapping: &Mapping, page_bytes: u64) -> Vec<(Address, u64)> {
    let mut parts = Vec::new();
    let end = mapping.end.0;
    let (mut at, mut unknown) = (mapping.start.0, mapping.start.0);
    while at < end && parts.len() < MAX_PARTS {
        let Some(bytes) = allocated_bytes(process, Address(at), page_bytes) else {
            at = (at + 1).next_multiple_of(HEAP_BYTES);
            continue;
        };
        if unknown < at {
            parts.push((Address(unknown), at - unknown));
        }
        let bytes = bytes.min(end - at);
        parts.push((Address(at), bytes));
        at += bytes;
        unknown = at;
    }
    if unknown < end {
        parts.push((Address(unknown), end - unknown));
    }
    parts
}

/// Returns how much memory glibc has mapped at this address, for a single large block or as the
/// heap of a thread. Returns `None` if it's neither of them.
fn allocated_bytes(process: Process, at: Address, page_bytes: u64) -> Option<u64> {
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
        return possible.into_iter().find(|bytes| is_valid(*bytes));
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
    is_heap.then_some(accessible)
}

#[cfg(test)]
mod tests {
    use std::thread;

    use super::*;
    use crate::system::FreshMemory;

    const PAGE: u64 = 4096;

    fn allocated(at: u64) -> Option<u64> {
        allocated_bytes(Process::current(), Address(at), PAGE)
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
        assert_eq!(allocated(start), Some(LARGE + PAGE));
        assert_eq!(allocated(start + PAGE), None);

        // The main thread is the only one that uses the main heap.
        let small = thread::spawn(|| vec![1_u8; 100]).join().unwrap();
        let start = address_of(&small) / HEAP_BYTES * HEAP_BYTES;
        let bytes = allocated(start).unwrap();
        assert!((start..start + bytes).contains(&address_of(&small)));
    }

    fn split_memory(memory: &[u8]) -> Vec<(Address, u64)> {
        let start = address_of(memory);
        let mapping = Mapping {
            start: Address(start),
            end: Address(start + memory.len() as u64),
            writable: true,
            executable: false,
            offset_bytes: 0,
            file: None,
            path: String::new(),
        };
        split(Process::current(), &mapping, PAGE)
    }

    #[test]
    fn merged_mapping_is_split() {
        let mut memory = FreshMemory::new(usize::try_from(4 * HEAP_BYTES).unwrap());
        let start = address_of(&memory);
        let mut write = |at: u64, words: [u64; 4]| {
            let at = usize::try_from(at - start).unwrap();
            memory[at..at + 32].copy_from_slice(words.map(u64::to_le_bytes).as_flattened());
        };
        // Two blocks of different versions of glibc, something else, the heap of a thread and
        // something else.
        let heap = (start + HEAP_BYTES).next_multiple_of(HEAP_BYTES);
        write(start, [0, (70 * PAGE) | 2, 1, 1]);
        write(start + 70 * PAGE, [0, (3 * PAGE - 16) | 2, 1, 1]);
        write(heap, [heap + 48, 0, 5 * PAGE, 6 * PAGE]);
        let starts = [
            start,
            start + 70 * PAGE,
            start + 73 * PAGE,
            heap,
            heap + 6 * PAGE,
            start + 4 * HEAP_BYTES,
        ];
        let expected = starts.windows(2).map(|w| (Address(w[0]), w[1] - w[0]));
        assert_eq!(split_memory(&memory), expected.collect::<Vec<_>>());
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
        assert_eq!(parts[MAX_PARTS].1, 10 * PAGE);
    }
}
