//! Uses the headers of glibc's allocator to split a mapping into the parts that the engine has
//! allocated separately, and to recognize memory that the engine has freed.
//!
//! The kernel merges neighboring anonymous mappings. So the tensor structs of an engine can be in
//! the same mapping as gigabytes of tensor data, which would take too long to search. glibc stores
//! the size of everything that it maps at its start, so such a mapping can be split again.

use std::{fs::File, io, sync::atomic::AtomicBool};

use crate::{
    memory::{Address, Mapping, Process},
    query::resident_ranges,
};

/// Maximum size of the heap that glibc creates for a thread. Its address is a multiple of this.
/// GLIBC(2.31, 2.43): malloc/arena.c HEAP_MAX_SIZE
const HEAP_BYTES: u64 = 64 << 20;
/// A mapping isn't split into more parts than this. The rest of it is returned as one part. By
/// default, llama.cpp's server saves up to 8 GiB of earlier prompts, each in a separate block.
/// ENGINE(llama.cpp b13710): common/common.h common_params::cache_ram_mib
const MAX_PARTS: usize = 10_000;
/// Flags in the lowest bits of a block's size. The first one is set if the block before it is in use.
/// GLIBC(2.31, 2.43): malloc/malloc.c PREV_INUSE, IS_MMAPPED, SIZE_BITS
const PREVIOUS_IN_USE: u64 = 1;
const IS_MMAPPED: u64 = 2;
const FLAGS: u64 = 7;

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

/// Finds out which blocks of a heap are in use.
///
/// A freed block can keep its complete content. If the block before it is free as well, glibc merges
/// the two and only changes the header of the first one. But there are no gaps in a heap, and every
/// block begins with its size, so all blocks that still exist can be reached from the start. Each
/// header also says whether the block before it is in use. A thread keeps some of the blocks that it
/// has freed for its next allocations. They count as in use, but their first 16 bytes have changed.
/// GLIBC(2.31, 2.43): malloc/malloc.c struct malloc_chunk, tcache_entry, _int_free
pub struct HeapBlocks<'a> {
    process: Process,
    pagemap: File,
    page_bytes: u64,
    cancelled: &'a AtomicBool,
    end: u64,
    /// Addresses of some blocks, in ascending order. The search for a block starts at the last one
    /// before it. Initially, this is only the first block of the heap.
    known: Vec<u64>,
    /// A piece of the heap that was read last, and its address.
    piece: (u64, Vec<u8>),
}

impl<'a> HeapBlocks<'a> {
    /// The mapping must be the heap of the main thread, because that one begins with a block.
    pub fn new(
        process: Process,
        heap: &Mapping,
        page_bytes: u64,
        cancelled: &'a AtomicBool,
    ) -> io::Result<HeapBlocks<'a>> {
        Ok(HeapBlocks {
            process,
            pagemap: File::open(process.file("pagemap"))?,
            page_bytes,
            cancelled,
            end: heap.end.0,
            known: vec![heap.start.0],
            piece: (0, Vec::new()),
        })
    }

    /// Returns whether the block that `malloc` has returned at this address is still in use. Returns
    /// `None` if that is unknown, because the blocks can't be followed up to this address. That
    /// happens if the program has another allocator, or if a part of the heap is swapped out.
    pub fn is_in_use(&mut self, memory: Address) -> Option<bool> {
        const HEADER_BYTES: u64 = 16;
        // The distance between two addresses in `known`.
        const KNOWN_EVERY: u64 = 1 << 20;
        let wanted = memory.0.checked_sub(HEADER_BYTES)?;
        let before = self.known.partition_point(|block| *block <= wanted);
        let mut block = *self.known.get(before.checked_sub(1)?)?;
        while block < wanted {
            block = self.after(block)?;
            let last = self.known.last().copied().unwrap_or_default();
            if block >= last.saturating_add(KNOWN_EVERY) {
                self.known.push(block);
            }
        }
        // The address is inside of a larger block now, or behind the last one.
        if block > wanted {
            return Some(false);
        }
        let next = self.after(block)?;
        // The last block contains the free memory at the end of the heap.
        Some(next != self.end && self.size(next)? & PREVIOUS_IN_USE != 0)
    }

    /// Returns the address of the block after this one.
    fn after(&mut self, block: u64) -> Option<u64> {
        // GLIBC(2.31, 2.43): malloc/malloc.c MINSIZE, MALLOC_ALIGNMENT
        const MIN_BYTES: u64 = 32;
        const ALIGNMENT: u64 = 16;
        let bytes = self.size(block)? & !FLAGS;
        let is_valid = bytes >= MIN_BYTES && bytes.is_multiple_of(ALIGNMENT);
        let next = block.checked_add(bytes)?;
        (is_valid && next <= self.end).then_some(next)
    }

    /// Returns the size of a block, which also contains the flags.
    fn size(&mut self, block: u64) -> Option<u64> {
        const PIECE_BYTES: u64 = 64 << 10;
        let at = block.checked_add(8)?;
        let in_piece = |(start, bytes): &(u64, Vec<u8>)| {
            let offset = usize::try_from(at.checked_sub(*start)?).ok()?;
            let size = bytes.get(offset..)?.first_chunk()?;
            Some(u64::from_le_bytes(*size))
        };
        if let Some(size) = in_piece(&self.piece) {
            return Some(size);
        }
        // Only read resident pages. Reading the others would swap them back in.
        let start = at / self.page_bytes * self.page_bytes;
        let range = (Address(start), PIECE_BYTES);
        let resident = resident_ranges(&self.pagemap, range, self.page_bytes, self.cancelled);
        let (0, bytes) = *resident.ok()?.first()? else {
            return None;
        };
        let bytes = usize::try_from(bytes).ok()?;
        self.piece = (start, self.process.read_up_to(Address(start), bytes).ok()?);
        in_piece(&self.piece)
    }
}

#[cfg(test)]
mod tests {
    use std::{ops::Range, thread};

    use super::*;
    use crate::{files::tests::Shell, system::FreshMemory};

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

    fn mapping(start: u64, bytes: u64, path: &str) -> Mapping {
        Mapping {
            start: Address(start),
            end: Address(start + bytes),
            writable: true,
            executable: false,
            offset_bytes: 0,
            file: None,
            path: path.to_owned(),
        }
    }

    fn split_mapping(start: u64, bytes: u64, path: &str) -> Vec<Part> {
        split(Process::current(), &mapping(start, bytes, path), PAGE)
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

    fn blocks(process: Process, heap: &Mapping) -> HeapBlocks<'static> {
        static CANCELLED: AtomicBool = AtomicBool::new(false);
        HeapBlocks::new(process, heap, PAGE, &CANCELLED).unwrap()
    }

    #[test]
    fn block_is_in_use_until_it_is_freed_or_merged() {
        const PAGES: usize = 1000;
        let mut memory = FreshMemory::new(PAGES * 4096);
        let start = address_of(&memory);
        let heap = mapping(start, memory.len() as u64, "[heap]");
        let mut write = |at: u64, size: u64| {
            let at = usize::try_from(at).unwrap() + 8;
            memory[at..at + 8].copy_from_slice(&size.to_le_bytes());
        };
        let is_in_use =
            |at: u64| blocks(Process::current(), &heap).is_in_use(Address(start + at + 16));
        let top = PAGES as u64 * PAGE - 0x1000;
        // The block at 0x40 was merged with the one after it, whose old header still exists.
        write(0, 0x40 | 1);
        write(0x40, 0x120 | 1);
        write(0xe0, 0x80 | 1);
        write(0x160, 0x30);
        // The next block is so large that most of it is skipped.
        write(0x190, (top - 0x190) | 1);
        write(top, 0x1000 | 1);
        let expected = [
            (0, Some(true)),
            (0x20, Some(false)),
            (0x40, Some(false)),
            (0xe0, Some(false)),
            (0x160, Some(true)),
            (0x190, Some(true)),
            (0x8000, Some(false)),
            (top, Some(false)),
        ];
        for (at, expected) in expected {
            assert_eq!(is_in_use(at), expected, "{at:#x}");
        }
        // The order of the questions doesn't matter.
        let mut blocks = blocks(Process::current(), &heap);
        for (at, expected) in expected.into_iter().rev().chain(expected) {
            assert_eq!(
                blocks.is_in_use(Address(start + at + 16)),
                expected,
                "{at:#x}"
            );
        }
        assert_eq!(blocks.known, [start, start + top]);
        assert_eq!(blocks.is_in_use(Address(start)), None);
    }

    #[test]
    fn use_is_unknown_if_the_blocks_cannot_be_followed() {
        let mut memory = FreshMemory::new(4 * 4096);
        let start = address_of(&memory);
        let heap = mapping(start, 4 * PAGE, "[heap]");
        // The second page was never touched, like one that is swapped out.
        for (size, is_known) in [
            (0x80 | 1, true),
            (2 * PAGE, true),
            (0, false),
            (0x10, false),
            (0x88, false),
            (PAGE, false),
            (4 * PAGE + 0x10, false),
            (u64::MAX, false),
        ] {
            memory[8..16].copy_from_slice(&size.to_le_bytes());
            for at in [0x80, 2 * PAGE] {
                let at = usize::try_from(at).unwrap();
                memory[at + 8..at + 16].copy_from_slice(&(0x40_u64 | 1).to_le_bytes());
            }
            let mut blocks = blocks(Process::current(), &heap);
            let in_use = blocks.is_in_use(Address(start + 16));
            assert_eq!(in_use.is_some(), is_known, "{size:#x}");
        }
        let pagemap = File::open("/proc/self/pagemap").unwrap();
        let range = (Address(start), 2 * PAGE);
        let resident = resident_ranges(&pagemap, range, PAGE, &AtomicBool::new(false));
        assert_eq!(resident.unwrap(), [(0, PAGE)]);
    }

    /// Like the first test, this one fails if the glibc of this system has another layout.
    #[test]
    fn whole_heap_of_a_program_can_be_followed() {
        let shell = Shell::new(&[]);
        let maps = shell.process().mappings().unwrap();
        let heap = maps
            .iter()
            .find(|mapping| mapping.path == "[heap]")
            .unwrap();
        let mut blocks = blocks(shell.process(), heap);
        let (mut block, mut count) = (heap.start.0, 0);
        while block < heap.end.0 {
            block = blocks.after(block).unwrap();
            count += 1;
        }
        assert!(block == heap.end.0 && count > 10, "{count}");
    }

    /// Most of these blocks have the same content before and after they are freed.
    #[test]
    fn freed_blocks_with_unchanged_content_are_not_in_use() {
        const CONTENT: [u8; 144] = [0x5a; 144];
        const FREED: Range<usize> = 1..150;
        let mut all: Vec<Box<[u8; 144]>> = (0..200).map(|_| Box::new(CONTENT)).collect();
        all.sort_unstable_by_key(|block| address_of(&block[..]));
        let addresses: Vec<u64> = all.iter().map(|block| address_of(&block[..])).collect();
        // The heap of a thread begins with other data, so start at the first of these blocks.
        let first = addresses[0] - 16;
        let heap = mapping(first, (first + 1).next_multiple_of(HEAP_BYTES) - first, "");
        let mut blocks = blocks(Process::current(), &heap);
        for at in &addresses {
            assert_eq!(blocks.is_in_use(Address(*at)), Some(true), "{at:#x}");
        }
        all.drain(FREED);
        // Read the headers again.
        blocks.piece = (0, Vec::new());
        let mut unchanged = 0;
        for at in &addresses[FREED] {
            if Process::current().read(Address(*at)).unwrap() == CONTENT {
                unchanged += 1;
                assert_eq!(blocks.is_in_use(Address(*at)), Some(false), "{at:#x}");
            }
        }
        assert!(unchanged > 100, "{unchanged}");
    }
}
