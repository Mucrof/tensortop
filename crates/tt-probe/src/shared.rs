//! Memory that the eBPF programs share with this process. The layout has to match `intervals.h`,
//! `pages.h` and `page_table.h` in `src/bpf`.
//!
//! It is accessed through mmap, because the kernel skips tracepoint programs on a CPU that is
//! executing a map syscall.

#![allow(unsafe_code, reason = "every unsafe block has a SAFETY comment")]

use std::{io, ops::Deref, os::fd::AsRawFd, ptr::NonNull, sync::atomic::AtomicU64};

use libbpf_rs::MapCore;

/// Number of 64-bit words that hold one bit for each page of a block. Has to match `TT_BLOCK_WORDS`
/// in `pages.h`.
pub const BLOCK_WORDS: usize = 64;

/// Maximum number of addresses in one query of a page table. Has to match `TT_MAX_ADDRESSES` in
/// `page_table.h`.
pub const MAX_ADDRESSES: usize = 512;

/// # Safety
/// The type must consist only of [`AtomicU64`]. Then every bit pattern is valid, and the memory may
/// change at any time.
pub unsafe trait Words {}

#[repr(C)]
pub struct IntervalSet {
    pub writers: AtomicU64,
    pub ended_ns: AtomicU64,
    padding: [AtomicU64; 6],
}

#[repr(C)]
pub struct Intervals {
    pub current: AtomicU64,
    pub missed_events: AtomicU64,
    pub target_pid: AtomicU64,
    pub pid_ns_device: AtomicU64,
    pub pid_ns_inode: AtomicU64,
    pub page_bytes: AtomicU64,
    pub direct_bytes: AtomicU64,
    padding: AtomicU64,
    pub sets: [IntervalSet; 2],
}

#[repr(C)]
pub struct PageBits {
    pub read: [AtomicU64; BLOCK_WORDS],
    pub evicted: [AtomicU64; BLOCK_WORDS],
    pub folio_starts: [AtomicU64; BLOCK_WORDS],
    pub direct: [AtomicU64; BLOCK_WORDS],
}

#[repr(C)]
pub struct Block {
    pub set: [PageBits; 2],
}

/// One bit per block for each set, for 64 blocks: set if the block has any events.
#[repr(C)]
pub struct DirtyBlocks {
    pub set: [AtomicU64; 2],
}

#[repr(C)]
pub struct ReadCounts {
    pub added: AtomicU64,
    pub added_by_others: AtomicU64,
    pub direct_bytes: AtomicU64,
    pub direct_by_others: AtomicU64,
}

#[repr(C)]
pub struct PageCounts {
    pub set: [ReadCounts; 2],
}

#[repr(C)]
pub struct QueryResult {
    pub present: [AtomicU64; BLOCK_WORDS],
    pub uptodate: [AtomicU64; BLOCK_WORDS],
    pub folio_starts: [AtomicU64; BLOCK_WORDS],
}

#[repr(C)]
pub struct RawEntry {
    pub address: AtomicU64,
    pub pages: AtomicU64,
    pub empty: AtomicU64,
    pub frame: AtomicU64,
    pub folio: AtomicU64,
    pub folio_pages: AtomicU64,
    pub accessed: AtomicU64,
}

#[repr(C)]
pub struct RawEntries {
    pub flushes_before: AtomicU64,
    pub flushes_after: AtomicU64,
    pub entries: [RawEntry; MAX_ADDRESSES],
}

// SAFETY: all fields are `AtomicU64` or arrays of it.
unsafe impl Words for Intervals {}
// SAFETY: as above.
unsafe impl Words for Block {}
// SAFETY: as above.
unsafe impl Words for DirtyBlocks {}
// SAFETY: as above.
unsafe impl Words for PageCounts {}
// SAFETY: as above.
unsafe impl Words for QueryResult {}
// SAFETY: its fields are `AtomicU64` and an array of a struct that consists of `AtomicU64`.
unsafe impl Words for RawEntries {}

/// The values of a BPF array map, mapped into this process.
pub struct Shared<T> {
    start: NonNull<T>,
    count: usize,
}

// SAFETY: the mapping doesn't move, and it is only accessed with atomic operations.
unsafe impl<T: Words> Send for Shared<T> {}
// SAFETY: as above.
unsafe impl<T: Words> Sync for Shared<T> {}

impl<T: Words> Shared<T> {
    pub fn new(map: &impl MapCore) -> io::Result<Shared<T>> {
        let count = usize::try_from(map.max_entries()).unwrap_or(0);
        if usize::try_from(map.value_size()) != Ok(size_of::<T>()) || count == 0 {
            return Err(io::ErrorKind::InvalidData.into());
        }
        let (any_address, fd) = (std::ptr::null_mut(), map.as_fd().as_raw_fd());
        let mode = libc::PROT_READ | libc::PROT_WRITE;
        let bytes = count * size_of::<T>();
        // SAFETY: the kernel picks an unused address.
        let start = unsafe { libc::mmap(any_address, bytes, mode, libc::MAP_SHARED, fd, 0) };
        if start == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let start = NonNull::new(start.cast()).ok_or(io::ErrorKind::OutOfMemory)?;
        Ok(Shared { start, count })
    }
}

impl<T> Deref for Shared<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        // SAFETY: the mapping is page-aligned and has space for `count` values, every bit pattern
        // is valid, and it lives as long as `self`.
        unsafe { std::slice::from_raw_parts(self.start.as_ptr(), self.count) }
    }
}

impl<T> Drop for Shared<T> {
    fn drop(&mut self) {
        // SAFETY: this is the mapping created by `new`, and all references into it borrow `self`.
        unsafe { libc::munmap(self.start.as_ptr().cast(), self.count * size_of::<T>()) };
    }
}
