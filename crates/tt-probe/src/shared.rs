//! Memory that the programs in the kernel and this process both read and change, as `src/bpf`
//! lays it out in `periods.h` and `pages.h`.
//!
//! It is reached through a mapping. During a system call on a map the kernel skips the programs for
//! page events on that processor.

#![allow(unsafe_code, reason = "each place says why it is sound")]

use std::{io, ops::Deref, os::fd::AsRawFd, ptr::NonNull, sync::atomic::AtomicU64};

use libbpf_rs::MapCore;

/// The kernel keeps so many pages in one block, and 64 of them in one word.
/// It is the same number as in `pages.h`.
pub const BLOCK_WORDS: usize = 64;

/// # Safety
/// The type consists of [`AtomicU64`] only. Then any bytes are a value of it, and it does not matter
/// that somebody else changes them at any time.
pub unsafe trait Words {}

#[repr(C)]
pub struct Set {
    pub writers: AtomicU64,
    pub ended_ns: AtomicU64,
    padding: [AtomicU64; 6],
}

#[repr(C)]
pub struct Periods {
    pub now: AtomicU64,
    pub missed: AtomicU64,
    pub target: AtomicU64,
    padding: [AtomicU64; 5],
    pub sets: [Set; 2],
}

#[repr(C)]
pub struct Bits {
    pub read: [AtomicU64; BLOCK_WORDS],
    pub gone: [AtomicU64; BLOCK_WORDS],
    pub first: [AtomicU64; BLOCK_WORDS],
}

#[repr(C)]
pub struct Block {
    pub set: [Bits; 2],
}

/// Of 64 blocks those in which something was noted, for each set.
#[repr(C)]
pub struct Touched {
    pub set: [AtomicU64; 2],
}

#[repr(C)]
pub struct Added {
    pub pages: AtomicU64,
    pub by_others: AtomicU64,
}

#[repr(C)]
pub struct Counts {
    pub set: [Added; 2],
}

#[repr(C)]
pub struct Answer {
    pub present: [AtomicU64; BLOCK_WORDS],
    pub ready: [AtomicU64; BLOCK_WORDS],
    pub first: [AtomicU64; BLOCK_WORDS],
}

// SAFETY: all their fields are of this type, or arrays of it.
unsafe impl Words for Periods {}
// SAFETY: as above.
unsafe impl Words for Block {}
// SAFETY: as above.
unsafe impl Words for Touched {}
// SAFETY: as above.
unsafe impl Words for Counts {}
// SAFETY: as above.
unsafe impl Words for Answer {}

/// All values of an array in the kernel.
pub struct Shared<T> {
    start: NonNull<T>,
    count: usize,
}

// SAFETY: the memory stays where it is, and everybody reaches it through atomic operations only.
unsafe impl<T: Words> Send for Shared<T> {}
// SAFETY: as above.
unsafe impl<T: Words> Sync for Shared<T> {}

impl<T: Words> Shared<T> {
    pub fn new(map: &impl MapCore) -> io::Result<Shared<T>> {
        let count = usize::try_from(map.max_entries()).unwrap_or(0);
        if usize::try_from(map.value_size()) != Ok(size_of::<T>()) || count == 0 {
            return Err(io::ErrorKind::InvalidData.into());
        }
        let (none, fd) = (std::ptr::null_mut(), map.as_fd().as_raw_fd());
        let rights = libc::PROT_READ | libc::PROT_WRITE;
        let bytes = count * size_of::<T>();
        // SAFETY: the kernel chooses a place where nothing is.
        let start = unsafe { libc::mmap(none, bytes, rights, libc::MAP_SHARED, fd, 0) };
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
        // SAFETY: a mapping begins at a page and has room for all of them, any bytes are a value of
        // them, and it stays as long as `self`.
        unsafe { std::slice::from_raw_parts(self.start.as_ptr(), self.count) }
    }
}

impl<T> Drop for Shared<T> {
    fn drop(&mut self) {
        // SAFETY: this is the mapping that `new` made, and whatever points into it borrows `self`.
        unsafe { libc::munmap(self.start.as_ptr().cast(), self.count * size_of::<T>()) };
    }
}
