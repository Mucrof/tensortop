//! Queries which pages of the model files and of the engine's memory are in RAM. This can take a
//! second for a large model, so it runs on its own thread. It neither faults pages in nor marks
//! them as accessed.

use std::{
    fs::File,
    io,
    os::unix::fs::FileExt,
    sync::atomic::{AtomicBool, Ordering},
    thread,
    time::Duration,
};

use tt_probe::{MappedFile, PageProbes};
use tt_session::Reason;

use crate::{
    memory::{Address, Process},
    page_cache::{BlockId, BlockResult, QueriedPages},
    system,
};

/// Half-open byte range: start and end.
pub type ByteOffsets = (u64, u64);

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum RamQuery {
    /// Which pages of these blocks are in RAM?
    Pages {
        blocks: Vec<BlockId>,
        /// Delay before the query runs.
        delay: Duration,
        /// Wait for an RCU grace period first. The kernel raises the event for an eviction before
        /// it removes the page, so right after a missed event the page could still look resident.
        wait_for_rcu: bool,
    },
    /// Which bytes of these pieces of the engine's memory are in RAM? Each piece is a start address
    /// and a length in bytes. `id` is copied into the answer, so that stale ones can be ignored.
    Copies {
        id: u32,
        pieces: Vec<(Address, u64)>,
    },
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum RamResult {
    Pages(Vec<BlockResult>),
    /// The resident ranges of each piece, relative to its start. `None` if the engine's `pagemap`
    /// couldn't be read.
    Copies {
        id: u32,
        in_ram: Option<Vec<Vec<ByteOffsets>>>,
    },
    /// The kernel doesn't support the query, or its page cache has an unknown layout.
    Unknown(Reason),
}

pub struct QueryRunner<'a> {
    pub process: Process,
    pub pages: &'a PageProbes,
    pub page_bytes: u64,
    /// Set on shutdown to cancel a running query.
    pub cancelled: &'a AtomicBool,
}

impl QueryRunner<'_> {
    /// Returns `None` if a query for pages was cancelled.
    pub fn run(&self, query: &RamQuery) -> Option<RamResult> {
        match query {
            RamQuery::Pages {
                blocks,
                delay,
                wait_for_rcu,
            } => {
                thread::sleep(*delay);
                if *wait_for_rcu && system::grace_period().is_err() {
                    // Not supported on kernels with nohz_full CPUs, so just wait a while.
                    // KERNEL(7.0, 7.4): kernel/sched/membarrier.c tick_nohz_full_enabled
                    thread::sleep(Duration::from_millis(100));
                }
                self.blocks(blocks)
            }
            RamQuery::Copies { id: round, pieces } => Some(RamResult::Copies {
                id: *round,
                in_ram: self.copies(pieces).ok(),
            }),
        }
    }

    fn copies(&self, pieces: &[(Address, u64)]) -> io::Result<Vec<Vec<ByteOffsets>>> {
        let map = File::open(self.process.file("pagemap"))?;
        let piece = |piece: &_| resident_ranges(&map, *piece, self.page_bytes, self.cancelled);
        pieces.iter().map(piece).collect()
    }

    fn blocks(&self, blocks: &[BlockId]) -> Option<RamResult> {
        let mut pages = Vec::with_capacity(blocks.len());
        for at in blocks {
            if self.cancelled.load(Ordering::Relaxed) {
                return None;
            }
            match self.block(*at) {
                Ok(page_bits) => pages.push((*at, page_bits)),
                Err(detail) => return Some(RamResult::Unknown(Reason::KernelLacks(detail))),
            }
        }
        Some(RamResult::Pages(pages))
    }

    /// Queries the pages of a block. If its file isn't traced anymore, the result is ignored later.
    fn block(&self, (file, block): BlockId) -> Result<[QueriedPages; 64], String> {
        let query = |traced| self.traced_block(traced, (file, block));
        let result = self.pages.with_mapping(file, query);
        result.unwrap_or(Ok([QueriedPages::default(); 64]))
    }

    /// Queries a block in two ways: with `mincore`, and by reading the page cache's XArray with an
    /// eBPF program.
    fn traced_block(
        &self,
        traced: MappedFile,
        (file, block): BlockId,
    ) -> Result<[QueriedPages; 64], String> {
        const IN_BLOCK: usize = 4096;
        const _: () = assert!(
            PageProbes::PAGES_PER_BLOCK == IN_BLOCK as u64,
            "IN_BLOCK differs from tt_probe"
        );
        let first = block * PageProbes::PAGES_PER_BLOCK;
        let count = usize::try_from(traced.pages.saturating_sub(first)).unwrap_or(IN_BLOCK);
        let mut bytes = [0; IN_BLOCK];
        let bytes = &mut bytes[..count.min(IN_BLOCK)];
        let at = Address(traced.address + first * self.page_bytes);
        system::in_ram(at, bytes, self.page_bytes)
            .map_err(|error| format!("working mincore: {error}"))?;
        let table = self
            .pages
            .cached_pages(file, block)
            .map_err(|_| "supported page cache layout".to_owned())?;
        let mut pages = [QueriedPages::default(); 64];
        for (word, pages) in pages.iter_mut().enumerate() {
            pages.present = table.present[word];
            pages.uptodate = table.uptodate[word];
            pages.folio_starts = table.folio_starts[word];
        }
        for (bytes, pages) in bytes.chunks(64).zip(&mut pages) {
            let bits = bytes.iter().rev();
            pages.resident = bits.fold(0, |bits, byte| bits << 1 | u64::from(byte & 1));
        }
        Ok(pages)
    }
}

/// Returns the resident parts of a range of the engine's memory, relative to its start. `map` is
/// the engine's `pagemap` file. The kernel holds the engine's mmap lock while it collects the
/// entries, but releases it after every 512 pages.
/// KERNEL(7.0, 7.4): fs/proc/task_mmu.c pagemap_read
pub fn resident_ranges(
    map: &File,
    (start, bytes): (Address, u64),
    page_bytes: u64,
    cancelled: &AtomicBool,
) -> io::Result<Vec<ByteOffsets>> {
    const ENTRY_BYTES: u64 = 8;
    // KERNEL(7.0, 7.4): fs/proc/task_mmu.c PM_PRESENT
    const PRESENT: u64 = 1 << 63;
    let end = start.0.saturating_add(bytes);
    let (mut page, end_page) = (start.0 / page_bytes, end.div_ceil(page_bytes));
    let mut entries = [[0; ENTRY_BYTES as usize]; 4096];
    let mut in_ram: Vec<ByteOffsets> = Vec::new();
    while page < end_page {
        if cancelled.load(Ordering::Relaxed) {
            return Err(io::ErrorKind::Interrupted.into());
        }
        let count = usize::try_from(end_page - page).unwrap_or(entries.len());
        let count = count.min(entries.len());
        let chunk = &mut entries[..count];
        map.read_exact_at(chunk.as_flattened_mut(), page * ENTRY_BYTES)?;
        for entry in chunk {
            let from = (page * page_bytes).max(start.0) - start.0;
            page += 1;
            let to = (page * page_bytes).min(end) - start.0;
            if u64::from_ne_bytes(*entry) & PRESENT == 0 {
                continue;
            }
            match in_ram.last_mut() {
                Some(last) if last.1 == from => last.1 = to,
                _ => in_ram.push((from, to)),
            }
        }
    }
    Ok(in_ram)
}

#[cfg(test)]
mod tests {
    use std::ptr;

    use super::*;

    #[test]
    #[allow(unsafe_code, reason = "std can't map anonymous memory")]
    fn only_touched_pages_are_in_memory() {
        const PAGE: usize = 4096;
        const PAGES: usize = 5000;
        // A large zeroed `Vec` can be resident from the start, because `malloc` may reuse memory
        // that another test has freed.
        let (address, mode) = (ptr::null_mut(), libc::PROT_READ | libc::PROT_WRITE);
        let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;
        // SAFETY: the kernel selects an unused address range.
        let memory = unsafe { libc::mmap(address, PAGES * PAGE, mode, flags, -1, 0) };
        assert_ne!(memory, libc::MAP_FAILED);
        // Otherwise a single write could make a whole huge page resident. This fails if the kernel
        // has no huge pages.
        // SAFETY: the range was mapped above, and the call doesn't change its content.
        unsafe { libc::madvise(memory, PAGES * PAGE, libc::MADV_NOHUGEPAGE) };
        for page in [2, 3, 4094, 4095, 4096, 4998] {
            let start_of_page = memory.cast::<u8>().wrapping_add(page * PAGE);
            // SAFETY: the page is part of the mapping, which only this test uses.
            unsafe { start_of_page.write(1) };
        }
        let map = File::open("/proc/self/pagemap").unwrap();
        let bytes = |n: usize| u64::try_from(n).unwrap();
        // The range starts and ends in the middle of a page.
        let (from, to) = (2 * PAGE + 100, 4096 * PAGE + 7);
        let piece = (Address(bytes(memory.addr() + from)), bytes(to - from));
        let cancelled = AtomicBool::new(false);
        let in_ram = resident_ranges(&map, piece, bytes(PAGE), &cancelled).unwrap();
        let end = piece.1;
        let expected = [(0, 2 * 4096 - 100), (end - 7 - 2 * 4096, end)];
        assert_eq!(in_ram, expected);
        cancelled.store(true, Ordering::Relaxed);
        assert!(resident_ranges(&map, piece, bytes(PAGE), &cancelled).is_err());
    }
}
