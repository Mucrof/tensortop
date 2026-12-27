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

use tt_probe::Pages;
use tt_session::Reason;

use crate::{
    cache::{Block, BlockAt, Seen},
    memory::{Address, Process},
    system,
};

/// Half-open byte range: start and end.
pub type Bytes = (u64, u64);

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Question {
    /// Which pages of these blocks are in RAM?
    Pages {
        blocks: Vec<BlockAt>,
        /// Delay before the query runs.
        after: Duration,
        /// Wait for an RCU grace period first. The kernel raises the event for an eviction before
        /// it removes the page, so right after a missed event the page could still look resident.
        settle: bool,
    },
    /// Which bytes of these pieces of the engine's memory are in RAM? Each piece is a start address
    /// and a length in bytes. `round` is copied into the answer, so that stale ones can be ignored.
    Copies {
        round: u32,
        pieces: Vec<(Address, u64)>,
    },
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Answer {
    Pages(Vec<Block>),
    /// The resident ranges of each piece, relative to its start. `None` if the engine's `pagemap`
    /// couldn't be read.
    Copies {
        round: u32,
        in_ram: Option<Vec<Vec<Bytes>>>,
    },
    /// The kernel doesn't support the query, or its page cache has an unknown layout.
    Unknown(Reason),
}

pub struct Asker<'a> {
    pub process: Process,
    pub pages: &'a Pages,
    pub page_bytes: u64,
    /// Set on shutdown to cancel a running query.
    pub leaving: &'a AtomicBool,
}

impl Asker<'_> {
    /// Returns `None` if a query for pages was cancelled.
    pub fn answer(&self, question: &Question) -> Option<Answer> {
        match question {
            Question::Pages {
                blocks,
                after,
                settle,
            } => {
                thread::sleep(*after);
                if *settle && system::grace_period().is_err() {
                    // Not supported on kernels with nohz_full CPUs, so just wait a while.
                    // KERNEL(7.0, 7.4): kernel/sched/membarrier.c tick_nohz_full_enabled
                    thread::sleep(Duration::from_millis(100));
                }
                self.blocks(blocks)
            }
            Question::Copies { round, pieces } => Some(Answer::Copies {
                round: *round,
                in_ram: self.copies(pieces).ok(),
            }),
        }
    }

    fn copies(&self, pieces: &[(Address, u64)]) -> io::Result<Vec<Vec<Bytes>>> {
        let map = File::open(self.process.file("pagemap"))?;
        let piece = |piece: &_| in_memory(&map, *piece, self.page_bytes, self.leaving);
        pieces.iter().map(piece).collect()
    }

    fn blocks(&self, blocks: &[BlockAt]) -> Option<Answer> {
        let mut answer = Vec::with_capacity(blocks.len());
        for at in blocks {
            if self.leaving.load(Ordering::Relaxed) {
                return None;
            }
            match self.block(*at) {
                Ok(seen) => answer.push((*at, seen)),
                Err(what) => return Some(Answer::Unknown(Reason::KernelLacks(what))),
            }
        }
        Some(Answer::Pages(answer))
    }

    /// Queries the pages of a block in two ways: with `mincore`, and by reading the page cache's
    /// XArray with an eBPF program.
    fn block(&self, (file, block): BlockAt) -> Result<[Seen; 64], String> {
        const IN_BLOCK: usize = 4096;
        const _: () = assert!(
            Pages::IN_BLOCK == IN_BLOCK as u64,
            "IN_BLOCK differs from tt_probe"
        );
        let of = self.pages.mapped(file);
        let of = of.ok_or("data for an untraced file")?;
        let first = block * Pages::IN_BLOCK;
        let count = usize::try_from(of.pages.saturating_sub(first)).unwrap_or(IN_BLOCK);
        let mut bytes = [0; IN_BLOCK];
        let bytes = &mut bytes[..count.min(IN_BLOCK)];
        let at = Address(of.address + first * self.page_bytes);
        system::in_ram(at, bytes, self.page_bytes)
            .map_err(|why| format!("working mincore: {why}"))?;
        let table = self
            .pages
            .table(file, block)
            .map_err(|_| "supported page cache layout".to_owned())?;
        let mut seen = [Seen::default(); 64];
        for (word, seen) in seen.iter_mut().enumerate() {
            seen.present = table.present[word];
            seen.ready = table.ready[word];
            seen.first = table.first[word];
        }
        for (bytes, seen) in bytes.chunks(64).zip(&mut seen) {
            let bits = bytes.iter().rev();
            seen.ram = bits.fold(0, |bits, byte| bits << 1 | u64::from(byte & 1));
        }
        Ok(seen)
    }
}

/// Returns the resident parts of a range of the engine's memory, relative to its start. `map` is
/// the engine's `pagemap` file. The kernel holds the engine's mmap lock while it collects the
/// entries, but releases it after every 512 pages.
/// KERNEL(7.0, 7.4): fs/proc/task_mmu.c pagemap_read
pub fn in_memory(
    map: &File,
    (start, bytes): (Address, u64),
    page_bytes: u64,
    leaving: &AtomicBool,
) -> io::Result<Vec<Bytes>> {
    const ENTRY_BYTES: u64 = 8;
    // KERNEL(7.0, 7.4): fs/proc/task_mmu.c PM_PRESENT
    const PRESENT: u64 = 1 << 63;
    let end = start.0.saturating_add(bytes);
    let (mut page, behind) = (start.0 / page_bytes, end.div_ceil(page_bytes));
    let mut entries = [[0; ENTRY_BYTES as usize]; 4096];
    let mut in_ram: Vec<Bytes> = Vec::new();
    while page < behind {
        if leaving.load(Ordering::Relaxed) {
            return Err(io::ErrorKind::Interrupted.into());
        }
        let count = usize::try_from(behind - page).unwrap_or(entries.len());
        let count = count.min(entries.len());
        let here = &mut entries[..count];
        map.read_exact_at(here.as_flattened_mut(), page * ENTRY_BYTES)?;
        for entry in here {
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
    use super::*;

    #[test]
    fn only_touched_pages_are_in_memory() {
        const PAGE: usize = 4096;
        const PAGES: usize = 5000;
        // A large zeroed `Vec` isn't resident until it's written to.
        let mut memory = vec![0_u8; PAGES * PAGE];
        let start = memory.as_ptr().addr();
        let first = start.next_multiple_of(PAGE) - start;
        for page in [2, 3, 4094, 4095, 4096, 4998] {
            memory[first + page * PAGE] = 1;
        }
        let map = File::open("/proc/self/pagemap").unwrap();
        let bytes = |n: usize| u64::try_from(n).unwrap();
        // The range starts and ends in the middle of a page.
        let (from, to) = (first + 2 * PAGE + 100, first + 4096 * PAGE + 7);
        let piece = (Address(bytes(start + from)), bytes(to - from));
        let leaving = AtomicBool::new(false);
        let in_ram = in_memory(&map, piece, bytes(PAGE), &leaving).unwrap();
        let end = piece.1;
        let expected = [(0, 2 * 4096 - 100), (end - 7 - 2 * 4096, end)];
        assert_eq!(in_ram, expected);
        leaving.store(true, Ordering::Relaxed);
        assert!(in_memory(&map, piece, bytes(PAGE), &leaving).is_err());
    }
}
