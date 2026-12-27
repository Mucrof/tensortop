//! The thread that asks the kernel what is in RAM. For a large model this takes a second, so the
//! others go on meanwhile. Asking brings no page into RAM and marks none as used.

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

/// Bytes from the first up to, but not including, the second.
pub type Bytes = (u64, u64);

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Question {
    /// Which pages of these blocks are in RAM?
    Pages {
        blocks: Vec<BlockAt>,
        /// Not before so much time has passed.
        after: Duration,
        /// An event may just have come by unseen, and its page may not have left the kernel's table
        /// yet. So the question waits until everything has ended that runs there now.
        settle: bool,
    },
    /// Which bytes of these pieces of the engine's memory are in RAM? A piece is where it begins, and
    /// how many bytes it has. The number comes back with the answer.
    Copies {
        round: u32,
        pieces: Vec<(Address, u64)>,
    },
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Answer {
    Pages(Vec<Block>),
    /// The bytes that are in RAM, for each piece and counted from its start. None when the look at
    /// the engine's memory has failed.
    Copies {
        round: u32,
        in_ram: Option<Vec<Vec<Bytes>>>,
    },
    /// The kernel does not say it in a way that is known here.
    Unknown(Reason),
}

pub struct Asker<'a> {
    pub process: Process,
    pub pages: &'a Pages,
    pub page_bytes: u64,
    /// Nobody waits for an answer any more.
    pub leaving: &'a AtomicBool,
}

impl Asker<'_> {
    /// None when nobody waits for the answer any more.
    pub fn answer(&self, question: &Question) -> Option<Answer> {
        match question {
            Question::Pages {
                blocks,
                after,
                settle,
            } => {
                thread::sleep(*after);
                if *settle && system::grace_period().is_err() {
                    // A kernel that keeps some processors free of interruptions refuses it.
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

    /// Asks two sources about the same pages: `mincore`, and the kernel's own table.
    fn block(&self, (file, block): BlockAt) -> Result<[Seen; 64], String> {
        const IN_BLOCK: usize = 4096;
        const _: () = assert!(
            Pages::IN_BLOCK == IN_BLOCK as u64,
            "a block has so many pages"
        );
        let of = self.pages.mapped(file);
        let of = of.ok_or("answer about a file that is not followed")?;
        let first = block * Pages::IN_BLOCK;
        let count = usize::try_from(of.pages.saturating_sub(first)).unwrap_or(IN_BLOCK);
        let mut bytes = [0; IN_BLOCK];
        let bytes = &mut bytes[..count.min(IN_BLOCK)];
        let at = Address(of.address + first * self.page_bytes);
        system::in_ram(at, bytes, self.page_bytes)
            .map_err(|why| format!("answer about the pages of the model: {why}"))?;
        let table = self
            .pages
            .table(file, block)
            .map_err(|_| "table of pages that can be read here".to_owned())?;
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

/// The bytes of a piece of the engine's memory that are in RAM, after its `pagemap`. The kernel holds
/// a lock of the engine for this, and lets go of it after every 512 pages.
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
    fn only_the_pages_that_were_touched_are_in_memory() {
        const PAGE: usize = 4096;
        const PAGES: usize = 5000;
        // Nobody has written there yet, so the kernel has given no memory for it.
        let mut memory = vec![0_u8; PAGES * PAGE];
        let start = memory.as_ptr().addr();
        let first = start.next_multiple_of(PAGE) - start;
        // More pages than are looked up at once.
        for page in [2, 3, 4094, 4095, 4096, 4998] {
            memory[first + page * PAGE] = 1;
        }
        let map = File::open("/proc/self/pagemap").unwrap();
        let bytes = |n: usize| u64::try_from(n).unwrap();
        // Begins and ends within a page.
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
