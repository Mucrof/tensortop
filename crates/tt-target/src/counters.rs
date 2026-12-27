//! Per-process counters from `/proc`: CPU time, memory usage and disk reads.

use std::{
    fs::{self, File},
    os::unix::fs::FileExt,
};

use tt_probe::{InFile, Pages, Taken};
use tt_session::{Alive, Time};

use crate::{
    memory::{Mappings, Process},
    system,
};

/// Returns the current counters of the process, or `None` if it has exited.
pub fn alive(process: Process, at: Time) -> Option<Alive> {
    let read = |name: &str| fs::read_to_string(process.file(name)).ok();
    let field = |file: &str, name: &str| field(&read(file)?, name);
    let used = system::time_of(process.stat()?.used_ticks);
    Some(Alive {
        at,
        cpu_ns: u64::try_from(used.as_nanos()).ok()?,
        read_bytes: field("io", "read_bytes").unwrap_or(0),
        swap_bytes: field("status", "VmSwap").unwrap_or(0).saturating_mul(1024),
    })
}

/// Returns the size of the process's anonymous and shared memory, resident or swapped out. GPU
/// memory isn't counted anywhere, so for a process that uses a GPU this returns `u64::MAX`.
/// KERNEL(7.0, 7.4): fs/proc/task_mmu.c task_mem, mm/hugetlb.c hugetlb_report_usage
pub fn own_bytes(process: Process, maps: &Mappings) -> u64 {
    let of_gpu = ["/dev/dri/", "/dev/kfd", "/dev/nvidia"];
    if maps
        .iter()
        .any(|mapping| of_gpu.iter().any(|gpu| mapping.path.starts_with(gpu)))
    {
        return u64::MAX;
    }
    let status = fs::read_to_string(process.file("status")).unwrap_or_default();
    let kib = |name| field(&status, name).unwrap_or(0);
    let all = ["RssAnon", "RssShmem", "VmSwap", "HugetlbPages"].map(kib);
    all.into_iter()
        .fold(0, u64::saturating_add)
        .saturating_mul(1024)
}

/// Measures what the engine reads from disk besides the pages of its model files: swapped-out
/// memory, evicted pages of its own code, and direct I/O. The result is never too high. It can be
/// too low on file systems with compression, where a page takes less I/O than its size.
pub struct Elsewhere {
    /// `/proc/PID/io` of the engine. `None` if it can't be opened.
    counters: Option<File>,
    page_bytes: u64,
    /// Number of model file pages that the engine read in the intervals collected so far.
    of_model: u64,
    /// Largest difference so far between the `read_bytes` counter and the size of these pages.
    /// `None` before the first interval.
    ahead_bytes: Option<u64>,
}

impl Elsewhere {
    pub fn new(process: Process, page_bytes: u64) -> Elsewhere {
        Elsewhere {
            counters: File::open(process.file("io")).ok(),
            page_bytes,
            of_model: 0,
            ahead_bytes: None,
        }
    }

    /// Returns the number of bytes read since the last call. `taken` is the interval that was just
    /// collected.
    pub fn since(&mut self, taken: &Taken, pages: &Pages) -> u64 {
        let own = |file: &InFile| file.added.saturating_sub(file.added_by_others);
        self.of_model += taken.files.iter().map(own).sum::<u64>();
        // The kernel adds a page to the page cache before it counts the bytes. Because we read the
        // byte counter first, a model page is never mistaken for another read.
        // KERNEL(7.0, 7.4): mm/readahead.c page_cache_ra_unbounded, block/blk-core.c submit_bio
        let Some(read_bytes) = self.counters.as_ref().and_then(read_bytes) else {
            return 0;
        };
        let of_model = self.of_model + pages.added_by_target();
        let ahead = read_bytes.saturating_sub(of_model * self.page_bytes);
        let before = self.ahead_bytes.unwrap_or(ahead);
        self.ahead_bytes = Some(ahead.max(before));
        ahead.saturating_sub(before)
    }
}

/// Returns how many bytes were read from disk on behalf of the process since it started.
fn read_bytes(counters: &File) -> Option<u64> {
    let mut text = [0; 512];
    let len = counters.read_at(&mut text, 0).ok()?;
    field(str::from_utf8(&text[..len]).ok()?, "read_bytes")
}

/// Returns the value of a `name: value` line.
fn field(text: &str, name: &str) -> Option<u64> {
    let line = text.lines().find_map(|line| line.strip_prefix(name))?;
    let number = line.strip_prefix(':')?.split_whitespace().next()?;
    number.parse().ok()
}
