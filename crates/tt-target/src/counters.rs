//! What the kernel counts for every process, and what follows from it for the engine.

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

/// The counters of the process. None when it has just ended.
pub fn alive(process: Process, at: Time) -> Option<Alive> {
    let read = |name: &str| fs::read_to_string(process.file(name)).ok();
    let field = |file: &str, name: &str| field(&read(file)?, name);
    // The name of the program stands in brackets and can hold anything, so the fields are counted
    // from the last bracket on. The time in user mode is the 12th behind it, that in the kernel the
    // 13th.
    let stat = read("stat")?;
    let mut times = stat.rsplit_once(')')?.1.split_whitespace().skip(11);
    let mut ticks = || times.next()?.parse::<u64>().ok();
    let ticks = ticks()?.checked_add(ticks()?)?;
    Some(Alive {
        at,
        cpu_ns: ticks.checked_mul(1_000_000_000 / system::ticks_per_second()?)?,
        read_bytes: field("io", "read_bytes").unwrap_or(0),
        swap_bytes: field("status", "VmSwap").unwrap_or(0).saturating_mul(1024),
    })
}

/// How much memory of its own a process has, in RAM or swapped out. What a GPU holds for it is not
/// counted anywhere, so with one this is the largest number.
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

/// How much the engine reads that does not end up in the pages of its model files: what comes back
/// from swap, parts of its own program that had left RAM, and all that it reads past the cache. It is
/// never too much. It is too little where a page costs less than its size, as on a file system that
/// compresses.
pub struct Elsewhere {
    /// Its own counters. None when they cannot be read.
    counters: Option<File>,
    page_bytes: u64,
    /// How many pages of the model files it has added in the periods that were taken.
    of_model: u64,
    /// The most by which its own counter was ahead of that. None before the first period.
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

    /// How much it was since the last time. This period was just taken.
    pub fn since(&mut self, taken: &Taken, pages: &Pages) -> u64 {
        let own = |file: &InFile| file.added.saturating_sub(file.added_by_others);
        self.of_model += taken.files.iter().map(own).sum::<u64>();
        // The kernel adds a page first and counts its bytes a moment later. In this order nothing of
        // the model is taken for something else.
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

/// What the process has caused to be read from any disk since it began.
fn read_bytes(counters: &File) -> Option<u64> {
    let mut text = [0; 512];
    let len = counters.read_at(&mut text, 0).ok()?;
    field(str::from_utf8(&text[..len]).ok()?, "read_bytes")
}

/// The number behind this name, in a text with a line for each.
fn field(text: &str, name: &str) -> Option<u64> {
    let line = text.lines().find_map(|line| line.strip_prefix(name))?;
    let number = line.strip_prefix(':')?.split_whitespace().next()?;
    number.parse().ok()
}
