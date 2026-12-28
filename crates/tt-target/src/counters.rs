//! Per-process counters from `/proc`: CPU time, memory usage and disk reads.

use std::{fs::File, os::unix::fs::FileExt};

use tt_probe::{FileEvents, PageInterval, PageProbes};
use tt_session::{ProcessCounters, Time};

use crate::{
    memory::{Mappings, Process},
    system,
};

/// Returns the current counters of the process, or `None` if it has exited.
pub fn process_counters(process: Process, at: Time) -> Option<ProcessCounters> {
    let field = |file: &str, name: &str| field(&process.read_text(file).ok()?, name);
    let used = system::ticks_to_duration(process.stat()?.used_ticks);
    Some(ProcessCounters {
        at,
        cpu_ns: u64::try_from(used.as_nanos()).ok()?,
        read_bytes: field("io", "read_bytes").unwrap_or(0),
        swap_bytes: field("status", "VmSwap").unwrap_or(0).saturating_mul(1024),
    })
}

/// Returns the size of the process's anonymous and shared memory, resident or swapped out. GPU
/// memory isn't counted anywhere, so for a process that uses a GPU this returns `u64::MAX`.
/// KERNEL(7.0, 7.4): fs/proc/task_mmu.c task_mem, mm/hugetlb.c hugetlb_report_usage
pub fn anonymous_bytes(process: Process, maps: &Mappings) -> u64 {
    let gpu_devices = ["/dev/dri/", "/dev/kfd", "/dev/nvidia"];
    if maps
        .iter()
        .any(|mapping| gpu_devices.iter().any(|gpu| mapping.path.starts_with(gpu)))
    {
        return u64::MAX;
    }
    let status = process.read_text("status").unwrap_or_default();
    let kib = |name| field(&status, name).unwrap_or(0);
    let all = ["RssAnon", "RssShmem", "VmSwap", "HugetlbPages"].map(kib);
    all.into_iter()
        .fold(0, u64::saturating_add)
        .saturating_mul(1024)
}

/// Measures what the engine reads from disk besides the pages of its model files: swapped-out
/// memory, evicted pages of its own code, and direct I/O. The result is never too high. It can be
/// too low on file systems with compression, where a page takes less I/O than its size.
pub struct OtherReads {
    /// `/proc/PID/io` of the engine. `None` if it can't be opened.
    io_file: Option<File>,
    page_bytes: u64,
    /// Number of model file pages that the engine read in the intervals collected so far.
    model_pages: u64,
    /// Largest difference so far between the `read_bytes` counter and the size of these pages.
    /// `None` before the first interval.
    max_difference: Option<u64>,
}

impl OtherReads {
    pub fn new(process: Process, page_bytes: u64) -> OtherReads {
        OtherReads {
            io_file: File::open(process.file("io")).ok(),
            page_bytes,
            model_pages: 0,
            max_difference: None,
        }
    }

    /// Returns the number of bytes read since the last call. `interval` is the interval that was
    /// just collected.
    pub fn update(&mut self, interval: &PageInterval, pages: &PageProbes) -> u64 {
        let own = |file: &FileEvents| file.added.saturating_sub(file.added_by_others);
        self.model_pages += interval.files.iter().map(own).sum::<u64>();
        // The kernel adds a page to the page cache before it counts the bytes. Because we read the
        // byte counter first, a model page is never mistaken for another read.
        // KERNEL(7.0, 7.4): mm/readahead.c page_cache_ra_unbounded, block/blk-core.c submit_bio
        let Some(read_bytes) = self.io_file.as_ref().and_then(read_bytes) else {
            return 0;
        };
        let model_pages = self.model_pages + pages.added_by_target();
        let difference = read_bytes.saturating_sub(model_pages * self.page_bytes);
        let before = self.max_difference.unwrap_or(difference);
        self.max_difference = Some(difference.max(before));
        difference.saturating_sub(before)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{files::tests::Shell, info};

    #[test]
    fn memory_is_measured_if_the_process_name_is_cut_off_in_a_character() {
        let mut shell = Shell::new(&[]);
        shell.run("printf 'llama-server-f\\303\\274' > /proc/$$/comm\n".to_owned());
        let process = shell.process();
        let target = info::target(process).unwrap();
        assert_eq!(target.program, "llama-server-f\u{fffd}");
        assert!(anonymous_bytes(process, &process.mappings().unwrap()) > 0);
    }
}
