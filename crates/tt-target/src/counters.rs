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
/// memory and evicted pages of its own code. On some file systems this includes model files that it
/// reads with direct I/O, because the kernel doesn't report such reads.
///
/// The result can be too low on file systems with compression, where a page takes less I/O than its
/// size. If tracing starts during a direct read, it can be wrong by the size of this read. What is
/// read while a direct read is in progress can be reported in a later interval.
pub struct OtherReads {
    /// `/proc/PID/io` of the engine. `None` if it can't be opened.
    io_file: Option<File>,
    page_bytes: u64,
    /// Number of model file pages that the engine read in the intervals collected so far.
    model_pages: u64,
    /// Largest difference so far between the `read_bytes` counter and what was read of the model
    /// files. `None` before the first interval.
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
        // The kernel adds a page to the page cache, or reports the start of a direct read, before it
        // counts the bytes. Because we read the byte counter first, a read of the model isn't
        // mistaken for another one.
        // KERNEL(7.0, 7.4): mm/readahead.c page_cache_ra_unbounded, fs/iomap/direct-io.c
        // __iomap_dio_rw, block/blk-core.c submit_bio
        let read_bytes = self.io_file.as_ref().and_then(read_bytes);
        let new_pages = pages.added_by_target();
        self.add(
            interval,
            read_bytes,
            new_pages,
            pages.direct_bytes_by_target(),
        )
    }

    /// `new_pages` were added to the page cache after the interval. `direct_bytes` is the size of
    /// all direct reads so far, including those that are in progress.
    fn add(
        &mut self,
        interval: &PageInterval,
        read_bytes: Option<u64>,
        new_pages: u64,
        direct_bytes: u64,
    ) -> u64 {
        let own = |file: &FileEvents| file.added.saturating_sub(file.added_by_others);
        self.model_pages += interval.files.iter().map(own).sum::<u64>();
        let Some(read_bytes) = read_bytes else {
            return 0;
        };
        let cached_bytes = (self.model_pages + new_pages) * self.page_bytes;
        let without = |direct_bytes| read_bytes.saturating_sub(cached_bytes + direct_bytes);
        let difference = without(direct_bytes);
        let before = self.max_difference.unwrap_or_else(|| {
            // The kernel may have counted only a part of a direct read that is in progress. If all
            // of it was subtracted here, the rest would be reported as other data later.
            let ended = |file: &FileEvents| file.direct_bytes.saturating_sub(file.direct_by_others);
            without(interval.files.iter().map(ended).sum())
        });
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

    fn other_reads() -> OtherReads {
        OtherReads {
            io_file: None,
            page_bytes: 4096,
            model_pages: 0,
            max_difference: None,
        }
    }

    /// An interval in which the engine added this many pages to the page cache, and in which direct
    /// reads of this size ended.
    fn interval(added: u64, direct_bytes: u64) -> PageInterval {
        PageInterval {
            files: vec![FileEvents {
                added,
                direct_bytes,
                ..FileEvents::default()
            }],
            ..PageInterval::default()
        }
    }

    #[test]
    fn reads_of_the_model_are_not_other_reads() {
        let mut other = other_reads();
        let read = |pages: u64, more: u64| Some(100_000 + pages * 4096 + more);
        // What was read before the first interval ended doesn't count.
        assert_eq!(other.add(&interval(2, 0), read(2, 0), 0, 0), 0);
        assert_eq!(other.add(&interval(3, 8192), read(7, 0), 0, 8192), 0);
        // One page was added after the interval, and 512 bytes come from another file.
        assert_eq!(other.add(&interval(0, 0), read(8, 512), 1, 8192), 512);
        assert_eq!(other.add(&interval(1, 0), read(8, 512), 0, 8192), 0);
        let mut by_another_process = interval(5, 4096);
        by_another_process.files[0].added_by_others = 5;
        by_another_process.files[0].direct_by_others = 4096;
        assert_eq!(other.add(&by_another_process, read(8, 1024), 0, 8192), 512);
    }

    /// The first interval ends during a direct read of 64 KiB, of which the kernel has counted a
    /// quarter.
    #[test]
    fn direct_read_in_progress_is_not_reported_as_other_data() {
        const KIB: u64 = 1024;
        let mut other = other_reads();
        assert_eq!(other.add(&interval(0, 0), Some(116 * KIB), 0, 64 * KIB), 0);
        let after = Some(164 * KIB);
        assert_eq!(other.add(&interval(0, 64 * KIB), after, 0, 64 * KIB), 0);
        // During the next one, the engine reads 32 KiB from another file. This is reported when the
        // read has ended. The quarter from above is missing.
        let during = Some(212 * KIB);
        assert_eq!(other.add(&interval(0, 0), during, 0, 128 * KIB), 0);
        let after = Some(260 * KIB);
        assert_eq!(
            other.add(&interval(0, 64 * KIB), after, 0, 128 * KIB),
            16 * KIB
        );
    }
}
