//! Checks which pages of the model files the engine has accessed, using the accessed bits in its
//! page tables. This also works for engines whose passes can't be traced.
//!
//! The CPU sets this bit when it loads a page table entry into its TLB. In each round, a separate
//! thread reads the bits of the selected pages and clears those that are set. Pages whose bit is
//! set again in the next round were accessed in the meantime.

use std::{
    collections::BTreeMap,
    fs::{self, File, TryLockError},
    io::ErrorKind,
    os::unix::fs::{FileExt, MetadataExt},
    sync::mpsc::{Receiver, RecvTimeoutError},
    time::{Duration, Instant},
};

use tt_model::PageRange;
use tt_probe::{MappedPage, PageTables};
use tt_session::{Reason, UncheckedReason};

use crate::{
    memory::{Address, FileId, Mappings, Process},
    system::now_ns,
    trace::probe_error_reason,
};

/// Minimum time between two rounds.
const MIN_PAUSE: Duration = Duration::from_millis(250);
/// The time between two rounds is at least this many times the duration of a round, so that the
/// thread needs at most 5% of a CPU.
const PAUSE_FACTOR: u32 = 20;
/// Maximum time between two rounds. A round can take very long if the machine stalls.
const MAX_PAUSE: Duration = Duration::from_secs(10);
/// Number of bits to clear before they are read again. The engine can access a page in between, and
/// a small number keeps that time short.
const BATCH: usize = 64;
/// How often to try to clear a bit. If it's set again because the engine has just accessed the
/// page, the next attempt usually succeeds.
const MAX_ATTEMPTS: u32 = 3;
/// Maximum number of pages to compare with `pagemap`.
const COMPARED_PAGES: usize = 16;

/// A page of a model file that is checked.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CheckedPage {
    /// Index in [`CheckRequest::files`].
    pub file: usize,
    /// Page number in the file.
    pub page: u64,
    /// The pages that contain nothing but the tensor or expert that this page stands for.
    pub own: PageRange,
}

/// Replaces all earlier requests.
#[derive(Default, Debug)]
pub struct CheckRequest {
    /// Copied into the results, so that stale ones can be ignored.
    pub id: u64,
    /// The files as they appear in `/proc/PID/maps`. `None` for a file that was replaced.
    pub files: Vec<Option<FileId>>,
    pub pages: Vec<CheckedPage>,
}

/// What the accessed bits show about a page. If a file is mapped more than once, the highest value
/// counts.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum PageAccess {
    /// No access was seen.
    NotSeen,
    /// It's unknown whether the page was accessed.
    Unknown(UncheckedReason),
    Accessed,
}

/// The accesses between two rounds.
#[derive(PartialEq, Eq, Debug)]
pub struct CheckedWindow {
    /// The `id` of the request.
    pub request: u64,
    /// `CLOCK_MONOTONIC` time.
    pub start_ns: u64,
    pub end_ns: u64,
    /// One entry per page of the request.
    pub accesses: Vec<PageAccess>,
}

#[derive(PartialEq, Eq, Debug)]
pub enum CheckResult {
    Window(CheckedWindow),
    /// Accessed bits can't be checked. No more results follow.
    Failed(Reason),
}

/// The kernel's idle page tracking. It clears accessed bits in all processes that have mapped a
/// folio, and tells the page reclaim about the accesses that they stood for.
struct IdleBitmap(File);

impl IdleBitmap {
    fn open() -> Result<IdleBitmap, Reason> {
        let file = File::options()
            .write(true)
            .open("/sys/kernel/mm/page_idle/bitmap");
        let file = file.map_err(|error| match error.kind() {
            ErrorKind::NotFound => {
                Reason::KernelLacks("idle page tracking (CONFIG_IDLE_PAGE_TRACKING)".to_owned())
            }
            ErrorKind::PermissionDenied => Reason::NeedsRoot,
            _ => Reason::KernelRejected(format!("access to idle page tracking: {error}")),
        })?;
        // Two instances of tensortop would clear each other's bits. Other programs don't take this
        // lock.
        file.try_lock().map_err(|error| {
            let error = match error {
                TryLockError::WouldBlock => "another tensortop is using it".to_owned(),
                TryLockError::Error(error) => error.to_string(),
            };
            Reason::KernelRejected(format!("exclusive use of idle page tracking: {error}"))
        })?;
        Ok(IdleBitmap(file))
    }

    /// Clears the accessed bits of these folios, which are given by their first page frame. The
    /// kernel skips a folio without an error if it's locked, or if it's so new that it isn't on an
    /// LRU list yet. So errors are ignored here, and the entries have to be read again.
    /// KERNEL(7.0, 7.4): mm/page_idle.c page_idle_bitmap_write
    fn clear(&self, folios: impl Iterator<Item = u64>) {
        let mut words: BTreeMap<u64, u64> = BTreeMap::new();
        for frame in folios {
            *words.entry(frame / 64).or_default() |= 1 << (frame % 64);
        }
        for (index, word) in words {
            let _ = self
                .0
                .write_at(&word.to_ne_bytes(), index.saturating_mul(8));
        }
    }
}

/// How the pages are mapped at the end of a round, after the bits were cleared.
struct Baseline {
    targets: Vec<Target>,
    entries: Vec<Option<MappedPage>>,
    at_ns: u64,
}

/// Index of a page in the request, and its address in the engine.
type Target = (usize, u64);

pub struct AccessChecker {
    process: Process,
    page_bytes: u64,
    page_tables: PageTables,
    bitmap: IdleBitmap,
    /// Set once the page frame numbers of the eBPF program were compared with those of the kernel.
    is_verified: bool,
}

impl AccessChecker {
    pub fn new(
        process: Process,
        page_bytes: u64,
        page_tables: PageTables,
    ) -> Result<AccessChecker, Reason> {
        Ok(AccessChecker {
            process,
            page_bytes,
            page_tables,
            bitmap: IdleBitmap::open()?,
            is_verified: false,
        })
    }

    /// Checks the pages of the latest request until the channel is closed.
    pub fn run(mut self, requests: &Receiver<CheckRequest>, mut send: impl FnMut(CheckResult)) {
        let (mut request, mut baseline) = (CheckRequest::default(), None);
        let mut pause = Duration::ZERO;
        loop {
            // Without any pages to check, wait for the next request.
            let next = match request.pages.is_empty() {
                true => requests.recv().map_err(|_| RecvTimeoutError::Disconnected),
                false => requests.recv_timeout(pause),
            };
            match next {
                Ok(next) => (request, baseline) = (next, None),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return,
            }
            let began = Instant::now();
            match self.round(&request, baseline.take()) {
                Ok((window, next)) => {
                    baseline = next;
                    if let Some(window) = window {
                        send(CheckResult::Window(window));
                    }
                }
                Err(reason) => return send(CheckResult::Failed(reason)),
            }
            pause = began.elapsed().saturating_mul(PAUSE_FACTOR);
            pause = pause.clamp(MIN_PAUSE, MAX_PAUSE);
        }
    }

    /// Reads the accessed bits, compares them with those at the end of the last round, and clears
    /// them. Returns the accesses since the last round, and the baseline for the next one. There
    /// are none if the pages are mapped at other addresses now, or if the process has exited.
    fn round(
        &mut self,
        request: &CheckRequest,
        last: Option<Baseline>,
    ) -> Result<(Option<CheckedWindow>, Option<Baseline>), Reason> {
        // An exiting process loses its mappings first.
        let maps = self.process.mappings().unwrap_or_default();
        if maps.is_empty() {
            return Ok((None, None));
        }
        let targets = find_targets(request, &maps, self.page_bytes);
        // All accesses before this time are found.
        let end_ns = now_ns();
        let Some(mut entries) = self.read(&targets)? else {
            return Ok((None, None));
        };
        let is_verified = self.verify(&targets)?;
        let last = last.filter(|last| is_verified && last.targets == targets);
        let window = last.map(|last| CheckedWindow {
            request: request.id,
            start_ns: last.at_ns,
            end_ns,
            accesses: self.compare(request, &last, &entries),
        });
        self.clear(&targets, &mut entries)?;
        let baseline = Baseline {
            targets,
            entries,
            at_ns: now_ns(),
        };
        Ok((window, Some(baseline)))
    }

    /// Returns the page table entries at these addresses, or `None` if the process has exited.
    fn read(&self, targets: &[Target]) -> Result<Option<Vec<Option<MappedPage>>>, Reason> {
        let addresses: Vec<u64> = targets.iter().map(|(_, address)| *address).collect();
        let entries = self.page_tables.read(self.process.0, &addresses);
        let entries = entries.map_err(|error| probe_error_reason(&error))?;
        let is_running = || self.process.mappings().is_ok_and(|maps| !maps.is_empty());
        match entries.is_none() && is_running() {
            true => Err(missing_tables_reason()),
            false => Ok(entries),
        }
    }

    /// Clears the accessed bits that are set in `entries`, and replaces these entries by the ones
    /// after that. If a bit can't be cleared, it stays set there.
    fn clear(&self, targets: &[Target], entries: &mut [Option<MappedPage>]) -> Result<(), Reason> {
        let is_accessed = |entry: Option<MappedPage>| entry.is_some_and(|entry| entry.accessed);
        let accessed: Vec<usize> = (0..entries.len())
            .filter(|index| is_accessed(entries[*index]))
            .collect();
        for batch in accessed.chunks(BATCH) {
            let mut left = batch.to_vec();
            for _ in 0..MAX_ATTEMPTS {
                let folios = left.iter().filter_map(|index| entries[*index]);
                self.bitmap.clear(folios.map(|entry| entry.folio));
                let again: Vec<Target> = left.iter().map(|index| targets[*index]).collect();
                let again = self.read(&again)?;
                // If the process has exited, nothing is mapped anymore.
                let again = again.unwrap_or_else(|| vec![None; left.len()]);
                for (index, entry) in left.iter().zip(again) {
                    entries[*index] = entry;
                }
                left.retain(|index| is_accessed(entries[*index]));
                if left.is_empty() {
                    break;
                }
            }
        }
        Ok(())
    }

    /// Returns which pages were accessed since the last round.
    fn compare(
        &self,
        request: &CheckRequest,
        last: &Baseline,
        now: &[Option<MappedPage>],
    ) -> Vec<PageAccess> {
        let mut accesses: Vec<Option<PageAccess>> = vec![None; request.pages.len()];
        let entries = last.targets.iter().zip(last.entries.iter().zip(now));
        for ((index, address), (before, after)) in entries {
            let page = &request.pages[*index];
            let is_own = |entry_pages| {
                let pages_before = address / self.page_bytes % entry_pages;
                is_covered_by_own_pages(page, pages_before, entry_pages)
            };
            let access = access_between(*before, *after, is_own);
            accesses[*index] = accesses[*index].max(Some(access));
        }
        let not_mapped = PageAccess::Unknown(UncheckedReason::NotMapped);
        let accesses = accesses.into_iter();
        accesses
            .map(|access| access.unwrap_or(not_mapped))
            .collect()
    }

    /// Compares the page frame numbers of a few pages with `/proc/PID/pagemap`. If they differ, the
    /// page tables have an unknown layout or belong to another process. Returns false if none of the
    /// pages is in RAM, so that this has to be repeated.
    fn verify(&mut self, targets: &[Target]) -> Result<bool, Reason> {
        // If the engine hasn't mapped any of the pages, no entry was read that could be wrong.
        if self.is_verified || targets.is_empty() {
            return Ok(true);
        }
        let Ok(pagemap) = File::open(self.process.file("pagemap")) else {
            return Ok(false);
        };
        let frame = |(_, address): &Target| page_frame(&pagemap, address / self.page_bytes);
        let mapped = targets
            .iter()
            .filter_map(|target| Some((*target, frame(target)?)));
        let (mapped, frames): (Vec<Target>, Vec<u64>) = mapped.take(COMPARED_PAGES).unzip();
        // The kernel reports 0 to processes that lack a capability.
        // KERNEL(7.0, 7.4): fs/proc/task_mmu.c pagemap_read
        if !frames.is_empty() && frames.iter().all(|frame| *frame == 0) {
            return Err(Reason::NeedsRoot);
        }
        let entries = self.read(&mapped)?.unwrap_or_default();
        let mut is_wrong = false;
        for ((target, expected), entry) in mapped.iter().zip(&frames).zip(&entries) {
            if entry.is_some_and(|entry| entry.frame == *expected) {
                self.is_verified = true;
                return Ok(true);
            }
            // The kernel can move or evict a page at any time. The entry is only wrong if the page
            // is still in the same frame.
            is_wrong |= frame(target) == Some(*expected);
        }
        match is_wrong {
            true => Err(missing_tables_reason()),
            false => Ok(false),
        }
    }

    /// Tests this source with pages that were just written. Returns whether the accessed bit of at
    /// least one of them was set and could be cleared.
    pub fn test(&mut self, written: &[Address]) -> Result<bool, Reason> {
        let targets: Vec<Target> = written.iter().map(|address| (0, address.0)).collect();
        let is_verified = self.verify(&targets)?;
        let before = self.read(&targets)?.unwrap_or_default();
        let mut after = before.clone();
        self.clear(&targets, &mut after)?;
        let mut entries = before.iter().zip(&after);
        let has_worked = entries.any(|entries| match entries {
            (Some(before), Some(after)) => before.accessed && !after.accessed,
            _ => false,
        });
        Ok(is_verified && has_worked)
    }
}

/// Returns why the eBPF program can't find the page tables of a running process.
fn missing_tables_reason() -> Reason {
    /// Inode number of the initial PID namespace.
    /// KERNEL(7.0, 7.4): include/uapi/linux/nsfs.h PID_NS_INIT_INO
    const INITIAL: u64 = 0xefff_fffc;
    let namespace = fs::metadata("/proc/self/ns/pid").map(|namespace| namespace.ino());
    let missing = match namespace {
        // Older kernels look up the PID outside of the container.
        Ok(namespace) if namespace != INITIAL => {
            "support for reading page tables from inside a container"
        }
        _ => "supported page table layout",
    };
    Reason::KernelLacks(missing.to_owned())
}

/// Returns the page frame number of a page according to a `pagemap` file, or `None` if the page
/// isn't in RAM.
fn page_frame(pagemap: &File, page: u64) -> Option<u64> {
    // KERNEL(7.0, 7.4): fs/proc/task_mmu.c PM_PRESENT, PM_PFRAME_BITS
    const PRESENT: u64 = 1 << 63;
    const FRAME: u64 = (1 << 55) - 1;
    let mut entry = [0; 8];
    pagemap.read_exact_at(&mut entry, page * 8).ok()?;
    let entry = u64::from_ne_bytes(entry);
    (entry & PRESENT != 0).then_some(entry & FRAME)
}

/// Returns where the engine has mapped the pages. A page can be mapped several times or not at all.
fn find_targets(request: &CheckRequest, maps: &Mappings, page_bytes: u64) -> Vec<Target> {
    let mut targets = Vec::new();
    for mapping in maps.iter().filter(|mapping| mapping.file.is_some()) {
        let mut files = request.files.iter();
        let Some(file) = files.position(|file| *file == mapping.file) else {
            continue;
        };
        let first = mapping.offset_bytes / page_bytes;
        let end = first + (mapping.end.0 - mapping.start.0) / page_bytes;
        for (index, page) in request.pages.iter().enumerate() {
            if page.file == file && (first..end).contains(&page.page) {
                let offset_bytes = (page.page - first) * page_bytes;
                targets.push((index, mapping.start.0 + offset_bytes));
            }
        }
    }
    targets
}

/// Whether a page table entry only maps pages that belong to the same tensor or expert.
/// `pages_before` is the number of pages that it maps before this one.
fn is_covered_by_own_pages(page: &CheckedPage, pages_before: u64, entry_pages: u64) -> bool {
    let first = page.page.checked_sub(pages_before);
    first.is_some_and(|first| page.own.start <= first && first + entry_pages <= page.own.end)
}

/// Decides from the entries of a page at the start and at the end of a window whether the page was
/// accessed in between. `is_own` returns whether an entry with this number of pages only maps pages
/// of the same tensor or expert.
fn access_between(
    before: Option<MappedPage>,
    after: Option<MappedPage>,
    is_own: impl Fn(u64) -> bool,
) -> PageAccess {
    let changed = PageAccess::Unknown(UncheckedReason::Changed);
    let removed = PageAccess::Unknown(UncheckedReason::RemovedEntry);
    let (before, after) = match (before, after) {
        (None, None) => return PageAccess::NotSeen,
        (Some(before), None) if !before.accessed => return removed,
        (Some(before), Some(after)) => (before, after),
        // The bit of a new entry is already set, even if only a neighbor of the page was accessed.
        _ => return changed,
    };
    // A bit that couldn't be cleared doesn't show when the page was accessed.
    if before.accessed {
        return changed;
    }
    // The kernel has moved the page. If the CPU has the L1TF bug, the new entry is always clear,
    // because the entry that the kernel uses during the move has no space for the bit.
    // KERNEL(7.0, 7.4): include/linux/swapops.h migration_entry_supports_ad
    if before.frame != after.frame {
        return if after.accessed { changed } else { removed };
    }
    match after.accessed {
        false => PageAccess::NotSeen,
        // The kernel has replaced the entries of single pages by one for a huge page.
        true if after.entry_pages > before.entry_pages => changed,
        // If the kernel splits a huge page, every page inherits its bit. So the larger entry counts.
        true if is_own(before.entry_pages) => PageAccess::Accessed,
        true => PageAccess::Unknown(UncheckedReason::SharedEntry),
    }
}

#[cfg(test)]
mod tests {
    use tt_fixtures::Mapper;

    use super::*;
    use crate::{files::tests::Directory, system};

    const NOT_MAPPED: PageAccess = PageAccess::Unknown(UncheckedReason::NotMapped);
    const CHANGED: PageAccess = PageAccess::Unknown(UncheckedReason::Changed);
    const REMOVED: PageAccess = PageAccess::Unknown(UncheckedReason::RemovedEntry);
    const SHARED: PageAccess = PageAccess::Unknown(UncheckedReason::SharedEntry);

    fn page(file: usize, page: u64, own: [u64; 2]) -> CheckedPage {
        let [start, end] = own;
        let own = PageRange { start, end };
        CheckedPage { file, page, own }
    }

    #[test]
    fn targets_are_found_in_all_mappings_of_a_file() {
        let maps = Mappings::parse(
            "10000-14000 r--p 00002000 08:01 7   /model.gguf\n\
             20000-21000 r--p 00000000 08:01 8   /other\n\
             30000-32000 rw-p 00000000 00:00 0 \n\
             40000-42000 r--s 00004000 08:01 7   /model.gguf\n\
             50000-59000 r--p 00000000 08:01 9   /second.gguf\n",
        );
        let file = |inode| {
            let device = "08:01".to_owned();
            Some(FileId { device, inode })
        };
        let pages = [
            (0, 1),
            (0, 2),
            (0, 5),
            (0, 6),
            (1, 3),
            (2, 0),
            (2, 8),
            (2, 9),
        ];
        let request = CheckRequest {
            id: 1,
            // The second file was replaced.
            files: vec![file(7), None, file(9)],
            pages: pages
                .map(|(file, number)| page(file, number, [0, 9]))
                .to_vec(),
        };
        let expected = [
            (1, 0x10000),
            (2, 0x13000),
            (2, 0x41000),
            (5, 0x50000),
            (6, 0x58000),
        ];
        assert_eq!(find_targets(&request, &maps, 4096), expected);
    }

    #[test]
    fn access_is_only_certain_if_the_entry_belongs_to_one_piece() {
        let entry = |entry_pages, frame, accessed| {
            let folio = 0;
            Some(MappedPage {
                entry_pages,
                frame,
                folio,
                accessed,
            })
        };
        // The page is number 1000 in the file, and its tensor has the pages 512 to 1535. So a huge
        // page of 512 pages belongs to it, and one of 1,024 pages doesn't.
        let own = page(0, 1000, [512, 1536]);
        let between = |before, after| {
            access_between(before, after, |pages| {
                is_covered_by_own_pages(&own, 1000 % pages, pages)
            })
        };
        let (clear, set) = (entry(1, 7, false), entry(1, 7, true));
        let huge = |accessed| entry(512, 7, accessed);
        let larger = |accessed| entry(1024, 7, accessed);
        for (before, after, expected) in [
            (None, None, PageAccess::NotSeen),
            (clear, clear, PageAccess::NotSeen),
            (clear, set, PageAccess::Accessed),
            (huge(false), huge(false), PageAccess::NotSeen),
            (huge(false), huge(true), PageAccess::Accessed),
            // Nothing in a huge page was accessed, so the page wasn't either.
            (larger(false), larger(false), PageAccess::NotSeen),
            (larger(false), larger(true), SHARED),
            // A huge page was split, and the small entries have inherited its bit.
            (huge(false), set, PageAccess::Accessed),
            (larger(false), set, SHARED),
            // The page was mapped or evicted.
            (None, set, CHANGED),
            (clear, None, REMOVED),
            // Its content was moved to another page frame.
            (clear, entry(1, 8, true), CHANGED),
            (clear, entry(1, 8, false), REMOVED),
            // Small entries were replaced by one for a huge page.
            (clear, huge(true), CHANGED),
            // The bit couldn't be cleared.
            (set, set, CHANGED),
            (set, None, CHANGED),
        ] {
            assert_eq!(between(before, after), expected, "{before:?}, {after:?}");
        }
        // A small tensor never has an entry of its own.
        let small = |pages| is_covered_by_own_pages(&page(0, 7, [8, 8]), 0, pages);
        assert!(!small(1));
    }

    /// The process reads the pages that the test tells it to, and flushes its TLB before that.
    #[test]
    #[ignore = "needs root"]
    fn root_accessed_pages_of_a_process_are_found() {
        const PAGES: u64 = 3000;
        let _lock = tt_fixtures::lock_idle_page_tracking().unwrap();
        let dir = Directory::new("accessed");
        let path = dir.0.join("model.gguf");
        let page_bytes = system::page_bytes().unwrap();
        let bytes = usize::try_from(PAGES * page_bytes).unwrap();
        fs::write(&path, vec![7; bytes]).unwrap();
        let mut process = Mapper::start(&path, &[]).unwrap();
        let target = Process(i32::try_from(process.pid()).unwrap());
        let maps = target.mappings().unwrap();
        let mapping = maps
            .iter()
            .find(|mapping| mapping.path.ends_with("model.gguf"));
        let mapping = mapping.unwrap();
        assert_ne!(mapping.start, Address::NONE);

        let new_checker = || AccessChecker::new(target, page_bytes, PageTables::load().unwrap());
        let mut checker = new_checker().unwrap();
        // Another one would clear the same bits.
        let second = new_checker().err().unwrap();
        let expected = "exclusive use of idle page tracking: another tensortop is using it";
        assert_eq!(second, Reason::KernelRejected(expected.to_owned()));

        // Every 100th page. The last one is past the end of the file.
        let pages: Vec<CheckedPage> = (0..=30).map(|n| page(0, 100 * n, [0, PAGES])).collect();
        let request = CheckRequest {
            id: 5,
            files: vec![mapping.file.clone()],
            pages,
        };
        // Nothing was read yet, so there is no entry to compare with `pagemap`.
        let (window, baseline) = checker.round(&request, None).unwrap();
        assert_eq!(window, None);
        let (window, _) = checker.round(&request, baseline).unwrap();
        assert_eq!(window, None);
        assert!(!checker.is_verified);
        // This isn't necessary for a file that isn't mapped.
        let other = CheckRequest {
            id: 4,
            files: vec![None],
            pages: vec![page(0, 0, [0, 1])],
        };
        let (_, baseline) = checker.round(&other, None).unwrap();
        let (window, _) = checker.round(&other, baseline).unwrap();
        assert_eq!(window.unwrap().accesses, [NOT_MAPPED]);

        let read = |process: &mut Mapper, first: u64, end: u64| {
            process.read(first * page_bytes, end * page_bytes).unwrap();
        };
        read(&mut process, 0, PAGES);
        process.flush().unwrap();
        let (_, mut baseline) = checker.round(&request, None).unwrap();
        assert!(checker.is_verified);
        let results = |of: &dyn Fn(usize) -> PageAccess| -> Vec<PageAccess> {
            let access = |index| if index == 30 { NOT_MAPPED } else { of(index) };
            (0..=30).map(access).collect()
        };
        for (first, end, expected) in [
            (0, 1, vec![0]),
            (100, 101, vec![1]),
            // No page that is checked.
            (101, 200, vec![]),
            (0, 0, vec![]),
            (1000, 1301, vec![10, 11, 12, 13]),
            (0, PAGES, (0..30).collect()),
        ] {
            process.flush().unwrap();
            read(&mut process, first, end);
            let window;
            (window, baseline) = checker.round(&request, baseline).unwrap();
            let window = window.unwrap();
            assert_eq!(window.request, 5);
            assert!(window.start_ns < window.end_ns);
            let expected = results(&|index| match expected.contains(&index) {
                true => PageAccess::Accessed,
                false => PageAccess::NotSeen,
            });
            assert_eq!(window.accesses, expected, "pages {first} to {end}");
        }
        // The entry of page 200 is removed, as during an eviction, and then the page is read again.
        for expected in [REMOVED, CHANGED] {
            match expected {
                REMOVED => process.unmap_page(200 * page_bytes).unwrap(),
                _ => read(&mut process, 200, 201),
            }
            let window;
            (window, baseline) = checker.round(&request, baseline).unwrap();
            let expected = results(&|index| match index {
                2 => expected,
                _ => PageAccess::NotSeen,
            });
            assert_eq!(window.unwrap().accesses, expected);
        }
        process.exit().unwrap();
        let (window, baseline) = checker.round(&request, baseline).unwrap();
        assert!(window.is_none() && baseline.is_none());
    }
}
