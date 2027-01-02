//! Traces which pages of some files the kernel reads into the page cache and evicts, and which are
//! read with direct I/O, interval by interval.
//!
//! [`Intervals::current`] counts through the states of the intervals:
//!
//! - odd: the set of the previous interval has been collected. The next compute call may end the
//!   running interval, and so may [`PageProbes::end_interval`].
//! - even: an interval has just ended. [`EventReader::take_interval`] waits until its set has no
//!   writers left, reads the events up to this point, collects the set and makes the number odd.
//!
//! Both transitions add one. Only one thread makes the second one. Several can try the first one at
//! the same time, so it's a compare-and-exchange.
//!
//! An engine can open another model at any time. eBPF maps can't grow, so files that are added
//! later get their own maps and their own copy of the programs. All copies share the intervals.

use std::{
    array,
    fs::{self, File},
    io,
    ops::Range,
    os::{
        fd::{AsFd, AsRawFd, BorrowedFd},
        unix::fs::{FileExt, MetadataExt},
    },
    sync::{
        Mutex, OnceLock, PoisonError,
        atomic::{AtomicU64, Ordering::*},
    },
    thread,
    time::{Duration, Instant},
};

use libbpf_rs::{MapHandle, Object, ObjectBuilder, ProgramMut};

use crate::{
    load::{
        AttachedProbe, Error, EventReader, Programs, detach_all, map_error, open_map, rejected,
        run_program,
    },
    shared::{
        BLOCK_WORDS, Block, DirtyBlocks, Intervals, PageCounts, QueryResult, ReadCounts, Shared,
    },
};

static PROGRAMS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/pages.o"));

const PAGE_CACHE_EVENTS: [&str; 2] = ["on_added", "on_removed"];
/// Not available in all kernels.
const DIRECT_IO_EVENTS: [&str; 2] = ["on_direct_read_begin", "on_direct_read_end"];

/// Maximum number of times that files can be added. Each time takes 26 file descriptors, and the
/// usual limit per process is 1,024.
const MAX_GROUPS: usize = 32;

/// A traced file. This process has mapped it from its start, and has to keep the mapping until
/// [`PageProbes::remove_files`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MappedFile {
    pub address: u64,
    pub pages: u64,
    /// Page cache events are only reported for folios that have pages between these two. The second
    /// one is exclusive. Reads with direct I/O are always reported.
    pub traced: (u64, u64),
    /// Device number according to `stat`.
    pub device: u64,
}

impl MappedFile {
    /// Returns the device number in the format that the kernel uses internally.
    /// KERNEL(7.0, 7.4): include/linux/kdev_t.h `MKDEV`
    fn kernel_device(&self) -> u64 {
        let (major, minor) = (libc::major(self.device), libc::minor(self.device));
        u64::from(major) << 20 | u64::from(minor)
    }
}

/// Page cache events of 64 consecutive pages. The lowest bit is the first page.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct PageWord {
    /// Number of the first page, divided by 64.
    pub index: usize,
    /// Pages that were added.
    pub read: u64,
    /// Pages whose last event was their removal.
    pub evicted: u64,
    /// First pages of folios. Only valid where `read` is set.
    pub folio_starts: u64,
    /// Pages that were read with direct I/O, which doesn't change the page cache.
    pub direct: u64,
}

/// Page cache events and direct I/O of one file.
#[derive(Clone, PartialEq, Eq, Default, Debug)]
pub struct FileEvents {
    /// The words with events, in ascending order.
    pub words: Vec<PageWord>,
    /// Number of pages that were added. A page that was evicted and read again counts twice.
    pub added: u64,
    /// How many of them were added by a process other than the target.
    pub added_by_others: u64,
    /// Number of bytes that were read with direct I/O. What was read twice counts twice.
    pub direct_bytes: u64,
    /// How many of them were read by a process other than the target, or asynchronously. The kernel
    /// doesn't report the process of an asynchronous read.
    pub direct_by_others: u64,
}

/// The events of a finished interval.
#[derive(Clone, PartialEq, Eq, Default, Debug)]
pub struct PageInterval {
    pub number: u64,
    /// `CLOCK_MONOTONIC`.
    pub ended_ns: u64,
    /// One entry for each file that was traced when the interval was collected.
    pub files: Vec<FileEvents>,
}

/// State of 4,096 pages in the kernel's page cache, one bit per page.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct CachedPages {
    /// The page is cached, but its read may still be in progress.
    pub present: [u64; BLOCK_WORDS],
    /// The page has been read completely.
    pub uptodate: [u64; BLOCK_WORDS],
    /// The page is the first one of its folio.
    pub folio_starts: [u64; BLOCK_WORDS],
}

struct TracedFile {
    /// `None` after the file was removed. Locked while the mapping is in use.
    mapping: Mutex<Option<MappedFile>>,
    first_block: usize,
    blocks: usize,
    /// Kernel address of the file's `struct address_space`.
    address_space: u64,
    read_ahead_pages: u64,
    file_system: u64,
}

/// Returns the page frame number of a page in our memory, or `None` if the kernel hides it because
/// we lack `CAP_SYS_ADMIN`.
/// KERNEL(7.0, 7.4): fs/proc/task_mmu.c `pagemap_read`, `PM_PFRAME_MASK`
fn page_frame(address: u64, page_bytes: u64) -> Option<u64> {
    let mut entry = [0; 8];
    let pages = File::open("/proc/self/pagemap").ok()?;
    let offset = address / page_bytes * 8;
    pages.read_exact_at(&mut entry, offset).ok()?;
    let frame = u64::from_ne_bytes(entry) & ((1 << 55) - 1);
    (frame != 0).then_some(frame)
}

/// Files that were added together. They have their own programs and maps.
struct FileGroup {
    programs: Object,
    blocks: Shared<Block>,
    /// Which blocks have events.
    dirty_blocks: Shared<DirtyBlocks>,
    counts: Shared<PageCounts>,
    /// Only one query can run at a time.
    query_result: Mutex<Shared<QueryResult>>,
    files: Vec<TracedFile>,
}

impl FileGroup {
    /// Loads the programs and tells them about the files. They don't record anything until they are
    /// attached.
    fn new(files: &[MappedFile], intervals: BorrowedFd<'_>) -> Result<FileGroup, Error> {
        let in_all =
            |f: &MappedFile| usize::try_from(f.pages.div_ceil(PageProbes::PAGES_PER_BLOCK));
        let sizes: Result<Vec<usize>, _> = files.iter().map(in_all).collect();
        let sizes = sizes.unwrap_or_default();
        let blocks: usize = sizes.iter().sum();
        let entries = |count: usize| u32::try_from(count.max(1)).unwrap_or(u32::MAX);

        let mut open = ObjectBuilder::default()
            .open_memory(PROGRAMS)
            .map_err(rejected("the page cache programs"))?;
        for mut map in open.maps_mut() {
            let result = match map.name().to_str() {
                Some("blocks") => map.set_max_entries(entries(blocks)),
                Some("dirty_blocks") => map.set_max_entries(entries(blocks.div_ceil(64))),
                Some("page_counts") => map.set_max_entries(entries(files.len())),
                Some("files") => map.set_max_entries(entries(files.len() * 2)),
                Some("intervals") => map.reuse_fd(intervals),
                _ => Ok(()),
            };
            result.map_err(rejected("the size of a page cache map"))?;
        }
        let programs = open.load().map_err(rejected("the page cache programs"))?;
        let mut group = FileGroup {
            blocks: open_map(&programs, "blocks")?,
            dirty_blocks: open_map(&programs, "dirty_blocks")?,
            counts: open_map(&programs, "page_counts")?,
            query_result: Mutex::new(open_map(&programs, "query_result")?),
            files: Vec::new(),
            programs,
        };
        group.find_page_structs();
        let mut first_block = 0;
        for (file, blocks) in files.iter().zip(sizes) {
            group.register_file(*file, first_block, blocks)?;
            first_block += blocks;
        }
        Ok(group)
    }

    fn program(&self, name: &str) -> Option<ProgramMut<'_>> {
        self.programs.progs_mut().find(|p| p.name() == name)
    }

    /// Tells the programs where the kernel's array of `struct page` is, with the help of a page of
    /// our own. They need it to distinguish files with the same inode number. Everything else also
    /// works if this fails, for example because we lack `CAP_SYS_ADMIN`.
    #[allow(unsafe_code, reason = "std has no API for memory mappings")]
    fn find_page_structs(&self) {
        // SAFETY: the call takes an integer and returns one.
        let page_bytes = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let Ok(size) = usize::try_from(page_bytes) else {
            return;
        };
        let (any_address, mode) = (std::ptr::null_mut(), libc::PROT_READ);
        // The kernel creates a file for shared memory. The program reads the page cache of this file.
        // KERNEL(7.0, 7.4): mm/shmem.c shmem_zero_setup
        let flags = libc::MAP_SHARED | libc::MAP_ANONYMOUS | libc::MAP_POPULATE;
        // SAFETY: the kernel picks an unused address.
        let page = unsafe { libc::mmap(any_address, size, mode, flags, -1, 0) };
        if page == libc::MAP_FAILED {
            return;
        }
        let address = page.addr() as u64;
        if let Some(frame) = page_frame(address, size as u64) {
            let _ = self.run_with_file("find_page_structs", &[address, frame]);
        }
        // SAFETY: this is the mapping created above, and nothing refers to it.
        unsafe { libc::munmap(page, size) };
    }

    /// Registers a file with the programs. Its events go to the given blocks.
    fn register_file(
        &mut self,
        file: MappedFile,
        first_block: usize,
        blocks: usize,
    ) -> Result<(), Error> {
        let number = self.files.len() as u64;
        let (first_page, end_page) = file.traced;
        let words = [
            file.address,
            file.kernel_device(),
            first_block as u64,
            blocks as u64,
            first_page,
            end_page,
            number,
        ];
        let [.., address_space, read_ahead_pages, file_system] =
            self.run_with_file("find_file", &words)?;
        self.files.push(TracedFile {
            mapping: Mutex::new(Some(file)),
            first_block,
            blocks,
            address_space,
            read_ahead_pages,
            file_system,
        });
        Ok(())
    }

    /// Runs a program that looks up a file by the address of our mapping, which is the first
    /// argument. Missing arguments are 0. Returns all of them with the changes by the program.
    fn run_with_file(&self, name: &str, words: &[u64]) -> Result<[u64; 10], Error> {
        let words: [u64; 10] = array::from_fn(|at| words.get(at).copied().unwrap_or(0));
        // The lookup fails if another of our threads holds the lock of our address space, so retry.
        for _ in 0..100 {
            let mut arguments = words.map(u64::to_ne_bytes);
            let error_code = run_program(&self.programs, name, arguments.as_flattened_mut())?;
            if error_code == 0 {
                return Ok(arguments.map(u64::from_ne_bytes));
            }
            if error_code != -libc::EBUSY {
                let error = io::Error::from_raw_os_error(-error_code);
                return Err(rejected("the lookup of a model file")(error.into()));
            }
            thread::sleep(Duration::from_millis(1));
        }
        Err(Error::Timeout("the lock of our address space"))
    }

    /// Returns the blocks that have events in this set, in ascending order, and clears that
    /// information.
    fn take_dirty_blocks(&self, set: usize) -> impl Iterator<Item = usize> {
        self.dirty_blocks
            .iter()
            .enumerate()
            .flat_map(move |(at, blocks)| {
                let mut bits = match blocks.set[set].load(Relaxed) {
                    // A load is cheaper than an atomic swap.
                    0 => 0,
                    _ => blocks.set[set].swap(0, SeqCst),
                };
                std::iter::from_fn(move || {
                    let bit = (bits != 0).then(|| bits.trailing_zeros() as usize)?;
                    bits &= bits - 1;
                    Some(at * 64 + bit)
                })
            })
    }

    /// Collects the events of this set, file by file. Nothing may write to the set anymore.
    fn take_events(&self, set: usize) -> impl Iterator<Item = FileEvents> {
        let mut touched = self.take_dirty_blocks(set).peekable();
        let files = self.files.iter().zip(self.counts.iter());
        files.map(move |(file, counts)| {
            let mut words = Vec::new();
            while let Some(block) = touched.next_if(|at| *at < file.first_block + file.blocks) {
                let bits = &self.blocks[block].set[set];
                let before = (block - file.first_block) * BLOCK_WORDS;
                let word = |word: usize| PageWord {
                    index: before + word,
                    read: bits.read[word].swap(0, SeqCst),
                    evicted: bits.evicted[word].swap(0, SeqCst),
                    folio_starts: bits.folio_starts[word].load(Relaxed),
                    direct: bits.direct[word].swap(0, SeqCst),
                };
                // Loads are cheaper than atomic swaps.
                let any = |word: &usize| {
                    let all = [&bits.read, &bits.evicted, &bits.direct];
                    all.iter().any(|bits| bits[*word].load(Relaxed) != 0)
                };
                words.extend((0..BLOCK_WORDS).filter(any).map(word));
            }
            let counts = &counts.set[set];
            FileEvents {
                words,
                added: counts.added.swap(0, SeqCst),
                added_by_others: counts.added_by_others.swap(0, SeqCst),
                direct_bytes: counts.direct_bytes.swap(0, SeqCst),
                direct_by_others: counts.direct_by_others.swap(0, SeqCst),
            }
        })
    }

    /// Returns the number of events for which the kernel skipped the programs.
    /// KERNEL(7.0, 7.4): kernel/bpf/syscall.c `bpf_prog_show_fdinfo`
    fn skipped_events(&self) -> Result<u64, Error> {
        let mut all = 0;
        for name in PAGE_CACHE_EVENTS.into_iter().chain(DIRECT_IO_EVENTS) {
            let fd = self.program(name).map(|p| p.as_fd().as_raw_fd());
            let text = fd.and_then(|fd| fs::read_to_string(format!("/proc/self/fdinfo/{fd}")).ok());
            let skipped = text.as_deref().and_then(|text| {
                let count = text
                    .lines()
                    .find_map(|l| l.strip_prefix("recursion_misses:"));
                count?.trim().parse::<u64>().ok()
            });
            all += skipped.ok_or_else(|| Error::Rejected {
                subject: "a query for skipped events",
                reason: "fdinfo has no recursion_misses".to_owned(),
                log: String::new(),
            })?;
        }
        Ok(all)
    }
}

/// The attached page cache programs. Dropping this detaches them.
pub struct PageProbes {
    /// Held while files are being added.
    probes: Mutex<Vec<AttachedProbe>>,
    /// In the order in which they were added. The slots are lock-free, so the thread that collects
    /// the intervals never waits for one that adds files.
    groups: [OnceLock<FileGroup>; MAX_GROUPS],
    intervals: Shared<Intervals>,
    /// The same map, to share it with programs that are loaded later.
    map: MapHandle,
}

impl PageProbes {
    /// Number of pages per block.
    pub const PAGES_PER_BLOCK: u64 = 64 * BLOCK_WORDS as u64;

    /// Starts tracing these files and returns their numbers, which continue after those of the
    /// files added before. After an error, their page cache events are incomplete.
    pub fn add_files(&self, files: &[MappedFile]) -> Result<Range<usize>, Error> {
        let attached = self.probes.lock();
        let mut attached = attached.unwrap_or_else(PoisonError::into_inner);
        let first = self.groups().map(|group| group.files.len()).sum();
        let free = self.groups.iter().find(|group| group.get().is_none());
        let free = free.ok_or_else(|| Error::Rejected {
            subject: "more files",
            reason: "too many have been added".to_owned(),
            log: String::new(),
        })?;
        let group = FileGroup::new(files, self.map.as_fd())?;
        // Publish the group before any event is recorded, so that the next interval that is
        // collected contains all of its events.
        let group = free.get_or_init(|| group);
        let mut attach = |name| {
            let link = group.program(name).map(|program| program.attach());
            attached.extend(link.transpose()?.map(AttachedProbe));
            Ok(())
        };
        for name in PAGE_CACHE_EVENTS {
            attach(name).map_err(rejected("a page cache probe"))?;
        }
        for name in DIRECT_IO_EVENTS {
            match attach(name) {
                // The kernel has no such event. These reads are then missing in the intervals.
                Err(error) if error.kind() == libbpf_rs::ErrorKind::NotFound => {}
                result => result.map_err(rejected("a direct I/O probe"))?,
            }
        }
        // From now on, compute calls end intervals.
        let _ = self.intervals[0]
            .current
            .compare_exchange(0, 1, SeqCst, SeqCst);
        Ok(first..first + files.len())
    }

    /// Stops tracing these files. Their numbers aren't reused, and later intervals contain no
    /// events for them, except for one that is being handled at this moment. After this returns,
    /// the mappings of the files are no longer used, even if there was an error.
    pub fn remove_files(&self, files: Range<usize>) -> Result<(), Error> {
        let mut result = Ok(());
        for (group, file) in files.filter_map(|number| self.file(number)) {
            let mapping = file.mapping.lock();
            let mapping = mapping.unwrap_or_else(PoisonError::into_inner).take();
            if let Some(mapping) = mapping {
                let words = [mapping.address, mapping.kernel_device()];
                result = result.and(group.run_with_file("forget_file", &words).map(|_| ()));
            }
        }
        result
    }

    /// Returns the probes, so that the caller can detach them together with others. Nothing is
    /// recorded after that.
    pub fn take_probes(&self) -> Vec<AttachedProbe> {
        let attached = self.probes.lock();
        std::mem::take(&mut attached.unwrap_or_else(PoisonError::into_inner))
    }

    fn groups(&self) -> impl Iterator<Item = &FileGroup> {
        self.groups.iter().map_while(OnceLock::get)
    }

    /// Returns the file with this number and its group.
    fn file(&self, number: usize) -> Option<(&FileGroup, &TracedFile)> {
        let mut index = number;
        self.groups().find_map(|group| {
            let found = group.files.get(index).map(|file| (group, file));
            if found.is_none() {
                index -= group.files.len();
            }
            found
        })
    }

    /// Calls `use_mapping` with the mapping of this file, which can't be removed in the meantime.
    /// Returns `None` if there is no such file, or if it was removed.
    pub fn with_mapping<T>(
        &self,
        file: usize,
        use_mapping: impl FnOnce(MappedFile) -> T,
    ) -> Option<T> {
        let mapping = self.file(file)?.1.mapping.lock();
        let mapping = mapping.unwrap_or_else(PoisonError::into_inner);
        mapping.map(use_mapping)
    }

    /// Returns the kernel's read-ahead window for this file in pages, or `None` if there is no such
    /// file. This was the setting of the disk when we opened the file. It can differ for the
    /// engine, if it opened the file before the setting changed, or if it uses
    /// `POSIX_FADV_SEQUENTIAL`, which doubles the window.
    pub fn read_ahead_pages(&self, file: usize) -> Option<u64> {
        self.file(file).map(|(_, file)| file.read_ahead_pages)
    }

    /// Returns the number that identifies the file system of this file in `statfs`, or `None` if
    /// there is no such file. For a file on overlayfs, as in a container, it's the file system that
    /// contains the data, which `statfs` doesn't show.
    pub fn file_system(&self, file: usize) -> Option<u64> {
        self.file(file).map(|(_, file)| file.file_system)
    }

    /// Reads the state of a block's pages from the page cache.
    pub fn cached_pages(&self, file: usize, block: u64) -> Result<CachedPages, Error> {
        let not_read = |reason: &str| Error::Rejected {
            subject: "a query of the page cache",
            reason: reason.to_owned(),
            log: String::new(),
        };
        let (group, file) = self.file(file).ok_or_else(|| not_read("unknown file"))?;
        let result = group
            .query_result
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let mut arguments = [file.address_space, block].map(u64::to_ne_bytes);
        if run_program(&group.programs, "query_pages", arguments.as_flattened_mut())? != 0 {
            return Err(not_read("unsupported layout"));
        }
        let copy = |words: &[AtomicU64; BLOCK_WORDS]| words.each_ref().map(|w| w.load(Relaxed));
        let result = &result[0];
        Ok(CachedPages {
            present: copy(&result.present),
            uptodate: copy(&result.uptodate),
            folio_starts: copy(&result.folio_starts),
        })
    }

    /// Ends the running interval, unless a compute call ends it at the same moment or the previous
    /// interval hasn't been collected yet.
    pub fn end_interval(&self, now_ns: u64) {
        let intervals = &self.intervals[0];
        let now = intervals.current.load(SeqCst);
        let next = |now| {
            intervals
                .current
                .compare_exchange(now, now + 1, SeqCst, SeqCst)
        };
        if now % 2 == 1 && next(now).is_ok() {
            // The set can't be collected before this, because only the calling thread collects
            // sets.
            intervals.sets[set_index(now / 2)]
                .ended_ns
                .store(now_ns, SeqCst);
        }
    }

    /// Returns the number of pages that the target has added in intervals that haven't been
    /// collected yet. Right after collecting one, these are the pages added since its end.
    pub fn added_by_target(&self) -> u64 {
        let in_set = |set: &ReadCounts| {
            set.added
                .load(SeqCst)
                .saturating_sub(set.added_by_others.load(SeqCst))
        };
        let counts = self.groups().flat_map(|group| group.counts.iter());
        counts.flat_map(|counts| &counts.set).map(in_set).sum()
    }

    /// Returns how many bytes of the files the target has read with direct I/O since tracing
    /// started. A read that hasn't ended counts with the size of the request, so the result is
    /// never lower than what the kernel has already counted for these reads in `/proc/PID/io`.
    pub fn direct_bytes_by_target(&self) -> u64 {
        self.intervals[0].direct_bytes.load(SeqCst)
    }

    /// Returns the number of events that weren't recorded since the start: those that a program
    /// couldn't store, and those for which the kernel skipped the program. If this has increased,
    /// all pages have to be queried again.
    pub fn lost_events(&self) -> Result<u64, Error> {
        let skipped: Result<u64, Error> = self.groups().map(FileGroup::skipped_events).sum();
        Ok(self.intervals[0].missed_events.load(Relaxed) + skipped?)
    }
}

impl Drop for PageProbes {
    fn drop(&mut self) {
        detach_all(self.take_probes());
    }
}

/// Returns the PID of a process in its own PID namespace, and the device and inode number of that
/// namespace.
/// KERNEL(7.0, 7.4): fs/proc/array.c task_state, kernel/pid_namespace.c pidns_get
fn pid_in_own_namespace(pid: i32) -> io::Result<[u64; 3]> {
    let namespace = fs::metadata(format!("/proc/{pid}/ns/pid"))?;
    // The process name in this file doesn't have to be valid UTF-8.
    let status = fs::read(format!("/proc/{pid}/status"))?;
    let status = String::from_utf8_lossy(&status);
    // One PID for each namespace that contains the process. The innermost one comes last.
    let pids = status.lines().find_map(|line| line.strip_prefix("NStgid:"));
    let own_pid = pids.and_then(|pids| pids.split_whitespace().last()?.parse().ok());
    let own_pid = own_pid.ok_or(io::ErrorKind::InvalidData)?;
    Ok([own_pid, namespace.dev(), namespace.ino()])
}

/// Returns the index of the set that an interval uses.
fn set_index(interval: u64) -> usize {
    usize::from(interval % 2 == 1)
}

impl Programs<'_> {
    /// Prepares page cache tracing. Pages that are read by processes other than `pid` are counted
    /// separately. Nothing is traced before [`PageProbes::add_files`] is called.
    pub fn page_probes(&self, pid: i32, page_bytes: u64) -> Result<PageProbes, Error> {
        let map = self.intervals()?;
        let intervals: Shared<Intervals> = Shared::new(&map).map_err(map_error)?;
        let namespace = pid_in_own_namespace(pid)
            .map_err(|error| rejected("the lookup of the PID namespace")(error.into()))?;
        let [own_pid, device, inode] = namespace;
        intervals[0].target_pid.store(own_pid, SeqCst);
        intervals[0].pid_ns_device.store(device, SeqCst);
        intervals[0].pid_ns_inode.store(inode, SeqCst);
        intervals[0].page_bytes.store(page_bytes, SeqCst);
        Ok(PageProbes {
            probes: Mutex::new(Vec::new()),
            groups: array::from_fn(|_| OnceLock::new()),
            intervals,
            map,
        })
    }
}

/// A preempted program continues within milliseconds. If it takes this long, something is stuck.
const TIMEOUT: Duration = Duration::from_secs(10);

impl EventReader<'_> {
    /// Polls until `is_done` returns true. Spins only briefly, because the thread that we wait for
    /// may need this CPU.
    fn wait_until(
        &self,
        subject: &'static str,
        is_done: impl Fn() -> Result<bool, Error>,
    ) -> Result<(), Error> {
        for _ in 0..100 {
            if is_done()? {
                return Ok(());
            }
            std::hint::spin_loop();
        }
        let start = Instant::now();
        while !is_done()? {
            if start.elapsed() > TIMEOUT {
                return Err(Error::Timeout(subject));
            }
            thread::sleep(Duration::from_micros(20));
        }
        Ok(())
    }

    /// Collects the events of the finished interval, if there is one that hasn't been collected.
    /// Before it returns, the reader's callback gets all events of calls that began or ended in it.
    ///
    /// After an error, the state of the pages is unknown.
    pub fn take_interval(&self, pages: &PageProbes) -> Result<Option<PageInterval>, Error> {
        let intervals = &pages.intervals[0];
        let now = intervals.current.load(SeqCst);
        if now % 2 == 1 || now == 0 {
            return Ok(None);
        }
        let interval = now / 2 - 1;
        let (which, set) = (set_index(interval), &intervals.sets[set_index(interval)]);
        let has_no_writers = || Ok(set.writers.load(SeqCst) == 0);
        self.wait_until("a page cache program", has_no_writers)?;
        // Everything that the writers of this set have sent is before this position. The buffer is
        // read in order, and an unfinished event of the running interval can be in between, so wait
        // for that one as well.
        let (_, reserved) = self.positions();
        self.wait_until("an unfinished event", || {
            self.read()?;
            Ok(self.positions().0 >= reserved)
        })?;

        let interval = PageInterval {
            number: interval,
            ended_ns: set.ended_ns.load(SeqCst),
            files: pages
                .groups()
                .flat_map(|group| group.take_events(which))
                .collect(),
        };
        let taken_now = intervals
            .current
            .compare_exchange(now, now + 1, SeqCst, SeqCst);
        taken_now.map_err(|_| Error::Timeout("another thread that collects intervals"))?;
        Ok(Some(interval))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn own_pid_is_found_if_the_process_name_is_not_utf8() {
        fs::write("/proc/self/comm", b"\xff").unwrap();
        let pid = std::process::id();
        let [own_pid, ..] = pid_in_own_namespace(pid.cast_signed()).unwrap();
        assert_eq!(own_pid, u64::from(pid));
    }
}
