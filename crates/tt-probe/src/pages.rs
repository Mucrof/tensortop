//! Traces which pages of some files the kernel reads into the page cache and evicts, interval by
//! interval.
//!
//! [`Periods::now`] counts through the states of the intervals:
//!
//! - odd: the set of the previous interval has been collected. The next compute call may end the
//!   running interval, and so may [`Pages::end_period`].
//! - even: an interval has just ended. [`Reader::take_period`] waits until nothing writes to its
//!   set any more, reads the events up to this point, collects the set and makes the number odd.
//!
//! Both transitions add one. Only one thread makes the second one. Several can try the first one at
//! the same time, so it's a compare-and-exchange.
//!
//! An engine can open another model at any time. eBPF maps can't grow, so files that are added
//! later get their own maps and their own copy of the programs. All copies share the intervals.

use std::{
    array, fs, io,
    ops::Range,
    os::fd::{AsFd, AsRawFd, BorrowedFd},
    sync::{
        Mutex, OnceLock, PoisonError,
        atomic::{AtomicU64, Ordering::*},
    },
    thread,
    time::{Duration, Instant},
};

use libbpf_rs::{MapCore, MapHandle, Object, ObjectBuilder, ProgramInput, ProgramMut};

use crate::{
    load::{Attached, Error, Loaded, Reader, refused, take_out},
    shared::{Added, Answer, BLOCK_WORDS, Block, Counts, Periods, Shared, Touched},
};

static PROGRAMS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/pages.o"));

const EVENTS: [&str; 2] = ["on_added", "on_removed"];

/// Maximum number of times that files can be added. Each time takes about a dozen file descriptors,
/// and the usual limit per process is 1,024.
const MOST_GROUPS: usize = 64;

/// A traced file. This process has mapped it from its start, and has to keep the mapping.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MappedFile {
    pub address: u64,
    pub pages: u64,
}

/// Page cache events of 64 consecutive pages. The lowest bit is the first page.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct Word {
    /// Number of the first page, divided by 64.
    pub at: usize,
    /// Pages that were added.
    pub read: u64,
    /// Pages whose last event was their removal.
    pub gone: u64,
    /// First pages of folios. Only valid where `read` is set.
    pub first: u64,
}

/// Page cache events of one file.
#[derive(Clone, PartialEq, Eq, Default, Debug)]
pub struct InFile {
    /// The words with events, in ascending order.
    pub words: Vec<Word>,
    /// Number of pages that were added. A page that was evicted and read again counts twice.
    pub added: u64,
    /// How many of them were added by a process other than the target.
    pub added_by_others: u64,
}

/// The events of a finished interval.
#[derive(Clone, PartialEq, Eq, Default, Debug)]
pub struct Taken {
    pub period: u64,
    /// `CLOCK_MONOTONIC`.
    pub ended_ns: u64,
    /// One entry for each file that was traced when the interval was collected.
    pub files: Vec<InFile>,
}

/// State of 4,096 pages in the kernel's page cache, one bit per page.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Table {
    /// The page is cached, but its read may still be in progress.
    pub present: [u64; BLOCK_WORDS],
    /// The page has been read completely.
    pub ready: [u64; BLOCK_WORDS],
    /// The page is the first one of its folio.
    pub first: [u64; BLOCK_WORDS],
}

struct Followed {
    mapped: MappedFile,
    first_block: usize,
    blocks: usize,
    /// Kernel address of the file's `struct address_space`.
    table: u64,
    read_ahead_pages: u64,
}

/// Files that were added together. They have their own programs and maps.
struct Group {
    programs: Object,
    blocks: Shared<Block>,
    /// Which blocks have events.
    touched: Shared<Touched>,
    counts: Shared<Counts>,
    /// Only one query can run at a time.
    answer: Mutex<Shared<Answer>>,
    files: Vec<Followed>,
}

impl Group {
    /// Loads the programs and tells them about the files. They don't record anything until they are
    /// attached.
    fn new(files: &[MappedFile], periods: BorrowedFd<'_>) -> Result<Group, Error> {
        let in_all = |f: &MappedFile| usize::try_from(f.pages.div_ceil(Pages::IN_BLOCK));
        let sizes: Result<Vec<usize>, _> = files.iter().map(in_all).collect();
        let sizes = sizes.unwrap_or_default();
        let blocks: usize = sizes.iter().sum();
        let entries = |count: usize| u32::try_from(count.max(1)).unwrap_or(u32::MAX);

        let mut open = ObjectBuilder::default()
            .open_memory(PROGRAMS)
            .map_err(refused("the page cache programs"))?;
        for mut map in open.maps_mut() {
            let done = match map.name().to_str() {
                Some("blocks") => map.set_max_entries(entries(blocks)),
                Some("touched") => map.set_max_entries(entries(blocks.div_ceil(64))),
                Some("counts" | "files") => map.set_max_entries(entries(files.len())),
                Some("periods") => map.reuse_fd(periods),
                _ => Ok(()),
            };
            done.map_err(refused("the size of a page cache map"))?;
        }
        let programs = open.load().map_err(refused("the page cache programs"))?;
        let map = |name: &str| {
            let map = programs.maps().find(|m| m.name() == name);
            map.ok_or(io::Error::from(io::ErrorKind::NotFound))
        };
        let mut group = Group {
            blocks: map("blocks")
                .and_then(|m| Shared::new(&m))
                .map_err(not_shared)?,
            touched: map("touched")
                .and_then(|m| Shared::new(&m))
                .map_err(not_shared)?,
            counts: map("counts")
                .and_then(|m| Shared::new(&m))
                .map_err(not_shared)?,
            answer: Mutex::new(
                map("answer")
                    .and_then(|m| Shared::new(&m))
                    .map_err(not_shared)?,
            ),
            files: Vec::new(),
            programs,
        };
        let mut first_block = 0;
        for (file, blocks) in files.iter().zip(sizes) {
            group.find_file(*file, first_block, blocks)?;
            first_block += blocks;
        }
        Ok(group)
    }

    fn program(&self, name: &str) -> Option<ProgramMut<'_>> {
        self.programs.progs_mut().find(|p| p.name() == name)
    }

    /// Runs one of the syscall programs and returns its result. The kernel doesn't skip other
    /// programs while it runs.
    fn run(&self, name: &str, question: &mut [u8]) -> Result<i32, Error> {
        let missing = || Error::Refused {
            what: "a syscall program",
            why: name.to_owned(),
            log: String::new(),
        };
        let input = ProgramInput {
            context_in: Some(question),
            ..ProgramInput::default()
        };
        let program = self.program(name).ok_or_else(missing)?;
        let output = program.test_run(input);
        let output = output.map_err(refused("a syscall program"))?;
        Ok(output.return_value.cast_signed())
    }

    /// Registers a file with the programs. Its events go to the given blocks.
    fn find_file(
        &mut self,
        file: MappedFile,
        first_block: usize,
        blocks: usize,
    ) -> Result<(), Error> {
        // `find_file` fails if another of our threads holds the lock of our address space, so
        // retry.
        let number = self.files.len() as u64;
        for _ in 0..100 {
            let words = [file.address, first_block as u64, blocks as u64, number];
            let mut question = [[0; 8]; 6];
            question[..4].copy_from_slice(&words.map(u64::to_ne_bytes));
            let failed = self.run("find_file", question.as_flattened_mut())?;
            if failed == 0 {
                let [.., table, read_ahead_pages] = question.map(u64::from_ne_bytes);
                self.files.push(Followed {
                    mapped: file,
                    first_block,
                    blocks,
                    table,
                    read_ahead_pages,
                });
                return Ok(());
            }
            if failed != -libc::EBUSY {
                let why = io::Error::from_raw_os_error(-failed);
                return Err(refused("the lookup of a model file")(why.into()));
            }
            thread::sleep(Duration::from_millis(1));
        }
        Err(Error::NotFinished("the lock of our address space"))
    }

    /// Returns the blocks that have events in this set, in ascending order, and clears that
    /// information.
    fn touched(&self, set: usize) -> impl Iterator<Item = usize> {
        self.touched.iter().enumerate().flat_map(move |(at, of)| {
            let mut bits = match of.set[set].load(Relaxed) {
                // A load is cheaper than an atomic swap.
                0 => 0,
                _ => of.set[set].swap(0, SeqCst),
            };
            std::iter::from_fn(move || {
                let bit = (bits != 0).then(|| bits.trailing_zeros() as usize)?;
                bits &= bits - 1;
                Some(at * 64 + bit)
            })
        })
    }

    /// Collects the events of this set, file by file. Nothing may write to the set any more.
    fn take(&self, set: usize) -> impl Iterator<Item = InFile> {
        let mut touched = self.touched(set).peekable();
        let files = self.files.iter().zip(self.counts.iter());
        files.map(move |(file, counts)| {
            let mut words = Vec::new();
            while let Some(block) = touched.next_if(|at| *at < file.first_block + file.blocks) {
                let bits = &self.blocks[block].set[set];
                let before = (block - file.first_block) * BLOCK_WORDS;
                let word = |word: usize| Word {
                    at: before + word,
                    read: bits.read[word].swap(0, SeqCst),
                    gone: bits.gone[word].swap(0, SeqCst),
                    first: bits.first[word].load(Relaxed),
                };
                // Loads are cheaper than atomic swaps.
                let any = |word: &usize| {
                    bits.read[*word].load(Relaxed) | bits.gone[*word].load(Relaxed) != 0
                };
                words.extend((0..BLOCK_WORDS).filter(any).map(word));
            }
            InFile {
                words,
                added: counts.set[set].pages.swap(0, SeqCst),
                added_by_others: counts.set[set].by_others.swap(0, SeqCst),
            }
        })
    }

    /// Returns the number of events for which the kernel skipped the programs.
    /// KERNEL(7.0, 7.4): kernel/bpf/syscall.c `bpf_prog_show_fdinfo`
    fn skipped(&self) -> Result<u64, Error> {
        let mut all = 0;
        for name in EVENTS {
            let fd = self.program(name).map(|p| p.as_fd().as_raw_fd());
            let text = fd.and_then(|fd| fs::read_to_string(format!("/proc/self/fdinfo/{fd}")).ok());
            let skipped = text.as_deref().and_then(|text| {
                let count = text
                    .lines()
                    .find_map(|l| l.strip_prefix("recursion_misses:"));
                count?.trim().parse::<u64>().ok()
            });
            all += skipped.ok_or_else(|| Error::Refused {
                what: "a query for skipped events",
                why: "fdinfo has no recursion_misses".to_owned(),
                log: String::new(),
            })?;
        }
        Ok(all)
    }
}

fn not_shared(why: io::Error) -> Error {
    refused("mapping an eBPF map")(why.into())
}

/// The attached page cache programs. Dropping this detaches them.
pub struct Pages {
    /// Held while files are being added.
    attached: Mutex<Vec<Attached>>,
    /// In the order in which they were added. The slots are lock-free, so the thread that collects
    /// the intervals never waits for one that adds files.
    groups: [OnceLock<Group>; MOST_GROUPS],
    periods: Shared<Periods>,
    /// The same map, to share it with programs that are loaded later.
    map: MapHandle,
}

impl Pages {
    /// Number of pages per block.
    pub const IN_BLOCK: u64 = 64 * BLOCK_WORDS as u64;

    /// Starts tracing these files and returns their numbers, which continue after those of the
    /// files added before. After an error, their page cache events are incomplete.
    pub fn follow(&self, files: &[MappedFile]) -> Result<Range<usize>, Error> {
        let attached = self.attached.lock();
        let mut attached = attached.unwrap_or_else(PoisonError::into_inner);
        let first = self.groups().map(|group| group.files.len()).sum();
        let free = self.groups.iter().find(|group| group.get().is_none());
        let free = free.ok_or_else(|| Error::Refused {
            what: "more files",
            why: "too many have been added".to_owned(),
            log: String::new(),
        })?;
        let group = Group::new(files, self.map.as_fd())?;
        // Publish the group before any event is recorded, so that the next interval that is
        // collected contains all of its events.
        let group = free.get_or_init(|| group);
        for name in EVENTS {
            let link = group.program(name).map(|program| program.attach());
            let link = link.transpose().map_err(refused("a page cache probe"))?;
            attached.extend(link.map(Attached));
        }
        // From now on, compute calls end intervals.
        let _ = self.periods[0].now.compare_exchange(0, 1, SeqCst, SeqCst);
        Ok(first..first + files.len())
    }

    /// Returns the probes, so that the caller can detach them together with others. Nothing is
    /// recorded after that.
    pub fn end(&self) -> Vec<Attached> {
        let attached = self.attached.lock();
        std::mem::take(&mut attached.unwrap_or_else(PoisonError::into_inner))
    }

    fn groups(&self) -> impl Iterator<Item = &Group> {
        self.groups.iter().map_while(OnceLock::get)
    }

    /// Returns the file with this number and its group.
    fn file(&self, number: usize) -> Option<(&Group, &Followed)> {
        let mut place = number;
        self.groups().find_map(|group| {
            let found = group.files.get(place).map(|file| (group, file));
            if found.is_none() {
                place -= group.files.len();
            }
            found
        })
    }

    /// Returns the mapping of the file with this number.
    pub fn mapped(&self, file: usize) -> Option<MappedFile> {
        self.file(file).map(|(_, file)| file.mapped)
    }

    /// Returns the kernel's read-ahead window for this file in pages, or `None` if there is no such
    /// file. This was the setting of the disk when we opened the file. It can differ for the
    /// engine, if it opened the file before the setting changed, or if it uses
    /// `POSIX_FADV_SEQUENTIAL`, which doubles the window.
    pub fn read_ahead_pages(&self, file: usize) -> Option<u64> {
        self.file(file).map(|(_, file)| file.read_ahead_pages)
    }

    /// Reads the state of a block's pages from the page cache.
    pub fn table(&self, file: usize, block: u64) -> Result<Table, Error> {
        let not_read = |why: &str| Error::Refused {
            what: "a query of the page cache",
            why: why.to_owned(),
            log: String::new(),
        };
        let (group, file) = self.file(file).ok_or_else(|| not_read("unknown file"))?;
        let answer = group.answer.lock().unwrap_or_else(PoisonError::into_inner);
        let mut question = [file.table, block].map(u64::to_ne_bytes);
        if group.run("read_table", question.as_flattened_mut())? != 0 {
            return Err(not_read("unsupported layout"));
        }
        let copy = |words: &[AtomicU64; BLOCK_WORDS]| words.each_ref().map(|w| w.load(Relaxed));
        let answer = &answer[0];
        Ok(Table {
            present: copy(&answer.present),
            ready: copy(&answer.ready),
            first: copy(&answer.first),
        })
    }

    /// Ends the running interval, unless a compute call ends it at the same moment or the previous
    /// interval hasn't been collected yet.
    pub fn end_period(&self, now_ns: u64) {
        let periods = &self.periods[0];
        let now = periods.now.load(SeqCst);
        let next = |now| periods.now.compare_exchange(now, now + 1, SeqCst, SeqCst);
        if now % 2 == 1 && next(now).is_ok() {
            // The set can't be collected before this, because only the calling thread collects
            // sets.
            periods.sets[set_of(now / 2)].ended_ns.store(now_ns, SeqCst);
        }
    }

    /// Returns the number of pages that the target has added in intervals that haven't been
    /// collected yet. Right after collecting one, these are the pages added since its end.
    pub fn added_by_target(&self) -> u64 {
        let in_set = |set: &Added| {
            set.pages
                .load(SeqCst)
                .saturating_sub(set.by_others.load(SeqCst))
        };
        let counts = self.groups().flat_map(|group| group.counts.iter());
        counts.flat_map(|of| &of.set).map(in_set).sum()
    }

    /// Returns the number of events that weren't recorded since the start: those that a program
    /// couldn't store, and those for which the kernel skipped the program. If this has increased,
    /// all pages have to be queried again.
    pub fn missed(&self) -> Result<u64, Error> {
        let skipped: Result<u64, Error> = self.groups().map(Group::skipped).sum();
        Ok(self.periods[0].missed.load(Relaxed) + skipped?)
    }
}

impl Drop for Pages {
    fn drop(&mut self) {
        take_out(self.end());
    }
}

/// Returns the index of the set that an interval uses.
fn set_of(period: u64) -> usize {
    usize::from(period % 2 == 1)
}

impl Loaded<'_> {
    /// Prepares page cache tracing. Pages that are added by processes other than `pid` are counted
    /// separately. Nothing is traced before [`Pages::follow`] is called.
    pub fn pages(&self, pid: i32) -> Result<Pages, Error> {
        let map = self.periods()?;
        let periods: Shared<Periods> = Shared::new(&map).map_err(not_shared)?;
        periods[0]
            .target
            .store(u64::from(pid.unsigned_abs()), SeqCst);
        Ok(Pages {
            attached: Mutex::new(Vec::new()),
            groups: array::from_fn(|_| OnceLock::new()),
            periods,
            map,
        })
    }
}

/// A preempted program continues within milliseconds. If it takes this long, something is stuck.
const PATIENCE: Duration = Duration::from_secs(10);

impl Reader<'_> {
    /// Polls until `done` returns true. Spins only briefly, because the thread that we wait for may
    /// need this CPU.
    fn until(
        &self,
        who: &'static str,
        done: impl Fn() -> Result<bool, Error>,
    ) -> Result<(), Error> {
        for _ in 0..100 {
            if done()? {
                return Ok(());
            }
            std::hint::spin_loop();
        }
        let start = Instant::now();
        while !done()? {
            if start.elapsed() > PATIENCE {
                return Err(Error::NotFinished(who));
            }
            thread::sleep(Duration::from_micros(20));
        }
        Ok(())
    }

    /// Collects the events of the finished interval, if there is one that hasn't been collected.
    /// Before it returns, the reader's callback gets all events of calls that began or ended in it.
    ///
    /// After an error, the state of the pages is unknown.
    pub fn take_period(&self, pages: &Pages) -> Result<Option<Taken>, Error> {
        let periods = &pages.periods[0];
        let now = periods.now.load(SeqCst);
        if now % 2 == 1 || now == 0 {
            return Ok(None);
        }
        let period = now / 2 - 1;
        let (which, set) = (set_of(period), &periods.sets[set_of(period)]);
        let finished = || Ok(set.writers.load(SeqCst) == 0);
        self.until("a page cache program", finished)?;
        // Everything that the writers of this set have sent is before this position. The buffer is
        // read in order, and an unfinished event of the running interval can be in between, so wait
        // for that one as well.
        let (_, reserved) = self.positions();
        self.until("an unfinished event", || {
            self.read()?;
            Ok(self.positions().0 >= reserved)
        })?;

        let taken = Taken {
            period,
            ended_ns: set.ended_ns.load(SeqCst),
            files: pages.groups().flat_map(|group| group.take(which)).collect(),
        };
        let taken_now = periods.now.compare_exchange(now, now + 1, SeqCst, SeqCst);
        taken_now.map_err(|_| Error::NotFinished("another thread that collects intervals"))?;
        Ok(Some(taken))
    }
}
