//! What happens to the pages of some files, period by period: which ones the kernel brings into RAM,
//! and which it drops again.
//!
//! The number in [`Periods::now`] leads through one round after the other:
//!
//! - odd: the older set has been taken. A compute call that begins may end the running period, and so
//!   may [`Pages::end_period`].
//! - even: a period has just ended. [`Reader::take_period`] waits until nobody writes into its set any
//!   more, reads the records up to here, takes the set, and makes the number odd.
//!
//! Both steps add one. Only one thread takes the second, and a compare-and-exchange decides who takes
//! the first.
//!
//! An engine can open another model at any time. The arrays in the kernel cannot grow, so files that
//! are added later get arrays of their own, and a copy of the programs that writes into them. The
//! periods are the same for all.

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

/// So many times files can be added. Every time costs a dozen open files, and of these a process may
/// have a thousand on most systems.
const MOST_GROUPS: usize = 64;

/// A file whose pages are followed. It is mapped into this process from its start on, and stays so.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MappedFile {
    pub address: u64,
    pub pages: u64,
}

/// What happened to 64 pages that lie side by side. The lowest bit stands for the first of them.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct Word {
    /// The number of the first page, divided by 64.
    pub at: usize,
    /// The pages that were added.
    pub read: u64,
    /// Those whose removal was the last thing that happened to them.
    pub gone: u64,
    /// The first pages of units. It holds only where `read` is set.
    pub first: u64,
}

/// What happened to the pages of one file.
#[derive(Clone, PartialEq, Eq, Default, Debug)]
pub struct InFile {
    /// The words in which something happened, in ascending order.
    pub words: Vec<Word>,
    /// How many pages were added. One that was dropped and added again counts twice.
    pub added: u64,
    /// How many of these another process than the target has added.
    pub added_by_others: u64,
}

/// A period that is over.
#[derive(Clone, PartialEq, Eq, Default, Debug)]
pub struct Taken {
    pub period: u64,
    /// `CLOCK_MONOTONIC`.
    pub ended_ns: u64,
    /// One for each file that was followed when the period was taken.
    pub files: Vec<InFile>,
}

/// What the kernel's own table says about 4,096 pages of a file, one bit for each.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Table {
    /// The table holds the page. Its bytes may still be on their way.
    pub present: [u64; BLOCK_WORDS],
    /// And its bytes have arrived.
    pub ready: [u64; BLOCK_WORDS],
    /// The page is the first of its unit.
    pub first: [u64; BLOCK_WORDS],
}

struct Followed {
    mapped: MappedFile,
    first_block: usize,
    blocks: usize,
    /// Where the kernel's table of its pages is.
    table: u64,
    read_ahead_pages: u64,
}

/// Files that were added together, with programs and arrays of their own.
struct Group {
    programs: Object,
    blocks: Shared<Block>,
    /// Where to look for them.
    touched: Shared<Touched>,
    counts: Shared<Counts>,
    /// Only one can ask at a time.
    answer: Mutex<Shared<Answer>>,
    files: Vec<Followed>,
}

impl Group {
    /// The files are known to the programs then, and nothing is noted yet.
    fn new(files: &[MappedFile], periods: BorrowedFd<'_>) -> Result<Group, Error> {
        let in_all = |f: &MappedFile| usize::try_from(f.pages.div_ceil(Pages::IN_BLOCK));
        let sizes: Result<Vec<usize>, _> = files.iter().map(in_all).collect();
        let sizes = sizes.unwrap_or_default();
        let blocks: usize = sizes.iter().sum();
        let entries = |count: usize| u32::try_from(count.max(1)).unwrap_or(u32::MAX);

        let mut open = ObjectBuilder::default()
            .open_memory(PROGRAMS)
            .map_err(refused("the programs for the page cache"))?;
        for mut map in open.maps_mut() {
            let done = match map.name().to_str() {
                Some("blocks") => map.set_max_entries(entries(blocks)),
                Some("touched") => map.set_max_entries(entries(blocks.div_ceil(64))),
                Some("counts" | "files") => map.set_max_entries(entries(files.len())),
                Some("periods") => map.reuse_fd(periods),
                _ => Ok(()),
            };
            done.map_err(refused("the memory for the page cache"))?;
        }
        let programs = open
            .load()
            .map_err(refused("the programs for the page cache"))?;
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

    /// Runs one of the programs that wait for a request, and gives what it returns. The kernel does
    /// not skip other programs meanwhile.
    fn run(&self, name: &str, question: &mut [u8]) -> Result<i32, Error> {
        let missing = || Error::Refused {
            what: "a program that runs on request",
            why: name.to_owned(),
            log: String::new(),
        };
        let input = ProgramInput {
            context_in: Some(question),
            ..ProgramInput::default()
        };
        let program = self.program(name).ok_or_else(missing)?;
        let output = program.test_run(input);
        let output = output.map_err(refused("a program that runs on request"))?;
        Ok(output.return_value.cast_signed())
    }

    /// From here on the events of this file are noted in its blocks.
    fn find_file(
        &mut self,
        file: MappedFile,
        first_block: usize,
        blocks: usize,
    ) -> Result<(), Error> {
        // Another thread of ours can hold the lock of our memory at this moment.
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
                return Err(refused("the look at a model file")(why.into()));
            }
            thread::sleep(Duration::from_millis(1));
        }
        Err(Error::NotFinished("somebody who changes our memory"))
    }

    /// The blocks in which something was noted in this set, in ascending order. After this the set
    /// says that there are none.
    fn touched(&self, set: usize) -> impl Iterator<Item = usize> {
        self.touched.iter().enumerate().flat_map(move |(at, of)| {
            let mut bits = match of.set[set].load(Relaxed) {
                // Looking is cheaper than exchanging.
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

    /// Takes what this set says about each file. Nobody writes into it any more.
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
                // Looking is cheaper than exchanging.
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

    /// How many events the kernel has not run the programs for.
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
                what: "the number of skipped runs",
                why: "it does not say it".to_owned(),
                log: String::new(),
            })?;
        }
        Ok(all)
    }
}

fn not_shared(why: io::Error) -> Error {
    refused("the memory that is shared with it")(why.into())
}

/// The programs for the page cache, at work. Dropping this ends them.
pub struct Pages {
    /// Whoever adds files holds this meanwhile.
    attached: Mutex<Vec<Attached>>,
    /// In the order in which they were added. The thread that takes the periods never waits here for
    /// one that adds files.
    groups: [OnceLock<Group>; MOST_GROUPS],
    periods: Shared<Periods>,
    /// The same, to be handed to further programs.
    map: MapHandle,
}

impl Pages {
    /// A block says something about so many pages.
    pub const IN_BLOCK: u64 = 64 * BLOCK_WORDS as u64;

    /// Follows these files from here on, and gives their numbers, which go on behind those of all
    /// files that were added before. After an error nobody knows what happens to them.
    pub fn follow(&self, files: &[MappedFile]) -> Result<Range<usize>, Error> {
        let attached = self.attached.lock();
        let mut attached = attached.unwrap_or_else(PoisonError::into_inner);
        let first = self.groups().map(|group| group.files.len()).sum();
        let free = self.groups.iter().find(|group| group.get().is_none());
        let free = free.ok_or_else(|| Error::Refused {
            what: "a look at further files",
            why: "too many are followed already".to_owned(),
            log: String::new(),
        })?;
        let group = Group::new(files, self.map.as_fd())?;
        // It stands in its place before anything is noted. So whoever takes a period takes all of it.
        let group = free.get_or_init(|| group);
        for name in EVENTS {
            let link = group.program(name).map(|program| program.attach());
            let link = link
                .transpose()
                .map_err(refused("a probe on the page cache"))?;
            attached.extend(link.map(Attached));
        }
        // From now on a compute call ends a period.
        let _ = self.periods[0].now.compare_exchange(0, 1, SeqCst, SeqCst);
        Ok(first..first + files.len())
    }

    /// The programs, for whoever takes them out together with others. Nothing is noted after that.
    pub fn end(&self) -> Vec<Attached> {
        let attached = self.attached.lock();
        std::mem::take(&mut attached.unwrap_or_else(PoisonError::into_inner))
    }

    fn groups(&self) -> impl Iterator<Item = &Group> {
        self.groups.iter().map_while(OnceLock::get)
    }

    /// The file with this number, and its group.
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

    /// The file with this number.
    pub fn mapped(&self, file: usize) -> Option<MappedFile> {
        self.file(file).map(|(_, file)| file.mapped)
    }

    /// So many pages the kernel reads at once where one of this file is missing. This is what the
    /// disk was set to when we opened the file. An engine that has opened it earlier can have got
    /// another number, and the kernel doubles it for whoever says that they read from the beginning
    /// to the end. None when no file has this number.
    pub fn read_ahead_pages(&self, file: usize) -> Option<u64> {
        self.file(file).map(|(_, file)| file.read_ahead_pages)
    }

    /// Asks the kernel's own table about a block of a file.
    pub fn table(&self, file: usize, block: u64) -> Result<Table, Error> {
        let not_read = |why: &str| Error::Refused {
            what: "a look at its table of pages",
            why: why.to_owned(),
            log: String::new(),
        };
        let (group, file) = self.file(file).ok_or_else(|| not_read("no such file"))?;
        let answer = group.answer.lock().unwrap_or_else(PoisonError::into_inner);
        let mut question = [file.table, block].map(u64::to_ne_bytes);
        if group.run("read_table", question.as_flattened_mut())? != 0 {
            return Err(not_read("it is built in a way that is not known here"));
        }
        let copy = |words: &[AtomicU64; BLOCK_WORDS]| words.each_ref().map(|w| w.load(Relaxed));
        let answer = &answer[0];
        Ok(Table {
            present: copy(&answer.present),
            ready: copy(&answer.ready),
            first: copy(&answer.first),
        })
    }

    /// Ends the running period, unless a compute call does it at this moment or the older set has not
    /// been taken yet.
    pub fn end_period(&self, now_ns: u64) {
        let periods = &self.periods[0];
        let now = periods.now.load(SeqCst);
        let next = |now| periods.now.compare_exchange(now, now + 1, SeqCst, SeqCst);
        if now % 2 == 1 && next(now).is_ok() {
            // Nobody takes the set before this, because only the calling thread takes sets.
            periods.sets[set_of(now / 2)].ended_ns.store(now_ns, SeqCst);
        }
    }

    /// How many pages the target has added that no period holds that was taken. Right after one was
    /// taken, these are the pages that were added since its end.
    pub fn added_by_target(&self) -> u64 {
        let in_set = |set: &Added| {
            set.pages
                .load(SeqCst)
                .saturating_sub(set.by_others.load(SeqCst))
        };
        let counts = self.groups().flat_map(|group| group.counts.iter());
        counts.flat_map(|of| &of.set).map(in_set).sum()
    }

    /// How many events were not noted since the start: those that a program could not place, and
    /// those for which the kernel has not run it. When this has grown, the pages have to be asked for
    /// again.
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

/// The set that a period writes into.
fn set_of(period: u64) -> usize {
    usize::from(period % 2 == 1)
}

impl Loaded<'_> {
    /// For the files that this process reads. What any other one adds is counted apart. Nothing is
    /// followed before [`Pages::follow`] is called.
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

/// The kernel gives a processor back within milliseconds. Whoever still writes after so long never
/// ends.
const PATIENCE: Duration = Duration::from_secs(10);

impl Reader<'_> {
    /// Looks until it is so. Whoever is waited for may need this processor, so the looks are not
    /// close together for long.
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

    /// Takes what was noted in the period that is over, if there is one that nobody has taken. All
    /// records of the calls that began or ended in it have been handed over before.
    ///
    /// After an error the pages are no longer known.
    pub fn take_period(&self, pages: &Pages) -> Result<Option<Taken>, Error> {
        let periods = &pages.periods[0];
        let now = periods.now.load(SeqCst);
        if now % 2 == 1 || now == 0 {
            return Ok(None);
        }
        let period = now / 2 - 1;
        let (which, set) = (set_of(period), &periods.sets[set_of(period)]);
        let finished = || Ok(set.writers.load(SeqCst) == 0);
        self.until("a program that notes pages", finished)?;
        // Whatever the writers of this set have sent lies in front of this place. A record of the
        // running period that is not finished can stand between them, and the buffer is only read in
        // order. So that one is waited for too.
        let (_, reserved) = self.positions();
        self.until("a program that sends a record", || {
            self.read()?;
            Ok(self.positions().0 >= reserved)
        })?;

        let taken = Taken {
            period,
            ended_ns: set.ended_ns.load(SeqCst),
            files: pages.groups().flat_map(|group| group.take(which)).collect(),
        };
        let taken_now = periods.now.compare_exchange(now, now + 1, SeqCst, SeqCst);
        taken_now.map_err(|_| Error::NotFinished("somebody else who takes periods"))?;
        Ok(Some(taken))
    }
}
