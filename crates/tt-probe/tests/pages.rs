//! The programs for the page cache, with this process in the place of the engine: in the middle of
//! its own compute calls it reads and drops pages that the test has chosen. So every answer is known.
//!
//! They need root: `./check --root`. When the programs have changed, run them in a virtual machine
//! first.

#![allow(clippy::unwrap_used, reason = "a test may stop where it stands")]
#![allow(unsafe_code, reason = "the standard library has no way to drop a page")]

mod common;

use std::{
    cell::RefCell,
    env,
    fs::{self, File},
    hint::black_box,
    os::{
        fd::AsRawFd,
        unix::fs::{FileExt, MetadataExt},
    },
    path::Path,
    process,
    sync::atomic::{AtomicU64, Ordering::SeqCst},
    thread,
    time::Duration,
};

use common::attach;
use tt_probe::{
    Fields, InFile, Loaded, MappedFile, Pages, Program, Reader, Taken, Text, What, Word, with,
};

const FIELDS: Fields = Fields {
    sources: 0,
    sizes: 0,
    strides: 0,
    data: 0,
};
const PAGE: u64 = 4096;

/// A file with holes, of which nothing is in RAM and nothing is read ahead.
struct Holes {
    file: File,
    mapped: MappedFile,
}

impl Holes {
    fn new(name: &str, pages: u64) -> Holes {
        let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
        File::create(&path)
            .and_then(|f| f.set_len(pages * PAGE))
            .unwrap();
        let file = File::open(&path).unwrap();
        fs::remove_file(&path).unwrap();
        let bytes = usize::try_from(pages * PAGE).unwrap();
        let (none, rights) = (std::ptr::null_mut(), libc::PROT_NONE);
        // SAFETY: the kernel chooses the place, and nobody may read or write there.
        let start =
            unsafe { libc::mmap(none, bytes, rights, libc::MAP_SHARED, file.as_raw_fd(), 0) };
        assert_ne!(start, libc::MAP_FAILED);
        let address = start.addr() as u64;
        let holes = Holes {
            file,
            mapped: MappedFile { address, pages },
        };
        holes.advise(0, pages, libc::POSIX_FADV_RANDOM);
        holes.drop(0, pages);
        holes
    }

    fn advise(&self, page: u64, pages: u64, advice: i32) {
        let bytes = |pages: u64| i64::try_from(pages * PAGE).unwrap();
        // SAFETY: the file is open, and the rest are numbers.
        let failed = unsafe {
            libc::posix_fadvise(self.file.as_raw_fd(), bytes(page), bytes(pages), advice)
        };
        assert_eq!(failed, 0);
    }

    fn drop(&self, page: u64, pages: u64) {
        self.advise(page, pages, libc::POSIX_FADV_DONTNEED);
    }

    /// Evicts all pages as the kernel does when memory is short. It leaves notes about them behind.
    fn evict(&self) {
        let bytes = usize::try_from(self.mapped.pages * PAGE).unwrap();
        let (none, rights) = (std::ptr::null_mut(), libc::PROT_READ);
        let (shared, fd) = (libc::MAP_SHARED, self.file.as_raw_fd());
        // SAFETY: the kernel chooses the place, and the file is not changed.
        let start = unsafe { libc::mmap(none, bytes, rights, shared, fd, 0) };
        assert_ne!(start, libc::MAP_FAILED);
        // Only a page that is mapped is thrown out.
        for advice in [libc::MADV_POPULATE_READ, libc::MADV_PAGEOUT] {
            // SAFETY: this is the mapping from above, and its bytes stay as they are.
            let failed = unsafe { libc::madvise(start, bytes, advice) };
            assert_eq!(failed, 0);
        }
        // SAFETY: nobody has a pointer into the mapping.
        let failed = unsafe { libc::munmap(start, bytes) };
        assert_eq!(failed, 0);
    }

    /// Which pages are in RAM, 64 in each word, after another part of the kernel.
    fn in_ram(&self) -> Vec<u64> {
        let mut pages = vec![0_u8; usize::try_from(self.mapped.pages).unwrap()];
        let start = std::ptr::without_provenance_mut(usize::try_from(self.mapped.address).unwrap());
        let bytes = pages.len() * usize::try_from(PAGE).unwrap();
        // SAFETY: the kernel writes one byte for each page, and there is room for them.
        let failed = unsafe { libc::mincore(start, bytes, pages.as_mut_ptr()) };
        assert_eq!(failed, 0);
        let word = |pages: &[u8]| {
            pages
                .iter()
                .rev()
                .fold(0, |bits, page| bits << 1 | u64::from(page & 1))
        };
        pages.chunks(64).map(word).collect()
    }

    fn read(&self, page: u64, pages: u64) {
        let mut bytes = vec![0; usize::try_from(pages * PAGE).unwrap()];
        self.file.read_exact_at(&mut bytes, page * PAGE).unwrap();
    }
}

#[inline(never)]
extern "C" fn compute(scheduler: u64, list: u64, work: &&dyn Fn()) -> i32 {
    work();
    black_box(scheduler + list);
    0
}

/// Every pass calls the compute function from the same place, as an engine does.
#[inline(never)]
fn pass(work: &dyn Fn()) {
    black_box(compute(5, 6, &work));
}

/// Pages 0 to 63 of a file, all of them units of one page.
fn low(read: u64, gone: u64) -> Word {
    Word {
        at: 0,
        read,
        gone,
        first: read,
    }
}

fn in_file(words: Vec<Word>, added: u64, added_by_others: u64) -> InFile {
    InFile {
        words,
        added,
        added_by_others,
    }
}

fn follow(programs: &Loaded<'_>, pid: i32, files: &[MappedFile]) -> Pages {
    let pages = programs.pages(pid).unwrap();
    pages.follow(files).unwrap();
    pages
}

fn own() -> i32 {
    i32::try_from(process::id()).unwrap()
}

fn take(reader: &Reader<'_>, pages: &Pages) -> Option<Taken> {
    reader.take_period(pages).unwrap()
}

#[test]
#[ignore = "needs root"]
fn root_every_page_is_noted_in_the_period_of_its_call() {
    let (small, large) = (Holes::new("small", 100), Holes::new("large", 5000));
    let foreign = Holes::new("foreign", 100);
    // What is there before the programs are.
    small.read(9, 1);
    let calls = RefCell::new(Vec::new());
    let back = RefCell::new(0);
    let done = with(FIELDS, Text::Unread, 1 << 16, |programs| {
        let events = programs.events().unwrap();
        let reader = events.reader(|event| match event.what {
            What::Begin {
                returns_to,
                period,
                switched,
                ..
            } => {
                *back.borrow_mut() = returns_to;
                calls
                    .borrow_mut()
                    .push(format!("{} from {period} {switched}", event.call));
            }
            What::Back { period, .. } => calls
                .borrow_mut()
                .push(format!("{} to {period}", event.call)),
            _ => {}
        });
        let reader = reader.unwrap();
        let _compute = attach(programs, Program::Compute, compute as *const () as u64);
        // Nobody takes the periods yet, so no call ends one.
        pass(&|| {});
        reader.read().unwrap();
        let _back = attach(programs, Program::Return, *back.borrow());

        let files = [small.mapped, large.mapped];
        let pages = follow(programs, own(), &files);
        assert_eq!(take(&reader, &pages), None);
        pass(&|| {
            small.read(3, 2);
            large.read(4097, 1);
            foreign.read(0, 50);
        });
        let before = take(&reader, &pages).unwrap();
        assert_eq!(before.period, 0);
        assert_eq!(before.files, [InFile::default(), InFile::default()]);
        assert_eq!(take(&reader, &pages), None);

        // A page that is read and dropped, one that is dropped and read again, one that was there.
        pass(&|| {
            small.read(5, 1);
            small.drop(5, 1);
            small.drop(3, 1);
            small.read(3, 1);
            small.drop(9, 1);
        });
        // The period of the pass before is over and nobody has taken it, so this one shares.
        pass(&|| small.read(6, 1));
        pages.end_period(1);
        let first = take(&reader, &pages).unwrap();
        let far = Word {
            at: 64,
            read: 2,
            gone: 0,
            first: 2,
        };
        assert_eq!(first.period, 1);
        assert_eq!(
            first.files,
            [
                in_file(vec![low(0b1_1000, 0)], 2, 0),
                in_file(vec![far], 1, 0)
            ]
        );
        assert!(first.ended_ns > 1_000_000);
        assert_eq!(take(&reader, &pages), None);
        // Those of the period that nobody has taken yet.
        assert_eq!(pages.added_by_target(), 3);

        pages.end_period(77);
        let second = take(&reader, &pages).unwrap();
        assert_eq!((second.period, second.ended_ns), (2, 77));
        let of_small = vec![low(0b0110_1000, 0b10_0010_0000)];
        assert_eq!(second.files, [in_file(of_small, 3, 0), InFile::default()]);
        assert_eq!(pages.added_by_target(), 0);

        // What is there now: 3, 4 and 6 of one file, and of the other the page behind its first block.
        let (one, other) = (pages.table(0, 0).unwrap(), pages.table(1, 1).unwrap());
        for table in [&one.present, &one.ready, &one.first] {
            assert_eq!((table[0], table[1]), (0b0101_1000, 0));
        }
        assert_eq!((other.present[0], other.present[1]), (2, 0));
        assert_eq!(pages.table(1, 0).unwrap().present, [0; 64]);
        assert_eq!(pages.missed().unwrap(), 0);
    });
    done.unwrap();
    let known = [
        "1 from 0 false",
        "2 from 1 true",
        "2 to 1",
        "3 from 2 true",
        "3 to 2",
        "4 from 2 false",
        "4 to 2",
    ];
    assert_eq!(calls.into_inner(), known);
}

/// An engine can open another model at any time.
#[test]
#[ignore = "needs root"]
fn root_files_that_are_added_later_are_followed_as_well() {
    let [one, two, three] = ["one", "two", "three"].map(|name| Holes::new(name, 5000));
    let done = with(FIELDS, Text::Unread, 1 << 16, |programs| {
        let events = programs.events().unwrap();
        let reader = events.reader(|_| {}).unwrap();
        let pages = programs.pages(own()).unwrap();
        pages.end_period(1);
        assert_eq!(take(&reader, &pages), None, "nothing is followed yet");
        assert!(pages.table(0, 0).is_err());

        assert_eq!(pages.follow(&[one.mapped]).unwrap(), 0..1);
        one.read(1, 1);
        two.read(0, 1);
        let further = [two.mapped, three.mapped];
        assert_eq!(pages.follow(&further).unwrap(), 1..3);
        one.read(2, 1);
        two.read(6, 1);
        three.read(4096, 1);
        assert_eq!(pages.added_by_target(), 4);
        pages.end_period(2);
        let taken = take(&reader, &pages).unwrap();
        let far = Word {
            at: 64,
            read: 1,
            gone: 0,
            first: 1,
        };
        let expected = [vec![low(0b110, 0)], vec![low(1 << 6, 0)], vec![far]];
        let expected = expected.map(|words| {
            let added = words[0].read.count_ones();
            in_file(words, added.into(), 0)
        });
        assert_eq!(taken.files, expected);

        // Each number leads to the table of its own file.
        let present = |file, block| pages.table(file, block).unwrap().present[0];
        assert_eq!([present(0, 0), present(1, 0)], [0b110, 1 << 6 | 1]);
        assert_eq!([present(2, 0), present(2, 1)], [0, 1]);
        assert!(pages.table(3, 0).is_err());
        let mapped = [0, 1, 2, 3].map(|file| pages.mapped(file));
        let all = [one.mapped, two.mapped, three.mapped].map(Some);
        assert_eq!((&mapped[..3], mapped[3]), (&all[..], None));
        assert_eq!(pages.missed().unwrap(), 0);
    });
    done.unwrap();
}

/// One thread reads pages, one adds files, and one takes periods, all at the same time.
#[test]
#[ignore = "needs root"]
fn root_adding_files_loses_and_moves_nothing() {
    // While so many pages are read of every file, one more file is added. The second half is read
    // slowly, because adding one takes a tenth of a second.
    const TURN: u64 = 1000;
    let files: Vec<Holes> = (0..6)
        .map(|no| Holes::new(&format!("added-{no}"), 6 * TURN))
        .collect();
    let (read, added) = (AtomicU64::new(0), AtomicU64::new(0));
    let pause = || thread::sleep(Duration::from_micros(300));
    let done = with(FIELDS, Text::Unread, 1 << 16, |programs| {
        let events = programs.events().unwrap();
        let reader = events.reader(|_| {}).unwrap();
        let pages = programs.pages(own()).unwrap();
        let mut taken: Vec<Vec<InFile>> = Vec::new();
        let since = thread::scope(|scope| {
            scope.spawn(|| {
                for page in 0..6 * TURN {
                    files.iter().for_each(|file| file.read(page, 1));
                    read.store(page + 1, SeqCst);
                    let in_turn = page % TURN;
                    while in_turn >= TURN / 2 && added.load(SeqCst) <= page / TURN {
                        pause();
                        if in_turn < TURN - 1 {
                            break;
                        }
                    }
                }
            });
            let adding = scope.spawn(|| {
                let add = |(no, file): (u64, &Holes)| {
                    while read.load(SeqCst) < no * TURN + TURN / 2 {
                        pause();
                    }
                    pages.follow(&[file.mapped]).unwrap();
                    added.store(no + 1, SeqCst);
                    // The page that is being read now can have come too early.
                    read.load(SeqCst) + 1
                };
                (0..).zip(&files).map(add).collect::<Vec<u64>>()
            });
            while read.load(SeqCst) < 6 * TURN {
                pages.end_period(1);
                taken.extend(take(&reader, &pages).map(|taken| taken.files));
            }
            adding.join().unwrap()
        });
        pages.end_period(1);
        taken.extend(take(&reader, &pages).map(|taken| taken.files));
        assert_eq!(pages.missed().unwrap(), 0);
        println!(
            "{} periods, and the files were added at {since:?}",
            taken.len()
        );
        for (no, since) in since.into_iter().enumerate() {
            let of_file: Vec<&InFile> = taken.iter().filter_map(|files| files.get(no)).collect();
            let mut seen = [0_u64; (6 * TURN).div_ceil(64) as usize];
            let mut next = 0;
            for word in of_file.iter().flat_map(|file| &file.words) {
                let (first, last) = (word.read.trailing_zeros(), word.read.ilog2());
                let page = |bit: u32| word.at as u64 * 64 + u64::from(bit);
                assert!(page(first) >= next, "a page came twice or too late");
                next = page(last) + 1;
                seen[word.at] |= word.read;
            }
            let is_missing = |page: &u64| seen[(page / 64) as usize] >> (page % 64) & 1 == 0;
            let missing: Vec<u64> = (since..6 * TURN).filter(is_missing).collect();
            assert_eq!(missing, [], "file {no}");
            let bits: u32 = seen.iter().map(|word| word.count_ones()).sum();
            let added: u64 = of_file.iter().map(|file| file.added).sum();
            assert_eq!(added, u64::from(bits));
        }
    });
    done.unwrap();
}

#[test]
#[ignore = "needs root"]
fn root_units_are_those_of_the_kernel() {
    let file = Holes::new("units", 3000);
    file.advise(0, 3000, libc::POSIX_FADV_SEQUENTIAL);
    let done = with(FIELDS, Text::Unread, 1 << 16, |programs| {
        let events = programs.events().unwrap();
        let reader = events.reader(|_| {}).unwrap();
        // As if somebody else read the file.
        let pages = follow(programs, 1, &[file.mapped]);
        let read = |_| {
            (0..3000).for_each(|page| file.read(page, 1));
            assert_eq!(pages.added_by_target(), 0);
            pages.end_period(1);
            let all = take(&reader, &pages).unwrap();
            if all.files[0].words.iter().all(|word| word.gone == 0) {
                return Some(all);
            }
            // Another program needs the memory just now, and the kernel takes pages back that it has
            // read ahead.
            file.drop(0, 3000);
            pages.end_period(1);
            take(&reader, &pages).unwrap();
            None
        };
        let all = (0..20)
            .find_map(read)
            .expect("a moment without a shortage of memory");
        let (added, by_others) = (all.files[0].added, all.files[0].added_by_others);
        assert_eq!((added, by_others), (3000, 3000));
        let table = pages.table(0, 0).unwrap();
        let known = |word: &Word| (table.present[word.at], 0, table.first[word.at]);
        let words = &all.files[0].words;
        assert_eq!(words.len(), 3000_usize.div_ceil(64));
        for word in words {
            assert_eq!((word.read, word.gone, word.first), known(word), "{word:?}");
        }
        let units: u32 = words.iter().map(|w| w.first.count_ones()).sum();
        // Read-ahead has brought them in large units, where the file system can.
        println!("{units} units");
        file.drop(0, 3000);
        pages.end_period(2);
        let gone = take(&reader, &pages).unwrap();
        let gone = gone.files[0].words.iter().map(|w| w.gone.count_ones());
        let gone: u32 = gone.sum();
        assert_eq!(gone, 3000);
        assert_eq!(pages.missed().unwrap(), 0);
    });
    done.unwrap();
}

/// Runs lines for the shell.
fn shell(lines: &str) -> bool {
    let mut shell = process::Command::new("sh");
    shell.args(["-ec", lines]).status().unwrap().success()
}

/// On btrfs every subvolume gives its files the numbers from 257 on, and the events do not say which
/// subvolume they mean.
#[test]
#[ignore = "needs root"]
fn root_a_file_with_the_same_number_is_another_file() {
    if !shell("modprobe btrfs loop") {
        println!("this kernel has no btrfs, so nothing was tried");
        return;
    }
    let dir = env!("CARGO_TARGET_TMPDIR");
    assert!(shell(&format!(
        "cd {dir}; truncate -s 120M btrfs.image; mkfs.btrfs -q btrfs.image; mkdir -p btrfs
         mount -o loop btrfs.image btrfs
         btrfs -q subvolume create btrfs/one; btrfs -q subvolume create btrfs/two"
    )));
    let files = ["btrfs/one/file", "btrfs/two/file"].map(|name| Holes::new(name, 5000));
    // It goes when nobody has one of its files open any more.
    assert!(shell(&format!(
        "cd {dir}; umount -l btrfs; rm btrfs.image; rmdir btrfs"
    )));
    let [one, two] = &files;
    let number = |of: &Holes| of.file.metadata().unwrap().ino();
    assert_eq!(number(one), number(two));

    let done = with(FIELDS, Text::Unread, 1 << 16, |programs| {
        let events = programs.events().unwrap();
        let reader = events.reader(|_| {}).unwrap();
        let pages = follow(programs, 1, &[one.mapped]);
        two.read(0, 100);
        one.read(3, 1);
        two.drop(0, 100);
        pages.end_period(1);
        let taken = take(&reader, &pages).unwrap();
        assert_eq!(taken.files, [in_file(vec![low(0b1000, 0)], 1, 1)]);
        assert_eq!(pages.table(0, 0).unwrap().present[0], 0b1000);
        assert_eq!(pages.missed().unwrap(), 0);

        // The same programs cannot tell them apart by their numbers.
        assert!(pages.follow(&[one.mapped, two.mapped]).is_err());
    });
    done.unwrap();
}

/// A process that runs among process numbers of its own, as in a container, has another number for
/// the kernel. What it reads itself must not count as read by others.
#[test]
#[ignore = "needs root"]
fn root_the_target_is_known_among_other_process_numbers() {
    let again = "root_every_page_is_noted_in_the_period_of_its_call";
    let output = process::Command::new("unshare")
        .args(["--pid", "--fork", "--mount-proc"])
        .arg(env::current_exe().unwrap())
        .args(["--ignored", "--exact", again])
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&output.stdout);
    assert!(said.contains("1 passed"), "{said}");
}

/// What the disk of a file is set to, after another part of the kernel. None for a file system that
/// lies on no disk of its own.
fn set_for_its_disk(file: &File) -> Option<u64> {
    let device = file.metadata().unwrap().dev();
    let numbers = (libc::major(device), libc::minor(device));
    // A part of a disk has no settings. Those of the disk are one directory above.
    let set = ["queue", "../queue"].map(|queue| {
        let place = format!("/sys/dev/block/{}:{}", numbers.0, numbers.1);
        fs::read_to_string(format!("{place}/{queue}/read_ahead_kb")).ok()
    });
    let set = set.into_iter().flatten().next()?;
    Some(set.trim().parse::<u64>().unwrap() * 1024)
}

/// The kernel doubles the number for a file of which somebody says that they read it from the
/// beginning to the end.
#[test]
#[ignore = "needs root"]
fn root_says_how_far_the_kernel_reads_ahead() {
    let [plain, advised] = ["plain", "advised"].map(|name| Holes::new(name, 8));
    advised.advise(0, 8, libc::POSIX_FADV_SEQUENTIAL);
    let done = with(FIELDS, Text::Unread, 1 << 16, |programs| {
        let files = [plain.mapped, advised.mapped];
        let pages = follow(programs, 1, &files);
        let set = pages.read_ahead_pages(0).unwrap();
        assert_eq!(pages.read_ahead_pages(1), Some(2 * set));
        assert_eq!(pages.read_ahead_pages(2), None);
        let for_the_disk = set_for_its_disk(&plain.file);
        println!("{set} pages, and the disk is set to {for_the_disk:?} bytes");
        assert!(for_the_disk.is_none_or(|bytes| bytes == set * PAGE));
    });
    done.unwrap();
}

/// The kernel's table keeps something of a unit that was evicted. It must not be taken for pages.
#[test]
#[ignore = "needs root"]
fn root_a_unit_that_was_evicted_is_not_there() {
    let file = Holes::new("evicted", 3000);
    file.advise(0, 3000, libc::POSIX_FADV_SEQUENTIAL);
    let done = with(FIELDS, Text::Unread, 1 << 16, |programs| {
        let events = programs.events().unwrap();
        let reader = events.reader(|_| {}).unwrap();
        let pages = follow(programs, 1, &[file.mapped]);
        (0..3000).for_each(|page| file.read(page, 1));
        let words = 3000_usize.div_ceil(64);
        let units = |first: &[u64]| first.iter().map(|word| word.count_ones()).sum::<u32>();
        let before = pages.table(0, 0).unwrap();
        println!("{} units", units(&before.first));
        file.evict();
        // One page of each quarter comes back. The others of its unit do not.
        (0..4).for_each(|quarter| file.read(quarter * 750, 1));
        let after = pages.table(0, 0).unwrap();
        let there = file.in_ram();
        assert_eq!(after.present[..words], there);
        assert_eq!(after.ready[..words], there);
        pages.end_period(1);
        let taken = take(&reader, &pages).unwrap();
        let mut told = vec![0; words];
        for word in &taken.files[0].words {
            told[word.at] = word.read & !word.gone;
        }
        assert_eq!(told, there);
        assert!(units(&there) < 1000, "most pages are gone");
    });
    done.unwrap();
}
