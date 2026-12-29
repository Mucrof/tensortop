//! Tests the page cache programs with this process as the engine. In the middle of its own compute
//! calls it reads and evicts pages chosen by the test, so the expected events are known.
//!
//! These tests need root: `./check --root`. After changing the eBPF programs, run them in a virtual
//! machine first.

#![allow(clippy::unwrap_used, reason = "panicking is fine in tests")]
#![allow(unsafe_code, reason = "std has no API for evicting pages")]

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
    EventKind, EventReader, FileEvents, MappedFile, PageInterval, PageProbes, PageWord, Probe,
    Programs, TensorOffsets, TokenIds, with_programs,
};

const FIELDS: TensorOffsets = TensorOffsets {
    sources: 0,
    sizes: 0,
    strides: 0,
    data: 0,
};
const PAGE: u64 = 4096;

/// A sparse file with read-ahead turned off. None of its pages is cached at the start.
struct SparseFile {
    file: File,
    mapping: MappedFile,
}

impl SparseFile {
    fn new(name: &str, pages: u64) -> SparseFile {
        let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
        File::create(&path)
            .and_then(|f| f.set_len(pages * PAGE))
            .unwrap();
        let file = File::open(&path).unwrap();
        fs::remove_file(&path).unwrap();
        let bytes = usize::try_from(pages * PAGE).unwrap();
        let (any_address, mode) = (std::ptr::null_mut(), libc::PROT_NONE);
        // SAFETY: the kernel chooses the address, and the mapping can't be read or written.
        let start = unsafe {
            libc::mmap(
                any_address,
                bytes,
                mode,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        assert_ne!(start, libc::MAP_FAILED);
        let address = start.addr() as u64;
        let holes = SparseFile {
            file,
            mapping: MappedFile { address, pages },
        };
        holes.advise(0, pages, libc::POSIX_FADV_RANDOM);
        holes.drop(0, pages);
        holes
    }

    fn advise(&self, page: u64, pages: u64, advice: i32) {
        let bytes = |pages: u64| i64::try_from(pages * PAGE).unwrap();
        // SAFETY: the file is open, and all other arguments are numbers.
        let error_code = unsafe {
            libc::posix_fadvise(self.file.as_raw_fd(), bytes(page), bytes(pages), advice)
        };
        assert_eq!(error_code, 0);
    }

    fn drop(&self, page: u64, pages: u64) {
        self.advise(page, pages, libc::POSIX_FADV_DONTNEED);
    }

    /// Evicts all pages the way the kernel does it when memory is low. This leaves shadow entries
    /// in the page cache tree.
    fn evict(&self) {
        let bytes = usize::try_from(self.mapping.pages * PAGE).unwrap();
        let (any_address, mode) = (std::ptr::null_mut(), libc::PROT_READ);
        let (shared, fd) = (libc::MAP_SHARED, self.file.as_raw_fd());
        // SAFETY: the kernel chooses the address, and the file isn't modified.
        let start = unsafe { libc::mmap(any_address, bytes, mode, shared, fd, 0) };
        assert_ne!(start, libc::MAP_FAILED);
        // `MADV_PAGEOUT` only evicts mapped pages.
        for advice in [libc::MADV_POPULATE_READ, libc::MADV_PAGEOUT] {
            // SAFETY: this is the mapping from above, and its contents don't change.
            let error_code = unsafe { libc::madvise(start, bytes, advice) };
            assert_eq!(error_code, 0);
        }
        // SAFETY: there are no pointers into the mapping.
        let error_code = unsafe { libc::munmap(start, bytes) };
        assert_eq!(error_code, 0);
    }

    /// Returns which pages are in RAM according to `mincore`, 64 per word.
    fn in_ram(&self) -> Vec<u64> {
        let mut pages = vec![0_u8; usize::try_from(self.mapping.pages).unwrap()];
        let start =
            std::ptr::without_provenance_mut(usize::try_from(self.mapping.address).unwrap());
        let bytes = pages.len() * usize::try_from(PAGE).unwrap();
        // SAFETY: the kernel writes one byte per page, and the vector has room for them.
        let error_code = unsafe { libc::mincore(start, bytes, pages.as_mut_ptr()) };
        assert_eq!(error_code, 0);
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
extern "C" fn compute(scheduler: u64, graph: u64, work: &&dyn Fn()) -> i32 {
    work();
    black_box(scheduler + graph);
    0
}

/// Calls the compute function from the same place in every pass, like an engine.
#[inline(never)]
fn pass(work: &dyn Fn()) {
    black_box(compute(5, 6, &work));
}

/// A word for pages 0 to 63 of a file, all of them single-page folios.
fn first_word(read: u64, evicted: u64) -> PageWord {
    PageWord {
        index: 0,
        read,
        evicted,
        folio_starts: read,
    }
}

fn in_file(words: Vec<PageWord>, added: u64, added_by_others: u64) -> FileEvents {
    FileEvents {
        words,
        added,
        added_by_others,
    }
}

fn trace(programs: &Programs<'_>, pid: i32, files: &[MappedFile]) -> PageProbes {
    let pages = programs.page_probes(pid).unwrap();
    pages.add_files(files).unwrap();
    pages
}

fn own_pid() -> i32 {
    i32::try_from(process::id()).unwrap()
}

fn take(reader: &EventReader<'_>, pages: &PageProbes) -> Option<PageInterval> {
    reader.take_interval(pages).unwrap()
}

#[test]
#[ignore = "needs root"]
fn root_pages_are_recorded_in_the_interval_of_their_call() {
    let (small, large) = (
        SparseFile::new("small", 100),
        SparseFile::new("large", 5000),
    );
    let foreign = SparseFile::new("foreign", 100);
    // This page is cached before tracing starts.
    small.read(9, 1);
    let calls = RefCell::new(Vec::new());
    let passes_back = RefCell::new(0);
    let result = with_programs(FIELDS, TokenIds::Ignore, 1 << 16, |programs| {
        let events = programs.events().unwrap();
        let reader = events.reader(|event| match event.kind {
            EventKind::Begin {
                returns_to,
                interval,
                ended_interval,
                ..
            } => {
                *passes_back.borrow_mut() = returns_to;
                calls
                    .borrow_mut()
                    .push(format!("{} from {interval} {ended_interval}", event.call));
            }
            EventKind::Return { interval, .. } => calls
                .borrow_mut()
                .push(format!("{} to {interval}", event.call)),
            _ => {}
        });
        let reader = reader.unwrap();
        let _compute = attach(programs, Probe::Compute, compute as *const () as u64);
        // Page tracing hasn't started, so no call ends an interval.
        pass(&|| {});
        reader.read().unwrap();
        let _back = attach(programs, Probe::Return, *passes_back.borrow());

        let files = [small.mapping, large.mapping];
        let pages = trace(programs, own_pid(), &files);
        assert_eq!(take(&reader, &pages), None);
        pass(&|| {
            small.read(3, 2);
            large.read(4097, 1);
            foreign.read(0, 50);
        });
        let before = take(&reader, &pages).unwrap();
        assert_eq!(before.number, 0);
        assert_eq!(before.files, [FileEvents::default(), FileEvents::default()]);
        assert_eq!(take(&reader, &pages), None);

        // Page 5 is read and evicted, page 3 is evicted and read again, and page 9 was cached at
        // the start.
        pass(&|| {
            small.read(5, 1);
            small.drop(5, 1);
            small.drop(3, 1);
            small.read(3, 1);
            small.drop(9, 1);
        });
        // The interval of the previous pass has ended but wasn't collected, so both passes share
        // one.
        pass(&|| small.read(6, 1));
        pages.end_interval(1);
        let first = take(&reader, &pages).unwrap();
        let far = PageWord {
            index: 64,
            read: 2,
            evicted: 0,
            folio_starts: 2,
        };
        assert_eq!(first.number, 1);
        assert_eq!(
            first.files,
            [
                in_file(vec![first_word(0b1_1000, 0)], 2, 0),
                in_file(vec![far], 1, 0)
            ]
        );
        assert!(first.ended_ns > 1_000_000);
        assert_eq!(take(&reader, &pages), None);
        // Pages of the interval that hasn't been collected yet.
        assert_eq!(pages.added_by_target(), 3);

        pages.end_interval(77);
        let second = take(&reader, &pages).unwrap();
        assert_eq!((second.number, second.ended_ns), (2, 77));
        let of_small = vec![first_word(0b0110_1000, 0b10_0010_0000)];
        assert_eq!(
            second.files,
            [in_file(of_small, 3, 0), FileEvents::default()]
        );
        assert_eq!(pages.added_by_target(), 0);

        // Now cached: pages 3, 4 and 6 of the first file, and one page in the second block of the
        // other.
        let (one, other) = (
            pages.cached_pages(0, 0).unwrap(),
            pages.cached_pages(1, 1).unwrap(),
        );
        for table in [&one.present, &one.uptodate, &one.folio_starts] {
            assert_eq!((table[0], table[1]), (0b0101_1000, 0));
        }
        assert_eq!((other.present[0], other.present[1]), (2, 0));
        assert_eq!(pages.cached_pages(1, 0).unwrap().present, [0; 64]);
        assert_eq!(pages.lost_events().unwrap(), 0);
    });
    result.unwrap();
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
fn root_files_added_later_are_traced() {
    let [one, two, three] = ["one", "two", "three"].map(|name| SparseFile::new(name, 5000));
    let result = with_programs(FIELDS, TokenIds::Ignore, 1 << 16, |programs| {
        let events = programs.events().unwrap();
        let reader = events.reader(|_| {}).unwrap();
        let pages = programs.page_probes(own_pid()).unwrap();
        pages.end_interval(1);
        assert_eq!(take(&reader, &pages), None, "nothing is traced yet");
        assert!(pages.cached_pages(0, 0).is_err());

        assert_eq!(pages.add_files(&[one.mapping]).unwrap(), 0..1);
        one.read(1, 1);
        two.read(0, 1);
        let further = [two.mapping, three.mapping];
        assert_eq!(pages.add_files(&further).unwrap(), 1..3);
        one.read(2, 1);
        two.read(6, 1);
        three.read(4096, 1);
        assert_eq!(pages.added_by_target(), 4);
        pages.end_interval(2);
        let interval = take(&reader, &pages).unwrap();
        let far = PageWord {
            index: 64,
            read: 1,
            evicted: 0,
            folio_starts: 1,
        };
        let expected = [
            vec![first_word(0b110, 0)],
            vec![first_word(1 << 6, 0)],
            vec![far],
        ];
        let expected = expected.map(|words| {
            let added = words[0].read.count_ones();
            in_file(words, added.into(), 0)
        });
        assert_eq!(interval.files, expected);

        // Every file number leads to the page cache of its own file.
        let present = |file, block| pages.cached_pages(file, block).unwrap().present[0];
        assert_eq!([present(0, 0), present(1, 0)], [0b110, 1 << 6 | 1]);
        assert_eq!([present(2, 0), present(2, 1)], [0, 1]);
        assert!(pages.cached_pages(3, 0).is_err());
        let mapped = [0, 1, 2, 3].map(|file| pages.with_mapping(file, |mapping| mapping));
        let all = [one.mapping, two.mapping, three.mapping].map(Some);
        assert_eq!((&mapped[..3], mapped[3]), (&all[..], None));
        assert_eq!(pages.lost_events().unwrap(), 0);
    });
    result.unwrap();
}

/// The engine can unload a model, and its file can then be overwritten with a larger one.
#[test]
#[ignore = "needs root"]
fn root_removed_files_are_no_longer_traced() {
    let [kept, removed] = ["kept", "removed"].map(|name| SparseFile::new(name, 5000));
    let result = with_programs(FIELDS, TokenIds::Ignore, 1 << 16, |programs| {
        let events = programs.events().unwrap();
        let reader = events.reader(|_| {}).unwrap();
        // The file had 4,096 pages at first.
        let smaller = MappedFile {
            pages: 4096,
            ..removed.mapping
        };
        let pages = trace(programs, own_pid(), &[kept.mapping, smaller]);
        let read_all = |page| [&kept, &removed].map(|file| file.read(page, 1));
        let one_page = |word: PageWord| in_file(vec![word], 1, 0);
        read_all(1);
        pages.end_interval(1);
        let interval = take(&reader, &pages).unwrap();
        assert_eq!(
            interval.files,
            [(); 2].map(|()| one_page(first_word(0b10, 0)))
        );

        pages.remove_files(1..2).unwrap();
        let is_mapped = |file| pages.with_mapping(file, |_| ()).is_some();
        assert_eq!([0, 1, 2].map(is_mapped), [true, false, false]);
        // There is nothing left to remove.
        pages.remove_files(1..3).unwrap();
        read_all(2);
        // This page is past the end that the file had at first.
        removed.read(4097, 1);
        pages.end_interval(2);
        let interval = take(&reader, &pages).unwrap();
        let nothing = FileEvents::default;
        assert_eq!(interval.files, [one_page(first_word(0b100, 0)), nothing()]);
        assert_eq!(pages.lost_events().unwrap(), 0);

        // Its new content is another model.
        assert_eq!(pages.add_files(&[removed.mapping]).unwrap(), 2..3);
        // `folio_starts` can contain bits from an earlier interval, so read from another word.
        read_all(64);
        pages.end_interval(3);
        let interval = take(&reader, &pages).unwrap();
        let expected = || {
            one_page(PageWord {
                index: 1,
                ..first_word(1, 0)
            })
        };
        assert_eq!(interval.files, [expected(), nothing(), expected()]);
        assert_eq!(pages.lost_events().unwrap(), 0);
    });
    result.unwrap();
}

/// One thread reads pages, one adds files, and one collects intervals, all at the same time.
#[test]
#[ignore = "needs root"]
fn root_adding_files_during_reads_loses_no_events() {
    // One file is added each time another 1,000 pages of every file have been read. Adding a file
    // takes about 0.1 s, so the second half of these pages is read slowly.
    const TURN: u64 = 1000;
    let files: Vec<SparseFile> = (0..6)
        .map(|number| SparseFile::new(&format!("added-{number}"), 6 * TURN))
        .collect();
    let (read, added) = (AtomicU64::new(0), AtomicU64::new(0));
    let pause = || thread::sleep(Duration::from_micros(300));
    let result = with_programs(FIELDS, TokenIds::Ignore, 1 << 16, |programs| {
        let events = programs.events().unwrap();
        let reader = events.reader(|_| {}).unwrap();
        let pages = programs.page_probes(own_pid()).unwrap();
        let mut taken: Vec<Vec<FileEvents>> = Vec::new();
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
                let add = |(number, file): (u64, &SparseFile)| {
                    while read.load(SeqCst) < number * TURN + TURN / 2 {
                        pause();
                    }
                    let result = pages.add_files(&[file.mapping]);
                    // The other thread waits for this number, also if adding the file fails.
                    added.store(if result.is_ok() { number + 1 } else { u64::MAX }, SeqCst);
                    result.unwrap();
                    // The page that is being read right now may have been too early.
                    read.load(SeqCst) + 1
                };
                (0..).zip(&files).map(add).collect::<Vec<u64>>()
            });
            while read.load(SeqCst) < 6 * TURN {
                pages.end_interval(1);
                taken.extend(take(&reader, &pages).map(|interval| interval.files));
            }
            adding.join().unwrap()
        });
        pages.end_interval(1);
        taken.extend(take(&reader, &pages).map(|interval| interval.files));
        assert_eq!(pages.lost_events().unwrap(), 0);
        println!("{} intervals, files added at pages {since:?}", taken.len());
        for (index, since) in since.into_iter().enumerate() {
            let of_file: Vec<&FileEvents> =
                taken.iter().filter_map(|files| files.get(index)).collect();
            let mut seen = [0_u64; (6 * TURN).div_ceil(64) as usize];
            let mut next = 0;
            for word in of_file.iter().flat_map(|file| &file.words) {
                let (first, last) = (word.read.trailing_zeros(), word.read.ilog2());
                let page = |bit: u32| word.index as u64 * 64 + u64::from(bit);
                assert!(page(first) >= next, "duplicate or late event for a page");
                next = page(last) + 1;
                seen[word.index] |= word.read;
            }
            let is_missing = |page: &u64| seen[(page / 64) as usize] >> (page % 64) & 1 == 0;
            let missing: Vec<u64> = (since..6 * TURN).filter(is_missing).collect();
            assert_eq!(missing, [], "file {index}");
            let bits: u32 = seen.iter().map(|word| word.count_ones()).sum();
            let added: u64 = of_file.iter().map(|file| file.added).sum();
            assert_eq!(added, u64::from(bits));
        }
    });
    result.unwrap();
}

#[test]
#[ignore = "needs root"]
fn root_folios_match_the_page_cache() {
    let file = SparseFile::new("units", 3000);
    file.advise(0, 3000, libc::POSIX_FADV_SEQUENTIAL);
    let result = with_programs(FIELDS, TokenIds::Ignore, 1 << 16, |programs| {
        let events = programs.events().unwrap();
        let reader = events.reader(|_| {}).unwrap();
        // PID 1 as the target, as if another process read the file.
        let pages = trace(programs, 1, &[file.mapping]);
        let read = |_| {
            (0..3000).for_each(|page| file.read(page, 1));
            assert_eq!(pages.added_by_target(), 0);
            pages.end_interval(1);
            let all = take(&reader, &pages).unwrap();
            if all.files[0].words.iter().all(|word| word.evicted == 0) {
                return Some(all);
            }
            // Memory is low right now, and the kernel evicts pages that it has read ahead. Try
            // again.
            file.drop(0, 3000);
            pages.end_interval(1);
            take(&reader, &pages).unwrap();
            None
        };
        let all = (0..20)
            .find_map(read)
            .expect("memory was low in every attempt");
        let (added, by_others) = (all.files[0].added, all.files[0].added_by_others);
        assert_eq!((added, by_others), (3000, 3000));
        let table = pages.cached_pages(0, 0).unwrap();
        let known =
            |word: &PageWord| (table.present[word.index], 0, table.folio_starts[word.index]);
        let words = &all.files[0].words;
        assert_eq!(words.len(), 3000_usize.div_ceil(64));
        for word in words {
            assert_eq!(
                (word.read, word.evicted, word.folio_starts),
                known(word),
                "{word:?}"
            );
        }
        let folios: u32 = words.iter().map(|w| w.folio_starts.count_ones()).sum();
        // Read-ahead uses large folios if the file system supports them.
        println!("{folios} folios");
        file.drop(0, 3000);
        pages.end_interval(2);
        let evicted = take(&reader, &pages).unwrap();
        let evicted = evicted.files[0]
            .words
            .iter()
            .map(|w| w.evicted.count_ones());
        let evicted: u32 = evicted.sum();
        assert_eq!(evicted, 3000);
        assert_eq!(pages.lost_events().unwrap(), 0);
    });
    result.unwrap();
}

/// Runs a shell script.
fn shell(lines: &str) -> bool {
    let mut shell = process::Command::new("sh");
    shell.args(["-ec", lines]).status().unwrap().success()
}

/// On btrfs, the inode numbers of every subvolume start at 257, and page cache events don't contain
/// the subvolume.
#[test]
#[ignore = "needs root"]
fn root_btrfs_files_with_the_same_inode_are_distinguished() {
    if !shell("modprobe btrfs loop") {
        println!("btrfs is not available, test skipped");
        return;
    }
    let dir = env!("CARGO_TARGET_TMPDIR");
    assert!(shell(&format!(
        "cd {dir}; truncate -s 120M btrfs.image; mkfs.btrfs -q btrfs.image; mkdir -p btrfs
         mount -o loop btrfs.image btrfs
         btrfs -q subvolume create btrfs/one; btrfs -q subvolume create btrfs/two"
    )));
    let files = ["btrfs/one/file", "btrfs/two/file"].map(|name| SparseFile::new(name, 5000));
    // The lazy unmount completes when the last file is closed.
    assert!(shell(&format!(
        "cd {dir}; umount -l btrfs; rm btrfs.image; rmdir btrfs"
    )));
    let [one, two] = &files;
    let number = |file: &SparseFile| file.file.metadata().unwrap().ino();
    assert_eq!(number(one), number(two));

    let result = with_programs(FIELDS, TokenIds::Ignore, 1 << 16, |programs| {
        let events = programs.events().unwrap();
        let reader = events.reader(|_| {}).unwrap();
        let pages = trace(programs, 1, &[one.mapping]);
        two.read(0, 100);
        one.read(3, 1);
        two.drop(0, 100);
        pages.end_interval(1);
        let interval = take(&reader, &pages).unwrap();
        assert_eq!(interval.files, [in_file(vec![first_word(0b1000, 0)], 1, 1)]);
        assert_eq!(pages.cached_pages(0, 0).unwrap().present[0], 0b1000);
        assert_eq!(pages.lost_events().unwrap(), 0);

        // The programs can't tell them apart by inode number either.
        assert!(pages.add_files(&[one.mapping, two.mapping]).is_err());
    });
    result.unwrap();
}

/// A process in a PID namespace, such as a container, has a different PID outside of it. Its own
/// reads must not be counted as reads by others, even if it hasn't made a compute call yet.
#[test]
#[ignore = "needs root"]
fn root_target_in_a_pid_namespace_is_recognized() {
    let again = [
        "root_pages_are_recorded_in_the_interval_of_their_call",
        "root_files_added_later_are_traced",
    ];
    let output = process::Command::new("unshare")
        .args(["--pid", "--fork", "--mount-proc"])
        .arg(env::current_exe().unwrap())
        .args(["--ignored", "--exact"])
        .args(again)
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("2 passed"), "{stdout}");
}

/// Returns the read-ahead setting of the file's disk in bytes, as reported by sysfs. `None` for
/// file systems without a disk of their own.
fn disk_read_ahead(file: &File) -> Option<u64> {
    let device = file.metadata().unwrap().dev();
    let numbers = (libc::major(device), libc::minor(device));
    // A partition has no queue directory. The one of its disk is one level up.
    let set = ["queue", "../queue"].map(|queue| {
        let sysfs_path = format!("/sys/dev/block/{}:{}", numbers.0, numbers.1);
        fs::read_to_string(format!("{sysfs_path}/{queue}/read_ahead_kb")).ok()
    });
    let set = set.into_iter().flatten().next()?;
    Some(set.trim().parse::<u64>().unwrap() * 1024)
}

/// `POSIX_FADV_SEQUENTIAL` doubles the read-ahead window of a file.
#[test]
#[ignore = "needs root"]
fn root_read_ahead_window_is_reported() {
    let [plain, advised] = ["plain", "advised"].map(|name| SparseFile::new(name, 8));
    advised.advise(0, 8, libc::POSIX_FADV_SEQUENTIAL);
    let result = with_programs(FIELDS, TokenIds::Ignore, 1 << 16, |programs| {
        let files = [plain.mapping, advised.mapping];
        let pages = trace(programs, 1, &files);
        let set = pages.read_ahead_pages(0).unwrap();
        assert_eq!(pages.read_ahead_pages(1), Some(2 * set));
        assert_eq!(pages.read_ahead_pages(2), None);
        let for_the_disk = disk_read_ahead(&plain.file);
        println!("window of {set} pages, disk setting: {for_the_disk:?} bytes");
        assert!(for_the_disk.is_none_or(|bytes| bytes == set * PAGE));
    });
    result.unwrap();
}

/// Evicted folios leave shadow entries in the page cache tree. They must not be mistaken for pages.
#[test]
#[ignore = "needs root"]
fn root_evicted_folios_are_not_reported_as_present() {
    let file = SparseFile::new("evicted", 3000);
    file.advise(0, 3000, libc::POSIX_FADV_SEQUENTIAL);
    let result = with_programs(FIELDS, TokenIds::Ignore, 1 << 16, |programs| {
        let events = programs.events().unwrap();
        let reader = events.reader(|_| {}).unwrap();
        let pages = trace(programs, 1, &[file.mapping]);
        (0..3000).for_each(|page| file.read(page, 1));
        let words = 3000_usize.div_ceil(64);
        let folios = |first: &[u64]| first.iter().map(|word| word.count_ones()).sum::<u32>();
        let before = pages.cached_pages(0, 0).unwrap();
        println!("{} folios", folios(&before.folio_starts));
        file.evict();
        // One page of each quarter is read again, but not the rest of its folio.
        (0..4).for_each(|quarter| file.read(quarter * 750, 1));
        let after = pages.cached_pages(0, 0).unwrap();
        let in_ram = file.in_ram();
        assert_eq!(after.present[..words], in_ram);
        assert_eq!(after.uptodate[..words], in_ram);
        pages.end_interval(1);
        let interval = take(&reader, &pages).unwrap();
        let mut bitmap = vec![0; words];
        for word in &interval.files[0].words {
            bitmap[word.index] = word.read & !word.evicted;
        }
        assert_eq!(bitmap, in_ram);
        assert!(folios(&in_ram) < 1000, "most pages should be evicted");
    });
    result.unwrap();
}
