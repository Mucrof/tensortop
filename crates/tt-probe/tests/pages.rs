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
    fs::File,
    hint::black_box,
    os::{fd::AsRawFd, unix::fs::FileExt},
    path::Path,
    process,
};

use common::attach;
use tt_probe::{Fields, MappedFile, Pages, Program, Reader, Taken, What, Word, with};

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
        std::fs::remove_file(&path).unwrap();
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
    let done = with(FIELDS, 1 << 16, |programs| {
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

        let own = i32::try_from(process::id()).unwrap();
        let files = [small.mapped, large.mapped];
        let pages = programs.follow_pages(own, &files).unwrap();
        assert_eq!(take(&reader, &pages), None);
        pass(&|| {
            small.read(3, 2);
            large.read(4097, 1);
            foreign.read(0, 50);
        });
        let before = take(&reader, &pages).unwrap();
        assert_eq!((before.period, before.added_pages), (0, 0));
        assert_eq!(before.files, [vec![], vec![]]);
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
        assert_eq!(
            (first.period, first.added_pages, first.added_by_others),
            (1, 3, 0)
        );
        let far = Word {
            at: 64,
            read: 2,
            gone: 0,
            first: 2,
        };
        assert_eq!(first.files, [vec![low(0b1_1000, 0)], vec![far]]);
        assert!(first.ended_ns > 1_000_000);
        assert_eq!(take(&reader, &pages), None);

        pages.end_period(77);
        let second = take(&reader, &pages).unwrap();
        assert_eq!(
            (second.period, second.added_pages, second.ended_ns),
            (2, 3, 77)
        );
        assert_eq!(
            second.files,
            [vec![low(0b0110_1000, 0b10_0010_0000)], vec![]]
        );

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

#[test]
#[ignore = "needs root"]
fn root_units_are_those_of_the_kernel() {
    let file = Holes::new("units", 3000);
    file.advise(0, 3000, libc::POSIX_FADV_SEQUENTIAL);
    let done = with(FIELDS, 1 << 16, |programs| {
        let events = programs.events().unwrap();
        let reader = events.reader(|_| {}).unwrap();
        // As if somebody else read the file.
        let pages = programs.follow_pages(1, &[file.mapped]).unwrap();
        (0..3000).for_each(|page| file.read(page, 1));
        pages.end_period(1);
        let all = take(&reader, &pages).unwrap();
        assert_eq!((all.added_pages, all.added_by_others), (3000, 3000));
        let table = pages.table(0, 0).unwrap();
        let known = |word: &Word| (table.present[word.at], 0, table.first[word.at]);
        let words = &all.files[0];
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
        let gone: u32 = gone.files[0].iter().map(|w| w.gone.count_ones()).sum();
        assert_eq!(gone, 3000);
        assert_eq!(pages.missed().unwrap(), 0);
    });
    done.unwrap();
}
