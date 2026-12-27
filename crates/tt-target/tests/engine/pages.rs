//! RAM and disk data, compared with what the kernel reports.

#![allow(unsafe_code, reason = "std has no API for evicting pages")]

use std::{
    fs::{self, File},
    io::Write,
    os::{fd::AsRawFd, unix::fs::MetadataExt},
    path::Path,
};

use tt_fixtures::Server;
use tt_model::{Piece, SetNo};
use tt_session::{Amount, AtHome, FromDisk, Observation, Session, Source, SourceState, Use};

use crate::{Seen, engine, follow, made, start_with};

const PAGE: u64 = 4096;

fn size(bytes: u64) -> usize {
    usize::try_from(bytes).unwrap()
}

/// Returns which pages of the file are in RAM.
pub fn in_ram(file: &File) -> Vec<bool> {
    let bytes = size(file.metadata().unwrap().len());
    let mut pages = vec![0_u8; bytes.div_ceil(size(PAGE))];
    let (none, rights) = (std::ptr::null_mut(), libc::PROT_NONE);
    // SAFETY: the kernel chooses the address, and the mapping can't be read or written.
    let place = unsafe { libc::mmap(none, bytes, rights, libc::MAP_SHARED, file.as_raw_fd(), 0) };
    assert_ne!(place, libc::MAP_FAILED);
    // SAFETY: the kernel writes one byte per page, and the vector has room for them.
    let failed = unsafe { libc::mincore(place, bytes, pages.as_mut_ptr()) };
    // SAFETY: this is the mapping from above, and there are no pointers into it.
    let failed = failed + unsafe { libc::munmap(place, bytes) };
    assert_eq!(failed, 0);
    pages.iter().map(|page| page & 1 == 1).collect()
}

/// Evicts all pages of this file, like the kernel does when memory is low. The engine may have
/// mapped it under another name, or it may have been deleted, so it's identified by its inode.
fn evict(pid: u32, file: &File) {
    // Dirty pages can't be evicted.
    file.sync_all().unwrap();
    let maps = fs::read_to_string(format!("/proc/{pid}/maps")).unwrap();
    let inode = file.metadata().unwrap().ino().to_string();
    let is_it = |line: &&str| line.split_whitespace().nth(4) == Some(&inode);
    let piece = |line: &str| {
        let (start, end) = line
            .split_whitespace()
            .next()
            .unwrap()
            .split_once('-')
            .unwrap();
        let number = |text| usize::from_str_radix(text, 16).unwrap();
        let (start, end) = (number(start), number(end));
        libc::iovec {
            iov_base: std::ptr::without_provenance_mut(start),
            iov_len: end - start,
        }
    };
    let pieces: Vec<libc::iovec> = maps.lines().filter(is_it).map(piece).collect();
    assert!(!pieces.is_empty());
    // SAFETY: the call only takes integers.
    let process = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0) };
    assert!(process >= 0);
    // A page that another CPU has just added is still in that CPU's batch list and gets skipped. If
    // any page is left, the kernel drains these lists, so the second round evicts everything.
    // KERNEL(7.0, 7.4): mm/madvise.c madvise_cold_or_pageout_pte_range, mm/fadvise.c generic_fadvise
    for _ in 0..2 {
        for piece in &pieces {
            let (call, advice) = (libc::SYS_process_madvise, libc::MADV_PAGEOUT);
            // SAFETY: the range is in the other process, which doesn't write to it. Its pages are
            // read from the file again when needed.
            let done = unsafe { libc::syscall(call, process, &raw const *piece, 1, advice, 0) };
            assert_eq!(done, i64::try_from(piece.iov_len).unwrap());
        }
        // This also evicts pages that the engine has never touched.
        // SAFETY: the file is open, and all other arguments are numbers.
        unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
    }
    // SAFETY: we own the descriptor, and it isn't used again.
    unsafe { libc::close(i32::try_from(process).unwrap()) };
    assert!(!in_ram(file).contains(&true));
}

/// Returns how many bytes the engine has read from disk since it started, according to the kernel.
pub fn read_bytes(pid: u32) -> u64 {
    let counters = fs::read_to_string(format!("/proc/{pid}/io")).unwrap();
    let line = counters
        .lines()
        .find_map(|line| line.strip_prefix("read_bytes: "));
    line.unwrap().parse().unwrap()
}

/// Evicts all pages, sends a request, and returns how many bytes the engine read from disk to
/// answer it.
pub fn read_for_an_answer(server: &Server, files: &[File], tokens: &[u32], written: usize) -> u64 {
    // The first requests may need parts of the engine's code that were never read from disk before.
    for _ in 0..2 {
        assert!(server.complete(tokens, written).unwrap());
    }
    for file in files {
        evict(server.pid(), file);
    }
    let before = read_bytes(server.pid());
    assert!(server.complete(tokens, written).unwrap());
    read_bytes(server.pid()) - before
}

/// Returns the disk reads of the model during `work` in bytes, according to the observations.
pub fn reported_read_bytes(seen: &Seen) -> u64 {
    let of_one = |o: &Observation| match o {
        Observation::Disk(period) => {
            let pages: u64 = period
                .read
                .iter()
                .map(|run| run.pages.end - run.pages.start)
                .sum();
            let tables: u64 = period.tables.iter().map(|table| table.read_bytes).sum();
            pages * PAGE + tables
        }
        _ => 0,
    };
    seen.work().iter().map(of_one).sum()
}

/// Returns how many bytes of the model were read more than once in an interval, and how many bytes
/// were read from other files.
fn other_reads(seen: &Seen) -> (u64, u64) {
    let of_one = |o: &Observation| match o {
        Observation::Disk(period) => (period.again_bytes, period.other_bytes),
        _ => (0, 0),
    };
    let all = seen.work().iter().map(of_one);
    all.fold((0, 0), |sum, one| (sum.0 + one.0, sum.1 + one.1))
}

pub fn session(seen: &Seen) -> Session {
    let mut session = Session::new(64 << 20);
    for observation in &seen.all {
        session.observe(observation.clone()).unwrap();
    }
    session
}

/// Checks that the session and the kernel agree about every tensor of the only model, which has
/// these files.
pub fn assert_same_as_kernel(session: &Session, files: &[File]) {
    let pages: Vec<Vec<bool>> = files.iter().map(in_ram).collect();
    assert_eq!(session.models().len(), 1);
    let no = session.models()[0];
    let (now, model) = (session.now(no).unwrap(), session.model(no).unwrap());
    for (tensor, about) in model.tensors() {
        let range = &about.range;
        let pages = &pages[size(range.file.0.into())];
        let pages_of = range.start..range.end;
        let of_page = |page: u64| {
            let (start, end) = (page * PAGE, (page + 1) * PAGE);
            let bytes = end.min(pages_of.end) - start.max(pages_of.start);
            if pages[size(page)] { bytes } else { 0 }
        };
        let there: u64 = (range.start / PAGE..range.end.div_ceil(PAGE))
            .map(of_page)
            .sum();
        let facts = now.facts(&[Piece::Tensor(tensor)]);
        assert_eq!(
            facts.homes.file.in_ram_bytes + facts.beside_copy.bytes(),
            there,
            "{}",
            about.name
        );
        assert_eq!(facts.homes.file.unknown_bytes, 0, "{}", about.name);
    }
}

/// All pages are evicted. Then the engine computes one token with known experts.
#[test]
#[ignore = "needs root and the engine"]
fn root_disk_reads_of_a_pass_match_the_kernel() {
    const TOKEN: u32 = 5;
    let made = made("disk");
    let file = [File::open(&made.file).unwrap()];
    // Without repacking, all tensors stay in the file.
    let server = Server::start(&made.file, &["--no-repack"], &[]).unwrap();
    let before = read_bytes(server.pid());
    let mut read = 0;
    let mut seen = follow(&server, vec![engine(&server)], || {
        read = read_for_an_answer(&server, &file, &[TOKEN], 1);
    });
    let beside = read_bytes(server.pid()) - before - read;
    let seen = seen.remove(0);
    let lost = seen
        .all
        .iter()
        .find(|o| matches!(o, Observation::Lost { source, .. } if *source == Source::Disk));
    assert_eq!(lost, None);
    assert!(read > 0);
    let (again, elsewhere) = other_reads(&seen);
    assert_eq!((reported_read_bytes(&seen), again), (read, 0));
    // The engine may need a new part of its own code at any time, and some kernels count that read.
    // Usually it is zero.
    assert!(elsewhere <= beside, "{elsewhere} of {beside}");

    let session = session(&seen);
    assert_same_as_kernel(&session, &file);
    let no = session.models()[0];
    let pass = session.passes(no).next_back().unwrap().no;
    let after = session.after(no, pass).unwrap();
    assert!(after.read_ahead_bytes().unwrap() >= PAGE);
    let mut used_bytes = 0;
    for of_layer in 0..made.layers {
        // There is one expert set per layer.
        let set = SetNo(of_layer);
        for expert in made.experts(TOKEN, of_layer) {
            let facts = after.facts(&[Piece::Expert { set, expert }]);
            let bytes = facts.size_bytes;
            let from_disk = FromDisk {
                read_bytes: bytes,
                used: Amount::Exactly(bytes),
                ..FromDisk::default()
            };
            assert_eq!(facts.used, Use::Yes(Amount::Exactly(bytes)));
            assert_eq!(facts.disk, Some(from_disk), "layer {of_layer}, {expert}");
            used_bytes += bytes;
        }
    }
    assert!(used_bytes > 0);
}

/// The engine reads another file in the middle of every pass, and nothing from the model.
#[test]
#[ignore = "needs root and the engine"]
fn root_reads_from_other_files_are_reported_separately() {
    const BYTES: u64 = 24 * PAGE;
    let made = made("elsewhere");
    let path = made.file.with_file_name("another-file");
    let file = File::create(&path).unwrap();
    let server = start_with(&made, ("READ_FILE", path.to_str().unwrap()));
    let start = read_bytes(server.pid());
    let mut read = 0;
    let seen = follow(&server, vec![engine(&server)], || {
        // The file was empty during the passes before `work`.
        (&file).write_all(&vec![7; size(BYTES)]).unwrap();
        file.sync_all().unwrap();
        // SAFETY: the file is open, and all other arguments are numbers.
        unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
        let before = read_bytes(server.pid());
        assert!(server.complete(&[4, 5, 6], 10).unwrap());
        read = read_bytes(server.pid()) - before;
    });
    let all = read_bytes(server.pid()) - start;
    let passes = seen[0].passes().len() as u64;
    assert!(passes >= 10);
    // Any other reads are parts of its own code that it needs for the first time. This can also
    // happen while it is idle.
    assert!((passes * BYTES..(passes + 1) * BYTES).contains(&read));
    let (again, elsewhere) = other_reads(&seen[0]);
    assert_eq!((reported_read_bytes(&seen[0]), again), (0, 0));
    assert!((read..=all).contains(&elsewhere), "{elsewhere} of {all}");
}

/// The engine has repacked the expert tensors into its own memory and no longer needs their pages
/// in the file.
#[test]
#[ignore = "needs root and the engine"]
fn root_repacked_tensors_are_in_ram_after_file_eviction() {
    let made = made("copy");
    let file = [File::open(&made.file).unwrap()];
    let server = Server::start(&made.file, &[], &[]).unwrap();
    let mut read = 0;
    let mut seen = follow(&server, vec![engine(&server)], || {
        read = read_for_an_answer(&server, &file, &[1, 2, 3], 20);
    });
    let seen = seen.remove(0);
    assert_eq!(reported_read_bytes(&seen), read);
    let session = session(&seen);
    assert_same_as_kernel(&session, &file);
    let no = session.models()[0];
    let model = session.model(no).unwrap();
    let sets = (0..).map(SetNo).zip(model.expert_sets());
    let experts = sets.flat_map(|(set, about)| {
        (0..about.experts).map(move |expert| Piece::Expert { set, expert })
    });
    let experts: Vec<Piece> = experts.collect();
    let facts = session.now(no).unwrap().facts(&experts);
    let copied = AtHome {
        in_ram_bytes: facts.size_bytes,
        ..AtHome::default()
    };
    assert_eq!(facts.homes.converted, copied);
}

/// On tmpfs there are no page cache events for reads, but the resident pages are still known.
#[test]
#[ignore = "needs root and the engine"]
fn root_model_on_tmpfs_has_no_disk_reads() {
    let on_disk = made("memory");
    let dir = Path::new("/dev/shm").join(format!("tensortop-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let path = dir.join("model.gguf");
    fs::copy(&on_disk.file, &path).unwrap();
    let file = [File::open(&path).unwrap()];
    let server = Server::start(&path, &["--no-repack"], &[]).unwrap();
    let mut seen = follow(&server, vec![engine(&server)], || {
        assert!(server.complete(&[1, 2, 3], 20).unwrap());
    });
    let seen = seen.remove(0);
    let session = session(&seen);
    assert!(!in_ram(&file[0]).contains(&false));
    assert_same_as_kernel(&session, &file);
    let state = |source| session.sources().get(&source).cloned();
    assert_eq!(state(Source::Ram), Some(SourceState::Working));
    assert!(matches!(state(Source::Disk), Some(SourceState::Missing(_))));
    // Read-ahead doesn't apply here.
    let model = session.models()[0];
    assert_eq!(session.now(model).unwrap().read_ahead_bytes(), Some(0));
    let strange = |o: &&Observation| match o {
        Observation::Lost { source, .. } => *source == Source::Disk,
        o => matches!(o, Observation::Disk(_)),
    };
    assert_eq!(seen.all.iter().find(strange), None);
    drop(server);
    fs::remove_dir_all(&dir).unwrap();
}
