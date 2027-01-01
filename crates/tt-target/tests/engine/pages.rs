//! RAM and disk data, compared with what the kernel reports.

#![allow(unsafe_code, reason = "std has no API for evicting pages")]

use std::{
    fs::{self, File},
    io::Write,
    os::{fd::AsRawFd, unix::fs::MetadataExt},
    path::Path,
    thread,
    time::Duration,
};

use tt_fixtures::{Server, delay_engine_searches};
use tt_model::{Piece, SetId};
use tt_session::{
    Amount, DiskActivity, ModelId, Observation, PageRun, Residency, Session, Source, SourceState,
    Usage,
};

use crate::{Trace, engine, model, start_with_library, trace};

pub const PAGE: u64 = 4096;

fn size(bytes: u64) -> usize {
    usize::try_from(bytes).unwrap()
}

/// Returns which pages of the file are in RAM.
pub fn in_ram(file: &File) -> Vec<bool> {
    let bytes = size(file.metadata().unwrap().len());
    let mut pages = vec![0_u8; bytes.div_ceil(size(PAGE))];
    let (any_address, mode) = (std::ptr::null_mut(), libc::PROT_NONE);
    // SAFETY: the kernel chooses the address, and the mapping can't be read or written.
    let address = unsafe {
        libc::mmap(
            any_address,
            bytes,
            mode,
            libc::MAP_SHARED,
            file.as_raw_fd(),
            0,
        )
    };
    assert_ne!(address, libc::MAP_FAILED);
    // SAFETY: the kernel writes one byte per page, and the vector has room for them.
    let error_code = unsafe { libc::mincore(address, bytes, pages.as_mut_ptr()) };
    // SAFETY: this is the mapping from above, and there are no pointers into it.
    let error_code = error_code + unsafe { libc::munmap(address, bytes) };
    assert_eq!(error_code, 0);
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
    // KERNEL(7.0, 7.4): mm/madvise.c madvise_cold_or_pageout_pte_range, mm/fadvise.c
    // generic_fadvise
    for _ in 0..2 {
        for piece in &pieces {
            let (call, advice) = (libc::SYS_process_madvise, libc::MADV_PAGEOUT);
            // SAFETY: the range is in the other process, which doesn't write to it. Its pages are
            // read from the file again when needed.
            let result = unsafe { libc::syscall(call, process, &raw const *piece, 1, advice, 0) };
            assert_eq!(result, i64::try_from(piece.iov_len).unwrap());
        }
        // This also evicts pages that the engine has never touched.
        drop_cached_pages(file);
    }
    // SAFETY: we own the descriptor, and it isn't used again.
    unsafe { libc::close(i32::try_from(process).unwrap()) };
    assert!(!in_ram(file).contains(&true));
}

/// Evicts the pages of a file that no process has mapped.
pub fn drop_cached_pages(file: &File) {
    // Dirty pages can't be evicted.
    file.sync_all().unwrap();
    // SAFETY: the file is open, and all other arguments are numbers.
    unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
}

/// Returns how many bytes the engine has read from disk since it started, according to the kernel.
pub fn read_bytes(pid: u32) -> u64 {
    let counters = fs::read_to_string(format!("/proc/{pid}/io")).unwrap();
    let line = counters
        .lines()
        .find_map(|line| line.strip_prefix("read_bytes: "));
    line.unwrap().parse().unwrap()
}

/// Returns how many bytes of the file are in the page cache. Unlike [`in_ram`], this includes pages
/// that the kernel is still reading. After a request, it can still be reading ahead.
/// KERNEL(7.0, 7.4): mm/filemap.c cachestat, mm/mincore.c mincore_page
pub fn cached_bytes(file: &File) -> u64 {
    // The libc crate lacks this number on x86-64. It's the same on every architecture.
    const SYS_CACHESTAT: libc::c_long = 451;
    // Offset and length of the range. A length of 0 means the rest of the file.
    let range = [0_u64; 2];
    // The first of the five counters is the number of cached pages.
    let mut counters = [0_u64; 5];
    let (from, to) = (&raw const range, &raw mut counters);
    // SAFETY: the kernel reads two numbers and writes five, which is the size of the arrays.
    let result = unsafe { libc::syscall(SYS_CACHESTAT, file.as_raw_fd(), from, to, 0) };
    assert_eq!(result, 0);
    counters[0] * PAGE
}

/// Evicts all pages, sends a request, and returns how many bytes of the files the engine read from
/// disk to answer it. Its own counter can be larger, because it may also need a part of its code
/// that isn't in RAM yet, and some kernels count that read.
pub fn request_after_eviction(
    server: &Server,
    files: &[File],
    tokens: &[u32],
    answer_tokens: usize,
) -> u64 {
    for file in files {
        evict(server.pid(), file);
    }
    assert!(server.complete(tokens, answer_tokens).unwrap());
    files.iter().map(cached_bytes).sum()
}

/// Returns the disk reads of a model after the warm-up in bytes, according to the observations:
/// through the page cache, and with direct I/O.
fn reads_by_kind(trace: &Trace, model: ModelId) -> (u64, u64) {
    let bytes = |runs: &[PageRun]| -> u64 {
        let pages = runs.iter().map(|run| run.pages.end - run.pages.start);
        pages.sum::<u64>() * PAGE
    };
    let read_bytes = |observation: &Observation| match observation {
        Observation::Disk(interval) if interval.model == model => {
            let tables: u64 = interval.tables.iter().map(|table| table.read_bytes).sum();
            let direct_tables: u64 = interval.direct_tables.iter().map(|table| table.bytes).sum();
            (
                bytes(&interval.read) + tables,
                bytes(&interval.direct) + direct_tables,
            )
        }
        _ => (0, 0),
    };
    let all = trace.work().iter().map(read_bytes);
    all.fold((0, 0), |sum, one| (sum.0 + one.0, sum.1 + one.1))
}

/// Returns the disk reads of a model after the warm-up in bytes, according to the observations.
pub fn reported_read_bytes(trace: &Trace, model: ModelId) -> u64 {
    let (cached, direct) = reads_by_kind(trace, model);
    cached + direct
}

/// Returns how many of these bytes were read with direct I/O.
pub fn reported_direct_bytes(trace: &Trace, model: ModelId) -> u64 {
    reads_by_kind(trace, model).1
}

/// Whether another process may have caused some of the reported disk reads. This includes tensortop,
/// which must not load any page that the kernel has evicted.
pub fn has_uncertain_reads(trace: &Trace) -> bool {
    let is_uncertain = |observation: &Observation| matches!(observation, Observation::Disk(interval) if interval.uncertain);
    trace.work().iter().any(is_uncertain)
}

/// Returns how many bytes of the model were read more than once in an interval, and how many bytes
/// were read from other files.
pub fn other_reads(trace: &Trace) -> (u64, u64) {
    let read_bytes = |observation: &Observation| match observation {
        Observation::Disk(interval) => (interval.reread_bytes, interval.other_bytes),
        _ => (0, 0),
    };
    let all = trace.work().iter().map(read_bytes);
    all.fold((0, 0), |sum, one| (sum.0 + one.0, sum.1 + one.1))
}

pub fn session(trace: &Trace) -> Session {
    let mut session = Session::new(64 << 20);
    for observation in &trace.all {
        session.observe(observation.clone()).unwrap();
    }
    session
}

/// Checks that the session and the kernel agree about every tensor of the only model, which has
/// these files.
pub fn assert_same_as_kernel(session: &Session, files: &[File]) {
    let pages: Vec<Vec<bool>> = files.iter().map(in_ram).collect();
    assert_eq!(session.models().len(), 1);
    let id = session.models()[0];
    let (now, model) = (session.current(id).unwrap(), session.model(id).unwrap());
    for (tensor, info) in model.tensors() {
        let range = &info.range;
        let pages = &pages[size(range.file.0.into())];
        let pages_of = range.start..range.end;
        let bytes_in_page = |page: u64| {
            let (start, end) = (page * PAGE, (page + 1) * PAGE);
            let bytes = end.min(pages_of.end) - start.max(pages_of.start);
            if pages[size(page)] { bytes } else { 0 }
        };
        let expected: u64 = (range.start / PAGE..range.end.div_ceil(PAGE))
            .map(bytes_in_page)
            .sum();
        let stats = now.stats(&[Piece::Tensor(tensor)]);
        assert_eq!(
            stats.locations.file.in_ram_bytes + stats.unused_cache.bytes(),
            expected,
            "{}",
            info.name
        );
        assert_eq!(stats.locations.file.unknown_bytes, 0, "{}", info.name);
    }
}

/// All pages are evicted. Then the engine computes one token with known experts.
#[test]
#[ignore = "needs root and the engine"]
fn root_disk_reads_of_a_pass_match_the_kernel() {
    const TOKEN: u32 = 5;
    let routed = model("disk");
    let file = [File::open(&routed.file).unwrap()];
    // Without repacking, all tensors stay in the file.
    let server = Server::start(&routed.file, &["--no-repack"], &[]).unwrap();
    let before = read_bytes(server.pid());
    let mut read = 0;
    let mut traces = trace(&server, vec![engine(&server)], || {
        read = request_after_eviction(&server, &file, &[TOKEN], 1);
    });
    // The engine may need a new part of its own code at any time, and some kernels count that read.
    // Usually this is zero.
    let other = read_bytes(server.pid()) - before - read;
    let trace = traces.remove(0);
    let lost = trace
        .all
        .iter()
        .find(|observation| matches!(observation, Observation::Lost { source, .. } if *source == Source::Disk));
    assert_eq!(lost, None);
    assert!(read > 0);
    let (reread_pages, other_bytes) = other_reads(&trace);
    let model_bytes = reported_read_bytes(&trace, ModelId(1));
    assert_eq!((model_bytes, reread_pages), (read, 0));
    assert!(!has_uncertain_reads(&trace));
    assert!(other_bytes <= other, "{other_bytes} of {other}");

    let session = session(&trace);
    assert_same_as_kernel(&session, &file);
    let id = session.models()[0];
    let pass = session.passes(id).next_back().unwrap().number;
    let after = session.at_pass(id, pass).unwrap();
    assert!(after.read_ahead_bytes().unwrap() >= PAGE);
    let mut used_bytes = 0;
    for layer in 0..routed.layers {
        // There is one expert set per layer.
        let set = SetId(layer);
        for expert in routed.experts(TOKEN, layer) {
            let stats = after.stats(&[Piece::Expert { set, expert }]);
            let bytes = stats.size_bytes;
            let from_disk = DiskActivity {
                read_bytes: bytes,
                used: Amount::Exactly(bytes),
                ..DiskActivity::default()
            };
            assert_eq!(stats.used, Usage::Yes(Amount::Exactly(bytes)));
            assert_eq!(stats.disk, Some(from_disk), "layer {layer}, {expert}");
            used_bytes += bytes;
        }
    }
    assert!(used_bytes > 0);
}

/// tensortop has to read the header of the model file when it attaches. If that also loaded the
/// tensors after it, they would be reported as in RAM.
#[test]
#[ignore = "needs root and the engine"]
fn root_attaching_only_loads_the_header_of_an_evicted_model() {
    // The header is read in pieces of this size.
    const PIECE_BYTES: u64 = 64 << 10;
    let routed = model("header");
    let file = File::open(&routed.file).unwrap();
    let on_disk = tt_model::open(&routed.file).unwrap();
    let starts = on_disk
        .table()
        .entries
        .iter()
        .map(|entry| entry.offset_bytes);
    let header_bytes = starts.min().unwrap();
    let server = Server::start(&routed.file, &["--no-repack"], &[]).unwrap();
    let _no_searches = delay_engine_searches().unwrap();
    evict(server.pid(), &file);
    engine(&server);
    let expected = header_bytes.next_multiple_of(PIECE_BYTES);
    assert_eq!(
        cached_bytes(&file),
        expected,
        "the header has {header_bytes} bytes"
    );
}

/// The files of a traced engine are checked once a second. That must not load any page into RAM.
#[test]
#[ignore = "needs root and the engine"]
fn root_evicted_pages_stay_evicted_while_the_engine_is_idle() {
    let routed = model("stays-evicted");
    let file = File::open(&routed.file).unwrap();
    let server = Server::start(&routed.file, &["--no-repack"], &[]).unwrap();
    trace(&server, vec![engine(&server)], || {
        evict(server.pid(), &file);
        thread::sleep(Duration::from_millis(2500));
        let loaded: Vec<usize> = (0..)
            .zip(in_ram(&file))
            .filter_map(|(page, in_ram)| in_ram.then_some(page))
            .collect();
        assert_eq!(loaded, [], "these pages were read again");
    });
}

/// The engine reads another file from its second page on in the middle of every pass, and nothing
/// from the model.
#[test]
#[ignore = "needs root and the engine"]
fn root_reads_from_other_files_are_reported_separately() {
    const BYTES: u64 = 24 * PAGE;
    let routed = model("elsewhere");
    let path = routed.file.with_file_name("another-file");
    let file = File::create(&path).unwrap();
    let server = start_with_library(&routed.file, &[], ("READ_FILE", path.to_str().unwrap()));
    let start = read_bytes(server.pid());
    let mut read = 0;
    let traces = trace(&server, vec![engine(&server)], || {
        // The file was empty during the passes before `work`.
        (&file).write_all(&vec![7; size(PAGE + BYTES)]).unwrap();
        file.sync_all().unwrap();
        // SAFETY: the file is open, and all other arguments are numbers.
        unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
        let before = read_bytes(server.pid());
        assert!(server.complete(&[4, 5, 6], 10).unwrap());
        read = read_bytes(server.pid()) - before;
    });
    let all = read_bytes(server.pid()) - start;
    let passes = traces[0].passes().len() as u64;
    assert!(passes >= 10);
    // Any other reads are parts of its own code that it needs for the first time. This can also
    // happen while it is idle.
    let expected = passes * BYTES..(passes + 1) * BYTES;
    assert!(expected.contains(&read), "{read}, expected {expected:?}");
    let (reread_pages, other_bytes) = other_reads(&traces[0]);
    let model_bytes = reported_read_bytes(&traces[0], ModelId(1));
    assert_eq!((model_bytes, reread_pages), (0, 0));
    assert!(
        (read..=all).contains(&other_bytes),
        "{other_bytes} of {all}"
    );
}

/// The engine has repacked the expert tensors into its own memory and no longer needs their pages
/// in the file.
#[test]
#[ignore = "needs root and the engine"]
fn root_repacked_tensors_are_in_ram_after_file_eviction() {
    let routed = model("copy");
    let file = [File::open(&routed.file).unwrap()];
    let server = Server::start(&routed.file, &[], &[]).unwrap();
    let mut read = 0;
    let mut traces = trace(&server, vec![engine(&server)], || {
        read = request_after_eviction(&server, &file, &[1, 2, 3], 20);
    });
    let trace = traces.remove(0);
    assert_eq!(reported_read_bytes(&trace, ModelId(1)), read);
    let session = session(&trace);
    assert_same_as_kernel(&session, &file);
    let id = session.models()[0];
    let model = session.model(id).unwrap();
    let sets = (0..).map(SetId).zip(model.expert_sets());
    let experts = sets
        .flat_map(|(set, info)| (0..info.experts).map(move |expert| Piece::Expert { set, expert }));
    let experts: Vec<Piece> = experts.collect();
    let stats = session.current(id).unwrap().stats(&experts);
    let copied = Residency {
        in_ram_bytes: stats.size_bytes,
        ..Residency::default()
    };
    assert_eq!(stats.locations.repacked, copied);
}

/// On tmpfs there are no page cache events for reads, but the resident pages are still known.
#[test]
#[ignore = "needs root and the engine"]
fn root_model_on_tmpfs_has_no_disk_reads() {
    let on_disk = model("memory");
    let dir = Path::new("/dev/shm").join(format!("tensortop-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let path = dir.join("model.gguf");
    fs::copy(&on_disk.file, &path).unwrap();
    let file = [File::open(&path).unwrap()];
    let server = Server::start(&path, &["--no-repack"], &[]).unwrap();
    let mut traces = trace(&server, vec![engine(&server)], || {
        assert!(server.complete(&[1, 2, 3], 20).unwrap());
    });
    let trace = traces.remove(0);
    let session = session(&trace);
    assert!(!in_ram(&file[0]).contains(&false));
    assert_same_as_kernel(&session, &file);
    let state = |source| session.sources().get(&source).cloned();
    assert_eq!(state(Source::Ram), Some(SourceState::Working));
    assert!(matches!(
        state(Source::Disk),
        Some(SourceState::Unavailable(_))
    ));
    // Read-ahead doesn't apply here.
    let model = session.models()[0];
    assert_eq!(session.current(model).unwrap().read_ahead_bytes(), Some(0));
    let is_disk_event = |observation: &&Observation| match observation {
        Observation::Lost { source, .. } => *source == Source::Disk,
        observation => matches!(observation, Observation::Disk(_)),
    };
    assert_eq!(trace.all.iter().find(is_disk_event), None);
    drop(server);
    fs::remove_dir_all(&dir).unwrap();
}
