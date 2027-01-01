//! Tests the page table program with this process as the target. The pages that it reads are chosen
//! by the test, and the page frame numbers come from other interfaces of the kernel.
//!
//! These tests need root: `./check --root`. After changing the eBPF program, run them in a virtual
//! machine first.

#![allow(clippy::unwrap_used, reason = "panicking is fine in tests")]
#![allow(unsafe_code, reason = "std has no API for memory mappings")]
#![cfg(target_arch = "x86_64")]

use std::{
    env,
    fs::{self, File},
    hint::black_box,
    io::Write,
    os::{fd::AsRawFd, unix::fs::FileExt},
    path::Path,
    process::{self, Command},
};

use tt_probe::{MappedPage, PageEntry, PageTables};

const PAGE: usize = 4096;
const HUGE_PAGE: usize = 512 * PAGE;

/// Memory of this process. It is never unmapped.
struct Memory {
    start: *mut libc::c_void,
    pages: usize,
}

impl Memory {
    fn map(file: Option<&File>, pages: usize) -> Memory {
        let (any_address, mode) = (std::ptr::null_mut(), libc::PROT_READ | libc::PROT_WRITE);
        let flags = match file {
            Some(_) => libc::MAP_PRIVATE,
            None => libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
        };
        let fd = file.map_or(-1, AsRawFd::as_raw_fd);
        // SAFETY: the kernel picks an unused address.
        let start = unsafe { libc::mmap(any_address, pages * PAGE, mode, flags, fd, 0) };
        assert_ne!(start, libc::MAP_FAILED);
        Memory { start, pages }
    }

    fn advise(&self, first: usize, pages: usize, advice: i32) {
        assert!(first + pages <= self.pages);
        // SAFETY: the range is in the mapping.
        let start = unsafe { self.start.byte_add(first * PAGE) };
        // SAFETY: none of the advice values that the tests use changes the contents.
        let result = unsafe { libc::madvise(start, pages * PAGE, advice) };
        assert_eq!(result, 0, "{}", std::io::Error::last_os_error());
    }

    /// Locks every page as soon as it is mapped. Otherwise the kernel can evict it or clear its
    /// accessed bit at any time to reclaim memory.
    /// KERNEL(7.0, 7.4): mm/vmscan.c `should_skip_vma`, mm/rmap.c `folio_referenced_one`
    fn lock(&self) {
        // SAFETY: the range is mapped, and its contents don't change.
        let result = unsafe { libc::mlock2(self.start, self.pages * PAGE, libc::MLOCK_ONFAULT) };
        assert_eq!(result, 0, "{}", std::io::Error::last_os_error());
    }

    /// Reads one byte of a page.
    fn read(&self, page: usize) {
        assert!(page < self.pages);
        // SAFETY: the page is in the mapping.
        let byte = unsafe { self.start.byte_add(page * PAGE) };
        // SAFETY: the mapping is readable, and every bit pattern is valid.
        black_box(unsafe { byte.cast::<u8>().read_volatile() });
    }

    /// Removes the pages from the TLB, so that the next access to each of them sets its accessed
    /// bit. The kernel flushes a range when its protection changes, and keeps the bits. But if one
    /// page of a folio has the bit, the others get it too, so the bits have to be cleared before.
    /// KERNEL(7.0, 7.4): mm/mprotect.c `mprotect_folio_pte_batch`
    fn flush_tlb(&self) {
        for mode in [libc::PROT_NONE, libc::PROT_READ] {
            self.protect(mode);
        }
    }

    fn protect(&self, mode: i32) {
        // SAFETY: no other thread uses the mapping, and the tests only read it if that is allowed.
        let result = unsafe { libc::mprotect(self.start, self.pages * PAGE, mode) };
        assert_eq!(result, 0);
    }

    fn address(&self, page: usize) -> u64 {
        (self.start.addr() + page * PAGE) as u64
    }

    fn addresses(&self) -> Vec<u64> {
        (0..self.pages).map(|page| self.address(page)).collect()
    }

    /// Returns the page frame numbers according to `pagemap`. 0 if a page isn't in RAM.
    fn frames(&self) -> Vec<u64> {
        let mut entries = vec![0; self.pages * 8];
        let file = File::open("/proc/self/pagemap").unwrap();
        let first = self.address(0) / PAGE as u64;
        file.read_exact_at(&mut entries, first * 8).unwrap();
        let frame = |entry: &[u8]| {
            let entry = u64::from_ne_bytes(entry.try_into().unwrap());
            // KERNEL(7.0, 7.4): fs/proc/task_mmu.c PM_PRESENT, PM_PFRAME_BITS
            if entry >> 63 == 1 {
                entry & ((1 << 55) - 1)
            } else {
                0
            }
        };
        entries.chunks(8).map(frame).collect()
    }
}

fn own_pid() -> i32 {
    i32::try_from(process::id()).unwrap()
}

/// Returns how all pages of the memory are mapped. All of them have to be in RAM.
fn mapped(tables: &PageTables, memory: &Memory) -> Vec<MappedPage> {
    let read = tables.read(own_pid(), &memory.addresses()).unwrap();
    let entries = read.unwrap().entries.into_iter();
    entries.map(|entry| entry.mapped().unwrap()).collect()
}

fn accessed(pages: &[MappedPage]) -> Vec<usize> {
    let pages = pages.iter().enumerate();
    pages
        .filter(|(_, page)| page.accessed)
        .map(|(index, _)| index)
        .collect()
}

/// Clears the accessed bits of these folios through the kernel's idle page tracking.
fn clear_accessed_bits(pages: &[MappedPage]) {
    let bitmap = File::options()
        .write(true)
        .open("/sys/kernel/mm/page_idle/bitmap")
        .unwrap_or_else(|error| panic!("idle page tracking is not available: {error}"));
    let mut folios: Vec<u64> = pages.iter().map(|page| page.folio).collect();
    folios.dedup();
    for folio in folios {
        let word = 1_u64 << (folio % 64);
        // The last word of the bitmap can be incomplete. The kernel handles its bits, but returns 0.
        // KERNEL(7.0, 7.4): mm/page_idle.c page_idle_bitmap_write
        let written = bitmap.write_at(&word.to_ne_bytes(), folio / 64 * 8);
        assert!(matches!(written.unwrap(), 0 | 8));
    }
}

/// Pages that were just read wait in a batch of this CPU before they are added to an LRU list, and
/// idle page tracking skips them until then. This adds them.
/// KERNEL(7.0, 7.4): mm/madvise.c `madvise_cold`
fn add_new_pages_to_lru_list() {
    let other = Memory::map(None, 1);
    other.advise(0, 1, libc::MADV_COLD);
}

/// Keeps this thread on one CPU, because the batches of new pages are per CPU.
fn stay_on_this_cpu() {
    // SAFETY: `cpu_set_t` is an array of integers.
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    // SAFETY: has no arguments.
    let cpu = unsafe { libc::sched_getcpu() };
    // SAFETY: the number of the CPU is below the size of the set.
    unsafe { libc::CPU_SET(usize::try_from(cpu).unwrap(), &mut set) };
    // SAFETY: the pointer is valid during the call.
    let result = unsafe { libc::sched_setaffinity(0, size_of_val(&set), &raw const set) };
    assert_eq!(result, 0);
}

fn file_with_pages(name: &str, pages: usize) -> File {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let mut file = File::create(&path).unwrap();
    file.write_all(&vec![7; pages * PAGE]).unwrap();
    // Only pages that were written to disk can be evicted.
    file.sync_all().unwrap();
    // SAFETY: the file is open, and all other arguments are numbers.
    let result = unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
    assert_eq!(result, 0);
    let file = File::open(&path).unwrap();
    fs::remove_file(&path).unwrap();
    file
}

#[test]
#[ignore = "needs root"]
fn root_accessed_bits_show_which_pages_were_read() {
    const PAGES: usize = 1500;
    stay_on_this_cpu();
    let tables = PageTables::load().unwrap();
    let memory = Memory::map(Some(&file_with_pages("accessed", PAGES)), PAGES);
    memory.lock();
    // With this advice, the kernel reads single pages from disk, so each folio has one page.
    memory.advise(0, PAGES, libc::MADV_RANDOM);
    let read = tables.read(own_pid(), &memory.addresses()).unwrap();
    let expected = vec![PageEntry::Empty; PAGES];
    assert_eq!(read.unwrap().entries, expected, "nothing was read yet");

    (0..PAGES).for_each(|page| memory.read(page));
    let pages = mapped(&tables, &memory);
    let frames: Vec<u64> = pages.iter().map(|page| page.frame).collect();
    assert_eq!(frames, memory.frames());
    for page in &pages {
        let expected = MappedPage {
            entry_pages: 1,
            frame: page.frame,
            folio: page.frame,
            folio_pages: 1,
            accessed: true,
        };
        assert_eq!(*page, expected);
    }

    add_new_pages_to_lru_list();
    clear_accessed_bits(&pages);
    memory.flush_tlb();
    assert_eq!(accessed(&mapped(&tables, &memory)), []);
    // The first and the last page of a request, and single pages in between.
    let read = [0, 1, 7, 511, 512, 700, 1022, 1023, 1024, PAGES - 1];
    read.iter().for_each(|page| memory.read(*page));
    let pages = mapped(&tables, &memory);
    assert_eq!(accessed(&pages), read);
    assert_eq!(frames, memory.frames());
}

/// The kernel caches a file in folios of up to 2 MiB, but it maps them page by page if the file is
/// smaller than that.
#[test]
#[ignore = "needs root"]
fn root_first_page_and_size_of_a_folio_are_found() {
    const PAGES: usize = 500;
    // KERNEL(7.0, 7.4): include/uapi/linux/kernel-page-flags.h KPF_COMPOUND_TAIL
    const TAIL: u64 = 1 << 16;
    stay_on_this_cpu();
    let tables = PageTables::load().unwrap();
    let memory = Memory::map(Some(&file_with_pages("folios", PAGES)), PAGES);
    memory.lock();
    memory.advise(0, PAGES, libc::MADV_POPULATE_READ);
    let flags = File::open("/proc/kpageflags").unwrap();
    let is_tail = |frame: u64| {
        let mut entry = [0; 8];
        flags.read_exact_at(&mut entry, frame * 8).unwrap();
        u64::from_ne_bytes(entry) & TAIL != 0
    };
    let pages = mapped(&tables, &memory);
    for (page, frame) in pages.iter().zip(memory.frames()) {
        let first = (0..=frame).rev().find(|frame| !is_tail(*frame)).unwrap();
        let next = (first + 1..).find(|frame| !is_tail(*frame)).unwrap();
        assert_eq!((page.entry_pages, page.frame), (1, frame));
        assert_eq!((page.folio, page.folio_pages), (first, next - first));
    }
    // All pages of a folio lose their accessed bits together.
    add_new_pages_to_lru_list();
    clear_accessed_bits(&pages);
    assert_eq!(accessed(&mapped(&tables, &memory)), []);
}

#[test]
#[ignore = "needs root"]
fn root_huge_page_has_one_entry_for_all_of_its_pages() {
    const HUGE_PAGES: usize = HUGE_PAGE / PAGE;
    stay_on_this_cpu();
    let tables = PageTables::load().unwrap();
    let memory = Memory::map(None, 3 * HUGE_PAGES);
    let start = memory.start.addr();
    let first = (start.next_multiple_of(HUGE_PAGE) - start) / PAGE;
    memory.advise(0, 3 * HUGE_PAGES, libc::MADV_NOHUGEPAGE);
    memory.advise(0, 3 * HUGE_PAGES, libc::MADV_POPULATE_WRITE);
    // Only allow it for this range, or `khugepaged` would also collapse the pages around it.
    memory.advise(first, HUGE_PAGES, libc::MADV_HUGEPAGE);
    memory.advise(first, HUGE_PAGES, libc::MADV_COLLAPSE);

    let huge = first..first + HUGE_PAGES;
    let frames = memory.frames();
    let pages = mapped(&tables, &memory);
    for (index, page) in pages.iter().enumerate() {
        let (entry_pages, folio) = match huge.contains(&index) {
            true => (HUGE_PAGES as u64, frames[first]),
            false => (1, frames[index]),
        };
        assert_eq!(page.entry_pages, entry_pages, "page {index}");
        assert_eq!((page.frame, page.folio), (frames[index], folio));
        assert_eq!(page.folio_pages, entry_pages);
    }
    add_new_pages_to_lru_list();
    clear_accessed_bits(&pages);
    memory.flush_tlb();
    assert_eq!(accessed(&mapped(&tables, &memory)), []);
    memory.read(first + 100);
    let expected: Vec<usize> = huge.collect();
    assert_eq!(accessed(&mapped(&tables, &memory)), expected);
}

/// The kernel flushes the TLB when it removes an entry, but not when it creates one.
#[test]
#[ignore = "needs root"]
fn root_removed_entry_increases_the_number_of_flushes() {
    let tables = PageTables::load().unwrap();
    let memory = Memory::map(Some(&file_with_pages("flushes", 2)), 2);
    let addresses = memory.addresses();
    let read = || tables.read(own_pid(), &addresses).unwrap().unwrap();
    let is_mapped = |entry: &PageEntry| entry.mapped().is_some();

    let first = read();
    assert_eq!(first.entries, [PageEntry::Empty; 2]);
    (0..2).for_each(|page| memory.read(page));
    let mapped = read();
    assert!(mapped.entries.iter().all(is_mapped));
    assert_eq!(mapped.flushes_after, first.flushes_before);

    memory.advise(1, 1, libc::MADV_DONTNEED);
    let removed = read();
    assert_eq!(removed.entries, [mapped.entries[0], PageEntry::Empty]);
    assert!(removed.flushes_after > mapped.flushes_before);

    // Without any access rights, the entry stays there, but the CPU can't use it.
    memory.protect(libc::PROT_NONE);
    assert_eq!(read().entries, [PageEntry::Suspended, PageEntry::Empty]);
    memory.protect(libc::PROT_READ);
    assert_eq!(read().entries, removed.entries);
}

#[test]
#[ignore = "needs root"]
fn root_exited_process_has_no_page_table() {
    let tables = PageTables::load().unwrap();
    let mut child = Command::new("true").spawn().unwrap();
    let pid = i32::try_from(child.id()).unwrap();
    // The file is empty once the process has exited, even before its parent has waited for it.
    let mappings = format!("/proc/{pid}/maps");
    while !fs::read(&mappings).unwrap().is_empty() {
        std::thread::yield_now();
    }
    assert_eq!(tables.read(pid, &[0x1000]).unwrap(), None, "zombie");
    child.wait().unwrap();
    assert_eq!(tables.read(pid, &[0x1000]).unwrap(), None, "no process");
}

/// In a container, this process has a different PID than outside of it.
#[test]
#[ignore = "needs root"]
fn root_pid_is_looked_up_in_our_namespace() {
    let output = Command::new("unshare")
        .args(["--pid", "--fork", "--mount-proc"])
        .arg(env::current_exe().unwrap())
        .args(["--ignored", "--exact"])
        .arg("root_accessed_bits_show_which_pages_were_read")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    // Without this function, the PID is looked up outside of the container.
    let symbols = fs::read_to_string("/proc/kallsyms").unwrap();
    let is_supported = symbols.contains(" bpf_task_from_vpid\n");
    assert_eq!(stdout.contains("1 passed"), is_supported, "{stdout}");
}
