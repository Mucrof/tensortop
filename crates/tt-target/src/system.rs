//! Wrappers for system calls that the standard library doesn't provide.

#![allow(unsafe_code, reason = "each call says why it is sound")]

use std::{
    ffi::CString,
    fs::File,
    io::{self, Read, Write},
    os::{
        fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, RawFd},
        unix::{ffi::OsStrExt, fs::OpenOptionsExt},
    },
    path::{Path, PathBuf},
    time::Duration,
};

use crate::memory::Address;

fn clock_ns(clock: libc::clockid_t) -> u64 {
    let mut time = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `time` is valid for writes.
    unsafe { libc::clock_gettime(clock, &raw mut time) };
    time.tv_sec.unsigned_abs() * 1_000_000_000 + time.tv_nsec.unsigned_abs()
}

/// `CLOCK_MONOTONIC`, the clock that the eBPF programs use as well.
pub fn now_ns() -> u64 {
    clock_ns(libc::CLOCK_MONOTONIC)
}

/// `CLOCK_BOOTTIME`, the clock that the kernel uses for the start times of processes.
pub fn boot_ns() -> u64 {
    clock_ns(libc::CLOCK_BOOTTIME)
}

/// CPU time that the calling thread has used.
pub fn cpu_time() -> Duration {
    Duration::from_nanos(clock_ns(libc::CLOCK_THREAD_CPUTIME_ID))
}

/// Returns the ID of the most recently created process or thread on this machine.
/// KERNEL(7.0, 7.4): fs/proc/loadavg.c loadavg_proc_show
pub fn latest_process() -> Option<u32> {
    let line = std::fs::read_to_string("/proc/loadavg").ok()?;
    line.split_whitespace().last()?.parse().ok()
}

/// Current UTC time in ISO 8601 format.
pub fn date() -> Option<String> {
    let mut now = 0;
    // SAFETY: `now` is valid for writes.
    unsafe { libc::time(&raw mut now) };
    // SAFETY: all fields are integers or a pointer, so zero is a valid value.
    let mut date: libc::tm = unsafe { std::mem::zeroed() };
    // SAFETY: both pointers are valid.
    let result = unsafe { libc::gmtime_r(&raw const now, &raw mut date) };
    let (year, month, day) = (date.tm_year + 1900, date.tm_mon + 1, date.tm_mday);
    let (hour, minute, second) = (date.tm_hour, date.tm_min, date.tm_sec);
    let text = format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z");
    (!result.is_null()).then_some(text)
}

/// Size of a memory page.
pub fn page_bytes() -> Option<u64> {
    // SAFETY: the call takes an integer and returns one.
    let bytes = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    u64::try_from(bytes).ok()
}

/// Size of a huge page, which one entry in the second level of the page tables maps. `None` if the
/// kernel was built without transparent huge pages.
/// KERNEL(7.0, 7.4): mm/huge_memory.c hpage_pmd_size_show
pub fn huge_page_bytes() -> Option<u64> {
    let size = std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size");
    size.ok()?.trim_end().parse().ok()
}

/// Number of pages that the kernel maps if a process accesses a page of a file that it hasn't mapped
/// yet: this page and the cached ones around it.
/// KERNEL(7.0, 7.4): mm/memory.c fault_around_pages, fault_around_bytes_get
pub fn prefaulted_pages(page_bytes: u64) -> u64 {
    // debugfs contains the current setting, but it isn't mounted on every system.
    let bytes = std::fs::read_to_string("/sys/kernel/debug/fault_around_bytes");
    let bytes = bytes.ok().and_then(|bytes| bytes.trim_end().parse().ok());
    bytes.unwrap_or(65536) / page_bytes
}

/// Clock ticks per second. `/proc/PID/stat` contains times in this unit.
fn ticks_per_second() -> Option<u64> {
    // SAFETY: the call takes an integer and returns one.
    let ticks = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
    u64::try_from(ticks).ok().filter(|t| *t > 0)
}

/// Converts clock ticks to a duration.
pub fn ticks_to_duration(ticks: u64) -> Duration {
    let in_a_second = ticks_per_second().unwrap_or(100);
    Duration::from_nanos(ticks.saturating_mul(1_000_000_000 / in_a_second))
}

/// Gives the calling thread real-time priority, or returns it to normal scheduling. An engine keeps
/// all CPUs busy, and a thread with normal priority then wakes up to 3 ms late.
pub fn set_realtime(first: bool) -> io::Result<()> {
    let (policy, sched_priority) = if first {
        (libc::SCHED_FIFO, 1)
    } else {
        (libc::SCHED_OTHER, 0)
    };
    let parameter = libc::sched_param { sched_priority };
    // SAFETY: 0 is the calling thread, and `parameter` is valid.
    checked(unsafe { libc::sched_setscheduler(0, policy, &raw const parameter) }).map(drop)
}

fn checked(result: i32) -> io::Result<RawFd> {
    if result < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(result)
    }
}

fn owned(result: i32) -> io::Result<File> {
    let fd = checked(result)?;
    // SAFETY: the kernel has just created this descriptor, and nothing else owns it.
    Ok(unsafe { File::from_raw_fd(fd) })
}

/// Returns a pidfd, which becomes readable when the process exits.
pub fn open_pidfd(pid: i32) -> io::Result<File> {
    // SAFETY: the call only takes integers.
    let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0) };
    owned(i32::try_from(fd).unwrap_or(-1))
}

/// Sends a signal to the process of this pidfd. Fails if it has exited.
pub fn send_signal(pidfd: &File, signal: i32) -> io::Result<()> {
    let information = std::ptr::null::<libc::siginfo_t>();
    let (call, fd) = (libc::SYS_pidfd_send_signal, pidfd.as_raw_fd());
    // SAFETY: without the optional information, the call only takes integers.
    let result = unsafe { libc::syscall(call, fd, signal, information, 0) };
    checked(i32::try_from(result).unwrap_or(-1)).map(drop)
}

/// Makes this process a child subreaper: if a descendant loses its parent, this process becomes its
/// parent, and not the init process.
/// KERNEL(7.0, 7.4): kernel/exit.c find_new_reaper
pub fn set_subreaper() -> io::Result<()> {
    // SAFETY: the call only takes integers.
    checked(unsafe { libc::prctl(libc::PR_SET_CHILD_SUBREAPER, 1) }).map(drop)
}

/// Whether this process is a child subreaper.
pub fn is_subreaper() -> bool {
    let mut value: libc::c_int = 0;
    // SAFETY: the kernel writes a single `int` to the address.
    let result = unsafe { libc::prctl(libc::PR_GET_CHILD_SUBREAPER, &raw mut value) };
    result == 0 && value != 0
}

/// Checks with `mincore` which pages of our own memory are resident, starting at `at`. There is one
/// byte per page, and its lowest bit is set if the page is in RAM and its data has been read. For a
/// file mapping, this only works if we may write to the file. Otherwise the kernel reports all
/// pages as resident.
/// KERNEL(7.0, 7.4): mm/mincore.c can_do_mincore
pub fn in_ram(at: Address, pages: &mut [u8], page_bytes: u64) -> io::Result<()> {
    let number = |n: u64| usize::try_from(n).map_err(|_| io::ErrorKind::InvalidInput);
    let bytes = pages.len().saturating_mul(number(page_bytes)?);
    let start = std::ptr::without_provenance_mut(number(at.0)?);
    // SAFETY: the kernel checks the addresses, and `pages` has one byte for each page.
    checked(unsafe { libc::mincore(start, bytes, pages.as_mut_ptr()) }).map(drop)
}

/// Makes file permissions apply to the calling thread, which is root and ignores them otherwise.
#[cfg(test)]
pub fn respect_file_permissions() -> io::Result<()> {
    // _LINUX_CAPABILITY_VERSION_3, and 0 for the calling thread.
    let header = [0x2008_0522_u32, 0];
    // The effective, permitted and inheritable set of the first 32 capabilities, then of the others.
    let mut sets = [0_u32; 6];
    let pointers = (header.as_ptr(), sets.as_mut_ptr());
    // SAFETY: both arrays have the size that belongs to this version.
    let result = unsafe { libc::syscall(libc::SYS_capget, pointers.0, pointers.1) };
    checked(i32::try_from(result).unwrap_or(-1))?;
    // CAP_DAC_OVERRIDE and CAP_DAC_READ_SEARCH
    sets[0] &= !(1 << 1 | 1 << 2);
    // SAFETY: as above. This only affects the calling thread.
    let result = unsafe { libc::syscall(libc::SYS_capset, header.as_ptr(), sets.as_ptr()) };
    checked(i32::try_from(result).unwrap_or(-1)).map(drop)
}

/// Zeroed memory of the test process in which no page is resident yet. A `Vec` can't guarantee
/// that, whatever its size: `malloc` may reuse memory that another test has freed.
#[cfg(test)]
pub struct FreshMemory {
    start: std::ptr::NonNull<u8>,
    bytes: usize,
}

#[cfg(test)]
impl FreshMemory {
    pub fn new(bytes: usize) -> FreshMemory {
        let (any_address, mode) = (std::ptr::null_mut(), libc::PROT_READ | libc::PROT_WRITE);
        let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;
        // SAFETY: the kernel selects an unused address range.
        let start = unsafe { libc::mmap(any_address, bytes, mode, flags, -1, 0) };
        assert_ne!(start, libc::MAP_FAILED, "{}", io::Error::last_os_error());
        // Otherwise a single write could make a whole huge page resident. This fails if the kernel
        // has no huge pages.
        // SAFETY: the range was mapped above, and the call doesn't change its content.
        unsafe { libc::madvise(start, bytes, libc::MADV_NOHUGEPAGE) };
        let start = std::ptr::NonNull::new(start.cast()).unwrap();
        FreshMemory { start, bytes }
    }
}

#[cfg(test)]
impl std::ops::Deref for FreshMemory {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        // SAFETY: the kernel has zeroed the memory, and it stays mapped as long as `self` exists.
        unsafe { std::slice::from_raw_parts(self.start.as_ptr(), self.bytes) }
    }
}

#[cfg(test)]
impl std::ops::DerefMut for FreshMemory {
    fn deref_mut(&mut self) -> &mut [u8] {
        // SAFETY: as above, and nothing else has a reference to the memory.
        unsafe { std::slice::from_raw_parts_mut(self.start.as_ptr(), self.bytes) }
    }
}

#[cfg(test)]
impl Drop for FreshMemory {
    fn drop(&mut self) {
        // SAFETY: address and length come from `mmap`, and all references borrow from `self`.
        unsafe { libc::munmap(self.start.as_ptr().cast(), self.bytes) };
    }
}

/// Makes pages of the test process read-only. The memory must not be written to afterwards.
#[cfg(test)]
pub fn make_read_only(at: Address, bytes: usize) -> io::Result<()> {
    let at = usize::try_from(at.0).map_err(|_| io::ErrorKind::InvalidInput)?;
    let start = std::ptr::without_provenance_mut(at);
    // SAFETY: changing the protection doesn't touch the content. A later write crashes the test.
    checked(unsafe { libc::mprotect(start, bytes, libc::PROT_READ) }).map(drop)
}

/// Maps the page at this offset of a file as code of the test process, which never executes it.
/// Replaces the mapping at `at`, which must have been created by this function.
#[cfg(test)]
pub fn map_code(file: &File, offset: i64, at: Option<Address>) -> io::Result<Address> {
    let start =
        usize::try_from(at.map_or(0, |at| at.0)).map_err(|_| io::ErrorKind::InvalidInput)?;
    let flags = libc::MAP_PRIVATE | if at.is_some() { libc::MAP_FIXED } else { 0 };
    let protection = libc::PROT_READ | libc::PROT_EXEC;
    let (start, fd) = (std::ptr::without_provenance_mut(start), file.as_raw_fd());
    // SAFETY: this only replaces a mapping of this function, which has no references.
    let mapped = unsafe { libc::mmap(start, 4096, protection, flags, fd, offset) };
    match mapped == libc::MAP_FAILED {
        true => Err(io::Error::last_os_error()),
        false => Ok(Address(mapped.addr() as u64)),
    }
}

/// Maps anonymous memory at this address, which must be unused.
#[cfg(fuzzing)]
pub fn map_anonymous(at: Address, bytes: usize) -> io::Result<()> {
    let at = usize::try_from(at.0).map_err(|_| io::ErrorKind::InvalidInput)?;
    let start = std::ptr::without_provenance_mut(at);
    let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE;
    let mode = libc::PROT_READ | libc::PROT_WRITE;
    // SAFETY: with these flags, the call fails if it would replace another mapping.
    let mapped = unsafe { libc::mmap(start, bytes, mode, flags, -1, 0) };
    match mapped == libc::MAP_FAILED {
        true => Err(io::Error::last_os_error()),
        false => Ok(()),
    }
}

/// Waits for an RCU grace period. When it returns, all eBPF programs that were running have
/// finished, and pages whose eviction event had already been raised are gone from the page cache.
/// KERNEL(7.0, 7.4): kernel/sched/membarrier.c MEMBARRIER_CMD_GLOBAL calls synchronize_rcu
pub fn grace_period() -> io::Result<()> {
    // SAFETY: the call only takes integers.
    let result = unsafe { libc::syscall(libc::SYS_membarrier, libc::MEMBARRIER_CMD_GLOBAL, 0, 0) };
    checked(i32::try_from(result).unwrap_or(-1)).map(drop)
}

/// Opens a regular file and nothing else: opening a FIFO could block forever, and opening a device
/// can have side effects. The path is only resolved once, because its owner can change what it
/// leads to at any time.
pub fn open_file(path: &Path) -> io::Result<File> {
    reopen(&open_path(path)?)
}

/// Like [`open_file`], but treats `root` as the root directory while it resolves the path, so
/// neither a symlink nor `..` can lead out of it.
pub fn open_in_root(root: &Path, path: &Path) -> io::Result<File> {
    let root = open_path(root)?;
    let found = match open_path_in_root(&root, path) {
        // Old kernels don't have openat2, and a sandbox may block it.
        Err(error) if matches!(error.raw_os_error(), Some(libc::ENOSYS | libc::EPERM)) => {
            open_path(&fd_path(&root).join(path))
        }
        found => found,
    };
    reopen(&found?)
}

/// Resolves a path without opening the file (`O_PATH`). This also works if the file can't be opened.
/// The kernel refuses that even to root if another user has mounted the file system with FUSE, as
/// the runtime of an AppImage does.
/// KERNEL(7.0, 7.4): fs/fuse/dir.c fuse_allow_current_process
pub fn open_path(path: &Path) -> io::Result<File> {
    let mut options = File::options();
    options.read(true).custom_flags(libc::O_PATH).open(path)
}

fn open_path_in_root(root: &File, path: &Path) -> io::Result<File> {
    const MAX_TRIES: u32 = 1000;
    let path = CString::new(path.as_os_str().as_bytes())?;
    // SAFETY: all fields are integers, so zero is a valid value.
    let mut how: libc::open_how = unsafe { std::mem::zeroed() };
    how.flags = u64::from((libc::O_PATH | libc::O_CLOEXEC).unsigned_abs());
    how.resolve = libc::RESOLVE_IN_ROOT;
    let (root, path, how) = (root.as_raw_fd(), path.as_ptr(), &raw const how);
    let open_once = || {
        let call = libc::SYS_openat2;
        // SAFETY: the path is NUL-terminated, the size is that of `how`, and both outlive the call.
        let fd = unsafe { libc::syscall(call, root, path, how, size_of::<libc::open_how>()) };
        owned(i32::try_from(fd).unwrap_or(-1))
    };
    // If there was any rename or mount while the kernel resolved a `..`, it can't be sure that the
    // path is still inside the root, and returns EAGAIN.
    // KERNEL(7.0, 7.4): fs/namei.c handle_dots
    let is_final = |found: &io::Result<File>| {
        let code = found.as_ref().err().and_then(io::Error::raw_os_error);
        code != Some(libc::EAGAIN)
    };
    let mut tries = (0..MAX_TRIES).map(|_| open_once());
    tries
        .find(is_final)
        .unwrap_or_else(|| Err(io::ErrorKind::WouldBlock.into()))
}

/// Opens a file returned by [`open_path`] if it's a regular file. Reading it only loads the
/// requested pages into the page cache.
pub fn reopen(found: &File) -> io::Result<File> {
    if !found.metadata()?.is_file() {
        return Err(io::Error::other("not a regular file"));
    }
    // If another process holds a lease on the file, open() without O_NONBLOCK blocks for up to
    // 45 seconds. KERNEL(7.0, 7.4): fs/locks.c __break_lease
    let mut options = File::options();
    let options = options.read(true).custom_flags(libc::O_NONBLOCK);
    let file = options.open(fd_path(found))?;
    // This turns off read-ahead. With it, reading the header of a model would also load up to
    // several MiB of the tensors that follow, and we would report them as in RAM.
    // KERNEL(7.0, 7.4): mm/readahead.c page_cache_sync_ra
    // SAFETY: the file is open, and all other arguments are numbers.
    unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM) };
    Ok(file)
}

/// Path in `/proc/self/fd` that always leads to this open file, even if there is another file at
/// its original path by now.
pub fn fd_path(file: &File) -> PathBuf {
    PathBuf::from(format!("/proc/self/fd/{}", file.as_raw_fd()))
}

/// Whether the file is on a file system that only exists in RAM, such as tmpfs. Returns false if
/// that can't be determined.
pub fn is_in_memory(file: &File) -> bool {
    // KERNEL(7.0, 7.4): include/uapi/linux/magic.h TMPFS_MAGIC, RAMFS_MAGIC, HUGETLBFS_MAGIC
    let types = [0x0102_1994, 0x8584_58f6, 0x9584_58f6];
    // SAFETY: all fields are integers, so zero is a valid value.
    let mut info: libc::statfs = unsafe { std::mem::zeroed() };
    // SAFETY: the descriptor is open, and `info` is valid for writes.
    let result = checked(unsafe { libc::fstatfs(file.as_raw_fd(), &raw mut info) });
    result.is_ok() && types.contains(&info.f_type)
}

/// A mapping of the first bytes of a file. We never access it, and only need it to query the kernel
/// about the file, for example with `mincore`.
pub struct FileMapping {
    start: std::ptr::NonNull<libc::c_void>,
    bytes: usize,
}

// SAFETY: this only contains the address of a mapping, and any thread may unmap it.
unsafe impl Send for FileMapping {}

impl FileMapping {
    pub fn new(file: &File, bytes: usize) -> io::Result<FileMapping> {
        FileMapping::with_access(file, bytes, libc::PROT_NONE)
    }

    fn with_access(file: &File, bytes: usize, access: libc::c_int) -> io::Result<FileMapping> {
        let (any_address, fd) = (std::ptr::null_mut(), file.as_raw_fd());
        // SAFETY: the kernel chooses an unused address, so this doesn't change existing memory.
        let address = unsafe { libc::mmap(any_address, bytes, access, libc::MAP_SHARED, fd, 0) };
        if address == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let start = std::ptr::NonNull::new(address).ok_or(io::ErrorKind::OutOfMemory)?;
        // If huge pages are enabled for all programs, the kernel merges the pages of mapped files in
        // the background, and reads missing ones from disk for that, even if a mapping is never
        // accessed. This advice excludes ours. It only fails if the kernel has no huge pages.
        // KERNEL(7.0, 7.4): mm/khugepaged.c collapse_file, mm/huge_memory.c file_thp_enabled
        // SAFETY: the kernel has just created this mapping, and the advice doesn't modify data.
        unsafe { libc::madvise(address, bytes, libc::MADV_NOHUGEPAGE) };
        Ok(FileMapping { start, bytes })
    }

    pub fn address(&self) -> Address {
        Address(self.start.addr().get().try_into().unwrap_or(0))
    }
}

impl Drop for FileMapping {
    fn drop(&mut self) {
        // SAFETY: address and length come from `mmap`, and there are no references to the memory.
        unsafe { libc::munmap(self.start.as_ptr(), self.bytes) };
    }
}

/// Loads a page of a file into the page cache through a mapping, as an engine does. A `read` doesn't
/// use the page cache on every file system. `offset` is the start of the page.
pub fn load_mapped_page(file: &File, offset: usize) -> io::Result<()> {
    let mapping = FileMapping::with_access(file, offset.saturating_add(1), libc::PROT_READ)?;
    let page = mapping.start.as_ptr().wrapping_byte_add(offset);
    // If the disk fails, this returns an error, while an access would end the program.
    // KERNEL(7.0, 7.4): mm/madvise.c madvise_populate
    // SAFETY: the mapping contains this page, and loading it doesn't modify any data.
    checked(unsafe { libc::madvise(page, 1, libc::MADV_POPULATE_READ) }).map(drop)
}

/// Wakes a thread that is blocked in [`wait`].
pub struct EventFd(File);

impl EventFd {
    pub fn new() -> io::Result<EventFd> {
        // SAFETY: the call only takes integers.
        owned(unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) }).map(EventFd)
    }

    pub fn signal(&self) {
        // This only fails if the counter would overflow.
        let _ = (&self.0).write_all(&1_u64.to_ne_bytes());
    }

    pub fn clear(&self) {
        let _ = (&self.0).read(&mut [0; 8]);
    }
}

impl AsFd for EventFd {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.0.as_fd()
    }
}

/// Waits until at least one of the files is ready to read, or until the timeout. Returns which ones
/// are ready.
pub fn wait<const N: usize>(
    files: [BorrowedFd<'_>; N],
    longest: Option<Duration>,
) -> io::Result<[bool; N]> {
    let one = |file: BorrowedFd<'_>| libc::pollfd {
        fd: file.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    let mut poll_fds = files.map(one);
    let count = libc::nfds_t::try_from(N).unwrap_or(0);
    let milliseconds =
        |t: Duration| i32::try_from(t.as_micros().div_ceil(1000)).unwrap_or(i32::MAX);
    let milliseconds = longest.map_or(-1, milliseconds);
    // SAFETY: `poll_fds` has `count` entries.
    match checked(unsafe { libc::poll(poll_fds.as_mut_ptr(), count, milliseconds) }) {
        Err(error) if error.kind() != io::ErrorKind::Interrupted => Err(error),
        _ => Ok(poll_fds.map(|f| f.revents != 0)),
    }
}

/// Reads several pieces of another process's memory into one buffer. A piece is a start address and
/// a length in bytes. Fails unless all of them can be read completely.
pub fn read_memory(pid: i32, pieces: &[(u64, usize)], buffer: &mut [u8]) -> io::Result<()> {
    // KERNEL(7.0, 7.4): include/uapi/linux/uio.h UIO_MAXIOV
    const MAX_PIECES: usize = 1024;
    let mut rest = buffer;
    for group in pieces.chunks(MAX_PIECES) {
        let wanted: usize = group.iter().map(|p| p.1).sum();
        let (chunk, rest_after) = rest
            .split_at_mut_checked(wanted)
            .ok_or(io::ErrorKind::InvalidInput)?;
        rest = rest_after;
        if read_from(pid, group, chunk)? != wanted {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
    }
    Ok(())
}

/// Reads another process's memory up to the first page that isn't mapped, and returns the number of
/// bytes. Fails if the first page isn't mapped.
/// KERNEL(7.0, 7.4): mm/process_vm_access.c process_vm_rw_core
pub fn read_up_to(pid: i32, address: u64, buffer: &mut [u8]) -> io::Result<usize> {
    read_from(pid, &[(address, buffer.len())], buffer)
}

/// A single `process_vm_readv` call. The pieces must add up to the length of `buffer`.
fn read_from(pid: i32, pieces: &[(u64, usize)], buffer: &mut [u8]) -> io::Result<usize> {
    let local = libc::iovec {
        iov_base: buffer.as_mut_ptr().cast(),
        iov_len: buffer.len(),
    };
    let is_valid = |(address, bytes): &(u64, usize)| {
        let address = usize::try_from(*address).map_err(|_| io::ErrorKind::InvalidInput)?;
        let iov_base = std::ptr::without_provenance_mut(address);
        Ok(libc::iovec {
            iov_base,
            iov_len: *bytes,
        })
    };
    let remote: Vec<libc::iovec> = pieces.iter().map(is_valid).collect::<io::Result<_>>()?;
    let count = libc::c_ulong::try_from(remote.len()).map_err(|_| io::ErrorKind::InvalidInput)?;
    // SAFETY: `local` covers `buffer`, which we have exclusive access to. The kernel checks the
    // addresses in the other process.
    let read_bytes =
        unsafe { libc::process_vm_readv(pid, &raw const local, 1, remote.as_ptr(), count, 0) };
    usize::try_from(read_bytes).map_err(|_| io::Error::last_os_error())
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        os::unix::fs::symlink,
        process::Command,
        sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
            mpsc,
        },
        thread,
    };

    use super::*;

    /// Creates a directory with a regular file in it.
    fn directory(name: &str) -> (PathBuf, PathBuf) {
        let name = format!("tensortop-system-{}-{name}", std::process::id());
        let dir = std::env::temp_dir().join(name);
        fs::create_dir(&dir).unwrap();
        let file = dir.join("file");
        fs::write(&file, "GGUF").unwrap();
        (dir, file)
    }

    /// Tries to open a file this many times and returns how often that worked. Panics if it blocks.
    fn count_opened(path: PathBuf, times: usize) -> usize {
        let (done, count) = mpsc::channel();
        thread::spawn(move || {
            let could = (0..times).filter(|_| open_file(&path).is_ok()).count();
            done.send(could).unwrap();
        });
        let count = count.recv_timeout(Duration::from_secs(20));
        count.expect("open_file blocked")
    }

    /// Otherwise the kernel can read evicted pages of a model only because we have mapped it.
    #[test]
    fn mapped_file_is_excluded_from_huge_pages() {
        let (dir, path) = directory("mapped");
        let mapping = FileMapping::new(&File::open(path).unwrap(), 4).unwrap();
        fs::remove_dir_all(dir).unwrap();
        let mappings = fs::read_to_string("/proc/self/smaps").unwrap();
        let first_line = format!("{:x}-", mapping.address().0);
        let mut lines = mappings.lines();
        lines.find(|line| line.starts_with(&first_line)).unwrap();
        let flags = lines.find_map(|line| line.strip_prefix("VmFlags:"));
        // KERNEL(7.0, 7.4): fs/proc/task_mmu.c show_smap_vma_flags
        assert!(flags.unwrap().split(' ').any(|flag| flag == "nh"));
    }

    /// The owner of a path can replace the file with a FIFO at any time.
    #[test]
    fn open_file_never_blocks_on_a_fifo() {
        const TIMES: usize = 50_000;
        let (dir, _) = directory("pipe");
        let made = Command::new("mkfifo").arg(dir.join("pipe")).status();
        assert!(made.unwrap().success());
        let (path, next) = (dir.join("path"), dir.join("next"));
        symlink("file", &path).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let changes = thread::spawn({
            let (path, stop) = (path.clone(), stop.clone());
            move || {
                for target in ["pipe", "file"].iter().cycle() {
                    symlink(target, &next).unwrap();
                    fs::rename(&next, &path).unwrap();
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                }
            }
        });
        let count = count_opened(path, TIMES);
        stop.store(true, Ordering::Relaxed);
        changes.join().unwrap();
        fs::remove_dir_all(&dir).unwrap();
        assert!(0 < count && count < TIMES, "{count} of {TIMES}");
    }

    #[test]
    fn open_in_root_never_leaves_the_root() {
        let (dir, outside) = directory("root");
        let root = dir.join("root");
        let inside = root.join(outside.strip_prefix("/").unwrap());
        fs::create_dir_all(inside.parent().unwrap()).unwrap();
        fs::write(&inside, "inside").unwrap();
        fs::write(root.join("top"), "top").unwrap();
        symlink(&outside, root.join("absolute")).unwrap();
        symlink("../../../../top", root.join("up")).unwrap();
        symlink(dir.join("not-inside"), root.join("away")).unwrap();
        fs::write(dir.join("not-inside"), "outside").unwrap();
        let read = |path: &str| {
            let mut file = open_in_root(&root, Path::new(path)).ok()?;
            let mut text = String::new();
            file.read_to_string(&mut text).unwrap();
            Some(text)
        };
        let texts = [
            "absolute",
            "up",
            "../../top",
            "top",
            "away",
            "tmp",
            "nothing",
        ]
        .map(read);
        fs::remove_dir_all(&dir).unwrap();
        let expected = [
            Some("inside"),
            Some("top"),
            Some("top"),
            Some("top"),
            None,
            None,
            None,
        ];
        assert_eq!(texts.each_ref().map(|text| text.as_deref()), expected);
    }

    /// With a lease, the owner of a file can make other processes wait when they open it.
    #[test]
    fn open_file_does_not_wait_for_a_lease() {
        let (dir, path) = directory("lease");
        let file = File::options().read(true).write(true).open(&path).unwrap();
        // SAFETY: this only ignores SIGIO, which the kernel sends to the owner of a lease when the
        // file is opened. By default it ends the process.
        unsafe { libc::signal(libc::SIGIO, libc::SIG_IGN) };
        // SAFETY: the descriptor is open, and the other arguments are integers.
        let asked = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_SETLEASE, libc::F_WRLCK) };
        assert_eq!(asked, 0, "{}", io::Error::last_os_error());
        assert_eq!(count_opened(path, 1), 0);
        fs::remove_dir_all(&dir).unwrap();
    }
}
