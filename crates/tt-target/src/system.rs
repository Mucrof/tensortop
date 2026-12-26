//! The few system calls that the standard library does not have.

#![allow(unsafe_code, reason = "each call says why it is sound")]

use std::{
    fs::File,
    io::{self, Read, Write},
    os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, RawFd},
    time::Duration,
};

use crate::memory::Address;

/// `CLOCK_MONOTONIC`, which is also the clock of the programs in the kernel.
pub fn now_ns() -> u64 {
    let mut time = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `time` is a valid place for the answer.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &raw mut time) };
    time.tv_sec.unsigned_abs() * 1_000_000_000 + time.tv_nsec.unsigned_abs()
}

/// The present day and time in the ISO 8601 form.
pub fn date() -> Option<String> {
    let mut now = 0;
    // SAFETY: `now` is a valid place for the answer.
    unsafe { libc::time(&raw mut now) };
    // SAFETY: all fields are plain numbers or an address, for which zero is a value.
    let mut date: libc::tm = unsafe { std::mem::zeroed() };
    // SAFETY: both places are valid.
    let done = unsafe { libc::gmtime_r(&raw const now, &raw mut date) };
    let (year, month, day) = (date.tm_year + 1900, date.tm_mon + 1, date.tm_mday);
    let (hour, minute, second) = (date.tm_hour, date.tm_min, date.tm_sec);
    let text = format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z");
    (!done.is_null()).then_some(text)
}

/// The size of a page of memory.
pub fn page_bytes() -> Option<u64> {
    // SAFETY: the call takes a number and gives one back.
    let bytes = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    u64::try_from(bytes).ok()
}

/// How many times a second the kernel counts, in the files that tell the time in such steps.
pub fn ticks_per_second() -> Option<u64> {
    // SAFETY: the call takes a number and gives one back.
    let ticks = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
    u64::try_from(ticks).ok().filter(|t| *t > 0)
}

/// Puts the calling thread before all ordinary ones, or back among them. An engine keeps every
/// processor busy, and a thread without priority then wakes up to three milliseconds late.
pub fn go_first(first: bool) -> io::Result<()> {
    let (policy, sched_priority) = if first {
        (libc::SCHED_FIFO, 1)
    } else {
        (libc::SCHED_OTHER, 0)
    };
    let parameter = libc::sched_param { sched_priority };
    // SAFETY: 0 names the calling thread, and `parameter` is valid.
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
    // SAFETY: the kernel has just made this descriptor for us, and nobody else has it.
    Ok(unsafe { File::from_raw_fd(fd) })
}

/// Becomes readable when the process has ended.
pub fn end_of(pid: i32) -> io::Result<File> {
    // SAFETY: the call takes two numbers.
    let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0) };
    owned(i32::try_from(fd).unwrap_or(-1))
}

/// The first bytes of a file in our own memory. Nobody reads them.
pub struct Mapped {
    place: std::ptr::NonNull<libc::c_void>,
    bytes: usize,
}

impl Mapped {
    pub fn new(file: &File, bytes: usize) -> io::Result<Mapped> {
        let (none, fd) = (std::ptr::null_mut(), file.as_raw_fd());
        // SAFETY: the kernel chooses a place where nothing is, and nobody may read or write there.
        let place = unsafe { libc::mmap(none, bytes, libc::PROT_NONE, libc::MAP_SHARED, fd, 0) };
        if place == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let place = std::ptr::NonNull::new(place).ok_or(io::ErrorKind::OutOfMemory)?;
        Ok(Mapped { place, bytes })
    }

    pub fn address(&self) -> Address {
        Address(self.place.addr().get().try_into().unwrap_or(0))
    }
}

impl Drop for Mapped {
    fn drop(&mut self) {
        // SAFETY: the place came from `mmap` with this length, and nothing points there.
        unsafe { libc::munmap(self.place.as_ptr(), self.bytes) };
    }
}

/// Wakes a thread that waits with [`wait`].
pub struct Bell(File);

impl Bell {
    pub fn new() -> io::Result<Bell> {
        // SAFETY: the call takes two numbers.
        owned(unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) }).map(Bell)
    }

    pub fn ring(&self) {
        // This can only fail when it was rung 2^64 times without an answer.
        let _ = (&self.0).write_all(&1_u64.to_ne_bytes());
    }

    pub fn quiet(&self) {
        let _ = (&self.0).read(&mut [0; 8]);
    }
}

impl AsFd for Bell {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.0.as_fd()
    }
}

/// Waits until one of the files is readable or at its end, or until the time is up, and says which
/// ones are.
pub fn wait<const N: usize>(
    files: [BorrowedFd<'_>; N],
    longest: Option<Duration>,
) -> io::Result<[bool; N]> {
    let one = |file: BorrowedFd<'_>| libc::pollfd {
        fd: file.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    let mut list = files.map(one);
    let count = libc::nfds_t::try_from(N).unwrap_or(0);
    let milliseconds =
        |t: Duration| i32::try_from(t.as_micros().div_ceil(1000)).unwrap_or(i32::MAX);
    let milliseconds = longest.map_or(-1, milliseconds);
    // SAFETY: `list` has as many entries as the call is told.
    match checked(unsafe { libc::poll(list.as_mut_ptr(), count, milliseconds) }) {
        Err(why) if why.kind() != io::ErrorKind::Interrupted => Err(why),
        _ => Ok(list.map(|f| f.revents != 0)),
    }
}

/// Reads pieces of the memory of another process, one behind the other. A piece is where it begins
/// and how many bytes it has. Everything arrives, or it is an error.
pub fn read_memory(pid: i32, pieces: &[(u64, usize)], into: &mut [u8]) -> io::Result<()> {
    // KERNEL(7.0, 7.4): include/uapi/linux/uio.h UIO_MAXIOV
    const MOST_PIECES: usize = 1024;
    let mut rest = into;
    for group in pieces.chunks(MOST_PIECES) {
        let wanted: usize = group.iter().map(|p| p.1).sum();
        let (here, behind) = rest
            .split_at_mut_checked(wanted)
            .ok_or(io::ErrorKind::InvalidInput)?;
        rest = behind;
        let local = libc::iovec {
            iov_base: here.as_mut_ptr().cast(),
            iov_len: wanted,
        };
        let there = |(address, bytes): &(u64, usize)| {
            let address = usize::try_from(*address).map_err(|_| io::ErrorKind::InvalidInput)?;
            let iov_base = std::ptr::without_provenance_mut(address);
            Ok(libc::iovec {
                iov_base,
                iov_len: *bytes,
            })
        };
        let remote: Vec<libc::iovec> = group.iter().map(there).collect::<io::Result<_>>()?;
        let count =
            libc::c_ulong::try_from(remote.len()).map_err(|_| io::ErrorKind::InvalidInput)?;
        // SAFETY: `local` covers `here`, which nothing else uses. The kernel checks the addresses in
        // the other process.
        let got =
            unsafe { libc::process_vm_readv(pid, &raw const local, 1, remote.as_ptr(), count, 0) };
        match usize::try_from(got) {
            Err(_) => return Err(io::Error::last_os_error()),
            Ok(got) if got != wanted => return Err(io::ErrorKind::UnexpectedEof.into()),
            Ok(_) => {}
        }
    }
    Ok(())
}
