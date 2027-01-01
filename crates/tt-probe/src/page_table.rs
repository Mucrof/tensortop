//! Reads page table entries of other processes. They contain the accessed bit, which the CPU sets
//! when it uses the entry.
//!
//! Nothing here clears that bit. A writer of `/sys/kernel/mm/page_idle/bitmap` does, and it needs
//! the page frame numbers from the entries.

use std::sync::{Mutex, PoisonError, atomic::Ordering::Relaxed};

use libbpf_rs::{Object, ObjectBuilder};

use crate::{
    load::{Error, open_map, rejected, run_program},
    shared::{MAX_ADDRESSES, RawEntries, RawEntry, Shared},
};

static PROGRAMS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/page_table.o"));

/// How a process has mapped a page that is in RAM.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MappedPage {
    /// Number of pages that the page table entry maps. For a huge page this is more than one, and
    /// `accessed` is then about all of them.
    pub entry_pages: u64,
    /// Page frame number.
    pub frame: u64,
    /// Page frame number of the first page of its folio.
    pub folio: u64,
    /// Number of pages of its folio.
    pub folio_pages: u64,
    /// The CPU has loaded the entry since the bit was last cleared.
    pub accessed: bool,
}

/// What the page table of a process contains for an address.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PageEntry {
    /// The process hasn't accessed the page yet, or the kernel has removed the entry.
    Empty,
    /// The CPU can't use the entry at the moment, for example because the kernel is moving the page.
    /// It can return with the accessed bit that it had before.
    Suspended,
    Mapped(MappedPage),
}

impl PageEntry {
    fn new(entry: &RawEntry) -> PageEntry {
        if entry.empty.load(Relaxed) != 0 {
            return PageEntry::Empty;
        }
        match entry.pages.load(Relaxed) {
            0 => PageEntry::Suspended,
            entry_pages => PageEntry::Mapped(MappedPage {
                entry_pages,
                frame: entry.frame.load(Relaxed),
                folio: entry.folio.load(Relaxed),
                folio_pages: entry.folio_pages.load(Relaxed),
                accessed: entry.accessed.load(Relaxed) != 0,
            }),
        }
    }

    pub fn mapped(self) -> Option<MappedPage> {
        match self {
            PageEntry::Mapped(page) => Some(page),
            PageEntry::Empty | PageEntry::Suspended => None,
        }
    }
}

/// The page table entries of a process for a list of addresses.
#[derive(PartialEq, Eq, Debug)]
pub struct PageEntries {
    pub entries: Vec<PageEntry>,
    /// Number of TLB flushes of the process before the first entry was read. The kernel flushes the
    /// TLB whenever it removes an entry. So if `flushes_after` of a later query has the same value,
    /// no entry was removed in between.
    pub flushes_before: u64,
    /// The same number after the last entry was read.
    pub flushes_after: u64,
}

/// The eBPF program that reads the page tables. Only works on x86-64.
pub struct PageTables {
    programs: Object,
    /// Only one query can run at a time.
    entries: Mutex<Shared<RawEntries>>,
}

impl PageTables {
    pub fn load() -> Result<PageTables, Error> {
        let programs = ObjectBuilder::default()
            .open_memory(PROGRAMS)
            .and_then(|open| open.load())
            .map_err(rejected("the page table program"))?;
        Ok(PageTables {
            entries: Mutex::new(open_map(&programs, "page_entries")?),
            programs,
        })
    }

    /// Reads the entries for these addresses. Returns `None` if the process has exited.
    ///
    /// Older kernels, such as 6.12, look up `pid` in the initial PID namespace. In a container, the
    /// answer is then about a different process, or there is none. The kernel can change the tables
    /// at the same time, so in rare cases an entry is wrong.
    pub fn read(&self, pid: i32, addresses: &[u64]) -> Result<Option<PageEntries>, Error> {
        let shared = self.entries.lock();
        let shared = &shared.unwrap_or_else(PoisonError::into_inner)[0];
        let mut read = PageEntries {
            entries: Vec::with_capacity(addresses.len()),
            flushes_before: 0,
            flushes_after: 0,
        };
        for chunk in addresses.chunks(MAX_ADDRESSES) {
            for (entry, address) in shared.entries.iter().zip(chunk) {
                entry.address.store(*address, Relaxed);
            }
            let arguments = [i64::from(pid).cast_unsigned(), chunk.len() as u64];
            let mut arguments = arguments.map(u64::to_ne_bytes);
            match run_program(
                &self.programs,
                "read_page_table",
                arguments.as_flattened_mut(),
            )? {
                0 => {}
                code if code == -libc::ESRCH => return Ok(None),
                code => {
                    // KERNEL(7.0, 7.4): kernel/ksyms_common.c kallsyms_show_value
                    let reason = match code == -libc::EPERM {
                        true => {
                            "it hides its addresses, because kernel.kptr_restrict is 2 or \
                             CAP_SYSLOG is missing"
                        }
                        false => "unsupported architecture or configuration",
                    };
                    return Err(Error::Rejected {
                        subject: "a query of the page tables",
                        reason: reason.to_owned(),
                        log: String::new(),
                    });
                }
            }
            if read.entries.is_empty() {
                read.flushes_before = shared.flushes_before.load(Relaxed);
            }
            read.flushes_after = shared.flushes_after.load(Relaxed);
            let entries = &shared.entries[..chunk.len()];
            read.entries.extend(entries.iter().map(PageEntry::new));
        }
        Ok(Some(read))
    }
}
