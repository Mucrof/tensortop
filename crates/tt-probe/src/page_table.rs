//! Reads page table entries of other processes. They contain the accessed bit, which the CPU sets
//! when it uses the entry.
//!
//! Nothing here clears that bit. A writer of `/sys/kernel/mm/page_idle/bitmap` does, and it needs
//! the page frame numbers from the entries.

use std::sync::{Mutex, PoisonError, atomic::Ordering::Relaxed};

use libbpf_rs::{Object, ObjectBuilder};

use crate::{
    load::{Error, open_map, rejected, run_program},
    shared::{MAX_ADDRESSES, PageEntries, PageEntry, Shared},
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
    /// The CPU has loaded the entry since the bit was last cleared.
    pub accessed: bool,
}

impl MappedPage {
    fn new(entry: &PageEntry) -> Option<MappedPage> {
        let page = MappedPage {
            entry_pages: entry.pages.load(Relaxed),
            frame: entry.frame.load(Relaxed),
            folio: entry.folio.load(Relaxed),
            accessed: entry.accessed.load(Relaxed) != 0,
        };
        (page.entry_pages > 0).then_some(page)
    }
}

/// The eBPF program that reads the page tables. Only works on x86-64.
pub struct PageTables {
    programs: Object,
    /// Only one query can run at a time.
    entries: Mutex<Shared<PageEntries>>,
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

    /// Returns how the pages at these addresses are mapped. An entry is `None` if the process hasn't
    /// mapped the page yet or if the page isn't in RAM. Returns `None` if the process has exited.
    ///
    /// Older kernels, such as 6.12, look up `pid` in the initial PID namespace. In a container, the
    /// answer is then about a different process, or there is none. The kernel can change the tables
    /// at the same time, so in rare cases an entry is wrong.
    pub fn read(
        &self,
        pid: i32,
        addresses: &[u64],
    ) -> Result<Option<Vec<Option<MappedPage>>>, Error> {
        let entries = self.entries.lock();
        let entries = entries.unwrap_or_else(PoisonError::into_inner);
        let entries = &entries[0].entries;
        let mut pages = Vec::with_capacity(addresses.len());
        for chunk in addresses.chunks(MAX_ADDRESSES) {
            for (entry, address) in entries.iter().zip(chunk) {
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
                _ => {
                    return Err(Error::Rejected {
                        subject: "a query of the page tables",
                        reason: "unsupported architecture or configuration".to_owned(),
                        log: String::new(),
                    });
                }
            }
            pages.extend(entries[..chunk.len()].iter().map(MappedPage::new));
        }
        Ok(Some(pages))
    }
}
