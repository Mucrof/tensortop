//! What is in RAM, and the folio size of every page.

use std::collections::{BTreeMap, BTreeSet};

use super::asked::{Asked, Page};
use crate::InMemory;
use crate::story::{Disk, Event, Home, How, List, Model, Placed, Ram, Run, Tensor};

/// The parts of a model that are in RAM.
pub(super) struct Memory {
    pages: BTreeSet<Page>,
    /// Tensors whose pages aren't listed, and how many bytes of those pages are in RAM.
    unlisted: BTreeMap<usize, u64>,
    /// Tensors, and the byte ranges of their copies that are in RAM.
    copies: Vec<(usize, u64, u64)>,
    /// Tensors that were known to have a copy when the last snapshot was taken.
    looked_for: BTreeSet<usize>,
    /// Tensors whose pages are only reported as a total, because the individual pages would reveal
    /// which rows of an embedding table were read. These are the embedding tables and everything
    /// that could be one: all tensors without experts that no graph contained when the last
    /// snapshot was taken. For a copy of such a tensor, the resident bytes are reported as if they
    /// were at its start.
    counted: BTreeSet<usize>,
}

impl Memory {
    pub(super) fn after(lines: &[Event], model: &Model) -> Option<Memory> {
        let mut memory = None;
        for (number, event) in lines.iter().enumerate() {
            match event {
                Event::Ram(ram) if ram.model == model.number => {
                    memory = Some(Memory::from_snapshot(ram, &lines[..number], model));
                }
                Event::Disk(disk) if disk.model == model.number => {
                    if let Some(memory) = &mut memory {
                        memory.change(disk);
                    }
                }
                Event::ModelLoading { model: of, .. } | Event::ModelGone { model: of, .. }
                    if *of == model.number =>
                {
                    if let Some(memory) = &mut memory {
                        memory.forget_copies();
                    }
                }
                _ => {}
            }
        }
        memory
    }

    /// The copies are gone. Whether new ones are in RAM is unknown until the next snapshot.
    fn forget_copies(&mut self) {
        self.copies.clear();
        self.looked_for.clear();
    }

    fn from_snapshot(ram: &Ram, before: &[Event], model: &Model) -> Memory {
        let reads = lists(before, ram.model).flat_map(|list| &list.reads);
        let by_row = reads.clone().filter(|read| read.how == How::Rows);
        let mut tables: BTreeSet<usize> = by_row.map(|read| read.tensor).collect();
        let is_token_table = |tensor: &Tensor| tensor.name == "token_embd.weight";
        tables.extend(model.tensors.iter().position(is_token_table));
        let mut known: BTreeSet<usize> = reads.clone().map(|read| read.tensor).collect();
        // A tensor with experts can't be an embedding table.
        let tensors = model.tensors.iter().enumerate();
        known.extend(
            tensors
                .filter(|(_, of)| of.experts.is_some())
                .map(|(no, _)| no),
        );
        let is_counted = |tensor: &usize| tables.contains(tensor) || !known.contains(tensor);
        Memory {
            counted: (0..model.tensors.len()).filter(is_counted).collect(),
            pages: ram.pages.iter().flat_map(pages_in).collect(),
            unlisted: ram.tables.iter().copied().collect(),
            copies: ram.copies.clone(),
            looked_for: {
                let (lists, placed) = since_last_load(before, ram.model);
                let read = lists.iter().flat_map(|list| &list.reads);
                let read = read.map(|read| (read.tensor, read.home));
                let seen = placed.iter().flat_map(|placed| &placed.tensors);
                read.chain(seen.copied())
                    .filter(|(_, home)| matches!(home, Home::Converted | Home::Copied))
                    .map(|(tensor, _)| tensor)
                    .collect()
            },
        }
    }

    fn change(&mut self, disk: &Disk) {
        self.pages.extend(disk.read.iter().flat_map(pages_in));
        for page in disk.gone.iter().flat_map(pages_in) {
            self.pages.remove(&page);
        }
        for (tensor, read_bytes, gone_bytes) in &disk.tables {
            let bytes = self.unlisted.entry(*tensor).or_default();
            *bytes = *bytes + read_bytes - gone_bytes;
        }
    }

    /// Whether the pages that are entirely inside this tensor are only reported as a total.
    pub(super) fn counts(&self, tensor: usize) -> bool {
        self.counted.contains(&tensor)
    }

    pub(super) fn in_file(&self, asked: &Asked) -> InMemory {
        let start = asked.tensor.offset_bytes;
        let end = start + asked.tensor.size_bytes;
        let is_counted = self.counts(asked.number);
        let is_hidden = |page: u64| {
            is_counted && start <= page * super::PAGE && (page + 1) * super::PAGE <= end
        };
        let mut found = InMemory::default();
        let mut hidden_bytes = 0;
        for (page, bytes) in asked.pieces.iter().flat_map(|piece| asked.pages(piece)) {
            if is_hidden(page.1) {
                hidden_bytes += bytes;
            } else if self.pages.contains(&page) {
                found.in_ram_bytes += bytes;
            } else {
                found.not_in_ram_bytes += bytes;
            }
        }
        // For the pages that aren't listed, only the total is known. It answers a query about some
        // of them only if all or none of them are in RAM.
        let pages =
            (start / super::PAGE..end.div_ceil(super::PAGE)).filter(|page| is_hidden(*page));
        let all_bytes: u64 = pages.map(|_| super::PAGE).sum();
        let in_ram_bytes = self.unlisted.get(&asked.number).copied().unwrap_or(0);
        if hidden_bytes == all_bytes {
            found.in_ram_bytes += in_ram_bytes;
            found.not_in_ram_bytes += all_bytes - in_ram_bytes;
        } else if in_ram_bytes == 0 {
            found.not_in_ram_bytes += hidden_bytes;
        } else if in_ram_bytes == all_bytes {
            found.in_ram_bytes += hidden_bytes;
        } else {
            found.unknown_bytes += hidden_bytes;
        }
        found
    }

    pub(super) fn in_copy(&self, asked: &Asked) -> InMemory {
        let ranges = || {
            self.copies
                .iter()
                .filter(|(tensor, _, _)| *tensor == asked.number)
        };
        if ranges().next().is_none() && !self.looked_for.contains(&asked.number) {
            return unknown(asked);
        }
        let mut in_ram_bytes = 0;
        for piece in &asked.pieces {
            for (_, start, end) in ranges() {
                let first = piece.bytes.start.max(*start);
                let last = piece.bytes.end.min(*end);
                in_ram_bytes += last.saturating_sub(first);
            }
        }
        let told_bytes: u64 = ranges().map(|(_, start, end)| end - start).sum();
        let is_mixed = 0 < told_bytes && told_bytes < asked.tensor.size_bytes;
        if self.counts(asked.number) && is_mixed && !asked.is_whole() {
            return unknown(asked);
        }
        InMemory {
            in_ram_bytes,
            not_in_ram_bytes: asked.bytes() - in_ram_bytes,
            unknown_bytes: 0,
        }
    }
}

pub(super) fn unknown(asked: &Asked) -> InMemory {
    InMemory {
        unknown_bytes: asked.bytes(),
        ..InMemory::default()
    }
}

pub(super) fn all_in_ram(asked: &Asked) -> InMemory {
    InMemory {
        in_ram_bytes: asked.bytes(),
        ..InMemory::default()
    }
}

/// How the location of a tensor was determined.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum From {
    /// From the compute graphs.
    Lists,
    /// By a scan of the engine's memory.
    Memory,
    Unknown,
}

/// Returns the distinct locations of a tensor, and how they were determined. For each way of
/// reading the tensor, the latest graph that contains it counts. That isn't always the latest
/// graph: a pass that requests no logits doesn't read the output matrix, for example. If no graph
/// contains the tensor, the latest memory scan that found it counts. Without either, the tensor is
/// assumed to be read from the file.
pub(super) fn homes_of(lines: &[Event], model: u32, tensor: usize) -> (From, Vec<Home>) {
    let (since, placed) = since_last_load(lines, model);
    let mut homes = Vec::new();
    for how in [How::Whole, How::Rows, How::Experts] {
        let named = |list: &List| -> Vec<Home> {
            let reads = list.reads.iter();
            reads
                .filter(|read| (read.tensor, read.how) == (tensor, how))
                .map(|read| read.home)
                .collect()
        };
        let mut latest = since.iter().rev().map(|list| named(list));
        let latest = latest.find(|homes| !homes.is_empty());
        for home in latest.unwrap_or_default() {
            if !homes.contains(&home) {
                homes.push(home);
            }
        }
    }
    if !homes.is_empty() {
        return (From::Lists, homes);
    }
    let seen = placed.iter().rev().map(|placed| -> Vec<Home> {
        let of_it = placed.tensors.iter().filter(|(no, _)| *no == tensor);
        of_it.map(|(_, home)| *home).collect()
    });
    match seen.into_iter().find(|homes| !homes.is_empty()) {
        Some(homes) => (From::Memory, homes),
        None => (From::Unknown, vec![Home::File]),
    }
}

/// Returns the graphs of a model that were reported or used since it was last loaded, and the
/// memory scans since then, both in chronological order. Anything older is outdated, because the
/// locations can change when a model is loaded again.
fn since_last_load(lines: &[Event], model: u32) -> (Vec<&List>, Vec<&Placed>) {
    let mut told = BTreeMap::new();
    let mut since: Vec<&List> = Vec::new();
    let mut placed = Vec::new();
    for event in lines {
        let list = match event {
            Event::List(list) if list.model == model => {
                told.insert(list.number, list);
                Some(list)
            }
            Event::Begin(begin) => told.get(&begin.list).copied(),
            Event::ModelLoading { model: of, .. } | Event::ModelGone { model: of, .. }
                if *of == model =>
            {
                since.clear();
                placed.clear();
                None
            }
            Event::Placed(of) if of.model == model => {
                placed.push(of);
                None
            }
            _ => None,
        };
        let is_new = |list: &&List| since.last().is_none_or(|last| last.number != list.number);
        since.extend(list.filter(is_new));
    }
    (since, placed)
}

fn lists(lines: &[Event], model: u32) -> impl Iterator<Item = &List> + Clone {
    lines.iter().filter_map(move |event| match event {
        Event::List(list) if list.model == model => Some(list),
        _ => None,
    })
}

pub(super) fn pages_in(run: &Run) -> impl Iterator<Item = Page> + use<> {
    let file = run.file;
    (run.first..run.first + run.pages).map(move |page| (file, page))
}

/// The folio order that was last reported for each page.
pub(super) struct Units(BTreeMap<Page, u32>);

impl Units {
    pub(super) fn after(lines: &[Event], model: u32) -> Units {
        let mut units = BTreeMap::new();
        let mut see = |runs: &[Run]| {
            for run in runs {
                units.extend(pages_in(run).map(|page| (page, run.unit)));
            }
        };
        for event in lines {
            match event {
                Event::Ram(ram) if ram.model == model => see(&ram.pages),
                Event::Disk(disk) if disk.model == model => {
                    see(&disk.read);
                    see(&disk.gone);
                }
                _ => {}
            }
        }
        Units(units)
    }

    pub(super) fn any_known(&self) -> bool {
        !self.0.is_empty()
    }

    /// Returns the folio that contains this page, as its first page and its number of pages.
    pub(super) fn around(&self, page: Page) -> (Page, u64) {
        let unit = self.0.get(&page).copied().unwrap_or(0);
        let pages = 1 << unit;
        ((page.0, page.1 / pages * pages), pages)
    }
}
