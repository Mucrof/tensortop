//! What is in RAM, and in units of which size.

use std::collections::{BTreeMap, BTreeSet};

use super::asked::{Asked, Page};
use crate::InMemory;
use crate::story::{Disk, Event, Home, How, List, Model, Placed, Ram, Run, Tensor};

/// What is in RAM of one model.
pub(super) struct Memory {
    pages: BTreeSet<Page>,
    /// For a tensor whose pages are not listed, how many bytes of these pages are in RAM.
    unlisted: BTreeMap<usize, u64>,
    /// Tensors, and bytes of their copies.
    copies: Vec<(usize, u64, u64)>,
    /// The tensors of which a copy was known when somebody last looked.
    looked_for: BTreeSet<usize>,
    /// Those of whose pages only the sum is told: the ones with rows, and the ones that could have some,
    /// because they hold no experts and no list had named them when somebody last looked. Of a copy of
    /// one the bytes are told as if they lay at its start.
    counted: BTreeSet<usize>,
}

impl Memory {
    pub(super) fn after(lines: &[Event], model: &Model) -> Option<Memory> {
        let mut memory = None;
        for (number, event) in lines.iter().enumerate() {
            match event {
                Event::Ram(ram) if ram.model == model.number => {
                    memory = Some(Memory::told_by(ram, &lines[..number], model));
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
                        memory.give_copies_back();
                    }
                }
                _ => {}
            }
        }
        memory
    }

    /// Until the next look nobody knows anything about copies.
    fn give_copies_back(&mut self) {
        self.copies.clear();
        self.looked_for.clear();
    }

    fn told_by(ram: &Ram, before: &[Event], model: &Model) -> Memory {
        let reads = lists(before, ram.model).flat_map(|list| &list.reads);
        let by_row = reads.clone().filter(|read| read.how == How::Rows);
        let mut tables: BTreeSet<usize> = by_row.map(|read| read.tensor).collect();
        let is_token_table = |tensor: &Tensor| tensor.name == "token_embd.weight";
        tables.extend(model.tensors.iter().position(is_token_table));
        let mut known: BTreeSet<usize> = reads.clone().map(|read| read.tensor).collect();
        // Whatever holds experts is no table.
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
                let (lists, placed) = since_it_came(before, ram.model);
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

    /// Whether only the sum is told of the pages that lie wholly in this tensor.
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
        // Of the hidden pages only the sum is known, and only for all of them.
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

/// Who says where the engine has a tensor.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum From {
    Lists,
    /// Somebody has looked into the memory of the engine.
    Memory,
    Nobody,
}

/// Where the engine has a tensor, each place once. For each way of reading it, the latest list that
/// names it says where. A pass without an output does not read the output matrix, so its list says
/// nothing about it. As long as no list names the tensor, it is where somebody has seen it last. When
/// nobody has, it counts at the file.
pub(super) fn homes_of(lines: &[Event], model: u32, tensor: usize) -> (From, Vec<Home>) {
    let (since, placed) = since_it_came(lines, model);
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
        None => (From::Nobody, vec![Home::File]),
    }
}

/// The lists of a model that were told or used since it was loaded last, and where its tensors were
/// seen since then, in this order. What was said before says nothing about its places now.
fn since_it_came(lines: &[Event], model: u32) -> (Vec<&List>, Vec<&Placed>) {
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

/// The unit in which every page was last seen, as the power of two of its number of pages.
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

    pub(super) fn are_told(&self) -> bool {
        !self.0.is_empty()
    }

    /// The unit that holds this page, as its first page and its number of pages.
    pub(super) fn around(&self, page: Page) -> (Page, u64) {
        let unit = self.0.get(&page).copied().unwrap_or(0);
        let pages = 1 << unit;
        ((page.0, page.1 / pages * pages), pages)
    }
}
