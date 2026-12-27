//! What is in RAM, and the folio size of every page.

use std::collections::{BTreeMap, BTreeSet};

use super::query::{Page, TensorQuery};
use crate::RamBytes;
use crate::event::{
    Access, DiskInterval, Event, FoundLocations, Graph, Location, Model, PageRun, RamSnapshot,
    Tensor,
};

/// The parts of a model that are in RAM.
pub(super) struct Memory {
    pages: BTreeSet<Page>,
    /// Tensors whose pages aren't listed, and how many bytes of those pages are in RAM.
    unlisted: BTreeMap<usize, u64>,
    /// Tensors, and the byte ranges of their copies that are in RAM.
    copies: Vec<(usize, u64, u64)>,
    /// Tensors that were known to have a copy when the last snapshot was taken.
    expected_copies: BTreeSet<usize>,
    /// Tensors whose pages are only reported as a total, because the individual pages would reveal
    /// which rows of an embedding table were read. These are the embedding tables and everything
    /// that could be one: all tensors without experts that no graph contained when the last
    /// snapshot was taken. For a copy of such a tensor, the resident bytes are reported as if they
    /// were at its start.
    totals_only: BTreeSet<usize>,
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
                        memory.apply(disk);
                    }
                }
                Event::ModelLoading { model: id, .. } | Event::ModelUnloaded { model: id, .. }
                    if *id == model.number =>
                {
                    if let Some(memory) = &mut memory {
                        memory.drop_copies();
                    }
                }
                _ => {}
            }
        }
        memory
    }

    /// The copies are gone. Whether new ones are in RAM is unknown until the next snapshot.
    fn drop_copies(&mut self) {
        self.copies.clear();
        self.expected_copies.clear();
    }

    fn from_snapshot(ram: &RamSnapshot, before: &[Event], model: &Model) -> Memory {
        let reads = graphs(before, ram.model).flat_map(|graph| &graph.reads);
        let by_row = reads.clone().filter(|read| read.access == Access::Rows);
        let mut tables: BTreeSet<usize> = by_row.map(|read| read.tensor).collect();
        let is_token_table = |tensor: &Tensor| tensor.name == "token_embd.weight";
        tables.extend(model.tensors.iter().position(is_token_table));
        let mut known: BTreeSet<usize> = reads.clone().map(|read| read.tensor).collect();
        // A tensor with experts can't be an embedding table.
        let tensors = model.tensors.iter().enumerate();
        known.extend(
            tensors
                .filter(|(_, tensor)| tensor.experts.is_some())
                .map(|(index, _)| index),
        );
        let is_counted = |tensor: &usize| tables.contains(tensor) || !known.contains(tensor);
        Memory {
            totals_only: (0..model.tensors.len()).filter(is_counted).collect(),
            pages: ram.pages.iter().flat_map(pages_of).collect(),
            unlisted: ram.tables.iter().copied().collect(),
            copies: ram.copies.clone(),
            expected_copies: {
                let (graphs, searches) = graphs_and_searches(before, ram.model);
                let read = graphs.iter().flat_map(|graph| &graph.reads);
                let read = read.map(|read| (read.tensor, read.location));
                let found = searches.iter().flat_map(|searches| &searches.tensors);
                read.chain(found.copied())
                    .filter(|(_, location)| {
                        matches!(location, Location::Repacked | Location::Copied)
                    })
                    .map(|(tensor, _)| tensor)
                    .collect()
            },
        }
    }

    fn apply(&mut self, disk: &DiskInterval) {
        self.pages.extend(disk.read.iter().flat_map(pages_of));
        for page in disk.evicted.iter().flat_map(pages_of) {
            self.pages.remove(&page);
        }
        for (tensor, read_bytes, evicted_bytes) in &disk.tables {
            let bytes = self.unlisted.entry(*tensor).or_default();
            *bytes = *bytes + read_bytes - evicted_bytes;
        }
    }

    /// Whether the pages that are entirely inside this tensor are only reported as a total.
    pub(super) fn is_total_only(&self, tensor: usize) -> bool {
        self.totals_only.contains(&tensor)
    }

    pub(super) fn file_bytes(&self, query: &TensorQuery) -> RamBytes {
        let start = query.tensor.offset_bytes;
        let end = start + query.tensor.size_bytes;
        let is_counted = self.is_total_only(query.index);
        let is_hidden = |page: u64| {
            is_counted && start <= page * super::PAGE && (page + 1) * super::PAGE <= end
        };
        let mut found = RamBytes::default();
        let mut hidden_bytes = 0;
        for (page, bytes) in query.pieces.iter().flat_map(|piece| query.pages(piece)) {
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
        let in_ram_bytes = self.unlisted.get(&query.index).copied().unwrap_or(0);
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

    pub(super) fn copy_bytes(&self, query: &TensorQuery) -> RamBytes {
        let ranges = || {
            self.copies
                .iter()
                .filter(|(tensor, _, _)| *tensor == query.index)
        };
        if ranges().next().is_none() && !self.expected_copies.contains(&query.index) {
            return unknown(query);
        }
        let mut in_ram_bytes = 0;
        for piece in &query.pieces {
            for (_, start, end) in ranges() {
                let first = piece.bytes.start.max(*start);
                let last = piece.bytes.end.min(*end);
                in_ram_bytes += last.saturating_sub(first);
            }
        }
        let told_bytes: u64 = ranges().map(|(_, start, end)| end - start).sum();
        let is_mixed = 0 < told_bytes && told_bytes < query.tensor.size_bytes;
        if self.is_total_only(query.index) && is_mixed && !query.is_whole() {
            return unknown(query);
        }
        RamBytes {
            in_ram_bytes,
            not_in_ram_bytes: query.bytes() - in_ram_bytes,
            unknown_bytes: 0,
        }
    }
}

pub(super) fn unknown(query: &TensorQuery) -> RamBytes {
    RamBytes {
        unknown_bytes: query.bytes(),
        ..RamBytes::default()
    }
}

pub(super) fn all_in_ram(query: &TensorQuery) -> RamBytes {
    RamBytes {
        in_ram_bytes: query.bytes(),
        ..RamBytes::default()
    }
}

/// How the location of a tensor was determined.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum LocationSource {
    /// From the compute graphs.
    Graphs,
    /// By a scan of the engine's memory.
    Search,
    Unknown,
}

/// Returns the distinct locations of a tensor, and how they were determined. For each way of
/// reading the tensor, the latest graph that contains it counts. That isn't always the latest
/// graph: a pass that requests no logits doesn't read the output matrix, for example. If no graph
/// contains the tensor, the latest memory scan that found it counts. Without either, the tensor is
/// assumed to be read from the file.
pub(super) fn locations_of(
    lines: &[Event],
    model: u32,
    tensor: usize,
) -> (LocationSource, Vec<Location>) {
    let (graphs, searches) = graphs_and_searches(lines, model);
    let mut locations = Vec::new();
    for access in [Access::Whole, Access::Rows, Access::Experts] {
        let named = |graph: &Graph| -> Vec<Location> {
            let reads = graph.reads.iter();
            reads
                .filter(|read| (read.tensor, read.access) == (tensor, access))
                .map(|read| read.location)
                .collect()
        };
        let mut latest = graphs.iter().rev().map(|graph| named(graph));
        let latest = latest.find(|locations| !locations.is_empty());
        for location in latest.unwrap_or_default() {
            if !locations.contains(&location) {
                locations.push(location);
            }
        }
    }
    if !locations.is_empty() {
        return (LocationSource::Graphs, locations);
    }
    let found = searches.iter().rev().map(|found| -> Vec<Location> {
        let copies = found.tensors.iter().filter(|(index, _)| *index == tensor);
        copies.map(|(_, location)| *location).collect()
    });
    match found.into_iter().find(|locations| !locations.is_empty()) {
        Some(locations) => (LocationSource::Search, locations),
        None => (LocationSource::Unknown, vec![Location::File]),
    }
}

/// Returns the graphs of a model that were reported or used since it was last loaded, and the
/// memory scans since then, both in chronological order. Anything older is outdated, because the
/// locations can change when a model is loaded again.
fn graphs_and_searches(lines: &[Event], model: u32) -> (Vec<&Graph>, Vec<&FoundLocations>) {
    let mut graphs_by_number = BTreeMap::new();
    let mut graphs: Vec<&Graph> = Vec::new();
    let mut searches = Vec::new();
    for event in lines {
        let graph = match event {
            Event::Graph(graph) if graph.model == model => {
                graphs_by_number.insert(graph.number, graph);
                Some(graph)
            }
            Event::Begin(begin) => graphs_by_number.get(&begin.graph).copied(),
            Event::ModelLoading { model: id, .. } | Event::ModelUnloaded { model: id, .. }
                if *id == model =>
            {
                graphs.clear();
                searches.clear();
                None
            }
            Event::LocationsFound(found) if found.model == model => {
                searches.push(found);
                None
            }
            _ => None,
        };
        let is_new = |graph: &&Graph| graphs.last().is_none_or(|last| last.number != graph.number);
        graphs.extend(graph.filter(is_new));
    }
    (graphs, searches)
}

fn graphs(lines: &[Event], model: u32) -> impl Iterator<Item = &Graph> + Clone {
    lines.iter().filter_map(move |event| match event {
        Event::Graph(graph) if graph.model == model => Some(graph),
        _ => None,
    })
}

pub(super) fn pages_of(run: &PageRun) -> impl Iterator<Item = Page> + use<> {
    let file = run.file;
    (run.first..run.first + run.pages).map(move |page| (file, page))
}

/// The folio order that was last reported for each page.
pub(super) struct FolioOrders(BTreeMap<Page, u32>);

impl FolioOrders {
    pub(super) fn after(lines: &[Event], model: u32) -> FolioOrders {
        let mut folios = BTreeMap::new();
        let mut see = |runs: &[PageRun]| {
            for run in runs {
                folios.extend(pages_of(run).map(|page| (page, run.folio_order)));
            }
        };
        for event in lines {
            match event {
                Event::Ram(ram) if ram.model == model => see(&ram.pages),
                Event::Disk(disk) if disk.model == model => {
                    see(&disk.read);
                    see(&disk.evicted);
                }
                _ => {}
            }
        }
        FolioOrders(folios)
    }

    pub(super) fn any_known(&self) -> bool {
        !self.0.is_empty()
    }

    /// Returns the folio that contains this page, as its first page and its number of pages.
    pub(super) fn folio_of(&self, page: Page) -> (Page, u64) {
        let order = self.0.get(&page).copied().unwrap_or(0);
        let pages = 1 << order;
        ((page.0, page.1 / pages * pages), pages)
    }
}
