//! How much of a model several consecutive passes use, and how much they would have to read from
//! disk if less of it fit into RAM.
//!
//! Both follow from the parts of the model that each pass uses, and don't depend on what was in RAM
//! at the time. A recording from a machine with enough RAM therefore shows how much a smaller one
//! would need. What the engine reads from GPU memory doesn't count.

use std::collections::BTreeSet;
use std::ops::Range;

use crate::graph::{ALL_LOCATIONS, EXPERTS, Graph, ROWS, WHOLE, WITHOUT_GPU};
use crate::layout::{ModelLayout, TensorLayout, has_expert};
use crate::model_state::ModelState;
use crate::numbers::index;
use crate::passes::PassResult;
use crate::usage::{NOT_ENDED, row_bytes, rows_of};
use crate::{PredictedReads, Reason, WindowSize};

/// What each pass of a run used. Passes for which this isn't completely known are left out.
///
/// What the passes read from GPU memory doesn't count, because it needs no page cache. For all
/// other tensors, it doesn't matter where the engine had them. If it used repacked copies, the
/// results describe what would happen if it read the same tensors from the file.
#[derive(Debug)]
pub struct RunUsage<'a> {
    layout: &'a ModelLayout,
    /// For each tensor, whether the engine only has it in GPU memory.
    is_only_on_gpu: Vec<bool>,
    passes: Vec<Parts<'a>>,
    left_out: Vec<&'a Reason>,
}

/// A pass and its draft passes.
type Parts<'a> = Vec<(&'a Graph, &'a PassResult)>;

/// A part of the model files that is always read and evicted as a whole. It's needed by every pass
/// that uses one of its slices. A slice is one expert of a tensor, or an entire tensor if it has no
/// experts. All slices of a model are numbered in file order.
#[derive(Clone, PartialEq, Eq, Debug)]
struct Block {
    bytes: u64,
    slices: Range<usize>,
}

/// Consecutive folios of a file that contain parts of the same slices.
struct Folios {
    /// Page range of the file.
    file: (u32, u32),
    numbers: Range<u64>,
    slices: Range<usize>,
}

/// An embedding table that the passes read by row.
struct Table<'a> {
    layout: &'a TensorLayout,
    slices: Range<usize>,
    /// For each pass and the end of the run, the size of the rows that the earlier passes looked up.
    /// A pass counts at most the entire table, because a damaged recording can contain any number of
    /// rows.
    bytes_before: Vec<u64>,
}

impl ModelState {
    /// `access` contains the location of each tensor after the last of these passes.
    pub(crate) fn run_usage(&self, run: &[u64], access: &[u16]) -> RunUsage<'_> {
        let mut usage = RunUsage {
            layout: &self.layout,
            is_only_on_gpu: Vec::new(),
            passes: Vec::new(),
            left_out: Vec::new(),
        };
        // All locations of each tensor, because the engine can have loaded the model several times
        // with different options.
        let mut graphs = BTreeSet::new();
        for pass in self.records(run) {
            let (mut parts, mut unknown) = (Parts::new(), None);
            for part in self.parts(pass) {
                let Some(graph) = self.graphs.get(part.graph) else {
                    continue;
                };
                graphs.insert(part.graph);
                let mut sets = graph.sets_without_gpu.iter();
                unknown = unknown.or_else(|| match &part.end {
                    Some(end) => sets.find_map(|set| end.reason(Some(*set))),
                    None => Some(&NOT_ENDED),
                });
                parts.extend(part.end.as_ref().map(|end| (graph, end)));
            }
            match unknown {
                None => usage.passes.push(parts),
                Some(reason) => usage.left_out.push(reason),
            }
        }
        let is_only_on_gpu = |tensor| {
            let graphs = graphs.iter().filter_map(|graph| self.graphs.get(*graph));
            let of_passes = graphs.map(|graph| graph.access(tensor));
            let last = access.get(tensor).copied().unwrap_or(0);
            let all = of_passes.fold(last, |all, access| all | access) & ALL_LOCATIONS;
            all != 0 && all & WITHOUT_GPU == 0
        };
        usage.is_only_on_gpu = (0..self.layout.tensors.len()).map(is_only_on_gpu).collect();
        usage
    }
}

impl RunUsage<'_> {
    /// Number of passes that the results are based on.
    pub fn passes(&self) -> u32 {
        self.passes.len().try_into().unwrap_or(u32::MAX)
    }

    /// For each pass that was left out, the reason.
    pub fn left_out(&self) -> &[&Reason] {
        &self.left_out
    }

    /// Size of all tensors that aren't only in GPU memory, including those that no pass used.
    ///
    /// If `folio_bytes` is given, the result is the total size of the folios that contain them. A
    /// larger page cache makes no difference.
    pub fn size_bytes(&self, folio_bytes: Option<u64>) -> u64 {
        let mut is_cached = vec![false; self.slices()];
        let mut first = 0;
        for (layout, is_only_on_gpu) in self.layout.tensors.iter().zip(&self.is_only_on_gpu) {
            let slices = first..first + slice_count(layout);
            first = slices.end;
            is_cached[slices].fill(layout.slice_bytes > 0 && !is_only_on_gpu);
        }
        let blocks = self.blocks(folio_bytes).into_iter();
        let blocks = blocks.filter(|block| is_cached[block.slices.clone()].contains(&true));
        blocks.map(|block| block.bytes).sum()
    }

    /// Whether the passes used nothing except rows of embedding tables. That is the case if all
    /// other tensors are in GPU memory.
    pub fn is_only_rows(&self) -> bool {
        let mut is_only_rows = true;
        for pass in &self.passes {
            self.for_each_used_slice(pass, |_| is_only_rows = false);
        }
        is_only_rows
    }

    /// Whether the passes read tensors by expert, which then can be different ones in each pass.
    pub fn has_experts(&self) -> bool {
        let mut parts = self.passes.iter().flatten();
        parts.any(|(graph, _)| !graph.sets_without_gpu.is_empty())
    }

    /// Whether all passes used the same tensors and experts. The rows of embedding tables aren't
    /// compared, because it's unknown which ones were used.
    pub fn all_passes_use_the_same(&self) -> bool {
        let used = |pass| {
            let mut used = vec![false; self.slices()];
            self.for_each_used_slice(pass, |slices| used[slices].fill(true));
            used
        };
        let mut passes = self.passes.iter().map(used);
        let first = passes.next();
        passes.all(|used| first.as_ref() == Some(&used))
    }

    /// Returns the size of the working set for windows of these lengths, which have to be in
    /// ascending order. Lengths that exceed the number of passes are omitted.
    ///
    /// If `folio_bytes` is given, the result is the total size of the folios that contain used
    /// bytes, for a file that is cached in folios of this size. Otherwise, it's the number of used
    /// bytes. Rows of an embedding table are counted as in [`WorkingSet`](crate::WorkingSet).
    pub fn working_sets(&self, lengths: &[u32], folio_bytes: Option<u64>) -> Vec<WindowSize> {
        let (blocks, tables) = (self.blocks(folio_bytes), self.tables());
        // The latest pass that used each slice, counted from 1. 0 if there hasn't been one.
        let mut last_uses = vec![0; self.slices()];
        let mut sizes = vec![Vec::new(); lengths.len()];
        // For each number of passes since the last use, the first window that includes this use.
        let shortest = |age| lengths.partition_point(|length| index(*length) <= age);
        let shortest: Vec<usize> = (0..self.passes.len()).map(shortest).collect();
        for (now, pass) in (1..).zip(&self.passes) {
            self.for_each_used_slice(pass, |slices| last_uses[slices].fill(now));
            // Each window contains the blocks of the shorter ones and these additional bytes.
            let mut additional = vec![0; lengths.len() + 1];
            for block in &blocks {
                let last_use = last_uses[block.slices.clone()].iter().copied().max();
                let last_use = last_use.unwrap_or(0);
                if last_use > 0 {
                    additional[shortest[now - last_use]] += block.bytes;
                }
            }
            let mut bytes = 0;
            for ((length, additional), sizes) in lengths.iter().zip(additional).zip(&mut sizes) {
                bytes += additional;
                if let Some(start) = now.checked_sub(index(*length)) {
                    let rows = tables.iter();
                    let rows = rows.map(|table| table.additional_bytes(start..now, &last_uses));
                    sizes.push(bytes + rows.sum::<u64>());
                }
            }
        }
        let results = lengths.iter().zip(sizes).filter_map(|(passes, mut sizes)| {
            sizes.sort_unstable();
            Some(WindowSize {
                passes: *passes,
                median_bytes: *sizes.get(sizes.len() / 2)?,
                max_bytes: *sizes.last()?,
            })
        });
        results.collect()
    }

    /// Predicts how much these passes would read from disk with page caches of the given sizes,
    /// which have to be in ascending order.
    ///
    /// This simulates a cache that evicts the least recently used folios first, reads only what is
    /// missing and holds nothing else. `folio_bytes` is the same as in [`RunUsage::working_sets`].
    /// Within a pass, the tensors are used in file order. For OLMoE, the order of the compute graph
    /// changes the result by less than 1 %. Rows of embedding tables are ignored, because it's
    /// unknown which ones they were, and they are small.
    pub fn predicted_reads(
        &self,
        cache_sizes: &[u64],
        folio_bytes: Option<u64>,
    ) -> Vec<PredictedReads> {
        let blocks = self.blocks(folio_bytes);
        // For each block, the latest pass that used it, as in `working_sets`. For each pass, the
        // size of all blocks that no later pass has used.
        let (mut last_uses, mut recent) = (vec![0; blocks.len()], vec![0; self.passes.len() + 1]);
        let empty = |cache_bytes: &u64| PredictedReads {
            cache_bytes: *cache_bytes,
            passes: 0,
            read_bytes: 0,
        };
        let mut results: Vec<PredictedReads> = cache_sizes.iter().map(empty).collect();
        let mut used = vec![false; self.slices()];
        let mut seen_bytes = 0;
        for (now, pass) in (1..).zip(&self.passes) {
            used.fill(false);
            self.for_each_used_slice(pass, |slices| used[slices].fill(true));
            // For each number of cache sizes, the bytes that exactly these caches have to read.
            let mut missing = vec![0; cache_sizes.len() + 1];
            // For each earlier pass, the size of the blocks that it used last and that this pass
            // has skipped.
            let mut skipped = vec![0; now];
            let was_full = cache_sizes.partition_point(|size| *size <= seen_bytes);
            for (block, last_use) in blocks.iter().zip(&mut last_uses) {
                if !used[block.slices.clone()].contains(&true) {
                    skipped[*last_use] += block.bytes;
                    continue;
                }
                let too_small = match *last_use {
                    0 => {
                        seen_bytes += block.bytes;
                        cache_sizes.len()
                    }
                    last_use => {
                        // Everything that was used since then, including this block. Of the blocks
                        // with the same last use, only those that follow in the file were used
                        // after this one.
                        let used_since: u64 = recent[last_use..=now].iter().sum();
                        let needed = used_since - skipped[last_use];
                        recent[last_use] -= block.bytes;
                        cache_sizes.partition_point(|size| *size < needed)
                    }
                };
                missing[too_small] += block.bytes;
                recent[now] += block.bytes;
                *last_use = now;
            }
            // Only count passes that began with a full cache, because it's unknown what was in it
            // before the run.
            for (cache, result) in results.iter_mut().enumerate().take(was_full) {
                result.passes += 1;
                result.read_bytes += missing[cache + 1..].iter().sum::<u64>();
            }
        }
        results
    }

    fn slices(&self) -> usize {
        self.layout.tensors.iter().map(slice_count).sum()
    }

    /// Calls `visit` with ranges of slices that the pass used. A slice that several of its parts
    /// used can be in more than one range. Tensors without elements are left out, because reading
    /// them doesn't need the folio that contains their offset.
    fn for_each_used_slice(&self, parts: &Parts, mut visit: impl FnMut(Range<usize>)) {
        for (graph, end) in parts {
            let mut first = 0;
            for (tensor, layout) in self.layout.tensors.iter().enumerate() {
                let slices = slice_count(layout);
                let access = match layout.slice_bytes {
                    0 => 0,
                    _ => graph.access(tensor) & WITHOUT_GPU,
                };
                if access & WHOLE != 0 {
                    visit(first..first + slices);
                } else if access & EXPERTS != 0 {
                    let experts = self.layout.set_bits(layout, &end.experts);
                    for (slice, _) in (first..first + slices)
                        .zip(0..)
                        .filter(|(_, expert)| has_expert(experts, *expert))
                    {
                        visit(slice..slice + 1);
                    }
                }
                first += slices;
            }
        }
    }

    fn tables(&self) -> Vec<Table<'_>> {
        let mut tables = Vec::new();
        let mut first = 0;
        for (tensor, layout) in self.layout.tensors.iter().enumerate() {
            let slices = first..first + slice_count(layout);
            first = slices.end;
            let reads_rows = |graph: &Graph| graph.access(tensor) & ROWS & WITHOUT_GPU != 0;
            let mut parts = self.passes.iter().flatten();
            if parts.any(|(graph, _)| reads_rows(graph)) {
                let mut bytes_before = vec![0];
                let mut bytes = 0_u64;
                for parts in &self.passes {
                    for (graph, end) in parts.iter().filter(|(graph, _)| reads_rows(graph)) {
                        let rows = rows_of(graph, end, tensor);
                        bytes = bytes.saturating_add(row_bytes(layout, rows));
                    }
                    bytes_before.push(bytes);
                }
                tables.push(Table {
                    layout,
                    slices,
                    bytes_before,
                });
            }
        }
        tables
    }

    /// Divides the model into blocks, which are listed in file order.
    fn blocks(&self, folio_bytes: Option<u64>) -> Vec<Block> {
        let slices = self.layout.tensors.iter().flat_map(|tensor| {
            let start = move |expert| tensor.start + expert * tensor.slice_bytes;
            (0..tensor.experts).map(move |expert| (tensor, start(expert)))
        });
        let Some(folio_bytes) = folio_bytes else {
            let blocks = slices.enumerate().map(|(slice, (tensor, _))| Block {
                bytes: tensor.slice_bytes,
                slices: slice..slice + 1,
            });
            return blocks.collect();
        };
        let mut runs: Vec<Folios> = Vec::new();
        for (slice, (tensor, start)) in slices.enumerate() {
            let file = tensor.file;
            let start = start - u64::from(file.0) * self.layout.page_bytes;
            let end = start + tensor.slice_bytes;
            let mut numbers = start / folio_bytes..end.div_ceil(folio_bytes);
            if let Some(last) = runs.last_mut()
                && last.file == file
                && last.numbers.contains(&numbers.start)
            {
                // This slice begins in the folio in which the previous one ends.
                numbers.start += 1;
                if last.numbers.start + 1 == last.numbers.end {
                    last.slices.end = slice + 1;
                } else {
                    last.numbers.end -= 1;
                    let shared = Folios {
                        file,
                        numbers: last.numbers.end..numbers.start,
                        slices: slice - 1..slice + 1,
                    };
                    runs.push(shared);
                }
            }
            if !numbers.is_empty() {
                runs.push(Folios {
                    file,
                    numbers,
                    slices: slice..slice + 1,
                });
            }
        }
        let blocks = runs.into_iter().map(|run| {
            // The last folio ends with the file.
            let file_bytes = u64::from(run.file.1 - run.file.0) * self.layout.page_bytes;
            let end = (run.numbers.end * folio_bytes).min(file_bytes);
            Block {
                bytes: end - run.numbers.start * folio_bytes,
                slices: run.slices,
            }
        });
        blocks.collect()
    }
}

impl Table<'_> {
    /// Size of the rows that the latest passes looked up, as if no row was looked up twice. If they
    /// also read slices of the same tensor, that part has already been counted and is subtracted.
    fn additional_bytes(&self, passes: Range<usize>, last_uses: &[usize]) -> u64 {
        let bytes = self.bytes_before[passes.end] - self.bytes_before[passes.start];
        let last_uses = last_uses[self.slices.clone()].iter();
        let slices = last_uses.filter(|last_use| **last_use > passes.start);
        let counted_bytes = slices.map(|_| self.layout.slice_bytes).sum();
        let bytes = bytes.min(self.layout.size_bytes);
        bytes.saturating_sub(counted_bytes)
    }
}

fn slice_count(tensor: &TensorLayout) -> usize {
    usize::try_from(tensor.experts).unwrap_or(usize::MAX)
}
