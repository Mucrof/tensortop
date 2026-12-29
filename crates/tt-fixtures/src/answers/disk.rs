//! What was read from disk and evicted.

use std::collections::{BTreeMap, BTreeSet};

use super::memory::pages_of;
use super::passes::{self, RecordedPass};
use super::query::{Page, Piece, TensorQuery};
use super::usage::combined_usage;
use crate::DiskTraffic;
use crate::event::{DiskInterval, Event, Location};

/// The intervals that were reported for this model.
pub(super) fn intervals(lines: &[Event], model: u32) -> Vec<&DiskInterval> {
    lines
        .iter()
        .filter_map(|event| match event {
            Event::Disk(disk) if disk.model == model => Some(disk),
            _ => None,
        })
        .collect()
}

/// Sums up the traffic of these intervals. Returns None if the query is about a part of a tensor
/// whose pages aren't listed, because it's unknown which of its rows were read or evicted.
pub(super) fn traffic(
    lines: &[Event],
    queries: &[TensorQuery],
    intervals: &[&DiskInterval],
) -> Option<DiskTraffic> {
    let mut sum = DiskTraffic::default();
    let mut look_ups = UnmatchedLookups::default();
    for interval in intervals {
        let mut moved = DiskTraffic::default();
        let read = interval.read.iter().chain(&interval.direct);
        let read: BTreeSet<Page> = read.flat_map(pages_of).collect();
        let evicted: BTreeSet<Page> = interval.evicted.iter().flat_map(pages_of).collect();
        // All passes that ran in this interval, because it's unknown for which of them a page was
        // read.
        let passes: Vec<RecordedPass> = passes::all(lines)
            .into_iter()
            .filter(|pass| pass.graph.model == interval.model)
            .filter(|pass| interval.calls.contains(&pass.begin.call))
            .collect();
        for query in queries {
            let in_pages = |pages: &BTreeSet<Page>, piece: &Piece| -> u64 {
                let piece_pages = query.pages(piece).into_iter();
                piece_pages
                    .filter(|(page, _)| pages.contains(page))
                    .map(|(_, bytes)| bytes)
                    .sum()
            };
            let mut read_bytes: u64 = query
                .pieces
                .iter()
                .map(|piece| in_pages(&read, piece))
                .sum();
            let mut evicted_bytes: u64 = query
                .pieces
                .iter()
                .map(|piece| in_pages(&evicted, piece))
                .sum();
            // It's unknown which pages these were.
            let mut counted_bytes = 0;
            for (tensor, read, evicted) in &interval.tables {
                if *tensor == query.index && (*read, *evicted) != (0, 0) {
                    if !query.is_whole() {
                        return None;
                    }
                    counted_bytes += read;
                    evicted_bytes += evicted;
                }
            }
            for (tensor, bytes) in &interval.direct_tables {
                if *tensor == query.index {
                    if !query.is_whole() {
                        return None;
                    }
                    counted_bytes += bytes;
                }
            }
            read_bytes += counted_bytes;
            let used = combined_usage(query, &passes, Some(Location::File));
            let whole = used.pieces.iter().map(|piece| piece.size()).sum::<u64>() == query.bytes();
            let used_bytes = if whole {
                read_bytes
            } else {
                let pieces: u64 = used.pieces.iter().map(|piece| in_pages(&read, piece)).sum();
                pieces + look_ups.take(query, &passes, read_bytes)
            };
            // Some of the experts or rows that were used are unknown, or used pieces may be in
            // pages that were only reported as a total.
            let is_open = used.unobserved_bytes > 0
                || used.possible_bytes > 0
                || (counted_bytes > 0 && !used.pieces.is_empty());
            moved.used_bytes += used_bytes;
            moved.at_least |= is_open && used_bytes < read_bytes;
            moved.read_bytes += read_bytes;
            moved.evicted_bytes += evicted_bytes;
        }
        sum.uncertain |= interval.uncertain && moved != DiskTraffic::default();
        sum.read_bytes += moved.read_bytes;
        sum.used_bytes += moved.used_bytes;
        sum.at_least |= moved.at_least;
        sum.evicted_bytes += moved.evicted_bytes;
    }
    Some(sum)
}

/// Size of the rows that were looked up but not yet matched with bytes read from disk, by tensor
/// and compute call. A long pass can read in several intervals, but it looked up each of its rows
/// only once.
#[derive(Default)]
struct UnmatchedLookups(BTreeMap<(usize, u64), u64>);

impl UnmatchedLookups {
    /// Returns how many of these bytes can be rows that one of the passes looked up in the file.
    fn take(&mut self, query: &TensorQuery, passes: &[RecordedPass], read_bytes: u64) -> u64 {
        let mut taken_bytes = 0;
        for pass in passes {
            let rows_bytes = combined_usage(query, &[*pass], Some(Location::File)).rows_bytes;
            let call = pass.begin.call;
            let remaining_bytes = self.0.entry((query.index, call)).or_insert(rows_bytes);
            let bytes = (*remaining_bytes).min(read_bytes - taken_bytes);
            *remaining_bytes -= bytes;
            taken_bytes += bytes;
        }
        taken_bytes
    }
}
