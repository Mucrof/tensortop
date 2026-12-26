//! What came from the disk, and what left RAM.

use std::collections::{BTreeMap, BTreeSet};

use super::asked::{Asked, Page, Piece};
use super::memory::pages_in;
use super::passes::{self, Seen};
use super::used::use_of;
use crate::Traffic;
use crate::story::{Disk, Event, Home};

/// The periods in which somebody watched the files of this model.
pub(super) fn periods(lines: &[Event], model: u32) -> Vec<&Disk> {
    lines
        .iter()
        .filter_map(|event| match event {
            Event::Disk(disk) if disk.model == model => Some(disk),
            _ => None,
        })
        .collect()
}

/// What moved in these periods, all of them together. None when nobody says which rows of a table
/// moved and the question is about some of them.
pub(super) fn traffic(lines: &[Event], question: &[Asked], periods: &[&Disk]) -> Option<Traffic> {
    let mut sum = Traffic::default();
    let mut look_ups = LookUps::default();
    for period in periods {
        let mut moved = Traffic::default();
        let read: BTreeSet<Page> = period.read.iter().flat_map(pages_in).collect();
        let gone: BTreeSet<Page> = period.gone.iter().flat_map(pages_in).collect();
        // All passes that ran in this period, because nobody knows for which of them a page was
        // read.
        let passes: Vec<Seen> = passes::all(lines)
            .into_iter()
            .filter(|pass| pass.list.model == period.model)
            .filter(|pass| period.calls.contains(&pass.begin.call))
            .collect();
        for asked in question {
            let in_pages = |pages: &BTreeSet<Page>, piece: &Piece| -> u64 {
                let held = asked.pages(piece).into_iter();
                held.filter(|(page, _)| pages.contains(page))
                    .map(|(_, bytes)| bytes)
                    .sum()
            };
            let mut read_bytes: u64 = asked
                .pieces
                .iter()
                .map(|piece| in_pages(&read, piece))
                .sum();
            let mut gone_bytes: u64 = asked
                .pieces
                .iter()
                .map(|piece| in_pages(&gone, piece))
                .sum();
            // Of these pages nobody says which they were.
            let mut counted_bytes = 0;
            for (tensor, read, gone) in &period.tables {
                if *tensor == asked.number && (*read, *gone) != (0, 0) {
                    if !asked.is_whole() {
                        return None;
                    }
                    counted_bytes += read;
                    gone_bytes += gone;
                }
            }
            read_bytes += counted_bytes;
            let used = use_of(asked, &passes, Some(Home::File));
            let whole = used.pieces.iter().map(|piece| piece.size()).sum::<u64>() == asked.bytes();
            let used_bytes = if whole {
                read_bytes
            } else {
                let pieces: u64 = used.pieces.iter().map(|piece| in_pages(&read, piece)).sum();
                pieces + look_ups.take(asked, &passes, read_bytes)
            };
            // Experts or rows that somebody used and nobody saw. And of an expert that was seen, the
            // pages that are only counted.
            let is_open = used.unseen_bytes > 0
                || used.perhaps_bytes > 0
                || (counted_bytes > 0 && !used.pieces.is_empty());
            moved.used_bytes += used_bytes;
            moved.at_least |= is_open && used_bytes < read_bytes;
            moved.read_bytes += read_bytes;
            moved.dropped_bytes += gone_bytes;
        }
        sum.uncertain |= period.uncertain && moved != Traffic::default();
        sum.read_bytes += moved.read_bytes;
        sum.used_bytes += moved.used_bytes;
        sum.at_least |= moved.at_least;
        sum.dropped_bytes += moved.dropped_bytes;
    }
    Some(sum)
}

/// The rows that were looked up and that no byte from the disk was counted for yet, by tensor and
/// compute call. A long pass can read in several periods, but it looked up each of its rows once.
#[derive(Default)]
struct LookUps(BTreeMap<(usize, u64), u64>);

impl LookUps {
    /// So many of these bytes can be rows that one of these passes looked up at the file.
    fn take(&mut self, asked: &Asked, passes: &[Seen], read_bytes: u64) -> u64 {
        let mut taken_bytes = 0;
        for pass in passes {
            let rows_bytes = use_of(asked, &[*pass], Some(Home::File)).rows_bytes;
            let call = pass.begin.call;
            let left_bytes = self.0.entry((asked.number, call)).or_insert(rows_bytes);
            let bytes = (*left_bytes).min(read_bytes - taken_bytes);
            *left_bytes -= bytes;
            taken_bytes += bytes;
        }
        taken_bytes
    }
}
