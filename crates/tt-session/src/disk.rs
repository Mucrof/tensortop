//! What came from the disk, and what left RAM.

use std::collections::BTreeMap;

use crate::list::{EXPERTS, List, ROWS, WHOLE, at};
use crate::loaded::Loaded;
use crate::passes::{End, Record};
use crate::periods::{PassOf, Period};
use crate::places::{Asked, OfTensor, seen_bytes, seen_parts};
use crate::ram::bytes_in;
use crate::used::{row_bytes, rows_of};
use crate::{FromDisk, Home, Time};

/// The bytes of the rows that a pass looked up and that no byte from the disk was counted for yet.
/// A long pass can read in several periods, but it looked up each of its rows once.
type Rows = BTreeMap<(usize, PassOf), u64>;

impl Loaded {
    /// What some passes read. A period that several of them share counts once. None when a period of
    /// one of them is not known.
    pub(crate) fn disk(&self, run: &[u64], asked: &Asked) -> Option<FromDisk> {
        let mut periods: BTreeMap<u64, &Period> = BTreeMap::new();
        for no in run {
            let pass = PassOf {
                stream: self.main,
                no: *no,
            };
            let (first, last) = self.passes()?.get(*no)?.periods?;
            let own = self.periods.between(first, last)?;
            periods.extend(own.filter(|(_, period)| period.passes.contains(&pass)));
        }
        self.moved(periods.into_values(), asked)
    }

    /// What was read between a pass and the next one, or before the first one.
    pub(crate) fn read_afterwards(&self, pass: Option<u64>, asked: &Asked) -> Option<FromDisk> {
        let passes = self.passes();
        let get = |no: u64| passes.and_then(|passes| passes.get(no));
        let next = match pass {
            Some(no) => get(no + 1),
            None => passes.and_then(|passes| passes.first()),
        };
        let pass = pass.and_then(get);
        let line = pass.map_or(0, |pass| pass.line);
        if line < self.forgotten {
            return None;
        }
        let began = |pass: &Record| -> Time { pass.pass.began };
        let between = self.periods.ended(pass.map(began), next.map(began));
        let is_between = |period: &&Period| {
            let of_main = |of: &PassOf| of.stream == self.main;
            period.line > line && !period.passes.iter().any(of_main)
        };
        let mut periods = between.filter(is_between).peekable();
        periods.peek()?;
        self.moved(periods, asked)
    }

    /// What moved in some periods. None when only bytes of some pages are known, and the question is
    /// about a part of them.
    fn moved<'a>(
        &'a self,
        periods: impl Iterator<Item = &'a Period>,
        asked: &Asked,
    ) -> Option<FromDisk> {
        let mut sum = FromDisk::default();
        let mut rows = Rows::new();
        for period in periods.filter(|period| !period.is_quiet()) {
            let mut has_moved = false;
            for tensor in asked.tensors(&self.places) {
                let whole = || tensor.parts.iter().map(|part| (part.start, part.end));
                let mut read = self.listed(&period.read, &tensor, whole());
                let mut gone = self.listed(&period.gone, &tensor, whole());
                let table = period
                    .tables
                    .binary_search_by_key(&tensor.no, |table| table.tensor);
                if let Some(table) = table.ok().and_then(|table| period.tables.get(table)) {
                    if !tensor.is_whole() {
                        return None;
                    }
                    read += table.read_bytes;
                    gone += table.gone_bytes;
                }
                has_moved |= read > 0 || gone > 0;
                let used = if read > 0 {
                    self.used_of_read(period, &tensor, read, &mut rows)
                } else {
                    0
                };
                sum.read_bytes = sum.read_bytes.saturating_add(read);
                sum.used_bytes = sum.used_bytes.saturating_add(used);
                sum.dropped_bytes = sum.dropped_bytes.saturating_add(gone);
            }
            sum.uncertain |= period.uncertain && has_moved;
        }
        Some(sum)
    }

    /// How many bytes of a tensor lie in some pages of a period.
    fn listed(
        &self,
        pages: &[(u32, u32)],
        tensor: &OfTensor,
        parts: impl Iterator<Item = (u64, u64)>,
    ) -> u64 {
        if pages.is_empty() {
            return 0;
        }
        let start = tensor.place.start;
        let bytes = |(from, to)| bytes_in(pages, self.places.page_bytes, start + from, start + to);
        parts.map(bytes).sum()
    }

    /// How many of the bytes that were read any pass of the period used. Nobody knows for which of
    /// them a page was read.
    fn used_of_read(&self, period: &Period, tensor: &OfTensor, read: u64, rows: &mut Rows) -> u64 {
        let mut seen: Vec<u64> = Vec::new();
        for (_, list, end) in self.ended_in(period) {
            let ways = list.ways(tensor.no) & at(Home::File);
            if ways & WHOLE != 0 {
                return read;
            }
            if ways & EXPERTS != 0 {
                let of_pass = self.places.of_set(tensor.place, &end.seen);
                seen.resize(of_pass.len(), 0);
                for (all, seen) in seen.iter_mut().zip(of_pass) {
                    *all |= seen;
                }
            }
        }
        if !seen.is_empty() && seen_bytes(tensor, &seen) == tensor.bytes {
            return read;
        }
        let mut used = 0;
        seen_parts(tensor, &seen, |from, to| {
            used += self.listed(&period.read, tensor, std::iter::once((from, to)));
        });
        if !tensor.is_whole() {
            return used;
        }
        for (pass, list, end) in self.ended_in(period) {
            if list.ways(tensor.no) & at(Home::File) & ROWS == 0 {
                continue;
            }
            let left = rows
                .entry((tensor.no, pass))
                .or_insert_with(|| row_bytes(tensor, rows_of(list, end, tensor.no)));
            let bytes = (*left).min(read - used);
            *left -= bytes;
            used += bytes;
        }
        used
    }

    /// The passes of a period that have ended.
    fn ended_in(&self, period: &Period) -> impl Iterator<Item = (PassOf, &List, &End)> {
        period.passes.iter().filter_map(|of| {
            let pass = self.streams.get(of.stream)?.passes.get(of.no)?;
            Some((*of, self.lists.get(pass.list)?, pass.end.as_ref()?))
        })
    }
}
