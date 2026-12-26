//! What came from the disk, and what left RAM.

use std::borrow::Cow;
use std::collections::BTreeMap;

use crate::list::{EXPERTS, List, ROWS, WHOLE, at};
use crate::loaded::Loaded;
use crate::passes::{End, Record};
use crate::periods::{PassOf, Period};
use crate::places::{Asked, OfTensor, seen_bytes, seen_parts};
use crate::ram::Listed;
use crate::used::{row_bytes, rows_of};
use crate::{FromDisk, Home, Time};

/// The bytes of the rows that a pass looked up and that no byte from the disk was counted for yet.
/// A long pass can read in several periods, but it looked up each of its rows once.
type Rows = BTreeMap<(usize, PassOf), u64>;

impl Loaded {
    /// What some passes read. A period that several of them share counts once. None when a period of
    /// one of them is not known.
    pub(crate) fn disk(&self, run: &[u64], asked: &Asked) -> Option<FromDisk> {
        let own = |no: u64| {
            let pass = PassOf {
                stream: self.main,
                no,
            };
            let (first, last) = self.passes()?.get(no)?.periods?;
            let own = self.periods.between(first, last)?;
            Some(own.filter(move |(_, period)| period.passes.contains(&pass)))
        };
        if let [pass] = run {
            return self.moved(own(*pass)?.map(|(_, period)| period), asked);
        }
        let mut periods: BTreeMap<u64, &Period> = BTreeMap::new();
        for pass in run {
            periods.extend(own(*pass)?);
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
            let mut all_read = Listed::new(&period.read, self.places.page_bytes);
            let mut all_gone = Listed::new(&period.gone, self.places.page_bytes);
            for tensor in asked.tensors(&self.places) {
                let from = tensor.place.start;
                let (mut read, mut gone) = (0, 0);
                for part in tensor.parts {
                    read += all_read.bytes(from + part.start, from + part.end);
                    gone += all_gone.bytes(from + part.start, from + part.end);
                }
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
                    self.used_of_read(period, &tensor, read, &mut all_read, &mut rows)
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

    /// How many of the bytes that were read any pass of the period used. Nobody knows for which of
    /// them a page was read.
    fn used_of_read(
        &self,
        period: &Period,
        tensor: &OfTensor,
        read: u64,
        all_read: &mut Listed,
        rows: &mut Rows,
    ) -> u64 {
        // Nearly always there is one pass.
        let mut seen: Cow<[u64]> = Cow::Borrowed(&[]);
        for (_, list, end) in self.ended_in(period) {
            let ways = list.ways(tensor.no) & at(Home::File);
            if ways & WHOLE != 0 {
                return read;
            }
            if ways & EXPERTS != 0 {
                let of_pass = self.places.of_set(tensor.place, &end.seen);
                if seen.is_empty() {
                    seen = Cow::Borrowed(of_pass);
                    continue;
                }
                for (all, seen) in seen.to_mut().iter_mut().zip(of_pass) {
                    *all |= seen;
                }
            }
        }
        if !seen.is_empty() && seen_bytes(tensor, &seen) == tensor.bytes {
            return read;
        }
        let mut used = 0;
        seen_parts(tensor, &seen, |start, end| {
            used += all_read.bytes(tensor.place.start + start, tensor.place.start + end);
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
