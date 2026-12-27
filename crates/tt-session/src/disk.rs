//! Computes how much was read from disk or evicted, and how much of it was used.

use std::borrow::Cow;
use std::collections::BTreeMap;

use crate::list::{EXPERTS, List, ROWS, WHOLE, at};
use crate::loaded::Loaded;
use crate::passes::{End, Record};
use crate::periods::{PassOf, Period};
use crate::places::{Asked, OfTensor, all_ones, seen_bytes, seen_parts};
use crate::ram::Listed;
use crate::used::{row_bytes, rows_of};
use crate::{Amount, FromDisk, Home, OfNoPiece, PassEnd, Time};

/// For each embedding table and pass: the size of the looked-up rows for which no bytes read from
/// disk have been counted yet. A long pass can read in several intervals, but each of its rows must
/// only count once.
type Rows = BTreeMap<(usize, PassOf), u64>;

/// The bytes of a tensor that were read from disk in one interval.
struct Came<'a, 'b> {
    all: u64,
    /// How many of them are in unlisted pages.
    counted: u64,
    listed: &'a mut Listed<'b>,
}

/// Adds up the reads that can't be assigned to a piece of the model.
fn of_no_piece<'a>(periods: impl Iterator<Item = &'a Period>) -> OfNoPiece {
    let mut sum = OfNoPiece::default();
    for period in periods {
        sum.again_bytes = sum.again_bytes.saturating_add(period.again_bytes);
        sum.other_bytes = sum.other_bytes.saturating_add(period.other_bytes);
    }
    sum
}

impl Loaded {
    /// Returns what some passes read from disk. An interval that several of them share counts once.
    /// `None` if any of them has no intervals or if some have been dropped.
    pub(crate) fn disk(&self, run: &[u64], asked: &Asked) -> Option<FromDisk> {
        let moved = if let [pass] = run {
            self.moved(self.periods_of(*pass)?.map(|(_, period)| period), asked)
        } else {
            let mut periods: BTreeMap<u64, &Period> = BTreeMap::new();
            for pass in run {
                periods.extend(self.periods_of(*pass)?);
            }
            self.moved(periods.into_values(), asked)
        };
        let mut passes = run.iter().filter_map(|no| self.passes()?.get(*no));
        Some(FromDisk {
            so_far: passes.any(|pass| self.is_told_so_far(pass)),
            ..moved?
        })
    }

    /// Returns what a pass read from disk that can't be assigned to a piece of the model. `None` if
    /// it has no intervals or if some have been dropped.
    pub(crate) fn read_of_no_piece(&self, no: u64) -> Option<OfNoPiece> {
        Some(OfNoPiece {
            so_far: self.is_told_so_far(self.passes()?.get(no)?),
            ..of_no_piece(self.periods_of(no)?.map(|(_, period)| period))
        })
    }

    /// Returns the intervals of a pass with their numbers. `None` if there are none or if some have
    /// been dropped.
    fn periods_of(&self, no: u64) -> Option<impl Iterator<Item = (u64, &Period)>> {
        let pass = PassOf {
            stream: self.main,
            no,
        };
        let (first, last) = self.passes()?.get(no)?.periods?;
        let all = self.periods.between(first, last)?;
        Some(all.filter(move |(_, period)| period.passes.contains(&pass)))
    }

    /// Whether more intervals of a pass may follow, because it's still running or because the last
    /// interval ended before the pass did.
    fn is_told_so_far(&self, pass: &Record) -> bool {
        let ended = match pass.pass.end {
            PassEnd::Running => return true,
            // It's unknown when such a pass ended. The start of the next pass can't be used
            // instead, because the last interval may end slightly before that.
            PassEnd::BrokenOff => return false,
            PassEnd::Took { ns } => pass.pass.began.0.saturating_add(ns),
        };
        let last = pass.periods.and_then(|(_, last)| self.periods.get(last));
        last.is_none_or(|last| last.at.0 < ended)
    }

    /// Returns what was read between a pass and the next one, or before the first pass.
    pub(crate) fn read_afterwards(&self, pass: Option<u64>, asked: &Asked) -> Option<FromDisk> {
        self.moved(self.periods_behind(pass)?, asked)
    }

    /// Returns what was read in the same time that can't be assigned to a piece of the model.
    pub(crate) fn read_of_no_piece_afterwards(&self, pass: Option<u64>) -> Option<OfNoPiece> {
        self.periods_behind(pass).map(of_no_piece)
    }

    /// Returns the intervals between a pass and the next one, or before the first pass. `None` if
    /// there are none or if some have been dropped.
    fn periods_behind(&self, pass: Option<u64>) -> Option<impl Iterator<Item = &Period>> {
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
        let is_between = move |period: &&Period| {
            let of_main = |of: &PassOf| of.stream == self.main;
            period.line > line && !period.passes.iter().any(of_main)
        };
        let mut periods = between.filter(is_between).peekable();
        periods.peek()?;
        Some(periods)
    }

    /// Adds up what was read and evicted in some intervals. `None` if the query is about a part of
    /// a tensor for which only the total is known.
    fn moved<'a>(
        &'a self,
        periods: impl Iterator<Item = &'a Period>,
        asked: &Asked,
    ) -> Option<FromDisk> {
        let mut sum = FromDisk::default();
        let (mut used_bytes, mut may_be_more) = (0u64, false);
        let mut rows = Rows::new();
        for period in periods.filter(|period| !period.is_quiet()) {
            let mut has_moved = false;
            let mut all_read = Listed::new(&period.read, self.places.page_bytes);
            let mut all_gone = Listed::new(&period.gone, self.places.page_bytes);
            for tensor in asked.tensors(&self.places) {
                let from = tensor.place.start;
                let (mut read, mut gone, mut counted) = (0, 0, 0);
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
                    counted = table.read_bytes;
                    read += counted;
                    gone += table.gone_bytes;
                }
                has_moved |= read > 0 || gone > 0;
                if read > 0 {
                    let read = Came {
                        all: read,
                        counted,
                        listed: &mut all_read,
                    };
                    let used = self.used_of_read(period, &tensor, read, &mut rows);
                    used_bytes = used_bytes.saturating_add(used.bytes());
                    may_be_more |= matches!(used, Amount::AtLeast(_));
                }
                sum.read_bytes = sum.read_bytes.saturating_add(read);
                sum.dropped_bytes = sum.dropped_bytes.saturating_add(gone);
            }
            sum.uncertain |= period.uncertain && has_moved;
        }
        sum.used = Amount::known(used_bytes, may_be_more);
        Some(sum)
    }

    /// Returns how many of the bytes that were read in an interval were used by any of its passes.
    /// If there are several, it's unknown which of them caused a read.
    fn used_of_read(
        &self,
        period: &Period,
        tensor: &OfTensor,
        read: Came,
        rows: &mut Rows,
    ) -> Amount {
        // There is almost always just one pass, so don't copy its bits unless necessary.
        let mut seen: Cow<[u64]> = Cow::Borrowed(&[]);
        let mut may_be_more = false;
        for (_, list, end) in self.passes_in(period) {
            let ways = list.ways(tensor.no) & at(Home::File);
            let Some(end) = end else {
                may_be_more |= ways != 0;
                continue;
            };
            if ways & WHOLE != 0 {
                return Amount::Exactly(read.all);
            }
            if ways & ROWS != 0 {
                may_be_more |= !tensor.is_whole() && rows_of(list, end, tensor.no) > 0;
            }
            if ways & EXPERTS != 0 {
                may_be_more |= end.reason(tensor.place.set).is_some();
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
            return Amount::Exactly(read.all);
        }
        // It's unknown which experts the bytes in unlisted pages belong to.
        may_be_more |= read.counted > 0 && all_ones(&seen) > 0;
        let from = tensor.place.start;
        let mut used = 0;
        seen_parts(tensor, &seen, |start, end| {
            used += read.listed.bytes(from + start, from + end);
        });
        for (pass, list, end) in self.passes_in(period) {
            let by_row = list.ways(tensor.no) & at(Home::File) & ROWS != 0;
            let Some(end) = end.filter(|_| by_row && tensor.is_whole()) else {
                continue;
            };
            let left = rows
                .entry((tensor.no, pass))
                .or_insert_with(|| row_bytes(tensor, rows_of(list, end, tensor.no)));
            let bytes = (*left).min(read.all - used);
            *left -= bytes;
            used += bytes;
        }
        Amount::known(used, may_be_more && used < read.all)
    }

    /// Returns the passes of an interval, each with its graph and the data from its end event. The
    /// latter is `None` if there was no such event.
    fn passes_in(&self, period: &Period) -> impl Iterator<Item = (PassOf, &List, Option<&End>)> {
        period.passes.iter().filter_map(|of| {
            let pass = self.streams.get(of.stream)?.passes.get(of.no)?;
            Some((*of, self.lists.get(pass.list)?, pass.end.as_ref()))
        })
    }
}
