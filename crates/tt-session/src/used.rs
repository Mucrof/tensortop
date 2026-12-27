//! Computes what one or more passes used.

use crate::list::{EXPERTS, List, ROWS, WHOLE, at};
use crate::loaded::Loaded;
use crate::passes::{End, Of, Record, Together};
use crate::past::Line;
use crate::places::{Asked, OfTensor, all_ones, seen_bytes, seen_parts};
use crate::ram::pages_in;
use crate::{Amount, Home, PassNo, Reason, Use, Uses, WorkingSet};

static NOT_ENDED: Reason = Reason::NotEnded;
static ROWS_ARE_TEXT: Reason = Reason::RowsAreText;

const ALL_HOMES: u16 = WHOLE | ROWS | EXPERTS;

impl Loaded {
    /// Returns the bytes of a tensor that a pass definitely used, and why it may have used more.
    fn used_of<'a>(&self, pass: &'a Record, asked: &OfTensor) -> (u64, Option<&'a Reason>) {
        let Some(list) = self.lists.get(pass.list) else {
            return (0, None);
        };
        let ways = list.ways(asked.no);
        if ways == 0 {
            return (0, None);
        }
        let Some(end) = &pass.end else {
            return (0, Some(&NOT_ENDED));
        };
        if ways & WHOLE != 0 {
            return (asked.bytes, None);
        }
        if ways & ROWS != 0 {
            let rows = rows_of(list, end, asked.no);
            return match rows {
                0 => (0, None),
                _ if asked.is_whole() => (row_bytes(asked, rows), None),
                _ => (0, Some(&ROWS_ARE_TEXT)),
            };
        }
        let mut sure = seen_bytes(asked, self.places.of_set(asked.place, &end.seen));
        let Some(reason) = end.reason(asked.place.set) else {
            return (sure, None);
        };
        let per_token = u64::from(list.per_token(asked.place.set));
        if asked.is_whole() && per_token > 0 {
            // Every token uses this many experts, and they all have the same size.
            sure = sure.max(per_token * asked.place.slice_bytes);
            if pass.pass.tokens == 1 {
                return (sure, None);
            }
        }
        (sure, (sure < asked.bytes).then_some(reason))
    }

    pub(crate) fn used(&self, pass: &Record, asked: &Asked) -> Use {
        let (mut sum, mut why) = (0, None);
        for tensor in asked.tensors(&self.places) {
            let (sure, doubt) = self.used_of(pass, &tensor);
            sum += sure;
            why = why.or(doubt);
        }
        match (sum, why) {
            (0, None) => Use::No,
            (0, Some(reason)) => Use::Unknown(reason.clone()),
            (bytes, doubt) => Use::Yes(Amount::known(bytes, doubt.is_some())),
        }
    }

    /// Whether any of these passes may have used one of the tensors, according to their summary.
    /// This can be true even if none of them did.
    fn may_have_used<'a>(&'a self, passes: &Together, tensors: &mut OneOfEach<'a>) -> bool {
        passes.lists.iter().any(|no| {
            tensors.of_list(self, *no).iter().any(|tensor| {
                let ways = self.lists.get(*no).map_or(0, |list| list.ways(tensor.no));
                let seen = self.places.of_set(tensor.place, &passes.seen);
                ways & (WHOLE | ROWS) != 0 || passes.is_unsure || seen_bytes(tensor, seen) > 0
            })
        })
    }

    pub(crate) fn uses(&self, run: &[u64], asked: &Asked) -> Uses {
        let mut uses = Uses::default();
        let Some(passes) = self.passes() else {
            return uses;
        };
        let mut tensors = OneOfEach::new(asked);
        passes.each(run, |of| {
            let pass = match of {
                Of::Several(passes) => return self.may_have_used(passes, &mut tensors),
                Of::One(pass) => pass,
            };
            let mut is_unknown = false;
            let is_used = tensors.of_list(self, pass.list).iter().any(|tensor| {
                let (sure, doubt) = self.used_of(pass, tensor);
                is_unknown |= doubt.is_some();
                sure > 0
            });
            uses.used += u32::from(is_used);
            uses.unknown += u32::from(is_unknown && !is_used);
            is_used
        });
        uses
    }

    /// Returns the latest pass up to `up_to` that definitely used any of the queried pieces.
    pub(crate) fn last_use(&self, up_to: u64, asked: &Asked) -> Option<PassNo> {
        let mut tensors = OneOfEach::new(asked);
        let last = self.passes()?.latest(up_to, |of| match of {
            Of::Several(passes) => self.may_have_used(passes, &mut tensors),
            Of::One(pass) => {
                let mut tensors = tensors.of_list(self, pass.list).iter();
                tensors.any(|tensor| self.used_of(pass, tensor).0 > 0)
            }
        })?;
        Some(PassNo(last + 1))
    }

    fn records(&self, run: &[u64]) -> impl Iterator<Item = &Record> {
        let passes = self.passes();
        run.iter().filter_map(move |no| passes?.get(*no))
    }

    // Queries about several passes.

    pub(crate) fn working_set(&self, run: &[u64], asked: &Asked, line: Option<Line>) -> WorkingSet {
        let shares = self.shares(run);
        let is_told = |line: &Line| self.told_units.is_some_and(|told| told <= *line);
        let line = line.filter(is_told);
        let (mut used_bytes, mut is_more) = (0, false);
        let (mut unit_pages, mut need_bytes) = (Vec::new(), 0);
        for tensor in asked.tensors(&self.places) {
            let all = self.read_by(&shares, &tensor, ALL_HOMES);
            used_bytes += all.bytes(&tensor);
            is_more |= all.is_more(&tensor);
            let Some(line) = line else { continue };
            for home in [
                Home::File,
                Home::Converted,
                Home::Copied,
                Home::Gpu,
                Home::Unknown,
            ] {
                if all.ways & at(home) == 0 {
                    continue;
                }
                let read = self.read_by(&shares, &tensor, at(home));
                let known = self.tensors.get(tensor.no);
                let own = known.and_then(|known| known.own.at(line));
                if home != Home::File || own.is_some_and(|own| own.is_counted) {
                    need_bytes += read.bytes(&tensor);
                    continue;
                }
                let mut add = |start, end| self.units(line, &tensor, start, end, &mut unit_pages);
                if read.is_whole {
                    tensor
                        .parts
                        .iter()
                        .for_each(|part| add(part.start, part.end));
                } else {
                    seen_parts(&tensor, &read.seen, add);
                    // It's unknown where the rows and the other experts are, so only count their
                    // size.
                    need_bytes += read.bytes(&tensor) - seen_bytes(&tensor, &read.seen);
                }
            }
        }
        WorkingSet {
            used: Amount::known(used_bytes, is_more),
            need_bytes: line.map(|_| pages_in(unit_pages) * self.places.page_bytes + need_bytes),
        }
    }

    /// Groups the passes of a run by compute graph.
    fn shares(&self, run: &[u64]) -> Vec<Share<'_>> {
        let mut shares: Vec<Share> = Vec::new();
        for pass in self.records(run) {
            let Some(list) = self.lists.get(pass.list) else {
                continue;
            };
            let known = shares
                .iter()
                .position(|share| std::ptr::eq(share.list, list));
            let known = known.unwrap_or_else(|| {
                shares.push(Share::new(list, self.places.words));
                shares.len() - 1
            });
            let share = &mut shares[known];
            let Some(end) = &pass.end else {
                share.has_open = true;
                continue;
            };
            share.has_ended = true;
            for (all, seen) in share.seen.iter_mut().zip(&end.seen) {
                *all |= seen;
            }
            for (all, rows) in share.rows.iter_mut().zip(&end.rows) {
                *all = all.saturating_add(*rows);
            }
            for (no, set) in self.places.sets.iter().enumerate() {
                if end.unsure.is_empty() || end.reason(Some(no)).is_none() {
                    continue;
                }
                let per_token = u64::from(list.per_token(Some(no)));
                let seen = end.seen.get(set.words.0..set.words.1).map_or(0, all_ones);
                let more = match pass.pass.tokens {
                    1 if per_token > 0 => per_token.saturating_sub(seen),
                    _ => u64::from(set.experts),
                };
                share
                    .unseen
                    .resize(self.places.sets.len(), Unseen::default());
                let unseen = &mut share.unseen[no];
                unseen.least = per_token;
                unseen.more = unseen.more.saturating_add(more);
            }
        }
        shares
    }

    /// Returns what several passes read of a tensor at the given locations.
    fn read_by(&self, shares: &[Share], tensor: &OfTensor, homes: u16) -> ReadBy {
        let mut read = ReadBy::default();
        for share in shares {
            let ways = share.list.ways(tensor.no) & homes;
            read.has_open |= ways != 0 && share.has_open;
            if !share.has_ended {
                continue;
            }
            read.ways |= ways;
            read.is_whole |= ways & WHOLE != 0;
            if ways & ROWS != 0 {
                let table = share.list.tables.binary_search(&tensor.no).ok();
                let rows = table.and_then(|table| share.rows.get(table));
                read.rows = read.rows.saturating_add(rows.copied().unwrap_or(0));
            }
            if ways & EXPERTS != 0 {
                let seen = self.places.of_set(tensor.place, &share.seen);
                read.seen.resize(seen.len(), 0);
                for (all, seen) in read.seen.iter_mut().zip(seen) {
                    *all |= seen;
                }
                let set = tensor.place.set.and_then(|set| share.unseen.get(set));
                let unseen = set.copied().unwrap_or_default();
                read.unseen.least = read.unseen.least.max(unseen.least);
                read.unseen.more = read.unseen.more.saturating_add(unseen.more);
            }
        }
        read
    }

    /// Adds the pages of all folios that contain these bytes of a tensor.
    fn units(
        &self,
        line: Line,
        tensor: &OfTensor,
        start: u64,
        end: u64,
        pages: &mut Vec<(u32, u32)>,
    ) {
        let (first, last) = tensor.place.file;
        let (from, to) = self.places.touched(tensor.place, start, end);
        self.ram.each(line, from, to, |run, _| {
            // Folios are aligned relative to the start of the file. The last one can extend past
            // the end of the file.
            let size = 1u64 << run.unit;
            let start = u64::from(run.first - first) / size * size;
            let end = u64::from(run.end - first).next_multiple_of(size);
            let page = |page: u64| u32::try_from(u64::from(first) + page).unwrap_or(last);
            pages.push((page(start), page(end).min(last)));
        });
    }
}

/// The queried tensors that a graph reads, without duplicates. An expert has slices in several
/// tensors. If they are all read in the same way, the first one is enough to tell whether the
/// expert was used. The tensors are cached, because consecutive passes almost always have the same
/// graph.
struct OneOfEach<'a> {
    asked: &'a Asked,
    list: Option<usize>,
    tensors: Vec<OfTensor<'a>>,
}

impl<'a> OneOfEach<'a> {
    fn new(asked: &'a Asked) -> OneOfEach<'a> {
        OneOfEach {
            asked,
            list: None,
            tensors: Vec::new(),
        }
    }

    fn of_list(&mut self, model: &'a Loaded, no: usize) -> &[OfTensor<'a>] {
        if self.list.replace(no) != Some(no) {
            let list = model.lists.get(no);
            let ways = |tensor: &OfTensor| list.map_or(0, |list| list.ways(tensor.no));
            let read = self.asked.tensors(&model.places);
            self.tensors.clear();
            self.tensors.extend(read.filter(|tensor| ways(tensor) != 0));
            self.tensors
                .dedup_by(|next, last| next.has_experts_of(last) && ways(next) == ways(last));
        }
        &self.tensors
    }
}

/// The passes of a run that have the same compute graph.
struct Share<'a> {
    list: &'a List,
    has_open: bool,
    has_ended: bool,
    seen: Vec<u64>,
    rows: Vec<u64>,
    /// One entry per expert set. Empty if all experts are known.
    unseen: Vec<Unseen>,
}

/// Experts that must or may have been used although they weren't observed.
#[derive(Clone, Copy, Default)]
struct Unseen {
    /// Minimum number of experts used by a single pass, including the observed ones.
    least: u64,
    /// Maximum number of additional experts used by all passes together.
    more: u64,
}

impl Share<'_> {
    fn new(list: &List, words: usize) -> Share<'_> {
        Share {
            list,
            has_open: false,
            has_ended: false,
            seen: vec![0; words],
            rows: vec![0; list.tables.len()],
            unseen: Vec::new(),
        }
    }
}

/// What several passes read of a tensor.
#[derive(Default)]
struct ReadBy {
    ways: u16,
    has_open: bool,
    is_whole: bool,
    rows: u64,
    seen: Vec<u64>,
    unseen: Unseen,
}

impl ReadBy {
    /// Returns the bytes that were definitely used. Rows count as if none was looked up twice.
    fn bytes(&self, tensor: &OfTensor) -> u64 {
        if self.is_whole {
            return tensor.bytes;
        }
        let experts = seen_bytes(tensor, &self.seen) + self.unseen_bytes(tensor);
        let rows = if tensor.is_whole() {
            row_bytes(tensor, self.rows)
        } else {
            0
        };
        experts.max(rows)
    }

    /// Size of the experts that must have been used in addition to the observed ones.
    fn unseen_bytes(&self, tensor: &OfTensor) -> u64 {
        if self.is_whole || !tensor.is_whole() {
            return 0;
        }
        self.unseen.least.saturating_sub(all_ones(&self.seen)) * tensor.place.slice_bytes
    }

    /// Whether the passes may have used more than `bytes`.
    fn is_more(&self, tensor: &OfTensor) -> bool {
        if self.bytes(tensor) >= tensor.bytes {
            return false;
        }
        let seen = all_ones(&self.seen);
        let surely = if tensor.is_whole() {
            seen.max(self.unseen.least)
        } else {
            seen
        };
        let at_most = (seen + self.unseen.more).min(tensor.place.experts);
        self.has_open || at_most > surely || (self.rows > 0 && !tensor.is_whole())
    }
}

/// Returns how many rows of an embedding table a pass looked up.
pub(crate) fn rows_of(list: &List, end: &End, tensor: usize) -> u64 {
    let table = list.tables.binary_search(&tensor).ok();
    table
        .and_then(|table| end.rows.get(table))
        .copied()
        .unwrap_or(0)
}

/// Returns the size of this many rows, but no more than the size of the table.
pub(crate) fn row_bytes(table: &OfTensor, rows: u64) -> u64 {
    rows.saturating_mul(table.place.row_bytes)
        .min(table.place.size_bytes)
}
