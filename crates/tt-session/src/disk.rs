//! Computes how much was read from disk or evicted, and how much of it was used.

use std::borrow::Cow;
use std::collections::BTreeMap;

use crate::graph::{EXPERTS, Graph, ROWS, WHOLE, location_bits};
use crate::history::Line;
use crate::intervals::{Interval, PassId};
use crate::layout::{
    Query, TensorLayout, TensorQuery, expert_bytes, for_each_expert_range, total_ones,
};
use crate::model_state::ModelState;
use crate::passes::{PassRecord, PassResult};
use crate::ram::RangeLookup;
use crate::usage::{row_bytes, rows_of};
use crate::{Amount, BytesRead, DiskActivity, Location, PassEnd, Time, UnattributedReads};

/// For each embedding table and pass: the size of the looked-up rows for which no bytes read from
/// disk have been counted yet. A long pass can read in several intervals, but each of its rows must
/// only count once.
type Rows = BTreeMap<(usize, PassId), u64>;

/// A pass or draft pass that may have used what was read in an interval, with its graph and the data
/// from its end event. The latter is `None` if there was no such event.
type User<'a> = (PassId, &'a Graph, Option<&'a PassResult>);

/// The bytes of a tensor that were read from disk in one interval.
struct TensorReads<'a, 'b> {
    all: u64,
    /// How many of them are in unlisted pages.
    unlisted: u64,
    lookup: &'a mut RangeLookup<'b>,
}

/// Adds up the reads that can't be assigned to a piece of the model.
fn sum_unattributed<'a>(intervals: impl Iterator<Item = &'a Interval>) -> UnattributedReads {
    let mut sum = UnattributedReads::default();
    for interval in intervals {
        sum.reread_bytes = sum.reread_bytes.saturating_add(interval.reread_bytes);
        sum.other_bytes = sum.other_bytes.saturating_add(interval.other_bytes);
    }
    sum
}

impl ModelState {
    /// Returns what some passes read from disk. An interval that several of them share counts once.
    /// `None` if any of them has no intervals or if some have been dropped.
    pub(crate) fn disk(&self, run: &[u64], query: &Query) -> Option<DiskActivity> {
        let activity = if let [pass] = run {
            let intervals = self.intervals_of(*pass)?.map(|(_, interval)| interval);
            self.sum_activity(intervals, run, query)
        } else {
            self.sum_activity(self.intervals_of_run(run)?.into_values(), run, query)
        };
        Some(DiskActivity {
            is_partial: self.is_any_partial(run),
            ..activity?
        })
    }

    /// Returns what these passes read from disk that can't be assigned to a piece of the model.
    /// Shared and unknown intervals are treated as in [`ModelState::disk`].
    pub(crate) fn unattributed_reads(&self, run: &[u64]) -> Option<UnattributedReads> {
        Some(UnattributedReads {
            is_partial: self.is_any_partial(run),
            ..sum_unattributed(self.intervals_of_run(run)?.into_values())
        })
    }

    /// Returns the intervals of these passes with their numbers. `None` if any pass has none or if
    /// some have been dropped.
    fn intervals_of_run(&self, run: &[u64]) -> Option<BTreeMap<u64, &Interval>> {
        let mut intervals = BTreeMap::new();
        for pass in run {
            intervals.extend(self.intervals_of(*pass)?);
        }
        Some(intervals)
    }

    fn is_any_partial(&self, run: &[u64]) -> bool {
        let passes = run.iter().filter_map(|number| self.passes()?.get(*number));
        let mut parts = passes.flat_map(|pass| self.parts(pass));
        parts.any(|part| self.is_partial(part))
    }

    /// Returns the intervals of a pass and its draft passes with their numbers. `None` if there are
    /// none or if some have been dropped.
    fn intervals_of(&self, number: u64) -> Option<impl Iterator<Item = (u64, &Interval)>> {
        let this = PassId {
            context: self.main?,
            index: number,
        };
        let pass = self.passes()?.get(number)?;
        let numbers = || self.parts(pass).filter_map(|part| part.intervals);
        let first = numbers().map(|(first, _)| first).min()?;
        let last = numbers().map(|(_, last)| last).max()?;
        let all = self.intervals.between(first, last)?;
        let is_part = move |id: &PassId| *id == this || pass.drafts.contains(id);
        Some(all.filter(move |(_, interval)| interval.passes.iter().any(is_part)))
    }

    /// Whether more intervals of a part of a pass may follow, because it's still running or because
    /// its last interval ended before it did.
    fn is_partial(&self, pass: &PassRecord) -> bool {
        let last = pass.intervals.map(|(_, last)| last);
        let ended_at = match pass.pass.end {
            PassEnd::Running => return true,
            // It's unknown when such a pass ended, but it has no intervals after the first one
            // without it. The start of the next pass can't be used instead, because the last
            // interval may end slightly before that.
            PassEnd::Missing | PassEnd::Completed { ns: None } => {
                return last.is_none_or(|last| self.intervals.get(last + 1).is_none());
            }
            PassEnd::Completed { ns: Some(ns) } => pass.pass.began.0.saturating_add(ns),
        };
        let last = last.and_then(|last| self.intervals.get(last));
        last.is_none_or(|last| last.end.0 < ended_at)
    }

    /// Returns what was read between a pass and the next one, or before the first pass.
    pub(crate) fn reads_after_pass(
        &self,
        pass: Option<u64>,
        query: &Query,
    ) -> Option<DiskActivity> {
        self.sum_activity(self.intervals_after(pass)?, &[], query)
    }

    /// Returns what was read in the same time that can't be assigned to a piece of the model.
    pub(crate) fn unattributed_reads_after_pass(
        &self,
        pass: Option<u64>,
    ) -> Option<UnattributedReads> {
        self.intervals_after(pass).map(sum_unattributed)
    }

    /// Returns the intervals between a pass and the next one, or before the first pass, without those
    /// of draft passes that are a part of the next one. `None` if there are none or if some have been
    /// dropped.
    fn intervals_after(&self, pass: Option<u64>) -> Option<impl Iterator<Item = &Interval>> {
        let passes = self.passes();
        let get = |number: u64| passes.and_then(|passes| passes.get(number));
        let next = match pass {
            Some(number) => get(number + 1),
            None => passes.and_then(|passes| passes.first()),
        };
        let pass = pass.and_then(get);
        let line = pass.map_or(0, |pass| pass.line);
        if line < self.history_start {
            return None;
        }
        let began = |pass: &PassRecord| -> Time { pass.pass.began };
        let between = self.intervals.ended(pass.map(began), next.map(began));
        let is_between = move |interval: &&Interval| {
            let is_part = |id: &PassId| Some(self.whole(*id).context) == self.main;
            interval.line > line && !interval.passes.iter().any(is_part)
        };
        let mut intervals = between.filter(is_between).peekable();
        intervals.peek()?;
        Some(intervals)
    }

    /// Returns the intervals since the last pass, latest first.
    fn intervals_since_pass(&self) -> impl Iterator<Item = &Interval> {
        let intervals = self.intervals.latest_first();
        intervals.take_while(|interval| interval.passes.is_empty())
    }

    /// Returns what was read in the last `duration_ns` nanoseconds without a pass. An interval
    /// counts if most of it is in this time, because intervals don't have exactly the same length.
    pub(crate) fn latest_reads(&self, duration_ns: u64, query: &Query) -> Option<DiskActivity> {
        let until = self.last_interval_end?.0;
        let is_recent = |interval: &&Interval| {
            let middle = interval.began.0.midpoint(interval.end.0);
            interval.end.0 == until || until.saturating_sub(middle) < duration_ns
        };
        let intervals = self.intervals_since_pass().take_while(is_recent);
        Some(DiskActivity {
            // The passes that used the data are unknown.
            used: Amount::AtLeast(0),
            ..self.sum_activity(intervals, &[], query)?
        })
    }

    /// Returns what was read in each of the last `count` time slices without a pass, latest first.
    /// There are fewer if a pass ran or the model was found in this time, and the last one can then
    /// be incomplete. If an interval is part of several slices, its bytes are divided in proportion
    /// to the time.
    pub(crate) fn reads_by_time(
        &self,
        slice_ns: u64,
        count: usize,
        whole_model: &Query,
    ) -> Vec<BytesRead> {
        let Some(Time(until)) = self.last_interval_end else {
            return Vec::new();
        };
        // How long ago an interval ended and began. It lasts at least a nanosecond.
        let ages = |interval: &Interval| {
            let ended = until.saturating_sub(interval.end.0);
            let began = until.saturating_sub(interval.began.0);
            (ended, began.max(ended.saturating_add(1)))
        };
        let mut reads = Vec::new();
        for interval in self.intervals_since_pass() {
            let (ended, began) = ages(interval);
            let known = usize::try_from(began.div_ceil(slice_ns)).unwrap_or(count);
            reads.resize(known.min(count), BytesRead::default());
            let first = usize::try_from(ended / slice_ns).unwrap_or(count);
            if first >= count {
                break;
            }
            let model = self.sum_activity([interval].into_iter(), &[], whole_model);
            let model = model.map_or(0, |activity| activity.read_bytes);
            let bytes = BytesRead {
                model: model.saturating_add(interval.reread_bytes),
                other: interval.other_bytes,
            };
            // Returns how many of the bytes were read after this time.
            let read_after = |bytes: u64, age: u64| {
                let part = u128::from(age.clamp(ended, began) - ended);
                let part = u128::from(bytes) * part / u128::from((began - ended).max(1));
                u64::try_from(part).unwrap_or(bytes)
            };
            let ends = (1..).map(|slice: u64| slice.saturating_mul(slice_ns));
            for (sum, end) in reads.iter_mut().zip(ends).skip(first) {
                let in_slice = |bytes| {
                    read_after(bytes, end) - read_after(bytes, end.saturating_sub(slice_ns))
                };
                sum.model = sum.model.saturating_add(in_slice(bytes.model));
                sum.other = sum.other.saturating_add(in_slice(bytes.other));
                if end >= began {
                    break;
                }
            }
        }
        reads
    }

    /// Adds up what was read and evicted in some intervals. `run` contains the passes that the query
    /// is about, oldest first. `None` if it's about a part of a tensor for which only the total is
    /// known.
    fn sum_activity<'a>(
        &'a self,
        intervals: impl Iterator<Item = &'a Interval>,
        run: &[u64],
        query: &Query,
    ) -> Option<DiskActivity> {
        let mut sum = DiskActivity::default();
        let (mut used_bytes, mut may_be_more) = (0u64, false);
        let mut rows = Rows::new();
        for interval in intervals.filter(|interval| !interval.is_quiet()) {
            let mut has_moved = false;
            let mut all_read = RangeLookup::new(&interval.read, self.layout.page_bytes);
            let mut all_gone = RangeLookup::new(&interval.evicted, self.layout.page_bytes);
            let mut users: Option<Vec<User>> = None;
            for tensor in query.tensors(&self.layout) {
                let from = tensor.layout.start;
                let (mut read, mut evicted, mut unlisted) = (0, 0, 0);
                for part in tensor.parts {
                    read += all_read.bytes(from + part.start, from + part.end);
                    evicted += all_gone.bytes(from + part.start, from + part.end);
                }
                let table = interval
                    .tables
                    .binary_search_by_key(&tensor.index, |(table, _)| *table);
                if let Some((_, table)) = table.ok().and_then(|table| interval.tables.get(table)) {
                    if !tensor.is_whole() {
                        return None;
                    }
                    unlisted = table.read_bytes + table.direct_bytes;
                    read += unlisted;
                    evicted += table.evicted_bytes;
                }
                has_moved |= read > 0 || evicted > 0;
                if read > 0 {
                    let read = TensorReads {
                        all: read,
                        unlisted,
                        lookup: &mut all_read,
                    };
                    let users = users.get_or_insert_with(|| self.users(interval, run));
                    let used = self.used_of_read(users, &tensor, read, &mut rows);
                    used_bytes = used_bytes.saturating_add(used.bytes());
                    may_be_more |= matches!(used, Amount::AtLeast(_));
                }
                sum.read_bytes = sum.read_bytes.saturating_add(read);
                sum.evicted_bytes = sum.evicted_bytes.saturating_add(evicted);
            }
            sum.uncertain |= interval.uncertain && has_moved;
        }
        sum.used = Amount::new(used_bytes, may_be_more);
        Some(sum)
    }

    /// Returns the experts of this tensor's set that a pass used, without those that the engine found
    /// in its expert cache.
    fn experts_from_file<'a>(&self, tensor: &TensorLayout, end: &'a PassResult) -> Cow<'a, [u64]> {
        let used = self.layout.set_bits(tensor, &end.experts);
        let cached = end.cached.as_ref();
        let cached = cached.map_or(&[][..], |cached| {
            self.layout.cached_bits(tensor, &cached.experts)
        });
        if cached.is_empty() {
            return Cow::Borrowed(used);
        }
        let words = used.iter().zip(cached);
        words.map(|(used, cached)| used & !cached).collect()
    }

    /// Returns how many of the bytes that were read in an interval were used by any of these passes.
    /// If there are several, it's unknown which of them caused a read.
    fn used_of_read(
        &self,
        users: &[User],
        tensor: &TensorQuery,
        read: TensorReads,
        rows: &mut Rows,
    ) -> Amount {
        // There is almost always just one pass, so don't copy its bits unless necessary.
        let mut experts: Cow<[u64]> = Cow::Borrowed(&[]);
        let mut may_be_more = false;
        for (_, graph, end) in users {
            let access = graph.access(tensor.index) & location_bits(Location::File);
            let Some(end) = end else {
                may_be_more |= access != 0;
                continue;
            };
            if access & WHOLE != 0 {
                return Amount::Exactly(read.all);
            }
            if access & ROWS != 0 {
                may_be_more |= !tensor.is_whole() && rows_of(graph, end, tensor.index) > 0;
            }
            if access & EXPERTS != 0 {
                may_be_more |= end.reason(tensor.layout.set).is_some();
                let pass_experts = self.experts_from_file(tensor.layout, end);
                if experts.is_empty() {
                    experts = pass_experts;
                    continue;
                }
                for (all, experts) in experts.to_mut().iter_mut().zip(&*pass_experts) {
                    *all |= experts;
                }
            }
        }
        if !experts.is_empty() && expert_bytes(tensor, &experts) == tensor.bytes {
            return Amount::Exactly(read.all);
        }
        // It's unknown which experts the bytes in unlisted pages belong to.
        may_be_more |= read.unlisted > 0 && total_ones(&experts) > 0;
        let from = tensor.layout.start;
        let mut used = 0;
        for_each_expert_range(tensor, &experts, |start, end| {
            used += read.lookup.bytes(from + start, from + end);
        });
        for (pass, graph, end) in users {
            let by_row = graph.access(tensor.index) & location_bits(Location::File) & ROWS != 0;
            let Some(end) = end.filter(|_| by_row && tensor.is_whole()) else {
                continue;
            };
            let remaining = rows
                .entry((tensor.index, *pass))
                .or_insert_with(|| row_bytes(tensor.layout, rows_of(graph, end, tensor.index)));
            let bytes = (*remaining).min(read.all - used);
            *remaining -= bytes;
            used += bytes;
        }
        Amount::new(used, may_be_more && used < read.all)
    }

    /// Returns the pass of the main context that a pass is a part of, or the pass itself.
    fn whole(&self, id: PassId) -> PassId {
        let whole = self.record(id).and_then(|pass| pass.part_of);
        whole
            .filter(|whole| Some(whole.context) == self.main)
            .unwrap_or(id)
    }

    /// Returns the passes that may have used what was read in an interval, in the order in which they
    /// began. These are the ones that ran in it, and all parts of a pass in `run` if one of its
    /// parts did, because a part can use what was read for another one.
    fn users(&self, interval: &Interval, run: &[u64]) -> Vec<User<'_>> {
        let mut users = interval.passes.to_vec();
        for id in &interval.passes {
            let whole = self.whole(*id);
            if Some(whole.context) == self.main && run.binary_search(&whole.index).is_ok() {
                users.push(whole);
                users.extend(self.record(whole).iter().flat_map(|pass| &*pass.drafts));
            }
        }
        let line = |id: PassId| Some((self.record(id)?.line, id));
        let mut users: Vec<(Line, PassId)> = users.into_iter().filter_map(line).collect();
        users.sort_unstable();
        users.dedup();
        let user = |(_, id): (Line, PassId)| {
            let pass = self.record(id)?;
            Some((id, self.graphs.get(pass.graph)?, pass.end.as_ref()))
        };
        users.into_iter().filter_map(user).collect()
    }
}
