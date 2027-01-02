//! The passes of one context. They are stored in small groups, and each group has a summary of
//! what its passes used. A search for the last use of something skips all groups whose summary
//! doesn't contain it, so it's fast even if the last use was long ago.
//!
//! A pass can consist of several parts: the pass itself and the draft passes before it, which are
//! stored with their own context.

use std::cmp::Ordering;
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::Arc;

use crate::history::Line;
use crate::intervals::PassId;
use crate::numbers::count;
use crate::{CallId, Pass, PassEnd, PassKind, PassNumber, Reason, Time};

/// Number of passes in a group.
const GROUP_PASSES: u64 = 16;
/// Number of passes in a large group, which has a summary as well.
const LARGE_GROUP_PASSES: u64 = 64 * GROUP_PASSES;

/// A pass with everything that is needed to answer queries about it.
#[derive(Debug)]
pub(crate) struct PassRecord {
    pub pass: Pass,
    /// Line at which it began.
    pub line: Line,
    /// Index of its graph in the model's `graphs`.
    pub graph: usize,
    /// The draft passes that are a part of this one, in the order in which they began.
    pub drafts: Box<[PassId]>,
    /// The indices of their graphs, without duplicates.
    pub draft_graphs: Box<[usize]>,
    /// Number of parts that haven't ended.
    pub open_parts: usize,
    /// Set if this is a draft pass that is a part of another one.
    pub part_of: Option<PassId>,
    /// How the engine read each tensor, and from which location. Usually shared with the previous
    /// pass.
    pub access: Arc<[u16]>,
    /// Size of `access` if this is the first pass that uses it, otherwise 0.
    pub access_bytes: usize,
    /// Number of passes of other contexts that began since the previous pass.
    pub other_passes: u32,
    /// Kind of the pass if its model isn't a draft model.
    pub kind: PassKind,
    /// Kind of the pass if its model is a draft model.
    pub draft_kind: PassKind,
    pub end: Option<PassResult>,
    /// Numbers of the first and the last interval in which it ran.
    pub intervals: Option<(u64, u64)>,
    /// Line of the last one.
    pub last_interval: Option<Line>,
}

/// Data from the end event of a pass.
#[derive(Debug)]
pub(crate) struct PassResult {
    pub line: Line,
    /// One bit per expert, for all expert sets.
    pub experts: Box<[u64]>,
    /// The sets in which other experts may have been used as well.
    pub incomplete: Box<[IncompleteSets]>,
    /// `None` if the pass didn't look up any experts in the engine's expert cache, or if the results
    /// are unknown.
    pub cached: Option<CachedExperts>,
    /// Number of rows looked up in each of the graph's `tables`.
    pub rows: Box<[u64]>,
}

/// What was in the engine's expert cache when a pass looked up its experts.
#[derive(Debug)]
pub(crate) struct CachedExperts {
    /// One bit per expert, for all expert sets.
    pub experts: Box<[u64]>,
    /// One bit per expert set: whether the pass looked up its experts.
    pub sets: Box<[u64]>,
}

/// A range of sets that are incomplete for the same reason.
#[derive(Debug)]
pub(crate) struct IncompleteSets {
    pub sets: (usize, usize),
    pub reason: Reason,
}

impl PassResult {
    /// Returns why `experts` may be incomplete for this set. `None` if it's complete.
    pub(crate) fn reason(&self, set: Option<usize>) -> Option<&Reason> {
        let set = set?;
        let covers_set =
            |uncertain: &&IncompleteSets| uncertain.sets.0 <= set && set <= uncertain.sets.1;
        self.incomplete
            .iter()
            .find(covers_set)
            .map(|uncertain| &uncertain.reason)
    }
}

impl PassRecord {
    /// The indices of the graphs of the pass and its draft passes.
    pub(crate) fn graphs(&self) -> impl Iterator<Item = usize> + Clone {
        std::iter::once(self.graph).chain(self.draft_graphs.iter().copied())
    }

    /// The experts that were in the engine's expert cache when it looked up those of this pass, one bit
    /// per expert. `None` if unknown.
    pub(crate) fn cached_experts(&self) -> Option<&[u64]> {
        Some(&self.end.as_ref()?.cached.as_ref()?.experts)
    }

    pub(crate) fn bytes(&self) -> usize {
        let pass = &self.pass;
        let end = self.end.as_ref().map_or(0, |end| {
            let cached = end.cached.as_ref().map_or(0, |cached| {
                size_of_val(&*cached.experts) + size_of_val(&*cached.sets)
            });
            let used = size_of_val(&*end.experts) + size_of_val(&*end.incomplete);
            used + cached + size_of_val(&*end.rows)
        });
        let text = pass.text.as_ref().map_or(0, String::capacity);
        let shared = pass.disk_shared_with.capacity() * size_of::<PassNumber>();
        let drafts = size_of_val(&*self.drafts) + size_of_val(&*self.draft_graphs);
        size_of::<PassRecord>() + self.access_bytes + end + text + shared + drafts
    }
}

/// Summary of what several passes used.
#[derive(Default, Debug)]
pub(crate) struct Summary {
    /// Graphs of the parts that have ended.
    pub graphs: Vec<usize>,
    pub experts: Vec<u64>,
    /// Set if some of the experts are unknown.
    pub is_incomplete: bool,
}

impl Summary {
    fn add(&mut self, graph: usize, end: &PassResult) {
        if !self.graphs.contains(&graph) {
            self.graphs.push(graph);
        }
        self.experts
            .resize(end.experts.len().max(self.experts.len()), 0);
        for (all, experts) in self.experts.iter_mut().zip(&end.experts) {
            *all |= experts;
        }
        self.is_incomplete |= !end.incomplete.is_empty();
    }

    fn bytes(&self) -> usize {
        size_of::<Summary>()
            + self.graphs.capacity() * size_of::<usize>()
            + self.experts.capacity() * size_of::<u64>()
    }
}

/// A single pass, or the summary of several.
pub(crate) enum Entry<'a> {
    Pass(&'a PassRecord),
    Summary(&'a Summary),
}

#[derive(Debug)]
struct Group {
    /// Index of its first pass. This isn't a multiple of [`GROUP_PASSES`] if all earlier passes had
    /// been dropped when the group was created.
    first: u64,
    records: Vec<PassRecord>,
    /// Number of its passes of which all parts have ended.
    ended: usize,
    summary: Summary,
}

impl Group {
    fn index(&self, number: u64) -> usize {
        number.checked_sub(self.first).map_or(usize::MAX, at)
    }
}

/// The passes of a context, with indices from 0. The number of a pass is its index plus one.
#[derive(Default, Debug)]
pub(crate) struct Passes {
    groups: VecDeque<Group>,
    large: VecDeque<Summary>,
    /// Index of the first pass that is still in memory, and of the first one that can be queried. A
    /// pass can't be freed as long as an interval refers to it, even if it can't be queried
    /// anymore.
    stored: u64,
    first_kept: u64,
    end: u64,
    /// Call number and start time of the last pass that was freed.
    last_freed: Option<(CallId, Time)>,
    bytes: usize,
}

impl Passes {
    /// The range of passes that can be queried.
    pub(crate) fn kept(&self) -> Range<u64> {
        self.first_kept..self.end
    }

    /// The passes that can be queried, oldest first.
    pub(crate) fn iter(&self) -> impl DoubleEndedIterator<Item = &PassRecord> {
        self.kept().filter_map(|number| self.get(number))
    }

    pub(crate) fn first(&self) -> Option<&PassRecord> {
        self.get(self.first_kept)
    }

    pub(crate) fn last(&self) -> Option<&PassRecord> {
        self.get(self.end.checked_sub(1)?)
    }

    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }

    /// Returns any pass that is still in memory, including those that can't be queried anymore.
    pub(crate) fn get(&self, number: u64) -> Option<&PassRecord> {
        let (_, group) = self.group_of(number)?;
        group.records.get(group.index(number))
    }

    fn get_mut(&mut self, number: u64) -> Option<&mut PassRecord> {
        let group = (number / GROUP_PASSES).checked_sub(self.stored / GROUP_PASSES)?;
        let group = self.groups.get_mut(at(group))?;
        let index = group.index(number);
        group.records.get_mut(index)
    }

    /// Finds the pass of a compute call. The calls of one context are in ascending order.
    pub(crate) fn find(&self, call: CallId) -> Option<u64> {
        let last = self.last()?;
        // Almost all observations are about the latest pass.
        if last.pass.call <= call {
            return (last.pass.call == call).then_some(self.end - 1);
        }
        let (mut from, mut to) = (self.stored, self.end);
        while from < to {
            let middle = from + (to - from) / 2;
            match self.get(middle)?.pass.call.cmp(&call) {
                Ordering::Less => from = middle + 1,
                Ordering::Equal => return Some(middle),
                Ordering::Greater => to = middle,
            }
        }
        None
    }

    /// Call number and start time of the last pass, even if the pass itself has been freed.
    pub(crate) fn last_start(&self) -> Option<(CallId, Time)> {
        let last = self.last().map(|last| &last.pass);
        last.map(|last| (last.call, last.began)).or(self.last_freed)
    }

    /// Whether this call may be a pass that has been freed.
    pub(crate) fn may_be_freed(&self, call: CallId) -> bool {
        self.last_freed.is_some_and(|(last, _)| call <= last)
    }

    pub(crate) fn push(&mut self, record: PassRecord) {
        self.bytes += record.bytes();
        if self.large.is_empty() || self.end.is_multiple_of(LARGE_GROUP_PASSES) {
            self.large.push_back(Summary::default());
            self.bytes += size_of::<Summary>();
        }
        if self.groups.is_empty() || self.end.is_multiple_of(GROUP_PASSES) {
            self.bytes += size_of::<Summary>();
            self.groups.push_back(Group {
                first: self.end,
                records: Vec::with_capacity(at(GROUP_PASSES)),
                ended: 0,
                summary: Summary::default(),
            });
        }
        if let Some(group) = self.groups.back_mut() {
            group.records.push(record);
        }
        self.end += 1;
    }

    /// Modifies a pass and updates the memory total.
    pub(crate) fn change(&mut self, number: u64, change: impl FnOnce(&mut PassRecord)) {
        let Some(record) = self.get_mut(number) else {
            return;
        };
        let before = record.bytes();
        change(record);
        let after = record.bytes();
        self.bytes = (self.bytes + after).saturating_sub(before);
    }

    /// Adds what a part of a pass used to the summaries. This can be the pass itself or one of its
    /// draft passes.
    pub(crate) fn add_to_summaries(&mut self, number: u64, graph: usize, end: &PassResult) {
        let group = (number / GROUP_PASSES).checked_sub(self.stored / GROUP_PASSES);
        let large = (number / LARGE_GROUP_PASSES).checked_sub(self.stored / LARGE_GROUP_PASSES);
        let group = group.and_then(|group| self.groups.get_mut(at(group)));
        let large = large.and_then(|large| self.large.get_mut(at(large)));
        let summaries = group.map(|group| &mut group.summary).into_iter();
        for summary in summaries.chain(large) {
            let before = summary.bytes();
            summary.add(graph, end);
            self.bytes += summary.bytes() - before;
        }
    }

    /// Records that a part of a pass has ended. The summary of its group is complete once all parts
    /// of all its passes have ended.
    pub(crate) fn end_part(&mut self, number: u64) {
        let Some(record) = self.get_mut(number) else {
            return;
        };
        record.open_parts = record.open_parts.saturating_sub(1);
        if record.open_parts > 0 {
            return;
        }
        let group = (number / GROUP_PASSES).checked_sub(self.stored / GROUP_PASSES);
        if let Some(group) = group.and_then(|group| self.groups.get_mut(at(group))) {
            group.ended += 1;
        }
    }

    pub(crate) fn set_end(
        &mut self,
        number: u64,
        end: PassResult,
        duration_ns: Option<u64>,
        text: Option<String>,
    ) {
        let Some(graph) = self.get(number).map(|record| record.graph) else {
            return;
        };
        self.add_to_summaries(number, graph, &end);
        self.end_part(number);
        self.change(number, |record| {
            record.pass.end = PassEnd::Completed { ns: duration_ns };
            record.pass.text = text;
            record.end = Some(end);
        });
    }

    /// Updates every pass when it turns out that this is a draft model, or that it isn't one after
    /// all. That can change when another model is loaded.
    pub(crate) fn set_draft(&mut self, is_draft: bool) {
        for record in self.groups.iter_mut().flat_map(|group| &mut group.records) {
            (record.pass.kind, record.pass.draft_passes) = match is_draft {
                true => (record.draft_kind, 0),
                false => (record.kind, record.other_passes),
            };
        }
    }

    /// Returns the latest pass up to `up_to` for which `is_it` returns true. `is_it` is called with
    /// the summary of a group first. If it returns false, the passes of the group are skipped.
    pub(crate) fn latest(&self, up_to: u64, mut is_it: impl FnMut(Entry) -> bool) -> Option<u64> {
        let mut end = up_to.saturating_add(1).min(self.end);
        while end > self.first_kept {
            let large = (end - 1) / LARGE_GROUP_PASSES;
            let passes = self
                .large
                .get(at(large - self.stored / LARGE_GROUP_PASSES))?;
            if !is_it(Entry::Summary(passes)) {
                end = large * LARGE_GROUP_PASSES;
                continue;
            }
            let (number, group) = self.group_of(end - 1)?;
            let first = (number * GROUP_PASSES).max(self.first_kept);
            if is_it(Entry::Summary(&group.summary)) {
                let records = group
                    .records
                    .get(group.index(first)..=group.index(end - 1))?;
                if let Some(found) = records.iter().rposition(|pass| is_it(Entry::Pass(pass))) {
                    return Some(first + count(found));
                }
            }
            end = first;
        }
        None
    }

    /// Calls `visit` for these passes, which must be in ascending order. `visit` gets the summary
    /// of each group first and can return false to skip its passes. If some parts of its passes
    /// haven't ended, the summary would be incomplete, so `visit` gets the passes directly.
    pub(crate) fn for_each(&self, run: &[u64], mut visit: impl FnMut(Entry) -> bool) {
        for run in run.chunk_by(|one, other| one / GROUP_PASSES == other / GROUP_PASSES) {
            let Some((_, group)) = run.first().and_then(|number| self.group_of(*number)) else {
                continue;
            };
            if group.ended == group.records.len() && !visit(Entry::Summary(&group.summary)) {
                continue;
            }
            for number in run {
                if let Some(pass) = group.records.get(group.index(*number)) {
                    visit(Entry::Pass(pass));
                }
            }
        }
    }

    /// Returns the group that contains a pass, and its number.
    fn group_of(&self, number: u64) -> Option<(u64, &Group)> {
        let group = number / GROUP_PASSES;
        let stored = group.checked_sub(self.stored / GROUP_PASSES)?;
        Some((group, self.groups.get(at(stored))?))
    }

    /// Excludes the oldest pass from queries. Its memory is released by `free`.
    pub(crate) fn drop_oldest(&mut self) {
        self.first_kept = (self.first_kept + 1).min(self.end);
    }

    /// Frees the passes that can't be queried anymore, unless an interval from this line on refers
    /// to them.
    pub(crate) fn free(&mut self, line: Line) {
        if self.stored == self.end {
            return;
        }
        while self.stored < self.first_kept {
            let Some(record) = self.get_mut(self.stored) else {
                return;
            };
            if record.last_interval.is_some_and(|last| last >= line) {
                return;
            }
            let (start, bytes) = ((record.pass.call, record.pass.began), record.bytes());
            record.end = None;
            record.access = Arc::default();
            (record.drafts, record.draft_graphs) = Default::default();
            record.pass.text = None;
            record.pass.disk_shared_with = Vec::new();
            self.bytes = self.bytes.saturating_sub(bytes);
            self.last_freed = Some(start);
            self.stored += 1;
            let mut dropped = 0;
            if self.stored.is_multiple_of(GROUP_PASSES) {
                dropped += self
                    .groups
                    .pop_front()
                    .map_or(0, |group| group.summary.bytes());
            }
            if self.stored.is_multiple_of(LARGE_GROUP_PASSES) {
                dropped += self.large.pop_front().map_or(0, |large| large.bytes());
            }
            self.bytes = self.bytes.saturating_sub(dropped);
        }
        if self.stored == self.end {
            // Only the number of passes is left.
            self.groups.clear();
            self.large.clear();
            self.bytes = 0;
        }
    }

    /// Same as `bytes`, but recomputed from scratch.
    #[cfg(test)]
    pub(crate) fn recount(&self) -> usize {
        let stored = (self.stored..self.end).filter_map(|number| self.get(number));
        let records: usize = stored.map(PassRecord::bytes).sum();
        let groups = self.groups.iter().map(|group| &group.summary);
        let sum: usize = groups.chain(&self.large).map(Summary::bytes).sum();
        records + sum
    }
}

fn at(number: u64) -> usize {
    usize::try_from(number).unwrap_or(usize::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ModelId;

    fn record(number: u64) -> PassRecord {
        PassRecord {
            pass: Pass {
                number: PassNumber(number + 1),
                call: CallId(3 * number),
                model: ModelId(1),
                kind: PassKind::Generating,
                began: Time(number),
                end: PassEnd::Running,
                tokens: 1,
                outputs: 1,
                draft_passes: 0,
                disk_shared_with: Vec::new(),
                text: None,
            },
            line: number,
            graph: 0,
            drafts: Box::default(),
            draft_graphs: Box::default(),
            open_parts: 1,
            part_of: None,
            access: Arc::default(),
            access_bytes: 0,
            other_passes: 0,
            kind: PassKind::Generating,
            draft_kind: PassKind::Generating,
            end: None,
            intervals: None,
            last_interval: None,
        }
    }

    /// Runs more passes than fit into a large group. Most of the 64 experts are rarely used.
    #[test]
    fn latest_finds_last_use_across_groups() {
        let mut passes = Passes::default();
        let used_in = |number: u64| {
            let rare = (0..64).filter(|bit| number % (bit * bit * 7 + 1) == *bit);
            rare.fold(0u64, |bits, bit| bits | 1 << bit)
        };
        let used: Vec<u64> = (0..9_000).map(used_in).collect();
        for (number, used) in (0..).zip(&used) {
            passes.push(record(number));
            let end = PassResult {
                line: number,
                experts: [*used].into(),
                incomplete: Box::default(),
                cached: None,
                rows: Box::default(),
            };
            passes.set_end(number, end, Some(1), None);
        }
        for first in [0, 1, 15, 16, 773, 1_023, 1_024, 5_000] {
            while passes.kept().start < first {
                passes.drop_oldest();
            }
            // Pass 771 used an expert that 773 didn't. Keep it in memory to check that `latest`
            // doesn't return a pass that can't be queried anymore.
            if first != 773 {
                passes.free(0);
            }
            assert_eq!(passes.first().map(|pass| pass.line), Some(first));
            assert_eq!(passes.bytes(), passes.recount());
            for up_to in [first, 5_001, 5_119, 5_120, 8_207, 20_000] {
                for bit in (0..64).step_by(3) {
                    let is_used = |experts: &[u64]| experts.iter().any(|bits| bits >> bit & 1 == 1);
                    let found = passes.latest(up_to, |entry| match entry {
                        Entry::Summary(passes) => is_used(&passes.experts),
                        Entry::Pass(pass) => {
                            pass.end.as_ref().is_some_and(|end| is_used(&end.experts))
                        }
                    });
                    let all = first..=up_to.min(8_999);
                    let wanted = all.rev().find(|number| used[at(*number)] >> bit & 1 == 1);
                    assert_eq!(found, wanted, "expert {bit}, passes {first} to {up_to}");
                }
            }
            for call in [3 * first, 3 * first + 1, 15_003, 26_997, 26_998] {
                let wanted = (call % 3 == 0 && call >= 3 * first).then_some(call / 3);
                assert_eq!(passes.find(CallId(call)), wanted, "call {call}");
            }
        }
    }
}
