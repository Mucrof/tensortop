//! Computes the expected answers.
//!
//! This is slow on purpose. Every answer replays the recording from its first line and looks at
//! every page, so that the code stays close to the definition of each value.

use crate::event::{DiskInterval, Event, Location, Model};
use crate::{
    ExpectedEnd, ExpectedPass, ExpectedRange, ExpectedStats, ExpectedUsage, Part, RamBytes,
    UnattributedTraffic,
};

mod disk;
mod memory;
mod passes;
mod query;
mod usage;

use memory::{FolioOrders, LocationSource, Memory, locations_of};
use passes::{Parts, RecordedPass};
use query::{TensorQuery, queries};

pub(crate) const PAGE: u64 = 4096;
const WINDOW: usize = 64;

/// State of a model as of one of its passes.
struct ModelHistory<'a> {
    model: &'a Model,
    /// The recording up to the start of the pass. Graphs after that belong to later passes.
    before_pass: &'a [Event],
    /// The recording up to the last line that affects an answer about `passes`.
    all_known: &'a [Event],
    /// The passes up to and including this one.
    passes: Vec<RecordedPass<'a>>,
    parts: Parts<'a>,
    /// None if there hasn't been a RAM snapshot yet.
    memory: Option<Memory>,
    folios: FolioOrders,
}

/// Expected answers about these parts as of the passes in `after`, or as of every pass if that is
/// empty.
pub(crate) fn stats_of_passes(
    events: &[Event],
    model: &Model,
    parts: &[Part],
    after: &[u64],
) -> Vec<ExpectedStats> {
    let count = passes::passes_of(events, model).len();
    let mut answers = Vec::new();
    for index in (0..count).filter(|index| after.is_empty() || after.contains(&one_based(*index))) {
        let past = ModelHistory::at_pass(events, model, index);
        answers.extend(parts.iter().map(|part| past.stats(part)));
    }
    answers
}

/// Expected answers after the last line, as of the latest pass. If there hasn't been a pass yet,
/// the pass number is 0.
pub(crate) fn stats_at_end(events: &[Event], model: &Model, parts: &[Part]) -> Vec<ExpectedStats> {
    let past = ModelHistory {
        model,
        before_pass: events,
        all_known: events,
        passes: passes::passes_of(events, model),
        parts: Parts::new(events, model),
        memory: Memory::after(events, model),
        folios: FolioOrders::after(events, model.number),
    };
    parts.iter().map(|part| past.stats(part)).collect()
}

/// The lines up to the last one that is about one of these passes.
fn until_last_of<'a>(events: &'a [Event], model: &Model, passes: &[RecordedPass]) -> &'a [Event] {
    let is_one = |call: &u64| passes.iter().any(|pass| pass.begin.call == *call);
    let last = events.iter().rposition(|event| match event {
        Event::Begin(begin) => is_one(&begin.call),
        Event::End(end) => is_one(&end.call),
        Event::Disk(disk) => disk.model == model.number && disk.calls.iter().any(is_one),
        _ => false,
    });
    &events[..last.map_or(0, |last| last + 1)]
}

/// The lines up to the last one that affects an answer about these passes. If they share an
/// interval with another pass, this includes the end of that pass, because it shows how much of the
/// data read in the interval was used. If the end of a pass was missed, it includes the next
/// interval, which shows that no more reads of this pass will follow.
fn until_last_about<'a>(
    events: &'a [Event],
    model: &Model,
    passes: &[RecordedPass<'a>],
) -> &'a [Event] {
    let parts = Parts::new(events, model);
    let passes = parts.of_all(passes);
    let own = until_last_of(events, model, &passes);
    let intervals = disk::intervals(own, model.number).into_iter();
    let shared: Vec<u64> = intervals
        .filter(|interval| passes.iter().any(|pass| pass.is_in(interval)))
        .flat_map(|interval| interval.calls.iter().copied())
        .collect();
    let last_end = events
        .iter()
        .rposition(|event| matches!(event, Event::End(end) if shared.contains(&end.call)));
    let interval_after_missed_end = |pass: &RecordedPass| {
        let mut intervals = events
            .iter()
            .enumerate()
            .filter_map(|(line, event)| match event {
                Event::Disk(disk) if disk.model == model.number => Some((line, disk)),
                _ => None,
            });
        let contains_pass =
            |(_, disk): &(usize, &DiskInterval)| disk.calls.contains(&pass.begin.call);
        intervals.by_ref().find(contains_pass)?;
        let next = intervals.find(|interval| !contains_pass(interval))?;
        pass.end.is_none().then_some(next.0)
    };
    let last_missed = passes.iter().filter_map(interval_after_missed_end).max();
    let last = last_end.max(last_missed);
    &events[..own.len().max(last.map_or(0, |last| last + 1))]
}

impl<'a> ModelHistory<'a> {
    /// State as of the pass with this index among the passes of the model.
    fn at_pass(events: &'a [Event], model: &'a Model, index: usize) -> ModelHistory<'a> {
        let mut passes = passes::passes_of(events, model);
        passes.truncate(index + 1);
        let call = passes[index].begin.call;
        let start = passes::start(events, call);
        let lines = until_last_of(events, model, &passes);
        let all_known = until_last_about(events, model, &passes);
        ModelHistory {
            model,
            before_pass: &events[..start.map_or(events.len(), |start| start + 1)],
            all_known,
            passes,
            parts: Parts::new(all_known, model),
            memory: Memory::after(lines, model),
            folios: FolioOrders::after(lines, model.number),
        }
    }

    fn stats(&self, part: &Part) -> ExpectedStats {
        let arguments = queries(self.model, part);
        let locations = self.bytes_by_location(&arguments);
        // Size of the tensors whose location was determined in this way.
        let known = |wanted| {
            let queries = arguments
                .iter()
                .filter(|query| self.locations_of(query).0 == wanted);
            queries.map(TensorQuery::bytes).sum()
        };
        let (unused_cache_bytes, unused_cache_at_least) = self.unused_cache(&arguments);
        // Empty if there hasn't been a pass yet.
        let this = &self.passes[self.passes.len().saturating_sub(1)..];
        ExpectedStats {
            model: self.model.number,
            pass: u64::try_from(self.passes.len()).unwrap_or(u64::MAX),
            part: part.clone(),
            size_bytes: arguments.iter().map(TensorQuery::bytes).sum(),
            locations,
            assumed_file_bytes: known(LocationSource::Unknown),
            scan_only_bytes: known(LocationSource::Search),
            unused_cache_bytes,
            unused_cache_at_least,
            usage: usage::usage(&arguments, &self.parts.of_all(this)),
            traffic: this.last().and_then(|_| self.traffic(&arguments, this)),
            last_use: self.last_use(&arguments),
            window: self.run(&arguments, &self.window()),
            prompt: self.run(&arguments, &self.prompt()),
        }
    }

    /// The locations of a tensor, and how they were determined.
    fn locations_of(&self, query: &TensorQuery) -> (LocationSource, Vec<Location>) {
        locations_of(self.before_pass, self.model.number, query.index)
    }

    /// Bytes per location. A tensor that hasn't been located yet is assumed to be read from the
    /// file.
    fn bytes_by_location(&self, queries: &[TensorQuery]) -> [RamBytes; 5] {
        let mut locations = [RamBytes::default(); 5];
        for query in queries {
            for location in self.locations_of(query).1 {
                let found = match (location, &self.memory) {
                    (Location::Gpu, _) => memory::all_in_ram(query),
                    (Location::Unknown, _) | (_, None) => memory::unknown(query),
                    (Location::File, Some(memory)) => memory.file_bytes(query),
                    (Location::Repacked | Location::Copied, Some(memory)) => {
                        memory.copy_bytes(query)
                    }
                };
                let sum = &mut locations[location_index(location)];
                sum.in_ram_bytes += found.in_ram_bytes;
                sum.not_in_ram_bytes += found.not_in_ram_bytes;
                sum.unknown_bytes += found.unknown_bytes;
            }
        }
        locations
    }

    /// Bytes of the file that are in RAM although the engine reads these tensors from elsewhere,
    /// and whether there may be more of them.
    fn unused_cache(&self, queries: &[TensorQuery]) -> (u64, bool) {
        let (mut bytes, mut at_least) = (0, false);
        for query in queries {
            let (_, locations) = self.locations_of(query);
            if locations.contains(&Location::File) {
                continue;
            }
            let at_the_file = match &self.memory {
                Some(memory) => memory.file_bytes(query),
                None => memory::unknown(query),
            };
            // If the location is unknown, the engine may be reading the file after all.
            let is_elsewhere = !locations.contains(&Location::Unknown);
            if is_elsewhere {
                bytes += at_the_file.in_ram_bytes;
            }
            at_least |= at_the_file.unknown_bytes > 0;
            at_least |= !is_elsewhere && at_the_file.in_ram_bytes > 0;
        }
        (bytes, at_least)
    }

    fn last_use(&self, queries: &[TensorQuery]) -> Option<u64> {
        let was_used = |pass: &RecordedPass<'a>| {
            let usage = usage::usage(queries, self.parts.of(pass));
            matches!(usage, ExpectedUsage::Yes { .. })
        };
        self.passes.iter().rposition(was_used).map(one_based)
    }

    fn window(&self) -> Vec<RecordedPass<'a>> {
        let generating: Vec<RecordedPass> = self
            .passes
            .iter()
            .filter(|pass| pass.generates())
            .copied()
            .collect();
        generating[generating.len().saturating_sub(WINDOW)..].to_vec()
    }

    /// The passes since the last generating one.
    fn prompt(&self) -> Vec<RecordedPass<'a>> {
        let generated = self.passes.iter().rposition(RecordedPass::generates);
        self.passes[generated.map_or(0, |last| last + 1)..].to_vec()
    }

    fn run(&self, queries: &[TensorQuery], passes: &[RecordedPass<'a>]) -> ExpectedRange {
        let all_parts = self.parts.of_all(passes);
        let mut run = ExpectedRange {
            traffic: self.traffic(queries, passes),
            need_bytes: usage::needed_ram(queries, &all_parts, &self.folios, |tensor| {
                let memory = self.memory.as_ref();
                memory.is_some_and(|memory| memory.is_total_only(tensor))
            }),
            ..ExpectedRange::default()
        };
        for pass in passes {
            run.passes += 1;
            match usage::usage(queries, self.parts.of(pass)) {
                ExpectedUsage::No => {}
                ExpectedUsage::Yes { .. } => run.used_in += 1,
                ExpectedUsage::Unknown(_) => run.unknown_in += 1,
            }
        }
        match usage::usage(queries, &all_parts) {
            ExpectedUsage::No => {}
            ExpectedUsage::Yes { bytes, at_least } => {
                run.used_bytes = bytes;
                run.at_least = at_least;
            }
            ExpectedUsage::Unknown(_) => run.at_least = true,
        }
        run
    }

    /// None if one of the passes has no interval.
    fn traffic(
        &self,
        queries: &[TensorQuery],
        passes: &[RecordedPass<'a>],
    ) -> Option<crate::DiskTraffic> {
        let mut intervals = disk::intervals(self.all_known, self.model.number);
        let has_interval = |pass: &RecordedPass<'a>| {
            let parts = self.parts.of(pass);
            intervals
                .iter()
                .any(|interval| parts.iter().any(|part| part.is_in(interval)))
        };
        if !passes.iter().all(has_interval) {
            return None;
        }
        let parts = self.parts.of_all(passes);
        let is_partial = parts
            .iter()
            .any(|part| is_partial(self.all_known, self.model, part, &intervals));
        intervals.retain(|interval| parts.iter().any(|part| part.is_in(interval)));
        let traffic = disk::traffic(&self.parts, queries, passes, &intervals)?;
        Some(crate::DiskTraffic {
            is_partial,
            ..traffic
        })
    }
}

/// Whether the pass itself may have read more than its intervals show up to this point. `intervals`
/// are all intervals of the model.
fn is_partial(
    events: &[Event],
    model: &Model,
    pass: &RecordedPass,
    intervals: &[&DiskInterval],
) -> bool {
    let call = pass.begin.call;
    let is_own = |interval: &&&DiskInterval| interval.calls.contains(&call);
    if !intervals.iter().any(|interval| is_own(&interval)) {
        return true;
    }
    let Some(end) = pass.end else {
        // A pass is no longer running once the next one has begun. If its end was missed, its reads
        // are complete when an interval doesn't contain it.
        let passes = passes::of_scheduler(events, model.number, pass.graph.scheduler);
        return passes.last().is_some_and(|last| last.begin.call == call)
            || intervals.last().filter(is_own).is_some();
    };
    let own_intervals = intervals.iter().filter(is_own);
    own_intervals.map(|interval| interval.at).max() < Some(pass.begin.at + end.ns)
}

/// Converts an index into a number that is counted from 1.
fn one_based(index: usize) -> u64 {
    u64::try_from(index + 1).unwrap_or(u64::MAX)
}

/// Expected facts about all passes, in the order in which they began.
pub(crate) fn expected_passes(events: &[Event]) -> Vec<ExpectedPass> {
    let all = passes::all(events);
    let mut expected = Vec::new();
    for (index, pass) in all.iter().enumerate() {
        let Some(model) = model(events, pass.graph.model) else {
            continue;
        };
        let own = passes::passes_of(events, model);
        let Some(this) = own.iter().position(|own| own.begin.call == pass.begin.call) else {
            continue;
        };
        let start = passes::start(events, pass.begin.call).unwrap_or(0);
        let counted = passes::main_scheduler(&events[..start], model);
        let drafts = all[..index]
            .iter()
            .rev()
            .take_while(|other| is_draft_pass_of(events, other, pass, counted))
            .filter(|other| other.begin.tokens > 0)
            .count();
        let next = own.get(this + 1);
        // The pass can't be queried before its scheduler has become the main one.
        let since = model.scheduler_changes.last();
        let since = since.and_then(|(call, _)| passes::start(events, *call));
        let own_lines = until_last_about(events, model, &own[..=this]).len();
        let parts = Parts::new(events, model);
        expected.push(ExpectedPass {
            model: model.number,
            pass: one_based(this),
            call: pass.begin.call,
            // `one_based` adds 1 for the header line, which comes before the first event.
            last_line: one_based(own_lines.max(since.map_or(0, |since| since + 1))),
            began_ns: pass.begin.at,
            ended: match (pass.end, next) {
                (Some(end), _) => ExpectedEnd::Completed { ns: end.ns },
                (None, Some(_)) => ExpectedEnd::Missing,
                (None, None) => ExpectedEnd::Running,
            },
            tokens: pass.begin.tokens,
            outputs: pass.begin.outputs,
            generates: pass.generates(),
            draft_passes: match model.is_draft {
                true => 0,
                false => u32::try_from(drafts).unwrap_or(u32::MAX),
            },
            disk_shared_with: sharing_interval(events, model, &parts, &own, this),
            unattributed_reads: unattributed_reads(events, model, &parts, pass),
            traffic_after_pass: traffic_after_pass(events, model, &parts, pass, next),
            unattributed_reads_after_pass: sum_unattributed(&intervals_after(
                events, model, &parts, pass, next,
            )),
            cache_bytes: pass.graph.cache_bytes,
            read_ahead_bytes: model.read_ahead_bytes,
            text: pass.end.and_then(|end| end.text).map(str::to_owned),
        });
    }
    expected
}

/// Whether `pass` was a draft pass for `this`: either a pass of a draft model, or a pass of the same
/// model on another scheduler. `counted` was the main scheduler until then, so its passes don't
/// count.
fn is_draft_pass_of(
    events: &[Event],
    pass: &RecordedPass,
    this: &RecordedPass,
    counted: u32,
) -> bool {
    match pass.graph.model == this.graph.model {
        true => ![counted, this.graph.scheduler].contains(&pass.graph.scheduler),
        false => model(events, pass.graph.model).is_some_and(|model| model.is_draft),
    }
}

/// The other passes that share an interval with this one.
fn sharing_interval(
    events: &[Event],
    model: &Model,
    parts: &Parts,
    passes: &[RecordedPass],
    this: usize,
) -> Vec<u64> {
    let is_in = |pass: usize, interval: &DiskInterval| {
        let mut parts = parts.of(&passes[pass]).iter();
        parts.any(|part| part.is_in(interval))
    };
    let mut intervals = disk::intervals(events, model.number);
    intervals.retain(|interval| is_in(this, interval));
    let with_it = |other: &usize| intervals.iter().any(|interval| is_in(*other, interval));
    (0..passes.len())
        .filter(|other| *other != this && with_it(other))
        .map(one_based)
        .collect()
}

fn unattributed_reads(
    events: &[Event],
    model: &Model,
    parts: &Parts,
    pass: &RecordedPass,
) -> Option<UnattributedTraffic> {
    let mut intervals = disk::intervals(events, model.number);
    let parts = parts.of(pass);
    let is_partial = parts
        .iter()
        .any(|part| is_partial(events, model, part, &intervals));
    intervals.retain(|interval| parts.iter().any(|part| part.is_in(interval)));
    Some(UnattributedTraffic {
        is_partial,
        ..sum_unattributed(&intervals)?
    })
}

fn sum_unattributed(intervals: &[&DiskInterval]) -> Option<UnattributedTraffic> {
    if intervals.is_empty() {
        return None;
    }
    Some(UnattributedTraffic {
        reread_bytes: intervals.iter().map(|interval| interval.reread_bytes).sum(),
        other_bytes: intervals.iter().map(|interval| interval.other_bytes).sum(),
        is_partial: false,
    })
}

fn traffic_after_pass(
    events: &[Event],
    model: &Model,
    parts: &Parts,
    pass: &RecordedPass,
    next: Option<&RecordedPass>,
) -> Option<crate::DiskTraffic> {
    let intervals = intervals_after(events, model, parts, pass, next);
    if intervals.is_empty() {
        return None;
    }
    disk::traffic(parts, &queries(model, &Part::WholeModel), &[], &intervals)
}

/// The intervals between a pass and the next one. Only draft passes that aren't a part of any pass
/// yet can have run in them.
fn intervals_after<'a>(
    events: &'a [Event],
    model: &Model,
    parts: &Parts,
    pass: &RecordedPass,
    next: Option<&RecordedPass>,
) -> Vec<&'a DiskInterval> {
    let own = parts.of_all(&passes::passes_of(events, model));
    let between = |interval: &&DiskInterval| {
        !own.iter().any(|part| part.is_in(interval))
            && interval.at > pass.begin.at
            && next.is_none_or(|next| interval.at <= next.begin.at)
    };
    let intervals = disk::intervals(events, model.number).into_iter();
    intervals.filter(between).collect()
}

fn model(events: &[Event], number: u32) -> Option<&Model> {
    events.iter().find_map(|event| match event {
        Event::Model(model) if model.number == number => Some(model),
        _ => None,
    })
}

/// Index of a location in [`ExpectedStats::locations`].
fn location_index(location: Location) -> usize {
    match location {
        Location::File => 0,
        Location::Repacked => 1,
        Location::Copied => 2,
        Location::Gpu => 3,
        Location::Unknown => 4,
    }
}
