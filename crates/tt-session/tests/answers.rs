//! Compares the session's answers with expected values from `tt-fixtures`, which were determined
//! without using a session.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeSet;

use tt_fixtures::{
    DiskTraffic, EngineActivity, ExpectedEnd, ExpectedEngineState, ExpectedPass, ExpectedRange,
    ExpectedSourceState, ExpectedStats, ExpectedUsage, Part, RamBytes, SyntheticRecording,
    UnattributedTraffic, UnknownReason,
};
use tt_model::{Model, Piece};
use tt_session::recording::Reader;
use tt_session::{
    Amount, DiskActivity, EngineState, ModelId, ModelView, Observation, PassEnd, PassKind,
    PassNumber, PassRange, Reason, Session, Source, SourceState, Usage,
};

fn observations(recording: &SyntheticRecording) -> Vec<Observation> {
    let lines = Reader::new(recording.text.as_bytes()).unwrap();
    lines
        .map(|line| line.unwrap_or_else(|error| panic!("{}: {error}", recording.label)))
        .collect()
}

fn pieces(model: &Model, part: &Part) -> Vec<Piece> {
    let find = |name: &str| {
        model
            .find(name)
            .unwrap_or_else(|| panic!("the model has no tensor {name}"))
    };
    match part {
        Part::WholeModel => model
            .tensors()
            .map(|(tensor, _)| Piece::Tensor(tensor))
            .collect(),
        Part::Tensor(name) => vec![Piece::Tensor(find(name))],
        Part::Expert { tensors, expert } => {
            let slice = |name: &String| Piece::Slice {
                tensor: find(name),
                expert: *expert,
            };
            tensors.iter().map(slice).collect()
        }
        Part::Rows {
            tensor,
            first,
            rows,
        } => {
            vec![Piece::Rows {
                tensor: find(tensor),
                first: *first,
                count: *rows,
            }]
        }
        Part::Bytes { tensor, start, end } => {
            vec![Piece::Bytes {
                tensor: find(tensor),
                start: *start,
                end: *end,
            }]
        }
        Part::Union(parts) => parts.iter().flat_map(|part| pieces(model, part)).collect(),
    }
}

fn unknown_reason(reason: &Reason) -> UnknownReason {
    match reason.clone() {
        Reason::NeedsRoot => UnknownReason::NeedsRoot,
        Reason::KernelLacks(context) => UnknownReason::KernelLacks(context),
        Reason::KernelRejected(context) => UnknownReason::KernelRejected(context),
        Reason::EngineLacks(context) => UnknownReason::EngineLacks(context),
        Reason::UnknownLayout(context) => UnknownReason::UnknownLayout(context),
        Reason::UnsupportedEngine(context) => UnknownReason::UnsupportedEngine(context),
        Reason::OtherFile(context) => UnknownReason::OtherFile(context),
        Reason::NoFile => UnknownReason::NoFile,
        Reason::BadFile(context) => UnknownReason::BadFile(context),
        Reason::ComputedOnGpu => UnknownReason::OnGpu,
        Reason::LongPass { traced } => UnknownReason::LongPass { traced },
        Reason::Lost { events: records } => UnknownReason::Lost { events: records },
        Reason::NotEnded => UnknownReason::NotEnded,
        Reason::RowsRevealText => UnknownReason::RowsRevealText,
        Reason::Disabled => UnknownReason::Disabled,
    }
}

fn disk_traffic(disk: DiskActivity) -> DiskTraffic {
    DiskTraffic {
        read_bytes: disk.read_bytes,
        used_bytes: disk.used.bytes(),
        at_least: matches!(disk.used, Amount::AtLeast(_)),
        evicted_bytes: disk.evicted_bytes,
        uncertain: disk.uncertain,
        is_partial: disk.is_partial,
    }
}

fn unattributed_traffic(read: tt_session::UnattributedReads) -> UnattributedTraffic {
    UnattributedTraffic {
        reread_bytes: read.reread_bytes,
        other_bytes: read.other_bytes,
        is_partial: read.is_partial,
    }
}

fn expected_range(run: &PassRange<'_>, pieces: &[Piece]) -> ExpectedRange {
    let (count, set) = (run.use_count(pieces), run.working_set(pieces));
    ExpectedRange {
        passes: run.passes(),
        used_in: count.used,
        unknown_in: count.unknown,
        used_bytes: set.used.bytes(),
        at_least: matches!(set.used, Amount::AtLeast(_)),
        need_bytes: set.need_bytes,
        traffic: run.disk(pieces).map(disk_traffic),
    }
}

/// Returns the session's answers about `wanted.part`, in a form that can be compared with
/// `expected`.
fn stats(after: &ModelView<'_>, expected: &ExpectedStats) -> ExpectedStats {
    let pieces = pieces(after.model(), &expected.part);
    let stats = after.stats(&pieces);
    assert_eq!(after.usage(&pieces), stats.used, "{:?}", expected.part);
    assert_eq!(after.disk(&pieces), stats.disk, "{:?}", expected.part);
    ExpectedStats {
        model: expected.model,
        pass: after.pass().map_or(0, |pass| pass.number.0),
        part: expected.part.clone(),
        size_bytes: stats.size_bytes,
        locations: stats.locations.all().map(|(_, residency)| RamBytes {
            in_ram_bytes: residency.in_ram_bytes,
            not_in_ram_bytes: residency.not_in_ram_bytes,
            unknown_bytes: residency.unknown_bytes,
        }),
        assumed_file_bytes: stats.locations.assumed_file_bytes,
        scan_only_bytes: stats.locations.scan_only_bytes,
        unused_cache_bytes: stats.unused_cache.bytes(),
        unused_cache_at_least: matches!(stats.unused_cache, Amount::AtLeast(_)),
        usage: match &stats.used {
            Usage::No => ExpectedUsage::No,
            Usage::Yes(Amount::Exactly(bytes)) => ExpectedUsage::Yes {
                bytes: *bytes,
                at_least: false,
            },
            Usage::Yes(Amount::AtLeast(bytes)) => ExpectedUsage::Yes {
                bytes: *bytes,
                at_least: true,
            },
            Usage::Unknown(reason) => ExpectedUsage::Unknown(unknown_reason(reason)),
        },
        traffic: stats.disk.map(disk_traffic),
        last_use: stats.last_use.map(|pass| pass.0),
        window: expected_range(&after.window(PassKind::Generating, 64), &pieces),
        prompt: expected_range(&after.prompt(), &pieces),
    }
}

fn activity(state: EngineState) -> EngineActivity {
    match state {
        EngineState::Waiting => EngineActivity::Waiting,
        EngineState::Live => EngineActivity::Live,
        EngineState::Working => EngineActivity::Working,
        EngineState::Encoding => panic!("the recording has no encoder"),
        EngineState::Idle => EngineActivity::Idle,
        EngineState::NoPasses => EngineActivity::NoPasses,
        EngineState::NoModel => EngineActivity::NoModel,
        EngineState::Loading => EngineActivity::Loading,
        EngineState::Ended => EngineActivity::Ended,
    }
}

/// Returns what the session knows about the pass that `expected` describes.
fn pass(session: &Session, expected: &ExpectedPass) -> ExpectedPass {
    let (model, id) = (ModelId(expected.model), PassNumber(expected.pass));
    let pass = session
        .passes(model)
        .find(|pass| pass.number == id)
        .expect("the pass is kept");
    let after = session.at_pass(model, id).expect("the pass is kept");
    let everything = pieces(after.model(), &Part::WholeModel);
    ExpectedPass {
        model: pass.model.0,
        pass: pass.number.0,
        call: pass.call.0,
        last_line: expected.last_line,
        began_ns: pass.began.0,
        ended: match pass.end {
            PassEnd::Running => ExpectedEnd::Running,
            PassEnd::Completed { ns } => ExpectedEnd::Completed {
                ns: ns.expect("the generated recordings contain all times"),
            },
            PassEnd::Missing => ExpectedEnd::Missing,
        },
        tokens: pass.tokens,
        outputs: pass.outputs,
        generates: pass.kind == PassKind::Generating,
        draft_passes: pass.draft_passes,
        disk_shared_with: pass.disk_shared_with.iter().map(|pass| pass.0).collect(),
        unattributed_reads: after.unattributed_reads().map(unattributed_traffic),
        traffic_after_pass: after.reads_after_pass(&everything).map(disk_traffic),
        unattributed_reads_after_pass: after
            .unattributed_reads_after_pass()
            .map(unattributed_traffic),
        cache_bytes: after.cache_bytes(),
        read_ahead_bytes: after.read_ahead_bytes(),
        text: pass.text.clone(),
    }
}

/// The answers about a pass are final after the last line that concerns it. From there on, they are
/// checked again after every line.
#[test]
fn answers_match_fixtures_after_every_line() {
    for recording in tt_fixtures::recordings() {
        let mut session = Session::new(usize::MAX);
        let (mut queries, mut lines) = (0, 0);
        for observation in observations(&recording) {
            session.observe(observation).unwrap();
            lines += 1;
            let models = session.models();
            for expected in &recording.answers {
                let model = ModelId(expected.model);
                let about = |pass: &&ExpectedPass| {
                    (pass.model, pass.pass) == (expected.model, expected.pass)
                };
                let pass = recording
                    .passes
                    .iter()
                    .find(about)
                    .expect("the fixture contains the pass");
                if pass.last_line <= lines && models.contains(&model) {
                    let after = session
                        .at_pass(model, PassNumber(expected.pass))
                        .expect("the pass is kept");
                    let label = &recording.label;
                    assert_eq!(
                        &stats(&after, expected),
                        expected,
                        "{label}, after line {lines}"
                    );
                    queries += 1;
                }
            }
        }
        assert!(
            queries >= recording.answers.len(),
            "{}: only {queries} answers were checked",
            recording.label
        );
    }
}

#[test]
fn engine_state_matches_fixtures() {
    let mut activities = BTreeSet::new();
    for recording in tt_fixtures::recordings() {
        let mut session = Session::new(usize::MAX);
        for (line, observation) in (1..).zip(observations(&recording)) {
            session.observe(observation).unwrap();
            for expected in recording
                .engine_states
                .iter()
                .filter(|expected| expected.line == line)
            {
                let engine = session.engine();
                let found = ExpectedEngineState {
                    line,
                    activity: activity(engine.state),
                    since_ns: engine.since.0,
                };
                assert_eq!(&found, expected, "{}", recording.label);
                activities.insert(expected.activity);
            }
        }
    }
    assert_eq!(
        activities.len(),
        8,
        "one of the states isn't in any fixture"
    );
}

/// The key of a source in a recording.
fn key(source: Source) -> String {
    let key = match source {
        Source::Tensors => "tensors",
        Source::Experts => "experts",
        Source::Encoders => "encoders",
        Source::Ram => "ram",
        Source::Disk => "disk",
        Source::Accessed => "accessed",
        Source::Text => "text",
    };
    key.to_owned()
}

#[test]
fn final_state_matches_fixtures() {
    for recording in tt_fixtures::recordings() {
        let label = &recording.label;
        let mut session = Session::new(usize::MAX);
        for observation in observations(&recording) {
            session.observe(observation).unwrap();
        }
        let models: Vec<u32> = session.models().iter().map(|model| model.0).collect();
        assert_eq!(models, recording.models, "{label}");
        assert_eq!(session.engine().swap_bytes, recording.swap_bytes, "{label}");
        for expected in &recording.answers_at_end {
            let now = session
                .current(ModelId(expected.model))
                .expect("the model is loaded");
            assert_eq!(&stats(&now, expected), expected, "{label}, now");
        }
        for expected in &recording.passes {
            assert_eq!(&pass(&session, expected), expected, "{label}");
        }
        let states = session.sources().iter().map(|(source, state)| {
            let state = match state {
                SourceState::Working => ExpectedSourceState::Working,
                SourceState::Off => ExpectedSourceState::Off,
                SourceState::Unavailable(reason) => {
                    ExpectedSourceState::Unavailable(unknown_reason(reason))
                }
            };
            (key(*source), state)
        });
        assert_eq!(states.collect::<Vec<_>>(), recording.sources, "{label}");
        let losses = session.losses().iter().filter(|(_, count)| **count > 0);
        let losses = losses.map(|(source, count)| (key(*source), *count));
        assert_eq!(losses.collect::<Vec<_>>(), recording.lost, "{label}");
    }
}
