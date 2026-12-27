//! Compares the session's answers with expected values from `tt-fixtures`, which were determined
//! without using a session.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeSet;

use tt_fixtures::{
    Answer, Doing, Ended, InMemory, MadeEngine, MadePass, MadeRecording, MadeState, OfNoPiece,
    Part, PassRun, Traffic, Used, Why,
};
use tt_model::{Model, Piece};
use tt_session::recording::Reader;
use tt_session::{
    After, Amount, EngineState, FromDisk, ModelNo, Observation, PassEnd, PassKind, PassNo, Reason,
    Run, Session, SourceState, Use,
};

fn observations(recording: &MadeRecording) -> Vec<Observation> {
    let lines = Reader::new(recording.text.as_bytes()).unwrap();
    lines
        .map(|line| line.unwrap_or_else(|why| panic!("{}: {why}", recording.label)))
        .collect()
}

fn pieces(model: &Model, part: &Part) -> Vec<Piece> {
    let find = |name: &str| {
        model
            .find(name)
            .unwrap_or_else(|| panic!("the model has no tensor {name}"))
    };
    match part {
        Part::Everything => model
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
        Part::Several(parts) => parts.iter().flat_map(|part| pieces(model, part)).collect(),
    }
}

fn why(reason: &Reason) -> Why {
    match reason.clone() {
        Reason::NeedsRoot => Why::NeedsRoot,
        Reason::KernelLacks(what) => Why::KernelLacks(what),
        Reason::KernelRefused(what) => Why::KernelRefused(what),
        Reason::EngineLacks(what) => Why::EngineLacks(what),
        Reason::UnknownLayout(what) => Why::UnknownLayout(what),
        Reason::OtherFile(what) => Why::OtherFile(what),
        Reason::NoFile => Why::NoFile,
        Reason::BadFile(what) => Why::BadFile(what),
        Reason::ComputedOnGpu => Why::OnGpu,
        Reason::LongPass { followed } => Why::LongPass { followed },
        Reason::Lost { records } => Why::Lost { records },
        Reason::NotEnded => Why::NotEnded,
        Reason::RowsAreText => Why::RowsAreText,
        Reason::NotAsked => Why::NotAsked,
    }
}

fn traffic(disk: FromDisk) -> Traffic {
    Traffic {
        read_bytes: disk.read_bytes,
        used_bytes: disk.used.bytes(),
        at_least: matches!(disk.used, Amount::AtLeast(_)),
        dropped_bytes: disk.dropped_bytes,
        uncertain: disk.uncertain,
        so_far: disk.so_far,
    }
}

fn of_no_piece(read: tt_session::OfNoPiece) -> OfNoPiece {
    OfNoPiece {
        again_bytes: read.again_bytes,
        other_bytes: read.other_bytes,
        so_far: read.so_far,
    }
}

fn pass_run(run: &Run<'_>, pieces: &[Piece]) -> PassRun {
    let (uses, set) = (run.uses(pieces), run.working_set(pieces));
    PassRun {
        passes: run.passes(),
        used_in: uses.used,
        unknown_in: uses.unknown,
        used_bytes: set.used.bytes(),
        at_least: matches!(set.used, Amount::AtLeast(_)),
        need_bytes: set.need_bytes,
        traffic: run.disk(pieces).map(traffic),
    }
}

/// Returns the session's answers about `wanted.part`, in a form that can be compared with `wanted`.
fn answer(after: &After<'_>, wanted: &Answer) -> Answer {
    let pieces = pieces(after.model(), &wanted.part);
    let facts = after.facts(&pieces);
    assert_eq!(after.used(&pieces), facts.used, "{:?}", wanted.part);
    assert_eq!(after.disk(&pieces), facts.disk, "{:?}", wanted.part);
    Answer {
        model: wanted.model,
        pass: after.pass().map_or(0, |pass| pass.no.0),
        part: wanted.part.clone(),
        size_bytes: facts.size_bytes,
        homes: facts.homes.all().map(|(_, home)| InMemory {
            in_ram_bytes: home.in_ram_bytes,
            not_in_ram_bytes: home.not_in_ram_bytes,
            unknown_bytes: home.unknown_bytes,
        }),
        unnamed_bytes: facts.homes.unnamed_bytes,
        only_placed_bytes: facts.homes.only_placed_bytes,
        beside_copy_bytes: facts.beside_copy.bytes(),
        beside_at_least: matches!(facts.beside_copy, Amount::AtLeast(_)),
        used: match &facts.used {
            Use::No => Used::No,
            Use::Yes(Amount::Exactly(bytes)) => Used::Yes {
                bytes: *bytes,
                at_least: false,
            },
            Use::Yes(Amount::AtLeast(bytes)) => Used::Yes {
                bytes: *bytes,
                at_least: true,
            },
            Use::Unknown(reason) => Used::Unknown(why(reason)),
        },
        traffic: facts.disk.map(traffic),
        last_use: facts.last_use.map(|pass| pass.0),
        window: pass_run(&after.window(64), &pieces),
        prompt: pass_run(&after.prompt(), &pieces),
    }
}

fn doing(state: EngineState) -> Doing {
    match state {
        EngineState::Waiting => Doing::Waiting,
        EngineState::Live => Doing::Live,
        EngineState::Working => Doing::Working,
        EngineState::Idle => Doing::Idle,
        EngineState::NoPasses => Doing::NoPasses,
        EngineState::NoModel => Doing::NoModel,
        EngineState::Loading => Doing::Loading,
        EngineState::Ended => Doing::Ended,
    }
}

/// Returns what the session knows about the pass that `wanted` describes.
fn pass(session: &Session, wanted: &MadePass) -> MadePass {
    let (model, no) = (ModelNo(wanted.model), PassNo(wanted.pass));
    let pass = session
        .passes(model)
        .find(|pass| pass.no == no)
        .expect("the pass is kept");
    let after = session.after(model, no).expect("the pass is kept");
    let everything = pieces(after.model(), &Part::Everything);
    MadePass {
        model: pass.model.0,
        pass: pass.no.0,
        call: pass.call.0,
        last_line: wanted.last_line,
        began_ns: pass.began.0,
        ended: match pass.end {
            PassEnd::Running => Ended::Running,
            PassEnd::Took { ns } => Ended::Took { ns },
            PassEnd::BrokenOff => Ended::BrokenOff,
        },
        tokens: pass.tokens,
        outputs: pass.outputs,
        generates: pass.kind == PassKind::Generating,
        helpers: pass.helpers,
        disk_shared_with: pass.disk_shared_with.iter().map(|pass| pass.0).collect(),
        read_of_no_piece: after.read_of_no_piece().map(of_no_piece),
        read_afterwards: after.read_afterwards(&everything).map(traffic),
        of_no_piece_afterwards: after.read_of_no_piece_afterwards().map(of_no_piece),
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
        let (mut asked, mut lines) = (0, 0);
        for observation in observations(&recording) {
            session.observe(observation).unwrap();
            lines += 1;
            let loaded = session.models();
            for wanted in &recording.answers {
                let model = ModelNo(wanted.model);
                let about =
                    |pass: &&MadePass| (pass.model, pass.pass) == (wanted.model, wanted.pass);
                let made = recording
                    .passes
                    .iter()
                    .find(about)
                    .expect("the fixture contains the pass");
                if made.last_line <= lines && loaded.contains(&model) {
                    let after = session
                        .after(model, PassNo(wanted.pass))
                        .expect("the pass is kept");
                    let label = &recording.label;
                    assert_eq!(
                        &answer(&after, wanted),
                        wanted,
                        "{label}, after line {lines}"
                    );
                    asked += 1;
                }
            }
        }
        assert!(
            asked >= recording.answers.len(),
            "{}: only {asked} answers were checked",
            recording.label
        );
    }
}

#[test]
fn engine_state_matches_fixtures() {
    let mut said = BTreeSet::new();
    for recording in tt_fixtures::recordings() {
        let mut session = Session::new(usize::MAX);
        for (line, observation) in (1..).zip(observations(&recording)) {
            session.observe(observation).unwrap();
            for wanted in recording.engine.iter().filter(|made| made.line == line) {
                let engine = session.engine();
                let found = MadeEngine {
                    line,
                    does: doing(engine.state),
                    since_ns: engine.since.0,
                };
                assert_eq!(&found, wanted, "{}", recording.label);
                said.insert(wanted.does);
            }
        }
    }
    assert_eq!(said.len(), 8, "one of the states isn't in any fixture");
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
        for wanted in &recording.now {
            let now = session
                .now(ModelNo(wanted.model))
                .expect("the model is loaded");
            assert_eq!(&answer(&now, wanted), wanted, "{label}, now");
        }
        for wanted in &recording.passes {
            assert_eq!(&pass(&session, wanted), wanted, "{label}");
        }
        let states = session.sources().iter().map(|(source, state)| {
            let state = match state {
                SourceState::Working => MadeState::Working,
                SourceState::Off => MadeState::Off,
                SourceState::Missing(reason) => MadeState::Missing(why(reason)),
            };
            (format!("{source:?}").to_lowercase(), state)
        });
        assert_eq!(states.collect::<Vec<_>>(), recording.sources, "{label}");
        let losses = session.losses().iter().filter(|(_, count)| **count > 0);
        let losses = losses.map(|(source, count)| (format!("{source:?}").to_lowercase(), *count));
        assert_eq!(losses.collect::<Vec<_>>(), recording.lost, "{label}");
    }
}
