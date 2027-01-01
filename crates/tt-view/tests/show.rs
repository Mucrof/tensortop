//! Compares the output of `tensortop show` with the known answers of the synthetic recordings.

// The clippy option that allows unwrap in tests only covers functions marked `#[test]`, not the
// helpers in this file.
#![allow(clippy::unwrap_used)]

use tt_fixtures::{ExpectedStats, Part, RamBytes, SyntheticRecording, recordings};
use tt_session::recording::Reader;
use tt_session::{
    EngineState, ModelId, Observation, PassNumber, Reason, Session, Source, SourceState, Time,
};
use tt_view::show;

fn played_session(recording: &SyntheticRecording) -> Session {
    let mut session = Session::new(64 << 20);
    for observation in Reader::new(recording.text.as_bytes()).unwrap() {
        session.observe(observation.unwrap()).unwrap();
    }
    session
}

#[test]
fn unloaded_models_are_not_shown() {
    let recording = recordings()
        .into_iter()
        .find(|recording| recording.label == "sleep");
    let mut session = Session::new(64 << 20);
    let (mut without, mut loading) = (0, 0);
    for observation in Reader::new(recording.unwrap().text.as_bytes()).unwrap() {
        session.observe(observation.unwrap()).unwrap();
        let models = show::models(&session);
        match session.engine().state {
            EngineState::NoModel => {
                assert!(models.is_empty());
                let completeness = show::completeness(&session);
                assert!(completeness.locations && completeness.in_ram);
                let begin = match session.models().is_empty() {
                    true => "No model was found in the engine. If it has one, pass its path",
                    false => "The engine has no model loaded. Some servers unload the model",
                };
                let reason = show::no_model_message(&session);
                assert!(reason.starts_with(begin), "{reason}");
                without += 1;
            }
            EngineState::Loading if models.iter().all(|model| model.pass().is_none()) => {
                let open = show::explain_unknown_values(&session);
                assert!(
                    open[0].starts_with("The model is still loading"),
                    "{open:?}"
                );
                loading += 1;
            }
            _ => {}
        }
    }
    assert!(without > 1 && loading > 1, "{without}, {loading}");
}

#[test]
fn unusable_model_file_is_named() {
    let mut session = Session::new(64 << 20);
    let recording = recordings().into_iter().next().unwrap();
    let start = Reader::new(recording.text.as_bytes()).unwrap().next();
    session.observe(start.unwrap().unwrap()).unwrap();
    let error = "/models/a.gguf: its tensors differ from those in the engine";
    let reason = Reason::BadFile(error.to_owned());
    let changed = Observation::SourceChanged {
        source: Source::Tensors,
        state: SourceState::Unavailable(reason),
        at: Time(0),
    };
    session.observe(changed).unwrap();
    let expected = format!("The engine has a model, but the model file can't be used ({error}).");
    assert_eq!(show::no_model_message(&session), expected);
}

#[test]
fn unknown_values_are_explained() {
    // An engine whose tensors were not found, one with a single unknown tensor, and a model with an
    // MTP layer after its first pass.
    let cases = [
        (
            "waiting",
            "The engine is idle and its tensors were not found",
        ),
        (
            "idle",
            "Tensors with the location \"unknown\" were not used",
        ),
        ("locations", "1 tensor is not used by default"),
    ];
    for (label, expected) in cases {
        let recording = recordings()
            .into_iter()
            .find(|recording| recording.label == label);
        let session = played_session(&recording.unwrap());
        let messages = show::explain_unknown_values(&session);
        let found = messages.iter().any(|message| message.starts_with(expected));
        assert!(found, "{label}: {messages:?}");
        assert_eq!(
            show::completeness(&session).locations,
            label == "locations",
            "{label}"
        );
    }
}

const LOCATIONS: [&str; 5] = ["file", "repacked", "copied", "GPU", "unknown"];

/// The expected locations. Unknown if no pass has used the tensor and no search has found it.
fn locations(expected: &ExpectedStats) -> String {
    if expected.assumed_file_bytes > 0 {
        return "unknown".to_owned();
    }
    let bytes = |at: &RamBytes| at.in_ram_bytes + at.not_in_ram_bytes + at.unknown_bytes;
    let locations = LOCATIONS.into_iter().zip(&expected.locations);
    let locations = locations
        .filter(|(_, at)| bytes(at) > 0)
        .map(|(name, _)| name);
    locations.collect::<Vec<&str>>().join("+")
}

fn in_ram(expected: &ExpectedStats) -> String {
    let sum = |bytes: fn(&RamBytes) -> u64| expected.locations.iter().map(bytes).sum::<u64>();
    match (sum(|at| at.in_ram_bytes), sum(|at| at.unknown_bytes)) {
        (in_ram, 0) => in_ram.to_string(),
        (0, _) => "unknown".to_owned(),
        (in_ram, _) => format!(">={in_ram}"),
    }
}

fn number(word: &str) -> u64 {
    word.parse().unwrap()
}

/// The recordings contain answers for the whole model and for single tensors, except stacked expert
/// tensors.
#[test]
fn table_matches_the_expected_answers() {
    let (mut tables, mut compared) = (0, 0);
    for recording in recordings() {
        let session = played_session(&recording);
        let passes = recording
            .answers
            .iter()
            .filter(|expected| expected.pass > 0);
        let passes = passes.map(|total| {
            let after = session.at_pass(ModelId(total.model), PassNumber(total.pass));
            (total, after.unwrap(), &recording.answers)
        });
        let now = recording.answers_at_end.iter().map(|total| {
            let now = session.current(ModelId(total.model));
            (total, now.unwrap(), &recording.answers_at_end)
        });
        for (total, after, answers) in passes.chain(now) {
            if total.part != Part::WholeModel {
                continue;
            }
            let table = show::table(&[after]);
            let context = format!("{}, pass {}:\n{table}", recording.label, total.pass);
            let lines = table.lines().map(|line| line.split_whitespace().collect());
            let lines: Vec<Vec<&str>> = lines.collect();
            let [titles, tensors @ .., last] = &lines[..] else {
                panic!("{context}");
            };
            assert_eq!(
                titles.join(" "),
                "name type bytes in RAM read from",
                "{context}"
            );

            assert_eq!(tensors.len(), after.model().tensors().count(), "{context}");
            let mut sums = [0; 5];
            for ((_, tensor), line) in after.model().tensors().zip(tensors) {
                let [name, ty, bytes, ram, from] = line[..] else {
                    panic!("{line:?} in {context}");
                };
                assert_eq!(
                    (name, ty),
                    (&*tensor.name, &*tensor.ty.to_string()),
                    "{context}"
                );
                assert_eq!(number(bytes), tensor.range.len_bytes(), "{context}");
                for name in from.split('+') {
                    let index = LOCATIONS.iter().position(|known| *known == name);
                    sums[index.unwrap()] += number(bytes);
                }
                let part = Part::Tensor(tensor.name.clone());
                let is_it = |a: &&ExpectedStats| {
                    (a.model, a.pass, &a.part) == (total.model, total.pass, &part)
                };
                if let Some(expected) = answers.iter().find(is_it) {
                    assert_eq!(
                        (ram, from),
                        (&*in_ram(expected), &*locations(expected)),
                        "{context}"
                    );
                    compared += 1;
                }
            }

            let expected = [
                tensors.len().to_string(),
                "tensors".to_owned(),
                total.size_bytes.to_string(),
                in_ram(total),
            ];
            assert_eq!(last[..4], expected, "{context}");
            let by_location = last[4..].join(" ");
            let mut totals = [0; 5];
            for entry in by_location.split(", ") {
                let (name, bytes) = entry.split_once(' ').unwrap();
                totals[LOCATIONS.iter().position(|known| *known == name).unwrap()] = number(bytes);
            }
            assert_eq!(totals, sums, "{context}");
            // The answers count tensors with an unknown location as part of the file.
            let [file, repacked, copied, gpu, unknown] = totals;
            let [in_file, in_repacked, in_copied, in_gpu, elsewhere] = total
                .locations
                .map(|at| at.in_ram_bytes + at.not_in_ram_bytes + at.unknown_bytes);
            assert_eq!(
                [repacked, copied, gpu],
                [in_repacked, in_copied, in_gpu],
                "{context}"
            );
            assert_eq!(file + unknown, in_file + elsewhere, "{context}");
            tables += 1;
        }
    }
    assert!(
        tables > 20 && compared > 100,
        "{tables} tables, {compared} lines"
    );
}
