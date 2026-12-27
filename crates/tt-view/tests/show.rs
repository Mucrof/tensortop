//! Compares the output of `tensortop show` with the known answers of the synthetic recordings.

// The clippy option that allows unwrap in tests only covers functions marked `#[test]`, not the
// helpers in this file.
#![allow(clippy::unwrap_used)]

use tt_fixtures::{Answer, InMemory, MadeRecording, Part, recordings};
use tt_session::recording::Reader;
use tt_session::{EngineState, ModelNo, PassNo, Session};
use tt_view::show;

fn played(recording: &MadeRecording) -> Session {
    let mut session = Session::new(64 << 20);
    for observation in Reader::new(recording.text.as_bytes()).unwrap() {
        session.observe(observation.unwrap()).unwrap();
    }
    session
}

#[test]
fn unloaded_models_are_not_shown() {
    let made = recordings().into_iter().find(|made| made.label == "sleep");
    let mut session = Session::new(64 << 20);
    let (mut without, mut loading) = (0, 0);
    for observation in Reader::new(made.unwrap().text.as_bytes()).unwrap() {
        session.observe(observation.unwrap()).unwrap();
        let models = show::models(&session);
        match session.engine().state {
            EngineState::NoModel => {
                assert!(models.is_empty());
                let known = show::known(&session);
                assert!(known.homes && known.in_ram);
                let begin = match session.models().is_empty() {
                    true => "No model was found in the engine. If it has one, pass its path",
                    false => "The engine has no model loaded. Some servers unload the model",
                };
                let why = show::no_model(&session);
                assert!(why.starts_with(begin), "{why}");
                without += 1;
            }
            EngineState::Loading if models.iter().all(|model| model.pass().is_none()) => {
                let open = show::left_open(&session);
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
        ("homes", "1 tensor is not loaded by default"),
    ];
    for (label, expected) in cases {
        let made = recordings().into_iter().find(|made| made.label == label);
        let session = played(&made.unwrap());
        let said = show::left_open(&session);
        let found = said.iter().any(|sentence| sentence.starts_with(expected));
        assert!(found, "{label}: {said:?}");
        assert_eq!(show::known(&session).homes, label == "homes", "{label}");
    }
}

const HOMES: [&str; 5] = ["file", "repacked", "copied", "GPU", "unknown"];

/// The expected locations. Unknown if no pass has used the tensor and no search has found it.
fn homes(answer: &Answer) -> String {
    if answer.unnamed_bytes > 0 {
        return "unknown".to_owned();
    }
    let bytes = |at: &InMemory| at.in_ram_bytes + at.not_in_ram_bytes + at.unknown_bytes;
    let homes = HOMES.into_iter().zip(&answer.homes);
    let homes = homes.filter(|(_, at)| bytes(at) > 0).map(|(home, _)| home);
    homes.collect::<Vec<&str>>().join("+")
}

fn in_ram(answer: &Answer) -> String {
    let sum = |bytes: fn(&InMemory) -> u64| answer.homes.iter().map(bytes).sum::<u64>();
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
    for made in recordings() {
        let session = played(&made);
        let passes = made.answers.iter().filter(|answer| answer.pass > 0);
        let passes = passes.map(|whole| {
            let after = session.after(ModelNo(whole.model), PassNo(whole.pass));
            (whole, after.unwrap(), &made.answers)
        });
        let now = made.now.iter().map(|whole| {
            let now = session.now(ModelNo(whole.model));
            (whole, now.unwrap(), &made.now)
        });
        for (whole, after, answers) in passes.chain(now) {
            if whole.part != Part::Everything {
                continue;
            }
            let table = show::table(&[after]);
            let what = format!("{}, pass {}:\n{table}", made.label, whole.pass);
            let lines = table.lines().map(|line| line.split_whitespace().collect());
            let lines: Vec<Vec<&str>> = lines.collect();
            let [titles, tensors @ .., last] = &lines[..] else {
                panic!("{what}");
            };
            assert_eq!(
                titles.join(" "),
                "name type bytes in RAM read from",
                "{what}"
            );

            assert_eq!(tensors.len(), after.model().tensors().count(), "{what}");
            let mut sums = [0; 5];
            for ((_, tensor), line) in after.model().tensors().zip(tensors) {
                let [name, ty, bytes, ram, from] = line[..] else {
                    panic!("{line:?} in {what}");
                };
                assert_eq!(
                    (name, ty),
                    (&*tensor.name, &*tensor.ty.to_string()),
                    "{what}"
                );
                assert_eq!(number(bytes), tensor.range.len_bytes(), "{what}");
                for home in from.split('+') {
                    let place = HOMES.iter().position(|known| *known == home);
                    sums[place.unwrap()] += number(bytes);
                }
                let part = Part::Tensor(tensor.name.clone());
                let is_it =
                    |a: &&Answer| (a.model, a.pass, &a.part) == (whole.model, whole.pass, &part);
                if let Some(answer) = answers.iter().find(is_it) {
                    assert_eq!((ram, from), (&*in_ram(answer), &*homes(answer)), "{what}");
                    compared += 1;
                }
            }

            let expected = [
                tensors.len().to_string(),
                "tensors".to_owned(),
                whole.size_bytes.to_string(),
                in_ram(whole),
            ];
            assert_eq!(last[..4], expected, "{what}");
            let at_homes = last[4..].join(" ");
            let mut said = [0; 5];
            for of_home in at_homes.split(", ") {
                let (home, bytes) = of_home.split_once(' ').unwrap();
                said[HOMES.iter().position(|known| *known == home).unwrap()] = number(bytes);
            }
            assert_eq!(said, sums, "{what}");
            // The answers count tensors with an unknown location as part of the file.
            let [file, converted, copied, gpu, unknown] = said;
            let [in_file, in_converted, in_copied, in_gpu, elsewhere] = whole
                .homes
                .map(|at| at.in_ram_bytes + at.not_in_ram_bytes + at.unknown_bytes);
            assert_eq!(
                [converted, copied, gpu],
                [in_converted, in_copied, in_gpu],
                "{what}"
            );
            assert_eq!(file + unknown, in_file + elsewhere, "{what}");
            tables += 1;
        }
    }
    assert!(
        tables > 20 && compared > 100,
        "{tables} tables, {compared} lines"
    );
}
