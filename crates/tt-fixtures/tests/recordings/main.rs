//! Compares the expected answers of the recordings with numbers that were calculated by hand.

use std::fs;
use std::sync::LazyLock;

use tt_fixtures::{Answer, InMemory, MadePass, MadeRecording, Part, PassRun, Traffic, Used};

mod contexts;
mod example;
mod first;
mod homes;
mod idle;
mod long;
mod models;
mod passes;
mod reasons;
mod sleep;
mod units;
mod waiting;

static RECORDINGS: LazyLock<Vec<MadeRecording>> = LazyLock::new(tt_fixtures::recordings);

fn recording(label: &str) -> &'static MadeRecording {
    let mut found = RECORDINGS
        .iter()
        .filter(|recording| recording.label == label);
    let recording = found.next();
    assert!(
        found.next().is_none(),
        "two recordings have the label {label}"
    );
    recording.unwrap_or_else(|| panic!("no recording has the label {label}"))
}

fn find_answer(answers: &[Answer], model: u32, pass: u64, part: &Part) -> Answer {
    let mut found = answers
        .iter()
        .filter(|answer| (answer.model, answer.pass, &answer.part) == (model, pass, part));
    let answer = found.next().cloned();
    let which = format!("{part:?} of model {model} after pass {pass}");
    assert!(found.next().is_none(), "two answers for {which}");
    answer.unwrap_or_else(|| panic!("no answer for {which}"))
}

fn after(label: &str, model: u32, pass: u64, part: &Part) -> Answer {
    find_answer(&recording(label).answers, model, pass, part)
}

fn at_the_end(label: &str, model: u32, pass: u64, part: &Part) -> Answer {
    find_answer(&recording(label).now, model, pass, part)
}

fn pass(label: &str, model: u32, pass: u64) -> &'static MadePass {
    let passes = &recording(label).passes;
    let mut found = passes
        .iter()
        .filter(|made| (made.model, made.pass) == (model, pass));
    let made = found.next();
    assert!(
        found.next().is_none(),
        "pass {pass} of model {model} is listed twice"
    );
    made.unwrap_or_else(|| panic!("no pass {pass} of model {model}"))
}

fn tensor(name: &str) -> Part {
    Part::Tensor(name.to_owned())
}

fn expert(tensors: &[&str], expert: u32) -> Part {
    Part::Expert {
        tensors: tensors.iter().map(|name| (*name).to_owned()).collect(),
        expert,
    }
}

fn rows(tensor: &str, first: u64, rows: u64) -> Part {
    Part::Rows {
        tensor: tensor.to_owned(),
        first,
        rows,
    }
}

fn in_ram(in_ram_bytes: u64, not_in_ram_bytes: u64) -> InMemory {
    InMemory {
        in_ram_bytes,
        not_in_ram_bytes,
        unknown_bytes: 0,
    }
}

fn unknown(unknown_bytes: u64) -> InMemory {
    InMemory {
        unknown_bytes,
        ..NOWHERE
    }
}

const NOWHERE: InMemory = InMemory {
    in_ram_bytes: 0,
    not_in_ram_bytes: 0,
    unknown_bytes: 0,
};

/// Traffic of a pass: bytes read from disk, how many of these it used, and bytes evicted.
fn moved(read_bytes: u64, used_bytes: u64, dropped_bytes: u64) -> Option<Traffic> {
    Some(Traffic {
        read_bytes,
        used_bytes,
        at_least: false,
        dropped_bytes,
        uncertain: false,
        so_far: false,
    })
}

/// Like `moved`, but the pass may have used more than `used_bytes`.
fn moved_at_least(read_bytes: u64, used_bytes: u64, dropped_bytes: u64) -> Option<Traffic> {
    let exactly = moved(read_bytes, used_bytes, dropped_bytes);
    exactly.map(|traffic| Traffic {
        at_least: true,
        ..traffic
    })
}

fn exactly(bytes: u64) -> Used {
    Used::Yes {
        bytes,
        at_least: false,
    }
}

fn at_least(bytes: u64) -> Used {
    Used::Yes {
        bytes,
        at_least: true,
    }
}

const NO_PASSES: PassRun = PassRun {
    passes: 0,
    used_in: 0,
    unknown_in: 0,
    used_bytes: 0,
    at_least: false,
    need_bytes: Some(0),
    traffic: Some(Traffic {
        read_bytes: 0,
        used_bytes: 0,
        at_least: false,
        dropped_bytes: 0,
        uncertain: false,
        so_far: false,
    }),
};

#[test]
fn example_recording_in_repository_is_up_to_date() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../tt-session/tests/example.ttrec"
    );
    let file = fs::read_to_string(path).unwrap_or_else(|why| panic!("{path}: {why}"));
    assert!(
        file == recording("example").text,
        "example.ttrec is outdated, regenerate it: cargo run -p tt-fixtures --example write_example"
    );
}
