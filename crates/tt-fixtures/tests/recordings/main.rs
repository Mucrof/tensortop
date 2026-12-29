//! Compares the expected answers of the recordings with numbers that were calculated by hand.

use std::fs;
use std::sync::LazyLock;

use tt_fixtures::{
    DiskTraffic, ExpectedPass, ExpectedRange, ExpectedStats, ExpectedUsage, Part, RamBytes,
    SyntheticRecording,
};

mod contexts;
mod direct;
mod example;
mod first;
mod idle;
mod locations;
mod long;
mod models;
mod passes;
mod reasons;
mod sleep;
mod units;
mod waiting;

static RECORDINGS: LazyLock<Vec<SyntheticRecording>> = LazyLock::new(tt_fixtures::recordings);

fn recording(label: &str) -> &'static SyntheticRecording {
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

fn find_answer(answers: &[ExpectedStats], model: u32, pass: u64, part: &Part) -> ExpectedStats {
    let mut found = answers
        .iter()
        .filter(|expected| (expected.model, expected.pass, &expected.part) == (model, pass, part));
    let expected = found.next().cloned();
    let which = format!("{part:?} of model {model} after pass {pass}");
    assert!(found.next().is_none(), "two answers for {which}");
    expected.unwrap_or_else(|| panic!("no answer for {which}"))
}

fn at_pass(label: &str, model: u32, pass: u64, part: &Part) -> ExpectedStats {
    find_answer(&recording(label).answers, model, pass, part)
}

fn at_end(label: &str, model: u32, pass: u64, part: &Part) -> ExpectedStats {
    find_answer(&recording(label).answers_at_end, model, pass, part)
}

fn pass(label: &str, model: u32, pass: u64) -> &'static ExpectedPass {
    let passes = &recording(label).passes;
    let mut found = passes
        .iter()
        .filter(|expected| (expected.model, expected.pass) == (model, pass));
    let expected = found.next();
    assert!(
        found.next().is_none(),
        "pass {pass} of model {model} is listed twice"
    );
    expected.unwrap_or_else(|| panic!("no pass {pass} of model {model}"))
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

fn in_ram(in_ram_bytes: u64, not_in_ram_bytes: u64) -> RamBytes {
    RamBytes {
        in_ram_bytes,
        not_in_ram_bytes,
        unknown_bytes: 0,
    }
}

fn unknown(unknown_bytes: u64) -> RamBytes {
    RamBytes {
        unknown_bytes,
        ..NO_BYTES
    }
}

const NO_BYTES: RamBytes = RamBytes {
    in_ram_bytes: 0,
    not_in_ram_bytes: 0,
    unknown_bytes: 0,
};

/// Traffic of a pass: bytes read from disk, how many of these it used, and bytes evicted.
fn traffic(read_bytes: u64, used_bytes: u64, dropped_bytes: u64) -> Option<DiskTraffic> {
    Some(DiskTraffic {
        read_bytes,
        used_bytes,
        at_least: false,
        evicted_bytes: dropped_bytes,
        uncertain: false,
        is_partial: false,
    })
}

/// Like `traffic`, but the pass may have used more than `used_bytes`.
fn traffic_at_least(read_bytes: u64, used_bytes: u64, dropped_bytes: u64) -> Option<DiskTraffic> {
    let exactly = traffic(read_bytes, used_bytes, dropped_bytes);
    exactly.map(|traffic| DiskTraffic {
        at_least: true,
        ..traffic
    })
}

fn exactly(bytes: u64) -> ExpectedUsage {
    ExpectedUsage::Yes {
        bytes,
        at_least: false,
    }
}

fn at_least(bytes: u64) -> ExpectedUsage {
    ExpectedUsage::Yes {
        bytes,
        at_least: true,
    }
}

const EMPTY_RANGE: ExpectedRange = ExpectedRange {
    passes: 0,
    used_in: 0,
    unknown_in: 0,
    used_bytes: 0,
    at_least: false,
    need_bytes: Some(0),
    traffic: Some(DiskTraffic {
        read_bytes: 0,
        used_bytes: 0,
        at_least: false,
        evicted_bytes: 0,
        uncertain: false,
        is_partial: false,
    }),
};

#[test]
fn example_recording_in_repository_is_up_to_date() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../tt-session/tests/example.ttrec"
    );
    let file = fs::read_to_string(path).unwrap_or_else(|error| panic!("{path}: {error}"));
    assert!(
        file == recording("example").text,
        "example.ttrec is outdated, regenerate it: cargo run -p tt-fixtures --example write_example"
    );
}
