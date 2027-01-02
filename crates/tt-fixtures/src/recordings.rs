//! The synthetic recordings.
//!
//! Each one is a sequence of events that a real engine could have caused: whatever a pass uses from
//! the file is already in RAM, or it is read during that pass.

use crate::answers::{expected_passes, stats_at_end, stats_of_passes};
use crate::event::{
    Access, DiskInterval, Event, ExpertSelection, Location, Model, PageRun, Read, Tensor,
    UsedExperts,
};
use crate::{ExpectedEngineState, ExpectedSourceState, Part, SyntheticRecording};

mod accessed;
mod builder;
mod contexts;
mod direct;
mod example;
mod first;
mod folios;
mod idle;
mod kinds;
mod locations;
mod long;
mod models;
mod passes;
#[cfg(test)]
mod possible;
mod reasons;
mod sleep;
mod states;
mod waiting;

use builder::RecordingBuilder;

/// Returns all synthetic recordings with the expected answers.
pub fn recordings() -> Vec<SyntheticRecording> {
    scenarios().iter().map(recording).collect()
}

fn scenarios() -> Vec<Scenario> {
    vec![
        first::first(),
        waiting::waiting(),
        waiting::attached(),
        states::states(),
        sleep::sleep(),
        locations::locations(),
        idle::idle(),
        idle::asked(),
        reasons::reasons(),
        passes::passes(),
        folios::units(),
        kinds::kinds(),
        models::models(),
        long::long(),
        contexts::contexts(),
        contexts::smaller(),
        contexts::back(),
        contexts::encoder(),
        accessed::accessed(),
        direct::direct(),
        example::example(),
    ]
}

/// A recording before it is converted to text.
struct Scenario {
    label: &'static str,
    header: Header,
    events: Vec<Event>,
    /// Expected engine state after some of the lines.
    engine_states: Vec<ExpectedEngineState>,
    /// The parts of each model for which answers are computed.
    parts: Vec<(u32, Vec<Part>)>,
    /// The passes for which answers are computed. Empty means all of them.
    after: Vec<u64>,
    /// Add an unknown key to every line, as a later version of the format might have.
    add_unknown_keys: bool,
}

/// Contents of the header line.
struct Header {
    /// JSON keys that follow the version, each with a trailing comma. Can be empty.
    json_fields: &'static str,
    sources: Vec<(&'static str, ExpectedSourceState)>,
}

/// The sources, in the order in which they are reported.
const SOURCES: [&str; 7] = [
    "tensors", "experts", "encoders", "ram", "disk", "accessed", "text",
];

impl Header {
    /// A header without date and machine. All sources that are on by default work.
    fn default_header() -> Header {
        let state = |source| match source {
            "accessed" | "text" => ExpectedSourceState::Off,
            _ => ExpectedSourceState::Working,
        };
        Header {
            json_fields: "",
            sources: SOURCES.map(|source| (source, state(source))).to_vec(),
        }
    }

    /// The same, with the text source turned on.
    fn header_with_text() -> Header {
        let mut head = Header::default_header();
        head.sources.retain(|(source, _)| *source != "text");
        head.sources.push(("text", ExpectedSourceState::Working));
        head
    }

    fn line(&self) -> String {
        let sources: Vec<String> = self
            .sources
            .iter()
            .map(|(source, state)| format!(r#""{source}":{}"#, crate::event::state_text(state)))
            .collect();
        format!(
            r#"{{"tensortop":4,"version":"0.1.0",{}"made_up":true,"page":4096,"sources":{{{}}}}}"#,
            self.json_fields,
            sources.join(",")
        )
    }
}

/// Converts a story to text and computes the expected answers.
fn recording(scenario: &Scenario) -> SyntheticRecording {
    let events = &scenario.events;
    let loaded = loaded_at_end(events);
    let mut answers = Vec::new();
    let mut now = Vec::new();
    for event in events {
        let Event::Model(model) = event else {
            continue;
        };
        for (_, parts) in scenario
            .parts
            .iter()
            .filter(|(number, _)| *number == model.number)
        {
            answers.extend(stats_of_passes(events, model, parts, &scenario.after));
            if loaded.contains(&model.number) {
                now.extend(stats_at_end(events, model, parts));
            }
        }
    }
    SyntheticRecording {
        label: scenario.label.to_owned(),
        text: to_text(scenario),
        passes: expected_passes(events),
        answers,
        answers_at_end: now,
        models: loaded,
        sources: sources_at_end(&scenario.header, events),
        lost: lost(events),
        engine_states: scenario.engine_states.clone(),
        swap_bytes: events.iter().rev().find_map(|event| match event {
            Event::Counters { swap_bytes, .. } => Some(*swap_bytes),
            _ => None,
        }),
    }
}

fn to_text(scenario: &Scenario) -> String {
    let lines = scenario.events.iter().map(Event::line);
    let mut text = String::new();
    for mut line in std::iter::once(scenario.header.line()).chain(lines) {
        if scenario.add_unknown_keys && line.pop().is_some() {
            line.push_str(r#","mood":{"calm":[-1.5e3,null,true,"}\"]"]}}"#);
        }
        text.push_str(&line);
        text.push('\n');
    }
    text
}

/// The models that are loaded at the end, draft models last. If none is loaded, the one that was
/// unloaded last. No story ends with two models being unloaded at the same time.
fn loaded_at_end(events: &[Event]) -> Vec<u32> {
    let (mut loaded, mut last_unload) = (Vec::new(), None);
    for event in events {
        match event {
            Event::Model(Model { number: model, .. })
            | Event::ModelLoading { model, .. }
            | Event::ModelLoaded { model, .. }
                if !loaded.contains(model) =>
            {
                loaded.push(*model);
            }
            Event::ModelUnloaded { model, .. } => {
                loaded.retain(|other| other != model);
                last_unload = Some(*model);
            }
            _ => {}
        }
    }
    if loaded.is_empty() {
        return last_unload.into_iter().collect();
    }
    let is_draft = |number: &u32| {
        let mut models = events.iter().filter_map(|event| match event {
            Event::Model(model) if model.number == *number => Some(model.is_draft),
            _ => None,
        });
        models.next()
    };
    loaded.sort_by_key(is_draft);
    loaded
}

fn sources_at_end(head: &Header, events: &[Event]) -> Vec<(String, ExpectedSourceState)> {
    let latest = |source: &str| {
        let changes = events.iter().rev().filter_map(|event| match event {
            Event::Source { source, state, .. } => Some((source, state)),
            _ => None,
        });
        let first = head.sources.iter().map(|(source, state)| (source, state));
        let mut states = changes.chain(first).filter(|(other, _)| **other == source);
        // A source that isn't listed is off.
        states
            .next()
            .map_or(ExpectedSourceState::Off, |(_, state)| state.clone())
    };
    let states = SOURCES
        .iter()
        .map(|source| ((*source).to_owned(), latest(source)));
    states.collect()
}

/// Number of lost observations, for every source that lost any.
fn lost(events: &[Event]) -> Vec<(String, u64)> {
    let count = |wanted: &str| -> u64 {
        let counts = events.iter().filter_map(|event| match event {
            Event::Lost { source, count, .. } if *source == wanted => Some(*count),
            _ => None,
        });
        counts.sum()
    };
    let sums = SOURCES
        .iter()
        .map(|source| ((*source).to_owned(), count(source)));
    sums.filter(|(_, count)| *count > 0).collect()
}

/// An F32 tensor.
fn tensor(name: &str, shape: &[u64], offset_bytes: u64) -> Tensor {
    Tensor {
        name: name.to_owned(),
        type_number: 0,
        shape: shape.to_vec(),
        file: 0,
        offset_bytes,
        size_bytes: shape.iter().product::<u64>() * 4,
        experts: None,
    }
}

/// A stacked F32 tensor with one matrix per expert.
fn expert_tensor(name: &str, matrix: [u64; 2], experts: u32, offset_bytes: u64) -> Tensor {
    let shape = [matrix[0], matrix[1], u64::from(experts)];
    Tensor {
        experts: Some(experts),
        ..tensor(name, &shape, offset_bytes)
    }
}

/// Pages of the first file, in folios of one page.
fn pages(first: u64, pages: u64) -> PageRun {
    pages_in_folios(first, pages, 0)
}

/// Pages of the first file, in folios of `2^unit` pages.
fn pages_in_folios(first: u64, pages: u64, folio: u32) -> PageRun {
    PageRun {
        file: 0,
        first,
        pages,
        folio_order: folio,
    }
}

/// An interval with these compute calls and no disk traffic for this model.
fn idle_interval(model: u32, calls: &[u64]) -> DiskInterval {
    DiskInterval {
        calls: calls.to_vec(),
        at: 0,
        model,
        read: Vec::new(),
        evicted: Vec::new(),
        tables: Vec::new(),
        direct: Vec::new(),
        direct_tables: Vec::new(),
        reread_bytes: 0,
        other_bytes: 0,
        uncertain: false,
    }
}

/// What a pass reads: the index of each tensor in the model, how it is read, and its location.
fn reads(accesses: &[(usize, Access, Location)]) -> Vec<Read> {
    accesses
        .iter()
        .map(|&(tensor, access, location)| Read {
            tensor,
            access,
            location,
        })
        .collect()
}

fn known_experts(experts: &[u32]) -> UsedExperts {
    UsedExperts {
        experts: experts.to_vec(),
        incomplete: None,
    }
}

/// The whole model, every tensor, and every expert of these sets.
fn all_parts(model: &Model, sets: &[ExpertSelection]) -> Vec<Part> {
    let mut parts = vec![Part::WholeModel];
    parts.extend(
        model
            .tensors
            .iter()
            .map(|tensor| Part::Tensor(tensor.name.clone())),
    );
    for set in sets {
        let tensors: Vec<&Tensor> = set
            .tensors
            .iter()
            .map(|index| &model.tensors[*index])
            .collect();
        let experts = tensors.first().and_then(|tensor| tensor.experts);
        parts.extend((0..experts.unwrap_or(0)).map(|expert| Part::Expert {
            tensors: tensors.iter().map(|tensor| tensor.name.clone()).collect(),
            expert,
        }));
    }
    parts
}
