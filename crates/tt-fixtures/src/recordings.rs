//! The synthetic recordings.
//!
//! Each one is a sequence of events that a real engine could have caused: whatever a pass uses from
//! the file is already in RAM, or it is read during that pass.

use crate::answers::{after_each_pass, at_the_end, made_passes};
use crate::story::{Chosen, Disk, Event, Home, How, Model, Read, Run, Set, Tensor};
use crate::{MadeEngine, MadeRecording, MadeState, Part};

mod contexts;
mod example;
mod first;
mod homes;
mod idle;
mod long;
mod models;
mod passes;
#[cfg(test)]
mod possible;
mod reasons;
mod sleep;
mod states;
mod teller;
mod units;
mod waiting;

use teller::Teller;

/// Returns all synthetic recordings with the expected answers.
pub fn recordings() -> Vec<MadeRecording> {
    stories().iter().map(recording).collect()
}

fn stories() -> Vec<Story> {
    vec![
        first::first(),
        waiting::waiting(),
        waiting::attached(),
        states::states(),
        sleep::sleep(),
        homes::homes(),
        idle::idle(),
        idle::asked(),
        reasons::reasons(),
        passes::passes(),
        units::units(),
        models::models(),
        long::long(),
        contexts::contexts(),
        contexts::smaller(),
        contexts::back(),
        example::example(),
    ]
}

/// A recording before it is converted to text.
struct Story {
    label: &'static str,
    head: Head,
    events: Vec<Event>,
    /// Expected engine state after some of the lines.
    engine: Vec<MadeEngine>,
    /// The parts of each model for which answers are computed.
    parts: Vec<(u32, Vec<Part>)>,
    /// The passes for which answers are computed. Empty means all of them.
    after: Vec<u64>,
    /// Add an unknown key to every line, as a later version of the format might have.
    odd_keys: bool,
}

/// Contents of the header line.
struct Head {
    /// JSON keys that follow the version, each with a trailing comma. Can be empty.
    about: &'static str,
    sources: Vec<(&'static str, MadeState)>,
}

/// The sources, in the order in which they are reported.
const SOURCES: [&str; 6] = ["tensors", "experts", "ram", "disk", "touched", "text"];

impl Head {
    /// A header without date and machine. All sources that are on by default work.
    fn plain() -> Head {
        let state = |source| match source {
            "touched" | "text" => MadeState::Off,
            _ => MadeState::Working,
        };
        Head {
            about: "",
            sources: SOURCES.map(|source| (source, state(source))).to_vec(),
        }
    }

    /// The same, with the text source turned on.
    fn with_text() -> Head {
        let mut head = Head::plain();
        head.sources.retain(|(source, _)| *source != "text");
        head.sources.push(("text", MadeState::Working));
        head
    }

    fn line(&self) -> String {
        let sources: Vec<String> = self
            .sources
            .iter()
            .map(|(source, state)| format!(r#""{source}":{}"#, crate::story::state_text(state)))
            .collect();
        format!(
            r#"{{"tensortop":1,"version":"0.1.0",{}"made_up":true,"page":4096,"sources":{{{}}}}}"#,
            self.about,
            sources.join(",")
        )
    }
}

/// Converts a story to text and computes the expected answers.
fn recording(story: &Story) -> MadeRecording {
    let events = &story.events;
    let there = loaded_at_the_end(events);
    let mut answers = Vec::new();
    let mut now = Vec::new();
    for event in events {
        let Event::Model(model) = event else {
            continue;
        };
        for (_, parts) in story
            .parts
            .iter()
            .filter(|(number, _)| *number == model.number)
        {
            answers.extend(after_each_pass(events, model, parts, &story.after));
            if there.contains(&model.number) {
                now.extend(at_the_end(events, model, parts));
            }
        }
    }
    MadeRecording {
        label: story.label.to_owned(),
        text: written(story),
        passes: made_passes(events),
        answers,
        now,
        models: there,
        sources: sources_at_the_end(&story.head, events),
        lost: lost(events),
        engine: story.engine.clone(),
        swap_bytes: events.iter().rev().find_map(|event| match event {
            Event::Alive { swap_bytes, .. } => Some(*swap_bytes),
            _ => None,
        }),
    }
}

fn written(story: &Story) -> String {
    let lines = story.events.iter().map(Event::line);
    let mut text = String::new();
    for mut line in std::iter::once(story.head.line()).chain(lines) {
        if story.odd_keys && line.pop().is_some() {
            line.push_str(r#","mood":{"calm":[-1.5e3,null,true,"}\"]"]}}"#);
        }
        text.push_str(&line);
        text.push('\n');
    }
    text
}

/// The models that are loaded at the end, draft models last. If none is loaded, the one that was
/// unloaded last. No story ends with two models being unloaded at the same time.
fn loaded_at_the_end(events: &[Event]) -> Vec<u32> {
    let (mut there, mut last_gone) = (Vec::new(), None);
    for event in events {
        match event {
            Event::Model(Model { number: model, .. })
            | Event::ModelLoading { model, .. }
            | Event::ModelLoaded { model, .. }
                if !there.contains(model) =>
            {
                there.push(*model);
            }
            Event::ModelGone { model, .. } => {
                there.retain(|other| other != model);
                last_gone = Some(*model);
            }
            _ => {}
        }
    }
    if there.is_empty() {
        return last_gone.into_iter().collect();
    }
    let helps = |number: &u32| {
        let mut models = events.iter().filter_map(|event| match event {
            Event::Model(model) if model.number == *number => Some(model.helps),
            _ => None,
        });
        models.next()
    };
    there.sort_by_key(helps);
    there
}

fn sources_at_the_end(head: &Head, events: &[Event]) -> Vec<(String, MadeState)> {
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
            .map_or(MadeState::Off, |(_, state)| state.clone())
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
fn stack(name: &str, matrix: [u64; 2], experts: u32, offset_bytes: u64) -> Tensor {
    let shape = [matrix[0], matrix[1], u64::from(experts)];
    Tensor {
        experts: Some(experts),
        ..tensor(name, &shape, offset_bytes)
    }
}

/// Pages of the first file, in folios of one page.
fn pages(first: u64, pages: u64) -> Run {
    pages_in_units(first, pages, 0)
}

/// Pages of the first file, in folios of `2^unit` pages.
fn pages_in_units(first: u64, pages: u64, unit: u32) -> Run {
    Run {
        file: 0,
        first,
        pages,
        unit,
    }
}

/// An interval with these compute calls and no disk traffic for this model.
fn quiet(model: u32, calls: &[u64]) -> Disk {
    Disk {
        calls: calls.to_vec(),
        at: 0,
        model,
        read: Vec::new(),
        gone: Vec::new(),
        tables: Vec::new(),
        again_bytes: 0,
        other_bytes: 0,
        uncertain: false,
    }
}

/// What a pass reads: the index of each tensor in the model, how it is read, and its location.
fn reads(ways: &[(usize, How, Home)]) -> Vec<Read> {
    ways.iter()
        .map(|&(tensor, how, home)| Read { tensor, how, home })
        .collect()
}

fn known(experts: &[u32]) -> Chosen {
    Chosen {
        seen: experts.to_vec(),
        missing: None,
    }
}

/// The whole model, every tensor, and every expert of these sets.
fn all_parts(model: &Model, sets: &[Set]) -> Vec<Part> {
    let mut parts = vec![Part::Everything];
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
            .map(|place| &model.tensors[*place])
            .collect();
        let experts = tensors.first().and_then(|tensor| tensor.experts);
        parts.extend((0..experts.unwrap_or(0)).map(|expert| Part::Expert {
            tensors: tensors.iter().map(|tensor| tensor.name.clone()).collect(),
            expert,
        }));
    }
    parts
}
