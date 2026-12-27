//! The made-up recordings.
//!
//! Each one is a short story in which the engine could really have done what the lines say: what a
//! pass uses from the file is in RAM, or the same pass reads it.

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

/// Recordings that no engine made, with what has to be known from them.
pub fn recordings() -> Vec<MadeRecording> {
    stories().iter().map(told).collect()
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

/// A recording before it is written down.
struct Story {
    label: &'static str,
    head: Head,
    events: Vec<Event>,
    /// What the engine does after some of the lines.
    engine: Vec<MadeEngine>,
    /// The questions about each model.
    parts: Vec<(u32, Vec<Part>)>,
    /// The passes after which somebody asks. After every one when it is empty.
    after: Vec<u64>,
    /// Whether every line has a key that nobody knows, as one of a later version can have.
    odd_keys: bool,
}

/// What a recording says before anything happened.
struct Head {
    /// The keys behind the version, each with a comma behind it. Empty when nobody gave them.
    about: &'static str,
    sources: Vec<(&'static str, MadeState)>,
}

/// The sources in the order in which they are told.
const SOURCES: [&str; 6] = ["tensors", "experts", "ram", "disk", "touched", "text"];

impl Head {
    /// No date, no machine, and every source works that need not be asked for.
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

    /// The same, and somebody has asked for the text.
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

/// Puts the lines together with what has to be known from them.
fn told(story: &Story) -> MadeRecording {
    let events = &story.events;
    let there = there_at_the_end(events);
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

/// The models that the engine has at the end, helpers last. When it has none, the one that went away
/// last. No story ends with two that went away at the same time.
fn there_at_the_end(events: &[Event]) -> Vec<u32> {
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
        // One that is not listed is off.
        states
            .next()
            .map_or(MadeState::Off, |(_, state)| state.clone())
    };
    let states = SOURCES
        .iter()
        .map(|source| ((*source).to_owned(), latest(source)));
    states.collect()
}

/// How many observations are missing, for every source that lost some.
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

/// A tensor of 32-bit numbers.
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

/// One with a matrix for each of these experts.
fn stack(name: &str, matrix: [u64; 2], experts: u32, offset_bytes: u64) -> Tensor {
    let shape = [matrix[0], matrix[1], u64::from(experts)];
    Tensor {
        experts: Some(experts),
        ..tensor(name, &shape, offset_bytes)
    }
}

/// Pages of the first file that the kernel keeps one by one.
fn pages(first: u64, pages: u64) -> Run {
    pages_in_units(first, pages, 0)
}

/// Pages of the first file that the kernel keeps in units of 2 to the power of `unit` pages.
fn pages_in_units(first: u64, pages: u64, unit: u32) -> Run {
    Run {
        file: 0,
        first,
        pages,
        unit,
    }
}

/// A period of these compute calls in which nothing came from the files of this model.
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

/// What a pass reads: the place of each tensor in the model, how it is read, and where.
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

/// Everything, every tensor, and every expert of these sets.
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
