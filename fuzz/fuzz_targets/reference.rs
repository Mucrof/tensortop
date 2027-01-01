//! Passes damaged recordings to a session and to the slow reference implementation of the tests.
//! Both must accept the same observations and give the same answers.
//!
//! The reference needs much longer for long recordings, so use `-max_len=8192` here.

#![no_main]

#[allow(dead_code)]
#[path = "../../crates/tt-session/tests/generator/mod.rs"]
mod generator;
#[path = "../../crates/tt-session/tests/pair/mod.rs"]
mod pair;
#[allow(dead_code)]
#[path = "../../crates/tt-session/tests/reference/mod.rs"]
mod reference;

mod mutator;

use std::collections::HashMap;

use libfuzzer_sys::{fuzz_mutator, fuzz_target};
use pair::Pair;
use tt_session::recording::from_line;
use tt_session::{Observation, Time};

/// The reference doesn't know the limits for the number of models, so never reach them.
const MAX_MODELS: usize = 8;
/// The reference stores the state of every page.
const MAX_FILE_BYTES: u64 = 16 << 20;
/// The reference adds durations to times, which could overflow.
const MAX_TIME: Time = Time(1 << 62);

fuzz_mutator!(|data: &mut [u8], size: usize, max_size: usize, seed: u32| {
    mutator::mutate(data, size, max_size, seed)
});

fuzz_target!(|data: &[u8]| {
    let text = String::from_utf8_lossy(data);
    let seed = data.iter().fold(0u64, |sum, byte| {
        sum.wrapping_mul(31).wrapping_add(u64::from(*byte))
    });
    let mut both = Pair::new(usize::MAX, seed, String::new());
    let (mut models, mut latest) = (0, Time(0));
    let mut graphs = HashMap::new();
    for (number, line) in (1..).zip(text.lines()) {
        let Some(mut observation) = from_line(line).ok().flatten() else {
            continue;
        };
        both.label = format!("line {number}");
        match &observation {
            Observation::Start(_) => {
                both = Pair::new(usize::MAX, seed, String::new());
                (models, latest) = (0, Time(0));
                graphs.clear();
            }
            Observation::ModelFound { table, .. } => {
                let sizes = table.files.iter().map(|file| file.size_bytes);
                models += 1;
                if models > MAX_MODELS || sizes.fold(0, u64::saturating_add) > MAX_FILE_BYTES {
                    continue;
                }
            }
            Observation::Graph(graph) => {
                // A session accepts a graph again if only the order of its reads is different, or if
                // one of them is repeated. The reference compares the two literally.
                let known = graphs.entry(graph.graph).or_insert_with(|| graph.clone());
                if known != graph {
                    continue;
                }
            }
            Observation::PassEnded(pass) if pass.duration_ns > Some(MAX_TIME.0) => continue,
            _ => {}
        }
        // The times of a real engine never decrease, and no pass begins in the same nanosecond in
        // which its model is unloaded. Otherwise, the two would disagree about which passes belong to
        // a model that was loaded again.
        if let Observation::ModelFound { .. }
        | Observation::ModelLoading { .. }
        | Observation::ModelUnloaded { .. } = &observation
        {
            latest.0 += 1;
        }
        if let Some(time) = time_of(&mut observation) {
            if *time > MAX_TIME {
                continue;
            }
            latest = latest.max(*time);
            *time = latest;
        }
        if both.observe(&observation) && number % 3 == 0 {
            both.compare_all();
            both.compare_random();
        }
    }
    if both.fast.start().is_some() {
        both.compare_all();
        (0..4).for_each(|_| both.compare_random());
        both.compare_run_usage();
    }
});

fn time_of(observation: &mut Observation) -> Option<&mut Time> {
    match observation {
        Observation::ModelFound { at, .. }
        | Observation::ModelLoading { at, .. }
        | Observation::ModelLoaded { at, .. }
        | Observation::ModelUnloaded { at, .. }
        | Observation::TargetExited { at }
        | Observation::SourceChanged { at, .. }
        | Observation::Lost { at, .. } => Some(at),
        Observation::LocationsFound(found) => Some(&mut found.at),
        Observation::Ram(ram) => Some(&mut ram.at),
        Observation::PassBegan(pass) => Some(&mut pass.at),
        Observation::Disk(interval) => Some(&mut interval.end),
        Observation::Accessed(window) => Some(&mut window.end),
        Observation::Counters(counters) => Some(&mut counters.at),
        Observation::Start(_) | Observation::Graph(_) | Observation::PassEnded(_) => None,
    }
}
