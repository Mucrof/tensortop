//! An idle engine: tensor locations are found by searching its memory.

use std::{
    fs::File,
    ops::ControlFlow,
    thread,
    time::{Duration, Instant},
};

use tt_fixtures::{Server, is_ik_llama_cpp};
use tt_model::{Piece, TensorId};
use tt_session::{Location, Observation, Session};
use tt_target::StopSignal;

use crate::{engine, model, pages::assert_same_as_kernel, trace};

/// Returns load options that lead to different tensor locations: file and repacked copies, only the
/// file, and only copies. ik_llama.cpp doesn't repack by default, so the first two are the same
/// there. It can also merge tensors, which are then copied, and repack the merged ones.
fn load_options() -> Vec<&'static [&'static str]> {
    let mut all: Vec<&[&str]> = vec![&[], &["--no-repack"], &["--load-mode", "none"]];
    if is_ik_llama_cpp().unwrap() {
        all.extend([&["-muge", "-mqkv"][..], &["-muge", "-mqkv", "-rtr"]]);
    }
    all
}

/// Traces an idle engine until `has_enough` returns true or the time is over.
pub fn trace_until(
    server: &Server,
    timeout: Duration,
    mut has_enough: impl FnMut(&Observation) -> bool,
) -> Vec<Observation> {
    let stop = StopSignal::new().unwrap();
    let mut observations = Vec::new();
    thread::scope(|scope| {
        scope.spawn(|| {
            stop.wait(timeout);
            stop.trigger();
        });
        let result = engine(server).trace(&stop, |observation| {
            let is_done = has_enough(&observation);
            observations.push(observation);
            if is_done {
                return ControlFlow::Break(());
            }
            ControlFlow::Continue(())
        });
        stop.trigger();
        result.unwrap();
    });
    observations
}

/// Returns the tensor locations that the memory search has found.
pub fn found_locations(observations: &[Observation]) -> Vec<(TensorId, Location)> {
    let tensors = |observation: &Observation| match observation {
        Observation::LocationsFound(found) => Some(found.tensors.clone()),
        _ => None,
    };
    let mut locations: Vec<_> = observations.iter().filter_map(tensors).flatten().collect();
    locations.sort_unstable_by_key(|(tensor, _)| *tensor);
    locations
}

/// Returns the tensor locations in the compute graphs.
pub fn locations_in_graphs(observations: &[Observation]) -> Vec<(TensorId, Location)> {
    let mut locations: Vec<(TensorId, Location)> = Vec::new();
    for observation in observations {
        if let Observation::Graph(graph) = observation {
            locations.extend(graph.reads.iter().map(|read| (read.tensor, read.location)));
        }
    }
    locations.sort_unstable_by_key(|(tensor, _)| *tensor);
    locations.dedup();
    locations
}

#[test]
#[ignore = "needs root and the engine"]
fn root_memory_search_finds_the_same_locations_as_the_compute_graph() {
    for (index, options) in load_options().into_iter().enumerate() {
        let routed = model(&format!("idle-{index}"));
        let server = Server::start(&routed.file, options, &[]).unwrap();
        let start = Instant::now();
        let repacks = options.is_empty() && !is_ik_llama_cpp().unwrap();
        let has_copies = repacks || ["none", "-muge"].iter().any(|one| options.contains(one));
        let (mut has_locations, mut has_ram) = (false, false);
        let observations = trace_until(&server, Duration::from_secs(10), |observation| {
            match observation {
                Observation::LocationsFound(_) => has_locations = true,
                Observation::Ram(ram) => has_ram = !has_copies || !ram.copies.is_empty(),
                _ => {}
            }
            has_locations && has_ram
        });
        assert!(start.elapsed() < Duration::from_secs(2), "{options:?}");

        let mut session = Session::new(1 << 20);
        for observation in &observations {
            session.observe(observation.clone()).unwrap();
        }
        let id = session.models()[0];
        let tensors = session.model(id).unwrap().tensors();
        let all: Vec<Piece> = tensors.map(|(id, _)| Piece::Tensor(id)).collect();
        let stats = session.current(id).unwrap().stats(&all);
        assert_eq!(stats.locations.scan_only_bytes, stats.size_bytes);
        for copies in [stats.locations.repacked, stats.locations.copied] {
            assert_eq!((copies.not_in_ram_bytes, copies.unknown_bytes), (0, 0));
        }
        assert_same_as_kernel(&session, &[File::open(&routed.file).unwrap()]);

        let trace = trace(&server, vec![engine(&server)], || {}).remove(0);
        let named = locations_in_graphs(&trace.all);
        assert_eq!(named.len(), all.len());
        assert_eq!(found_locations(&observations), named, "{options:?}");
    }
}

/// After the server unloads the model, stale tensor structs are still in its memory. They must not
/// be reported.
#[test]
#[ignore = "needs root and the engine"]
fn root_memory_search_ignores_an_unloaded_model() {
    for (index, options) in load_options().into_iter().enumerate() {
        let routed = model(&format!("idle-asleep-{index}"));
        let options = [options, &["--sleep-idle-seconds", "1"][..]].concat();
        let server = Server::start(&routed.file, &options, &[]).unwrap();
        for _ in 0..2 {
            assert!(server.complete(&[4, 5, 6], 5).unwrap());
            server.wait_until_asleep().unwrap();
        }
        let observations = trace_until(&server, Duration::from_millis(1500), |_| false);
        assert_eq!(found_locations(&observations), [], "{options:?}");
    }
}
