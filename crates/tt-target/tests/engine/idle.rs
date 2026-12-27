//! An idle engine: tensor locations are found by searching its memory.

use std::{
    fs::File,
    ops::ControlFlow,
    thread,
    time::{Duration, Instant},
};

use tt_fixtures::Server;
use tt_model::{Piece, TensorNo};
use tt_session::{Home, Observation, Session};
use tt_target::Stop;

use crate::{engine, follow, made, pages::assert_same_as_kernel};

/// Load options that lead to different tensor locations: file and repacked copies, only the file, and
/// only copies.
const WAYS: [&[&str]; 3] = [&[], &["--no-repack"], &["--load-mode", "none"]];

/// Traces an idle engine until `is_enough` returns true, or for `longest`.
fn follow_idle(
    server: &Server,
    longest: Duration,
    mut is_enough: impl FnMut(&Observation) -> bool,
) -> Vec<Observation> {
    let stop = Stop::new().unwrap();
    let mut told = Vec::new();
    thread::scope(|scope| {
        scope.spawn(|| {
            stop.wait(longest);
            stop.now();
        });
        let followed = engine(server).follow(&stop, |observation| {
            let enough = is_enough(&observation);
            told.push(observation);
            if enough {
                return ControlFlow::Break(());
            }
            ControlFlow::Continue(())
        });
        stop.now();
        followed.unwrap();
    });
    told
}

fn placed(told: &[Observation]) -> Vec<(TensorNo, Home)> {
    let of = |o: &Observation| match o {
        Observation::Placed(placed) => Some(placed.tensors.clone()),
        _ => None,
    };
    let mut placed: Vec<_> = told.iter().filter_map(of).flatten().collect();
    placed.sort_unstable_by_key(|(tensor, _)| *tensor);
    placed
}

#[test]
#[ignore = "needs root and the engine"]
fn root_memory_search_finds_the_same_locations_as_the_compute_graph() {
    for (no, options) in WAYS.iter().enumerate() {
        let made = made(&format!("idle-{no}"));
        let server = Server::start(&made.file, options, &[]).unwrap();
        let began = Instant::now();
        let has_copies = !options.contains(&"--no-repack");
        let (mut knows_places, mut knows_ram) = (false, false);
        let told = follow_idle(&server, Duration::from_secs(10), |o| {
            match o {
                Observation::Placed(_) => knows_places = true,
                Observation::InRam(ram) => knows_ram = !has_copies || !ram.copies.is_empty(),
                _ => {}
            }
            knows_places && knows_ram
        });
        assert!(began.elapsed() < Duration::from_secs(2), "{options:?}");

        let mut session = Session::new(1 << 20);
        for observation in &told {
            session.observe(observation.clone()).unwrap();
        }
        let no = session.models()[0];
        let tensors = session.model(no).unwrap().tensors();
        let all: Vec<Piece> = tensors.map(|(no, _)| Piece::Tensor(no)).collect();
        let facts = session.now(no).unwrap().facts(&all);
        assert_eq!(facts.homes.only_placed_bytes, facts.size_bytes);
        for copies in [facts.homes.converted, facts.homes.copied] {
            assert_eq!((copies.not_in_ram_bytes, copies.unknown_bytes), (0, 0));
        }
        assert_same_as_kernel(&session, &[File::open(&made.file).unwrap()]);

        let seen = follow(&server, vec![engine(&server)], || {}).remove(0);
        let mut named: Vec<(TensorNo, Home)> = Vec::new();
        for observation in &seen.all {
            if let Observation::List(list) = observation {
                named.extend(list.reads.iter().map(|read| (read.tensor, read.home)));
            }
        }
        named.sort_unstable_by_key(|(tensor, _)| *tensor);
        named.dedup();
        assert_eq!(named.len(), all.len());
        assert_eq!(placed(&told), named, "{options:?}");
    }
}

/// After the server unloads the model, stale tensor structs are still in its memory. They must not be
/// reported.
#[test]
#[ignore = "needs root and the engine"]
fn root_memory_search_ignores_an_unloaded_model() {
    for (no, options) in WAYS.iter().enumerate() {
        let made = made(&format!("idle-asleep-{no}"));
        let options = [options, &["--sleep-idle-seconds", "1"][..]].concat();
        let server = Server::start(&made.file, &options, &[]).unwrap();
        for _ in 0..2 {
            assert!(server.complete(&[4, 5, 6], 5).unwrap());
            server.falls_asleep().unwrap();
        }
        let told = follow_idle(&server, Duration::from_millis(1500), |_| false);
        assert_eq!(placed(&told), [], "{options:?}");
    }
}
