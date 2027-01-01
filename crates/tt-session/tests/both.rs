//! Compares the session with a slow reference implementation that has no optimizations. Both must
//! give the same answers after every observation, even when old passes are dropped to save memory.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod generator;
mod pair;
mod reference;

use generator::{Generator, Random};
use pair::Pair;
use reference::ReferenceSession;
use tt_session::recording::Reader;
use tt_session::{
    CallId, ComputeGraph, ContextId, GraphId, Observation, Pass, PassBegan, PassNumber, Session,
    Time,
};

#[test]
fn fast_and_slow_agree_on_all_recordings() {
    for recording in tt_fixtures::recordings() {
        for keep_bytes in [usize::MAX, 36_000] {
            let label = format!("{} with keep_bytes {keep_bytes}", recording.label);
            let mut both = Pair::new(keep_bytes, 1, label);
            for line in Reader::new(recording.text.as_bytes()).unwrap() {
                assert!(both.observe(&line.unwrap()));
                both.compare_all();
                both.compare_random();
                both.compare_random();
            }
            both.compare_run_usage();
        }
    }
}

/// Passes random observations to both and compares them after each one. Returns the largest number
/// of passes that were dropped for a single model.
fn play(seed: u64, lines: usize, keep_bytes: usize) -> u64 {
    let mut maker = Generator::new(seed);
    let mut both = Pair::new(keep_bytes, seed, String::new());
    assert!(both.observe(&maker.start()));
    for line in 0..lines {
        both.label = format!("seed {seed}, line {line}");
        let observation = maker.next();
        if both.observe(&observation) {
            maker.apply(&observation);
        }
        if line % 3 == 0 {
            both.compare_all();
        }
        both.compare_random();
    }
    for _ in 0..20 {
        both.compare_random();
    }
    both.compare_run_usage();
    let models = both.model.model_numbers();
    let first = models.filter_map(|model| both.fast.passes(model).next());
    first.map(|pass| pass.number.0 - 1).max().unwrap_or(0)
}

#[test]
fn fast_and_slow_agree_on_random_observations() {
    for seed in 0..40 {
        play(seed, 80, usize::MAX);
    }
}

/// Long runs in which the experts of every pass are known, so that the simulated caches fill up and
/// have to evict something.
#[test]
fn fast_and_slow_agree_on_run_usage() {
    let mut partial = 0;
    for seed in 400..430 {
        let mut maker = Generator::new(seed);
        let mut both = Pair::new(usize::MAX, seed, format!("seed {seed}"));
        assert!(both.observe(&maker.start()));
        for _ in 0..600 {
            let mut observation = maker.next();
            if let Observation::PassEnded(pass) = &mut observation {
                let experts = pass.experts.iter_mut();
                experts.for_each(|used| used.incomplete = None);
            }
            if both.observe(&observation) {
                maker.apply(&observation);
            }
        }
        partial += both.compare_run_usage();
    }
    assert!(
        partial > 500,
        "only {partial} caches contained a part of what a pass needed"
    );
}

/// Four contexts of the same model take turns. Each one runs several passes in a row, sometimes
/// more than a draft context ever does.
#[test]
fn fast_and_slow_agree_on_main_context() {
    let mut changes = 0;
    for seed in 300..305 {
        let mut random = Random(seed);
        let mut maker = Generator::new(seed);
        let mut both = Pair::new(usize::MAX, seed, String::new());
        assert!(both.observe(&maker.start()));
        let observation = maker.next();
        assert!(both.observe(&observation));
        maker.apply(&observation);
        let first = loop {
            if let Observation::Graph(first) = maker.next() {
                break first;
            }
        };
        let mut few = first.reads.clone();
        few.truncate(1);
        let all_reads = [&first.reads, &first.reads, &few, &few];
        for (number, reads) in (1..).zip(all_reads) {
            let graph = ComputeGraph {
                graph: GraphId(number),
                context: ContextId(number),
                reads: reads.clone(),
                matched: 0,
                ..first.clone()
            };
            assert!(both.observe(&Observation::Graph(graph)));
        }
        let (mut graph, mut left, mut counted) = (1, 0, None);
        for call in 1..=300 {
            if left == 0 {
                graph = random.below_u32(4) + 1;
                left = *random.pick(&[1, 1, 1, 2, 3, 20, 70]);
            }
            left -= 1;
            let tokens = u32::from(!random.one_in(8));
            both.label = format!("seed {seed}, call {call}");
            let began = PassBegan {
                call: CallId(call),
                at: Time(call * 1000),
                graph: GraphId(graph),
                tokens,
                outputs: tokens,
            };
            assert!(both.observe(&Observation::PassBegan(began)));
            let passes: Vec<Pass> = both.fast.passes(first.model).cloned().collect();
            assert_eq!(passes, both.model.passes(first.model), "{}", both.label);
            both.compare_passes_left_out(first.model);
            let first_call = passes.first().map(|pass| pass.call);
            changes += u32::from(first_call != counted);
            counted = first_call;
        }
        assert!(both.observe(&Observation::TargetExited { at: Time(400_000) }));
        both.compare_passes_left_out(first.model);
    }
    assert!(changes > 20, "only {changes} changes of the main context");
}

/// The memory limit leaves room for some passes in addition to the latest ones, which are always
/// kept. With a lower limit, some answers about the latest passes would become unknown as well, and
/// the slow implementation can't tell when that happens.
#[test]
fn fast_and_slow_agree_when_passes_are_dropped() {
    let forgotten: u64 = (101..121).map(|seed| play(seed, 300, 40_000)).sum();
    assert!(forgotten > 100, "only {forgotten} passes were dropped");
}

/// Without any memory for history, disk reads are unknown, but everything else about the current
/// state must still be correct. No observation may be rejected because it refers to something that
/// has been dropped.
#[test]
fn current_state_is_correct_without_history() {
    for seed in 200..210 {
        let mut maker = Generator::new(seed);
        let (mut fast, mut slow) = (Session::new(0), ReferenceSession::default());
        let mut random = Random(seed);
        let start = maker.start();
        assert!(slow.observe(start.clone()).is_ok() && fast.observe(start).is_ok());
        for line in 0..150 {
            let observation = maker.next();
            if slow.observe(observation.clone()).is_err() {
                continue;
            }
            maker.apply(&observation);
            assert_eq!(
                fast.observe(observation),
                Ok(()),
                "seed {seed}, line {line}"
            );
            for model in fast.models() {
                assert!(
                    fast.passes(model).count() <= 16,
                    "too many passes were kept"
                );
                let oldest = fast.passes(model).next().map(|pass| pass.number);
                slow.keep_from(model, oldest.unwrap_or(PassNumber(1)));
                let pieces = Generator::random_pieces(&mut random, fast.model(model).unwrap());
                let stats = fast.current(model).unwrap().stats(&pieces);
                let mut wanted = slow.stats(slow.current(model).unwrap(), &pieces);
                wanted.disk = stats.disk.and(wanted.disk);
                assert_eq!(stats, wanted, "seed {seed}, line {line}");
            }
        }
    }
}
