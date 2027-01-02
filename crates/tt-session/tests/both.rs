//! Compares the session with a slow reference implementation that has no optimizations. Both must
//! give the same answers after every observation, even when old passes are dropped to save memory.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod generator;
mod pair;
mod reference;

use std::collections::BTreeMap;

use generator::{Generator, Random};
use pair::Pair;
use reference::ReferenceSession;
use tt_model::TensorId;
use tt_session::recording::Reader;
use tt_session::{
    Access, CallId, ComputeGraph, ContextId, GraphId, Location, Observation, Pass, PassBegan,
    PassKind, PassNumber, Reason, RunUsage, Session, Time,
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

/// A damaged recording can contain more bytes than any disk could have read.
#[test]
fn fast_and_slow_agree_on_impossible_byte_counts() {
    let mut changed = 0;
    for recording in tt_fixtures::recordings() {
        let mut both = Pair::new(usize::MAX, 1, recording.label.to_string());
        for line in Reader::new(recording.text.as_bytes()).unwrap() {
            let mut observation = line.unwrap();
            if let Observation::Disk(interval) = &mut observation {
                for table in &mut interval.tables {
                    (table.read_bytes, table.evicted_bytes) = (u64::MAX, u64::MAX - 1);
                    changed += 1;
                }
            }
            assert!(both.observe(&observation));
            for _ in 0..10 {
                both.compare_random();
            }
        }
    }
    assert!(changed > 10, "only {changed} tables");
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

/// Passes the observations of a long run to both. The selected tensors are on a GPU, except for the
/// rows of embedding tables. The experts of every pass are known unless all tensors of the layer are
/// on the GPU, so the simulated caches fill up and have to evict something.
fn play_run(seed: u64, is_on_gpu: impl Fn(TensorId) -> bool) -> Pair {
    let mut maker = Generator::new(seed);
    let mut both = Pair::new(usize::MAX, seed, format!("seed {seed}"));
    assert!(both.observe(&maker.start()));
    let mut graphs: BTreeMap<GraphId, ComputeGraph> = BTreeMap::new();
    let mut graph_of_call: BTreeMap<CallId, GraphId> = BTreeMap::new();
    for _ in 0..600 {
        let mut observation = maker.next();
        match &mut observation {
            Observation::Graph(graph) => {
                let reads = graph.reads.iter_mut();
                let on_gpu =
                    reads.filter(|read| read.access != Access::Rows && is_on_gpu(read.tensor));
                on_gpu.for_each(|read| read.location = Location::Gpu);
            }
            Observation::LocationsFound(found) => {
                let on_gpu = found.tensors.iter_mut();
                let on_gpu = on_gpu.filter(|(tensor, _)| is_on_gpu(*tensor));
                on_gpu.for_each(|(_, location)| *location = Location::Gpu);
            }
            Observation::PassEnded(pass) => {
                // The generator also refers to passes that don't exist.
                let graph = graph_of_call.get(&pass.call);
                if let Some(graph) = graph.and_then(|graph| graphs.get(graph)) {
                    let model = both.fast.model(graph.model).unwrap();
                    let set = |tensor| model.tensor(tensor).unwrap().expert_set;
                    for (selection, used) in graph.selections.iter().zip(&mut pass.experts) {
                        let is_known = graph.reads.iter().any(|read| {
                            read.access == Access::Experts
                                && read.location != Location::Gpu
                                && set(read.tensor) == set(selection.tensor)
                        });
                        used.incomplete = (!is_known).then_some(Reason::ComputedOnGpu);
                    }
                }
            }
            _ => {}
        }
        if !both.observe(&observation) {
            continue;
        }
        maker.apply(&observation);
        match observation {
            Observation::Graph(graph) => {
                graphs.insert(graph.graph, graph);
            }
            Observation::PassBegan(pass) => {
                graph_of_call.insert(pass.call, pass.graph);
            }
            _ => {}
        }
    }
    both
}

#[test]
fn fast_and_slow_agree_on_run_usage() {
    let runs = (400..430).map(|seed| play_run(seed, |_| false).compare_run_usage());
    let partial: u32 = runs.sum();
    assert!(
        partial > 500,
        "only {partial} caches contained a part of what a pass needed"
    );
}

#[test]
fn fast_and_slow_agree_on_run_usage_with_a_gpu() {
    let (mut partial, mut only_rows) = (0, 0);
    for seed in 430..460 {
        // The first tensor is the embedding table.
        for every in [2, 3, u32::MAX] {
            let mut both = play_run(seed, |tensor| tensor.0 % every != 0);
            partial += both.compare_run_usage();
            let models = both.model.model_numbers();
            let passes = models.map(|model| {
                let model = both.fast.current(model).unwrap();
                model.window(PassKind::Generating, u32::MAX).run_usage()
            });
            let is_only_rows = |run: &RunUsage| run.passes() > 0 && run.is_only_rows();
            only_rows += passes.filter(is_only_rows).count();
        }
    }
    assert!(partial > 200 && only_rows > 10, "{partial}, {only_rows}");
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
    let forgotten: u64 = (101..121).map(|seed| play(seed, 300, 48_000)).sum();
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
