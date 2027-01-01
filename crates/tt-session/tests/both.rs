//! Compares the session with a slow reference implementation that has no optimizations. Both must
//! give the same answers after every observation, even when old passes are dropped to save memory.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod generator;
mod reference;

use generator::{Generator, Random};
use reference::ReferenceSession;
use tt_model::Piece;
use tt_session::recording::Reader;
use tt_session::{
    CallId, ComputeGraph, ContextId, GraphId, ModelId, ModelView, Observation, Pass, PassBegan,
    PassKind, PassNumber, PredictedReads, Session, Time, WindowSize,
};

/// Both implementations, and the random numbers that select the queries.
struct Pair {
    fast: Session,
    model: ReferenceSession,
    random: Random,
    label: String,
    /// There is a memory limit, so old passes can be dropped.
    is_limited: bool,
}

impl Pair {
    fn new(keep_bytes: usize, seed: u64, label: String) -> Pair {
        Pair {
            fast: Session::new(keep_bytes),
            model: ReferenceSession::default(),
            random: Random(seed),
            label,
            is_limited: keep_bytes < usize::MAX,
        }
    }

    /// Passes an observation to both. Returns whether they accepted it.
    fn observe(&mut self, observation: &Observation) -> bool {
        let slow = self.model.observe(observation.clone());
        let fast = self.fast.observe(observation.clone());
        assert_eq!(
            fast.is_ok(),
            slow.is_ok(),
            "{}: {fast:?}, {slow:?}: {observation:?}",
            self.label
        );
        for model in self.model.model_numbers().collect::<Vec<_>>() {
            let oldest = self.fast.passes(model).next().map(|pass| pass.number);
            self.model.keep_from(model, oldest.unwrap_or(PassNumber(1)));
        }
        fast.is_ok()
    }

    /// Compares everything that isn't about specific pieces of a model.
    fn compare_all(&self) {
        let label = &self.label;
        assert_eq!(self.fast.start(), self.model.start(), "{label}");
        assert_eq!(self.fast.engine(), self.model.engine(), "{label}");
        assert_eq!(self.fast.models(), self.model.models(), "{label}");
        assert_eq!(
            self.fast.known_models(),
            self.model.known_models(),
            "{label}"
        );
        for model in self.model.model_numbers() {
            let load_state = self.fast.load_state(model);
            assert_eq!(load_state, self.model.load_state(model), "{label}");
            let passes: Vec<Pass> = self.fast.passes(model).cloned().collect();
            assert_eq!(passes, self.model.passes(model), "{label}");
            self.compare_passes_left_out(model);
            let backwards: Vec<PassNumber> = self
                .fast
                .passes(model)
                .rev()
                .map(|pass| pass.number)
                .collect();
            assert!(
                backwards
                    .iter()
                    .rev()
                    .eq(passes.iter().map(|pass| &pass.number))
            );
        }
    }

    fn compare_passes_left_out(&self, model: ModelId) {
        let fast = usize::try_from(self.fast.passes_left_out(model));
        let slow = self.model.passes_left_out(model);
        assert_eq!(fast, Ok(slow), "{}, {model:?}", self.label);
    }

    /// Compares all answers about some pieces, as of a pass or for the current state.
    fn compare(&self, model: ModelId, pass: Option<PassNumber>, pieces: &[Piece]) {
        let label = format!("{}, {model:?}, {pass:?}, {pieces:?}", self.label);
        let (fast, slow) = match pass {
            Some(pass) => (
                self.fast.at_pass(model, pass),
                self.model.at_pass(model, pass),
            ),
            None => (self.fast.current(model), self.model.current(model)),
        };
        let (fast, slow): (ModelView, _) = (fast.expect(&label), slow.expect(&label));
        let all = &self.model;
        assert_eq!(
            fast.pass().map(|pass| pass.number),
            all.number_of_pass(slow),
            "{label}"
        );
        let graph = all.graph(slow);
        assert_eq!(
            fast.cache_bytes(),
            graph.and_then(|graph| graph.cache_bytes),
            "{label}"
        );
        assert_eq!(
            fast.uses_expert_cache(),
            graph.is_some_and(|graph| graph.uses_expert_cache),
            "{label}"
        );
        assert_eq!(fast.graph_match(), all.graph_match(slow), "{label}");
        assert_eq!(fast.folio_sizes(), all.folio_sizes(slow), "{label}");
        let stats = fast.stats(pieces);
        assert_eq!(stats, all.stats(slow, pieces), "{label}");
        assert_eq!(fast.usage(pieces), stats.used, "{label}");
        assert_eq!(fast.disk(pieces), stats.disk, "{label}");
        assert_eq!(
            fast.unattributed_reads(),
            all.unattributed_reads(slow),
            "{label}"
        );
        let afterwards = fast.reads_after_pass(pieces);
        assert_eq!(afterwards, all.reads_after_pass(slow, pieces), "{label}");
        assert_eq!(
            fast.unattributed_reads_after_pass(),
            all.unattributed_reads_after_pass(slow),
            "{label}"
        );
        let window = |kind, passes| (fast.window(kind, passes), all.window(slow, kind, passes));
        let runs = [
            window(PassKind::Generating, 4),
            window(PassKind::Generating, 64),
            window(PassKind::Prompt, 64),
            (fast.prompt(), all.prompt(slow)),
        ];
        for (fast, indices) in runs {
            assert_eq!(usize::try_from(fast.passes()), Ok(indices.len()), "{label}");
            assert_eq!(
                fast.use_count(pieces),
                all.use_count(slow, &indices, pieces),
                "{label}"
            );
            assert_eq!(
                fast.disk(pieces),
                all.range_disk_activity(slow, &indices, pieces),
                "{label}"
            );
            assert_eq!(
                fast.unattributed_reads(),
                all.range_unattributed_reads(&indices),
                "{label}"
            );
            assert_eq!(
                fast.total_usage(pieces),
                all.total_usage(slow, &indices, pieces),
                "{label}"
            );
            let set = all.working_set(slow, &indices, pieces);
            assert_eq!(fast.working_set(pieces), set, "{label}");

            let known = all.passes_with_known_reads(&indices);
            let fast = fast.with_known_reads();
            assert_eq!(usize::try_from(fast.passes()), Ok(known.len()), "{label}");
            assert_eq!(
                fast.disk(pieces),
                all.range_disk_activity(slow, &known, pieces),
                "{label}"
            );
        }
    }

    /// Compares the working sets and the predicted disk reads of all passes of a kind. Returns for how many
    /// cache sizes only a part of the needed data was cached. These are the cases in which it
    /// matters what is evicted first.
    fn compare_run_usage(&mut self) -> u32 {
        let mut partial = 0;
        for model in self.model.model_numbers().collect::<Vec<_>>() {
            let kind = match self.random.one_in(4) {
                true => PassKind::Prompt,
                false => PassKind::Generating,
            };
            let fast = self.fast.current(model).unwrap().window(kind, u32::MAX);
            let (fast_run, slow) = (fast.run_usage(), self.model.current(model).unwrap());
            let all = self.model.window(slow, kind, u32::MAX);
            let run = self.model.complete_passes(&all);
            let label = format!("{}, {model:?}, {kind:?}", self.label);
            assert_eq!(usize::try_from(fast_run.passes()), Ok(run.len()), "{label}");
            let left_out = fast_run.left_out();
            assert_eq!(left_out.len(), all.len() - run.len(), "{label}");
            let all_use_the_same = self.model.all_use_the_same(slow, &run);
            assert_eq!(
                fast_run.all_passes_use_the_same(),
                all_use_the_same,
                "{label}"
            );

            let page = self.fast.start().unwrap().page.bytes();
            for folio_bytes in [None, Some(page), Some(4 * page), Some(64 * page)] {
                let label = format!("{label}, folios of {folio_bytes:?}");
                let lengths = [1, 2, 3, 7, fast_run.passes().max(8)];
                let expected = lengths.iter().filter_map(|length| {
                    let windows = run.windows(usize::try_from(*length).unwrap());
                    let sizes = windows.map(|run| self.model.used_bytes(slow, run, folio_bytes));
                    let mut sizes: Vec<u64> = sizes.collect();
                    sizes.sort_unstable();
                    Some(WindowSize {
                        passes: *length,
                        median_bytes: *sizes.get(sizes.len() / 2)?,
                        max_bytes: *sizes.last()?,
                    })
                });
                let expected: Vec<WindowSize> = expected.collect();
                let sizes = fast_run.working_sets(&lengths, folio_bytes);
                assert_eq!(sizes, expected, "{label}");

                let total = self.model.used_bytes(slow, &run, folio_bytes);
                let mut caches: Vec<u64> = (0..5).map(|_| self.random.below(total + 2)).collect();
                caches.extend([0, total]);
                caches.sort_unstable();
                let expected = caches.iter().map(|cache_bytes| {
                    let (passes, read_bytes, hits) =
                        self.model
                            .simulate_cache(slow, &run, *cache_bytes, folio_bytes);
                    partial += u32::from(hits > 0 && read_bytes > 0);
                    PredictedReads {
                        cache_bytes: *cache_bytes,
                        passes,
                        read_bytes,
                    }
                });
                let expected: Vec<PredictedReads> = expected.collect();
                let reads = fast_run.predicted_reads(&caches, folio_bytes);
                assert_eq!(reads, expected, "{label}");
            }
        }
        partial
    }

    /// Compares the answers about random pieces of a random model, as of a random pass.
    fn compare_random(&mut self) {
        let models: Vec<ModelId> = self.model.model_numbers().collect();
        if models.is_empty() {
            return;
        }
        let model = *self.random.pick(&models);
        let info = self.fast.model(model).unwrap().clone();
        let pieces = match self.random.one_in(4) {
            true => info.tensors().map(|(id, _)| Piece::Tensor(id)).collect(),
            false => Generator::random_pieces(&mut self.random, &info),
        };
        let passes: Vec<PassNumber> = self.fast.passes(model).map(|pass| pass.number).collect();
        let pass = match self.random.below(3) {
            _ if passes.is_empty() => None,
            0 => None,
            1 => Some(*self.random.pick(&passes)),
            _ => passes.first().copied(),
        };
        self.compare(model, pass, &pieces);
        self.compare_reads_by_time(model, &pieces);
        assert_eq!(
            self.fast.accessed(model, &pieces),
            self.model.accessed(model, &pieces),
            "{}, {model:?}, {pieces:?}",
            self.label
        );
    }

    /// Compares what was read from disk since the last pass of a model.
    fn compare_reads_by_time(&mut self, model: ModelId, pieces: &[Piece]) {
        if self.is_limited && !self.model.has_intervals_since_pass(model) {
            return;
        }
        let slice_ns = *self
            .random
            .pick(&[1, 300, 5_000, 1_000_000, 700_000_000, 9_000_000_000]);
        let count = usize::try_from(self.random.below(20)).unwrap();
        let label = format!(
            "{}, {model:?}, {count} slices of {slice_ns} ns, {pieces:?}",
            self.label
        );
        assert_eq!(
            self.fast.latest_reads(model, slice_ns, pieces),
            self.model.latest_reads(model, slice_ns, pieces),
            "{label}"
        );
        assert_eq!(
            self.fast.reads_by_time(model, slice_ns, count),
            self.model.reads_by_time(model, slice_ns, count),
            "{label}"
        );
    }
}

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
