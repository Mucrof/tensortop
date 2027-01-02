//! Compares the answers of a session with those of the reference implementation.

use tt_model::{Model, Piece};
use tt_session::{
    ModelId, ModelView, Observation, Pass, PassKind, PassNumber, PredictedReads, Session,
    WindowSize,
};

use crate::generator::{Generator, Random};
use crate::reference::ReferenceSession;

/// Both implementations, and the random numbers that select the queries.
pub struct Pair {
    pub fast: Session,
    pub model: ReferenceSession,
    random: Random,
    pub label: String,
    /// There is a memory limit, so old passes can be dropped.
    is_limited: bool,
}

impl Pair {
    pub fn new(keep_bytes: usize, seed: u64, label: String) -> Pair {
        Pair {
            fast: Session::new(keep_bytes),
            model: ReferenceSession::default(),
            random: Random(seed),
            label,
            is_limited: keep_bytes < usize::MAX,
        }
    }

    /// Passes an observation to both. Returns whether they accepted it.
    pub fn observe(&mut self, observation: &Observation) -> bool {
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
    pub fn compare_all(&self) {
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

    pub fn compare_passes_left_out(&self, model: ModelId) {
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
        assert_eq!(
            fast.cache_lookups(pieces),
            all.cache_lookups(slow, pieces),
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
        let [common, rare] = pass_kinds(fast.model());
        let runs = [
            window(common, 4),
            window(common, 64),
            window(rare, 64),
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
                fast.total_usage_without_gpu(pieces),
                all.total_usage_without_gpu(slow, &indices, pieces),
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
    pub fn compare_run_usage(&mut self) -> u32 {
        let mut partial = 0;
        for model in self.model.model_numbers().collect::<Vec<_>>() {
            let fast = self.fast.current(model).unwrap();
            let [common, rare] = pass_kinds(fast.model());
            let kind = match self.random.one_in(4) {
                true => rare,
                false => common,
            };
            let fast = fast.window(kind, u32::MAX);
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
            let is_only_rows = self.model.is_only_rows(slow, &run);
            assert_eq!(fast_run.is_only_rows(), is_only_rows, "{label}");

            let page = self.fast.start().unwrap().page.bytes();
            for folio_bytes in [None, Some(page), Some(4 * page), Some(64 * page)] {
                let label = format!("{label}, folios of {folio_bytes:?}");
                let size_bytes = self.model.size_bytes(slow, &all, folio_bytes);
                assert_eq!(fast_run.size_bytes(folio_bytes), size_bytes, "{label}");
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
    pub fn compare_random(&mut self) {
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

/// Returns two kinds of passes that this model can have, the more common one first.
fn pass_kinds(model: &Model) -> [PassKind; 2] {
    match model.is_encoder() {
        true => [PassKind::Image, PassKind::AudioOutput],
        false => [PassKind::Generating, PassKind::Prompt],
    }
}
