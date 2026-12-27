//! Compares the session with a slow reference implementation that has no optimizations. Both must
//! give the same answers after every observation, even when old passes are dropped to save memory.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod made;
mod slow;

use made::{Maker, Numbers};
use slow::Slow;
use tt_model::Piece;
use tt_session::recording::Reader;
use tt_session::{
    After, CallNo, ListNo, ModelNo, Observation, Pass, PassBegan, PassNo, SchedulerNo, Session,
    Time, WorkList,
};

/// Both implementations, and the random numbers that select the queries.
struct Both {
    fast: Session,
    slow: Slow,
    numbers: Numbers,
    label: String,
}

impl Both {
    fn new(keep_bytes: usize, seed: u64, label: String) -> Both {
        Both {
            fast: Session::new(keep_bytes),
            slow: Slow::default(),
            numbers: Numbers(seed),
            label,
        }
    }

    /// Passes an observation to both. Returns whether they accepted it.
    fn observe(&mut self, observation: &Observation) -> bool {
        let slow = self.slow.observe(observation.clone());
        let fast = self.fast.observe(observation.clone());
        assert_eq!(
            fast.is_ok(),
            slow.is_ok(),
            "{}: {fast:?}, {slow:?}: {observation:?}",
            self.label
        );
        for model in self.slow.model_numbers().collect::<Vec<_>>() {
            let oldest = self.fast.passes(model).next().map(|pass| pass.no);
            self.slow.keep_from(model, oldest.unwrap_or(PassNo(1)));
        }
        fast.is_ok()
    }

    /// Compares everything that isn't about specific pieces of a model.
    fn compare_all(&self) {
        let label = &self.label;
        assert_eq!(self.fast.start(), self.slow.start(), "{label}");
        assert_eq!(self.fast.engine(), self.slow.engine(), "{label}");
        assert_eq!(self.fast.models(), self.slow.models(), "{label}");
        for model in self.slow.model_numbers() {
            let presence = self.fast.presence(model);
            assert_eq!(presence, self.slow.presence(model), "{label}");
            let passes: Vec<Pass> = self.fast.passes(model).cloned().collect();
            assert_eq!(passes, self.slow.passes(model), "{label}");
            let backwards: Vec<PassNo> =
                self.fast.passes(model).rev().map(|pass| pass.no).collect();
            assert!(
                backwards
                    .iter()
                    .rev()
                    .eq(passes.iter().map(|pass| &pass.no))
            );
        }
    }

    /// Compares all answers about some pieces, as of a pass or for the current state.
    fn compare(&self, model: ModelNo, pass: Option<PassNo>, pieces: &[Piece]) {
        let label = format!("{}, {model:?}, {pass:?}, {pieces:?}", self.label);
        let (fast, slow) = match pass {
            Some(pass) => (self.fast.after(model, pass), self.slow.after(model, pass)),
            None => (self.fast.now(model), self.slow.now(model)),
        };
        let (fast, slow): (After, _) = (fast.expect(&label), slow.expect(&label));
        let all = &self.slow;
        assert_eq!(
            fast.pass().map(|pass| pass.no),
            all.pass_no(slow),
            "{label}"
        );
        let list = all.list(slow);
        assert_eq!(
            fast.cache_bytes(),
            list.and_then(|list| list.cache_bytes),
            "{label}"
        );
        assert_eq!(fast.matched(), all.matched(slow), "{label}");
        let facts = fast.facts(pieces);
        assert_eq!(facts, all.facts(slow, pieces), "{label}");
        assert_eq!(fast.used(pieces), facts.used, "{label}");
        assert_eq!(fast.disk(pieces), facts.disk, "{label}");
        assert_eq!(
            fast.read_of_no_piece(),
            all.read_of_no_piece(slow),
            "{label}"
        );
        let afterwards = fast.read_afterwards(pieces);
        assert_eq!(afterwards, all.read_afterwards(slow, pieces), "{label}");
        assert_eq!(
            fast.read_of_no_piece_afterwards(),
            all.read_of_no_piece_afterwards(slow),
            "{label}"
        );
        let runs = [
            (fast.window(4), all.window(slow, 4)),
            (fast.window(64), all.window(slow, 64)),
            (fast.prompt(), all.prompt(slow)),
        ];
        for (fast, places) in runs {
            assert_eq!(usize::try_from(fast.passes()), Ok(places.len()), "{label}");
            assert_eq!(
                fast.uses(pieces),
                all.uses(slow, &places, pieces),
                "{label}"
            );
            assert_eq!(
                fast.disk(pieces),
                all.run_disk(slow, &places, pieces),
                "{label}"
            );
            let set = all.working_set(slow, &places, pieces);
            assert_eq!(fast.working_set(pieces), set, "{label}");
        }
    }

    /// Compares the answers about random pieces of a random model, as of a random pass.
    fn ask(&mut self) {
        let models: Vec<ModelNo> = self.slow.model_numbers().collect();
        if models.is_empty() {
            return;
        }
        let model = *self.numbers.pick(&models);
        let of = self.fast.model(model).unwrap().clone();
        let pieces = match self.numbers.once_in(4) {
            true => of.tensors().map(|(no, _)| Piece::Tensor(no)).collect(),
            false => Maker::random_pieces(&mut self.numbers, &of),
        };
        let passes: Vec<PassNo> = self.fast.passes(model).map(|pass| pass.no).collect();
        let pass = match self.numbers.below(3) {
            _ if passes.is_empty() => None,
            0 => None,
            1 => Some(*self.numbers.pick(&passes)),
            _ => passes.first().copied(),
        };
        self.compare(model, pass, &pieces);
    }
}

#[test]
fn fast_and_slow_agree_on_all_recordings() {
    for recording in tt_fixtures::recordings() {
        for keep_bytes in [usize::MAX, 30_000] {
            let label = format!("{} with keep_bytes {keep_bytes}", recording.label);
            let mut both = Both::new(keep_bytes, 1, label);
            for line in Reader::new(recording.text.as_bytes()).unwrap() {
                assert!(both.observe(&line.unwrap()));
                both.compare_all();
                both.ask();
                both.ask();
            }
        }
    }
}

/// Passes random observations to both and compares them after each one. Returns the largest number
/// of passes that were dropped for a single model.
fn play(seed: u64, lines: usize, keep_bytes: usize) -> u64 {
    let mut maker = Maker::new(seed);
    let mut both = Both::new(keep_bytes, seed, String::new());
    assert!(both.observe(&maker.start()));
    for line in 0..lines {
        both.label = format!("seed {seed}, line {line}");
        let observation = maker.next();
        if both.observe(&observation) {
            maker.accepted(&observation);
        }
        if line % 3 == 0 {
            both.compare_all();
        }
        both.ask();
    }
    for _ in 0..20 {
        both.ask();
    }
    let models = both.slow.model_numbers();
    let first = models.filter_map(|model| both.fast.passes(model).next());
    first.map(|pass| pass.no.0 - 1).max().unwrap_or(0)
}

#[test]
fn fast_and_slow_agree_on_random_observations() {
    for seed in 0..40 {
        play(seed, 80, usize::MAX);
    }
}

/// Four contexts of the same model take turns. Each one runs several passes in a row, sometimes
/// more than a helper ever does.
#[test]
fn fast_and_slow_agree_on_main_scheduler() {
    let mut changes = 0;
    for seed in 300..305 {
        let mut numbers = Numbers(seed);
        let mut maker = Maker::new(seed);
        let mut both = Both::new(usize::MAX, seed, String::new());
        assert!(both.observe(&maker.start()));
        let loaded = maker.next();
        assert!(both.observe(&loaded));
        maker.accepted(&loaded);
        let first = loop {
            if let Observation::List(first) = maker.next() {
                break first;
            }
        };
        let mut few = first.reads.clone();
        few.truncate(1);
        let all_reads = [&first.reads, &first.reads, &few, &few];
        for (number, reads) in (1..).zip(all_reads) {
            let list = WorkList {
                list: ListNo(number),
                scheduler: SchedulerNo(number),
                reads: reads.clone(),
                matched: 0,
                ..first.clone()
            };
            assert!(both.observe(&Observation::List(list)));
        }
        let (mut list, mut left, mut counted) = (1, 0, None);
        for call in 1..=300 {
            if left == 0 {
                list = numbers.small(4) + 1;
                left = *numbers.pick(&[1, 1, 1, 2, 3, 20, 70]);
            }
            left -= 1;
            both.label = format!("seed {seed}, call {call}");
            let began = PassBegan {
                call: CallNo(call),
                at: Time(call * 1000),
                list: ListNo(list),
                tokens: 1,
                outputs: 1,
            };
            assert!(both.observe(&Observation::PassBegan(began)));
            let passes: Vec<Pass> = both.fast.passes(first.model).cloned().collect();
            assert_eq!(passes, both.slow.passes(first.model), "{}", both.label);
            let first_call = passes.first().map(|pass| pass.call);
            changes += u32::from(first_call != counted);
            counted = first_call;
        }
    }
    assert!(changes > 20, "only {changes} changes of the main scheduler");
}

/// The memory limit leaves room for some passes in addition to the latest ones, which are always
/// kept. With a lower limit, some answers about the latest passes would become unknown as well, and
/// the slow implementation can't tell when that happens.
#[test]
fn fast_and_slow_agree_when_passes_are_dropped() {
    let forgotten: u64 = (101..114).map(|seed| play(seed, 300, 40_000)).sum();
    assert!(forgotten > 100, "only {forgotten} passes were dropped");
}

/// Without any memory for history, disk reads are unknown, but everything else about the current
/// state must still be correct. No observation may be rejected because it refers to something that
/// has been dropped.
#[test]
fn current_state_is_correct_without_history() {
    for seed in 200..210 {
        let mut maker = Maker::new(seed);
        let (mut fast, mut slow) = (Session::new(0), Slow::default());
        let mut numbers = Numbers(seed);
        let start = maker.start();
        assert!(slow.observe(start.clone()).is_ok() && fast.observe(start).is_ok());
        for line in 0..150 {
            let observation = maker.next();
            if slow.observe(observation.clone()).is_err() {
                continue;
            }
            maker.accepted(&observation);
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
                let oldest = fast.passes(model).next().map(|pass| pass.no);
                slow.keep_from(model, oldest.unwrap_or(PassNo(1)));
                let pieces = Maker::random_pieces(&mut numbers, fast.model(model).unwrap());
                let facts = fast.now(model).unwrap().facts(&pieces);
                let mut wanted = slow.facts(slow.now(model).unwrap(), &pieces);
                wanted.disk = facts.disk.and(wanted.disk);
                assert_eq!(facts, wanted, "seed {seed}, line {line}");
            }
        }
    }
}
