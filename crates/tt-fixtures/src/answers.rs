//! Works out what has to be known after a pass.
//!
//! It is slow on purpose. Every answer goes through the recording from its first line, and through
//! every page that it is about, so that the code says what the words say.

use crate::story::{Disk, Event, Home, Model};
use crate::{Answer, Ended, InMemory, MadePass, OfNoPiece, Part, PassRun, Used};

mod asked;
mod disk;
mod memory;
mod passes;
mod used;

use asked::{Asked, asked};
use memory::{From, Memory, Units, homes_of};
use passes::Seen;

pub(crate) const PAGE: u64 = 4096;
const WINDOW: usize = 64;

/// A model as it was after one of its passes.
struct Past<'a> {
    model: &'a Model,
    /// The recording with the start of the pass as its last line. A list that stands behind it belongs
    /// to a later one.
    lists: &'a [Event],
    /// The recording as far as it says something about these passes.
    told: &'a [Event],
    /// The passes up to this one.
    passes: Vec<Seen<'a>>,
    /// None until a line has told it.
    memory: Option<Memory>,
    units: Units,
}

/// What has to be known about these parts after some passes of a model, or after every one when none
/// is named.
pub(crate) fn after_each_pass(
    story: &[Event],
    model: &Model,
    parts: &[Part],
    after: &[u64],
) -> Vec<Answer> {
    let count = passes::of(story, model).len();
    let mut answers = Vec::new();
    for place in (0..count).filter(|place| after.is_empty() || after.contains(&number(*place))) {
        let past = Past::after(story, model, place);
        answers.extend(parts.iter().map(|part| past.answer(part)));
    }
    answers
}

/// The same after the last line, about the latest pass. Its number is 0 when there was none yet.
pub(crate) fn at_the_end(story: &[Event], model: &Model, parts: &[Part]) -> Vec<Answer> {
    let past = Past {
        model,
        lists: story,
        told: story,
        passes: passes::of(story, model),
        memory: Memory::after(story, model),
        units: Units::after(story, model.number),
    };
    parts.iter().map(|part| past.answer(part)).collect()
}

/// The lines up to the last one about these passes of a model themselves.
fn up_to<'a>(story: &'a [Event], model: &Model, passes: &[Seen]) -> &'a [Event] {
    let is_one = |call: &u64| passes.iter().any(|pass| pass.begin.call == *call);
    let last = story.iter().rposition(|event| match event {
        Event::Begin(begin) => is_one(&begin.call),
        Event::End(end) => is_one(&end.call),
        Event::Disk(disk) => disk.model == model.number && disk.calls.iter().any(is_one),
        _ => false,
    });
    &story[..last.map_or(0, |last| last + 1)]
}

/// The lines up to the last one that changes an answer about these passes. What was read in a
/// period that they share with another pass can have been used by that one, and its end says so.
fn all_about<'a>(story: &'a [Event], model: &Model, passes: &[Seen]) -> &'a [Event] {
    let own = up_to(story, model, passes);
    let is_one = |call: &u64| passes.iter().any(|pass| pass.begin.call == *call);
    let periods = disk::periods(own, model.number).into_iter();
    let shared: Vec<u64> = periods
        .filter(|period| period.calls.iter().any(is_one))
        .flat_map(|period| period.calls.iter().copied())
        .collect();
    let last_end = story
        .iter()
        .rposition(|event| matches!(event, Event::End(end) if shared.contains(&end.call)));
    &story[..own.len().max(last_end.map_or(0, |last| last + 1))]
}

impl<'a> Past<'a> {
    /// After the pass at this place among the passes of the model.
    fn after(story: &'a [Event], model: &'a Model, place: usize) -> Past<'a> {
        let mut passes = passes::of(story, model);
        passes.truncate(place + 1);
        let call = passes[place].begin.call;
        let start = passes::start(story, call);
        let lines = up_to(story, model, &passes);
        Past {
            model,
            lists: &story[..start.map_or(story.len(), |start| start + 1)],
            told: all_about(story, model, &passes),
            passes,
            memory: Memory::after(lines, model),
            units: Units::after(lines, model.number),
        }
    }

    fn answer(&self, part: &Part) -> Answer {
        let question = asked(self.model, part);
        let homes = self.homes(&question);
        // The bytes of those tensors whose places are known in this way.
        let known = |wanted| {
            let of = question
                .iter()
                .filter(|asked| self.places(asked).0 == wanted);
            of.map(Asked::bytes).sum()
        };
        let (beside_copy_bytes, beside_at_least) = self.beside_copies(&question);
        // None of them when there was no pass yet.
        let this = &self.passes[self.passes.len().saturating_sub(1)..];
        Answer {
            model: self.model.number,
            pass: u64::try_from(self.passes.len()).unwrap_or(u64::MAX),
            part: part.clone(),
            size_bytes: question.iter().map(Asked::bytes).sum(),
            homes,
            unnamed_bytes: known(From::Nobody),
            only_placed_bytes: known(From::Memory),
            beside_copy_bytes,
            beside_at_least,
            used: used::used(&question, this),
            traffic: this.last().and_then(|_| self.traffic(&question, this)),
            last_use: self.last_use(&question),
            window: self.run(&question, &self.window()),
            prompt: self.run(&question, &self.prompt()),
        }
    }

    /// Where the engine has a tensor.
    fn places(&self, asked: &Asked) -> (From, Vec<Home>) {
        homes_of(self.lists, self.model.number, asked.number)
    }

    /// The bytes at every home. A tensor of which nobody knows it counts at the file.
    fn homes(&self, question: &[Asked]) -> [InMemory; 5] {
        let mut homes = [InMemory::default(); 5];
        for asked in question {
            for home in self.places(asked).1 {
                let found = match (home, &self.memory) {
                    (Home::Gpu, _) => memory::all_in_ram(asked),
                    (Home::Unknown, _) | (_, None) => memory::unknown(asked),
                    (Home::File, Some(memory)) => memory.in_file(asked),
                    (Home::Converted | Home::Copied, Some(memory)) => memory.in_copy(asked),
                };
                let sum = &mut homes[place(home)];
                sum.in_ram_bytes += found.in_ram_bytes;
                sum.not_in_ram_bytes += found.not_in_ram_bytes;
                sum.unknown_bytes += found.unknown_bytes;
            }
        }
        homes
    }

    /// The bytes in RAM at the file, of the tensors that the engine reads elsewhere, and whether there
    /// can be more of them.
    fn beside_copies(&self, question: &[Asked]) -> (u64, bool) {
        let (mut bytes, mut at_least) = (0, false);
        for asked in question {
            let (_, homes) = self.places(asked);
            if homes.contains(&Home::File) {
                continue;
            }
            let at_the_file = match &self.memory {
                Some(memory) => memory.in_file(asked),
                None => memory::unknown(asked),
            };
            // When nobody has found the place where the engine reads it, that can be the file.
            let is_elsewhere = !homes.contains(&Home::Unknown);
            if is_elsewhere {
                bytes += at_the_file.in_ram_bytes;
            }
            at_least |= at_the_file.unknown_bytes > 0;
            at_least |= !is_elsewhere && at_the_file.in_ram_bytes > 0;
        }
        (bytes, at_least)
    }

    fn last_use(&self, question: &[Asked]) -> Option<u64> {
        let was_used = |pass: &Seen| matches!(used::used(question, &[*pass]), Used::Yes { .. });
        self.passes.iter().rposition(was_used).map(number)
    }

    fn window(&self) -> Vec<Seen<'a>> {
        let generating: Vec<Seen> = self
            .passes
            .iter()
            .filter(|pass| pass.generates())
            .copied()
            .collect();
        generating[generating.len().saturating_sub(WINDOW)..].to_vec()
    }

    /// The passes since the last one that generated.
    fn prompt(&self) -> Vec<Seen<'a>> {
        let generated = self.passes.iter().rposition(Seen::generates);
        self.passes[generated.map_or(0, |last| last + 1)..].to_vec()
    }

    fn run(&self, question: &[Asked], passes: &[Seen]) -> PassRun {
        let mut run = PassRun {
            traffic: self.traffic(question, passes),
            need_bytes: used::need(question, passes, &self.units, |tensor| {
                let memory = self.memory.as_ref();
                memory.is_some_and(|memory| memory.counts(tensor))
            }),
            ..PassRun::default()
        };
        for pass in passes {
            run.passes += 1;
            match used::used(question, &[*pass]) {
                Used::No => {}
                Used::Yes { .. } => run.used_in += 1,
                Used::Unknown(_) => run.unknown_in += 1,
            }
        }
        match used::used(question, passes) {
            Used::No => {}
            Used::Yes { bytes, at_least } => {
                run.used_bytes = bytes;
                run.at_least = at_least;
            }
            Used::Unknown(_) => run.at_least = true,
        }
        run
    }

    /// None when one of the passes has no period.
    fn traffic(&self, question: &[Asked], passes: &[Seen]) -> Option<crate::Traffic> {
        let calls: Vec<u64> = passes.iter().map(|pass| pass.begin.call).collect();
        let periods = disk::periods(self.told, self.model.number);
        let has_period = |call: &u64| periods.iter().any(|period| period.calls.contains(call));
        if !calls.iter().all(has_period) {
            return None;
        }
        let so_far = passes
            .iter()
            .any(|pass| is_told_so_far(self.told, self.model, pass, &periods));
        let theirs: Vec<&Disk> = periods
            .into_iter()
            .filter(|period| calls.iter().any(|call| period.calls.contains(call)))
            .collect();
        let traffic = disk::traffic(self.told, question, &theirs)?;
        Some(crate::Traffic { so_far, ..traffic })
    }
}

/// Whether a pass can have read more than its periods say, after these lines.
fn is_told_so_far(told: &[Event], model: &Model, pass: &Seen, periods: &[&Disk]) -> bool {
    let Some(end) = pass.end else {
        // When another one has begun behind it, it does not run any more.
        let passes = passes::of_scheduler(told, model.number, pass.list.scheduler);
        return passes
            .last()
            .is_some_and(|last| last.begin.call == pass.begin.call);
    };
    let of_this = periods
        .iter()
        .filter(|period| period.calls.contains(&pass.begin.call));
    of_this.map(|period| period.at).max() < Some(pass.begin.at + end.ns)
}

/// The number of a pass, by its place among the passes of its model.
fn number(place: usize) -> u64 {
    u64::try_from(place + 1).unwrap_or(u64::MAX)
}

/// What has to be known about the passes themselves, in the order in which they began.
pub(crate) fn made_passes(story: &[Event]) -> Vec<MadePass> {
    let all = passes::all(story);
    let mut made = Vec::new();
    for (place, pass) in all.iter().enumerate() {
        let Some(model) = model(story, pass.list.model) else {
            continue;
        };
        let own = passes::of(story, model);
        let Some(this) = own.iter().position(|own| own.begin.call == pass.begin.call) else {
            continue;
        };
        let start = passes::start(story, pass.begin.call).unwrap_or(0);
        let counted = passes::counted(&story[..start], model);
        let helpers = all[..place]
            .iter()
            .rev()
            .take_while(|other| is_helper(story, other, pass, counted))
            .count();
        let next = own.get(this + 1);
        // Nobody can ask about it before its scheduler counts.
        let since = model.later.last();
        let since = since.and_then(|(call, _)| passes::start(story, *call));
        let own_lines = all_about(story, model, &own[..=this]).len();
        made.push(MadePass {
            model: model.number,
            pass: number(this),
            call: pass.begin.call,
            // The recording has one line before the story begins.
            last_line: number(own_lines.max(since.map_or(0, |since| since + 1))),
            began_ns: pass.begin.at,
            ended: match (pass.end, next) {
                (Some(end), _) => Ended::Took { ns: end.ns },
                (None, Some(_)) => Ended::BrokenOff,
                (None, None) => Ended::Running,
            },
            tokens: pass.begin.tokens,
            outputs: pass.begin.outputs,
            generates: pass.generates(),
            helpers: match model.helps {
                true => 0,
                false => u32::try_from(helpers).unwrap_or(u32::MAX),
            },
            disk_shared_with: sharing(story, model, &own, this),
            read_of_no_piece: read_of_no_piece(story, model, pass),
            read_afterwards: read_afterwards(story, model, pass, next),
            of_no_piece_afterwards: of_no_piece(&periods_behind(story, model, pass, next)),
            cache_bytes: pass.list.cache_bytes,
            read_ahead_bytes: model.read_ahead_bytes,
            text: pass.end.and_then(|end| end.text).map(str::to_owned),
        });
    }
    made
}

/// Whether a pass proposed tokens for this one instead of generating them. Of the same model, those
/// of the scheduler that had `counted` until then did not.
fn is_helper(story: &[Event], pass: &Seen, this: &Seen, counted: u32) -> bool {
    match pass.list.model == this.list.model {
        true => ![counted, this.list.scheduler].contains(&pass.list.scheduler),
        false => model(story, pass.list.model).is_some_and(|model| model.helps),
    }
}

/// The other passes that stand in a period with this one.
fn sharing(story: &[Event], model: &Model, passes: &[Seen], this: usize) -> Vec<u64> {
    let call = passes[this].begin.call;
    let periods = disk::periods(story, model.number);
    let with_it = |other: u64| {
        periods
            .iter()
            .any(|period| period.calls.contains(&call) && period.calls.contains(&other))
    };
    (0..passes.len())
        .filter(|other| *other != this && with_it(passes[*other].begin.call))
        .map(number)
        .collect()
}

fn read_of_no_piece(story: &[Event], model: &Model, pass: &Seen) -> Option<OfNoPiece> {
    let mut periods = disk::periods(story, model.number);
    periods.retain(|period| period.calls.contains(&pass.begin.call));
    Some(OfNoPiece {
        so_far: is_told_so_far(story, model, pass, &periods),
        ..of_no_piece(&periods)?
    })
}

fn of_no_piece(periods: &[&Disk]) -> Option<OfNoPiece> {
    if periods.is_empty() {
        return None;
    }
    Some(OfNoPiece {
        again_bytes: periods.iter().map(|period| period.again_bytes).sum(),
        other_bytes: periods.iter().map(|period| period.other_bytes).sum(),
        so_far: false,
    })
}

fn read_afterwards(
    story: &[Event],
    model: &Model,
    pass: &Seen,
    next: Option<&Seen>,
) -> Option<crate::Traffic> {
    let periods = periods_behind(story, model, pass, next);
    if periods.is_empty() {
        return None;
    }
    disk::traffic(story, &asked(model, &Part::Everything), &periods)
}

/// The periods between a pass and the next one. Only a helper can have run in one of them.
fn periods_behind<'a>(
    story: &'a [Event],
    model: &Model,
    pass: &Seen,
    next: Option<&Seen>,
) -> Vec<&'a Disk> {
    let own = passes::of(story, model);
    let is_own = |call: &u64| own.iter().any(|pass| pass.begin.call == *call);
    let between = |period: &&Disk| {
        !period.calls.iter().any(is_own)
            && period.at > pass.begin.at
            && next.is_none_or(|next| period.at <= next.begin.at)
    };
    let periods = disk::periods(story, model.number).into_iter();
    periods.filter(between).collect()
}

fn model(story: &[Event], number: u32) -> Option<&Model> {
    story.iter().find_map(|event| match event {
        Event::Model(model) if model.number == number => Some(model),
        _ => None,
    })
}

/// The places of the homes in an answer.
fn place(home: Home) -> usize {
    match home {
        Home::File => 0,
        Home::Converted => 1,
        Home::Copied => 2,
        Home::Gpu => 3,
        Home::Unknown => 4,
    }
}
