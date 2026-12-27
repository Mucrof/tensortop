//! Decides when the kernel is asked what is in RAM, and what of it is told.
//!
//! Everything is asked at the start. From then on the events say what changes. Once a minute, and
//! whenever events were lost, everything is asked again.

use std::{collections::BTreeMap, mem, sync::mpsc::Sender, time::Duration};

use tt_model::{Model, PageSize, Reading, TensorNo};
use tt_probe::Taken;
use tt_session::{Copied, How, PageRun, Reason, TableBytes};

use crate::{
    ask::{Answer, Bytes, Question},
    cache::{Block, Cache, Moved},
    memory::Address,
};

/// An event and an answer can differ for a moment. After so long, the event was lost.
const PATIENCE_NS: u64 = 1_000_000_000;
/// The pages about which they differ are asked for again after this time.
const PAUSE: Duration = Duration::from_millis(50);
const CHECK_NS: u64 = 60_000_000_000;

struct Tensor {
    /// In the file.
    size_bytes: u64,
    /// The file or a work list says so. Which rows were read is the text itself.
    by_row: bool,
    /// A work list has named it. Before that, nobody knows how it is read.
    named: bool,
}

/// A tensor that the engine has copied into ordinary memory.
struct Copy {
    tensor: TensorNo,
    at: Address,
    bytes: u64,
    /// None until somebody has looked.
    in_ram: Option<Vec<Bytes>>,
}

struct Of {
    tensors: Vec<Tensor>,
    copies: Vec<Copy>,
    /// Something is known that was not told yet.
    due: bool,
    /// Nothing happened in the last period that was told, and none of its passes ran.
    quiet: bool,
}

/// Everything of a model that is in RAM.
pub type Told = (Vec<PageRun>, Vec<Copied>, Vec<TableBytes>);

/// What is known about the models that were there at the start, in their order.
pub struct Ram {
    cache: Cache,
    models: Vec<Of>,
    /// None when nobody asks any more.
    ask: Option<Sender<Question>>,
    /// A question about pages is on its way.
    asking: bool,
    /// When it was asked, and when the last period that is here ended.
    asked_ns: u64,
    ended_ns: u64,
    /// Its answer. It counts when all events are here that are older.
    answer: Option<Vec<Block>>,
    /// Since when the answers and the events differ.
    open_ns: Option<u64>,
    /// Events were lost while a question was on its way, so it has to be asked once more.
    again: bool,
    /// When everything was known last.
    known_ns: Option<u64>,
    missed: u64,
    /// The number of the last question about copies, and when it was asked. None after the answer.
    round: u32,
    looking_ns: Option<u64>,
    /// Looking takes time of the engine's processors. So it is not done all the time.
    look_after_ns: u64,
    /// How much of the engine was swapped out at the last look. None when that has failed.
    swap_bytes: Option<u64>,
}

impl Ram {
    pub fn new<'a>(
        models: impl Iterator<Item = &'a Model> + Clone,
        page: PageSize,
        ask: Sender<Question>,
    ) -> Ram {
        let of = |model: &Model| Of {
            tensors: model
                .tensors()
                .map(|(_, tensor)| Tensor {
                    size_bytes: tensor.range.len_bytes(),
                    by_row: matches!(
                        tensor.reading,
                        Reading::ByRow { .. } | Reading::ByRowAndWhole { .. }
                    ),
                    named: false,
                })
                .collect(),
            copies: Vec::new(),
            due: true,
            quiet: false,
        };
        Ram {
            cache: Cache::new(models.clone(), page),
            models: models.map(of).collect(),
            ask: Some(ask),
            asking: false,
            asked_ns: 0,
            ended_ns: 0,
            answer: None,
            open_ns: None,
            again: false,
            known_ns: None,
            missed: 0,
            round: 0,
            looking_ns: None,
            look_after_ns: 0,
            swap_bytes: Some(0),
        }
    }

    fn send(&self, question: Question) {
        if let Some(ask) = &self.ask {
            // Nobody listens any more only when everything ends.
            let _ = ask.send(question);
        }
    }

    pub fn stop_asking(&mut self) {
        self.ask = None;
    }

    /// Asks about all pages. With `settle`, an event may just have come by unseen.
    pub fn ask_all(&mut self, settle: bool, now_ns: u64) {
        if mem::replace(&mut self.asking, true) {
            self.again |= settle;
            return;
        }
        self.asked_ns = now_ns;
        let question = Question::Pages {
            blocks: self.cache.ask(),
            after: Duration::ZERO,
            settle,
        };
        self.send(question);
    }

    /// Takes in an answer. When there will be no more, it gives the reason.
    pub fn answered(&mut self, answer: Answer, now_ns: u64) -> Option<Reason> {
        match answer {
            Answer::Pages(blocks) => self.answer = Some(blocks),
            Answer::Copies { round, in_ram } if round == self.round => {
                if let Some(since) = self.looking_ns.take() {
                    self.look_after_ns = now_ns + 10 * now_ns.saturating_sub(since);
                }
                let Some(in_ram) = in_ram else {
                    self.swap_bytes = None;
                    return None;
                };
                let mut in_ram = in_ram.into_iter();
                for of in &mut self.models {
                    for (copy, in_ram) in of.copies.iter_mut().zip(&mut in_ram) {
                        let in_ram = Some(in_ram);
                        of.due |= copy.in_ram != in_ram;
                        copy.in_ram = in_ram;
                    }
                }
            }
            Answer::Copies { .. } => {}
            Answer::Unknown(why) => {
                self.known_ns = None;
                self.ask = None;
                return Some(why);
            }
        }
        None
    }

    /// All periods are here that had begun before the answer. Gives the number of pages about which
    /// the events were wrong.
    pub fn settled(&mut self, now_ns: u64) -> u64 {
        let Some(answer) = self.answer.take() else {
            return 0;
        };
        let since = *self.open_ns.get_or_insert(now_ns);
        let compared = self
            .cache
            .compare(&answer, now_ns.saturating_sub(since) >= PATIENCE_NS);
        for model in compared.news {
            self.models[model].due = true;
        }
        if !compared.again.is_empty() {
            self.asked_ns = now_ns;
            self.send(Question::Pages {
                blocks: compared.again,
                after: PAUSE,
                settle: false,
            });
            return compared.differed;
        }
        (self.asking, self.open_ns, self.known_ns) = (false, None, Some(now_ns));
        if mem::take(&mut self.again) {
            self.ask_all(true, now_ns);
        }
        compared.differed
    }

    /// Takes the number of events that nobody has noted since the start, and gives how many of them
    /// are new.
    pub fn lost(&mut self, missed: u64) -> u64 {
        let lost = missed.saturating_sub(self.missed);
        self.missed += lost;
        lost
    }

    /// Comes once a second, with the same number. Gives the same.
    pub fn second(&mut self, missed: u64, swap_bytes: u64, now_ns: u64) -> u64 {
        let lost = self.lost(missed);
        let is_old = |known| now_ns.saturating_sub(known) >= CHECK_NS;
        if lost > 0 {
            self.ask_all(true, now_ns);
        } else if self.known_ns.is_some_and(is_old) {
            self.ask_all(false, now_ns);
        }
        // Without swap the copies stay where they are.
        let may_look = self.looking_ns.is_none() && now_ns >= self.look_after_ns;
        if self.swap_bytes != Some(swap_bytes) && may_look {
            self.swap_bytes = Some(swap_bytes);
            self.look(now_ns);
        }
        lost
    }

    /// Looks where the copies are.
    fn look(&mut self, now_ns: u64) {
        let copies = self.models.iter().flat_map(|of| &of.copies);
        let pieces: Vec<(Address, u64)> = copies.map(|copy| (copy.at, copy.bytes)).collect();
        if pieces.is_empty() {
            return;
        }
        self.round = self.round.wrapping_add(1);
        self.looking_ns = Some(now_ns);
        let round = self.round;
        self.send(Question::Copies { round, pieces });
    }

    /// A work list names these tensors of a model. A copy is where it lies, and how large it is.
    pub fn named(
        &mut self,
        model: usize,
        tensors: impl Iterator<Item = (TensorNo, How, Option<(Address, u64)>)>,
        now_ns: u64,
    ) {
        let Some(of) = self.models.get_mut(model) else {
            return;
        };
        let mut look = false;
        for (no, how, copy) in tensors {
            let Some(tensor) = place(no).and_then(|no| of.tensors.get_mut(no)) else {
                continue;
            };
            of.due |= !mem::replace(&mut tensor.named, true);
            if how == How::Rows && !mem::replace(&mut tensor.by_row, true) {
                // Its pages would give the text away, so they are hidden at once, although the next
                // account of what is in RAM can have to wait for a copy.
                self.cache.hide(model, no);
                of.due = true;
            }
            let Some((at, bytes)) = copy else {
                continue;
            };
            if of
                .copies
                .iter()
                .all(|copy| (copy.tensor, copy.at) != (no, at))
            {
                of.copies.push(Copy {
                    tensor: no,
                    at,
                    bytes: bytes.min(tensor.size_bytes),
                    in_ram: None,
                });
                (look, of.due) = (true, true);
            }
        }
        if look {
            self.look(now_ns);
        }
    }

    /// The engine has thrown its models away. The pages of the files stay as they are.
    pub fn forget(&mut self) {
        for of in &mut self.models {
            of.tensors
                .iter_mut()
                .for_each(|tensor| tensor.named = false);
            of.copies.clear();
            (of.due, of.quiet) = (true, false);
        }
    }

    /// What a period did to each model.
    pub fn moved(&mut self, taken: &Taken) -> Vec<Moved> {
        // It began when the one before it ended.
        let is_new = self.ended_ns >= self.asked_ns;
        self.ended_ns = taken.ended_ns;
        self.cache.apply(taken, is_new)
    }

    /// The periods are not told, so what one of them changed is told with all the rest.
    pub fn tell_all(&mut self, moved: &[Moved]) {
        for (of, moved) in self.models.iter_mut().zip(moved) {
            of.due |= !moved.is_nothing();
        }
    }

    /// While an engine waits, a period goes by every second in which nothing happens. The first one
    /// says so, and the others say it again. `own` says that a pass over this model ran.
    pub fn is_news(&mut self, model: usize, moved: &Moved, own: bool) -> bool {
        let quiet = !own && moved.is_nothing();
        let was_quiet = self
            .models
            .get_mut(model)
            .map(|of| mem::replace(&mut of.quiet, quiet));
        !(quiet && was_quiet == Some(true))
    }

    /// Everything of this model that is in RAM, when it has to be told and is known. From here on the
    /// periods list the same tensors as this.
    pub fn due(&mut self, model: usize) -> Option<Told> {
        let of = self.models.get_mut(model).filter(|of| of.due)?;
        self.known_ns?;
        // Of a tensor with two copies the bytes count that are there in both.
        let mut found: BTreeMap<u32, Vec<Bytes>> = BTreeMap::new();
        for copy in &of.copies {
            let in_ram = copy.in_ram.as_ref()?;
            found
                .entry(copy.tensor.0)
                .and_modify(|other| *other = in_both(other, in_ram))
                .or_insert_with(|| in_ram.clone());
        }
        of.due = false;
        let tensors = &of.tensors;
        let tensor = |no: TensorNo| place(no).and_then(|no| tensors.get(no));
        self.cache.list(model, |no| {
            tensor(no).is_some_and(|tensor| tensor.named && !tensor.by_row)
        });
        let (pages, tables) = self.cache.in_ram(model);
        let mut copies = Vec::new();
        for (no, in_ram) in found {
            let no = TensorNo(no);
            let copied = |(start, end)| Copied {
                tensor: no,
                start,
                end,
            };
            if tensor(no).is_some_and(|tensor| tensor.by_row) {
                // Which of its pages were not swapped out says which rows were read. So it is told
                // how many bytes there are, as if they lay at the start.
                let bytes = in_ram.iter().map(|(start, end)| end - start).sum();
                copies.extend((bytes > 0).then(|| copied((0, bytes))));
            } else {
                copies.extend(in_ram.into_iter().map(copied));
            }
        }
        Some((pages, copies, tables))
    }
}

fn place(no: TensorNo) -> Option<usize> {
    usize::try_from(no.0).ok()
}

/// The bytes that are in both lists. Each is in ascending order.
fn in_both(one: &[Bytes], other: &[Bytes]) -> Vec<Bytes> {
    let (mut one, mut other) = (one.iter().peekable(), other.iter().peekable());
    let mut both = Vec::new();
    while let (Some(a), Some(b)) = (one.peek(), other.peek()) {
        let (start, end) = (a.0.max(b.0), a.1.min(b.1));
        if start < end {
            both.push((start, end));
        }
        if a.1 < b.1 {
            one.next();
        } else {
            other.next();
        }
    }
    both
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "a test may stop where it stands")]
mod tests {
    use std::sync::mpsc::{Receiver, TryRecvError, channel};

    use tt_probe::{InFile, Word};

    use super::*;
    use crate::cache::{
        Seen,
        tests::{MATRIX, PAGE, SCORES, TABLE, model},
    };

    const SECOND: u64 = 1_000_000_000;

    /// One model of 200 pages.
    fn ram() -> (Ram, Receiver<Question>) {
        let (ask, questions) = channel();
        let page = PageSize::new(PAGE).unwrap();
        (Ram::new([&model()].into_iter(), page, ask), questions)
    }

    /// An answer about the only block: which of the first 64 pages the kernel's table holds, and which
    /// of them have their bytes.
    fn first(present: u64, ready: u64) -> Answer {
        let mut seen = [Seen::default(); 64];
        seen[0] = Seen {
            ram: ready,
            present,
            ready,
            first: present,
        };
        Answer::Pages(vec![((0, 0), seen)])
    }

    fn about_pages(after: Duration, settle: bool) -> Question {
        Question::Pages {
            blocks: vec![(0, 0)],
            after,
            settle,
        }
    }

    /// All pages are known, and the first eight are in RAM.
    fn known(now_ns: u64) -> (Ram, Receiver<Question>) {
        let (mut ram, questions) = ram();
        ram.ask_all(true, 0);
        questions.recv().unwrap();
        ram.answered(first(0xff, 0xff), now_ns);
        assert_eq!(ram.due(0), None, "events that are older can still come");
        assert_eq!(ram.settled(now_ns), 0);
        (ram, questions)
    }

    fn pages(told: &Told) -> Vec<(u64, u64)> {
        let pages = told.0.iter().map(|run| (run.pages.start, run.pages.end));
        pages.collect()
    }

    #[test]
    fn it_is_told_when_the_pages_and_all_copies_are_known() {
        let (mut ram, questions) = known(0);
        // Nobody knows yet how the engine reads anything, so only a page with two tensors is listed.
        let told = ram.due(0).unwrap();
        assert_eq!(pages(&told), [(0, 1)]);
        assert_eq!((told.1.len(), told.2[0].bytes), (0, 7 * PAGE));
        assert_eq!(ram.due(0), None, "nothing is new");

        // A list names a tensor that the engine reads from the file, and then the same again.
        let matrix = || iter_of(MATRIX, How::Whole, None);
        ram.named(0, matrix(), 0);
        assert!(ram.due(0).is_some());
        ram.named(0, matrix(), 0);
        assert_eq!(ram.due(0), None);

        // Two copies of the scores, one larger than the tensor in the file, and one of the table.
        let bytes = 70 * PAGE;
        let copies = [(SCORES, How::Whole, 1), (SCORES, How::Whole, 2)];
        let copies = copies.into_iter().chain([(TABLE, How::Rows, 3)]);
        let copies = copies.map(|(no, how, at)| (no, how, Some((Address(at << 32), 2 * bytes))));
        ram.named(0, copies, 0);
        let size = bytes - PAGE / 2;
        let pieces = [(1, size), (2, size), (3, bytes)];
        let pieces = pieces
            .map(|(at, bytes)| (Address(at << 32), bytes))
            .to_vec();
        assert_eq!(
            questions.try_recv(),
            Ok(Question::Copies { round: 1, pieces })
        );
        assert_eq!(ram.due(0), None, "without the copies it would be wrong");
        let answer = |round| Answer::Copies {
            round,
            in_ram: Some(vec![
                vec![(0, 100), (200, 300)],
                vec![(50, 250)],
                vec![(8, 16), (32, 40)],
            ]),
        };
        ram.answered(answer(0), 0);
        assert_eq!(ram.due(0), None, "an answer to an older question");
        ram.answered(answer(1), 0);
        let told = ram.due(0).unwrap();
        let copied = told.1.iter().map(|c| (c.tensor, c.start, c.end));
        // Which rows of the table are in RAM is told to nobody.
        let expected = [(TABLE, 0, 16), (SCORES, 50, 100), (SCORES, 200, 250)];
        assert_eq!(copied.collect::<Vec<_>>(), expected);

        // The engine throws the model away. Nothing is known about its tensors then.
        ram.forget();
        let told = ram.due(0).unwrap();
        assert_eq!((pages(&told), told.1), (vec![(0, 1)], vec![]));
    }

    fn iter_of(
        no: TensorNo,
        how: How,
        copy: Option<(Address, u64)>,
    ) -> impl Iterator<Item = (TensorNo, How, Option<(Address, u64)>)> {
        [(no, how, copy)].into_iter()
    }

    /// In the period that runs at the question a page comes, and its event is noted. Then it goes, and
    /// that event is lost.
    #[test]
    fn an_event_from_before_the_question_does_not_outweigh_the_answer() {
        let (mut ram, questions) = known(SECOND);
        ram.due(0);
        assert_eq!(ram.second(1, 0, 2 * SECOND), 1);
        questions.recv().unwrap();
        ram.answered(first(0xff, 0xff), 3 * SECOND);
        let word = Word {
            at: 0,
            read: 1 << 9,
            gone: 0,
            first: 1 << 9,
        };
        ram.moved(&Taken {
            files: vec![InFile {
                words: vec![word],
                ..InFile::default()
            }],
            ended_ns: 3 * SECOND,
            ..Taken::default()
        });
        // The two differ, so the page is asked for again, until the answer counts.
        assert_eq!(ram.settled(3 * SECOND), 0);
        assert_eq!(questions.try_recv(), Ok(about_pages(PAUSE, false)));
        ram.answered(first(0xff, 0xff), 5 * SECOND);
        assert_eq!(ram.settled(5 * SECOND), 1);
        ram.models[0].due = true;
        assert_eq!(ram.due(0).unwrap().2[0].bytes, 7 * PAGE);
    }

    #[test]
    fn a_page_on_its_way_is_asked_for_again() {
        let (mut ram, questions) = ram();
        ram.ask_all(true, 0);
        assert_eq!(questions.try_recv(), Ok(about_pages(Duration::ZERO, true)));
        // Its bytes have not arrived, and they do not for a whole second.
        for now_ns in [0, SECOND / 2] {
            ram.answered(first(1, 0), now_ns);
            ram.settled(now_ns);
            assert_eq!(questions.try_recv(), Ok(about_pages(PAUSE, false)));
            assert_eq!(ram.due(0), None);
        }
        ram.answered(first(1, 0), SECOND);
        ram.settled(SECOND);
        assert!(questions.try_recv().is_err());
        assert_eq!(pages(&ram.due(0).unwrap()), [(0, 1)]);
    }

    #[test]
    fn everything_is_asked_again_once_a_minute_and_after_every_loss() {
        let (mut ram, questions) = known(SECOND);
        assert_eq!(ram.second(0, 0, 60 * SECOND), 0);
        assert!(questions.try_recv().is_err());
        assert_eq!(ram.second(0, 0, 61 * SECOND), 0);
        assert_eq!(questions.try_recv(), Ok(about_pages(Duration::ZERO, false)));

        // Two events are lost while that question is on its way, so it is asked once more.
        assert_eq!(ram.second(2, 0, 62 * SECOND), 2);
        assert_eq!(ram.second(2, 0, 63 * SECOND), 0);
        assert!(questions.try_recv().is_err());
        ram.answered(first(0xff, 0xff), 63 * SECOND);
        ram.settled(63 * SECOND);
        assert_eq!(questions.try_recv(), Ok(about_pages(Duration::ZERO, true)));

        // A page is gone, and the event about it was one of those that were lost.
        for now in [64, 65] {
            ram.answered(first(0xfe, 0xfe), now * SECOND);
            assert_eq!(ram.settled(now * SECOND), now - 64);
        }
        assert_eq!(pages(&ram.due(0).unwrap()), []);
    }

    #[test]
    fn the_copies_are_looked_at_again_when_swap_changes() {
        let (mut ram, questions) = known(0);
        ram.second(0, 1, SECOND);
        assert!(questions.try_recv().is_err(), "there is no copy");
        let copy = Some((Address(PAGE), PAGE));
        ram.named(0, iter_of(SCORES, How::Whole, copy), SECOND);
        // The first look takes a second. So the next one comes after ten more.
        let answer = |round| Answer::Copies {
            round,
            in_ram: Some(vec![vec![]]),
        };
        assert!(is_copies(questions.try_recv()));
        ram.second(0, 2, 2 * SECOND);
        ram.answered(answer(1), 2 * SECOND);
        ram.second(0, 2, 11 * SECOND);
        assert!(questions.try_recv().is_err());
        ram.second(0, 2, 12 * SECOND);
        assert!(is_copies(questions.try_recv()));
        ram.answered(answer(2), 12 * SECOND);
        ram.second(0, 2, 40 * SECOND);
        assert!(questions.try_recv().is_err(), "nothing has changed");
    }

    fn is_copies(question: Result<Question, TryRecvError>) -> bool {
        matches!(question, Ok(Question::Copies { .. }))
    }

    #[test]
    fn a_look_that_has_failed_is_repeated() {
        let (mut ram, questions) = known(0);
        let copy = Some((Address(PAGE), PAGE));
        ram.named(0, iter_of(SCORES, How::Whole, copy), 0);
        for round in 1..4 {
            assert!(is_copies(questions.try_recv()));
            let in_ram = (round == 3).then(|| vec![vec![(0, PAGE)]]);
            ram.answered(Answer::Copies { round, in_ram }, 0);
            assert_eq!(ram.due(0).is_some(), round == 3);
            ram.second(0, 0, u64::from(round) * SECOND);
        }
        assert!(questions.try_recv().is_err());
    }

    #[test]
    fn a_kernel_that_does_not_say_it_is_not_asked_again() {
        let (mut ram, questions) = ram();
        ram.ask_all(true, 0);
        questions.recv().unwrap();
        let why = Reason::KernelLacks("table".to_owned());
        assert_eq!(ram.answered(Answer::Unknown(why.clone()), 0), Some(why));
        assert_eq!(ram.second(1, 1, 100 * SECOND), 1);
        assert!(questions.try_recv().is_err());
        assert_eq!(ram.due(0), None);
    }

    #[test]
    fn a_period_without_anything_is_told_once() {
        let (mut ram, _questions) = ram();
        let nothing = Moved::default();
        let told = [true, false, false].map(|own| ram.is_news(0, &nothing, own));
        assert_eq!(told, [true, true, false]);
        let moved = &ram.moved(&Taken {
            files: vec![InFile {
                words: vec![Word {
                    at: 0,
                    read: 1,
                    gone: 0,
                    first: 1,
                }],
                ..InFile::default()
            }],
            ..Taken::default()
        })[0];
        let told = [moved, &nothing, &nothing].map(|moved| ram.is_news(0, moved, false));
        assert_eq!(told, [true, true, false]);
    }

    #[test]
    fn what_is_in_both_lists() {
        let table = [
            (vec![], vec![(0, 9)], vec![]),
            (vec![(0, 9)], vec![(0, 9)], vec![(0, 9)]),
            (vec![(0, 2), (4, 6)], vec![(2, 4), (6, 9)], vec![]),
            (
                vec![(0, 5), (6, 9)],
                vec![(1, 2), (3, 7)],
                vec![(1, 2), (3, 5), (6, 7)],
            ),
        ];
        for (one, other, both) in table {
            assert_eq!(in_both(&one, &other), both);
            assert_eq!(in_both(&other, &one), both);
        }
    }
}
