//! Decides when the kernel is asked what is in RAM, and what of it is told.
//!
//! Everything is asked at the start, and again when a model comes. From then on the events say what
//! changes. Once a minute, and whenever events were lost, everything is asked again.

use std::{
    collections::{BTreeMap, BTreeSet},
    mem,
    sync::mpsc::Sender,
    time::Duration,
};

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
    has_experts: bool,
    /// A work list has named it at some time.
    named: bool,
}

impl Tensor {
    /// Whether it can be told which of its pages are in RAM. For a table that would say which rows were
    /// read. As long as nobody knows how a tensor is read, it can be a table, but no stack of experts
    /// is one.
    fn is_listed(&self) -> bool {
        (self.named || self.has_experts) && !self.by_row
    }
}

/// A tensor that the engine has copied into ordinary memory.
struct Copy {
    tensor: TensorNo,
    at: Address,
    bytes: u64,
    /// Found by a memory search. No compute graph has named it yet.
    only_seen: bool,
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

/// What is known about the models that are followed, in the order in which they came.
pub struct Ram {
    cache: Cache,
    models: Vec<Of>,
    /// All pages of so many models are known, from the first model on. One that comes while a question
    /// is on its way is not in that question.
    known: usize,
    /// None when nobody asks any more.
    ask: Option<Sender<Question>>,
    /// A question about pages is on its way.
    asking: bool,
    /// So many models it is about.
    asked: usize,
    /// When it was asked, and when the last period that is here ended.
    asked_ns: u64,
    ended_ns: u64,
    /// Its answer. It counts when all events are here that are older.
    answer: Option<Vec<Block>>,
    /// Since when the answers and the events differ.
    open_ns: Option<u64>,
    /// Events were lost while a question was on its way, so it has to be asked once more.
    again: bool,
    /// When a question about everything was settled last.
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
    pub fn new(page: PageSize, ask: Sender<Question>) -> Ram {
        Ram {
            cache: Cache::new(page),
            models: Vec::new(),
            known: 0,
            ask: Some(ask),
            asking: false,
            asked: 0,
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

    /// The pages of this model are followed as well. Nothing is told about it before everything was asked
    /// once more.
    pub fn add(&mut self, model: &Model) {
        let tensor = |tensor: &tt_model::Tensor| Tensor {
            size_bytes: tensor.range.len_bytes(),
            by_row: matches!(
                tensor.reading,
                Reading::ByRow { .. } | Reading::ByRowAndWhole { .. }
            ),
            has_experts: tensor.expert_set.is_some(),
            named: false,
        };
        self.cache.add(model);
        self.models.push(Of {
            tensors: model.tensors().map(|(_, of)| tensor(of)).collect(),
            copies: Vec::new(),
            due: true,
            quiet: false,
        });
    }

    /// How many models are followed.
    pub fn models(&self) -> usize {
        self.models.len()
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
        (self.asked, self.asked_ns) = (self.models.len(), now_ns);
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
                (self.known, self.known_ns) = (0, None);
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
        (self.asking, self.open_ns) = (false, None);
        (self.known, self.known_ns) = (self.asked, Some(now_ns));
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
        let (mut named, mut copies) = (BTreeSet::new(), BTreeMap::new());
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
            named.insert(no.0);
            copies.extend(copy.map(|(at, bytes)| ((no.0, at), bytes.min(tensor.size_bytes))));
        }
        let before = of.copies.len();
        of.copies.retain_mut(|copy| {
            if copies.remove(&(copy.tensor.0, copy.at)).is_some() {
                copy.only_seen = false;
                return true;
            }
            // The compute graph reads the tensor from another address, so drop the search result.
            !(copy.only_seen && named.contains(&copy.tensor.0))
        });
        let has_dropped = of.copies.len() < before;
        of.due |= has_dropped;
        let new = copies.into_iter().map(|((no, at), bytes)| Copy {
            tensor: TensorNo(no),
            at,
            bytes,
            only_seen: false,
            in_ram: None,
        });
        let new: Vec<Copy> = new.collect();
        if has_dropped && new.is_empty() {
            self.look_anew();
        }
        self.add_copies(model, new, now_ns);
    }

    /// Adds copies that a memory search has found. No compute graph has named these tensors since the
    /// model was loaded.
    pub fn seen(
        &mut self,
        model: usize,
        copies: impl Iterator<Item = (TensorNo, (Address, u64))>,
        now_ns: u64,
    ) {
        let Some(of) = self.models.get(model) else {
            return;
        };
        let copies = copies.filter_map(|(tensor, (at, bytes))| {
            Some(Copy {
                tensor,
                at,
                bytes: bytes.min(of.tensors.get(place(tensor)?)?.size_bytes),
                only_seen: true,
                in_ram: None,
            })
        });
        let copies = copies.collect();
        self.add_copies(model, copies, now_ns);
    }

    fn add_copies(&mut self, model: usize, copies: Vec<Copy>, now_ns: u64) {
        if !copies.is_empty() {
            self.models[model].due = true;
            self.models[model].copies.extend(copies);
            self.look(now_ns);
        }
    }

    /// Restarts a running query after copies were removed, because its result would still include them.
    fn look_anew(&mut self) {
        if let Some(since_ns) = self.looking_ns {
            self.look(since_ns);
        }
    }

    /// The engine has given back the memory of this model. The pages of its files stay as they are.
    pub fn forget(&mut self, model: usize) {
        if let Some(of) = self.models.get_mut(model) {
            of.copies.clear();
            (of.due, of.quiet) = (true, false);
        }
        self.look_anew();
    }

    /// Whoever is told has forgotten this model, and with it what the lists have named.
    pub fn forget_lists(&mut self, model: usize) {
        if let Some(of) = self.models.get_mut(model) {
            of.tensors
                .iter_mut()
                .for_each(|tensor| tensor.named = false);
            of.due = true;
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
        let known = self.models.get_mut(..self.known)?;
        let of = known.get_mut(model).filter(|of| of.due)?;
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
        let is_listed = |no: TensorNo| tensor(no).is_some_and(Tensor::is_listed);
        self.cache.list(model, is_listed);
        let (pages, tables) = self.cache.in_ram(model);
        let mut copies = Vec::new();
        for (no, in_ram) in found {
            let no = TensorNo(no);
            let copied = |(start, end)| Copied {
                tensor: no,
                start,
                end,
            };
            if is_listed(no) {
                copies.extend(in_ram.into_iter().map(copied));
            } else {
                // Which of its pages were not swapped out says which rows were read. So it is told
                // how many bytes there are, as if they lay at the start.
                let bytes = in_ram.iter().map(|(start, end)| end - start).sum();
                copies.extend((bytes > 0).then(|| copied((0, bytes))));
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
        let mut ram = Ram::new(PageSize::new(PAGE).unwrap(), ask);
        ram.add(&model());
        (ram, questions)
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

    /// An answer counts all copies that there were when it was asked for.
    #[test]
    fn an_answer_about_a_model_that_is_gone_is_given_to_no_other() {
        let (mut ram, questions) = known(0);
        ram.add(&model());
        for (no, at) in [(0, 1 << 32), (1, 2 << 32)] {
            let copy = Some((Address(at), PAGE));
            ram.named(no, iter_of(MATRIX, How::Whole, copy), 0);
        }
        ram.forget(0);
        let pieces = vec![(Address(2 << 32), PAGE)];
        let last = questions.try_iter().last();
        assert_eq!(last, Some(Question::Copies { round: 3, pieces }));
        let in_ram = Some(vec![vec![(0, 100)], Vec::new()]);
        ram.answered(Answer::Copies { round: 2, in_ram }, 0);
        assert_eq!(ram.models[1].copies[0].in_ram, None);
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
        let pieces = [(3, bytes), (1, size), (2, size)];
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
                vec![(8, 16), (32, 40)],
                vec![(0, 100), (200, 300)],
                vec![(50, 250)],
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

        // The engine throws the model away, and the copies with it.
        ram.forget(0);
        let told = ram.due(0).unwrap();
        assert_eq!((pages(&told), told.1), (vec![(0, 1)], vec![]));
    }

    /// Of 200 pages only the one with this number is in RAM.
    fn only(page: u32) -> Answer {
        let mut seen = [Seen::default(); 64];
        let bit = 1 << (page % 64);
        seen[usize::try_from(page / 64).unwrap()] = Seen {
            ram: bit,
            present: bit,
            ready: bit,
            first: bit,
        };
        Answer::Pages(vec![((0, 0), seen)])
    }

    /// The pages that are listed, and the bytes that are only counted.
    fn listed(ram: &mut Ram) -> (Vec<(u64, u64)>, u64) {
        let told = ram.due(0).unwrap();
        (pages(&told), told.2.iter().map(|table| table.bytes).sum())
    }

    #[test]
    fn how_a_tensor_is_read_is_known_until_the_model_is_forgotten() {
        let (mut ram, questions) = ram();
        ram.ask_all(true, 0);
        questions.recv().unwrap();
        ram.answered(only(80), 0);
        ram.settled(0);
        assert_eq!(listed(&mut ram), (vec![], PAGE), "it can be a table");
        ram.named(0, iter_of(MATRIX, How::Whole, None), 0);
        assert_eq!(listed(&mut ram), (vec![(80, 81)], 0));
        ram.forget(0);
        assert_eq!(listed(&mut ram), (vec![(80, 81)], 0), "after the next load");
        ram.forget_lists(0);
        assert_eq!(listed(&mut ram), (vec![], PAGE));
    }

    #[test]
    fn no_list_has_to_say_that_experts_are_no_table() {
        let mut table = model().table().clone();
        table.entries[1].name = "blk.0.ffn_up_exps.weight".to_owned();
        table.entries[1].shape = vec![64, 240, 4];
        let (ask, questions) = channel();
        let mut ram = Ram::new(PageSize::new(PAGE).unwrap(), ask);
        ram.add(&Model::new(table).unwrap());
        ram.ask_all(true, 0);
        questions.recv().unwrap();
        ram.answered(only(80), 0);
        ram.settled(0);
        assert_eq!(listed(&mut ram), (vec![(80, 81)], 0));
    }

    #[test]
    fn copies_from_a_search_are_replaced_by_the_compute_graph() {
        let (mut ram, questions) = known(0);
        let at = |no: u64| (Address(no << 32), PAGE);
        let round = |no| match questions.try_iter().last() {
            Some(Question::Copies { round, pieces }) => {
                assert_eq!(round, no);
                pieces
            }
            other => panic!("expected a query about copies, got {other:?}"),
        };
        let answer = |ram: &mut Ram, round, in_ram: &[Bytes]| {
            let in_ram = Some(in_ram.iter().map(|bytes| vec![*bytes]).collect());
            ram.answered(Answer::Copies { round, in_ram }, 0);
        };
        let copies = |ram: &mut Ram| {
            let copies = ram.due(0).unwrap().1.into_iter();
            copies
                .map(|c| (c.tensor, c.start, c.end))
                .collect::<Vec<_>>()
        };

        ram.seen(0, [(MATRIX, at(1)), (SCORES, at(2))].into_iter(), 0);
        assert_eq!(round(1), [at(1), at(2)]);
        assert_eq!(ram.due(0), None, "the copies are not counted yet");
        answer(&mut ram, 1, &[(100, 200), (300, 500)]);
        // These may be embedding tables, so only the total is reported and not which pages are resident.
        assert_eq!(copies(&mut ram), [(MATRIX, 0, 100), (SCORES, 0, 200)]);

        // The graph confirms the address, so no new query is needed.
        ram.named(0, iter_of(MATRIX, How::Whole, Some(at(1))), 0);
        assert_eq!(copies(&mut ram), [(MATRIX, 100, 200), (SCORES, 0, 200)]);
        // Another graph reads the tensor from a second address. Both copies count.
        ram.named(0, iter_of(MATRIX, How::Whole, Some(at(3))), 0);
        assert_eq!(round(2), [at(1), at(2), at(3)]);
        // Before the result arrives, a graph reads this tensor from the file instead.
        ram.named(0, iter_of(SCORES, How::Whole, None), 0);
        assert_eq!(round(3), [at(1), at(3)]);
        answer(&mut ram, 2, &[(0, 1), (0, 2), (0, 3)]);
        assert_eq!(ram.due(0), None, "outdated result with three copies");
        answer(&mut ram, 3, &[(100, 200), (150, 250)]);
        assert_eq!(copies(&mut ram), [(MATRIX, 150, 200)]);

        // A copy that the graph reads elsewhere replaces the one from the search.
        ram.forget(0);
        ram.seen(0, [(SCORES, at(4))].into_iter(), 0);
        ram.named(0, iter_of(SCORES, How::Whole, Some(at(5))), 0);
        assert_eq!(round(5), [at(5)]);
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
    fn a_model_that_comes_during_a_question_waits_for_the_next_one() {
        let (mut ram, questions) = ram();
        ram.ask_all(true, 0);
        questions.recv().unwrap();
        ram.add(&model());
        ram.ask_all(true, 1);
        assert!(questions.try_recv().is_err(), "one question at a time");

        // A page of the second model comes meanwhile. That is not all that is known about it.
        let page = |bit: u32| InFile {
            words: vec![Word {
                at: 0,
                read: 1 << bit,
                gone: 0,
                first: 1 << bit,
            }],
            ..InFile::default()
        };
        ram.moved(&Taken {
            files: vec![page(8), page(9)],
            ended_ns: 2,
            ..Taken::default()
        });
        ram.answered(first(0xff, 0xff), 3);
        ram.settled(3);
        // The page that came last, and seven more that lie wholly in the table.
        assert_eq!(ram.due(0).unwrap().2[0].bytes, 8 * PAGE);
        assert_eq!(ram.due(1), None);

        // The next question is about both.
        let Ok(Question::Pages { blocks, settle, .. }) = questions.try_recv() else {
            panic!("somebody has to ask about the second model");
        };
        assert_eq!((blocks, settle), (vec![(0, 0), (1, 0)], true));
        let block = |file: usize, pages: u64| match first(pages, pages) {
            Answer::Pages(blocks) => ((file, 0), blocks[0].1),
            _ => unreachable!(),
        };
        let both = vec![block(0, 0x1ff), block(1, 0x20f)];
        ram.answered(Answer::Pages(both), 4);
        assert_eq!(ram.due(1), None, "events that are older can still come");
        ram.settled(4);
        assert_eq!(ram.due(1).unwrap().2[0].bytes, 4 * PAGE);
        assert_eq!(ram.due(0), None, "nothing is new");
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
        // Everything was known, and something is new.
        let (mut ram, questions) = known(0);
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
