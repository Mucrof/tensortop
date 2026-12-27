//! Decides when to query which pages are in RAM, and what to report.
//!
//! All pages are queried at the start and whenever a model is added. After that, page events keep
//! the state up to date. The query is repeated once a minute, and whenever events were lost.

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

/// Events and query results can disagree for a moment. If they still do after this time, an event
/// was lost.
const PATIENCE_NS: u64 = 1_000_000_000;
/// Delay before the pages for which they disagree are queried again.
const PAUSE: Duration = Duration::from_millis(50);
/// Interval between two routine queries of all pages.
const CHECK_NS: u64 = 60_000_000_000;

struct Tensor {
    /// Size in the model file.
    size_bytes: u64,
    /// The engine reads the tensor by row, according to the model file or a compute graph. Which
    /// rows were read would reveal the text.
    by_row: bool,
    has_experts: bool,
    /// The tensor was in a compute graph at some point.
    named: bool,
}

impl Tensor {
    /// Returns whether the tensor's pages in RAM may be listed. For an embedding table, they would
    /// show which rows were read. A tensor that no compute graph has named yet could be one, unless
    /// it contains experts.
    fn is_listed(&self) -> bool {
        (self.named || self.has_experts) && !self.by_row
    }
}

/// A copy of a tensor in the engine's anonymous memory.
struct Copy {
    tensor: TensorNo,
    at: Address,
    bytes: u64,
    /// Found by a memory search. No compute graph has named it yet.
    only_seen: bool,
    /// The parts that are in RAM. `None` until they have been queried.
    in_ram: Option<Vec<Bytes>>,
}

struct Of {
    tensors: Vec<Tensor>,
    copies: Vec<Copy>,
    /// There are changes that haven't been reported yet.
    due: bool,
    /// The last reported interval had no page events for this model, and no pass of it ran.
    quiet: bool,
}

/// Everything of a model that is in RAM: file pages, copies, and total sizes for tensors whose
/// pages aren't listed.
pub type Told = (Vec<PageRun>, Vec<Copied>, Vec<TableBytes>);

/// What is known about the traced models, in the order in which they were added.
pub struct Ram {
    cache: Cache,
    models: Vec<Of>,
    /// Number of models whose pages are all known, counting from the first one. A model that is
    /// added during a query isn't part of that query.
    known: usize,
    /// `None` during shutdown, or if queries don't work on this system.
    ask: Option<Sender<Question>>,
    /// A page query is running.
    asking: bool,
    /// Number of models in the last page query.
    asked: usize,
    /// Start of the last page query.
    asked_ns: u64,
    /// End of the last interval that was handled.
    ended_ns: u64,
    /// Result of the page query, until all older events have been handled.
    answer: Option<Vec<Block>>,
    /// When the query results and the events were first found to disagree.
    open_ns: Option<u64>,
    /// Events were lost during the query, so it has to be repeated.
    again: bool,
    /// When the last query of all pages was completed.
    known_ns: Option<u64>,
    missed: u64,
    /// Number of the last query about copies.
    round: u32,
    /// Start of that query. `None` if it has finished.
    looking_ns: Option<u64>,
    /// Earliest time of the next query about copies. These queries take CPU time away from the
    /// engine, so there is a pause between them.
    look_after_ns: u64,
    /// How much of the engine was swapped out at the last query about copies. `None` if that query
    /// failed.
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

    /// Adds a model. Nothing is reported for it until the next query of all pages has finished.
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

    /// Number of traced models.
    pub fn models(&self) -> usize {
        self.models.len()
    }

    fn send(&self, question: Question) {
        if let Some(ask) = &self.ask {
            // Sending only fails during shutdown, when the receiver is gone.
            let _ = ask.send(question);
        }
    }

    pub fn stop_asking(&mut self) {
        self.ask = None;
    }

    /// Queries all pages. `settle` is set if an event may just have been missed, see
    /// `Question::Pages`.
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

    /// Handles a query result. Returns the reason if queries don't work on this system.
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

    /// Compares the result of the page query with the events. All intervals that began before the
    /// result must have been handled. Returns the number of pages whose state was wrong.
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

    /// Takes the total number of lost events, and returns how many of them are new.
    pub fn lost(&mut self, missed: u64) -> u64 {
        let lost = missed.saturating_sub(self.missed);
        self.missed += lost;
        lost
    }

    /// Called once a second. Like [`Ram::lost`], but also starts the queries that are due.
    pub fn second(&mut self, missed: u64, swap_bytes: u64, now_ns: u64) -> u64 {
        let lost = self.lost(missed);
        let is_old = |known| now_ns.saturating_sub(known) >= CHECK_NS;
        if lost > 0 {
            self.ask_all(true, now_ns);
        } else if self.known_ns.is_some_and(is_old) {
            self.ask_all(false, now_ns);
        }
        // Copies can only leave RAM through swap, so query them again only if the swap usage has
        // changed.
        let may_look = self.looking_ns.is_none() && now_ns >= self.look_after_ns;
        if self.swap_bytes != Some(swap_bytes) && may_look {
            self.swap_bytes = Some(swap_bytes);
            self.look(now_ns);
        }
        lost
    }

    /// Queries which parts of the copies are in RAM.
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

    /// Handles the tensors that a compute graph reads. If the engine reads a copy, its address and
    /// size are included.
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
                // Its pages would reveal the text. Hide them right away, because the next report
                // may have to wait for a query about copies.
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

    /// Adds copies that a memory search has found. No compute graph has named these tensors since
    /// the model was loaded.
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

    /// Restarts a running query after copies were removed, because its result would still include
    /// them.
    fn look_anew(&mut self) {
        if let Some(since_ns) = self.looking_ns {
            self.look(since_ns);
        }
    }

    /// Drops the copies of a model that was unloaded. The pages of its files can stay in the page
    /// cache.
    pub fn forget(&mut self, model: usize) {
        if let Some(of) = self.models.get_mut(model) {
            of.copies.clear();
            (of.due, of.quiet) = (true, false);
        }
        self.look_anew();
    }

    /// Forgets which tensors of a model were in compute graphs, because the session has forgotten
    /// the model as well.
    pub fn forget_lists(&mut self, model: usize) {
        if let Some(of) = self.models.get_mut(model) {
            of.tensors
                .iter_mut()
                .for_each(|tensor| tensor.named = false);
            of.due = true;
        }
    }

    /// Applies the events of an interval. Returns the changes of each model.
    pub fn moved(&mut self, taken: &Taken) -> Vec<Moved> {
        // An interval begins when the previous one ends.
        let is_new = self.ended_ns >= self.asked_ns;
        self.ended_ns = taken.ended_ns;
        self.cache.apply(taken, is_new)
    }

    /// Marks the changed models for a complete report. Used if the interval itself isn't reported.
    pub fn tell_all(&mut self, moved: &[Moved]) {
        for (of, moved) in self.models.iter_mut().zip(moved) {
            of.due |= !moved.is_nothing();
        }
    }

    /// Returns whether an interval should be reported. While the engine is idle, an empty interval
    /// ends every second, and only the first one is reported. `own` is set if a pass of this model
    /// ran in the interval.
    pub fn is_news(&mut self, model: usize, moved: &Moved, own: bool) -> bool {
        let quiet = !own && moved.is_nothing();
        let was_quiet = self
            .models
            .get_mut(model)
            .map(|of| mem::replace(&mut of.quiet, quiet));
        !(quiet && was_quiet == Some(true))
    }

    /// Returns everything of a model that is in RAM. Returns `None` if nothing has changed since
    /// the last report, or if a query is still missing. Intervals after this report list the same
    /// tensors as the report.
    pub fn due(&mut self, model: usize) -> Option<Told> {
        let known = self.models.get_mut(..self.known)?;
        let of = known.get_mut(model).filter(|of| of.due)?;
        // If a tensor has two copies, only bytes that are in RAM in both of them count.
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
                // The ranges that weren't swapped out would show which rows were read. Only report
                // the total, as a range that starts at 0.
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

/// Returns the intersection of two lists of byte ranges. Both must be in ascending order.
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
#[allow(clippy::unwrap_used, reason = "panicking is fine in tests")]
mod tests {
    use std::sync::mpsc::{Receiver, TryRecvError, channel};

    use tt_probe::{InFile, Word};

    use super::*;
    use crate::cache::{
        Seen,
        tests::{MATRIX, PAGE, SCORES, TABLE, model},
    };

    const SECOND: u64 = 1_000_000_000;

    /// Has one model of 200 pages.
    fn ram() -> (Ram, Receiver<Question>) {
        let (ask, questions) = channel();
        let mut ram = Ram::new(PageSize::new(PAGE).unwrap(), ask);
        ram.add(&model());
        (ram, questions)
    }

    /// Query result for the only block: which of the first 64 pages are in the page cache, and
    /// which of those have been read.
    fn first_pages(present: u64, ready: u64) -> Answer {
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

    /// The state after the first query, with the first eight pages in RAM.
    fn after_first_query(now_ns: u64) -> (Ram, Receiver<Question>) {
        let (mut ram, questions) = ram();
        ram.ask_all(true, 0);
        questions.recv().unwrap();
        ram.answered(first_pages(0xff, 0xff), now_ns);
        assert_eq!(ram.due(0), None, "older events may still be missing");
        assert_eq!(ram.settled(now_ns), 0);
        (ram, questions)
    }

    fn pages(told: &Told) -> Vec<(u64, u64)> {
        let pages = told.0.iter().map(|run| (run.pages.start, run.pages.end));
        pages.collect()
    }

    /// The result has one entry for each copy that existed when the query was sent, so it can't be
    /// used once copies have been removed.
    #[test]
    fn outdated_copies_result_is_ignored_after_an_unload() {
        let (mut ram, questions) = after_first_query(0);
        ram.add(&model());
        for (no, at) in [(0, 1 << 32), (1, 2 << 32)] {
            let copy = Some((Address(at), PAGE));
            ram.named(no, one_tensor(MATRIX, How::Whole, copy), 0);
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
    fn ram_is_reported_once_pages_and_copies_are_known() {
        let (mut ram, questions) = after_first_query(0);
        // No tensor has been in a compute graph yet, so only page 0 is listed, which the first
        // tensor shares with the header.
        let told = ram.due(0).unwrap();
        assert_eq!(pages(&told), [(0, 1)]);
        assert_eq!((told.1.len(), told.2[0].bytes), (0, 7 * PAGE));
        assert_eq!(ram.due(0), None, "no changes");

        // A graph reads a tensor from the file. Seeing the same graph again changes nothing.
        let matrix = || one_tensor(MATRIX, How::Whole, None);
        ram.named(0, matrix(), 0);
        assert!(ram.due(0).is_some());
        ram.named(0, matrix(), 0);
        assert_eq!(ram.due(0), None);

        // Two copies of the output matrix and one of the embedding table. Their sizes are limited
        // to those in the file.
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
        assert_eq!(ram.due(0), None, "the copies haven't been queried yet");
        let answer = |round| Answer::Copies {
            round,
            in_ram: Some(vec![
                vec![(8, 16), (32, 40)],
                vec![(0, 100), (200, 300)],
                vec![(50, 250)],
            ]),
        };
        ram.answered(answer(0), 0);
        assert_eq!(ram.due(0), None, "result of an older query");
        ram.answered(answer(1), 0);
        let told = ram.due(0).unwrap();
        let copied = told.1.iter().map(|c| (c.tensor, c.start, c.end));
        // For the embedding table, only the total is reported.
        let expected = [(TABLE, 0, 16), (SCORES, 50, 100), (SCORES, 200, 250)];
        assert_eq!(copied.collect::<Vec<_>>(), expected);

        // The engine unloads the model, which frees the copies.
        ram.forget(0);
        let told = ram.due(0).unwrap();
        assert_eq!((pages(&told), told.1), (vec![(0, 1)], vec![]));
    }

    /// Query result with only this page in RAM.
    fn only_page(page: u32) -> Answer {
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

    /// The listed pages, and the number of bytes for tensors that aren't listed.
    fn listed(ram: &mut Ram) -> (Vec<(u64, u64)>, u64) {
        let told = ram.due(0).unwrap();
        (pages(&told), told.2.iter().map(|table| table.bytes).sum())
    }

    #[test]
    fn tensor_usage_is_kept_until_the_model_is_forgotten() {
        let (mut ram, questions) = ram();
        ram.ask_all(true, 0);
        questions.recv().unwrap();
        ram.answered(only_page(80), 0);
        ram.settled(0);
        assert_eq!(listed(&mut ram), (vec![], PAGE), "may be read by row");
        ram.named(0, one_tensor(MATRIX, How::Whole, None), 0);
        assert_eq!(listed(&mut ram), (vec![(80, 81)], 0));
        ram.forget(0);
        assert_eq!(listed(&mut ram), (vec![(80, 81)], 0), "after an unload");
        ram.forget_lists(0);
        assert_eq!(listed(&mut ram), (vec![], PAGE));
    }

    #[test]
    fn expert_tensors_are_listed_before_any_graph() {
        let mut table = model().table().clone();
        table.entries[1].name = "blk.0.ffn_up_exps.weight".to_owned();
        table.entries[1].shape = vec![64, 240, 4];
        let (ask, questions) = channel();
        let mut ram = Ram::new(PageSize::new(PAGE).unwrap(), ask);
        ram.add(&Model::new(table).unwrap());
        ram.ask_all(true, 0);
        questions.recv().unwrap();
        ram.answered(only_page(80), 0);
        ram.settled(0);
        assert_eq!(listed(&mut ram), (vec![(80, 81)], 0));
    }

    #[test]
    fn copies_from_a_search_are_replaced_by_the_compute_graph() {
        let (mut ram, questions) = after_first_query(0);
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
        assert_eq!(ram.due(0), None, "the copies haven't been queried yet");
        answer(&mut ram, 1, &[(100, 200), (300, 500)]);
        // These may be embedding tables, so only the total is reported.
        assert_eq!(copies(&mut ram), [(MATRIX, 0, 100), (SCORES, 0, 200)]);

        // The graph confirms the address, so no new query is needed.
        ram.named(0, one_tensor(MATRIX, How::Whole, Some(at(1))), 0);
        assert_eq!(copies(&mut ram), [(MATRIX, 100, 200), (SCORES, 0, 200)]);
        // Another graph reads the tensor from a second address. Both copies count.
        ram.named(0, one_tensor(MATRIX, How::Whole, Some(at(3))), 0);
        assert_eq!(round(2), [at(1), at(2), at(3)]);
        // Before the result arrives, a graph reads this tensor from the file instead.
        ram.named(0, one_tensor(SCORES, How::Whole, None), 0);
        assert_eq!(round(3), [at(1), at(3)]);
        answer(&mut ram, 2, &[(0, 1), (0, 2), (0, 3)]);
        assert_eq!(ram.due(0), None, "outdated result with three copies");
        answer(&mut ram, 3, &[(100, 200), (150, 250)]);
        assert_eq!(copies(&mut ram), [(MATRIX, 150, 200)]);

        // A copy that the graph reads elsewhere replaces the one from the search.
        ram.forget(0);
        ram.seen(0, [(SCORES, at(4))].into_iter(), 0);
        ram.named(0, one_tensor(SCORES, How::Whole, Some(at(5))), 0);
        assert_eq!(round(5), [at(5)]);
    }

    fn one_tensor(
        no: TensorNo,
        how: How,
        copy: Option<(Address, u64)>,
    ) -> impl Iterator<Item = (TensorNo, How, Option<(Address, u64)>)> {
        [(no, how, copy)].into_iter()
    }

    /// During the interval in which the query starts, a page is read and evicted again, but the
    /// eviction event is lost.
    #[test]
    fn event_older_than_the_query_does_not_override_its_result() {
        let (mut ram, questions) = after_first_query(SECOND);
        ram.due(0);
        assert_eq!(ram.second(1, 0, 2 * SECOND), 1);
        questions.recv().unwrap();
        ram.answered(first_pages(0xff, 0xff), 3 * SECOND);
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
        // The events and the result disagree, so the page is queried again until the result is
        // accepted.
        assert_eq!(ram.settled(3 * SECOND), 0);
        assert_eq!(questions.try_recv(), Ok(about_pages(PAUSE, false)));
        ram.answered(first_pages(0xff, 0xff), 5 * SECOND);
        assert_eq!(ram.settled(5 * SECOND), 1);
        ram.models[0].due = true;
        assert_eq!(ram.due(0).unwrap().2[0].bytes, 7 * PAGE);
    }

    #[test]
    fn page_that_is_still_being_read_is_queried_again() {
        let (mut ram, questions) = ram();
        ram.ask_all(true, 0);
        assert_eq!(questions.try_recv(), Ok(about_pages(Duration::ZERO, true)));
        // Its data doesn't arrive for a whole second.
        for now_ns in [0, SECOND / 2] {
            ram.answered(first_pages(1, 0), now_ns);
            ram.settled(now_ns);
            assert_eq!(questions.try_recv(), Ok(about_pages(PAUSE, false)));
            assert_eq!(ram.due(0), None);
        }
        ram.answered(first_pages(1, 0), SECOND);
        ram.settled(SECOND);
        assert!(questions.try_recv().is_err());
        assert_eq!(pages(&ram.due(0).unwrap()), [(0, 1)]);
    }

    #[test]
    fn all_pages_are_queried_every_minute_and_after_lost_events() {
        let (mut ram, questions) = after_first_query(SECOND);
        assert_eq!(ram.second(0, 0, 60 * SECOND), 0);
        assert!(questions.try_recv().is_err());
        assert_eq!(ram.second(0, 0, 61 * SECOND), 0);
        assert_eq!(questions.try_recv(), Ok(about_pages(Duration::ZERO, false)));

        // Two events are lost during that query, so it is repeated.
        assert_eq!(ram.second(2, 0, 62 * SECOND), 2);
        assert_eq!(ram.second(2, 0, 63 * SECOND), 0);
        assert!(questions.try_recv().is_err());
        ram.answered(first_pages(0xff, 0xff), 63 * SECOND);
        ram.settled(63 * SECOND);
        assert_eq!(questions.try_recv(), Ok(about_pages(Duration::ZERO, true)));

        // A page was evicted, and its event was among the lost ones.
        for now in [64, 65] {
            ram.answered(first_pages(0xfe, 0xfe), now * SECOND);
            assert_eq!(ram.settled(now * SECOND), now - 64);
        }
        assert_eq!(pages(&ram.due(0).unwrap()), []);
    }

    #[test]
    fn model_added_during_a_query_waits_for_the_next_one() {
        let (mut ram, questions) = ram();
        ram.ask_all(true, 0);
        questions.recv().unwrap();
        ram.add(&model());
        ram.ask_all(true, 1);
        assert!(questions.try_recv().is_err(), "only one query at a time");

        // A page of the second model is read in the meantime. That isn't enough to report the
        // model.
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
        ram.answered(first_pages(0xff, 0xff), 3);
        ram.settled(3);
        // The page that was just read, and seven others that are entirely inside the embedding
        // table.
        assert_eq!(ram.due(0).unwrap().2[0].bytes, 8 * PAGE);
        assert_eq!(ram.due(1), None);

        // The next query covers both models.
        let Ok(Question::Pages { blocks, settle, .. }) = questions.try_recv() else {
            panic!("expected a query about both models");
        };
        assert_eq!((blocks, settle), (vec![(0, 0), (1, 0)], true));
        let block = |file: usize, pages: u64| match first_pages(pages, pages) {
            Answer::Pages(blocks) => ((file, 0), blocks[0].1),
            _ => unreachable!(),
        };
        let both = vec![block(0, 0x1ff), block(1, 0x20f)];
        ram.answered(Answer::Pages(both), 4);
        assert_eq!(ram.due(1), None, "older events may still be missing");
        ram.settled(4);
        assert_eq!(ram.due(1).unwrap().2[0].bytes, 4 * PAGE);
        assert_eq!(ram.due(0), None, "no changes");
    }

    #[test]
    fn copies_are_queried_again_when_swap_usage_changes() {
        let (mut ram, questions) = after_first_query(0);
        ram.second(0, 1, SECOND);
        assert!(questions.try_recv().is_err(), "there are no copies");
        let copy = Some((Address(PAGE), PAGE));
        ram.named(0, one_tensor(SCORES, How::Whole, copy), SECOND);
        // The first query takes a second, so the next one has to wait for ten.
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
        assert!(questions.try_recv().is_err(), "swap usage hasn't changed");
    }

    fn is_copies(question: Result<Question, TryRecvError>) -> bool {
        matches!(question, Ok(Question::Copies { .. }))
    }

    #[test]
    fn failed_copies_query_is_retried() {
        let (mut ram, questions) = after_first_query(0);
        let copy = Some((Address(PAGE), PAGE));
        ram.named(0, one_tensor(SCORES, How::Whole, copy), 0);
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
    fn queries_stop_if_the_kernel_does_not_support_them() {
        // All pages are known, and there are unreported changes.
        let (mut ram, questions) = after_first_query(0);
        ram.ask_all(true, 0);
        questions.recv().unwrap();
        let why = Reason::KernelLacks("table".to_owned());
        assert_eq!(ram.answered(Answer::Unknown(why.clone()), 0), Some(why));
        assert_eq!(ram.second(1, 1, 100 * SECOND), 1);
        assert!(questions.try_recv().is_err());
        assert_eq!(ram.due(0), None);
    }

    #[test]
    fn empty_interval_is_reported_once() {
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
    fn in_both_returns_the_intersection() {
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
