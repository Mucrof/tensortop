//! Joins what the programs in the kernel send: which list a call computes, which experts it uses,
//! and when it ends.
//!
//! The engine can write a new list over the old one while that one is still being read. Before it
//! does so, it resets the scheduler. It has to: ggml ends the engine when a second list is prepared
//! without a reset. So a list stays as it is from the call that computes it until the next reset of
//! its scheduler, and the first call after a reset has a new one.
//! ENGINE(llama.cpp b13710): src/llama-context.cpp process_ubatch, ggml/src/ggml-backend.cpp
//! ggml_backend_sched_alloc_graph
//!
//! Every record says how many were lost before it. A lost one can be the end of any call or the
//! reset of any scheduler, so nothing from before a gap is joined to what comes after it.
//!
//! What the kernel reads and drops comes period by period. A period belongs to all calls that began
//! in it or that still ran when it began, and it is told after the beginnings of all of them. When
//! some of its calls are not known, that is told with it, because what they have read belongs to
//! none of the others.

use std::{
    collections::{HashMap, hash_map::Entry},
    ops::RangeInclusive,
    sync::Arc,
};

use tt_probe::{Event, Numbers, Taken, What};
use tt_session::{ChosenExperts, Reason};

use crate::{
    ask::Answer,
    list::{List, News, Product},
    memory::Address,
    record::Weight,
    rows::Unseen,
};

/// The programs in the kernel follow so many tokens of one pass.
const MOST_TOKENS: u32 = 16_384;
/// A record holds the experts of so many tokens.
const TOKENS_IN_RECORD: u32 = 128;
/// For so many calls it is remembered in which periods they ran. That is far more than one period
/// has, unless nobody takes the periods.
const MOST_SPANS: usize = 4096;

/// The engine, as far as it is asked while it computes.
pub trait Lists {
    /// Reads the list at this address. None when it cannot be read, or when the engine may have
    /// begun a new one meanwhile. `resets` is the number of all resets when the call began.
    fn read(&mut self, at: Address, resets: u32) -> (Option<List>, News);
}

/// What the thread that owns the rest is told, in this order.
#[derive(Debug, PartialEq)]
pub enum Message {
    /// Compute calls return to this address, and their ends are not seen yet.
    ReturnsTo(Address),
    /// The list of a call that began at this time has brought it.
    News {
        news: News,
        at_ns: u64,
    },
    Began {
        call: u64,
        at_ns: u64,
        scheduler: Address,
        list: Arc<List>,
    },
    /// `experts` has one entry for each product of the list. `words` are the numbers of the words
    /// that went in, when somebody has asked for the text and all of them are here.
    Ended {
        call: u64,
        took_ns: u64,
        experts: Vec<ChosenExperts>,
        words: Option<Vec<u32>>,
    },
    /// So many calls, or records about calls, are not known.
    Lost {
        count: u32,
        at_ns: u64,
    },
    /// A period of the page cache is over, and these calls ran in it. `others` says that some ran
    /// that are not known. `elsewhere_bytes` is what the engine has read that is not from the model.
    Period {
        taken: Taken,
        calls: Vec<u64>,
        others: bool,
        elsewhere_bytes: u64,
    },
    Answer(Answer),
    /// Result of a memory search: the tensors that were found, grouped by buffer.
    Found(Vec<Vec<Weight>>),
    /// All periods have been told that had begun before the last answer about pages.
    Settled,
}

/// The periods of the page cache in which a call ran.
struct Span {
    call: u64,
    thread: u32,
    scheduler: Address,
    returns_to: u64,
    /// The stack pointer when the function was entered.
    stack: u64,
    /// Its list could not be read.
    unknown: bool,
    first: u64,
    /// None while it runs.
    last: Option<u64>,
}

/// A call that runs.
struct Running {
    call: u64,
    scheduler: Address,
    began_ns: u64,
    returns_to: u64,
    list: Arc<List>,
    seen: Vec<Seen>,
    words: Words,
}

pub struct Calls<'a, L, T> {
    lists: L,
    tell: T,
    /// The running call of each thread.
    running: HashMap<u32, Running>,
    /// What each scheduler computes until it is reset: the address of the list, and the list.
    current: HashMap<Address, (Address, Arc<List>)>,
    unseen: &'a Unseen,
    /// Where calls return to, and whether an end was ever seen there.
    returns: HashMap<u64, bool>,
    /// How many records were lost before the last one that came.
    pub lost: u32,
    /// The calls that a period to come can still belong to.
    spans: Vec<Span>,
    /// The latest period that is known to have begun.
    period: u64,
    /// The periods in which calls can have run that nobody has seen. The last one is not known yet
    /// when it has the highest number.
    unseen_in: Option<RangeInclusive<u64>>,
}

impl<'a, L: Lists, T: FnMut(Message)> Calls<'a, L, T> {
    pub fn new(lists: L, unseen: &'a Unseen, tell: T) -> Calls<'a, L, T> {
        let (running, current) = (HashMap::new(), HashMap::new());
        Calls {
            lists,
            tell,
            running,
            current,
            unseen,
            returns: HashMap::new(),
            lost: 0,
            spans: Vec::new(),
            period: 0,
            unseen_in: None,
        }
    }

    pub fn take(&mut self, event: &Event<'_>) {
        self.gap(event.lost, event.at_ns);
        match event.what {
            What::Begin {
                scheduler,
                list,
                returns_to,
                resets,
                period,
                switched,
            } => {
                if let Entry::Vacant(new) = self.returns.entry(returns_to) {
                    new.insert(false);
                    (self.tell)(Message::ReturnsTo(Address(returns_to)));
                }
                let scheduler = Address(scheduler);
                self.left(event, scheduler);
                let before = period.saturating_sub(u64::from(switched));
                self.are_over(event.thread, scheduler, before);
                self.runs(period);
                if self.spans.len() >= MOST_SPANS {
                    self.drop_spans();
                }
                let is_known = self.begin(event, scheduler, Address(list), returns_to, resets);
                self.spans.push(Span {
                    call: event.call,
                    thread: event.thread,
                    scheduler,
                    returns_to,
                    stack: event.stack,
                    unknown: !is_known,
                    first: period,
                    last: None,
                });
            }
            What::Back {
                address,
                status,
                period,
            } => self.end(event, address, status, period),
            What::Reset { scheduler } => {
                let scheduler = Address(scheduler);
                self.current.remove(&scheduler);
                // A call that still seems to run is over, or makes its list itself. Neither way is it
                // known what it computes.
                self.left(event, scheduler);
                self.are_over(event.thread, scheduler, self.period);
            }
            What::LookUp(numbers) => self.look_up(event.thread, &numbers),
        }
    }

    /// Forgets what cannot be joined across a gap. `lost` counts all records that were lost so far.
    fn gap(&mut self, lost: u32, at_ns: u64) {
        if lost == self.lost {
            return;
        }
        (self.tell)(Message::Lost {
            count: lost.wrapping_sub(self.lost),
            at_ns,
        });
        self.lost = lost;
        self.running.clear();
        self.current.clear();
        // A call that ran before may run on. It counts as running until the next one begins.
        self.unseen(self.period, u64::MAX);
    }

    /// Calls that nobody has seen can have run in these periods.
    fn unseen(&mut self, first: u64, last: u64) {
        let before = self.unseen_in.take().unwrap_or(first..=last);
        self.unseen_in = Some(first.min(*before.start())..=last.max(*before.end()));
    }

    /// This period runs now.
    fn runs(&mut self, period: u64) {
        self.period = self.period.max(period);
        // The first record after a gap says where the gap has ended.
        if let Some(unseen) = &mut self.unseen_in
            && *unseen.end() == u64::MAX
        {
            *unseen = *unseen.start()..=self.period;
        }
    }

    /// The calls before this event that have no end, on the same thread or with the same scheduler,
    /// which computes one after the other. An error that is thrown out of a call jumps over its end.
    /// But as long as no end was seen at all, the probe for it may have come too late, and then the
    /// end of a healthy call is missing.
    fn left(&mut self, event: &Event<'_>, scheduler: Address) {
        let before =
            |thread: &u32, run: &mut Running| *thread == event.thread || run.scheduler == scheduler;
        let may_be_healthy = |run: &Running| self.returns.get(&run.returns_to) != Some(&true);
        let left = self.running.extract_if(before);
        let count = left.filter(|(_, run)| may_be_healthy(run)).count();
        if count > 0 {
            (self.tell)(Message::Lost {
                count: u32::try_from(count).unwrap_or(u32::MAX),
                at_ns: event.at_ns,
            });
        }
    }

    /// The calls on this thread, and those with this scheduler, have not run any more after this
    /// period.
    fn are_over(&mut self, thread: u32, scheduler: Address, period: u64) {
        for span in &mut self.spans {
            if span.last.is_none() && (span.thread == thread || span.scheduler == scheduler) {
                span.last = Some(period);
            }
        }
    }

    /// Makes room when nobody has taken a period for a long time.
    fn drop_spans(&mut self) {
        let first = self.spans.iter().map(|span| span.first).min();
        let last = self.spans.iter().filter_map(|span| span.last).max();
        self.spans.retain(|span| span.last.is_none());
        if let (Some(first), Some(last)) = (first, last) {
            self.unseen(first, last);
        }
    }

    /// Takes a period that is over. All records of the calls that began or ended in it have to be
    /// here.
    pub fn over(&mut self, taken: Taken, elsewhere_bytes: u64) {
        let now = taken.period;
        let ran = |span: &&Span| span.first <= now && span.last.is_none_or(|last| last >= now);
        let mut others = self
            .unseen_in
            .as_ref()
            .is_some_and(|in_it| in_it.contains(&now));
        let mut calls = Vec::new();
        for span in self.spans.iter().filter(ran) {
            others |= span.unknown;
            calls.push(span.call);
        }
        let is_past = |last: u64| last <= now;
        self.spans.retain(|span| !span.last.is_some_and(is_past));
        self.unseen_in.take_if(|unseen| is_past(*unseen.end()));
        self.period = self.period.max(now + 1);
        (self.tell)(Message::Period {
            taken,
            calls,
            others,
            elsewhere_bytes,
        });
    }

    /// Passes on that all periods are here for which somebody waits.
    pub fn settled(&mut self) {
        (self.tell)(Message::Settled);
    }

    /// Whether its list could be read.
    fn begin(
        &mut self,
        event: &Event<'_>,
        scheduler: Address,
        at: Address,
        returns_to: u64,
        resets: u32,
    ) -> bool {
        let known = self
            .current
            .get(&scheduler)
            .filter(|(known, _)| *known == at);
        let known = known.map(|(_, list)| list.clone());
        let Some(list) = known.or_else(|| self.read(event.at_ns, scheduler, at, resets)) else {
            (self.tell)(Message::Lost {
                count: 1,
                at_ns: event.at_ns,
            });
            return false;
        };
        let (call, began_ns) = (event.call, event.at_ns);
        (self.tell)(Message::Began {
            call,
            at_ns: began_ns,
            scheduler,
            list: list.clone(),
        });
        let seen = list.products.iter().map(|_| Seen::default()).collect();
        let running = Running {
            call,
            scheduler,
            began_ns,
            returns_to,
            list,
            seen,
            words: Words::default(),
        };
        self.running.insert(event.thread, running);
        true
    }

    fn read(
        &mut self,
        at_ns: u64,
        scheduler: Address,
        at: Address,
        resets: u32,
    ) -> Option<Arc<List>> {
        let (list, news) = self.lists.read(at, resets);
        if !news.gone.is_empty() {
            self.current.clear();
        }
        if news != News::default() {
            (self.tell)(Message::News { news, at_ns });
        }
        let list = Arc::new(list?);
        self.current.insert(scheduler, (at, list.clone()));
        Some(list)
    }

    fn end(&mut self, event: &Event<'_>, address: u64, status: i32, period: u64) {
        // An ordinary instruction stands at the address that a call returns to, and other paths
        // through the code can reach it too. The return has taken the address from the stack, which
        // are eight bytes.
        self.returns.insert(address, true);
        self.runs(period);
        let is_it = |span: &&mut Span| {
            let runs = span.thread == event.thread && span.last.is_none();
            runs && span.returns_to == address && span.stack + 8 == event.stack
        };
        let Some(span) = self.spans.iter_mut().find(is_it) else {
            return;
        };
        span.last = Some(period);
        // A call that failed has not done all that its list says.
        // ENGINE(llama.cpp b13710): ggml/include/ggml.h GGML_STATUS_SUCCESS
        if let Some(run) = self.running.remove(&event.thread)
            && status == 0
        {
            let products = run.list.products.iter().zip(&run.seen);
            let unseen = self.unseen.why();
            let chosen = |(product, seen): (&Product, &Seen)| match &unseen {
                Some(why) => ChosenExperts {
                    seen: Vec::new(),
                    missing: Some(why.clone()),
                },
                None => seen.chosen(product),
            };
            let experts = products.map(chosen).collect();
            let took_ns = event.at_ns.saturating_sub(run.began_ns);
            (self.tell)(Message::Ended {
                call: run.call,
                took_ns,
                experts,
                words: run.words.all(&run.list),
            });
        }
    }

    /// The first compute thread looks up the rows, and that is the one that has called the compute
    /// function. So they belong to the call that runs on this thread.
    /// ENGINE(llama.cpp b13710): ggml/src/ggml-cpu/ggml-cpu.c ggml_graph_compute, workers[0]
    fn look_up(&mut self, thread: u32, numbers: &Numbers<'_>) {
        let Some(run) = self.running.get_mut(&thread) else {
            return;
        };
        // The function serves many purposes. They are told apart by the record of the numbers.
        let record = Address(numbers.record);
        let is_it = |product: &Product| product.numbers == record;
        if let Some(at) = run.list.products.iter().position(is_it) {
            run.seen[at].take(&run.list.products[at], numbers);
        } else if run.list.words == Some(record) {
            run.words.take(numbers);
        }
    }
}

/// The numbers of the words that go into a pass, as far as they have arrived.
#[derive(Default)]
struct Words {
    numbers: Vec<u32>,
    /// An engine can look the same words up in more than one table.
    look_up: Option<u32>,
}

impl Words {
    fn take(&mut self, numbers: &Numbers<'_>) {
        // The records of one look-up come in order, and no text is made when one is missing.
        let is_next = usize::try_from(numbers.first) == Ok(self.numbers.len());
        if is_next && *self.look_up.get_or_insert(numbers.look_up) == numbers.look_up {
            let words = numbers.of_tokens().flatten().map(i32::cast_unsigned);
            self.numbers.extend(words);
        }
    }

    fn all(self, list: &List) -> Option<Vec<u32>> {
        self.look_up?;
        let is_all = u32::try_from(self.numbers.len()).ok() == list.tokens;
        is_all.then_some(self.numbers)
    }
}

/// The experts of one product, as far as they have arrived.
#[derive(Default)]
struct Seen {
    /// One bit for each expert.
    bits: Vec<u64>,
    tokens: u32,
    /// An engine can look the same numbers up more than once.
    look_up: Option<u32>,
    /// Some numbers cannot be experts.
    wrong: bool,
}

impl Seen {
    fn take(&mut self, product: &Product, numbers: &Numbers<'_>) {
        if *self.look_up.get_or_insert(numbers.look_up) != numbers.look_up {
            return;
        }
        self.wrong |= (numbers.used, numbers.tokens) != (product.used, product.tokens);
        for token in numbers.of_tokens() {
            let mut own = [u32::MAX; Numbers::MOST_USED];
            for (i, number) in token.enumerate() {
                let number = u32::try_from(number).unwrap_or(u32::MAX);
                if number >= product.experts || own.contains(&number) {
                    self.wrong = true;
                    continue;
                }
                own[i] = number;
                let place = usize::try_from(number / 64).unwrap_or(0);
                if self.bits.len() <= place {
                    self.bits.resize(place + 1, 0);
                }
                self.bits[place] |= 1 << (number % 64);
            }
            self.tokens += 1;
        }
    }

    fn chosen(&self, product: &Product) -> ChosenExperts {
        let missing = if self.wrong {
            Some(Reason::UnknownLayout(
                "the numbers of the experts".to_owned(),
            ))
        } else if self.tokens >= product.tokens {
            None
        } else if self.tokens == MOST_TOKENS {
            Some(Reason::LongPass {
                followed: MOST_TOKENS,
            })
        } else {
            let records = (product.tokens - self.tokens).div_ceil(TOKENS_IN_RECORD);
            Some(Reason::Lost {
                records: u64::from(records),
            })
        };
        let words = (0..).step_by(64).zip(&self.bits);
        let experts = words.flat_map(|(first, word)| {
            (0..64)
                .filter(move |bit| word >> bit & 1 == 1)
                .map(move |bit| first + bit)
        });
        ChosenExperts {
            seen: experts.collect(),
            missing,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::list::WeightNo;

    const SCHEDULER: u64 = 0x10;
    const LIST: u64 = 0x20;
    const NUMBERS: u64 = 0x30;
    const BACK: u64 = 0x40;
    const STACK: u64 = 0x1000;

    /// An engine that answers with these lists, one after the other.
    #[derive(Default)]
    struct Answers(Vec<Option<List>>);

    impl Lists for Answers {
        fn read(&mut self, _: Address, _: u32) -> (Option<List>, News) {
            (self.0.remove(0), News::default())
        }
    }

    /// A pass over so many tokens, in which each uses two of 100 experts.
    fn list(tokens: u32) -> Option<List> {
        let (numbers, weight) = (Address(NUMBERS), WeightNo(0));
        let products = vec![Product {
            numbers,
            weight,
            used: 2,
            experts: 100,
            tokens,
        }];
        Some(List {
            products,
            tokens: Some(tokens),
            ..List::default()
        })
    }

    fn event(call: u64, stack: u64, what: What<'_>) -> Event<'_> {
        Event {
            at_ns: 1000 * call,
            thread: 1,
            call,
            stack,
            lost: 0,
            what,
        }
    }

    fn begin(call: u64) -> Event<'static> {
        let (scheduler, list, returns_to) = (SCHEDULER, LIST, BACK);
        event(
            call,
            STACK,
            What::Begin {
                scheduler,
                list,
                returns_to,
                resets: 0,
                period: 0,
                switched: false,
            },
        )
    }

    fn back(call: u64) -> Event<'static> {
        event(
            call,
            STACK + 8,
            What::Back {
                address: BACK,
                status: 0,
                period: 0,
            },
        )
    }

    fn reset(call: u64) -> Event<'static> {
        event(
            call,
            STACK,
            What::Reset {
                scheduler: SCHEDULER,
            },
        )
    }

    /// The numbers of these tokens, each padded to the size that the kernel sends.
    fn padded(tokens: &[[i32; 2]]) -> Vec<[u8; 4]> {
        let token = |two: &[i32; 2]| {
            let mut all = [[7; 4]; Numbers::MOST_USED];
            (all[0], all[1]) = (two[0].to_le_bytes(), two[1].to_le_bytes());
            all
        };
        tokens.iter().flat_map(token).collect()
    }

    /// What is told when these events arrive, without the address that calls return to.
    fn told(lists: Vec<Option<List>>, events: &[Event<'_>]) -> Vec<String> {
        let mut told = Vec::new();
        let unseen = Unseen::default();
        let mut calls = Calls::new(Answers(lists), &unseen, |message| match message {
            Message::ReturnsTo(at) => assert_eq!(at, Address(BACK)),
            Message::News { .. } => {}
            Message::Began { call, list, .. } => {
                told.push(format!("{call}: {:?} tokens", list.tokens))
            }
            Message::Ended {
                call,
                took_ns,
                experts,
                words,
            } => {
                let experts: Vec<_> = experts.iter().map(|e| (&e.seen, &e.missing)).collect();
                let words = words.map_or(String::new(), |words| format!(" of {words:?}"));
                told.push(format!("{call} took {took_ns}: {experts:?}{words}"));
            }
            Message::Lost { count, .. } => told.push(format!("lost {count}")),
            other => panic!("{other:?}"),
        });
        for event in events {
            calls.take(event);
        }
        drop(calls);
        told
    }

    #[test]
    fn a_list_is_read_once_and_again_after_a_reset() {
        let lists = vec![list(0), list(0)];
        let events = [
            begin(1),
            back(1),
            begin(2),
            back(2),
            reset(2),
            begin(3),
            back(3),
        ];
        let took = |call| {
            [
                format!("{call}: Some(0) tokens"),
                format!("{call} took 0: [([], None)]"),
            ]
        };
        assert_eq!(told(lists, &events), [took(1), took(2), took(3)].concat());
    }

    #[test]
    fn the_experts_of_all_tokens_are_joined() {
        let (first, second) = (padded(&[[3, 70]]), padded(&[[99, 3], [0, 70]]));
        let numbers = |first, numbers| {
            event(
                1,
                STACK - 64,
                What::LookUp(Numbers::new((5, NUMBERS), (2, 3, first), numbers)),
            )
        };
        let events = [begin(1), numbers(0, &first), numbers(1, &second), back(1)];
        assert_eq!(
            told(vec![list(3)], &events)[1],
            "1 took 0: [([0, 3, 70, 99], None)]"
        );
        // The same numbers looked up a second time are not more tokens.
        let again = event(
            1,
            STACK,
            What::LookUp(Numbers::new((6, NUMBERS), (2, 3, 0), &second)),
        );
        let events = [begin(1), numbers(0, &first), again, back(1)];
        let lost = "1 took 0: [([3, 70], Some(Lost { records: 1 }))]";
        assert_eq!(told(vec![list(3)], &events)[1], lost);
    }

    /// Each record stands for one or two tokens, and only the first of these numbers counts.
    #[test]
    fn the_words_are_those_of_the_first_look_up() {
        const WORDS: u64 = 77;
        let list = || {
            Some(List {
                words: Some(Address(WORDS)),
                tokens: Some(3),
                ..List::default()
            })
        };
        let (one, two) = (padded(&[[5, 0]]), padded(&[[6, 0], [-1, 0]]));
        let numbers = |look_up, first, numbers| {
            let record = if look_up == 9 { NUMBERS } else { WORDS };
            let numbers = Numbers::new((look_up, record), (1, 3, first), numbers);
            event(1, STACK - 64, What::LookUp(numbers))
        };
        let all = [numbers(1, 0, &one), numbers(1, 1, &two)];
        let words = format!("1 took 0: [] of [5, 6, {}]", u32::MAX);
        for (numbers, expected) in [
            (all.to_vec(), words.as_str()),
            // Another table is looked up with the same words, and one with other numbers.
            (
                [&all[..], &[numbers(2, 0, &one), numbers(9, 0, &two)]].concat(),
                &words,
            ),
            // One record was lost, and nothing is made up for it.
            (vec![all[0]], "1 took 0: []"),
            (vec![all[1]], "1 took 0: []"),
            (Vec::new(), "1 took 0: []"),
        ] {
            let events = [vec![begin(1)], numbers, vec![back(1)]].concat();
            assert_eq!(told(vec![list()], &events)[1], expected);
        }
    }

    #[test]
    fn numbers_that_name_no_expert_are_not_believed() {
        for numbers in [[100, 1], [-1, 1], [1, 1]] {
            let numbers = padded(&[numbers]);
            let experts = Numbers::new((5, NUMBERS), (2, 1, 0), &numbers);
            let events = [begin(1), event(1, STACK, What::LookUp(experts)), back(1)];
            assert!(told(vec![list(1)], &events)[1].contains("([1], Some(UnknownLayout("));
        }
    }

    #[test]
    fn a_call_that_did_not_return_as_it_should_has_no_end() {
        // It fails; it comes by the same place on another way; an error jumps over its end.
        let failed = event(
            1,
            STACK + 8,
            What::Back {
                address: BACK,
                status: -1,
                period: 0,
            },
        );
        let other_way = event(
            1,
            STACK + 16,
            What::Back {
                address: BACK,
                status: 0,
                period: 0,
            },
        );
        for events in [
            vec![begin(1), failed],
            vec![begin(1), other_way],
            vec![begin(1), reset(1), back(1)],
        ] {
            let events = [vec![begin(0), back(0)], events].concat();
            assert_eq!(told(vec![list(0)], &events)[2..], ["1: Some(0) tokens"]);
        }
        let events = [begin(0), back(0), begin(1), begin(2), back(2)];
        let after_an_error = told(vec![list(0)], &events);
        assert_eq!(
            after_an_error[2..],
            [
                "1: Some(0) tokens",
                "2: Some(0) tokens",
                "2 took 0: [([], None)]"
            ]
        );
    }

    #[test]
    fn an_end_before_the_probe_for_it_is_a_loss() {
        let last = "3 took 0: [([], None)]";
        for (over, lists) in [(begin(2), 1), (reset(1), 2)] {
            let told = told(
                (0..lists).map(|_| list(0)).collect(),
                &[begin(1), over, begin(3), back(3)],
            );
            assert_eq!(told[..2], ["1: Some(0) tokens", "lost 1"]);
            assert_eq!(told.last().map(String::as_str), Some(last));
        }
    }

    #[test]
    fn nothing_is_joined_across_lost_records() {
        let after = |event: Event<'static>| Event { lost: 3, ..event };
        let events = [begin(1), after(back(1)), after(begin(2)), after(back(2))];
        let told = told(vec![list(0), list(0)], &events);
        assert_eq!(
            told[..3],
            ["1: Some(0) tokens", "lost 3", "2: Some(0) tokens"]
        );
        assert_eq!(told.len(), 4);
    }

    #[test]
    fn a_call_whose_list_was_not_whole_is_lost_and_the_next_one_tries_again() {
        let told = told(vec![None, list(0)], &[begin(1), back(1), begin(2), back(2)]);
        assert_eq!(told[..2], ["lost 1", "2: Some(0) tokens"]);
    }

    /// The same event on this thread and of this scheduler, while period `now` runs. `new` says that
    /// the event has begun it.
    fn on(at: (u32, u64), mut event: Event<'static>, now: u64, new: bool) -> Event<'static> {
        let (thread, of) = at;
        match &mut event.what {
            What::Begin {
                scheduler,
                period,
                switched,
                ..
            } => (*scheduler, *period, *switched) = (of, now, new),
            What::Reset { scheduler } => *scheduler = of,
            What::Back { period, .. } => *period = now,
            What::LookUp(_) => {}
        }
        Event { thread, ..event }
    }

    /// The calls of each period, and whether others ran that are not known. After each group of events
    /// one period is over, from 0 on.
    fn periods(lists: Vec<Option<List>>, groups: &[Vec<Event<'static>>]) -> Vec<(Vec<u64>, bool)> {
        let told = std::cell::RefCell::new(Vec::new());
        let unseen = Unseen::default();
        let mut calls = Calls::new(Answers(lists), &unseen, |message| {
            if let Message::Period { calls, others, .. } = message {
                told.borrow_mut().push((calls, others));
            }
        });
        for (period, events) in (0..).zip(groups) {
            events.iter().for_each(|event| calls.take(event));
            let taken = Taken {
                period,
                ..Taken::default()
            };
            calls.over(taken, 0);
        }
        drop(calls);
        told.into_inner()
    }

    #[test]
    fn a_period_belongs_to_the_calls_that_ran_in_it() {
        let (one, two) = ((1, SCHEDULER), (2, SCHEDULER + 1));
        let groups = [
            // The first call began in period 0 and ran until period 1. Nobody had to begin a pass for
            // that: the reader has ended the period.
            vec![on(one, begin(1), 0, false)],
            // The second one has begun already, and with it period 2.
            vec![on(one, back(1), 1, false), on(one, begin(2), 2, true)],
            // The third one shares the period. An error jumps over its end, and the fourth begins.
            vec![on(two, begin(3), 2, false), on(two, begin(4), 3, true)],
            vec![on(one, back(2), 3, false)],
            // An error jumps over the end of the fourth as well.
            vec![on(two, reset(4), 4, false)],
            vec![],
        ];
        let told = periods(vec![list(0), list(0)], &groups);
        let ran: Vec<Vec<u64>> = told
            .into_iter()
            .map(|(ran, others)| {
                assert!(!others);
                ran
            })
            .collect();
        assert_eq!(
            ran,
            [vec![1], vec![1], vec![2, 3], vec![2, 4], vec![4], vec![]]
        );
    }

    /// The probe for the first end came too late, and the engine goes on on another thread.
    #[test]
    fn a_call_is_over_when_its_scheduler_begins_the_next_one() {
        let (one, two) = ((1, SCHEDULER), (2, SCHEDULER));
        for next in [vec![], vec![on(two, reset(1), 0, false)]] {
            let next = [next, vec![on(two, begin(2), 1, true)]].concat();
            let groups = [
                [vec![on(one, begin(1), 0, false)], next].concat(),
                vec![on(two, back(2), 1, false), on(two, begin(3), 2, true)],
                vec![on(two, back(3), 2, false)],
            ];
            let told = periods(vec![list(0), list(0)], &groups);
            assert_eq!(told, [1, 2, 3].map(|call| (vec![call], false)));
        }
    }

    #[test]
    fn a_period_with_calls_that_nobody_knows_says_so() {
        let one = (1, SCHEDULER);
        // Between the second call and the fifth, records are lost, and with them the end of the second.
        // It counts as running until the next one begins.
        let after = |event: Event<'static>| Event { lost: 3, ..event };
        let groups = [
            vec![on(one, begin(1), 0, false), on(one, back(1), 0, false)],
            vec![on(one, begin(2), 1, false)],
            vec![after(on(one, reset(4), 3, false))],
            vec![
                after(on(one, begin(5), 3, false)),
                after(on(one, back(5), 4, false)),
            ],
            vec![after(on(one, begin(6), 5, true))],
        ];
        let told = periods(vec![list(0), list(0), list(0)], &groups);
        let ran = [
            (vec![1], false),
            (vec![2], false),
            (vec![2], true),
            (vec![5], true),
            (vec![5], false),
        ];
        assert_eq!(told, ran);
        // A list that could not be read.
        let groups = [
            vec![on(one, begin(1), 0, false), on(one, back(1), 0, false)],
            vec![],
        ];
        assert_eq!(
            periods(vec![None], &groups),
            [(vec![1], true), (vec![], false)]
        );
        // Nobody has taken a period for a long time.
        let many = (0..5000)
            .flat_map(|call| [begin(call), back(call)])
            .collect();
        let told = periods(vec![list(0)], &[many, vec![]]);
        assert!(told[0].0.len() > 500 && told[0].1);
        assert_eq!(told[1], (vec![], false));
    }

    /// The reader ends a period every second, so a long pass goes through several.
    #[test]
    fn a_pass_that_runs_on_after_a_loss_keeps_what_it_reads() {
        let elsewhere = What::Back {
            address: BACK + 1,
            status: 0,
            period: 1,
        };
        let after = Event {
            lost: 1,
            ..event(1, STACK, elsewhere)
        };
        let groups = [vec![begin(1)], vec![after], vec![], vec![]];
        let told = periods(vec![list(1)], &groups);
        let others = [false, true, false, false];
        assert_eq!(told, others.map(|others| (vec![1], others)));
    }
}
