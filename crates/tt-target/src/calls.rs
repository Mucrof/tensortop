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
//! in it or that still ran when it began, and it is told after the beginnings of all of them.

use std::{
    collections::{HashMap, hash_map::Entry},
    sync::Arc,
};

use tt_probe::{Event, Experts, Taken, What};
use tt_session::{ChosenExperts, Reason};

use crate::{
    ask::Answer,
    list::{List, News, Product},
    memory::Address,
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
    News(News),
    Began {
        call: u64,
        at_ns: u64,
        scheduler: Address,
        list: Arc<List>,
    },
    /// `experts` has one entry for each product of the list.
    Ended {
        call: u64,
        took_ns: u64,
        experts: Vec<ChosenExperts>,
    },
    /// So many calls, or records about calls, are not known.
    Lost {
        count: u32,
        at_ns: u64,
    },
    /// A period of the page cache is over, and these calls ran in it.
    Period {
        taken: Taken,
        calls: Vec<u64>,
    },
    Answer(Answer),
    /// All periods have been told that had begun before the last answer about pages.
    Settled,
}

/// The periods of the page cache in which a call ran.
struct Span {
    call: u64,
    thread: u32,
    first: u64,
    /// None while it runs.
    last: Option<u64>,
}

/// A call that runs.
struct Running {
    call: u64,
    began_ns: u64,
    returns_to: u64,
    /// The stack pointer when the function was entered.
    stack: u64,
    list: Arc<List>,
    seen: Vec<Seen>,
}

pub struct Calls<L, T> {
    lists: L,
    tell: T,
    /// The running call of each thread.
    running: HashMap<u32, Running>,
    /// What each scheduler computes until it is reset: the address of the list, and the list.
    current: HashMap<Address, (Address, Arc<List>)>,
    /// Why nobody sees which experts are used, when nobody does.
    unseen: Option<Reason>,
    /// Where calls return to, and whether an end was ever seen there.
    returns: HashMap<u64, bool>,
    /// How many records were lost before the last one that came.
    pub lost: u32,
    /// The calls that a period to come can still belong to.
    spans: Vec<Span>,
    /// The latest period that is known to have begun.
    period: u64,
}

impl<L: Lists, T: FnMut(Message)> Calls<L, T> {
    pub fn new(lists: L, unseen: Option<Reason>, tell: T) -> Calls<L, T> {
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
                self.left(event);
                let before = period.saturating_sub(u64::from(switched));
                self.is_over(event.thread, before);
                self.period = self.period.max(period);
                if self.spans.len() == MOST_SPANS {
                    self.spans.retain(|span| span.last.is_none());
                }
                self.spans.push(Span {
                    call: event.call,
                    thread: event.thread,
                    first: period,
                    last: None,
                });
                self.begin(event, Address(scheduler), Address(list), returns_to, resets);
            }
            What::Back {
                address,
                status,
                period,
            } => self.end(event, address, status, period),
            What::Reset { scheduler } => {
                self.current.remove(&Address(scheduler));
                // A call that still seems to run on this thread is over, or makes its list itself.
                // Neither way is it known what it computes.
                self.left(event);
                self.is_over(event.thread, self.period);
            }
            What::Experts(experts) => self.experts(event.thread, &experts),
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
        for span in &mut self.spans {
            span.last.get_or_insert(self.period);
        }
    }

    /// The call before this event has no end. An error that is thrown out of it jumps over the end.
    /// But as long as no end was seen at all, the probe for it may have come too late, and then the
    /// end of a healthy call is missing.
    fn left(&mut self, event: &Event<'_>) {
        if let Some(run) = self.running.remove(&event.thread)
            && self.returns.get(&run.returns_to) != Some(&true)
        {
            (self.tell)(Message::Lost {
                count: 1,
                at_ns: event.at_ns,
            });
        }
    }

    /// The call that runs on this thread has not run any more after this period.
    fn is_over(&mut self, thread: u32, period: u64) {
        let running = |span: &&mut Span| span.thread == thread && span.last.is_none();
        if let Some(span) = self.spans.iter_mut().find(running) {
            span.last = Some(period);
        }
    }

    /// Takes a period that is over. All records of the calls that began or ended in it have to be
    /// here.
    pub fn over(&mut self, taken: Taken) {
        let ran = |span: &&Span| {
            span.first <= taken.period && span.last.is_none_or(|last| last >= taken.period)
        };
        let calls = self.spans.iter().filter(ran).map(|span| span.call);
        let calls = calls.collect();
        self.spans
            .retain(|span| span.last.is_none_or(|last| last > taken.period));
        self.period = self.period.max(taken.period + 1);
        (self.tell)(Message::Period { taken, calls });
    }

    /// Passes on that all periods are here for which somebody waits.
    pub fn settled(&mut self) {
        (self.tell)(Message::Settled);
    }

    fn begin(
        &mut self,
        event: &Event<'_>,
        scheduler: Address,
        at: Address,
        returns_to: u64,
        resets: u32,
    ) {
        let known = self
            .current
            .get(&scheduler)
            .filter(|(known, _)| *known == at);
        let known = known.map(|(_, list)| list.clone());
        let Some(list) = known.or_else(|| self.read(scheduler, at, resets)) else {
            (self.tell)(Message::Lost {
                count: 1,
                at_ns: event.at_ns,
            });
            return;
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
            began_ns,
            returns_to,
            stack: event.stack,
            list,
            seen,
        };
        self.running.insert(event.thread, running);
    }

    fn read(&mut self, scheduler: Address, at: Address, resets: u32) -> Option<Arc<List>> {
        let (list, news) = self.lists.read(at, resets);
        if news.forgotten {
            self.current.clear();
        }
        if news != News::default() {
            (self.tell)(Message::News(news));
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
        let is_end = |call: &Running| call.returns_to == address && call.stack + 8 == event.stack;
        if !self.running.get(&event.thread).is_some_and(is_end) {
            return;
        }
        self.is_over(event.thread, period);
        // A call that failed has not done all that its list says.
        // ENGINE(llama.cpp b13710): ggml/include/ggml.h GGML_STATUS_SUCCESS
        if let Some(run) = self.running.remove(&event.thread)
            && status == 0
        {
            let products = run.list.products.iter().zip(&run.seen);
            let chosen = |(product, seen): (&Product, &Seen)| match &self.unseen {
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
            });
        }
    }

    /// The first compute thread looks up the experts, and that is the one that has called the
    /// compute function. So they belong to the call that runs on this thread.
    /// ENGINE(llama.cpp b13710): ggml/src/ggml-cpu/ggml-cpu.c ggml_graph_compute, workers[0]
    fn experts(&mut self, thread: u32, experts: &Experts<'_>) {
        let Some(run) = self.running.get_mut(&thread) else {
            return;
        };
        // The function serves more than experts. They are named by the record of the numbers.
        let is_it = |product: &Product| product.numbers.0 == experts.record;
        if let Some(at) = run.list.products.iter().position(is_it) {
            run.seen[at].take(&run.list.products[at], experts);
        }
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
    fn take(&mut self, product: &Product, experts: &Experts<'_>) {
        if *self.look_up.get_or_insert(experts.look_up) != experts.look_up {
            return;
        }
        self.wrong |= (experts.used, experts.tokens) != (product.used, product.tokens);
        for token in experts.numbers() {
            let mut own = [u32::MAX; Experts::MOST_USED];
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
            let mut all = [[7; 4]; Experts::MOST_USED];
            (all[0], all[1]) = (two[0].to_le_bytes(), two[1].to_le_bytes());
            all
        };
        tokens.iter().flat_map(token).collect()
    }

    /// What is told when these events arrive, without the address that calls return to.
    fn told(lists: Vec<Option<List>>, events: &[Event<'_>]) -> Vec<String> {
        let mut told = Vec::new();
        let mut calls = Calls::new(Answers(lists), None, |message| match message {
            Message::ReturnsTo(at) => assert_eq!(at, Address(BACK)),
            Message::News(_) => {}
            Message::Began { call, list, .. } => {
                told.push(format!("{call}: {:?} tokens", list.tokens))
            }
            Message::Ended {
                call,
                took_ns,
                experts,
            } => {
                let experts: Vec<_> = experts.iter().map(|e| (&e.seen, &e.missing)).collect();
                told.push(format!("{call} took {took_ns}: {experts:?}"));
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
                What::Experts(Experts::new((5, NUMBERS), (2, 3, first), numbers)),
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
            What::Experts(Experts::new((6, NUMBERS), (2, 3, 0), &second)),
        );
        let events = [begin(1), numbers(0, &first), again, back(1)];
        let lost = "1 took 0: [([3, 70], Some(Lost { records: 1 }))]";
        assert_eq!(told(vec![list(3)], &events)[1], lost);
    }

    #[test]
    fn numbers_that_name_no_expert_are_not_believed() {
        for numbers in [[100, 1], [-1, 1], [1, 1]] {
            let numbers = padded(&[numbers]);
            let experts = Experts::new((5, NUMBERS), (2, 1, 0), &numbers);
            let events = [begin(1), event(1, STACK, What::Experts(experts)), back(1)];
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

    #[test]
    fn a_period_belongs_to_the_calls_that_ran_in_it() {
        fn on(thread: u32, mut event: Event<'static>, now: u64, new: bool) -> Event<'static> {
            if let What::Begin {
                period, switched, ..
            } = &mut event.what
            {
                (*period, *switched) = (now, new);
            }
            if let What::Back { period, .. } = &mut event.what {
                *period = now;
            }
            Event { thread, ..event }
        }
        let table = [
            // The first call began in period 0 and ran until period 1. Nobody had to begin a pass for
            // that: the reader has ended the period.
            (vec![on(1, begin(1), 0, false)], vec![1]),
            // The second one has begun already, and with it period 2.
            (
                vec![on(1, back(1), 1, false), on(1, begin(2), 2, true)],
                vec![1],
            ),
            // The third one shares the period. An error jumps over its end, and the fourth begins.
            (
                vec![on(2, begin(3), 2, false), on(2, begin(4), 3, true)],
                vec![2, 3],
            ),
            (vec![on(1, back(2), 3, false)], vec![2, 4]),
            // An error jumps over the end of the fourth as well.
            (vec![on(2, reset(4), 4, false)], vec![4]),
            (vec![], vec![]),
            // Records are lost, and the end of the fifth can be among them.
            (vec![on(1, begin(5), 6, false)], vec![5]),
            (
                vec![Event {
                    lost: 1,
                    ..reset(5)
                }],
                vec![5],
            ),
            (vec![], vec![]),
        ];
        let told = std::cell::RefCell::new(Vec::new());
        let lists = (0..5).map(|_| list(0)).collect();
        let mut calls = Calls::new(Answers(lists), None, |message| {
            if let Message::Period { taken, calls } = message {
                told.borrow_mut().push((taken.period, calls));
            }
        });
        for (period, (events, ran)) in (0..).zip(table) {
            events.iter().for_each(|event| calls.take(event));
            let taken = Taken {
                period,
                ..Taken::default()
            };
            calls.over(taken);
            assert_eq!(told.borrow_mut().pop(), Some((period, ran)));
        }
    }
}
