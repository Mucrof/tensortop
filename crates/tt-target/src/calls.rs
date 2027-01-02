//! Combines the events of the eBPF programs into compute calls: the graph that a call computes, the
//! experts it chooses, and when it returns.
//!
//! llama.cpp can overwrite a graph with the next one while we are still copying it. It always
//! resets the scheduler first, because ggml aborts if a second graph is allocated without a reset.
//! A graph therefore stays valid from its compute call until the next reset of its scheduler, and
//! only the first call after a reset has to read a new one.
//! ENGINE(llama.cpp b13710, b13880): src/llama-context.cpp process_ubatch,
//! ggml/src/ggml-backend.cpp ggml_backend_sched_alloc_graph
//!
//! Newer versions of llama.cpp create several schedulers for a context. Each of them keeps its graph,
//! so that batches of different sizes can take turns without a rebuild. Everything else belongs to
//! the context: it computes one graph at a time, and waiting for one of its schedulers means waiting
//! for all of them, because they use the same backends.
//! ENGINE(llama.cpp b13880): src/llama-context.cpp process_ubatch, synchronize
//!
//! If a pass ends on a GPU, the compute call can return before the GPU has finished. Usually the
//! engine then immediately waits for the GPU, and the pass is over when it has waited. It doesn't
//! wait between the passes of a long prompt. The next compute call does that itself, at a point that
//! no probe can see, so the time of both passes is unknown. If the engine doesn't need the result,
//! it never waits. That's the case for the last draft pass of a request, and if a request is
//! cancelled in the middle of its prompt.
//! ENGINE(llama.cpp b13710): ggml/src/ggml-backend.cpp ggml_backend_sched_compute_splits,
//! tools/server/server-context.cpp
//!
//! The first call often returns before the probe at its return address is attached, in particular
//! with a GPU. The next event of the same thread or context shows that it's over.
//!
//! Every event contains the number of events that were lost before it. A lost event can be the end
//! of any call or the reset of any scheduler, so everything known from before a gap is discarded.
//! Lost expert events are counted separately. They only make the experts of the running calls
//! incomplete.
//!
//! Page cache activity arrives in intervals. An interval belongs to all calls that started in it or
//! were still running when it began, and it is reported after the start of all these calls. If
//! unknown calls ran in it as well, the message says so, because some of the reads may be theirs.

use std::{
    collections::{HashMap, hash_map::Entry},
    ops::RangeInclusive,
    sync::Arc,
};

use tt_probe::{Event, EventKind, PageInterval, RowIds, Scheduler, SlotMap};
use tt_session::{ExpertMask, Reason, Source, UsedExperts};

use crate::{
    accessed::CheckResult,
    expert_probe::ExpertStatus,
    graph::{CacheUse, Graph, Selection, WeightChanges},
    memory::Address,
    model_search::LoadedModel,
    query::RamResult,
    search::SearchResult,
};

/// Maximum number of calls to remember for later intervals. A single interval has far fewer, so the
/// limit only matters if no intervals are collected.
const MAX_SPANS: usize = 4096;

/// Maximum number of schedulers whose last graph is kept. The engine can free a scheduler without a
/// call that we trace, so the number would grow if it does that often. A context has up to 17 at a
/// time.
/// ENGINE(llama.cpp b13880): src/llama-context.h gf_res_max, src/llama-context.cpp sched_reserve
pub const MAX_LAST_GRAPHS: usize = 256;

/// The GPU may have finished between the return of the compute call and the start of the wait, so
/// the measured time of the pass can be too long by this gap. If it is more than this fraction of
/// the time (5 %), the time counts as unknown.
const MAX_GAP: u64 = 20;

/// With `--moe-cache-cpu-share`, the matrices in the expert cache end with this many zero slots, or with
/// one per chosen expert if that is less. The GPU reads them in place of the experts that the CPU
/// computes.
/// ENGINE(llama.cpp b13710, b13885): src/llama-moe-cache.cpp llama_moe_cache::impl::n_zero
const MAX_ZERO_SLOTS: u32 = 64;

/// If the engine hasn't started to wait for the GPU this long after a compute call has returned, it
/// doesn't need the result.
const UNNEEDED_AFTER_NS: u64 = 1_000_000_000;

/// Identifies a context of llama.cpp by the address of its first backend. Each context creates its
/// own backends, and all of its schedulers use them. If the backend is unknown, this is the address
/// of the scheduler, which is enough for versions that create one scheduler per context.
/// ENGINE(llama.cpp b13710, b13880): src/llama-context.cpp llama_context, sched_new, process_ubatch
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Context(Address);

impl From<Scheduler> for Context {
    fn from(scheduler: Scheduler) -> Context {
        Context(Address(match scheduler.first_backend {
            0 => scheduler.address,
            backend => backend,
        }))
    }
}

/// Reads compute graphs out of the engine. This is a trait so that tests can run without an engine.
pub trait GraphSource {
    /// Reads the graph at this address. Returns `None` if it can't be read, or if the engine may
    /// have started to overwrite it in the meantime. `resets` is the value of the reset counter at
    /// the start of the call.
    fn read(&mut self, at: Address, resets: u32) -> (Option<Graph>, WeightChanges);
}

/// Messages from the other threads to the caller of `Engine::trace`.
#[derive(Debug, PartialEq)]
pub enum Message {
    /// Compute calls return to this address, or calls that wait for the GPU. A probe has to be
    /// attached there to see them end.
    ReturnAddress {
        address: Address,
        is_wait: bool,
    },
    /// What was learned while reading the graph of a call that began at `at_ns`.
    Weights {
        changes: WeightChanges,
        at_ns: u64,
    },
    Began {
        call: u64,
        at_ns: u64,
        scheduler: Address,
        context: Context,
        graph: Arc<Graph>,
    },
    /// `experts` has one entry per expert selection of the graph. `tokens` contains the input token
    /// IDs, or `None` if the text is turned off or some of them were lost. `duration_ns` is `None`
    /// if it's unknown when the GPU started or finished this pass, or if the return was missed.
    Ended {
        call: u64,
        duration_ns: Option<u64>,
        experts: Vec<UsedExperts>,
        tokens: Option<Vec<u32>>,
    },
    /// Something was lost: calls or their events, or the chosen experts of a layer.
    Lost {
        source: Source,
        count: u32,
        at_ns: u64,
    },
    /// An interval of page cache activity has ended. `calls` ran during it, and
    /// `has_unknown_calls` is set if there were others as well. `other_bytes` is what the engine
    /// read from disk besides the model.
    Interval {
        pages: PageInterval,
        calls: Vec<u64>,
        has_unknown_calls: bool,
        other_bytes: u64,
    },
    RamResult(RamResult),
    SearchResult(SearchResult),
    /// The result of a search for models whose files were unknown.
    ModelsFound(Vec<LoadedModel>),
    CheckResult(CheckResult),
    /// All intervals that had begun before the last `RamResult::Pages` have been sent.
    IntervalsFlushed,
}

/// The intervals in which a call ran.
struct CallSpan {
    call: u64,
    thread: u32,
    context: Context,
    return_address: u64,
    /// Stack pointer at function entry.
    stack: u64,
    /// The graph couldn't be read.
    is_unknown: bool,
    first_interval: u64,
    /// `None` while the call is running, or while the engine waits for its results.
    last_interval: Option<u64>,
}

/// A running compute call, or one that has returned.
struct RunningCall {
    call: u64,
    context: Context,
    began_ns: u64,
    /// Whether the probe at the return address had already fired when the call began. If not, the
    /// probe may not be attached yet when the call returns.
    is_probed: bool,
    graph: Arc<Graph>,
    experts: Vec<ExpertBits>,
    token_ids: InputTokens,
    /// Total number of lost expert lookups when this call began.
    lost_lookups: u32,
    /// Whether this number has grown until the call returned, or an expert could belong to two calls.
    /// The lost experts can also belong to another call that runs at the same time.
    has_lost_experts: bool,
    /// Whether the GPU may still have been computing the previous graph when this call began.
    /// `None` if we don't know the previous graph.
    is_queued: Option<bool>,
    /// Set if the compute call has returned and the engine now waits for the GPU: the time between
    /// the two.
    gap_ns: Option<u64>,
}

/// What the GPU does between two compute calls of a context.
enum GpuState {
    /// It has finished all graphs of this context.
    Idle,
    /// It may still be computing the graph of a call that returned at `returned_ns`. `run` is `None`
    /// if the end of this call was reported because the engine didn't wait for it.
    Computing {
        run: Option<RunningCall>,
        returned_ns: u64,
    },
}

pub struct Calls<'a, L, T> {
    graphs: L,
    send: T,
    /// The running call of each thread, or the call whose results the thread waits for.
    running: HashMap<u32, RunningCall>,
    /// The state of the GPU for each context. Contexts without an entry are unknown, or their compute
    /// call is running.
    gpu: HashMap<Context, GpuState>,
    /// The current graph of each scheduler, with its address. Valid until the scheduler is reset.
    current: HashMap<Address, (Address, Arc<Graph>)>,
    expert_status: &'a ExpertStatus,
    /// The addresses in `Message::ReturnAddress`, and whether the probe there has ever fired.
    return_addresses: HashMap<u64, bool>,
    /// Total number of lost events, according to the last event.
    pub lost_events: u32,
    /// The same for lookups of expert IDs.
    pub lost_lookups: u32,
    /// The calls that later intervals can still belong to.
    spans: Vec<CallSpan>,
    /// The latest interval that is known to have begun.
    interval: u64,
    /// The intervals that may contain calls we missed. The end is `u64::MAX` while it is unknown.
    unknown_calls: Option<RangeInclusive<u64>>,
}

impl<'a, L: GraphSource, T: FnMut(Message)> Calls<'a, L, T> {
    pub fn new(graphs: L, expert_status: &'a ExpertStatus, send: T) -> Calls<'a, L, T> {
        Calls {
            graphs,
            send,
            running: HashMap::new(),
            gpu: HashMap::new(),
            current: HashMap::new(),
            expert_status,
            return_addresses: HashMap::new(),
            lost_events: 0,
            lost_lookups: 0,
            spans: Vec::new(),
            interval: 0,
            unknown_calls: None,
        }
    }

    pub fn handle_event(&mut self, event: &Event<'_>) {
        self.handle_loss(event);
        match event.kind {
            EventKind::Begin {
                scheduler,
                graph,
                returns_to,
                resets,
                interval,
                ended_interval,
            } => {
                self.add_return_address(returns_to, false);
                let context = Context::from(scheduler);
                self.finish_calls(event, context);
                let is_queued = match self.gpu.remove(&context) {
                    Some(GpuState::Computing { run, .. }) => {
                        if let Some(run) = run {
                            self.report_end(run, None);
                        }
                        Some(true)
                    }
                    Some(GpuState::Idle) => Some(false),
                    None => None,
                };
                let before = interval.saturating_sub(u64::from(ended_interval));
                self.close_spans(event.thread, context, before);
                self.start_interval(interval);
                if self.spans.len() >= MAX_SPANS {
                    self.drop_spans();
                }
                let graph = Address(graph);
                let is_known = self.begin(event, scheduler, graph, returns_to, resets, is_queued);
                self.spans.push(CallSpan {
                    call: event.call,
                    thread: event.thread,
                    context,
                    return_address: returns_to,
                    stack: event.stack,
                    is_unknown: !is_known,
                    first_interval: interval,
                    last_interval: None,
                });
            }
            EventKind::Return {
                address,
                status,
                interval,
            } => self.end(event, address, status, interval),
            EventKind::Reset { scheduler } => {
                let context = Context::from(scheduler);
                self.current.remove(&Address(scheduler.address));
                // If a call still seems to be running, its end was missed. A call could also reset
                // the scheduler itself, but only if its graph isn't allocated yet, and such a
                // graph can't be read.
                self.finish_calls(event, context);
                self.close_spans(event.thread, context, self.interval);
            }
            EventKind::Wait {
                scheduler,
                returns_to,
            } => {
                self.add_return_address(returns_to, true);
                let context = Context::from(scheduler);
                self.finish_calls(event, context);
                self.close_spans(event.thread, context, self.interval);
                self.wait(event, context, returns_to);
            }
            EventKind::RowLookup(ids) => self.handle_lookup(event.thread, &ids),
            EventKind::Expert { matrix, inputs } => self.handle_expert(Address(matrix), inputs),
            EventKind::SlotMap(slots) => self.handle_slot_map(event.thread, &slots),
        }
    }

    /// Reports the losses before this event, and discards everything that a lost event may have
    /// changed.
    fn handle_loss(&mut self, event: &Event<'_>) {
        let at_ns = event.at_ns;
        if let Some(count) = growth(self.lost_lookups, event.lost_lookups) {
            let source = Source::Experts;
            (self.send)(Message::Lost {
                source,
                count,
                at_ns,
            });
            self.lost_lookups = event.lost_lookups;
        }
        let Some(count) = growth(self.lost_events, event.lost_events) else {
            return;
        };
        let source = Source::Tensors;
        (self.send)(Message::Lost {
            source,
            count,
            at_ns,
        });
        self.lost_events = event.lost_events;
        self.running.clear();
        self.gpu.clear();
        self.current.clear();
        // `spans` is kept, because a call from before the gap may still be running. It counts as
        // running until the next call begins.
        self.mark_unknown_calls(self.interval, u64::MAX);
    }

    /// Marks intervals that may contain calls we missed.
    fn mark_unknown_calls(&mut self, first: u64, last: u64) {
        let before = self.unknown_calls.take().unwrap_or(first..=last);
        self.unknown_calls = Some(first.min(*before.start())..=last.max(*before.end()));
    }

    /// Requests a probe at this return address if it is a new one.
    fn add_return_address(&mut self, returns_to: u64, is_wait: bool) {
        if let Entry::Vacant(new) = self.return_addresses.entry(returns_to) {
            new.insert(false);
            let address = Address(returns_to);
            (self.send)(Message::ReturnAddress { address, is_wait });
        }
    }

    /// Notes that this interval has begun.
    fn start_interval(&mut self, interval: u64) {
        self.interval = self.interval.max(interval);
        // The first event after a gap shows in which interval the gap ended.
        if let Some(missed_calls) = &mut self.unknown_calls
            && *missed_calls.end() == u64::MAX
        {
            *missed_calls = *missed_calls.start()..=self.interval;
        }
    }

    /// Finishes the calls that must be over, because this event is on the same thread or belongs to
    /// the same context, which only computes one graph at a time. If the probe at the return
    /// address had fired before the call began, the end is missing because an exception was thrown
    /// out of the call, and nothing is reported. Otherwise the call returned before the probe was
    /// attached. Its result is unknown then, and it counts as successful, because errors are rare.
    /// ENGINE(llama.cpp b13710): ggml/src/ggml-backend.cpp ggml_backend_sched_alloc_splits doesn't
    /// call `ggml_backend_sched_synchronize`, so a wait never begins during a compute call.
    fn finish_calls(&mut self, event: &Event<'_>, context: Context) {
        let is_over =
            |thread: &u32, run: &mut RunningCall| *thread == event.thread || run.context == context;
        let finished: Vec<(u32, RunningCall)> = self.running.extract_if(is_over).collect();
        for (_, run) in finished {
            if run.gap_ns.is_some() {
                // The engine was waiting for the results, so only the time is unknown.
                self.report_end(run, None);
            } else if !run.is_probed {
                self.handle_return(run, None, event.lost_lookups);
            }
        }
    }

    /// Sets the last interval of all calls on this thread or of this context that still count as
    /// running.
    fn close_spans(&mut self, thread: u32, context: Context, interval: u64) {
        for span in &mut self.spans {
            if span.last_interval.is_none() && (span.thread == thread || span.context == context) {
                span.last_interval = Some(interval);
            }
        }
    }

    /// Drops finished calls if no interval was collected for a long time.
    fn drop_spans(&mut self) {
        let first = self.spans.iter().map(|span| span.first_interval).min();
        let last = self
            .spans
            .iter()
            .filter_map(|span| span.last_interval)
            .max();
        self.spans.retain(|span| span.last_interval.is_none());
        if let (Some(first), Some(last)) = (first, last) {
            self.mark_unknown_calls(first, last);
        }
    }

    /// Handles an interval that has ended. All events of the calls that began or ended in it must
    /// have been handled before.
    pub fn end_interval(&mut self, interval: PageInterval, other_bytes: u64) {
        let now = interval.number;
        let ran = |span: &&CallSpan| {
            span.first_interval <= now && span.last_interval.is_none_or(|last| last >= now)
        };
        let mut has_unknown_calls = self
            .unknown_calls
            .as_ref()
            .is_some_and(|calls| calls.contains(&now));
        let mut calls = Vec::new();
        for span in self.spans.iter().filter(ran) {
            has_unknown_calls |= span.is_unknown;
            calls.push(span.call);
        }
        let is_past = |last: u64| last <= now;
        self.spans
            .retain(|span| !span.last_interval.is_some_and(is_past));
        self.unknown_calls
            .take_if(|missed_calls| is_past(*missed_calls.end()));
        self.interval = self.interval.max(now + 1);
        (self.send)(Message::Interval {
            pages: interval,
            calls,
            has_unknown_calls,
            other_bytes,
        });
    }

    /// Reports that all intervals up to the last page query have been handled.
    pub fn flush_intervals(&mut self) {
        (self.send)(Message::IntervalsFlushed);
    }

    /// Handles the start of a call. Returns whether its graph could be read.
    fn begin(
        &mut self,
        event: &Event<'_>,
        scheduler: Scheduler,
        at: Address,
        returns_to: u64,
        resets: u32,
        is_queued: Option<bool>,
    ) -> bool {
        let context = Context::from(scheduler);
        let scheduler = Address(scheduler.address);
        let known = self
            .current
            .get(&scheduler)
            .filter(|(known, _)| *known == at);
        let known = known.map(|(_, graph)| graph.clone());
        let Some(graph) = known.or_else(|| self.read(event.at_ns, scheduler, at, resets)) else {
            (self.send)(Message::Lost {
                source: Source::Tensors,
                count: 1,
                at_ns: event.at_ns,
            });
            return false;
        };
        let (call, began_ns) = (event.call, event.at_ns);
        (self.send)(Message::Began {
            call,
            at_ns: began_ns,
            scheduler,
            context,
            graph: graph.clone(),
        });
        let experts = graph
            .selections
            .iter()
            .map(|_| ExpertBits::default())
            .collect();
        let running = RunningCall {
            call,
            context,
            began_ns,
            is_probed: self.return_addresses.get(&returns_to) == Some(&true),
            graph,
            experts,
            token_ids: InputTokens::default(),
            lost_lookups: event.lost_lookups,
            has_lost_experts: false,
            is_queued,
            gap_ns: None,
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
    ) -> Option<Arc<Graph>> {
        let (graph, changes) = self.graphs.read(at, resets);
        if !changes.removed.is_empty() {
            self.current.clear();
        }
        if changes != WeightChanges::default() {
            (self.send)(Message::Weights { changes, at_ns });
        }
        let graph = Arc::new(graph?);
        if self.current.len() >= MAX_LAST_GRAPHS {
            self.current.clear();
        }
        self.current.insert(scheduler, (at, graph.clone()));
        Some(graph)
    }

    fn end(&mut self, event: &Event<'_>, address: u64, status: i32, interval: u64) {
        // The instruction at the return address can also be reached without returning from the
        // call. After a real return, the stack pointer is 8 bytes higher than at function entry,
        // because `ret` has popped the return address.
        self.return_addresses.insert(address, true);
        self.start_interval(interval);
        let is_it = |span: &&mut CallSpan| {
            let runs = span.thread == event.thread && span.last_interval.is_none();
            runs && span.return_address == address && span.stack + 8 == event.stack
        };
        let Some(span) = self.spans.iter_mut().find(is_it) else {
            return;
        };
        span.last_interval = Some(interval);
        let Some(run) = self.running.remove(&event.thread) else {
            return;
        };
        if run.gap_ns.is_some() {
            // The engine has waited for the GPU.
            self.gpu.insert(run.context, GpuState::Idle);
            self.report_end(run, Some(event.at_ns));
        } else if status == 0 {
            // Otherwise the call has failed and didn't compute the whole graph.
            // ENGINE(llama.cpp b13710): ggml/include/ggml.h GGML_STATUS_SUCCESS
            self.handle_return(run, Some(event.at_ns), event.lost_lookups);
        }
    }

    /// Handles the return of a successful compute call. `returned_ns` is `None` if it was missed.
    fn handle_return(&mut self, mut run: RunningCall, returned_ns: Option<u64>, lost_lookups: u32) {
        // The engine only looks up experts during the compute call, not while it waits for the GPU.
        run.has_lost_experts |= growth(run.lost_lookups, lost_lookups).is_some();
        let context = run.context;
        let state = if run.graph.ends_on_gpu {
            // If the return was missed, the call may have returned right after it began.
            let returned_ns = returned_ns.unwrap_or(run.began_ns);
            let run = Some(run);
            GpuState::Computing { run, returned_ns }
        } else {
            self.report_end(run, returned_ns);
            GpuState::Idle
        };
        self.gpu.insert(context, state);
    }

    /// Handles the start of a wait until the GPU has finished all graphs of this context.
    fn wait(&mut self, event: &Event<'_>, context: Context, returns_to: u64) {
        // The next compute call can't begin before the wait is over, so the GPU will be idle then.
        let before = self.gpu.insert(context, GpuState::Idle);
        let Some(GpuState::Computing {
            run: Some(run),
            returned_ns,
        }) = before
        else {
            return;
        };
        let is_it = |span: &&mut CallSpan| span.call == run.call;
        let Some(span) = self.spans.iter_mut().find(is_it) else {
            // The interval in which the call returned is over, so the engine hasn't waited
            // immediately.
            self.report_end(run, None);
            return;
        };
        // The call counts as running again until the wait is over.
        (span.thread, span.stack, span.return_address) = (event.thread, event.stack, returns_to);
        span.last_interval = None;
        let run = RunningCall {
            gap_ns: Some(event.at_ns.saturating_sub(returned_ns)),
            ..run
        };
        self.running.insert(event.thread, run);
    }

    /// Reports the end of the calls whose results the engine doesn't need. Otherwise the last pass
    /// would seem to run until the next request. All events from before `now_ns` must have been
    /// handled.
    pub fn end_unneeded_calls(&mut self, now_ns: u64) {
        let unneeded = self.gpu.values_mut().filter_map(|state| match state {
            GpuState::Computing { run, returned_ns }
                if now_ns.saturating_sub(*returned_ns) >= UNNEEDED_AFTER_NS =>
            {
                run.take()
            }
            _ => None,
        });
        let mut unneeded: Vec<RunningCall> = unneeded.collect();
        unneeded.sort_unstable_by_key(|run| run.call);
        for run in unneeded {
            self.report_end(run, None);
        }
    }

    /// Reports the end of a successful call. `ended_ns` is `None` if it's unknown when it ended.
    fn report_end(&mut self, run: RunningCall, ended_ns: Option<u64>) {
        let selections = run.graph.selections.iter().zip(&run.experts);
        let missing_reason = self.expert_status.reason();
        let used_experts = |(product, bits): (&Selection, &ExpertBits)| match &missing_reason {
            Some(reason) => UsedExperts {
                incomplete: Some(reason.clone()),
                ..UsedExperts::default()
            },
            None => UsedExperts {
                cached: bits.cached_experts(product),
                ..bits.used_experts(product, &run.graph, run.has_lost_experts)
            },
        };
        let mut experts: Vec<UsedExperts> = selections.map(used_experts).collect();
        let is_unknown = |(selection, experts): (&Selection, &UsedExperts)| {
            selection.cache != CacheUse::None && experts.cached.is_none()
        };
        if run.graph.selections.iter().zip(&experts).any(is_unknown) {
            experts.iter_mut().for_each(|experts| experts.cached = None);
        }
        let is_queued = run.is_queued.unwrap_or(run.graph.ends_on_gpu);
        let gap_ns = run.gap_ns.unwrap_or(0);
        let duration_ns = ended_ns.map(|at| at.saturating_sub(run.began_ns));
        (self.send)(Message::Ended {
            call: run.call,
            duration_ns: duration_ns.filter(|ns| !is_queued && gap_ns <= ns / MAX_GAP),
            experts,
            tokens: run.token_ids.all(&run.graph),
        });
    }

    /// Handles a row lookup. Only those of the first compute thread are reported. That is the
    /// thread that called the compute function, so they belong to the call running on it. The same
    /// is true for experts that a GPU has chosen, because this thread starts the others.
    /// ENGINE(llama.cpp b13710): ggml/src/ggml-cpu/ggml-cpu.c ggml_graph_compute, `workers[0]`
    fn handle_lookup(&mut self, thread: u32, ids: &RowIds<'_>) {
        let Some(run) = self.running.get_mut(&thread) else {
            return;
        };
        // `GET_ROWS` is used for many things. The tensor that contains the row numbers shows which
        // one this is.
        let record = Address(ids.tensor);
        for (selection, experts) in run.graph.selections.iter().zip(&mut run.experts) {
            if let Some(divisor) = selection.divisor(record) {
                experts.add(selection, ids, divisor);
            }
        }
        if run.graph.token_ids == Some(record) {
            run.token_ids.add(ids);
        }
    }

    /// Handles the slot map of a layer before the engine looks up experts in its expert cache. The
    /// scheduler does this on the thread that called the compute function.
    /// ENGINE(llama.cpp b13710): ggml/src/ggml-backend.cpp ggml_backend_sched_compute_splits
    fn handle_slot_map(&mut self, thread: u32, map: &SlotMap<'_>) {
        let Some(run) = self.running.get_mut(&thread) else {
            return;
        };
        let selections = &run.graph.selections;
        let used_per_token = selections.iter().map(|selection| selection.used_per_token);
        let zero_slots = match map.has_cpu_share {
            true => used_per_token.max().unwrap_or(0).min(MAX_ZERO_SLOTS),
            false => 0,
        };
        for (selection, experts) in selections.iter().zip(&mut run.experts) {
            match selection.cache {
                CacheUse::Lookup { slot_map, .. } if slot_map == Address(map.copy) => {
                    // A few models compute a layer twice. The second time, the cache contains the
                    // experts that the engine has just uploaded.
                    let first = || (map.slots().collect(), zero_slots);
                    experts.slots.get_or_insert_with(first);
                }
                _ => {}
            }
        }
    }

    /// Handles the use of an expert by ik_llama.cpp. Any compute thread can report it, so the call
    /// is the one whose graph contains the matrix. If two calls run the same model at the same
    /// time, it is unknown which of them used the expert, and both have incomplete experts.
    fn handle_expert(&mut self, matrix: Address, inputs: u32) {
        let mut found = self.running.values_mut().filter_map(|run| {
            let mut selections = run.graph.selections.iter().zip(&mut run.experts);
            let (expert, experts) = selections.find_map(|(selection, experts)| {
                let expert = selection.expert_at(matrix)?;
                Some((expert, experts))
            })?;
            Some((expert, experts, &mut run.has_lost_experts))
        });
        let Some((expert, experts, has_lost)) = found.next() else {
            return;
        };
        let mut is_unique = true;
        for (.., has_lost) in found {
            (*has_lost, is_unique) = (true, false);
        }
        if is_unique {
            experts.add_matrix(expert, inputs);
        } else {
            *has_lost = true;
        }
    }
}

/// Returns by how much a counter has grown between two events, or `None` if it hasn't. The programs
/// run on several CPUs at the same time, so an event can contain a lower value than the one before it.
fn growth(before: u32, now: u32) -> Option<u32> {
    let growth = now.wrapping_sub(before);
    (growth != 0 && growth <= u32::MAX / 2).then_some(growth)
}

/// The input token IDs of a pass, as far as they have arrived.
#[derive(Default)]
struct InputTokens {
    ids: Vec<u32>,
    /// The lookup that the IDs come from. A graph can use the same IDs with more than one embedding
    /// table, so only the first lookup counts.
    lookup: Option<u32>,
}

impl InputTokens {
    fn add(&mut self, ids: &RowIds<'_>) {
        // The events of a lookup arrive in order. If one is missing, the text would be incomplete,
        // so it isn't reported at all.
        let is_next = usize::try_from(ids.first_token) == Ok(self.ids.len());
        if is_next && *self.lookup.get_or_insert(ids.lookup) == ids.lookup {
            let tokens = ids.by_token().flatten().map(i32::cast_unsigned);
            self.ids.extend(tokens);
        }
    }

    fn all(self, graph: &Graph) -> Option<Vec<u32>> {
        self.lookup?;
        let is_all = u32::try_from(self.ids.len()).ok() == graph.tokens;
        is_all.then_some(self.ids)
    }
}

/// The experts of one selection, as far as they have arrived.
#[derive(Default)]
struct ExpertBits {
    /// One bit per expert.
    bits: Vec<u64>,
    /// Number of tokens whose experts were reported.
    tokens: u32,
    /// Number of inputs of the experts that were reported one by one. Each token is an input of all
    /// the experts that it uses.
    inputs: u32,
    /// The lookup that the numbers come from. The same numbers can be looked up more than once, so
    /// only the first lookup counts.
    lookup: Option<u32>,
    /// Some of the numbers can't be experts, so the struct layout is probably wrong.
    is_invalid: bool,
    /// The slot of each expert in the expert cache before the engine looked them up, and the number of
    /// zero slots.
    slots: Option<(Vec<i32>, u32)>,
}

impl ExpertBits {
    /// Adds the experts of these tokens. Their numbers are those in `ids`, divided by `divisor`.
    fn add(&mut self, product: &Selection, ids: &RowIds<'_>, divisor: u32) {
        if *self.lookup.get_or_insert(ids.lookup) != ids.lookup {
            return;
        }
        self.is_invalid |=
            (ids.ids_per_token, ids.tokens) != (product.used_per_token, product.tokens);
        let is_divided = product.is_grouped && divisor == 1;
        for token in ids.by_token() {
            for (i, number) in token.clone().enumerate() {
                // The router can choose several experts of the same group.
                let is_valid = is_divided || !token.clone().take(i).any(|other| other == number);
                let expert = u32::try_from(number).ok();
                match expert.and_then(|number| number.checked_div(divisor)) {
                    Some(expert) if expert < product.experts && is_valid => self.set(expert),
                    _ => self.is_invalid = true,
                }
            }
            self.tokens += 1;
        }
    }

    /// Adds an expert whose matrix is multiplied with this many inputs.
    fn add_matrix(&mut self, expert: u32, inputs: u32) {
        self.set(expert);
        self.inputs = self.inputs.saturating_add(inputs);
    }

    fn set(&mut self, expert: u32) {
        let index = usize::try_from(expert / 64).unwrap_or(0);
        if self.bits.len() <= index {
            self.bits.resize(index + 1, 0);
        }
        self.bits[index] |= 1 << (expert % 64);
    }

    /// Returns the experts that are known. `has_lost` is set if some experts of the call were lost.
    fn used_experts(&self, product: &Selection, graph: &Graph, has_lost: bool) -> UsedExperts {
        let (used, max_used) = (product.used_per_token, RowIds::MAX_EXPERTS_PER_TOKEN);
        let expected_inputs = used.saturating_mul(product.tokens);
        let missing_reason = if self.is_invalid {
            Some(Reason::UnknownLayout("invalid expert IDs".to_owned()))
        } else if product.tokens == 0 {
            // The engine skips operations without any tokens, so the shape is unknown.
            Some(Reason::UnknownLayout("shape of the expert IDs".to_owned()))
        } else if used == product.experts && !product.is_grouped {
            // Older versions of the engine use all experts in the warm-up pass after loading.
            // ENGINE(llama.cpp b8681): src/llama-graph.cpp llm_graph_context, n_expert_used
            return UsedExperts {
                experts: (0..used).collect(),
                ..UsedExperts::default()
            };
        } else if self.tokens >= product.tokens || self.inputs >= expected_inputs {
            None
        } else if product.uses_gpu && self.tokens == 0 && !(has_lost && product.is_traceable) {
            // With ik_llama.cpp, the CPU may have reported the experts that it has computed itself.
            Some(Reason::ComputedOnGpu)
        } else if used > max_used && self.inputs == 0 {
            let limit = format!("more than {max_used} experts per token");
            Some(Reason::UnknownLayout(limit))
        } else if self.tokens >= RowIds::MAX_TOKENS {
            let traced = self.tokens;
            Some(Reason::LongPass { traced })
        } else if !has_lost && self.lookup.is_some() {
            Some(Reason::UnknownLayout("unreadable expert IDs".to_owned()))
        } else if !has_lost {
            let missing = match graph.skips_adapter_lookup {
                true => "adapter lookup in passes without logits",
                false => "lookup of the expert IDs",
            };
            Some(Reason::EngineLacks(missing.to_owned()))
        } else if self.inputs > 0 {
            // An event contains at most one input per token.
            let missing_inputs = expected_inputs - self.inputs;
            Some(Reason::Lost {
                events: u64::from(missing_inputs.div_ceil(product.tokens)),
            })
        } else {
            let missing = product.tokens.min(RowIds::MAX_TOKENS) - self.tokens;
            Some(Reason::Lost {
                events: u64::from(missing.div_ceil(RowIds::tokens_per_event(used))),
            })
        };
        let groups = (0..).step_by(64).zip(&self.bits);
        let experts = groups.flat_map(|(first, word)| {
            (0..64)
                .filter(move |bit| word >> bit & 1 == 1)
                .map(move |bit| first + bit)
        });
        UsedExperts {
            experts: experts.collect(),
            incomplete: missing_reason,
            cached: None,
        }
    }

    /// Returns the experts that were in the expert cache when the engine looked them up. `None` if it
    /// didn't look them up, or if that's unknown.
    fn cached_experts(&self, selection: &Selection) -> Option<ExpertMask> {
        let CacheUse::Lookup { slots, .. } = selection.cache else {
            return None;
        };
        let (slot_of_each, zero_slots) = self.slots.as_ref()?;
        let slots = slots.checked_sub(*zero_slots)?;
        if u32::try_from(slot_of_each.len()) != Ok(selection.experts) {
            return None;
        }
        let (mut cached, mut used_slots) = (Vec::new(), Vec::new());
        for (expert, slot) in (0..).zip(slot_of_each) {
            let slot = u32::try_from(*slot).ok()?;
            if slot < slots {
                cached.push(expert);
                used_slots.push(slot);
            }
        }
        // A slot contains a single expert. If not, the number of slots is wrong, and some of these
        // experts aren't in the cache.
        used_slots.sort_unstable();
        let has_duplicates = used_slots.windows(2).any(|two| two[0] == two[1]);
        (!has_duplicates).then(|| cached.into_iter().collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::WeightId;

    /// The scheduler that most calls use, another one of its context, and one of another context.
    const SCHEDULER: Scheduler = Scheduler {
        address: 0x10,
        first_backend: 0x60,
    };
    const SAME_CONTEXT: Scheduler = Scheduler {
        address: 0x11,
        ..SCHEDULER
    };
    const OTHER_CONTEXT: Scheduler = Scheduler {
        address: 0x12,
        first_backend: 0x61,
    };
    const LIST: u64 = 0x20;
    const NUMBERS: u64 = 0x30;
    const BACK: u64 = 0x40;
    const BACK_FROM_WAIT: u64 = 0x50;
    const STACK: u64 = 0x1000;
    const MATRICES: u64 = 0x10_0000;
    const MATRIX_BYTES: u64 = 0x100;

    /// A fake engine that returns these graphs one after the other.
    #[derive(Default)]
    struct Answers(Vec<Option<Graph>>);

    impl GraphSource for Answers {
        fn read(&mut self, _: Address, _: u32) -> (Option<Graph>, WeightChanges) {
            (self.0.remove(0), WeightChanges::default())
        }
    }

    /// The graph of a pass over this many tokens, each using 2 of 100 experts. Without tokens, no
    /// experts are chosen.
    fn list(tokens: u32) -> Option<Graph> {
        let (ids, weight) = (Address(NUMBERS), WeightId(0));
        let selection = Selection {
            ids: vec![ids],
            is_grouped: false,
            undivided_ids: None,
            weight,
            used_per_token: 2,
            experts: 100,
            tokens,
            matrices: Some((Address(MATRICES), MATRIX_BYTES)),
            uses_gpu: false,
            is_traceable: true,
            cache: CacheUse::None,
        };
        Some(Graph {
            selections: (tokens > 0).then_some(selection).into_iter().collect(),
            tokens: Some(tokens),
            ..Graph::default()
        })
    }

    fn event(call: u64, stack: u64, kind: EventKind<'_>) -> Event<'_> {
        Event {
            at_ns: 1000 * call,
            thread: 1,
            call,
            stack,
            lost_events: 0,
            lost_lookups: 0,
            kind,
        }
    }

    fn begin(call: u64) -> Event<'static> {
        let (scheduler, graph, returns_to) = (SCHEDULER, LIST, BACK);
        event(
            call,
            STACK,
            EventKind::Begin {
                scheduler,
                graph,
                returns_to,
                resets: 0,
                interval: 0,
                ended_interval: false,
            },
        )
    }

    fn back(call: u64) -> Event<'static> {
        event(
            call,
            STACK + 8,
            EventKind::Return {
                address: BACK,
                status: 0,
                interval: 0,
            },
        )
    }

    /// The start of a wait for the GPU.
    fn wait(call: u64) -> Event<'static> {
        let (scheduler, returns_to) = (SCHEDULER, BACK_FROM_WAIT);
        let kind = EventKind::Wait {
            scheduler,
            returns_to,
        };
        event(call, STACK - 32, kind)
    }

    /// The end of a wait for the GPU. The function has no result, so the status is arbitrary.
    fn waited(call: u64) -> Event<'static> {
        let kind = EventKind::Return {
            address: BACK_FROM_WAIT,
            status: 7,
            interval: 0,
        };
        event(call, STACK - 24, kind)
    }

    fn at(at_ns: u64, event: Event<'static>) -> Event<'static> {
        Event { at_ns, ..event }
    }

    /// The event after this number of expert lookups was lost.
    fn after_loss(lost_lookups: u32, event: Event<'static>) -> Event<'static> {
        Event {
            lost_lookups,
            ..event
        }
    }

    fn reset(call: u64) -> Event<'static> {
        event(
            call,
            STACK,
            EventKind::Reset {
                scheduler: SCHEDULER,
            },
        )
    }

    /// Moves an event to another scheduler.
    fn on(new: Scheduler, mut event: Event<'static>) -> Event<'static> {
        match &mut event.kind {
            EventKind::Begin { scheduler, .. }
            | EventKind::Reset { scheduler }
            | EventKind::Wait { scheduler, .. } => *scheduler = new,
            EventKind::Return { .. }
            | EventKind::RowLookup(_)
            | EventKind::Expert { .. }
            | EventKind::SlotMap(_) => {}
        }
        event
    }

    /// Row indices as an event contains them.
    fn raw(ids: &[i32]) -> Vec<[u8; 4]> {
        ids.iter().map(|id| id.to_le_bytes()).collect()
    }

    /// Returns the messages for these events as text, except for `ReturnAddress`.
    fn messages(graphs: Vec<Option<Graph>>, events: &[Event<'_>]) -> Vec<String> {
        let mut log = Vec::new();
        let expert_status = ExpertStatus::default();
        let mut calls = Calls::new(Answers(graphs), &expert_status, |message| match message {
            Message::ReturnAddress { address, is_wait } => {
                let expected = if is_wait { BACK_FROM_WAIT } else { BACK };
                assert_eq!(address, Address(expected));
            }
            Message::Weights { .. } => {}
            Message::Began { call, graph, .. } => {
                log.push(format!("{call}: {:?} tokens", graph.tokens))
            }
            Message::Ended {
                call,
                duration_ns,
                experts,
                tokens,
            } => {
                let experts: Vec<_> = experts
                    .iter()
                    .map(|e| (&e.experts, &e.incomplete))
                    .collect();
                let text = tokens.map_or(String::new(), |tokens| format!(" of {tokens:?}"));
                let time = duration_ns.map_or("unknown time".to_owned(), |ns| ns.to_string());
                log.push(format!("{call} took {time}: {experts:?}{text}"));
            }
            Message::Lost {
                source: Source::Experts,
                count,
                ..
            } => log.push(format!("lost {count} expert lookups")),
            Message::Lost { count, .. } => log.push(format!("lost {count}")),
            other => panic!("{other:?}"),
        });
        for event in events {
            calls.handle_event(event);
        }
        drop(calls);
        log
    }

    #[test]
    fn graph_is_read_again_only_after_a_reset() {
        let graphs = vec![list(0), list(0)];
        let events = [
            begin(1),
            back(1),
            begin(2),
            back(2),
            reset(2),
            begin(3),
            back(3),
        ];
        let texts_after = |call| {
            [
                format!("{call}: Some(0) tokens"),
                format!("{call} took 0: []"),
            ]
        };
        assert_eq!(
            messages(graphs, &events),
            [texts_after(1), texts_after(2), texts_after(3)].concat()
        );
    }

    #[test]
    fn each_scheduler_of_a_context_keeps_its_graph() {
        let graphs = vec![list(1), list(2), list(3)];
        let events = [
            begin(1),
            back(1),
            on(SAME_CONTEXT, begin(2)),
            back(2),
            begin(3),
            back(3),
            on(SAME_CONTEXT, reset(3)),
            begin(4),
            back(4),
            on(SAME_CONTEXT, begin(5)),
            back(5),
        ];
        let mut log = messages(graphs, &events);
        log.retain(|line| line.ends_with("tokens"));
        let expected = [(1, 1), (2, 2), (3, 1), (4, 1), (5, 3)];
        let expected = expected.map(|(call, tokens)| format!("{call}: Some({tokens}) tokens"));
        assert_eq!(log, expected);
    }

    #[test]
    fn experts_of_all_tokens_are_merged() {
        let (first, second) = (raw(&[3, 70]), raw(&[99, 3, 0, 70]));
        let ids = |first, ids| {
            event(
                1,
                STACK - 64,
                EventKind::RowLookup(RowIds::new((5, NUMBERS), (2, 3, first), ids)),
            )
        };
        let events = [begin(1), ids(0, &first), ids(1, &second), back(1)];
        assert_eq!(
            messages(vec![list(3)], &events)[1],
            "1 took 0: [([0, 3, 70, 99], None)]"
        );
        // Looking up the same numbers again doesn't count as more tokens.
        let again = event(
            1,
            STACK,
            EventKind::RowLookup(RowIds::new((6, NUMBERS), (2, 3, 0), &second)),
        );
        let events = [begin(1), ids(0, &first), again, after_loss(1, back(1))];
        let lost = "1 took 0: [([3, 70], Some(Lost { events: 1 }))]";
        assert_eq!(messages(vec![list(3)], &events)[2], lost);
        // The program couldn't read the experts of the other tokens.
        let events = [begin(1), ids(0, &first), back(1)];
        let unreadable = r#"1 took 0: [([3, 70], Some(UnknownLayout("unreadable expert IDs")))]"#;
        assert_eq!(messages(vec![list(3)], &events)[1], unreadable);
    }

    /// The CPU divides the numbers of the router itself, or reads numbers that a GPU has divided.
    #[test]
    fn grouped_experts_can_be_used_several_times_by_a_token() {
        const UNDIVIDED: u64 = NUMBERS + 0x100;
        let mut graph = list(2).unwrap();
        let selection = &mut graph.selections[0];
        selection.is_grouped = true;
        selection.undivided_ids = Some((Address(UNDIVIDED), 2));
        // A token uses three of three experts, but some of them twice.
        (selection.experts, selection.used_per_token) = (3, 3);
        let used = |tensor, ids: [i32; 6]| {
            let ids = raw(&ids);
            let ids = EventKind::RowLookup(RowIds::new((5, tensor), (3, 2, 0), &ids));
            let events = [begin(1), event(1, STACK, ids), back(1)];
            messages(vec![Some(graph.clone())], &events).remove(1)
        };
        let expected = "1 took 0: [([0, 2], None)]";
        assert_eq!(used(UNDIVIDED, [0, 1, 5, 4, 5, 1]), expected);
        assert_eq!(used(NUMBERS, [0, 0, 2, 2, 2, 0]), expected);
        let invalid = r#"Some(UnknownLayout("invalid expert IDs"))"#;
        // The router chooses each of its experts at most once, and has only six.
        for ids in [[0, 0, 5, 4, 5, 1], [0, 1, 5, 4, 6, 1]] {
            let used = used(UNDIVIDED, ids);
            assert!(used.contains(invalid), "{used}");
        }
    }

    /// The scheduler can copy the expert IDs for operations on another device.
    #[test]
    fn copied_expert_ids_belong_to_the_same_selection() {
        const COPY: u64 = NUMBERS + 0x100;
        let mut graph = list(3).unwrap();
        graph.selections[0].ids.push(Address(COPY));
        let (first, second) = (raw(&[3, 70]), raw(&[99, 3, 0, 70]));
        let ids = |first, ids| {
            let ids = RowIds::new((5, COPY), (2, 3, first), ids);
            event(1, STACK - 64, EventKind::RowLookup(ids))
        };
        let events = [begin(1), ids(0, &first), ids(1, &second), back(1)];
        let expected = "1 took 0: [([0, 3, 70, 99], None)]";
        assert_eq!(messages(vec![Some(graph)], &events)[1], expected);
    }

    /// Without events, there is no reason to assume that the pass has used no experts.
    #[test]
    fn unknown_experts_have_a_reason() {
        let used = |lost_lookups, change: &dyn Fn(&mut Selection)| {
            let mut graph = list(300).unwrap();
            change(&mut graph.selections[0]);
            let events = [begin(1), after_loss(lost_lookups, back(1))];
            messages(vec![Some(graph)], &events).pop().unwrap()
        };
        let expected = |reason| format!("1 took 0: [([], Some({reason}))]");
        let lost = "Lost { events: 2 }";
        let not_looked_up = r#"EngineLacks("lookup of the expert IDs")"#;
        for (uses_gpu, is_traceable, without_loss, with_loss) in [
            // The CPU multiplies the experts.
            (false, true, not_looked_up, lost),
            // The engine uploads them, or a part of them if it doesn't look up the IDs before.
            (true, true, "ComputedOnGpu", lost),
            // They are in GPU memory. The loss belongs to another layer.
            (true, false, "ComputedOnGpu", "ComputedOnGpu"),
        ] {
            for (lost_lookups, reason) in [(0, without_loss), (1, with_loss)] {
                let used = used(lost_lookups, &|selection| {
                    (selection.uses_gpu, selection.is_traceable) = (uses_gpu, is_traceable);
                });
                assert_eq!(used, expected(reason), "{uses_gpu} {is_traceable}");
            }
        }
        let mut graph = list(300).unwrap();
        graph.skips_adapter_lookup = true;
        let without_logits = messages(vec![Some(graph)], &[begin(1), back(1)]);
        let reason = r#"EngineLacks("adapter lookup in passes without logits")"#;
        assert_eq!(without_logits[1], expected(reason));
        let without_shape = used(0, &|selection| selection.tokens = 0);
        let reason = r#"UnknownLayout("shape of the expert IDs")"#;
        assert_eq!(without_shape, expected(reason));
        let too_many = used(0, &|selection| selection.used_per_token = 33);
        let reason = r#"UnknownLayout("more than 32 experts per token")"#;
        assert_eq!(too_many, expected(reason));
    }

    /// The warm-up pass of older engines does this. The result is known without any event, also if a
    /// GPU computes the pass.
    #[test]
    fn all_experts_are_used_if_each_token_uses_all() {
        let mut graph = list(2).unwrap();
        let selection = &mut graph.selections[0];
        (selection.experts, selection.used_per_token) = (40, 40);
        (selection.uses_gpu, selection.is_traceable) = (true, false);
        let all: Vec<u32> = (0..40).collect();
        let expected = format!("1 took 0: [({all:?}, None)]");
        let log = messages(vec![Some(graph)], &[begin(1), back(1)]);
        assert_eq!(log[1], expected);
    }

    /// The program stops after a fixed number of tokens. That isn't a loss.
    #[test]
    fn long_pass_reports_how_many_tokens_were_traced() {
        let per_event = RowIds::tokens_per_event(2);
        let events = RowIds::MAX_TOKENS / per_event;
        let ids = raw(&[3, 70].repeat(per_event.try_into().unwrap()));
        let look_ups = (0..events).map(|i| {
            let shape = (2, 40_000, i * per_event);
            let ids = RowIds::new((5, NUMBERS), shape, &ids);
            event(1, STACK - 64, EventKind::RowLookup(ids))
        });
        let look_ups: Vec<_> = look_ups.collect();
        let used = |look_ups: &[Event<'_>], end| {
            let events = [&[begin(1)], look_ups, &[end]].concat();
            messages(vec![list(40_000)], &events).pop().unwrap()
        };
        let expected = |reason| format!("1 took 0: [([3, 70], Some({reason}))]");
        let long = "LongPass { traced: 16384 }";
        assert_eq!(used(&look_ups, back(1)), expected(long));
        let lost = "Lost { events: 1 }";
        assert_eq!(used(&look_ups[1..], after_loss(1, back(1))), expected(lost));
    }

    /// Lost expert events only affect the calls that were running, unlike lost events of the calls.
    #[test]
    fn lost_expert_lookups_are_reported_once() {
        let events = [
            begin(1),
            after_loss(2, back(1)),
            after_loss(2, begin(2)),
            after_loss(2, back(2)),
        ];
        let expected = [
            "1: Some(3) tokens",
            "lost 2 expert lookups",
            "1 took 0: [([], Some(Lost { events: 1 }))]",
            "2: Some(3) tokens",
            r#"2 took 0: [([], Some(EngineLacks("lookup of the expert IDs")))]"#,
        ];
        assert_eq!(messages(vec![list(3)], &events), expected);
    }

    /// Programs that run on several CPUs at the same time can send their events in a different order
    /// than they have read the counters.
    #[test]
    fn lower_count_in_a_later_event_is_not_a_loss() {
        let losses = |count| Event {
            lost_events: count,
            lost_lookups: count,
            ..reset(1)
        };
        let events = [losses(2), losses(1), losses(2), losses(3)];
        let once = ["lost 2 expert lookups", "lost 2"];
        let again = ["lost 1 expert lookups", "lost 1"];
        assert_eq!(messages(Vec::new(), &events), [once, again].concat());
    }

    /// Where the graph of `cached_experts` has copies of the slot maps of its first two layers.
    const SLOT_MAPS: [u64; 2] = [0x200, 0x300];

    /// Returns the experts of each layer that were in the expert cache, for a call with these slot
    /// maps. The model has three layers with four experts each, and every token uses two of them. The
    /// matrices in the cache have three slots. The cache isn't used for the last layer.
    fn cached_experts(has_cpu_share: bool, slot_maps: &[(u64, &[i32])]) -> Vec<Option<ExpertMask>> {
        let mut graph = list(1).unwrap();
        graph.selections[0].experts = 4;
        for slot_map in SLOT_MAPS.map(Address) {
            let cache = CacheUse::Lookup { slot_map, slots: 3 };
            let uncached = graph.selections.last().unwrap().clone();
            graph.selections.insert(0, Selection { cache, ..uncached });
        }
        graph.selections[..2].reverse();
        let mut cached = None;
        let expert_status = ExpertStatus::default();
        let mut calls = Calls::new(Answers(vec![Some(graph)]), &expert_status, |message| {
            if let Message::Ended { experts, .. } = message {
                cached = Some(experts.into_iter().map(|e| e.cached).collect());
            }
        });
        calls.handle_event(&begin(1));
        for (copy, slots) in slot_maps {
            let slots = raw(slots);
            let slot_map = EventKind::SlotMap(SlotMap::new(*copy, has_cpu_share, &slots));
            calls.handle_event(&event(1, STACK - 64, slot_map));
        }
        calls.handle_event(&back(1));
        drop(calls);
        cached.unwrap()
    }

    fn mask(experts: &[u32]) -> ExpertMask {
        experts.iter().copied().collect()
    }

    #[test]
    fn cached_experts_are_those_before_the_first_lookup() {
        let [first, second] = SLOT_MAPS;
        let slot_maps: [(u64, &[i32]); 4] = [
            (first, &[2, 3, 0, 3]),
            (second, &[3, 3, 3, 3]),
            (first, &[2, 1, 0, 3]),
            // Another input of the graph
            (0x400, &[0, 1, 2, 3]),
        ];
        let expected = [Some(mask(&[0, 2])), Some(mask(&[])), None];
        assert_eq!(cached_experts(false, &slot_maps), expected);
    }

    /// With `--moe-cache-cpu-share`, two of the three slots are zero slots.
    #[test]
    fn experts_in_zero_slots_are_not_cached() {
        let [first, second] = SLOT_MAPS;
        let slot_maps: [(u64, &[i32]); 2] = [(first, &[1, 0, 2, 1]), (second, &[1, 2, 1, 1])];
        let expected = [Some(mask(&[1])), Some(mask(&[])), None];
        assert_eq!(cached_experts(true, &slot_maps), expected);
    }

    /// If only the known layers were reported, the whole pass would seem to have found fewer experts in
    /// the cache.
    #[test]
    fn cached_experts_are_unknown_if_one_slot_map_is_missing_or_invalid() {
        let [first, second] = SLOT_MAPS;
        let valid: (u64, &[i32]) = (first, &[2, 3, 0, 3]);
        assert_eq!(cached_experts(false, &[valid]), [None, None, None]);
        let invalid: [&[i32]; 4] = [&[], &[3, 3, 3], &[3, -1, 3, 3], &[1, 3, 1, 3]];
        for invalid in invalid {
            let slot_maps = [valid, (second, invalid)];
            assert_eq!(cached_experts(false, &slot_maps), [None, None, None]);
        }
    }

    /// ik_llama.cpp reports one expert at a time, from any compute thread.
    #[test]
    fn expert_matrix_belongs_to_the_only_call_that_uses_it() {
        let expert = |thread, number, inputs| {
            let matrix = MATRICES + number * MATRIX_BYTES;
            let kind = EventKind::Expert { matrix, inputs };
            Event {
                thread,
                ..event(1, STACK - 64, kind)
            }
        };
        // Three tokens with two experts each. The last address is behind the last expert.
        let all = [expert(2, 70, 3), expert(3, 3, 2), expert(1, 99, 1)];
        let events = [&[begin(1)], &all[..], &[expert(1, 100, 1), back(1)]].concat();
        let expected = "1 took 0: [([3, 70, 99], None)]";
        assert_eq!(messages(vec![list(3)], &events)[1], expected);

        let events = [&[begin(1)], &all[..2], &[after_loss(1, back(1))]].concat();
        let lost = "1 took 0: [([3, 70], Some(Lost { events: 1 }))]";
        assert_eq!(messages(vec![list(3)], &events)[2], lost);

        // A GPU has multiplied the experts that are in its cache.
        let mut graph = list(3).unwrap();
        graph.selections[0].uses_gpu = true;
        let events = [&[begin(1)], &all[..2], &[back(1)]].concat();
        let on_gpu = "1 took 0: [([3, 70], Some(ComputedOnGpu))]";
        assert_eq!(messages(vec![Some(graph)], &events)[1], on_gpu);

        // Another thread runs the same model at the same time.
        let mut other = on(OTHER_CONTEXT, begin(2));
        other.thread = 9;
        let events = [&[begin(1), other], &all[..], &[back(2)]].concat();
        let unknown = "1 took 1000: [([], Some(Lost { events: 1 }))]";
        assert_eq!(messages(vec![list(3), list(3)], &events)[2], unknown);
    }

    /// The events contain one or two tokens, and only the first number of each token is used.
    #[test]
    fn token_ids_come_from_the_first_lookup() {
        const WORDS: u64 = 77;
        let graph = || {
            Some(Graph {
                token_ids: Some(Address(WORDS)),
                tokens: Some(3),
                ..Graph::default()
            })
        };
        let (one, two) = (raw(&[5]), raw(&[6, -1]));
        let ids = |look_up, first, id_list| {
            let record = if look_up == 9 { NUMBERS } else { WORDS };
            let ids = RowIds::new((look_up, record), (1, 3, first), id_list);
            event(1, STACK - 64, EventKind::RowLookup(ids))
        };
        let all = [ids(1, 0, &one), ids(1, 1, &two)];
        let text = format!("1 took 0: [] of [5, 6, {}]", u32::MAX);
        for (ids, expected) in [
            (all.to_vec(), text.as_str()),
            // The same IDs are used with a second embedding table, and another tensor is read with
            // different numbers.
            (
                [&all[..], &[ids(2, 0, &one), ids(9, 0, &two)]].concat(),
                &text,
            ),
            // Some events were lost, so there is no text.
            (vec![all[0]], "1 took 0: []"),
            (vec![all[1]], "1 took 0: []"),
            (Vec::new(), "1 took 0: []"),
        ] {
            let events = [vec![begin(1)], ids, vec![back(1)]].concat();
            assert_eq!(messages(vec![graph()], &events)[1], expected);
        }
    }

    #[test]
    fn invalid_expert_numbers_are_rejected() {
        for ids in [[100, 1], [-1, 1], [1, 1]] {
            let ids = raw(&ids);
            let experts = RowIds::new((5, NUMBERS), (2, 1, 0), &ids);
            let events = [
                begin(1),
                event(1, STACK, EventKind::RowLookup(experts)),
                back(1),
            ];
            assert!(messages(vec![list(1)], &events)[1].contains("([1], Some(UnknownLayout("));
        }
    }

    #[test]
    fn only_a_successful_return_ends_a_call() {
        // The call returns an error; the return address is reached without a return; the scheduler
        // is reset during the call.
        let failed = event(
            1,
            STACK + 8,
            EventKind::Return {
                address: BACK,
                status: -1,
                interval: 0,
            },
        );
        let other_way = event(
            1,
            STACK + 16,
            EventKind::Return {
                address: BACK,
                status: 0,
                interval: 0,
            },
        );
        for events in [
            vec![begin(1), failed],
            vec![begin(1), other_way],
            vec![begin(1), reset(1), back(1)],
        ] {
            let events = [vec![begin(0), back(0)], events].concat();
            assert_eq!(messages(vec![list(0)], &events)[2..], ["1: Some(0) tokens"]);
        }
        // An exception skips the end of call 1.
        let events = [begin(0), back(0), begin(1), begin(2), back(2)];
        let after_an_error = messages(vec![list(0)], &events);
        assert_eq!(
            after_an_error[2..],
            ["1: Some(0) tokens", "2: Some(0) tokens", "2 took 0: []"]
        );
    }

    /// The probe at the return address can only be attached after the first call has begun.
    #[test]
    fn missed_return_makes_only_the_time_unknown() {
        let ids = raw(&[3, 70, 99, 3, 0, 70]);
        let ids = EventKind::RowLookup(RowIds::new((5, NUMBERS), (2, 3, 0), &ids));
        let ids = event(1, STACK - 64, ids);
        for events in [
            &[begin(1), ids, begin(2), back(2)][..],
            &[begin(1), ids, reset(1), begin(2), back(2)],
        ] {
            let log = messages(vec![list(3); 2], events);
            let first = "1 took unknown time: [([0, 3, 70, 99], None)]";
            assert_eq!(log[..2], ["1: Some(3) tokens", first]);
            assert!(log[3].starts_with("2 took 0: "), "{log:?}");
        }
        // The lost lookup may have been one of this call.
        let log = messages(vec![list(3)], &[begin(1), after_loss(1, begin(2))]);
        let first = "1 took unknown time: [([], Some(Lost { events: 1 }))]";
        assert_eq!(log[1..3], ["lost 1 expert lookups", first]);
    }

    /// Two contexts are computing when tensortop is attached. Call 1 returns before the probe is
    /// attached, and call 2 after that.
    #[test]
    fn return_of_another_call_does_not_hide_a_missed_one() {
        let on_thread_2 = |event| Event {
            thread: 2,
            ..on(OTHER_CONTEXT, event)
        };
        let events = [
            begin(1),
            on_thread_2(begin(2)),
            on_thread_2(back(2)),
            begin(3),
            back(3),
        ];
        let expected = [
            "1: Some(0) tokens",
            "2: Some(0) tokens",
            "2 took 0: []",
            "1 took unknown time: []",
            "3: Some(0) tokens",
            "3 took 0: []",
        ];
        assert_eq!(messages(vec![list(0); 2], &events), expected);
    }

    #[test]
    fn state_is_discarded_after_lost_events() {
        let after = |event: Event<'static>| Event {
            lost_events: 3,
            ..event
        };
        let events = [begin(1), after(back(1)), after(begin(2)), after(back(2))];
        let log = messages(vec![list(0), list(0)], &events);
        assert_eq!(
            log[..3],
            ["1: Some(0) tokens", "lost 3", "2: Some(0) tokens"]
        );
        assert_eq!(log.len(), 4);
    }

    #[test]
    fn unreadable_graph_is_read_again_by_the_next_call() {
        let log = messages(vec![None, list(0)], &[begin(1), back(1), begin(2), back(2)]);
        assert_eq!(log[..2], ["lost 1", "2: Some(0) tokens"]);
    }

    fn list_on_gpu(tokens: u32) -> Option<Graph> {
        let ends_on_gpu = true;
        list(tokens).map(|graph| Graph {
            ends_on_gpu,
            ..graph
        })
    }

    /// Returns only the ends of the calls. All calls use the same graph.
    fn ends(graph: Option<Graph>, events: &[Event<'_>]) -> Vec<String> {
        let mut log = messages(vec![graph; 2], events);
        log.retain(|line| line.contains("took"));
        log
    }

    #[test]
    fn pass_on_the_gpu_ends_when_the_engine_has_waited() {
        let events = [
            // llama.cpp waits when it creates the context, so the GPU is idle.
            at(0, wait(0)),
            at(10, waited(0)),
            at(100, begin(1)),
            at(200, back(1)),
            at(210, wait(1)),
            at(1100, waited(1)),
            // Before it reads the logits, it waits again.
            at(1200, wait(1)),
            at(1210, waited(1)),
            at(1300, begin(2)),
            at(1400, back(2)),
            at(1410, wait(2)),
            at(3300, waited(2)),
        ];
        let expected = ["1 took 1000: []", "2 took 2000: []"];
        assert_eq!(ends(list_on_gpu(0), &events), expected);
        // If the CPU computes the last layer, the call has already waited for the GPU.
        let expected = ["1 took 100: []", "2 took 100: []"];
        assert_eq!(ends(list(0), &events), expected);
    }

    /// llama.cpp always waits for the main scheduler of the context, even if another one has computed
    /// the pass.
    #[test]
    fn pass_on_the_gpu_ends_after_a_wait_for_any_scheduler_of_its_context() {
        let ends_after_wait_for = |scheduler| {
            let events = [
                at(0, on(scheduler, wait(0))),
                at(10, waited(0)),
                at(100, begin(1)),
                at(200, back(1)),
                at(210, on(scheduler, wait(1))),
                at(1100, waited(1)),
            ];
            ends(list_on_gpu(0), &events)
        };
        assert_eq!(ends_after_wait_for(SAME_CONTEXT), ["1 took 1000: []"]);
        assert!(ends_after_wait_for(OTHER_CONTEXT).is_empty());
    }

    /// The parts of a long prompt.
    #[test]
    fn passes_without_a_wait_in_between_have_unknown_times() {
        let mut events = vec![wait(0), waited(0)];
        for call in 1..=3 {
            events.extend([begin(call), back(call), reset(call)]);
        }
        events.extend([wait(3), waited(3)]);
        events.extend([begin(4), back(4), wait(4), waited(4)]);
        let expected = [
            "1 took unknown time: []",
            "2 took unknown time: []",
            "3 took unknown time: []",
            "4 took 0: []",
        ];
        let mut graphs = vec![list_on_gpu(0); 4];
        let mut without_first_return = events.clone();
        without_first_return.remove(3);
        for events in [&events, &without_first_return] {
            let mut log = messages(graphs.clone(), events);
            log.retain(|line| line.contains("took"));
            assert_eq!(log, expected);
        }
        // The time of a pass that ends on the CPU is unknown as well if it begins behind them.
        graphs[2] = list(0);
        let mut log = messages(graphs, &events);
        log.retain(|line| line.contains("took"));
        assert_eq!(log, expected);
    }

    #[test]
    fn time_is_unknown_if_the_state_of_the_gpu_is_unknown() {
        let pass = |call| [begin(call), back(call), wait(call), waited(call)];
        // The probes were attached in the middle of a long prompt.
        let events = [pass(1), pass(2)].concat();
        let expected = ["1 took unknown time: []", "2 took 0: []"];
        assert_eq!(ends(list_on_gpu(0), &events), expected);
        // Events were lost.
        let mut events = [pass(1), pass(2), pass(3), pass(4)].concat();
        for event in &mut events[8..] {
            event.lost_events = 1;
        }
        let log = ends(list_on_gpu(0), &events);
        let times = ["unknown time", "0", "unknown time", "0"];
        let expected = (1..).zip(times);
        let expected: Vec<String> = expected.map(|(i, t)| format!("{i} took {t}: []")).collect();
        assert_eq!(log, expected);
    }

    /// The probe at the return address can only be attached after the first wait has begun.
    #[test]
    fn missed_end_of_a_wait_makes_only_this_time_unknown() {
        let before = [wait(0), waited(0), begin(1), back(1), wait(1)];
        let after = [begin(2), back(2), wait(2), waited(2)];
        let next: [&[Event<'_>]; 3] = [&[wait(1), waited(1)], &[reset(1)], &[]];
        for next in next {
            let events = [&before, next, &after].concat();
            let expected = ["1 took unknown time: []", "2 took 0: []"];
            assert_eq!(ends(list_on_gpu(0), &events), expected);
        }
    }

    /// For example, no token depends on the last draft pass of a request.
    #[test]
    fn pass_ends_after_a_second_if_the_engine_does_not_wait_for_it() {
        let ended = std::cell::RefCell::new(Vec::new());
        let expert_status = ExpertStatus::default();
        let graphs = Answers(vec![list_on_gpu(0), list(0), list_on_gpu(0)]);
        let mut calls = Calls::new(graphs, &expert_status, |message| {
            if let Message::Ended {
                call, duration_ns, ..
            } = message
            {
                ended.borrow_mut().push((call, duration_ns));
            }
        });
        let first = [wait(0), waited(0), begin(1), at(2000, back(1))];
        first.iter().for_each(|event| calls.handle_event(event));
        calls.end_unneeded_calls(2000 + UNNEEDED_AFTER_NS - 1);
        assert_eq!(*ended.borrow(), []);
        for _ in 0..2 {
            calls.end_unneeded_calls(2000 + UNNEEDED_AFTER_NS);
            assert_eq!(*ended.borrow(), [(1, None)]);
        }
        // The GPU could still have been busy when the next pass began, so its time is unknown,
        // although it ends on the CPU.
        let second = [reset(1), begin(2), back(2), reset(2)];
        second.iter().for_each(|event| calls.handle_event(event));
        assert_eq!(*ended.borrow(), [(1, None), (2, None)]);
        // A pass isn't over as long as the engine waits for it.
        let third = [begin(3), at(3010, back(3)), at(3020, wait(3))];
        third.iter().for_each(|event| calls.handle_event(event));
        calls.end_unneeded_calls(u64::MAX);
        assert_eq!(ended.borrow().len(), 2);
        calls.handle_event(&at(4000, waited(3)));
        assert_eq!(ended.borrow()[2..], [(3, Some(1000))]);
    }

    /// The GPU may have finished long before the engine waits for it.
    #[test]
    fn time_is_unknown_if_the_engine_waits_late() {
        let begins = [at(0, wait(0)), at(0, waited(0)), at(100, begin(1))];
        let waits = |from| [at(from, wait(1)), at(1100, waited(1))];
        for (gap, expected) in [(50, "1 took 1000: []"), (51, "1 took unknown time: []")] {
            let events = [&begins[..], &[at(200, back(1))], &waits(200 + gap)].concat();
            assert_eq!(ends(list_on_gpu(0), &events), [expected]);
            // If the return was missed, the call may have returned right after it began.
            let events = [&begins[..], &waits(100 + gap)].concat();
            assert_eq!(ends(list_on_gpu(0), &events), [expected]);
        }
    }

    /// Moves an event to this thread and scheduler, and to interval `now`. `new` is set if the
    /// event started that interval.
    fn move_event(
        (thread, scheduler): (u32, Scheduler),
        event: Event<'static>,
        now: u64,
        new: bool,
    ) -> Event<'static> {
        let mut event = on(scheduler, event);
        match &mut event.kind {
            EventKind::Begin {
                interval,
                ended_interval,
                ..
            } => (*interval, *ended_interval) = (now, new),
            EventKind::Return { interval, .. } => *interval = now,
            _ => {}
        }
        Event { thread, ..event }
    }

    /// Ends an interval after each group of events, starting with interval 0. Returns the calls of
    /// each interval, and whether there were unknown ones.
    fn interval_messages(
        graphs: Vec<Option<Graph>>,
        groups: &[Vec<Event<'static>>],
    ) -> Vec<(Vec<u64>, bool)> {
        let intervals = std::cell::RefCell::new(Vec::new());
        let expert_status = ExpertStatus::default();
        let mut calls = Calls::new(Answers(graphs), &expert_status, |message| {
            if let Message::Interval {
                calls,
                has_unknown_calls,
                ..
            } = message
            {
                intervals.borrow_mut().push((calls, has_unknown_calls));
            }
        });
        for (interval, events) in (0..).zip(groups) {
            events.iter().for_each(|event| calls.handle_event(event));
            let interval = PageInterval {
                number: interval,
                ..PageInterval::default()
            };
            calls.end_interval(interval, 0);
        }
        drop(calls);
        intervals.into_inner()
    }

    #[test]
    fn interval_is_assigned_to_the_calls_that_ran_in_it() {
        let (one, two) = ((1, SCHEDULER), (2, OTHER_CONTEXT));
        let groups = [
            // Call 1 runs from interval 0 to 1. The reader ended interval 0, not a new call.
            vec![move_event(one, begin(1), 0, false)],
            // Call 2 ends interval 1 and starts interval 2.
            vec![
                move_event(one, back(1), 1, false),
                move_event(one, begin(2), 2, true),
            ],
            // Call 3 shares interval 2. An exception skips its end, and then call 4 starts interval
            // 3.
            vec![
                move_event(two, begin(3), 2, false),
                move_event(two, begin(4), 3, true),
            ],
            vec![move_event(one, back(2), 3, false)],
            // The end of call 4 is skipped as well.
            vec![move_event(two, reset(4), 4, false)],
            vec![],
        ];
        let intervals = interval_messages(vec![list(0), list(0)], &groups);
        let ran: Vec<Vec<u64>> = intervals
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

    #[test]
    fn pass_on_the_gpu_keeps_its_intervals_until_the_engine_has_waited() {
        let (one, two) = ((1, SCHEDULER), (1, OTHER_CONTEXT));
        let groups = [
            vec![
                move_event(one, begin(1), 0, false),
                move_event(one, back(1), 0, false),
                move_event(one, wait(1), 0, false),
            ],
            vec![],
            vec![
                move_event(one, waited(1), 2, false),
                move_event(one, begin(2), 2, false),
                move_event(one, back(2), 2, false),
            ],
            // The engine doesn't wait, but computes something else on the same thread. The wait
            // comes too late to tell when the GPU has finished.
            vec![
                move_event(two, begin(3), 3, false),
                move_event(two, back(3), 3, false),
            ],
            vec![
                move_event(one, wait(2), 4, false),
                move_event(one, waited(2), 4, false),
            ],
            vec![],
        ];
        let graphs = || vec![list_on_gpu(0), list(0)];
        let calls = [vec![1], vec![1], vec![1, 2], vec![3], vec![], vec![]];
        let expected = calls.map(|calls| (calls, false));
        assert_eq!(interval_messages(graphs(), &groups), expected);
    }

    /// The probe for the end of the first call is attached too late, and the engine continues on
    /// another thread.
    #[test]
    fn call_ends_at_the_latest_when_its_context_starts_the_next_one() {
        let one = (1, SCHEDULER);
        let cases = [SCHEDULER, SAME_CONTEXT].map(|scheduler| (2, scheduler));
        for (two, is_reset) in cases
            .into_iter()
            .flat_map(|two| [(two, false), (two, true)])
        {
            let reset = is_reset.then(|| move_event(two, reset(1), 0, false));
            let next = move_event(two, begin(2), 1, true);
            let next = reset.into_iter().chain([next]).collect();
            let groups = [
                [vec![move_event(one, begin(1), 0, false)], next].concat(),
                vec![
                    move_event(two, back(2), 1, false),
                    move_event(two, begin(3), 2, true),
                ],
                vec![move_event(two, back(3), 2, false)],
            ];
            let intervals = interval_messages(vec![list(0), list(0)], &groups);
            assert_eq!(intervals, [1, 2, 3].map(|call| (vec![call], false)));
        }
    }

    #[test]
    fn interval_with_unknown_calls_is_marked() {
        let one = (1, SCHEDULER);
        // Events are lost between calls 2 and 5, including the end of call 2. It counts as running
        // until call 5 begins.
        let after = |event: Event<'static>| Event {
            lost_events: 3,
            ..event
        };
        let groups = [
            vec![
                move_event(one, begin(1), 0, false),
                move_event(one, back(1), 0, false),
            ],
            vec![move_event(one, begin(2), 1, false)],
            vec![after(move_event(one, reset(4), 3, false))],
            vec![
                after(move_event(one, begin(5), 3, false)),
                after(move_event(one, back(5), 4, false)),
            ],
            vec![after(move_event(one, begin(6), 5, true))],
        ];
        let intervals = interval_messages(vec![list(0), list(0), list(0)], &groups);
        let ran = [
            (vec![1], false),
            (vec![2], false),
            (vec![2], true),
            (vec![5], true),
            (vec![5], false),
        ];
        assert_eq!(intervals, ran);
        // The graph couldn't be read.
        let groups = [
            vec![
                move_event(one, begin(1), 0, false),
                move_event(one, back(1), 0, false),
            ],
            vec![],
        ];
        assert_eq!(
            interval_messages(vec![None], &groups),
            [(vec![1], true), (vec![], false)]
        );
        // No interval was collected for a long time.
        let many = (0..5000)
            .flat_map(|call| [begin(call), back(call)])
            .collect();
        let intervals = interval_messages(vec![list(0)], &[many, vec![]]);
        assert!(intervals[0].0.len() > 500 && intervals[0].1);
        assert_eq!(intervals[1], (vec![], false));
    }

    /// The reader ends an interval at least once a second, so a long pass spans several.
    #[test]
    fn running_pass_keeps_its_intervals_after_lost_events() {
        let elsewhere = EventKind::Return {
            address: BACK + 1,
            status: 0,
            interval: 1,
        };
        let after = Event {
            lost_events: 1,
            ..event(1, STACK, elsewhere)
        };
        let groups = [vec![begin(1)], vec![after], vec![], vec![]];
        let intervals = interval_messages(vec![list(1)], &groups);
        let others = [false, true, false, false];
        assert_eq!(intervals, others.map(|others| (vec![1], others)));
    }
}
