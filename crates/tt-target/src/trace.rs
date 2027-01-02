//! Attaches the eBPF programs to an engine and reports what they observe.
//!
//! Up to six threads share the work:
//!
//! - The reader receives the events, copies compute graphs out of the engine and collects page
//!   cache activity. It must copy a graph before the pass ends, even if the engine keeps all CPUs
//!   busy, so it runs with real-time priority and does nothing that can wait.
//! - The query thread checks which pages are resident. That can take a second for a large model.
//! - The search thread scans the engine's memory for tensors while the engine is idle.
//! - Another thread searches it for the paths of models that weren't found in another way.
//! - If the user has enabled it, a thread checks and clears accessed bits.
//! - The caller of [`Engine::trace`] does the rest: it attaches a probe to every new return
//!   address of the compute function and of the function that waits for the GPU, looks up tensors in
//!   the model file, polls the counters once a second, and passes the observations on.

use std::{
    cell::{Cell, RefCell},
    fs::{self, File},
    ops::ControlFlow,
    os::fd::AsFd,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

use tt_model::PageSize;
use tt_probe::{
    AttachedProbe, EngineLayout, EventBuffer, MappedFile, PageProbes, PageTables, Probe, Programs,
    ResetCounter, TokenIds, detach_all,
};
use tt_session::{Observation, Reason, Source, SourceState};

use crate::{
    Error, IdleReason,
    access_tracker::AccessTracker,
    accessed::AccessChecker,
    calls::{self, Calls, Message},
    counters::{OtherReads, process_counters},
    engine::{Engine, Ggml},
    expert_probe::{ExpertProbes, ExpertStatus},
    files::ModelOnDisk,
    ggml::{LLAMA_CPP, Layout, tensor},
    graph::{Graph, GraphReader, WeightChanges},
    memory::{Address, Process},
    model_search::find_models,
    probe_location::{self, ProbeLocation},
    query::{QueryRunner, RamResult},
    ram::RamTracker,
    reporter::{PageTracer, Reporter, disk_state},
    search::{MAX_SCAN_BYTES, Searcher},
    system::{self, EventFd, now_ns, wait},
};

/// Size of the ring buffer. A pass over 2,048 tokens of a model with 48 MoE layers produces 6 MB of
/// events, but the reader empties the buffer during the pass.
const BUFFER_BYTES: u32 = 4 << 20;
const SECOND: Duration = Duration::from_secs(1);
/// Interval between two reports of the page events while a model is being loaded. Otherwise it's
/// one second, unless a pass runs.
const LOADING_INTERVAL: Duration = Duration::from_millis(250);

/// Number of ZFS in `statfs`.
/// OpenZFS 2.4: include/sys/fs/zfs.h ZFS_SUPER_MAGIC
const ZFS: u64 = 0x2fc1_2fc1;

/// Stops [`Engine::trace`] from another thread or from a signal handler.
pub struct StopSignal(EventFd);

impl StopSignal {
    pub fn new() -> Result<StopSignal, Error> {
        EventFd::new()
            .map(StopSignal)
            .map_err(|error| Error::System(format!("cannot create an eventfd: {error}")))
    }

    pub fn trigger(&self) {
        self.0.signal();
    }

    /// Waits up to `longest` for a stop request. Returns whether there was one.
    pub fn wait(&self, longest: Duration) -> bool {
        // If waiting fails, we'd never notice a stop request, so stop right away.
        wait([self.0.as_fd()], Some(longest)).map_or(true, |[stopped]| stopped)
    }
}

/// Reads compute graphs out of the running engine.
struct LiveGraphs<'a> {
    /// `None` if the passes of this engine can't be traced. There are no compute calls then.
    reader: Option<GraphReader>,
    resets: Option<ResetCounter<'a>>,
}

impl calls::GraphSource for LiveGraphs<'_> {
    fn read(&mut self, at: Address, resets: u32) -> (Option<Graph>, WeightChanges) {
        // The probe counts a reset before the engine starts to overwrite the graph. If the counter
        // hasn't changed after copying the graph, the copy is intact.
        let whole = || {
            self.resets
                .is_some_and(|counter| counter.is_unchanged_since(resets))
        };
        let Some(reader) = &mut self.reader else {
            return (None, WeightChanges::default());
        };
        let (graph, changes) = reader.read(at, whole);
        (graph.ok(), changes)
    }
}

/// Rings the bell on drop, so that the waiting thread also notices an early return or a panic.
struct SignalOnDrop<'a>(&'a EventFd);

impl Drop for SignalOnDrop<'_> {
    fn drop(&mut self) {
        self.0.signal();
    }
}

/// Sets the flag on drop.
struct SetOnDrop<'a>(&'a AtomicBool);

impl Drop for SetOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

impl Engine {
    /// Traces the engine until it exits, `stop` is triggered or `report` returns `Break`. `report`
    /// is called for every observation. The first one is `Start`, once the probes are attached.
    /// Events from before the end are still reported afterwards, so `report` can be called again
    /// after it has returned `Break`.
    pub fn trace(
        self,
        stop: &StopSignal,
        report: impl FnMut(Observation) -> ControlFlow<()>,
    ) -> Result<(), Error> {
        self.trace_or_leave(stop, report, |_| ControlFlow::Continue(SECOND))
    }

    /// Like [`Engine::trace`], but the caller can also leave the engine, for example to trace another
    /// one. `leave` is called while the engine is idle, has no model or can't be traced further than
    /// its files. It either ends the trace or returns the delay until the next call. It may block
    /// for a while, because there is nothing else to do meanwhile.
    pub fn trace_or_leave(
        self,
        stop: &StopSignal,
        mut report: impl FnMut(Observation) -> ControlFlow<()>,
        leave: impl FnMut(IdleReason) -> ControlFlow<(), Duration>,
    ) -> Result<(), Error> {
        let wants_break = Cell::new(false);
        let report = |observation| {
            if report(observation).is_break() {
                wants_break.set(true);
            }
        };
        let offset = |bytes: usize| {
            u32::try_from(bytes)
                .map_err(|_| Error::UnknownLayout("field offset out of range".to_owned()))
        };
        // Without ggml, the programs that use this layout are loaded but never attached.
        let layout = self.ggml.as_ref().ok().map(|ggml| &ggml.layout);
        let variant = layout.map_or(&LLAMA_CPP, |layout| layout.variant);
        let operations = layout.map(|layout| &layout.operations);
        let tensor_distance = layout.map_or(0, Layout::tensor_distance);
        let n_backends = layout.and_then(|layout| layout.n_backends);
        let backends = layout.and_then(|layout| layout.backends);
        let layout = EngineLayout {
            sources: offset(variant.sources)?,
            sizes: offset(tensor::SIZES)?,
            strides: offset(tensor::STRIDES)?,
            data: offset(variant.data)?,
            name: offset(variant.name_at)?,
            tensor_distance: offset(tensor_distance)?,
            operation: offset(tensor::OPERATION)?,
            none: operations.map_or(0, |operations| operations.none),
            mul_mat_id: operations.map_or(0, |operations| operations.mul_mat_id),
            nodes: offset(variant.nodes)?,
            n_nodes: offset(variant.n_nodes)?,
            // If it's unknown, the program that uses it isn't attached.
            n_backends: offset(n_backends.unwrap_or(0))?,
            backends: backends.map(offset).transpose()?,
        };
        let text = match self.files.needs_vocabulary {
            true => TokenIds::Read,
            false => TokenIds::Ignore,
        };
        tt_probe::with_programs(layout, text, BUFFER_BYTES, |programs| {
            self.watch(programs, stop, &wants_break, report, leave)
        })?
    }

    fn watch(
        self,
        programs: &Programs<'_>,
        stop: &StopSignal,
        wants_break: &Cell<bool>,
        report: impl FnMut(Observation),
        mut leave: impl FnMut(IdleReason) -> ControlFlow<(), Duration>,
    ) -> Result<(), Error> {
        let mut start = self.session_start()?;
        let (experts, text) = (self.traces_experts, self.files.needs_vocabulary);
        let limitation = self.passes_error().map(limitation_reason);
        let disabled = (!experts).then_some(Reason::Disabled);
        let expert_status = ExpertStatus::new(limitation.clone().or(disabled));
        let rows_state = |is_wanted: bool| match expert_status.reason() {
            _ if !is_wanted => SourceState::Off,
            None => SourceState::Working,
            Some(reason) => SourceState::Unavailable(reason),
        };
        let variant = self.ggml.as_ref().ok().map(|ggml| ggml.layout.variant);
        // The probe on GET_ROWS provides the experts and the text. Others only provide the experts.
        let is_for_both = |(program, _): &(Probe, &str)| *program == Probe::RowLookup;
        let has_only_experts =
            variant.is_some_and(|variant| !variant.expert_probes.iter().any(is_for_both));
        let text_state = || match rows_state(text) {
            SourceState::Working if has_only_experts => {
                let function = LLAMA_CPP.expert_probes[0].1.to_owned();
                SourceState::Unavailable(Reason::EngineLacks(function))
            }
            state => state,
        };
        let Engine {
            process,
            pidfd: end,
            ggml,
            mut files,
            checks_accessed_bits,
            ..
        } = self;
        let page_bytes = start.page.bytes();
        let checker = checks_accessed_bits.then(|| {
            let page_tables = PageTables::load().map_err(|error| probe_error_reason(&error))?;
            AccessChecker::new(process, page_bytes, page_tables)
        });
        let accessed = match &checker {
            None => SourceState::Off,
            Some(Ok(_)) => SourceState::Working,
            Some(Err(reason)) => SourceState::Unavailable(reason.clone()),
        };
        let checker = checker.and_then(Result::ok);
        let pages = programs
            .page_probes(process.0, page_bytes)
            .and_then(|pages| {
                trace_page_cache(&pages, &mut files.models, page_bytes)?;
                // Page events can't be trusted without the number of lost ones.
                pages.lost_events()?;
                Ok(pages)
            });
        let (ram, disk) = match &pages {
            Err(error) => {
                let missing = SourceState::Unavailable(probe_error_reason(error));
                (missing.clone(), missing)
            }
            Ok(_) => (SourceState::Working, disk_state(&files.models)),
        };
        let pages = pages.ok();

        let create_eventfd = || {
            EventFd::new()
                .map_err(|error| Error::System(format!("cannot create an eventfd: {error}")))
        };
        let (wakeup, stop_event, answered) =
            (create_eventfd()?, create_eventfd()?, create_eventfd()?);
        let (message_sender, messages) = mpsc::channel();
        let (queries, query_receiver) = mpsc::channel();
        let (search, searches) = mpsc::channel();
        let (search_models, model_searches) = mpsc::channel();
        let (check, checks) = mpsc::channel();
        let (cancelled, is_loading) = (AtomicBool::new(false), AtomicBool::new(false));
        let (events, resets) = (programs.events()?, programs.resets());
        let tracer = pages.as_ref().map(|pages| FileTracer { pages, page_bytes });

        thread::scope(|scope| {
            // The reporter owns the senders for the threads that wait for requests. It has to be
            // dropped when this closure returns, even if that's early, or the scope would wait for
            // these threads forever.
            let mut reporter = Reporter::new(process, files, now_ns(), report);
            if ggml.is_ok() {
                reporter = reporter.with_search(search);
                reporter = reporter.with_model_search(search_models);
            }
            if let Some(tracer) = &tracer {
                reporter = reporter.with_ram(RamTracker::new(start.page, queries), tracer);
            }
            if checker.is_some() {
                let huge_page = system::huge_page_bytes().and_then(PageSize::new);
                let huge_page = huge_page.unwrap_or(start.page);
                let accesses = AccessTracker::new(start.page, huge_page, check);
                reporter = reporter.with_accessed_bits(accesses);
            }
            let new_reader = |ggml: &Ggml| GraphReader::new(process, ggml.layout.clone());
            let live = LiveGraphs {
                reader: ggml.as_ref().ok().map(new_reader),
                resets,
            };
            let send = {
                let wakeup = &wakeup;
                move |message| {
                    // Sending only fails during shutdown, when the receiver is gone.
                    let _ = message_sender.send(message);
                    wakeup.signal();
                }
            };
            let runner = pages.as_ref().map(|pages| {
                let (answered, send) = (&answered, send.clone());
                let runner = QueryRunner {
                    process,
                    pages,
                    page_bytes,
                    cancelled: &cancelled,
                };
                scope.spawn(move || {
                    for query in query_receiver {
                        let Some(result) = runner.run(&query) else {
                            continue;
                        };
                        let is_about_pages = matches!(result, RamResult::Pages(_));
                        send(Message::RamResult(result));
                        if is_about_pages {
                            answered.signal();
                        }
                    }
                })
            });
            let new_searcher = |ggml: &Ggml| Searcher {
                process,
                layout: ggml.layout.clone(),
                page_bytes,
                max_bytes: MAX_SCAN_BYTES,
                cancelled: &cancelled,
            };
            let searcher = ggml.as_ref().ok().map(|ggml| {
                let (send, searcher) = (send.clone(), new_searcher(ggml));
                scope.spawn(move || {
                    for request in searches {
                        if let Some(found) = searcher.search(request) {
                            send(Message::SearchResult(found));
                        }
                    }
                })
            });
            let model_searcher = ggml.as_ref().ok().map(|ggml| {
                let (send, searcher) = (send.clone(), new_searcher(ggml));
                scope.spawn(move || {
                    for known in model_searches {
                        send(Message::ModelsFound(find_models(&searcher, &known)));
                    }
                })
            });
            let checker = checker.map(|checker| {
                let send = send.clone();
                scope.spawn(move || {
                    checker.run(&checks, |result| send(Message::CheckResult(result)));
                })
            });
            let reader = scope.spawn({
                let (wakeup, eventfds, pages) = (&wakeup, [&stop_event, &answered], pages.as_ref());
                let (expert_status, is_loading) = (&expert_status, &is_loading);
                let other_reads = OtherReads::new(process, page_bytes);
                move || {
                    let _signal_on_drop = SignalOnDrop(wakeup);
                    let calls = Calls::new(live, expert_status, send);
                    read_events(&events, pages, eventfds, is_loading, calls, other_reads)
                }
            });
            let drop_signals = (SignalOnDrop(&stop_event), SetOnDrop(&cancelled));

            let started_as = auxiliary_vector(process);
            let attach = |program, location: &ProbeLocation| {
                let attached = location.attach(programs, program, process);
                attached.map_err(|error| match has_exited(process, &end) {
                    true => Error::ProcessExited,
                    false => error.into(),
                })
            };
            // Attach the reset probe first, because no reset may be missed after the first compute
            // call. The same is true for the probe on the wait for the GPU. It is optional, because
            // it only provides the time of the passes. The probes for the experts come next, so
            // that we see the experts of every call that we trace.
            let probe_locations = ggml.as_ref().ok().map(|ggml| &ggml.probe_locations);
            let on_reset = probe_locations.map(|all| attach(Probe::Reset, &all.reset));
            let on_reset = on_reset.transpose()?;
            let synchronize = probe_locations.and_then(|all| all.synchronize.as_ref());
            let on_wait = synchronize.and_then(|at| attach(Probe::Synchronize, at).ok());
            // These probes are optional. Passes can be traced without them.
            let attach_for_experts = |program, location: &ProbeLocation| {
                let probe = location.attach(programs, program, process);
                probe.map_err(|error| probe_error_reason(&error))
            };
            let mut on_experts = variant
                .filter(|_| experts)
                .map(|variant| ExpertProbes::new(process, variant, &expert_status));
            if let Some(probes) = &mut on_experts {
                let maps = process.mappings().unwrap_or_default();
                probes.update(&maps, attach_for_experts);
            }
            let on_compute = probe_locations.map(|all| attach(Probe::Compute, &all.compute));
            let on_compute = on_compute.transpose()?;
            let tensors = limitation.map_or(SourceState::Working, SourceState::Unavailable);
            start.sources = vec![
                (Source::Tensors, tensors.clone()),
                (Source::Experts, rows_state(experts)),
                (Source::Encoders, tensors),
                (Source::Ram, ram),
                (Source::Disk, disk),
                (Source::Accessed, accessed),
                (Source::Text, text_state()),
            ];
            // The first compute call tells us its return address, and we have to attach a probe
            // there before the call returns. Otherwise the time of this pass is unknown, which is
            // more likely without real-time priority.
            if on_compute.is_some() {
                let _ = system::set_realtime(true);
            }
            reporter.start(start, now_ns());

            let mut returns: Vec<AttachedProbe> = Vec::new();
            let mut next = Instant::now();
            let (mut next_counters, mut next_query) = (next, next);
            let ended = 'following: loop {
                if wants_break.get() {
                    break false;
                }
                let files = [end.as_fd(), stop.0.as_fd(), wakeup.as_fd()];
                let first = next.min(next_counters).min(next_query);
                let longest = first.saturating_duration_since(Instant::now());
                let [ended, stopped, was_woken] = wait(files, Some(longest))
                    .map_err(|error| Error::System(format!("poll failed: {error}")))?;
                // Messages that are still queued are handled after the probes are detached.
                if ended || stopped || reader.is_finished() {
                    break ended;
                }
                if was_woken {
                    wakeup.clear();
                    for message in messages.try_iter() {
                        let Message::ReturnAddress { address, is_wait } = message else {
                            reporter.handle(message, now_ns());
                            continue;
                        };
                        let found = return_probe(process, address);
                        match found.and_then(|location| attach(Probe::Return, &location)) {
                            Ok(probe) => returns.push(probe),
                            // Only the time of the passes is unknown then.
                            Err(_) if is_wait => continue,
                            Err(_) if has_exited(process, &end) => break 'following true,
                            Err(error) => return Err(error),
                        }
                        let _ = system::set_realtime(false);
                    }
                }
                // This check can take a while if it finds a new model, so the queued messages are
                // handled first.
                if Instant::now() >= next_counters {
                    let pause = reporter.poll(now_ns);
                    is_loading.store(reporter.is_loading(), Ordering::Relaxed);
                    next_counters = Instant::now() + pause;
                    let probes = on_experts.as_mut();
                    let maps = reporter.maps();
                    if probes.is_some_and(|probes| probes.update(maps, attach_for_experts)) {
                        let at = reporter.time(now_ns());
                        let states = [
                            (Source::Experts, rows_state(experts)),
                            (Source::Text, text_state()),
                        ];
                        let is_wanted =
                            |(_, state): &(Source, SourceState)| *state != SourceState::Off;
                        for (source, state) in states.into_iter().filter(is_wanted) {
                            reporter.report(Observation::SourceChanged { source, state, at });
                        }
                    }
                }
                if Instant::now() >= next_query {
                    let idle_reason = match (reporter.idle_reason(now_ns()), &ggml) {
                        (reason, Ok(_)) => reason,
                        (reason, Err(_)) => Some(IdleReason::NoPasses {
                            has_model: reason != Some(IdleReason::NoModel),
                        }),
                    };
                    let pause = match idle_reason.map(&mut leave) {
                        Some(ControlFlow::Break(())) => break false,
                        Some(ControlFlow::Continue(pause)) => pause,
                        None => SECOND / 4,
                    };
                    next_query = Instant::now() + pause;
                }
                if Instant::now() >= next {
                    next += SECOND;
                    if has_called_exec(started_as.as_deref(), process) {
                        break true;
                    }
                    let now = now_ns();
                    if let Some(counters) = process_counters(process, reporter.time(now)) {
                        let swap_bytes = counters.swap_bytes;
                        reporter.report(Observation::Counters(counters));
                        let lost_events = pages.as_ref().and_then(|pages| pages.lost_events().ok());
                        reporter.tick(lost_events.unwrap_or(0), swap_bytes, now);
                    }
                }
            };

            let on_experts = on_experts.into_iter().flat_map(ExpertProbes::into_probes);
            let others = on_reset.into_iter().chain(on_wait).chain(returns);
            if ended {
                // The engine is gone, so all probes can be detached at the same time.
                let pages = pages.as_ref().map(PageProbes::take_probes);
                let all = on_compute.into_iter().chain(others).chain(on_experts);
                detach_all(all.chain(pages.unwrap_or_default()));
            } else {
                // Detach the probe at the start of a compute call first. Otherwise a call could
                // start whose end we'd miss. The probes for the experts come last, because a pass
                // whose end is reported must have all of its experts.
                detach_all(on_compute);
                detach_all(others);
                detach_all(on_experts);
            }
            drop(drop_signals);
            reporter.close_channels();
            let _ = system::set_realtime(false);
            let read = reader
                .join()
                .map_err(|_| Error::System("the event reader crashed".to_owned()));
            let query_result = runner.map_or(Ok(()), |runner| runner.join());
            query_result.map_err(|_| Error::System("the page query thread crashed".to_owned()))?;
            for searcher in [searcher, model_searcher].into_iter().flatten() {
                let crashed = |_| Error::System("a memory search thread crashed".to_owned());
                searcher.join().map_err(crashed)?;
            }
            let check_result = checker.map_or(Ok(()), |checker| checker.join());
            check_result
                .map_err(|_| Error::System("the thread for accessed bits crashed".to_owned()))?;
            for message in messages.try_iter() {
                reporter.handle(message, now_ns());
            }
            if let Some(Ok(lost_events)) = pages.as_ref().map(PageProbes::lost_events) {
                reporter.report_lost_pages(lost_events, now_ns());
            }
            // Events can also be lost after the last one that we received, so check the total.
            let (lost_events, lost_lookups) = read??;
            let counts = programs.counts();
            for (source, total, reported) in [
                (Source::Tensors, counts.lost, lost_events),
                (Source::Experts, counts.lost_lookups, lost_lookups),
            ] {
                let count = total.saturating_sub(u64::from(reported));
                if count > 0 {
                    let at = reporter.time(now_ns());
                    reporter.report(Observation::Lost { source, count, at });
                }
            }
            if ended {
                let at = reporter.time(now_ns());
                reporter.report(Observation::TargetExited { at });
            }
            Ok(())
        })
    }
}

/// Traces the page cache events of models that are found during the trace.
struct FileTracer<'a> {
    pages: &'a PageProbes,
    page_bytes: u64,
}

impl PageTracer for FileTracer<'_> {
    fn add(&self, models: &mut [ModelOnDisk]) -> Result<u64, Reason> {
        trace_page_cache(self.pages, models, self.page_bytes)
            .map_err(|error| probe_error_reason(&error))
    }

    fn remove(&self, model: &ModelOnDisk) {
        // If this fails, events of the next file with this inode are still recorded, but they are
        // ignored.
        let _ = self.pages.remove_files(model.traced_files.clone());
    }
}

/// Starts tracing the page cache events of these models and sets their read-ahead size. Returns the
/// time from which on no event is missed. If `models` is empty, this does nothing, so success
/// doesn't show that tracing works.
fn trace_page_cache(
    pages: &PageProbes,
    models: &mut [ModelOnDisk],
    page_bytes: u64,
) -> Result<u64, tt_probe::Error> {
    if models.is_empty() {
        return Ok(now_ns());
    }
    let mut first = None;
    // The same file can't be added twice at once, so the models in a llamafile are added one by one.
    // They are next to each other in the list.
    for models in models.chunk_by(|a, b| !a.shares_file_with(b)) {
        let mapped = models.iter().flat_map(|model| model.mappings(page_bytes));
        let mapped: Vec<MappedFile> = mapped.collect();
        let files = pages.add_files(&mapped)?;
        first.get_or_insert(files.start);
    }
    let mut first = first.unwrap_or_default();
    let since_ns = now_ns();
    for model in models {
        let own = first..first + model.mappings(page_bytes).count();
        first = own.end;
        model.traced_files = own.clone();
        let mut file_systems = own.clone().map(|file| pages.file_system(file));
        model.is_on_zfs = file_systems.any(|found| found == Some(ZFS));
        let most_pages = own.filter_map(|file| pages.read_ahead_pages(file)).max();
        model.read_ahead_bytes = most_pages.map(|pages| pages * page_bytes);
    }
    Ok(since_ns)
}

/// Returns whether the engine has exited or is exiting. Attaching a probe can fail shortly before
/// the kernel reports the exit.
fn has_exited(process: Process, end: &File) -> bool {
    let exited = wait([end.as_fd()], Some(SECOND)).is_ok_and(|[exited]| exited);
    // The kernel frees the memory before it reports the exit, which takes a while for a large
    // engine.
    exited || process.mappings().map_or(true, |maps| maps.is_empty())
}

/// Converts the error of an engine whose passes can't be traced.
fn limitation_reason(error: &Error) -> Reason {
    match error {
        Error::UnknownLayout(check) => Reason::UnknownLayout(check.clone()),
        error => Reason::UnsupportedEngine(error.to_string()),
    }
}

/// Converts a probe error to the reason why a source is unavailable.
pub fn probe_error_reason(error: &tt_probe::Error) -> Reason {
    match error {
        tt_probe::Error::PermissionDenied => Reason::NeedsRoot,
        tt_probe::Error::Rejected {
            subject, reason, ..
        } => Reason::KernelRejected(format!("{subject}: {reason}")),
        timeout @ tt_probe::Error::Timeout(_) => {
            Reason::KernelRejected(format!("a query of the page cache: {timeout}"))
        }
    }
}

/// Returns the auxiliary vector that the kernel passed to the program at startup. It contains
/// randomized addresses, so it changes with every `exec`.
/// KERNEL(7.0, 7.4): fs/binfmt_elf.c create_elf_tables
fn auxiliary_vector(process: Process) -> Option<Vec<u8>> {
    fs::read(process.file("auxv")).ok()
}

/// Returns whether the process has called `exec` since `before` was read. The PID stays the same,
/// so no exit is reported, but the engine is gone.
fn has_called_exec(before: Option<&[u8]>, process: Process) -> bool {
    // The auxiliary vector of an exiting process is empty.
    let now = auxiliary_vector(process).filter(|now| !now.is_empty());
    now.is_some_and(|now| before.is_some_and(|before| before != now))
}

fn return_probe(process: Process, address: Address) -> Result<ProbeLocation, Error> {
    let maps = process
        .mappings()
        .map_err(|error| Error::System(format!("cannot read its memory map: {error}")))?;
    probe_location::return_address(process, &maps, address).map_err(Error::NoProbeLocation)
}

/// Reads events until `stop_event` rings, and once more after that. `answered` rings when a page
/// query has finished, and then all intervals that have begun must be collected. Returns the numbers
/// of lost events and of lost expert lookups that have been reported.
fn read_events<L: calls::GraphSource>(
    events: &EventBuffer,
    pages: Option<&PageProbes>,
    [stop_event, answered]: [&EventFd; 2],
    is_loading: &AtomicBool,
    calls: Calls<'_, L, impl FnMut(Message)>,
    mut other_reads: OtherReads,
) -> Result<(u32, u32), Error> {
    // Without real-time priority, some graphs are overwritten before we can copy them. They are
    // counted as lost.
    let _ = system::set_realtime(true);
    let calls = RefCell::new(calls);
    let reader = events.reader(|event| calls.borrow_mut().handle_event(&event))?;
    // Read the events first, because the engine overwrites its graphs. Intervals wait until they
    // are collected.
    let mut take_interval = || -> Result<bool, Error> {
        reader.read()?;
        let Some(pages) = pages else {
            return Ok(false);
        };
        let interval = reader.take_interval(pages)?;
        let is_over = interval.is_some();
        if let Some(interval) = interval {
            let other_bytes = other_reads.update(&interval, pages);
            calls.borrow_mut().end_interval(interval, other_bytes);
        }
        Ok(is_over)
    };
    let mut last = Instant::now();
    loop {
        // A new compute call ends the current interval. If there is none for some time, we end it
        // here.
        let limit = match is_loading.load(Ordering::Relaxed) {
            true => LOADING_INTERVAL,
            false => SECOND,
        };
        let rest = limit.saturating_sub(last.elapsed());
        // Changes of `is_loading` don't wake this thread, so check it more often.
        let longest = pages.map_or(SECOND, |_| rest.min(LOADING_INTERVAL));
        let files = [events.as_fd(), stop_event.as_fd(), answered.as_fd()];
        let [_, stopped, wanted] = wait(files, Some(longest)).unwrap_or([false, true, false]);
        // Events that arrive after this may not be read below.
        let read_ns = now_ns();
        if take_interval()? {
            last = Instant::now();
        }
        calls.borrow_mut().end_unneeded_calls(read_ns);
        if let Some(pages) = pages
            && (stopped || wanted || last.elapsed() >= limit)
        {
            pages.end_interval(now_ns());
            take_interval()?;
            last = Instant::now();
        }
        if wanted {
            answered.clear();
            calls.borrow_mut().flush_intervals();
        }
        if stopped {
            break;
        }
    }
    drop(reader);
    let calls = calls.into_inner();
    Ok((calls.lost_events, calls.lost_lookups))
}

#[cfg(test)]
mod tests {
    use std::{
        io::{Read, Write},
        process::{Command, Stdio},
    };

    use super::*;

    #[test]
    fn reason_contains_the_kernel_error() {
        let refused = tt_probe::Error::Rejected {
            subject: "the page cache programs",
            reason: "Permission denied (os error 13)".to_owned(),
            log: "many lines".to_owned(),
        };
        let whole = "the page cache programs: Permission denied (os error 13)";
        assert_eq!(
            probe_error_reason(&refused),
            Reason::KernelRejected(whole.to_owned())
        );
        assert_eq!(
            probe_error_reason(&tt_probe::Error::PermissionDenied),
            Reason::NeedsRoot
        );
    }

    #[test]
    fn exec_in_the_traced_process_is_detected() {
        let mut child = Command::new("sh")
            .args(["-c", "echo; read line; exec sleep 60"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let process = Process(i32::try_from(child.id()).unwrap());
        // Once there is output, the `exec` that started the shell is over.
        let mut buffer = [0];
        child
            .stdout
            .as_mut()
            .unwrap()
            .read_exact(&mut buffer)
            .unwrap();
        let before = auxiliary_vector(process);
        assert!(!has_called_exec(before.as_deref(), process));
        child.stdin.take().unwrap().write_all(b"\n").unwrap();
        while !has_called_exec(before.as_deref(), process) {
            thread::sleep(Duration::from_millis(1));
        }
        // An exit isn't reported as an `exec`.
        child.kill().unwrap();
        while !fs::read(process.file("auxv"))
            .unwrap_or_default()
            .is_empty()
        {
            thread::sleep(Duration::from_millis(1));
        }
        assert!(!has_called_exec(before.as_deref(), process));
        child.wait().unwrap();
        assert!(!has_called_exec(before.as_deref(), process));
    }
}
