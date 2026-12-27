//! Attaches the eBPF programs to an engine and reports what they observe.
//!
//! Four threads share the work:
//!
//! - The reader receives the events, copies compute graphs out of the engine and collects page
//!   cache activity. It must copy a graph before the pass ends, even if the engine keeps all CPUs
//!   busy, so it runs with real-time priority and does nothing that can wait.
//! - The asker queries which pages are resident. That can take a second for a large model.
//! - The searcher scans the engine's memory for tensors while the engine is idle.
//! - The caller of [`Engine::follow`] does the rest: it attaches a probe to every new return
//!   address of the compute function, looks up tensors in the model file, polls the counters once a
//!   second, and passes the observations on.

use std::{
    cell::{Cell, RefCell},
    fs::{self, File},
    iter,
    ops::ControlFlow,
    os::fd::AsFd,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

use tt_probe::{
    Attached, Events, Fields, Loaded, MappedFile, Pages, Program, Resets, Text, take_out,
};
use tt_session::{Observation, Reason, Source, SourceState};

use crate::{
    Error, Rest,
    ask::{Answer, Asker},
    calls::{self, Calls, Message},
    counters::{Elsewhere, alive},
    engine::Engine,
    files::OnDisk,
    ggml::tensor,
    list::{List, Lists, News},
    memory::{Address, Process},
    place::{self, Place},
    ram::Ram,
    rows::{Rows, Unseen},
    search::Searcher,
    story::{Story, state_of_disk},
    system::{self, Bell, now_ns, wait},
};

/// Size of the ring buffer. A pass over 2,048 tokens of a model with 48 MoE layers produces 6 MB of
/// events, but the reader empties the buffer during the pass.
const ROOM_BYTES: u32 = 4 << 20;
const SECOND: Duration = Duration::from_secs(1);

/// Stops [`Engine::follow`] from another thread or from a signal handler.
pub struct Stop(Bell);

impl Stop {
    pub fn new() -> Result<Stop, Error> {
        Bell::new()
            .map(Stop)
            .map_err(|why| Error::System(format!("cannot create an eventfd: {why}")))
    }

    pub fn now(&self) {
        self.0.ring();
    }

    /// Waits up to `longest` for a stop request. Returns whether there was one.
    pub fn wait(&self, longest: Duration) -> bool {
        // If waiting fails, we'd never notice a stop request, so stop right away.
        wait([self.0.as_fd()], Some(longest)).map_or(true, |[stopped]| stopped)
    }
}

/// Reads compute graphs out of the running engine.
struct Live<'a> {
    lists: Lists,
    resets: Option<Resets<'a>>,
}

impl calls::Lists for Live<'_> {
    fn read(&mut self, at: Address, resets: u32) -> (Option<List>, News) {
        // The probe counts a reset before the engine starts to overwrite the graph. If the counter
        // hasn't changed after copying the graph, the copy is intact.
        let whole = || self.resets.is_some_and(|counter| counter.still(resets));
        let (list, news) = self.lists.read(at, whole);
        (list.ok(), news)
    }
}

/// Rings the bell on drop, so that the waiting thread also notices an early return or a panic.
struct RingAtEnd<'a>(&'a Bell);

impl Drop for RingAtEnd<'_> {
    fn drop(&mut self) {
        self.0.ring();
    }
}

/// Sets the flag on drop.
struct SetAtEnd<'a>(&'a AtomicBool);

impl Drop for SetAtEnd<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

impl Engine {
    /// Traces the engine until it exits, `stop` is triggered or `tell` returns `Break`. `tell` is
    /// called for every observation. The first one is `Start`, once the probes are attached. Events
    /// from before the end are still reported afterwards, so `tell` can be called again after it
    /// has returned `Break`.
    pub fn follow(
        self,
        stop: &Stop,
        tell: impl FnMut(Observation) -> ControlFlow<()>,
    ) -> Result<(), Error> {
        self.follow_or_leave(stop, tell, |_| ControlFlow::Continue(SECOND))
    }

    /// Like [`Engine::follow`], but the caller can also leave an idle engine, for example to trace
    /// another one. `leave` is called while the engine is idle or has no model. It either ends the
    /// trace or returns the delay until the next call. It may block for a while, because there is
    /// nothing else to do meanwhile.
    pub fn follow_or_leave(
        self,
        stop: &Stop,
        mut tell: impl FnMut(Observation) -> ControlFlow<()>,
        leave: impl FnMut(Rest) -> ControlFlow<(), Duration>,
    ) -> Result<(), Error> {
        let enough = Cell::new(false);
        let tell = |observation| {
            if tell(observation).is_break() {
                enough.set(true);
            }
        };
        let offset = |bytes: usize| {
            u32::try_from(bytes)
                .map_err(|_| Error::UnknownLayout("field offset out of range".to_owned()))
        };
        let fields = Fields {
            sources: offset(tensor::SOURCES)?,
            sizes: offset(tensor::SIZES)?,
            strides: offset(tensor::STRIDES)?,
            data: offset(tensor::DATA)?,
        };
        let text = match self.files.reads_words {
            true => Text::Read,
            false => Text::Unread,
        };
        tt_probe::with(fields, text, ROOM_BYTES, |programs| {
            self.watch(programs, stop, &enough, tell, leave)
        })?
    }

    fn watch(
        self,
        programs: &Loaded<'_>,
        stop: &Stop,
        enough: &Cell<bool>,
        tell: impl FnMut(Observation),
        mut leave: impl FnMut(Rest) -> ControlFlow<(), Duration>,
    ) -> Result<(), Error> {
        let mut start = self.start()?;
        let (experts, text) = (self.experts, self.files.reads_words);
        let unseen = Unseen::because((!experts).then_some(Reason::NotAsked));
        // The same probe provides the experts and the text.
        let rows_state = |is_wanted: bool| match unseen.why() {
            _ if !is_wanted => SourceState::Off,
            None => SourceState::Working,
            Some(why) => SourceState::Missing(why),
        };
        let Engine {
            process,
            end,
            layout,
            places,
            mut files,
            ..
        } = self;
        let page_bytes = start.page.bytes();
        let pages = programs.pages(process.0).and_then(|pages| {
            follow_pages(&pages, &mut files.found, page_bytes)?;
            // Page events can't be trusted without the number of lost ones.
            pages.missed()?;
            Ok(pages)
        });
        let (ram, disk) = match &pages {
            Err(why) => {
                let missing = SourceState::Missing(why_not(why));
                (missing.clone(), missing)
            }
            Ok(_) => (SourceState::Working, state_of_disk(&files.found)),
        };
        let pages = pages.ok();

        let bell =
            || Bell::new().map_err(|why| Error::System(format!("cannot create an eventfd: {why}")));
        let (news, done, answered) = (bell()?, bell()?, bell()?);
        let (to_here, messages) = mpsc::channel();
        let (ask, questions) = mpsc::channel();
        let (search, searches) = mpsc::channel();
        let leaving = AtomicBool::new(false);
        let (events, resets) = (programs.events()?, programs.resets());
        let follow_later = pages.as_ref().map(|pages| {
            move |models: &mut [OnDisk]| {
                follow_pages(pages, models, page_bytes).map_err(|why| why_not(&why))
            }
        });

        thread::scope(|scope| {
            // The story owns the senders for the asker and searcher threads. It has to be dropped
            // when this closure returns, even if that's early, or the scope would wait for these
            // threads forever.
            let mut story = Story::new(process, files, now_ns(), tell).searching(search);
            if let Some(follow) = &follow_later {
                story = story.watching(Ram::new(start.page, ask), follow);
            }
            let live = Live {
                lists: Lists::new(process, layout.clone()),
                resets,
            };
            let send = {
                let news = &news;
                move |message| {
                    // Sending only fails during shutdown, when the receiver is gone.
                    let _ = to_here.send(message);
                    news.ring();
                }
            };
            let asker = pages.as_ref().map(|pages| {
                let (answered, send) = (&answered, send.clone());
                let asker = Asker {
                    process,
                    pages,
                    page_bytes,
                    leaving: &leaving,
                };
                scope.spawn(move || {
                    for question in questions {
                        let Some(answer) = asker.answer(&question) else {
                            continue;
                        };
                        let is_about_pages = matches!(answer, Answer::Pages(_));
                        send(Message::Answer(answer));
                        if is_about_pages {
                            answered.ring();
                        }
                    }
                })
            });
            let searcher = scope.spawn({
                let send = send.clone();
                let searcher = Searcher {
                    process,
                    layout,
                    page_bytes,
                    leaving: &leaving,
                };
                move || {
                    for request in searches {
                        if let Some(found) = searcher.search(request) {
                            send(Message::Found(found));
                        }
                    }
                }
            });
            let reader = scope.spawn({
                let (news, bells, pages) = (&news, [&done, &answered], pages.as_ref());
                let unseen = &unseen;
                let elsewhere = Elsewhere::new(process, page_bytes);
                move || {
                    let _at_the_end = RingAtEnd(news);
                    let calls = Calls::new(live, unseen, send);
                    read(&events, pages, bells, calls, elsewhere)
                }
            });
            let at_the_end = (RingAtEnd(&done), SetAtEnd(&leaving));

            let started_as = started_as(process);
            let attach = |program, place: &Place| {
                let attached = programs.attach(program, process.0, &place.file, place.offset);
                attached.map_err(|why| match is_over(process, &end) {
                    true => Error::Ended,
                    false => why.into(),
                })
            };
            // Attach the reset probe first, because no reset may be missed after the first compute
            // call. The row lookup probe comes next, so that we see the experts of every call that
            // we trace.
            let on_reset = attach(Program::Reset, &places.reset)?;
            // This probe is optional. Passes can be traced without it.
            let attach_rows = |place: &Place| {
                let probe =
                    programs.attach(Program::RowLookUp, process.0, &place.file, place.offset);
                probe.map_err(|why| why_not(&why))
            };
            let mut rows = experts.then(|| Rows::new(process, &unseen));
            if let Some(rows) = &mut rows {
                rows.follow(&process.mappings().unwrap_or_default(), attach_rows);
            }
            let on_compute = attach(Program::Compute, &places.compute)?;
            start.sources = vec![
                (Source::Tensors, SourceState::Working),
                (Source::Experts, rows_state(experts)),
                (Source::Ram, ram),
                (Source::Disk, disk),
                (Source::Text, rows_state(text)),
            ];
            // The first compute call tells us its return address, and we have to attach a probe
            // there before the call returns. Without real-time priority we may miss the end of this
            // one call.
            let _ = system::go_first(true);
            story.begin(start, now_ns());

            let mut returns: Vec<Attached> = Vec::new();
            let mut next = Instant::now();
            let (mut next_look, mut next_question) = (next, next);
            let ended = 'following: loop {
                if enough.get() {
                    break false;
                }
                let files = [end.as_fd(), stop.0.as_fd(), news.as_fd()];
                let first = next.min(next_look).min(next_question);
                let longest = first.saturating_duration_since(Instant::now());
                let [ended, stopped, rung] = wait(files, Some(longest))
                    .map_err(|why| Error::System(format!("poll failed: {why}")))?;
                // Messages that are still queued are handled after the probes are detached.
                if ended || stopped || reader.is_finished() {
                    break ended;
                }
                if rung {
                    news.quiet();
                    for message in messages.try_iter() {
                        let Message::ReturnsTo(address) = message else {
                            story.take(message, now_ns());
                            continue;
                        };
                        let place = place_of_return(process, address);
                        match place.and_then(|place| attach(Program::Return, &place)) {
                            Ok(probe) => returns.push(probe),
                            Err(_) if is_over(process, &end) => break 'following true,
                            Err(why) => return Err(why),
                        }
                        let _ = system::go_first(false);
                    }
                }
                // This check can take a while if it finds a new model, so the queued messages are
                // handled first.
                if Instant::now() >= next_look {
                    let pause = story.look(now_ns);
                    next_look = Instant::now() + pause;
                    let rows = rows.as_mut();
                    if rows.is_some_and(|rows| rows.follow(story.maps(), attach_rows)) {
                        let at = story.time(now_ns());
                        let sources = [(Source::Experts, experts), (Source::Text, text)];
                        for (source, _) in sources.into_iter().filter(|(_, wanted)| *wanted) {
                            let state = rows_state(true);
                            story.tell(Observation::SourceChanged { source, state, at });
                        }
                    }
                }
                if Instant::now() >= next_question {
                    let pause = match story.rest(now_ns()).map(&mut leave) {
                        Some(ControlFlow::Break(())) => break false,
                        Some(ControlFlow::Continue(pause)) => pause,
                        None => SECOND / 4,
                    };
                    next_question = Instant::now() + pause;
                }
                if Instant::now() >= next {
                    next += SECOND;
                    if is_another(started_as.as_deref(), process) {
                        break true;
                    }
                    let now = now_ns();
                    if let Some(alive) = alive(process, story.time(now)) {
                        let swap_bytes = alive.swap_bytes;
                        story.tell(Observation::Alive(alive));
                        let missed = pages.as_ref().and_then(|pages| pages.missed().ok());
                        story.second(missed.unwrap_or(0), swap_bytes, now);
                    }
                }
            };

            let on_rows = rows.and_then(Rows::into_probe);
            let starts = iter::once(on_compute).chain(on_rows);
            let others = iter::once(on_reset).chain(returns);
            if ended {
                // The engine is gone, so all probes can be detached at the same time.
                let pages = pages.as_ref().map(Pages::end);
                take_out(starts.chain(others).chain(pages.unwrap_or_default()));
            } else {
                // Detach the probes at function entries first. Otherwise a call could start whose
                // end we'd miss.
                take_out(starts);
                take_out(others);
            }
            drop(at_the_end);
            story.stop_asking();
            let _ = system::go_first(false);
            let read = reader
                .join()
                .map_err(|_| Error::System("the event reader crashed".to_owned()));
            let asked = asker.map_or(Ok(()), |asker| asker.join());
            asked.map_err(|_| Error::System("the page query thread crashed".to_owned()))?;
            let searched = searcher.join();
            searched.map_err(|_| Error::System("the memory search thread crashed".to_owned()))?;
            for message in messages.try_iter() {
                story.take(message, now_ns());
            }
            if let Some(Ok(missed)) = pages.as_ref().map(Pages::missed) {
                story.missed(missed, now_ns());
            }
            // Events can also be lost after the last one that we received, so check the total.
            let told = read??;
            let count = programs.counts().lost.saturating_sub(u64::from(told));
            if count > 0 {
                let at = story.time(now_ns());
                story.tell(Observation::Lost {
                    source: Source::Tensors,
                    count,
                    at,
                });
            }
            if ended {
                let at = story.time(now_ns());
                story.tell(Observation::TargetGone { at });
            }
            Ok(())
        })
    }
}

/// Starts tracing the page cache events of these models and sets their read-ahead size. Returns the
/// time from which on no event is missed. If `models` is empty, this does nothing, so success
/// doesn't show that tracing works.
fn follow_pages(
    pages: &Pages,
    models: &mut [OnDisk],
    page_bytes: u64,
) -> Result<u64, tt_probe::Error> {
    if models.is_empty() {
        return Ok(now_ns());
    }
    let mapped = models.iter().flat_map(|model| model.mapped(page_bytes));
    let mapped: Vec<MappedFile> = mapped.collect();
    let mut numbers = pages.follow(&mapped)?;
    let since_ns = now_ns();
    for model in models {
        let own = numbers.by_ref().take(model.mapped(page_bytes).count());
        let most_pages = own.filter_map(|file| pages.read_ahead_pages(file)).max();
        model.read_ahead_bytes = most_pages.map(|pages| pages * page_bytes);
    }
    Ok(since_ns)
}

/// Returns whether the engine has exited or is exiting. Attaching a probe can fail shortly before
/// the kernel reports the exit.
fn is_over(process: Process, end: &File) -> bool {
    let told = wait([end.as_fd()], Some(SECOND)).is_ok_and(|[told]| told);
    // The kernel frees the memory before it reports the exit, which takes a while for a large
    // engine.
    told || process.mappings().map_or(true, |maps| maps.is_empty())
}

/// Converts a probe error to the reason why a source is unavailable.
fn why_not(why: &tt_probe::Error) -> Reason {
    match why {
        tt_probe::Error::NotAllowed => Reason::NeedsRoot,
        tt_probe::Error::Refused { what, why, .. } => {
            Reason::KernelRefused(format!("{what}: {why}"))
        }
        late @ tt_probe::Error::NotFinished(_) => {
            Reason::KernelRefused(format!("a query of the page cache: {late}"))
        }
    }
}

/// Returns the auxiliary vector that the kernel passed to the program at startup. It contains
/// randomized addresses, so it changes with every `exec`.
/// KERNEL(7.0, 7.4): fs/binfmt_elf.c create_elf_tables
fn started_as(process: Process) -> Option<Vec<u8>> {
    fs::read(process.file("auxv")).ok()
}

/// Returns whether the process has called `exec` since `before` was read. The PID stays the same,
/// so no exit is reported, but the engine is gone.
fn is_another(before: Option<&[u8]>, process: Process) -> bool {
    // The auxiliary vector of an exiting process is empty.
    let now = started_as(process).filter(|now| !now.is_empty());
    now.is_some_and(|now| before.is_some_and(|before| before != now))
}

fn place_of_return(process: Process, address: Address) -> Result<Place, Error> {
    let maps = process
        .mappings()
        .map_err(|why| Error::System(format!("cannot read its memory map: {why}")))?;
    place::of_return(process, &maps, address).map_err(Error::NoPlace)
}

/// Reads events until `done` rings, and once more after that. `answered` rings when a page query
/// has finished, and then all intervals that have begun must be collected. Returns the number of
/// lost events that have been reported.
fn read<L: calls::Lists>(
    events: &Events,
    pages: Option<&Pages>,
    [done, answered]: [&Bell; 2],
    calls: Calls<'_, L, impl FnMut(Message)>,
    mut elsewhere: Elsewhere,
) -> Result<u32, Error> {
    // Without real-time priority, some graphs are overwritten before we can copy them. They are
    // counted as lost.
    let _ = system::go_first(true);
    let calls = RefCell::new(calls);
    let reader = events.reader(|event| calls.borrow_mut().take(&event))?;
    // Read the events first, because the engine overwrites its graphs. Intervals wait until they
    // are collected.
    let mut take = || -> Result<bool, Error> {
        reader.read()?;
        let Some(pages) = pages else {
            return Ok(false);
        };
        let taken = reader.take_period(pages)?;
        let is_over = taken.is_some();
        if let Some(taken) = taken {
            let elsewhere_bytes = elsewhere.since(&taken, pages);
            calls.borrow_mut().over(taken, elsewhere_bytes);
        }
        Ok(is_over)
    };
    let mut last = Instant::now();
    loop {
        // A new compute call ends the current interval. If there is none for a second, we end it
        // here.
        let longest = pages.map(|_| SECOND.saturating_sub(last.elapsed()));
        let files = [events.as_fd(), done.as_fd(), answered.as_fd()];
        let [_, stopped, wanted] = wait(files, longest).unwrap_or([false, true, false]);
        if take()? {
            last = Instant::now();
        }
        if let Some(pages) = pages
            && (stopped || wanted || last.elapsed() >= SECOND)
        {
            pages.end_period(now_ns());
            take()?;
            last = Instant::now();
        }
        if wanted {
            answered.quiet();
            calls.borrow_mut().settled();
        }
        if stopped {
            break;
        }
    }
    drop(reader);
    Ok(calls.into_inner().lost)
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
        let refused = tt_probe::Error::Refused {
            what: "the page cache programs",
            why: "Permission denied (os error 13)".to_owned(),
            log: "many lines".to_owned(),
        };
        let whole = "the page cache programs: Permission denied (os error 13)";
        assert_eq!(why_not(&refused), Reason::KernelRefused(whole.to_owned()));
        assert_eq!(why_not(&tt_probe::Error::NotAllowed), Reason::NeedsRoot);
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
        let mut said = [0];
        child
            .stdout
            .as_mut()
            .unwrap()
            .read_exact(&mut said)
            .unwrap();
        let before = started_as(process);
        assert!(!is_another(before.as_deref(), process));
        child.stdin.take().unwrap().write_all(b"\n").unwrap();
        while !is_another(before.as_deref(), process) {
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
        assert!(!is_another(before.as_deref(), process));
        child.wait().unwrap();
        assert!(!is_another(before.as_deref(), process));
    }
}
