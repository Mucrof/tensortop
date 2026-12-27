//! Attaches the eBPF programs to an engine and reports what they observe.
//!
//! Four threads share the work:
//!
//! - The reader receives the events, copies compute graphs out of the engine and collects page cache
//!   activity. It must copy a graph before the pass ends, even if the engine keeps all CPUs busy, so
//!   it runs with real-time priority and does nothing that can wait.
//! - The asker queries which pages are resident. That can take a second for a large model.
//! - The searcher scans the engine's memory for tensors while the engine is idle.
//! - The caller of [`Engine::follow`] does the rest: it attaches a probe to every new return address of
//!   the compute function, looks up tensors in the model file, polls the counters once a second, and
//!   passes the observations on.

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

/// The buffer between the programs and the reader. A pass over 2,048 tokens of a model with 48
/// layers of experts needs 6 MB in all, and the reader empties it meanwhile.
const ROOM_BYTES: u32 = 4 << 20;
const SECOND: Duration = Duration::from_secs(1);

/// Ends [`Engine::follow`] from another thread, or from the handler of a signal.
pub struct Stop(Bell);

impl Stop {
    pub fn new() -> Result<Stop, Error> {
        Bell::new()
            .map(Stop)
            .map_err(|why| Error::System(format!("a counter for events: {why}")))
    }

    pub fn now(&self) {
        self.0.ring();
    }

    /// Waits until somebody has said it, but not longer than this. Whether somebody has.
    pub fn wait(&self, longest: Duration) -> bool {
        // When nobody can wait, nobody can be stopped either.
        wait([self.0.as_fd()], Some(longest)).map_or(true, |[stopped]| stopped)
    }
}

/// The engine as the thread sees it that reads its lists.
struct Live<'a> {
    lists: Lists,
    resets: Option<Resets<'a>>,
}

impl calls::Lists for Live<'_> {
    fn read(&mut self, at: Address, resets: u32) -> (Option<List>, News) {
        // The probe counts a reset before the engine writes. So a copy that was made before this
        // question is whole when nothing was reset.
        let whole = || self.resets.is_some_and(|counter| counter.still(resets));
        let (list, news) = self.lists.read(at, whole);
        (list.ok(), news)
    }
}

/// Rings when it goes away, so that whoever waits for it learns of every way out.
struct RingAtEnd<'a>(&'a Bell);

impl Drop for RingAtEnd<'_> {
    fn drop(&mut self) {
        self.0.ring();
    }
}

/// Is set when it goes away.
struct SetAtEnd<'a>(&'a AtomicBool);

impl Drop for SetAtEnd<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

impl Engine {
    /// Follows the engine until it ends, until somebody stops it, or until `tell` has had enough. `tell`
    /// is given every observation. The first is the start, and it comes when everything is attached.
    /// What the engine has done before the end is still told after it.
    pub fn follow(
        self,
        stop: &Stop,
        tell: impl FnMut(Observation) -> ControlFlow<()>,
    ) -> Result<(), Error> {
        self.follow_or_leave(stop, tell, |_| ControlFlow::Continue(SECOND))
    }

    /// The same, but it also ends when another engine is worth more. As long as this one does nothing,
    /// `leave` is asked about that. It ends the following, or says after which time to ask it again. It
    /// can take some time for that, because nothing happens here meanwhile.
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
                .map_err(|_| Error::UnknownLayout("a field lies far away".to_owned()))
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
        // One probe sees both.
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
            // Without the number of lost events, nobody knows whether to believe the others.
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
            || Bell::new().map_err(|why| Error::System(format!("a counter for events: {why}")));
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
            // It goes away with this closure, whatever happens, and with it the ends of the channels
            // on which the threads wait that ask and search.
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
                    // Nobody listens any more only when everything ends.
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
            // The resets come first: from the first call on, none may be missed. Then the experts, so
            // that no call begins whose experts nobody sees.
            let on_reset = attach(Program::Reset, &places.reset)?;
            // Without this one the passes are seen all the same.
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
            // The probe on the address that the first call returns to has to be there before that
            // call ends. Without the priority its end can be missed, and nothing else.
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
                    .map_err(|why| Error::System(format!("waiting: {why}")))?;
                // Whatever waits then is told after the probes are out.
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
                // A look can take long when it finds a model, so what came before it is told already.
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
                // Nothing happens any more, so all of them can go at the same time.
                let pages = pages.as_ref().map(Pages::end);
                take_out(starts.chain(others).chain(pages.unwrap_or_default()));
            } else {
                // The starts go first, so that no call begins whose end nobody sees.
                take_out(starts);
                take_out(others);
            }
            drop(at_the_end);
            story.stop_asking();
            let _ = system::go_first(false);
            let read = reader
                .join()
                .map_err(|_| Error::System("reading the events failed".to_owned()));
            let asked = asker.map_or(Ok(()), |asker| asker.join());
            asked.map_err(|_| Error::System("asking what is in RAM failed".to_owned()))?;
            let searched = searcher.join();
            searched.map_err(|_| Error::System("searching the memory failed".to_owned()))?;
            for message in messages.try_iter() {
                story.take(message, now_ns());
            }
            if let Some(Ok(missed)) = pages.as_ref().map(Pages::missed) {
                story.missed(missed, now_ns());
            }
            // The last records can be among those that were lost.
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

/// Notes from now on which pages of these models come and leave, and learns how much of them the kernel
/// reads at once. The answer is the time since when. Without a model nothing is noted, and the kernel
/// is not asked whether it could be.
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

/// Whether the engine has ended or is about to. Then a step here can fail in many ways, a moment
/// before the kernel tells the end.
fn is_over(process: Process, end: &File) -> bool {
    let told = wait([end.as_fd()], Some(SECOND)).is_ok_and(|[told]| told);
    // Its memory goes first, and that of a large engine takes a while.
    told || process.mappings().map_or(true, |maps| maps.is_empty())
}

/// Why a source is missing that the kernel has not given us.
fn why_not(why: &tt_probe::Error) -> Reason {
    match why {
        tt_probe::Error::NotAllowed => Reason::NeedsRoot,
        tt_probe::Error::Refused { what, why, .. } => {
            Reason::KernelRefused(format!("{what}: {why}"))
        }
        late @ tt_probe::Error::NotFinished(_) => {
            Reason::KernelRefused(format!("a look at the page cache: {late}"))
        }
    }
}

/// What the kernel has told the program when it started. In it are addresses that are chosen anew
/// for every start.
/// KERNEL(7.0, 7.4): fs/binfmt_elf.c create_elf_tables
fn started_as(process: Process) -> Option<Vec<u8>> {
    fs::read(process.file("auxv")).ok()
}

/// Whether the process has become another program since then. It keeps its number, so the kernel
/// tells no end, but the engine is gone.
fn is_another(before: Option<&[u8]>, process: Process) -> bool {
    // A process that is ending has none any more.
    let now = started_as(process).filter(|now| !now.is_empty());
    now.is_some_and(|now| before.is_some_and(|before| before != now))
}

fn place_of_return(process: Process, address: Address) -> Result<Place, Error> {
    let maps = process
        .mappings()
        .map_err(|why| Error::System(format!("its memory: {why}")))?;
    place::of_return(process, &maps, address).map_err(Error::NoPlace)
}

/// Reads what the programs send until the first bell rings, and once more after that. The second
/// bell says that somebody waits for all periods that have begun by now. The answer is how many
/// lost records were told.
fn read<L: calls::Lists>(
    events: &Events,
    pages: Option<&Pages>,
    [done, answered]: [&Bell; 2],
    calls: Calls<'_, L, impl FnMut(Message)>,
    mut elsewhere: Elsewhere,
) -> Result<u32, Error> {
    // Without the priority some lists come too late, and they are counted.
    let _ = system::go_first(true);
    let calls = RefCell::new(calls);
    let reader = events.reader(|event| calls.borrow_mut().take(&event))?;
    // The lists come first, because the engine overwrites them. A period stays until it is taken.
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
        // A call that begins ends the period before it. When none begins for a second, this does.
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
    fn a_missing_source_says_what_the_kernel_has_said() {
        let refused = tt_probe::Error::Refused {
            what: "the programs for the page cache",
            why: "Permission denied (os error 13)".to_owned(),
            log: "many lines".to_owned(),
        };
        let whole = "the programs for the page cache: Permission denied (os error 13)";
        assert_eq!(why_not(&refused), Reason::KernelRefused(whole.to_owned()));
        assert_eq!(why_not(&tt_probe::Error::NotAllowed), Reason::NeedsRoot);
    }

    #[test]
    fn a_process_that_becomes_another_program_is_noticed() {
        let mut child = Command::new("sh")
            .args(["-c", "echo; read line; exec sleep 60"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let process = Process(i32::try_from(child.id()).unwrap());
        // Once it says something, it has started for good.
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
        // One that has ended tells it in another way.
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
