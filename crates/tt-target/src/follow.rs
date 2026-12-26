//! Follows an engine: attaches the programs, and hands over what comes of it.
//!
//! One thread reads what the programs send and copies work lists. A list has to be here before its
//! pass is over, also when the engine keeps every processor busy, so this thread goes before all
//! others and does nothing that can wait. The thread that calls [`Engine::follow`] does the rest: it
//! puts a probe on every new address that a compute call returns to, looks things up in the model
//! file, reads the counters once a second, and tells the session.

use std::{
    fs, iter,
    os::fd::AsFd,
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

use tt_probe::{Attached, Events, Fields, Loaded, Program, Resets};
use tt_session::{Alive, Observation, Reason, Source, SourceState};

use crate::{
    Error,
    calls::{self, Calls, Message},
    engine::{Engine, LOOK_UP},
    ggml::tensor,
    list::{List, Lists, News},
    memory::{Address, Process},
    place::{self, Place},
    story::Story,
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

/// Rings when it goes away, so that the thread that waits for it ends on every way out.
struct RingAtEnd<'a>(&'a Bell);

impl Drop for RingAtEnd<'_> {
    fn drop(&mut self) {
        self.0.ring();
    }
}

impl Engine {
    /// Follows the engine until it ends or until somebody stops it. `tell` is given every
    /// observation. The first is the start, and it comes when everything is attached.
    pub fn follow(self, stop: &Stop, tell: impl FnMut(Observation)) -> Result<(), Error> {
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
        tt_probe::with(fields, ROOM_BYTES, |programs| {
            self.watch(programs, stop, tell)
        })?
    }

    fn watch(
        self,
        programs: &Loaded<'_>,
        stop: &Stop,
        tell: impl FnMut(Observation),
    ) -> Result<(), Error> {
        let mut start = self.start()?;
        let (experts, unseen) = match &self.places.look_up {
            _ if !self.experts => (SourceState::Off, Some(Reason::NotAsked)),
            Some(_) => (SourceState::Working, None),
            None => {
                let why = Reason::EngineLacks(LOOK_UP.to_owned());
                (SourceState::Missing(why.clone()), Some(why))
            }
        };
        let look_up = self
            .places
            .look_up
            .as_ref()
            .filter(|_| unseen.is_none())
            .cloned();
        start.sources = vec![
            (Source::Tensors, SourceState::Working),
            (Source::Experts, experts),
        ];

        let bell =
            || Bell::new().map_err(|why| Error::System(format!("a counter for events: {why}")));
        let (news, done) = (bell()?, bell()?);
        let (to_here, messages) = mpsc::channel();
        let (events, resets) = (programs.events()?, programs.resets());
        let Engine {
            process,
            end,
            layout,
            places,
            files,
            ..
        } = self;
        let mut story = Story::new(process, files, now_ns(), tell);

        thread::scope(|scope| {
            let live = Live {
                lists: Lists::new(process, layout),
                resets,
            };
            let reader = scope.spawn({
                let (news, done) = (&news, &done);
                move || {
                    let send = |message| {
                        // Nobody listens any more only when everything ends.
                        let _ = to_here.send(message);
                        news.ring();
                    };
                    let _at_the_end = RingAtEnd(news);
                    read(&events, done, Calls::new(live, unseen, send))
                }
            });
            let at_the_end = RingAtEnd(&done);

            let attach = |program, place: &Place| {
                programs.attach(program, process.0, &place.file, place.offset)
            };
            // The resets come first: from the first call on, none may be missed. Then the experts, so
            // that no call begins whose experts nobody sees.
            let on_reset = attach(Program::Reset, &places.reset)?;
            let on_look_up = look_up
                .map(|p| attach(Program::RowLookUp, &p))
                .transpose()?;
            let on_compute = attach(Program::Compute, &places.compute)?;
            // The probe on the address that the first call returns to has to be there before that
            // call ends. Without the priority its end can be missed, and nothing else.
            let _ = system::go_first(true);
            story.tell(Observation::Start(start));

            let mut returns: Vec<Attached> = Vec::new();
            let mut next = Instant::now();
            let ended = loop {
                let files = [end.as_fd(), stop.0.as_fd(), news.as_fd()];
                let longest = next.saturating_duration_since(Instant::now());
                let [ended, stopped, rung] = wait(files, Some(longest))
                    .map_err(|why| Error::System(format!("waiting: {why}")))?;
                // Whatever waits then is told after the probes are out.
                if ended || stopped || reader.is_finished() {
                    break ended;
                }
                if rung {
                    news.quiet();
                    for message in messages.try_iter() {
                        if let Message::ReturnsTo(address) = message {
                            let place = place_of_return(process, address)?;
                            returns.push(attach(Program::Return, &place)?);
                            let _ = system::go_first(false);
                        } else {
                            story.take(message, now_ns());
                        }
                    }
                }
                if Instant::now() >= next {
                    next += SECOND;
                    if let Some(alive) = alive(process, story.time(now_ns())) {
                        story.tell(Observation::Alive(alive));
                    }
                }
            };

            // The starts go first, so that no call begins whose end nobody sees.
            take_out(iter::once(on_compute).chain(on_look_up));
            take_out(iter::once(on_reset).chain(returns));
            drop(at_the_end);
            let _ = system::go_first(false);
            let read = reader
                .join()
                .map_err(|_| Error::System("reading the events failed".to_owned()));
            for message in messages.try_iter() {
                story.take(message, now_ns());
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

/// Takes these probes out, all at the same time. For each one the kernel first waits until none of
/// its programs runs any more, which takes some 40 ms, and only then changes the engine back. When
/// this program is killed before that, the probe stays in the engine.
/// KERNEL(7.0, 7.4): kernel/trace/bpf_trace.c perf_event_detach_bpf_prog
fn take_out(probes: impl Iterator<Item = Attached>) {
    thread::scope(|scope| {
        for probe in probes {
            // When there is no thread for it, it is taken out here.
            let _ = thread::Builder::new().spawn_scoped(scope, move || drop(probe));
        }
    });
}

fn place_of_return(process: Process, address: Address) -> Result<Place, Error> {
    let maps = process
        .mappings()
        .map_err(|why| Error::System(format!("its memory: {why}")))?;
    place::of_return(process, &maps, address).map_err(Error::NoPlace)
}

/// Reads what the programs send until the bell rings, and once more after that. The answer is how
/// many lost records were told.
fn read<L: calls::Lists>(
    events: &Events,
    done: &Bell,
    mut calls: Calls<L, impl FnMut(Message)>,
) -> Result<u32, Error> {
    // Without the priority some lists come too late, and they are counted.
    let _ = system::go_first(true);
    let reader = events.reader(|event| calls.take(&event))?;
    loop {
        let stopped = wait([events.as_fd(), done.as_fd()], None).map_or(true, |[_, done]| done);
        reader.read()?;
        if stopped {
            break;
        }
    }
    drop(reader);
    Ok(calls.lost)
}

/// The counters of the process. None when it has just ended.
fn alive(process: Process, at: tt_session::Time) -> Option<Alive> {
    let read = |name: &str| fs::read_to_string(process.file(name)).ok();
    let field = |text: Option<String>, name: &str| -> Option<u64> {
        let text = text?;
        let line = text.lines().find_map(|line| line.strip_prefix(name))?;
        line.trim_start_matches(':')
            .split_whitespace()
            .next()?
            .parse()
            .ok()
    };
    // The name of the program stands in brackets and can hold anything, so the fields are counted
    // from the last bracket on. The time in user mode is the 12th behind it, that in the kernel the
    // 13th.
    let stat = read("stat")?;
    let mut times = stat.rsplit_once(')')?.1.split_whitespace().skip(11);
    let mut ticks = || times.next()?.parse::<u64>().ok();
    let ticks = ticks()?.checked_add(ticks()?)?;
    Some(Alive {
        at,
        cpu_ns: ticks.checked_mul(1_000_000_000 / system::ticks_per_second()?)?,
        read_bytes: field(read("io"), "read_bytes").unwrap_or(0),
        swap_bytes: field(read("status"), "VmSwap")
            .unwrap_or(0)
            .saturating_mul(1024),
    })
}
