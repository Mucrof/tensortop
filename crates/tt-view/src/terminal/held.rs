//! Taking the terminal over, and giving it back on every way out: the end of the screen, an error, a
//! panic in any thread, and a signal.
//!
//! A program can have work that must not be cut off, see [`Before`]. So a signal takes this way: the
//! screen hears of it and draws nothing more, the work is done, the terminal is given back, and the
//! program ends. A second signal waits until the first has gone all the way.

use std::io::{self, Write};
use std::panic;
use std::process;
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, TryLockError};
use std::thread;
use std::time::{Duration, Instant};

use ratatui::crossterm::cursor::{Hide, Show};
use ratatui::crossterm::execute;
use ratatui::crossterm::style::{Attribute, SetAttribute};
use ratatui::crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use signal_hook::consts::{SIGHUP, SIGINT, SIGQUIT, SIGTERM};
use signal_hook::iterator::Signals;
use signal_hook::low_level::emulate_default_handler;

use super::Event;

/// Whether the terminal is ours. Whoever writes to it holds this lock, so that no rest of a picture
/// follows the bytes that give the terminal back.
static OURS: Mutex<bool> = Mutex::new(false);

/// What is told to whom, and what is done, when a signal comes.
static WAITING: Mutex<Waiting> = Mutex::new(Waiting {
    screen: None,
    first: None,
    signal: None,
});

struct Waiting {
    /// The screen that runs and has to hear of it.
    screen: Option<Sender<Event>>,
    /// What has to be done before the terminal is given back and before the program ends.
    first: Option<Arc<dyn Fn() + Send + Sync>>,
    /// The signal that has come. No screen begins after it.
    signal: Option<Signal>,
}

/// How long the terminal may take for one picture. After that it counts as one that takes no
/// output, and nobody waits for it any more.
const PATIENCE: Duration = Duration::from_secs(1);

/// Work that has to be finished before the program ends. As long as this exists, the end of a screen
/// and a signal call it before they do anything else that can wait: before the terminal is given
/// back, and before the program ends. Signals are heard from now on, also while no screen runs.
///
/// A program that ends stops its other threads wherever they are. When one of them is taking a probe
/// out of another program at that moment, the kernel gives up, and the probe stays there.
pub struct Before(());

impl Before {
    /// `work` can be called more than once, also at the same time by the thread that hears signals and
    /// the one that runs the screen. Each call has to return only when the work is done. The work
    /// must not use the terminal, and it must not wait for one of these two threads.
    pub fn leaving(work: impl Fn() + Send + Sync + 'static) -> io::Result<Before> {
        prepare()?;
        lock(&WAITING).first = Some(Arc::new(work));
        Ok(Before(()))
    }

    /// The signal that has come. It ends the program as soon as the work is done, so nothing else
    /// has to be begun.
    pub fn signal(&self) -> Option<Signal> {
        lock(&WAITING).signal
    }
}

impl Drop for Before {
    fn drop(&mut self) {
        lock(&WAITING).first = None;
    }
}

/// Does what has to be done first. Nobody may hold a lock meanwhile, because it can take a while.
fn do_first() {
    let first = lock(&WAITING).first.clone();
    if let Some(work) = first {
        work();
    }
}

/// The terminal while it is ours. Dropping this gives it back.
pub(super) struct Held;

impl Held {
    /// Leaves the terminal alone when a signal has come already, and says which one.
    pub(super) fn take(screen: Sender<Event>) -> io::Result<Result<Held, Signal>> {
        prepare()?;
        let mut waiting = lock(&WAITING);
        if let Some(signal) = waiting.signal {
            return Ok(Err(signal));
        }
        waiting.screen = Some(screen);
        drop(waiting);
        // Made before anything is changed, so that an error on the way gives back what was taken.
        let held = Held;
        enter()?;
        Ok(Ok(held))
    }

    /// Fails when a panic in another thread has given the terminal back in the meantime.
    pub(super) fn write(&self, bytes: &[u8]) -> io::Result<()> {
        let ours = lock(&OURS);
        if !*ours {
            return Err(io::Error::other("another part of the program has failed"));
        }
        let mut out = io::stdout().lock();
        out.write_all(bytes)?;
        out.flush()
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        lock(&WAITING).screen = None;
        do_first();
        give_back();
    }
}

fn enter() -> io::Result<()> {
    let mut ours = lock(&OURS);
    enable_raw_mode()?;
    *ours = true;
    execute!(io::stdout(), EnterAlternateScreen, Hide)
}

/// Does nothing when the terminal is not ours. Errors are of no use to anybody here: they mean that
/// the terminal is gone.
fn give_back() {
    let deadline = Instant::now() + PATIENCE;
    while Instant::now() < deadline {
        match OURS.try_lock() {
            Ok(ours) => return leave(ours),
            Err(TryLockError::Poisoned(ours)) => return leave(ours.into_inner()),
            Err(TryLockError::WouldBlock) => thread::sleep(Duration::from_millis(5)),
        }
    }
    // Another thread waits in the middle of a picture. The mode needs no room in the terminal.
    let _ = disable_raw_mode();
}

fn leave(mut ours: MutexGuard<'_, bool>) {
    if *ours {
        // The mode comes first, because writing can wait for a terminal that takes no output.
        let _ = disable_raw_mode();
        let plain = SetAttribute(Attribute::Reset);
        let _ = execute!(io::stdout(), plain, Show, LeaveAlternateScreen);
        *ours = false;
    }
}

/// Makes what is needed once and stays until the program ends: the thread that waits for signals,
/// and a hook that gives the terminal back before the message of a panic is printed. Printed on the
/// other screen, the message would vanish with it.
fn prepare() -> io::Result<()> {
    static PREPARED: Mutex<bool> = Mutex::new(false);
    let mut prepared = lock(&PREPARED);
    if !*prepared {
        let signals = Signals::new([SIGHUP, SIGINT, SIGQUIT, SIGTERM])?;
        thread::Builder::new()
            .name("signals".into())
            .spawn(move || wait_for_signals(signals))?;
        let print = panic::take_hook();
        panic::set_hook(Box::new(move |panic| {
            give_back();
            print(panic);
        }));
        *prepared = true;
    }
    Ok(())
}

/// Tells the screen of a signal, and ends the program when no screen runs or when it does not answer.
/// That happens while its terminal takes no output.
fn wait_for_signals(mut signals: Signals) {
    for number in signals.forever() {
        let signal = Signal(number);
        let mut waiting = lock(&WAITING);
        waiting.signal = Some(signal);
        let screen = waiting.screen.as_ref();
        let told = screen.is_some_and(|screen| screen.send(Event::Signal(signal)).is_ok());
        drop(waiting);
        // The screen does the same before it gives the terminal back.
        do_first();
        // A screen that was just ending could not be told and gives the terminal back all the same.
        if !given_back_in_time() || !told {
            let _ = disable_raw_mode();
            signal.end_program();
        }
    }
}

fn given_back_in_time() -> bool {
    let deadline = Instant::now() + PATIENCE;
    while Instant::now() < deadline {
        if OURS.try_lock().is_ok_and(|ours| !*ours) {
            return true;
        }
        thread::sleep(Duration::from_millis(5));
    }
    false
}

/// A signal that asks the program to end.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Signal(i32);

impl Signal {
    /// Ends the program as the signal would have done without us, so that whoever started it sees the
    /// reason.
    pub fn end_program(self) -> ! {
        let _ = emulate_default_handler(self.0);
        process::exit(128 + self.0)
    }
}

/// Nothing here is left half done by a panic, so a poisoned lock is as good as any other.
fn lock<T>(what: &Mutex<T>) -> MutexGuard<'_, T> {
    what.lock().unwrap_or_else(PoisonError::into_inner)
}
