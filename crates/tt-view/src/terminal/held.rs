//! Takes over the terminal and restores it on every way out: when the screen ends, on an error, on
//! a panic in any thread, and on a signal.
//!
//! The program can have work that must not be interrupted, see [`Before`]. A signal is therefore
//! handled in this order: the screen is notified and stops drawing, the work is finished, the
//! terminal is restored, and the process exits. A second signal waits until this is done.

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

/// Whether we have taken over the terminal. This lock is held during every write to the terminal,
/// so that no part of a picture can end up after the bytes that restore it.
static OURS: Mutex<bool> = Mutex::new(false);

/// What has to happen when a signal arrives.
static WAITING: Mutex<Waiting> = Mutex::new(Waiting {
    screen: None,
    first: None,
    signal: None,
});

struct Waiting {
    /// The running screen, which has to be notified.
    screen: Option<Sender<Event>>,
    /// Work that has to be finished before the terminal is restored and before the process exits.
    first: Option<Arc<dyn Fn() + Send + Sync>>,
    /// The signal that was received. No screen is started after that.
    signal: Option<Signal>,
}

/// How long the terminal may take to accept a picture. After that it counts as blocked, and we stop
/// waiting for it.
const PATIENCE: Duration = Duration::from_secs(1);

/// Work that has to be finished before the process exits. As long as this value exists, the work
/// runs when a screen ends and when a signal arrives. It runs before the terminal is restored,
/// because that can block. Creating this value also installs the signal handler, so signals are
/// handled even if no screen is running.
///
/// This is needed because exiting stops all other threads immediately. If one of them is removing a
/// probe from another process at that moment, the kernel gives up and the probe stays there.
pub struct Before(());

impl Before {
    /// `work` can be called more than once, even at the same time from the signal thread and the
    /// thread that runs the screen. Each call must only return once the work is done. The work must
    /// not use the terminal or wait for one of these two threads.
    pub fn leaving(work: impl Fn() + Send + Sync + 'static) -> io::Result<Before> {
        prepare()?;
        lock(&WAITING).first = Some(Arc::new(work));
        Ok(Before(()))
    }

    /// Returns the signal that was received, if any. The process exits as soon as the work is done,
    /// so there's no point in starting anything else.
    pub fn signal(&self) -> Option<Signal> {
        lock(&WAITING).signal
    }
}

impl Drop for Before {
    fn drop(&mut self) {
        lock(&WAITING).first = None;
    }
}

/// Runs the registered work. The caller must not hold any of the locks, because this can take a
/// while.
fn do_first() {
    let first = lock(&WAITING).first.clone();
    if let Some(work) = first {
        work();
    }
}

/// Guard for the terminal, which is restored when this is dropped.
pub(super) struct Held;

impl Held {
    /// Takes over the terminal. If a signal has already been received, this leaves the terminal
    /// alone and returns the signal.
    pub(super) fn take(screen: Sender<Event>) -> io::Result<Result<Held, Signal>> {
        prepare()?;
        let mut waiting = lock(&WAITING);
        if let Some(signal) = waiting.signal {
            return Ok(Err(signal));
        }
        waiting.screen = Some(screen);
        drop(waiting);
        // Create the guard first, so that the terminal is restored if `enter` fails halfway.
        let held = Held;
        enter()?;
        Ok(Ok(held))
    }

    /// Fails if the terminal has been restored in the meantime because another thread panicked.
    pub(super) fn write(&self, bytes: &[u8]) -> io::Result<()> {
        let ours = lock(&OURS);
        if !*ours {
            return Err(io::Error::other("another thread has panicked"));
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

/// Restores the terminal if we have taken it over. Errors are ignored, because they mean that the
/// terminal is gone.
fn give_back() {
    let deadline = Instant::now() + PATIENCE;
    while Instant::now() < deadline {
        match OURS.try_lock() {
            Ok(ours) => return leave(ours),
            Err(TryLockError::Poisoned(ours)) => return leave(ours.into_inner()),
            Err(TryLockError::WouldBlock) => thread::sleep(Duration::from_millis(5)),
        }
    }
    // Another thread is blocked while it writes a picture. Raw mode can still be turned off,
    // because that doesn't write any output.
    let _ = disable_raw_mode();
}

fn leave(mut ours: MutexGuard<'_, bool>) {
    if *ours {
        // Turn off raw mode first, because writing blocks if the terminal doesn't accept output.
        let _ = disable_raw_mode();
        let plain = SetAttribute(Attribute::Reset);
        let _ = execute!(io::stdout(), plain, Show, LeaveAlternateScreen);
        *ours = false;
    }
}

/// Sets up what is needed once and stays until the process exits: a thread that waits for signals,
/// and a panic hook that restores the terminal before the panic message is printed. If the message
/// were printed on the alternate screen, it would disappear together with it.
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

/// Notifies the screen of a signal. Ends the process directly if no screen is running, or if the
/// screen doesn't react because its terminal is blocked.
fn wait_for_signals(mut signals: Signals) {
    for number in signals.forever() {
        let signal = Signal(number);
        let mut waiting = lock(&WAITING);
        waiting.signal = Some(signal);
        let screen = waiting.screen.as_ref();
        let told = screen.is_some_and(|screen| screen.send(Event::Signal(signal)).is_ok());
        drop(waiting);
        // The screen also does this before it restores the terminal.
        do_first();
        // Wait even if no screen was notified. One may just be ending, and it still restores the
        // terminal.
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

/// A signal that asks the process to exit.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Signal(i32);

impl Signal {
    /// Ends the process the way the signal would have done without a handler, so that the parent
    /// process sees the right exit status.
    pub fn end_program(self) -> ! {
        let _ = emulate_default_handler(self.0);
        process::exit(128 + self.0)
    }
}

/// Locks a mutex even if it's poisoned, because a panic can't leave any of this data inconsistent.
fn lock<T>(what: &Mutex<T>) -> MutexGuard<'_, T> {
    what.lock().unwrap_or_else(PoisonError::into_inner)
}
