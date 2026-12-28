//! Takes over the terminal and restores it on every way out: when the screen ends, on an error, on
//! a panic in any thread, and on a signal.
//!
//! The program can have work that must not be interrupted, see [`CleanupGuard`]. A signal is
//! therefore handled in this order: the screen is notified and stops drawing, its work is finished,
//! the terminal is restored, all other work is finished, and the process exits. A second signal
//! waits until this is done.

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
static IS_TAKEN: Mutex<bool> = Mutex::new(false);

/// What has to happen when a signal arrives.
static HANDLERS: Mutex<ExitHandlers> = Mutex::new(ExitHandlers {
    screen: None,
    cleanups: Vec::new(),
    signal: None,
});

struct ExitHandlers {
    /// The running screen, which has to be notified.
    screen: Option<Sender<Event>>,
    /// The work of all guards, in the order in which they were created.
    cleanups: Vec<Cleanup>,
    /// The signal that was received. No screen is started after that.
    signal: Option<Signal>,
}

/// Work that has to be finished before the process exits.
type Cleanup = Arc<dyn Fn() + Send + Sync>;

/// How long the terminal may take to accept a picture. After that it counts as blocked, and we stop
/// waiting for it.
const WRITE_TIMEOUT: Duration = Duration::from_secs(1);

/// Work that has to be finished before the process exits. As long as this value exists, the work
/// runs before a signal ends the process. Creating this value also installs the signal handler, so
/// signals are handled even if no screen is running.
///
/// There can be several guards, and the work of the last one runs first. It also runs when a screen
/// ends, before the terminal is restored, because that can block. The caller of the screen has to do
/// the work of the other guards itself.
///
/// This is needed because exiting stops all other threads immediately. If one of them is removing a
/// probe from another process at that moment, the kernel gives up and the probe stays there.
pub struct CleanupGuard(Cleanup);

impl CleanupGuard {
    /// `cleanup` can be called more than once, even at the same time from the signal thread and the
    /// thread that runs the screen. Each call must only return once the work is done. The work must
    /// not use the terminal or wait for one of these two threads.
    pub fn before_exit(cleanup: impl Fn() + Send + Sync + 'static) -> io::Result<CleanupGuard> {
        prepare()?;
        let cleanup: Cleanup = Arc::new(cleanup);
        lock(&HANDLERS).cleanups.push(Arc::clone(&cleanup));
        Ok(CleanupGuard(cleanup))
    }

    /// Returns the signal that was received, if any. The process exits as soon as the work is done,
    /// so there's no point in starting anything else.
    pub fn signal(&self) -> Option<Signal> {
        lock(&HANDLERS).signal
    }
}

impl Drop for CleanupGuard {
    fn drop(&mut self) {
        let mut handlers = lock(&HANDLERS);
        handlers.cleanups.retain(|one| !Arc::ptr_eq(one, &self.0));
    }
}

/// Runs the work of the last guard. The caller must not hold any of the locks, because this can
/// take a while.
fn run_last_cleanup() {
    let last = lock(&HANDLERS).cleanups.last().cloned();
    if let Some(cleanup) = last {
        cleanup();
    }
}

/// Runs the work of all guards. The caller must not hold any of the locks.
fn run_all_cleanups() {
    let all = lock(&HANDLERS).cleanups.clone();
    for cleanup in all.iter().rev() {
        cleanup();
    }
}

/// Guard for the terminal, which is restored when this is dropped.
pub(super) struct TerminalGuard;

impl TerminalGuard {
    /// Takes over the terminal. If a signal has already been received, this leaves the terminal
    /// alone and returns the signal.
    pub(super) fn take(screen: Sender<Event>) -> io::Result<Result<TerminalGuard, Signal>> {
        prepare()?;
        let mut waiting = lock(&HANDLERS);
        if let Some(signal) = waiting.signal {
            return Ok(Err(signal));
        }
        waiting.screen = Some(screen);
        drop(waiting);
        // Create the guard first, so that the terminal is restored if `enter` fails halfway.
        let guard = TerminalGuard;
        enter()?;
        Ok(Ok(guard))
    }

    /// Fails if the terminal has been restored in the meantime because another thread panicked.
    pub(super) fn write(&self, bytes: &[u8]) -> io::Result<()> {
        let is_taken = lock(&IS_TAKEN);
        if !*is_taken {
            return Err(io::Error::other("another thread has panicked"));
        }
        let mut out = io::stdout().lock();
        out.write_all(bytes)?;
        out.flush()
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        lock(&HANDLERS).screen = None;
        run_last_cleanup();
        restore();
    }
}

fn enter() -> io::Result<()> {
    let mut is_taken = lock(&IS_TAKEN);
    enable_raw_mode()?;
    *is_taken = true;
    execute!(io::stdout(), EnterAlternateScreen, Hide)
}

/// Restores the terminal if we have taken it over. Errors are ignored, because they mean that the
/// terminal is gone.
fn restore() {
    let deadline = Instant::now() + WRITE_TIMEOUT;
    while Instant::now() < deadline {
        match IS_TAKEN.try_lock() {
            Ok(is_taken) => return restore_locked(is_taken),
            Err(TryLockError::Poisoned(is_taken)) => return restore_locked(is_taken.into_inner()),
            Err(TryLockError::WouldBlock) => thread::sleep(Duration::from_millis(5)),
        }
    }
    // Another thread is blocked while it writes a picture. Raw mode can still be turned off,
    // because that doesn't write any output.
    let _ = disable_raw_mode();
}

fn restore_locked(mut is_taken: MutexGuard<'_, bool>) {
    if *is_taken {
        // Turn off raw mode first, because writing blocks if the terminal doesn't accept output.
        let _ = disable_raw_mode();
        let plain = SetAttribute(Attribute::Reset);
        let _ = execute!(io::stdout(), plain, Show, LeaveAlternateScreen);
        *is_taken = false;
    }
}

/// Sets up what is needed once and stays until the process exits: a thread that waits for signals,
/// and a panic hook that restores the terminal before the panic message is printed. If the message
/// were printed on the alternate screen, it would disappear together with it.
fn prepare() -> io::Result<()> {
    static IS_PREPARED: Mutex<bool> = Mutex::new(false);
    let mut prepared = lock(&IS_PREPARED);
    if !*prepared {
        let signals = Signals::new([SIGHUP, SIGINT, SIGQUIT, SIGTERM])?;
        thread::Builder::new()
            .name("signals".into())
            .spawn(move || wait_for_signals(signals))?;
        let print = panic::take_hook();
        panic::set_hook(Box::new(move |panic| {
            restore();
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
        let mut waiting = lock(&HANDLERS);
        waiting.signal = Some(signal);
        let screen = waiting.screen.as_ref();
        let was_notified = screen.is_some_and(|screen| screen.send(Event::Signal(signal)).is_ok());
        drop(waiting);
        // The screen also does this before it restores the terminal.
        run_last_cleanup();
        // Wait even if no screen was notified. One may just be ending, and it still restores the
        // terminal.
        if !restore_with_timeout() || !was_notified {
            run_all_cleanups();
            let _ = disable_raw_mode();
            signal.end_program();
        }
    }
}

fn restore_with_timeout() -> bool {
    let deadline = Instant::now() + WRITE_TIMEOUT;
    while Instant::now() < deadline {
        if IS_TAKEN.try_lock().is_ok_and(|is_taken| !*is_taken) {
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
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}
