//! Everything that talks to the terminal: takes it over, reads keys, writes the pictures, and
//! restores the terminal at the end.

mod guard;
mod keys;
mod print;

use std::io;
use std::sync::{Arc, Mutex, MutexGuard, mpsc};
use std::time::{Duration, Instant};

use ratatui::backend::{Backend, CrosstermBackend};
use ratatui::buffer::Buffer;
use ratatui::crossterm::style::force_color_output;
use ratatui::crossterm::terminal::size;
use tt_model::Model;
use tt_session::Session;

use crate::{Action, FileScreen, Key, Screen, Sessions};

use guard::TerminalGuard;

pub use guard::{CleanupGuard, Signal};
pub use print::print;

/// Why a screen has ended. By then the terminal has already been restored.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ExitReason {
    /// The user quit.
    Quit,
    /// A signal asked the process to exit. The caller can finish its work first, and then calls
    /// [`Signal::end_program`].
    Signal(Signal),
}

/// Shows a running engine or a recording until the user quits. The session is only locked while a
/// picture is drawn, not while it's written, because a blocked terminal must not stall the thread
/// that feeds the session.
pub fn show_sessions(sessions: &Sessions, screen: Screen) -> io::Result<ExitReason> {
    run(SessionView {
        sessions,
        shown: sessions.latest(),
        screen,
    })
}

/// Shows a model file until the user quits.
pub fn show_file(model: &Model, screen: FileScreen) -> io::Result<ExitReason> {
    run(FileView { model, screen })
}

/// Events that wake up the drawing thread.
#[derive(Debug)]
enum Event {
    Key(Key),
    /// Ctrl+C.
    Interrupt,
    Resized,
    Signal(Signal),
    /// Keys can no longer be read from the terminal.
    NoKeys(io::Error),
}

/// Something that can be shown on the terminal.
trait View {
    /// Minimum time between two pictures if nothing happens. The picture is redrawn even if nothing
    /// has changed, because a failed write is how we notice that the terminal is gone.
    const REFRESH_INTERVAL: Duration;

    fn press(&mut self, key: Key) -> io::Result<Action>;
    fn picture(&mut self, width: u16, height: u16) -> io::Result<Buffer>;
}

struct SessionView<'a> {
    sessions: &'a Sessions,
    shown: Arc<Mutex<Session>>,
    screen: Screen,
}

impl View for SessionView<'_> {
    const REFRESH_INTERVAL: Duration = Duration::from_millis(200);

    fn press(&mut self, key: Key) -> io::Result<Action> {
        Ok(self.screen.handle_key(key, &*lock_session(&self.shown)?))
    }

    fn picture(&mut self, width: u16, height: u16) -> io::Result<Buffer> {
        // Sessions are only switched here and not in `press`, because a key refers to the picture
        // that the user sees.
        let latest = self.sessions.latest();
        if !Arc::ptr_eq(&latest, &self.shown) && self.screen.switch_to_next_engine() {
            self.shown = latest;
        }
        Ok(self
            .screen
            .draw_frame(&*lock_session(&self.shown)?, width, height))
    }
}

/// Returns an error if the session is poisoned, because a panic may have left it in an inconsistent
/// state.
fn lock_session(session: &Mutex<Session>) -> io::Result<MutexGuard<'_, Session>> {
    let message = "the tracing thread has panicked";
    session.lock().map_err(|_| io::Error::other(message))
}

struct FileView<'a> {
    model: &'a Model,
    screen: FileScreen,
}

impl View for FileView<'_> {
    const REFRESH_INTERVAL: Duration = Duration::from_secs(1);

    fn press(&mut self, key: Key) -> io::Result<Action> {
        Ok(self.screen.handle_key(key, self.model))
    }

    fn picture(&mut self, width: u16, height: u16) -> io::Result<Buffer> {
        Ok(self.screen.draw_frame(self.model, width, height))
    }
}

fn run<S: View>(mut view: S) -> io::Result<ExitReason> {
    // The number of colors has already been decided. Without this, crossterm would check NO_COLOR
    // again.
    force_color_output(true);
    let (sender, events) = mpsc::channel();
    let guard = match TerminalGuard::take(sender.clone())? {
        Ok(guard) => guard,
        Err(signal) => return Ok(ExitReason::Signal(signal)),
    };
    let _keys = keys::KeyReader::start(sender)?;
    let mut previous = None;
    loop {
        let (width, height) = window_size()?;
        let begins = Instant::now();
        let picture = view.picture(width, height)?;
        let delay = frame_delay(S::REFRESH_INTERVAL, begins.elapsed());
        guard.write(&frame_diff(previous.as_ref(), &picture)?)?;
        previous = Some(picture);
        // Handle all events that have arrived in the meantime before drawing the next picture.
        let first = events.recv_timeout(delay);
        for event in first.into_iter().chain(events.try_iter()) {
            match event {
                Event::Key(key) if view.press(key)? == Action::Continue => {}
                Event::Resized => {}
                Event::Key(_) | Event::Interrupt => return Ok(ExitReason::Quit),
                Event::Signal(signal) => return Ok(ExitReason::Signal(signal)),
                Event::NoKeys(error) => return Err(error),
            }
        }
    }
}

/// Returns how long to wait before the next picture if drawing the last one took this long. For a
/// model with ten thousand experts, drawing is a lot of work, and the engine needs the CPU more
/// than we do. So drawing is limited to about 10% of one CPU. The upper limit is for pictures that
/// only took long because the whole machine was stalled.
fn frame_delay(least: Duration, duration: Duration) -> Duration {
    const MAX_DELAY: Duration = Duration::from_secs(1);
    duration.saturating_mul(10).clamp(least, MAX_DELAY)
}

/// Returns the size of the window. A serial console, for example, doesn't know its size and reports
/// 0. A picture that may not fit is better than none, so 80x24 is assumed.
fn window_size() -> io::Result<(u16, u16)> {
    Ok(match size()? {
        (0, _) | (_, 0) => (80, 24),
        known => known,
    })
}

/// Returns the bytes that turn the picture on the terminal into the next one. Only cells that
/// differ are written.
fn frame_diff(previous: Option<&Buffer>, next: &Buffer) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    let mut backend = CrosstermBackend::new(&mut bytes);
    match previous.filter(|previous| previous.area == next.area) {
        Some(previous) => backend.draw(previous.diff_iter(next))?,
        None => {
            backend.clear()?;
            backend.draw(Buffer::empty(next.area).diff_iter(next))?;
        }
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use ratatui::layout::Rect;

    use super::*;

    fn written(previous: Option<&Buffer>, next: &Buffer) -> String {
        String::from_utf8(frame_diff(previous, next).unwrap()).unwrap()
    }

    #[test]
    fn only_changed_cells_are_written() {
        let previous = Buffer::with_lines(["layer 1 used", "layer 2 used"]);
        let mut next = previous.clone();
        next[(8, 1)].set_char('U');
        // Terminal rows and columns start at 1.
        let bytes = written(Some(&previous), &next);
        let rest = bytes.strip_prefix("\u{1b}[2;9HU").unwrap();
        // The rest only resets the colors.
        assert!(rest.split('\u{1b}').skip(1).all(|code| code.ends_with('m')));
        assert!(!written(Some(&next), &next).contains('H'));
    }

    #[test]
    fn slow_pictures_are_drawn_less_often() {
        let after = |elapsed_ms| {
            frame_delay(
                SessionView::REFRESH_INTERVAL,
                Duration::from_millis(elapsed_ms),
            )
            .as_millis()
        };
        assert_eq!([0, 5, 20, 55].map(after), [200, 200, 200, 550]);
        // The machine was stalled for two minutes.
        assert_eq!(after(120_000), 1000);
        assert_eq!(
            frame_delay(FileView::REFRESH_INTERVAL, Duration::ZERO).as_millis(),
            1000
        );
    }

    #[test]
    fn resized_window_is_redrawn_completely() {
        let clear = "\u{1b}[2J";
        let next = Buffer::with_lines(["ab"]);
        for previous in [None, Some(Buffer::empty(Rect::new(0, 0, 2, 2)))] {
            let bytes = written(previous.as_ref(), &next);
            assert!(bytes.starts_with(clear) && bytes.contains("\u{1b}[1;1Hab"));
        }
        assert!(!written(Some(&next), &next).contains(clear));
    }
}
