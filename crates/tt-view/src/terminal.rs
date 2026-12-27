//! Everything that talks to the terminal: takes it over, reads keys, writes the pictures, and
//! restores the terminal at the end.

mod held;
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

use crate::{FileScreen, Key, Screen, Sessions, Wish};

use held::Held;

pub use held::{Before, Signal};
pub use print::print;

/// Why a screen has ended. By then the terminal has already been restored.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum End {
    /// The user quit.
    Quit,
    /// A signal asked the process to exit. The caller can finish its work first, and then calls
    /// [`Signal::end_program`].
    Signal(Signal),
}

/// Shows a running engine or a recording until the user quits. The session is only locked while a
/// picture is drawn, not while it's written, because a blocked terminal must not stall the thread
/// that feeds the session.
pub fn follow(sessions: &Sessions, screen: Screen) -> io::Result<End> {
    run(Following {
        sessions,
        shown: sessions.latest(),
        screen,
    })
}

/// Shows a model file until the user quits.
pub fn browse(model: &Model, screen: FileScreen) -> io::Result<End> {
    run(Browsing { model, screen })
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
trait Sight {
    /// Minimum time between two pictures if nothing happens. The picture is redrawn even if nothing
    /// has changed, because a failed write is how we notice that the terminal is gone.
    const STAYS: Duration;

    fn press(&mut self, key: Key) -> io::Result<Wish>;
    fn picture(&mut self, width: u16, height: u16) -> io::Result<Buffer>;
}

struct Following<'a> {
    sessions: &'a Sessions,
    shown: Arc<Mutex<Session>>,
    screen: Screen,
}

impl Sight for Following<'_> {
    const STAYS: Duration = Duration::from_millis(200);

    fn press(&mut self, key: Key) -> io::Result<Wish> {
        Ok(self.screen.press(key, &*locked(&self.shown)?))
    }

    fn picture(&mut self, width: u16, height: u16) -> io::Result<Buffer> {
        // Sessions are only switched here and not in `press`, because a key refers to the picture
        // that the user sees.
        let latest = self.sessions.latest();
        if !Arc::ptr_eq(&latest, &self.shown) && self.screen.turns_to_next() {
            self.shown = latest;
        }
        Ok(self.screen.picture(&*locked(&self.shown)?, width, height))
    }
}

/// Returns an error if the session is poisoned, because a panic may have left it in an inconsistent
/// state.
fn locked(session: &Mutex<Session>) -> io::Result<MutexGuard<'_, Session>> {
    let failed = "the tracing thread has panicked";
    session.lock().map_err(|_| io::Error::other(failed))
}

struct Browsing<'a> {
    model: &'a Model,
    screen: FileScreen,
}

impl Sight for Browsing<'_> {
    const STAYS: Duration = Duration::from_secs(1);

    fn press(&mut self, key: Key) -> io::Result<Wish> {
        Ok(self.screen.press(key, self.model))
    }

    fn picture(&mut self, width: u16, height: u16) -> io::Result<Buffer> {
        Ok(self.screen.picture(self.model, width, height))
    }
}

fn run<S: Sight>(mut sight: S) -> io::Result<End> {
    // The number of colors has already been decided. Without this, crossterm would check NO_COLOR
    // again.
    force_color_output(true);
    let (sender, events) = mpsc::channel();
    let held = match Held::take(sender.clone())? {
        Ok(held) => held,
        Err(signal) => return Ok(End::Signal(signal)),
    };
    let _keys = keys::Reader::start(sender)?;
    let mut drawn = None;
    loop {
        let (width, height) = window()?;
        let begins = Instant::now();
        let picture = sight.picture(width, height)?;
        let stays = stays(S::STAYS, begins.elapsed());
        held.write(&changes(drawn.as_ref(), &picture)?)?;
        drawn = Some(picture);
        // Handle all events that have arrived in the meantime before drawing the next picture.
        let first = events.recv_timeout(stays);
        for event in first.into_iter().chain(events.try_iter()) {
            match event {
                Event::Key(key) if sight.press(key)? == Wish::GoOn => {}
                Event::Resized => {}
                Event::Key(_) | Event::Interrupt => return Ok(End::Quit),
                Event::Signal(signal) => return Ok(End::Signal(signal)),
                Event::NoKeys(error) => return Err(error),
            }
        }
    }
}

/// Returns how long to wait before the next picture if drawing the last one took this long. For a
/// model with ten thousand experts, drawing is a lot of work, and the engine needs the CPU more
/// than we do. So drawing is limited to about 10% of one CPU. The upper limit is for pictures that
/// only took long because the whole machine was stalled.
fn stays(least: Duration, took: Duration) -> Duration {
    const LONGEST: Duration = Duration::from_secs(1);
    took.saturating_mul(10).clamp(least, LONGEST)
}

/// Returns the size of the window. A serial console, for example, doesn't know its size and reports
/// 0. A picture that may not fit is better than none, so 80x24 is assumed.
fn window() -> io::Result<(u16, u16)> {
    Ok(match size()? {
        (0, _) | (_, 0) => (80, 24),
        known => known,
    })
}

/// Returns the bytes that turn the picture on the terminal into the next one. Only cells that
/// differ are written.
fn changes(drawn: Option<&Buffer>, next: &Buffer) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    let mut backend = CrosstermBackend::new(&mut bytes);
    match drawn.filter(|drawn| drawn.area == next.area) {
        Some(drawn) => backend.draw(drawn.diff_iter(next))?,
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

    fn written(drawn: Option<&Buffer>, next: &Buffer) -> String {
        String::from_utf8(changes(drawn, next).unwrap()).unwrap()
    }

    #[test]
    fn only_changed_cells_are_written() {
        let drawn = Buffer::with_lines(["layer 1 used", "layer 2 used"]);
        let mut next = drawn.clone();
        next[(8, 1)].set_char('U');
        // Terminal rows and columns start at 1.
        let bytes = written(Some(&drawn), &next);
        let rest = bytes.strip_prefix("\u{1b}[2;9HU").unwrap();
        // The rest only resets the colors.
        assert!(rest.split('\u{1b}').skip(1).all(|code| code.ends_with('m')));
        assert!(!written(Some(&next), &next).contains('H'));
    }

    #[test]
    fn slow_pictures_are_drawn_less_often() {
        let after = |took| stays(Following::STAYS, Duration::from_millis(took)).as_millis();
        assert_eq!([0, 5, 20, 55].map(after), [200, 200, 200, 550]);
        // The machine was stalled for two minutes.
        assert_eq!(after(120_000), 1000);
        assert_eq!(stays(Browsing::STAYS, Duration::ZERO).as_millis(), 1000);
    }

    #[test]
    fn resized_window_is_redrawn_completely() {
        let clear = "\u{1b}[2J";
        let next = Buffer::with_lines(["ab"]);
        for drawn in [None, Some(Buffer::empty(Rect::new(0, 0, 2, 2)))] {
            let bytes = written(drawn.as_ref(), &next);
            assert!(bytes.starts_with(clear) && bytes.contains("\u{1b}[1;1Hab"));
        }
        assert!(!written(Some(&next), &next).contains(clear));
    }
}
