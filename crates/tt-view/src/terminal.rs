//! The terminal: takes it over, hands keys to a screen, writes the pictures, and gives the terminal
//! back.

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

/// What ended a screen. The terminal is given back by then.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum End {
    /// The user quit.
    Quit,
    /// The program was asked to end. It can finish its work first, and then calls
    /// [`Signal::end_program`].
    Signal(Signal),
}

/// Shows what is observed until the user quits. A session is locked only while a picture is made,
/// never while it is written: a terminal that takes no output must not hold up what is observed.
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

/// What wakes the thread that draws.
#[derive(Debug)]
enum Event {
    Key(Key),
    /// Ctrl+C.
    Interrupt,
    Resized,
    Signal(Signal),
    /// The terminal hands out no keys any more.
    NoKeys(io::Error),
}

/// Something to look at.
trait Sight {
    /// How long a picture stays at least when nothing happens. The next one also finds out that the
    /// terminal is gone, so there always is a next one.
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
        // A key is about what the user sees, so only a picture turns to another session.
        let latest = self.sessions.latest();
        if !Arc::ptr_eq(&latest, &self.shown) && self.screen.turns_to_next() {
            self.shown = latest;
        }
        Ok(self.screen.picture(&*locked(&self.shown)?, width, height))
    }
}

/// Fails when a panic has left the session half changed. Nothing is drawn from such a one.
fn locked(session: &Mutex<Session>) -> io::Result<MutexGuard<'_, Session>> {
    let failed = "the part of the program that takes in what is observed has failed";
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
    // How many colours there are is decided. Left alone, crossterm looks at NO_COLOR once more.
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
        // One picture answers all the keys that came in while the last one was written.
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

/// How long a picture stays that took so long to make. One of a model with ten thousand experts is a
/// lot of work, and the engine needs the processors more than the screen does. So drawing gets about
/// a tenth of one processor. But a picture can also take long because the whole machine stood still.
fn stays(least: Duration, took: Duration) -> Duration {
    const LONGEST: Duration = Duration::from_secs(1);
    took.saturating_mul(10).clamp(least, LONGEST)
}

/// The size of the window. A serial line, for example, does not know it and says 0. Then the user sees
/// more in a picture that may not fit than in none.
fn window() -> io::Result<(u16, u16)> {
    Ok(match size()? {
        (0, _) | (_, 0) => (80, 24),
        known => known,
    })
}

/// The bytes that make the next picture of the one on the terminal: only the cells that differ.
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
    fn only_the_cells_that_changed_are_written() {
        let drawn = Buffer::with_lines(["layer 1 used", "layer 2 used"]);
        let mut next = drawn.clone();
        next[(8, 1)].set_char('U');
        // Rows and columns of a terminal count from 1.
        let bytes = written(Some(&drawn), &next);
        let rest = bytes.strip_prefix("\u{1b}[2;9HU").unwrap();
        // What follows switches the colours off.
        assert!(rest.split('\u{1b}').skip(1).all(|code| code.ends_with('m')));
        assert!(!written(Some(&next), &next).contains('H'));
    }

    #[test]
    fn a_picture_stays_longer_when_it_was_a_lot_of_work() {
        let after = |took| stays(Following::STAYS, Duration::from_millis(took)).as_millis();
        assert_eq!([0, 5, 20, 55].map(after), [200, 200, 200, 550]);
        // The machine stood still for two minutes.
        assert_eq!(after(120_000), 1000);
        assert_eq!(stays(Browsing::STAYS, Duration::ZERO).as_millis(), 1000);
    }

    #[test]
    fn a_window_of_another_size_is_drawn_from_the_beginning() {
        let clear = "\u{1b}[2J";
        let next = Buffer::with_lines(["ab"]);
        for drawn in [None, Some(Buffer::empty(Rect::new(0, 0, 2, 2)))] {
            let bytes = written(drawn.as_ref(), &next);
            assert!(bytes.starts_with(clear) && bytes.contains("\u{1b}[1;1Hab"));
        }
        assert!(!written(Some(&next), &next).contains(clear));
    }
}
