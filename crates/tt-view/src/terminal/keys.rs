//! Keys and changes of the size, read by a thread of their own.

use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::thread;
use std::time::Duration;

use ratatui::crossterm::event::{self, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};

use super::Event;
use crate::Key;

/// Reads keys until this is dropped. Nobody waits for the thread to end, because it can hang: when
/// the terminal goes away, crossterm tries to read from it for ever. The next picture then fails,
/// and that ends the screen.
pub(super) struct Reader {
    over: Arc<AtomicBool>,
}

impl Reader {
    pub(super) fn start(events: Sender<Event>) -> io::Result<Reader> {
        let over = Arc::new(AtomicBool::new(false));
        let seen = Arc::clone(&over);
        thread::Builder::new()
            .name("keys".into())
            .spawn(move || read(&events, &seen))?;
        Ok(Reader { over })
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        self.over.store(true, Ordering::Relaxed);
    }
}

fn read(events: &Sender<Event>, over: &AtomicBool) {
    while !over.load(Ordering::Relaxed) {
        let read = match event::poll(Duration::from_millis(250)) {
            Ok(false) => continue,
            Ok(true) => event::read(),
            Err(error) => Err(error),
        };
        let (event, last) = match read {
            Ok(event) => (understand(&event), false),
            Err(error) => (Some(Event::NoKeys(error)), true),
        };
        if event.is_some_and(|event| events.send(event).is_err()) || last {
            return;
        }
    }
}

/// None for everything that no screen has a use for.
fn understand(event: &event::Event) -> Option<Event> {
    let key = match event {
        event::Event::Resize(..) => return Some(Event::Resized),
        event::Event::Key(key) if key.kind != KeyEventKind::Release => key,
        _ => return None,
    };
    let KeyEvent {
        code, modifiers, ..
    } = *key;
    let key = match code {
        // The terminal does not turn Ctrl+C into a signal while it is ours.
        KeyCode::Char('c') if modifiers == KeyModifiers::CONTROL => return Some(Event::Interrupt),
        KeyCode::Char(c) if modifiers.difference(KeyModifiers::SHIFT).is_empty() => {
            Key::Character(c)
        }
        KeyCode::Up => Key::Up,
        KeyCode::Down => Key::Down,
        KeyCode::Left => Key::Left,
        KeyCode::Right => Key::Right,
        KeyCode::End => Key::End,
        KeyCode::Enter => Key::Enter,
        KeyCode::Esc => Key::Escape,
        _ => return None,
    };
    Some(Event::Key(key))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pressed(code: KeyCode, modifiers: KeyModifiers) -> Option<Event> {
        understand(&event::Event::Key(KeyEvent::new(code, modifiers)))
    }

    #[test]
    fn a_letter_counts_without_control_and_alt_only() {
        let plain = pressed(KeyCode::Char('q'), KeyModifiers::NONE);
        assert!(matches!(plain, Some(Event::Key(Key::Character('q')))));
        let shifted = pressed(KeyCode::Char('?'), KeyModifiers::SHIFT);
        assert!(matches!(shifted, Some(Event::Key(Key::Character('?')))));
        assert!(pressed(KeyCode::Char('q'), KeyModifiers::ALT).is_none());
        assert!(pressed(KeyCode::Char('q'), KeyModifiers::CONTROL).is_none());
    }

    #[test]
    fn keys_without_a_letter_have_names_of_their_own() {
        let end = pressed(KeyCode::End, KeyModifiers::NONE);
        assert!(matches!(end, Some(Event::Key(Key::End))));
        assert!(pressed(KeyCode::Home, KeyModifiers::NONE).is_none());
    }

    #[test]
    fn control_c_interrupts() {
        let pressed = pressed(KeyCode::Char('c'), KeyModifiers::CONTROL);
        assert!(matches!(pressed, Some(Event::Interrupt)));
    }

    #[test]
    fn a_key_counts_once_when_the_terminal_reports_its_release_too() {
        let mut key = KeyEvent::new(KeyCode::Up, KeyModifiers::NONE);
        assert!(understand(&event::Event::Key(key)).is_some());
        key.kind = KeyEventKind::Release;
        assert!(understand(&event::Event::Key(key)).is_none());
    }
}
