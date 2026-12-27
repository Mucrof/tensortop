//! Reads keys and window size changes in a separate thread.

use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::thread;
use std::time::Duration;

use ratatui::crossterm::event::{self, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};

use super::Event;
use crate::Key;

/// Reads keys until this is dropped. The thread isn't joined, because it can hang: if the terminal
/// goes away, crossterm keeps trying to read from it forever. Drawing the next picture fails in
/// that case, which ends the screen.
pub(super) struct KeyReader {
    over: Arc<AtomicBool>,
}

impl KeyReader {
    pub(super) fn start(events: Sender<Event>) -> io::Result<KeyReader> {
        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&stop_flag);
        thread::Builder::new()
            .name("keys".into())
            .spawn(move || read(&events, &stop))?;
        Ok(KeyReader { over: stop_flag })
    }
}

impl Drop for KeyReader {
    fn drop(&mut self) {
        self.over.store(true, Ordering::Relaxed);
    }
}

fn read(events: &Sender<Event>, stop: &AtomicBool) {
    while !stop.load(Ordering::Relaxed) {
        let read = match event::poll(Duration::from_millis(250)) {
            Ok(false) => continue,
            Ok(true) => event::read(),
            Err(error) => Err(error),
        };
        let (event, last) = match read {
            Ok(event) => (convert(&event), false),
            Err(error) => (Some(Event::NoKeys(error)), true),
        };
        if event.is_some_and(|event| events.send(event).is_err()) || last {
            return;
        }
    }
}

/// Converts a terminal event. Returns `None` if no screen needs it.
fn convert(event: &event::Event) -> Option<Event> {
    let key = match event {
        event::Event::Resize(..) => return Some(Event::Resized),
        event::Event::Key(key) if key.kind != KeyEventKind::Release => key,
        _ => return None,
    };
    let KeyEvent {
        code, modifiers, ..
    } = *key;
    let key = match code {
        // In raw mode, the terminal doesn't turn Ctrl+C into a signal.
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
        convert(&event::Event::Key(KeyEvent::new(code, modifiers)))
    }

    #[test]
    fn letters_with_ctrl_or_alt_are_ignored() {
        let plain = pressed(KeyCode::Char('q'), KeyModifiers::NONE);
        assert!(matches!(plain, Some(Event::Key(Key::Character('q')))));
        let shifted = pressed(KeyCode::Char('?'), KeyModifiers::SHIFT);
        assert!(matches!(shifted, Some(Event::Key(Key::Character('?')))));
        assert!(pressed(KeyCode::Char('q'), KeyModifiers::ALT).is_none());
        assert!(pressed(KeyCode::Char('q'), KeyModifiers::CONTROL).is_none());
    }

    #[test]
    fn only_used_special_keys_are_recognized() {
        let end = pressed(KeyCode::End, KeyModifiers::NONE);
        assert!(matches!(end, Some(Event::Key(Key::End))));
        assert!(pressed(KeyCode::Home, KeyModifiers::NONE).is_none());
    }

    #[test]
    fn ctrl_c_interrupts() {
        let pressed = pressed(KeyCode::Char('c'), KeyModifiers::CONTROL);
        assert!(matches!(pressed, Some(Event::Interrupt)));
    }

    #[test]
    fn key_releases_are_ignored() {
        let mut key = KeyEvent::new(KeyCode::Up, KeyModifiers::NONE);
        assert!(convert(&event::Event::Key(key)).is_some());
        key.kind = KeyEventKind::Release;
        assert!(convert(&event::Event::Key(key)).is_none());
    }
}
