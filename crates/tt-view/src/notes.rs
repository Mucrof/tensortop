//! Messages for the user that don't come from an observation, such as that a recording breaks off.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::format::escape;

/// Shows messages on a screen, from any thread and while the screen is running. They are listed
/// below the map before all other messages, and stay until the screen ends.
#[derive(Clone, Default, Debug)]
pub struct Notes(Arc<Mutex<NotesState>>);

#[derive(Clone, Default, Debug)]
pub(crate) struct NotesState {
    /// Latest first.
    pub messages: Vec<String>,
    /// No more observations will arrive.
    pub is_finished: bool,
    /// The engine has exited, and another one may follow.
    pub awaits_next: bool,
}

impl Notes {
    /// Adds a message, which is shown from the next picture on.
    pub fn add(&self, message: &str) {
        self.lock().add_message(message);
    }

    /// Adds a message and marks the end of all observations. From then on, the screen no longer
    /// shows whether the engine is working or idle, because that's unknown.
    pub fn add_last(&self, message: &str) {
        let mut notes = self.lock();
        notes.add_message(message);
        notes.is_finished = true;
    }

    /// Sets whether another engine may follow, now that the current one has exited.
    pub fn set_awaits_next(&self, awaits_next: bool) {
        self.lock().awaits_next = awaits_next;
    }

    pub(crate) fn state(&self) -> NotesState {
        self.lock().clone()
    }

    /// Ignores poisoning, because a panic can't leave the data inconsistent.
    fn lock(&self) -> MutexGuard<'_, NotesState> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl NotesState {
    /// Adds a message at the top, or moves it there. It can contain a file name, so it's escaped.
    fn add_message(&mut self, message: &str) {
        let message = escape(message);
        self.messages.retain(|other| *other != message);
        self.messages.insert(0, message);
    }
}
