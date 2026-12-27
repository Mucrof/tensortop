//! Messages for the user that don't come from an observation, such as that a recording breaks off.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::words::plain;

/// Shows messages on a screen, from any thread and while the screen is running. They are listed
/// below the map before all other messages, and stay until the screen ends.
#[derive(Clone, Default, Debug)]
pub struct Notes(Arc<Mutex<Noted>>);

#[derive(Clone, Default, Debug)]
pub(crate) struct Noted {
    /// Latest first.
    pub sentences: Vec<String>,
    /// No more observations will arrive.
    pub over: bool,
    /// Another engine may follow after this one has exited.
    pub awaits_next: bool,
}

impl Notes {
    /// Adds a message, which is shown from the next picture on.
    pub fn say(&self, sentence: &str) {
        self.lock().add(sentence);
    }

    /// Adds a message and marks the end of all observations. From then on, the screen no longer
    /// shows whether the engine is working or idle, because that's unknown.
    pub fn say_last(&self, sentence: &str) {
        let mut noted = self.lock();
        noted.add(sentence);
        noted.over = true;
    }

    /// Sets whether another engine may follow after the current one has exited.
    pub fn await_next(&self, awaits: bool) {
        self.lock().awaits_next = awaits;
    }

    pub(crate) fn noted(&self) -> Noted {
        self.lock().clone()
    }

    /// Ignores poisoning, because a panic can't leave the data inconsistent.
    fn lock(&self) -> MutexGuard<'_, Noted> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Noted {
    /// Adds a message at the top, or moves it there. It can contain a file name, so it's escaped.
    fn add(&mut self, sentence: &str) {
        let sentence = plain(sentence);
        self.sentences.retain(|other| *other != sentence);
        self.sentences.insert(0, sentence);
    }
}
