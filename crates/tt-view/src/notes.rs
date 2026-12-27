//! Sentences for the user that no observation brings, such as that a recording breaks off.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::words::plain;

/// Shows sentences on a screen, also from another thread while the screen runs. They stand below
/// the map, before all others, until the screen ends.
#[derive(Clone, Default, Debug)]
pub struct Notes(Arc<Mutex<Noted>>);

#[derive(Clone, Default, Debug)]
pub(crate) struct Noted {
    /// The latest first.
    pub sentences: Vec<String>,
    /// Nothing more will be observed.
    pub over: bool,
    /// Another engine can come when this one has ended.
    pub awaits_next: bool,
}

impl Notes {
    /// Shows this sentence from the next picture on. What is observed goes on.
    pub fn say(&self, sentence: &str) {
        self.lock().add(sentence);
    }

    /// Shows this sentence as well, and nothing more will be observed. The screen then no longer
    /// says that the engine works or waits, because nobody knows it.
    pub fn say_last(&self, sentence: &str) {
        let mut noted = self.lock();
        noted.add(sentence);
        noted.over = true;
    }

    /// Whether another engine can come when the one that is followed has ended.
    pub fn await_next(&self, awaits: bool) {
        self.lock().awaits_next = awaits;
    }

    pub(crate) fn noted(&self) -> Noted {
        self.lock().clone()
    }

    /// A panic elsewhere leaves nothing half done here.
    fn lock(&self) -> MutexGuard<'_, Noted> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Noted {
    /// A sentence can hold the name of a file.
    fn add(&mut self, sentence: &str) {
        let sentence = plain(sentence);
        self.sentences.retain(|other| *other != sentence);
        self.sentences.insert(0, sentence);
    }
}
