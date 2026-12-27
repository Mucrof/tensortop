//! The sessions of several engines that are shown one after the other on the same screen.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use tt_session::{InvalidObservation, Observation, Session};

/// Holds the session of the current engine, and replaces it when another engine starts. The screen
/// then switches to the new session, unless the user has selected a pass of the old one.
#[derive(Debug)]
pub struct Sessions {
    max_history_bytes: usize,
    latest: Mutex<Arc<Mutex<Session>>>,
}

impl Sessions {
    /// `max_history_bytes` limits how much memory each session uses for past passes.
    pub fn new(max_history_bytes: usize) -> Sessions {
        let empty = Session::new(max_history_bytes);
        Sessions {
            max_history_bytes,
            latest: Mutex::new(Arc::new(Mutex::new(empty))),
        }
    }

    /// Passes an observation to the current session. A `Start` observation begins a new session.
    pub fn observe(&self, observation: Observation) -> Result<(), InvalidObservation> {
        if !matches!(observation, Observation::Start(_)) {
            return lock(&self.latest()).observe(observation);
        }
        let mut next = Session::new(self.max_history_bytes);
        next.observe(observation)?;
        *lock(&self.latest) = Arc::new(Mutex::new(next));
        Ok(())
    }

    /// Returns the session that currently receives the observations.
    pub fn latest(&self) -> Arc<Mutex<Session>> {
        Arc::clone(&lock(&self.latest))
    }
}

/// Locks a mutex even if it's poisoned. Only [`Sessions::observe`] modifies the data, so a panic in
/// a thread that reads it can't have left it inconsistent.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}
