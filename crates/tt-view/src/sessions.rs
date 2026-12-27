//! The sessions of several engines that are shown one after the other on the same screen.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use tt_session::{Contradiction, Observation, Session};

/// Holds the session of the current engine, and replaces it when another engine starts. The screen
/// then switches to the new session, unless the user has selected a pass of the old one.
#[derive(Debug)]
pub struct Sessions {
    keep_bytes: usize,
    latest: Mutex<Arc<Mutex<Session>>>,
}

impl Sessions {
    /// `keep_bytes` limits how much memory each session uses for past passes.
    pub fn new(keep_bytes: usize) -> Sessions {
        let empty = Session::new(keep_bytes);
        Sessions {
            keep_bytes,
            latest: Mutex::new(Arc::new(Mutex::new(empty))),
        }
    }

    /// Passes an observation to the current session. A `Start` observation begins a new session.
    pub fn observe(&self, observation: Observation) -> Result<(), Contradiction> {
        if !matches!(observation, Observation::Start(_)) {
            return held(&self.latest()).observe(observation);
        }
        let mut next = Session::new(self.keep_bytes);
        next.observe(observation)?;
        *held(&self.latest) = Arc::new(Mutex::new(next));
        Ok(())
    }

    /// Returns the session that currently receives the observations.
    pub fn latest(&self) -> Arc<Mutex<Session>> {
        Arc::clone(&held(&self.latest))
    }
}

/// Locks a mutex even if it's poisoned. Only [`Sessions::observe`] modifies the data, so a panic in
/// a thread that reads it can't have left it inconsistent.
fn held<T>(what: &Mutex<T>) -> MutexGuard<'_, T> {
    what.lock().unwrap_or_else(PoisonError::into_inner)
}
