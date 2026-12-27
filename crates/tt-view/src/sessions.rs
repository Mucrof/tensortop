//! One engine after the other on the same screen.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use tt_session::{Contradiction, Observation, Session};

/// The sessions that a screen shows. Each is about one engine, and only the latest takes in what is
/// observed. The screen turns to it by itself, unless the user looks back at a pass of the one before.
#[derive(Debug)]
pub struct Sessions {
    keep_bytes: usize,
    latest: Mutex<Arc<Mutex<Session>>>,
}

impl Sessions {
    /// `keep_bytes` bounds the memory for the past in each of them.
    pub fn new(keep_bytes: usize) -> Sessions {
        let empty = Session::new(keep_bytes);
        Sessions {
            keep_bytes,
            latest: Mutex::new(Arc::new(Mutex::new(empty))),
        }
    }

    /// Takes in one observation. A start begins another session.
    pub fn observe(&self, observation: Observation) -> Result<(), Contradiction> {
        if !matches!(observation, Observation::Start(_)) {
            return held(&self.latest()).observe(observation);
        }
        let mut next = Session::new(self.keep_bytes);
        next.observe(observation)?;
        *held(&self.latest) = Arc::new(Mutex::new(next));
        Ok(())
    }

    /// The one about the engine that is observed now.
    pub fn latest(&self) -> Arc<Mutex<Session>> {
        Arc::clone(&held(&self.latest))
    }
}

/// Nobody but [`Sessions::observe`] changes one of these, and an observation that fails changes
/// nothing. So a panic elsewhere leaves nothing half done.
fn held<T>(what: &Mutex<T>) -> MutexGuard<'_, T> {
    what.lock().unwrap_or_else(PoisonError::into_inner)
}
