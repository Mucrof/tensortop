//! Detects from the outside whether an engine is loading a model, has it loaded, or has unloaded
//! it.
//!
//! llama.cpp keeps the model file open while it loads the model. Before that, it opens and closes
//! the file a few times to read the header and to check how much of the model fits into memory.
//! Once the model is loaded, the file is mapped, or the engine has a copy in anonymous memory.

use tt_session::LoadState;

/// How long the files must stay closed before a loading model counts as loaded. llama.cpp can close
/// the file for up to 25 ms before it opens it again.
/// ENGINE(llama.cpp b13710): common/fit.cpp common_fit_params
const LOADED_AFTER_NS: u64 = 40_000_000;
/// If the model is neither mapped nor copied this long after its files were closed, the engine only
/// read the header.
const ABANDONED_AFTER_NS: u64 = 1_000_000_000;

/// What a single check of the engine shows about a model.
#[derive(Clone, Copy, Default, Debug)]
pub struct Check {
    /// One of its files is open.
    pub is_open: bool,
    /// One of its files is open, but the engine may keep it open while the model is loaded.
    pub may_stay_open: bool,
    /// One of its files is mapped.
    pub is_mapped: bool,
    /// The engine uses enough anonymous memory to have a copy of the model.
    pub fits_in_memory: bool,
    /// Whether the tensors are still at the addresses from the compute graphs. `None` if there was
    /// no graph since the model was loaded.
    pub tensors_in_place: Option<bool>,
}

/// Tracks whether a model is loaded.
#[derive(Default)]
pub struct LoadTracker {
    /// `None` until the first check or pass.
    state: Option<LoadState>,
    /// Set if the file was found after the engine's first check. The engine's anonymous memory then
    /// belongs to other models, unless it opens this file.
    is_late: bool,
    /// Result of the last check.
    last_check: Option<Check>,
    /// When the files of a loading model were found closed. `None` if one is open or the model
    /// isn't loading.
    closed_ns: Option<u64>,
    /// Set if the model counts as loaded, but one of its files has been open since then. The engine
    /// may still be loading it.
    may_be_loading: bool,
}

impl LoadTracker {
    /// `is_late` is set if the file was found after the engine's first check.
    pub fn new(is_late: bool) -> LoadTracker {
        LoadTracker {
            is_late,
            ..LoadTracker::default()
        }
    }

    /// Returns the current state. A model counts as loaded until a check shows otherwise.
    pub fn state(&self) -> LoadState {
        self.state.unwrap_or(LoadState::Loaded)
    }

    /// Sets the state if something other than a check has shown it, such as a pass.
    pub fn set(&mut self, load_state: LoadState) {
        self.may_be_loading &= self.state == Some(load_state);
        (self.state, self.closed_ns) = (Some(load_state), None);
    }

    /// Whether the files of a loading model are closed, so the next check may find that loading has
    /// finished.
    pub fn is_file_closed(&self) -> bool {
        self.closed_ns.is_some()
    }

    /// Updates the state from the result of a check. Returns the changes in order. `Loaded` can be
    /// returned again if the engine has only finished loading the model now.
    pub fn update(&mut self, now: Check, at_ns: u64) -> &'static [LoadState] {
        use LoadState::{Loaded, Loading, Unloaded};
        let before = self.last_check.replace(now).unwrap_or(now);
        let was_loaded = self.state == Some(Loaded);
        let states: &[LoadState] = match self.state {
            None if now.is_open => &[Loading],
            None if now.is_mapped || now.fits_in_memory && !self.is_late => &[],
            None => &[Unloaded],
            Some(Loaded) => {
                // Without a mapped file or known tensor locations, it's uncertain whether the model
                // is loaded.
                let is_certain = now.tensors_in_place.is_some() || before.is_mapped;
                // The next model can get the same addresses, but not before the memory of this one
                // was freed. Only the change counts, because a copy is smaller than expected if the
                // engine skips some tensors.
                let is_freed = before.fits_in_memory && !now.fits_in_memory && !now.is_mapped;
                let is_present = match now.tensors_in_place {
                    Some(in_place) => in_place && !is_freed,
                    None if before.is_mapped => now.is_mapped,
                    None => now.is_mapped || now.fits_in_memory,
                };
                match (is_present, now.is_open) {
                    // The engine can also open the file of a loaded model, for example to read the
                    // header.
                    (true, true) if !is_certain && !before.is_open => &[Loading],
                    (true, false) if self.may_be_loading && !now.may_stay_open => &[Loaded],
                    (true, _) => &[],
                    (false, true) => &[Loading],
                    // It was unloaded and loaded again since the last check.
                    (false, false) if now.is_mapped => &[Unloaded, Loaded],
                    (false, false) => &[Unloaded],
                }
            }
            Some(Loading) if now.is_open => {
                self.closed_ns = None;
                &[]
            }
            Some(Loading) => {
                let closed_ns = *self.closed_ns.get_or_insert(at_ns);
                let closed_duration = at_ns.saturating_sub(closed_ns);
                match now.is_mapped || now.fits_in_memory {
                    true if closed_duration >= LOADED_AFTER_NS => &[Loaded],
                    false if closed_duration >= ABANDONED_AFTER_NS => &[Unloaded],
                    _ => &[],
                }
            }
            Some(Unloaded) if now.is_open => &[Loading],
            Some(Unloaded) if now.is_mapped => &[Loaded],
            // `fits_in_memory` isn't enough here, because the engine's memory usage can stay high
            // after it unloads a small model.
            Some(Unloaded) => &[],
        };
        match states.last() {
            Some(last) => self.set(*last),
            None => self.state = Some(self.state()),
        }
        self.may_be_loading |= !was_loaded && self.state == Some(Loaded);
        self.may_be_loading &= now.may_stay_open;
        states
    }
}

#[cfg(test)]
mod tests {
    use LoadState::{Loaded, Loading, Unloaded};

    use super::*;

    const NOTHING: Check = Check {
        is_open: false,
        may_stay_open: false,
        is_mapped: false,
        fits_in_memory: false,
        tensors_in_place: None,
    };
    const OPEN: Check = Check {
        is_open: true,
        ..NOTHING
    };
    const MAPPED: Check = Check {
        is_mapped: true,
        ..NOTHING
    };
    const ROOM: Check = Check {
        fits_in_memory: true,
        ..NOTHING
    };

    /// Runs these checks 50 ms apart. Returns the changes, each with the index of the check.
    fn changes(checks: &[Check]) -> Vec<(usize, LoadState)> {
        let mut tracker = LoadTracker::default();
        let checks = checks.iter().zip(0..).enumerate();
        let changes = checks.flat_map(|(index, (check, i))| {
            let states = tracker.update(*check, 50_000_000 * i);
            // The reporter sets each state again when it reports it.
            states
                .iter()
                .for_each(|load_state| tracker.set(*load_state));
            states.iter().map(move |load_state| (index, *load_state))
        });
        changes.collect()
    }

    /// llama.cpp b13710 opens the file to read the header, opens it again to check what fits into
    /// memory, and then loads the model.
    #[test]
    fn start_and_end_of_a_load_are_detected() {
        let both = Check {
            is_open: true,
            ..MAPPED
        };
        let mapped = [
            NOTHING, OPEN, NOTHING, OPEN, both, both, MAPPED, MAPPED, MAPPED,
        ];
        assert_eq!(changes(&mapped), [(0, Unloaded), (1, Loading), (7, Loaded)]);
        let copied = [NOTHING, OPEN, NOTHING, OPEN, OPEN, OPEN, ROOM, ROOM, ROOM];
        assert_eq!(changes(&copied), [(0, Unloaded), (1, Loading), (7, Loaded)]);
    }

    #[test]
    fn model_loaded_before_the_first_check_is_not_reported() {
        assert_eq!(changes(&[MAPPED, MAPPED]), []);
        assert_eq!(changes(&[ROOM, ROOM]), []);
        // This one is still loading.
        assert_eq!(changes(&[OPEN, OPEN]), [(0, Loading)]);
        // This one was only named on the command line.
        assert_eq!(changes(&[NOTHING, NOTHING]), [(0, Unloaded)]);
    }

    #[test]
    fn unloaded_model_can_be_loaded_again() {
        let again = [MAPPED, NOTHING, NOTHING, OPEN, MAPPED, MAPPED];
        assert_eq!(changes(&again), [(1, Unloaded), (3, Loading), (5, Loaded)]);
        // The model was copied, and the engine's memory usage drops when it is unloaded.
        let again = [ROOM, NOTHING, OPEN, ROOM, ROOM];
        assert_eq!(changes(&again), [(1, Unloaded), (2, Loading), (4, Loaded)]);
        // There was no check while it was loading.
        assert_eq!(
            changes(&[MAPPED, NOTHING, MAPPED]),
            [(1, Unloaded), (2, Loaded)]
        );
    }

    /// Only the new tensor addresses show that the model was unloaded in between.
    #[test]
    fn reload_between_two_checks_is_detected() {
        let in_place = |mapped, in_place| Check {
            is_mapped: mapped,
            tensors_in_place: Some(in_place),
            ..ROOM
        };
        let mapped = [in_place(true, true), in_place(true, false)];
        assert_eq!(changes(&mapped), [(1, Unloaded), (1, Loaded)]);
        let copied = [in_place(false, true), in_place(false, false)];
        assert_eq!(changes(&copied), [(1, Unloaded)]);
    }

    #[test]
    fn freed_copy_is_unloaded_even_if_its_addresses_are_in_use() {
        let copied = Check {
            tensors_in_place: Some(true),
            ..ROOM
        };
        let freed = Check {
            fits_in_memory: false,
            ..copied
        };
        assert_eq!(changes(&[copied, copied, freed]), [(2, Unloaded)]);
        // This copy is smaller than expected, because the engine skipped some tensors.
        let mut tracker = LoadTracker::default();
        tracker.set(Loaded);
        for second in 0..3 {
            assert_eq!(tracker.update(freed, second * 1_000_000_000), []);
        }
    }

    #[test]
    fn opening_the_file_of_a_loaded_model_is_not_a_reload() {
        let both = Check {
            is_open: true,
            ..MAPPED
        };
        assert_eq!(changes(&[MAPPED, both, MAPPED]), []);
        let known = Check {
            tensors_in_place: Some(true),
            ..ROOM
        };
        let read = Check {
            is_open: true,
            ..known
        };
        assert_eq!(changes(&[known, read, known]), []);
        // It's uncertain whether this model was loaded at all, so opening its file counts as
        // loading.
        let read = Check {
            is_open: true,
            ..ROOM
        };
        assert_eq!(changes(&[ROOM, read]), [(1, Loading)]);
    }

    /// llama.cpp closes the file when it has loaded the model, but an unknown program can keep it
    /// open. So its model counts as loaded once it's mapped, and is reported again if the program
    /// closes the file.
    #[test]
    fn closing_the_file_of_a_mapped_model_ends_its_load() {
        let open = Check {
            may_stay_open: true,
            ..MAPPED
        };
        assert_eq!(changes(&[open, open, MAPPED, MAPPED]), [(2, Loaded)]);
        assert_eq!(changes(&[open, open, open]), []);
        let from_begin = [NOTHING, OPEN, open, open, open, MAPPED, MAPPED];
        assert_eq!(
            changes(&from_begin),
            [(0, Unloaded), (1, Loading), (3, Loaded), (5, Loaded)]
        );
        // The file of a loaded model is opened again, for example to read the header.
        assert_eq!(changes(&[MAPPED, open, open, MAPPED]), []);
        assert_eq!(changes(&[open, MAPPED, open, MAPPED]), [(1, Loaded)]);
        // The model was unloaded in the meantime.
        assert_eq!(
            changes(&[open, NOTHING, MAPPED]),
            [(1, Unloaded), (2, Loaded)]
        );
    }

    /// A server that offers many models reads the header of each one.
    #[test]
    fn reading_only_the_header_does_not_count_as_loaded() {
        let mut checks = vec![NOTHING, OPEN];
        checks.extend([NOTHING; 30]);
        assert_eq!(
            changes(&checks),
            [(0, Unloaded), (1, Loading), (22, Unloaded)]
        );
    }

    /// A pass can arrive before the next check, and the engine may keep the file open.
    #[test]
    fn pass_shows_that_the_model_is_loaded() {
        let mut tracker = LoadTracker::default();
        assert_eq!(tracker.update(OPEN, 0), [Loading]);
        tracker.set(Loaded);
        let known = Check {
            tensors_in_place: Some(true),
            ..OPEN
        };
        assert_eq!(tracker.update(known, 1_000_000_000), []);

        // There was no check before this pass, and the tensor addresses are unknown.
        let mut tracker = LoadTracker::default();
        tracker.set(Loaded);
        let unknown = Check {
            is_open: true,
            ..ROOM
        };
        assert_eq!(tracker.update(unknown, 0), []);
        assert_eq!(tracker.update(unknown, 1_000_000_000), []);
    }
}
