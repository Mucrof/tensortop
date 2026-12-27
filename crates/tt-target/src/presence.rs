//! Detects from the outside whether an engine is loading a model, has it loaded, or has unloaded
//! it.
//!
//! llama.cpp keeps the model file open while it loads the model. Before that, it opens and closes
//! the file a few times to read the header and to check how much of the model fits into memory.
//! Once the model is loaded, the file is mapped, or the engine has a copy in anonymous memory.

use tt_session::Presence;

/// How long the files must stay closed before a loading model counts as loaded. llama.cpp can close
/// the file for up to 25 ms before it opens it again.
/// ENGINE(llama.cpp b13710): common/fit.cpp common_fit_params
const CLOSED_NS: u64 = 40_000_000;
/// If the model is neither mapped nor copied this long after its files were closed, the engine only
/// read the header.
const NOTHING_CAME_NS: u64 = 1_000_000_000;

/// What a single check of the engine shows about a model.
#[derive(Clone, Copy, Default, Debug)]
pub struct Sight {
    /// One of its files is open.
    pub open: bool,
    /// One of its files is mapped.
    pub mapped: bool,
    /// The engine uses enough anonymous memory to have a copy of the model.
    pub room: bool,
    /// Whether the tensors are still at the addresses from the compute graphs. `None` if there was
    /// no graph since the model was loaded.
    pub in_place: Option<bool>,
}

/// Tracks whether a model is loaded.
#[derive(Default)]
pub struct Stay {
    /// `None` until the first check or pass.
    presence: Option<Presence>,
    /// Result of the last check.
    last: Option<Sight>,
    /// When the files of a loading model were found closed. `None` if one is open or the model
    /// isn't loading.
    closed_ns: Option<u64>,
}

impl Stay {
    /// Returns the current state. A model counts as loaded until a check shows otherwise.
    pub fn presence(&self) -> Presence {
        self.presence.unwrap_or(Presence::Loaded)
    }

    /// Sets the state if something other than a check has shown it, such as a pass.
    pub fn becomes(&mut self, presence: Presence) {
        (self.presence, self.closed_ns) = (Some(presence), None);
    }

    /// Whether the files of a loading model are closed, so the next check may find that loading has
    /// finished.
    pub fn is_closed(&self) -> bool {
        self.closed_ns.is_some()
    }

    /// Updates the state from the result of a check. Returns the changes in order.
    pub fn look(&mut self, now: Sight, at_ns: u64) -> &'static [Presence] {
        use Presence::{Gone, Loaded, Loading};
        let before = self.last.replace(now).unwrap_or(now);
        let news: &[Presence] = match self.presence {
            None if now.open => &[Loading],
            None if now.mapped || now.room => &[],
            None => &[Gone],
            Some(Loaded) => {
                // Without a mapped file or known tensor locations, it's uncertain whether the model
                // is loaded.
                let is_sure = now.in_place.is_some() || before.mapped;
                let is_there = match now.in_place {
                    Some(in_place) => in_place,
                    None if before.mapped => now.mapped,
                    None => now.mapped || now.room,
                };
                match (is_there, now.open) {
                    // The engine can also open the file of a loaded model, for example to read the
                    // header.
                    (true, true) if !is_sure && !before.open => &[Loading],
                    (true, _) => &[],
                    (false, true) => &[Loading],
                    // It was unloaded and loaded again since the last check.
                    (false, false) if now.mapped => &[Gone, Loaded],
                    (false, false) => &[Gone],
                }
            }
            Some(Loading) if now.open => {
                self.closed_ns = None;
                &[]
            }
            Some(Loading) => {
                let closed_ns = *self.closed_ns.get_or_insert(at_ns);
                let closed_for = at_ns.saturating_sub(closed_ns);
                match now.mapped || now.room {
                    true if closed_for >= CLOSED_NS => &[Loaded],
                    false if closed_for >= NOTHING_CAME_NS => &[Gone],
                    _ => &[],
                }
            }
            Some(Gone) if now.open => &[Loading],
            Some(Gone) if now.mapped => &[Loaded],
            // `room` isn't enough here, because the engine's memory usage can stay high after it
            // unloads a small model.
            Some(Gone) => &[],
        };
        match news.last() {
            Some(last) => self.becomes(*last),
            None => self.presence = Some(self.presence()),
        }
        news
    }
}

#[cfg(test)]
mod tests {
    use Presence::{Gone, Loaded, Loading};

    use super::*;

    const NOTHING: Sight = Sight {
        open: false,
        mapped: false,
        room: false,
        in_place: None,
    };
    const OPEN: Sight = Sight {
        open: true,
        ..NOTHING
    };
    const MAPPED: Sight = Sight {
        mapped: true,
        ..NOTHING
    };
    const ROOM: Sight = Sight {
        room: true,
        ..NOTHING
    };

    /// Runs these checks 50 ms apart. Returns the changes, each with the index of the check.
    fn changes(looks: &[Sight]) -> Vec<(usize, Presence)> {
        let mut stay = Stay::default();
        let looks = looks.iter().zip(0..).enumerate();
        let news = looks.flat_map(|(no, (sight, i))| {
            let news = stay.look(*sight, 50_000_000 * i);
            news.iter().map(move |presence| (no, *presence))
        });
        news.collect()
    }

    /// llama.cpp b13710 opens the file to read the header, opens it again to check what fits into
    /// memory, and then loads the model.
    #[test]
    fn start_and_end_of_a_load_are_detected() {
        let both = Sight {
            open: true,
            ..MAPPED
        };
        let mapped = [
            NOTHING, OPEN, NOTHING, OPEN, both, both, MAPPED, MAPPED, MAPPED,
        ];
        assert_eq!(changes(&mapped), [(0, Gone), (1, Loading), (7, Loaded)]);
        let copied = [NOTHING, OPEN, NOTHING, OPEN, OPEN, OPEN, ROOM, ROOM, ROOM];
        assert_eq!(changes(&copied), [(0, Gone), (1, Loading), (7, Loaded)]);
    }

    #[test]
    fn model_loaded_before_the_first_check_is_not_reported() {
        assert_eq!(changes(&[MAPPED, MAPPED]), []);
        assert_eq!(changes(&[ROOM, ROOM]), []);
        // This one is still loading.
        assert_eq!(changes(&[OPEN, OPEN]), [(0, Loading)]);
        // This one was only named on the command line.
        assert_eq!(changes(&[NOTHING, NOTHING]), [(0, Gone)]);
    }

    #[test]
    fn unloaded_model_can_be_loaded_again() {
        let again = [MAPPED, NOTHING, NOTHING, OPEN, MAPPED, MAPPED];
        assert_eq!(changes(&again), [(1, Gone), (3, Loading), (5, Loaded)]);
        // The model was copied, and the engine's memory usage drops when it is unloaded.
        let again = [ROOM, NOTHING, OPEN, ROOM, ROOM];
        assert_eq!(changes(&again), [(1, Gone), (2, Loading), (4, Loaded)]);
        // There was no check while it was loading.
        assert_eq!(
            changes(&[MAPPED, NOTHING, MAPPED]),
            [(1, Gone), (2, Loaded)]
        );
    }

    /// Only the new tensor addresses show that the model was unloaded in between.
    #[test]
    fn reload_between_two_checks_is_detected() {
        let in_place = |mapped, in_place| Sight {
            mapped,
            in_place: Some(in_place),
            ..ROOM
        };
        let mapped = [in_place(true, true), in_place(true, false)];
        assert_eq!(changes(&mapped), [(1, Gone), (1, Loaded)]);
        let copied = [in_place(false, true), in_place(false, false)];
        assert_eq!(changes(&copied), [(1, Gone)]);
    }

    #[test]
    fn opening_the_file_of_a_loaded_model_is_not_a_reload() {
        let both = Sight {
            open: true,
            ..MAPPED
        };
        assert_eq!(changes(&[MAPPED, both, MAPPED]), []);
        let known = Sight {
            in_place: Some(true),
            ..ROOM
        };
        let read = Sight {
            open: true,
            ..known
        };
        assert_eq!(changes(&[known, read, known]), []);
        // It's uncertain whether this model was loaded at all, so opening its file counts as
        // loading.
        let read = Sight { open: true, ..ROOM };
        assert_eq!(changes(&[ROOM, read]), [(1, Loading)]);
    }

    /// A server that offers many models reads the header of each one.
    #[test]
    fn reading_only_the_header_does_not_count_as_loaded() {
        let mut looks = vec![NOTHING, OPEN];
        looks.extend([NOTHING; 30]);
        assert_eq!(changes(&looks), [(0, Gone), (1, Loading), (22, Gone)]);
    }

    /// A pass can arrive before the next check, and the engine may keep the file open.
    #[test]
    fn pass_shows_that_the_model_is_loaded() {
        let mut stay = Stay::default();
        assert_eq!(stay.look(OPEN, 0), [Loading]);
        stay.becomes(Loaded);
        let known = Sight {
            in_place: Some(true),
            ..OPEN
        };
        assert_eq!(stay.look(known, 1_000_000_000), []);

        // There was no check before this pass, and the tensor addresses are unknown.
        let mut stay = Stay::default();
        stay.becomes(Loaded);
        let unknown = Sight { open: true, ..ROOM };
        assert_eq!(stay.look(unknown, 0), []);
        assert_eq!(stay.look(unknown, 1_000_000_000), []);
    }
}
