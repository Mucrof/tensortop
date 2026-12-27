//! Tells from outside whether an engine loads a model, has it, or has given it back.
//!
//! While llama.cpp loads a model, one of its files is open. Before that it opens and closes the file
//! a few times, to read the header and to find out what fits into the memory. Once it has the model,
//! the file is mapped, or a copy lies in memory of the engine's own.

use tt_session::Presence;

/// Between two times that it opens the file, an engine leaves it closed for up to 25 ms.
/// ENGINE(llama.cpp b13710): common/fit.cpp common_fit_params
const CLOSED_NS: u64 = 40_000_000;
/// A file that was only looked into is closed for longer than that, and nothing comes of it.
const NOTHING_CAME_NS: u64 = 1_000_000_000;

/// What one look at the engine shows of a model.
#[derive(Clone, Copy, Default, Debug)]
pub struct Sight {
    /// One of its files is open.
    pub open: bool,
    /// One of its files is mapped.
    pub mapped: bool,
    /// A copy of it can be there, because the engine has so much memory of its own.
    pub room: bool,
    /// Its weights still lie where the work lists have named them. None when there was no list since
    /// it was loaded.
    pub in_place: Option<bool>,
}

/// What the engine has of a model, as far as anybody knows.
#[derive(Default)]
pub struct Stay {
    /// None while nobody has looked, and no pass has shown it.
    presence: Option<Presence>,
    /// What the last look has shown.
    last: Option<Sight>,
    /// Since when its files are closed, while it is loaded.
    closed_ns: Option<u64>,
}

impl Stay {
    /// Until somebody knows better, a model that was found is taken for loaded.
    pub fn presence(&self) -> Presence {
        self.presence.unwrap_or(Presence::Loaded)
    }

    /// Something else than a look has shown it, such as a pass.
    pub fn becomes(&mut self, presence: Presence) {
        (self.presence, self.closed_ns) = (Some(presence), None);
    }

    /// The next look can say that the load has ended.
    pub fn is_closed(&self) -> bool {
        self.closed_ns.is_some()
    }

    /// What has become of the model by this look, one after the other.
    pub fn look(&mut self, now: Sight, at_ns: u64) -> &'static [Presence] {
        use Presence::{Gone, Loaded, Loading};
        let before = self.last.replace(now).unwrap_or(now);
        let news: &[Presence] = match self.presence {
            None if now.open => &[Loading],
            None if now.mapped || now.room => &[],
            None => &[Gone],
            Some(Loaded) => {
                // As long as nobody has seen its weights and its file is not mapped, it is only possible
                // that the engine has it.
                let is_sure = now.in_place.is_some() || before.mapped;
                let is_there = match now.in_place {
                    Some(in_place) => in_place,
                    None if before.mapped => now.mapped,
                    None => now.mapped || now.room,
                };
                match (is_there, now.open) {
                    // Others can open the file of a loaded model as well, to read its header.
                    (true, true) if !is_sure && !before.open => &[Loading],
                    (true, _) => &[],
                    (false, true) => &[Loading],
                    // It was loaded again since the last look.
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
            // The memory of a small one stays with the engine when it is given back.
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

    /// What these looks say, one every 50 ms. Those that say nothing are left out.
    fn told(looks: &[Sight]) -> Vec<(usize, Presence)> {
        let mut stay = Stay::default();
        let looks = looks.iter().zip(0..).enumerate();
        let news = looks.flat_map(|(no, (sight, i))| {
            let news = stay.look(*sight, 50_000_000 * i);
            news.iter().map(move |presence| (no, *presence))
        });
        news.collect()
    }

    /// As b13710 does it: the header, a pause, what fits, a pause, and the load itself.
    #[test]
    fn a_load_is_seen_from_its_beginning_to_its_end() {
        let both = Sight {
            open: true,
            ..MAPPED
        };
        let mapped = [
            NOTHING, OPEN, NOTHING, OPEN, both, both, MAPPED, MAPPED, MAPPED,
        ];
        assert_eq!(told(&mapped), [(0, Gone), (1, Loading), (7, Loaded)]);
        let copied = [NOTHING, OPEN, NOTHING, OPEN, OPEN, OPEN, ROOM, ROOM, ROOM];
        assert_eq!(told(&copied), [(0, Gone), (1, Loading), (7, Loaded)]);
    }

    #[test]
    fn a_model_that_is_there_at_first_is_no_news() {
        assert_eq!(told(&[MAPPED, MAPPED]), []);
        assert_eq!(told(&[ROOM, ROOM]), []);
        // This one loads.
        assert_eq!(told(&[OPEN, OPEN]), [(0, Loading)]);
        // And this one is known by its name only.
        assert_eq!(told(&[NOTHING, NOTHING]), [(0, Gone)]);
    }

    #[test]
    fn a_model_that_was_given_back_can_come_again() {
        let again = [MAPPED, NOTHING, NOTHING, OPEN, MAPPED, MAPPED];
        assert_eq!(told(&again), [(1, Gone), (3, Loading), (5, Loaded)]);
        // A copy that is as large as the memory of the engine.
        let again = [ROOM, NOTHING, OPEN, ROOM, ROOM];
        assert_eq!(told(&again), [(1, Gone), (2, Loading), (4, Loaded)]);
        // Nobody looked while it loaded.
        assert_eq!(told(&[MAPPED, NOTHING, MAPPED]), [(1, Gone), (2, Loaded)]);
    }

    /// Only the places of its weights show that it was away.
    #[test]
    fn a_model_that_was_loaded_again_between_two_looks_was_gone() {
        let in_place = |mapped, in_place| Sight {
            mapped,
            in_place: Some(in_place),
            ..ROOM
        };
        let mapped = [in_place(true, true), in_place(true, false)];
        assert_eq!(told(&mapped), [(1, Gone), (1, Loaded)]);
        let copied = [in_place(false, true), in_place(false, false)];
        assert_eq!(told(&copied), [(1, Gone)]);
    }

    #[test]
    fn somebody_else_can_read_the_file_of_a_loaded_model() {
        let both = Sight {
            open: true,
            ..MAPPED
        };
        assert_eq!(told(&[MAPPED, both, MAPPED]), []);
        let known = Sight {
            in_place: Some(true),
            ..ROOM
        };
        let read = Sight {
            open: true,
            ..known
        };
        assert_eq!(told(&[known, read, known]), []);
        // Of this one nobody knows whether it was there at all.
        let read = Sight { open: true, ..ROOM };
        assert_eq!(told(&[ROOM, read]), [(1, Loading)]);
    }

    /// An engine that offers many models reads the header of each.
    #[test]
    fn a_file_that_was_only_looked_into_is_no_model_of_the_engine() {
        let mut looks = vec![NOTHING, OPEN];
        looks.extend([NOTHING; 30]);
        assert_eq!(told(&looks), [(0, Gone), (1, Loading), (22, Gone)]);
    }

    /// A pass can say it before a look does, and an engine can keep the file open.
    #[test]
    fn a_model_that_was_used_is_loaded() {
        let mut stay = Stay::default();
        assert_eq!(stay.look(OPEN, 0), [Loading]);
        stay.becomes(Loaded);
        let known = Sight {
            in_place: Some(true),
            ..OPEN
        };
        assert_eq!(stay.look(known, 1_000_000_000), []);

        // Nobody has looked at this one before, and nobody knows where its weights are.
        let mut stay = Stay::default();
        stay.becomes(Loaded);
        let unknown = Sight { open: true, ..ROOM };
        assert_eq!(stay.look(unknown, 0), []);
        assert_eq!(stay.look(unknown, 1_000_000_000), []);
    }
}
