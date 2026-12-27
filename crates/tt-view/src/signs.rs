//! What a cell of the map says: a sign and a colour, made of what the session knows.
//!
//! The sign says whether something was used. The colour says where its bytes are. The map can be
//! read without colours, so for what was not used lately the sign says where the bytes are as well.

use tt_session::{Amount, AtHome, Facts, Homes, PassNo, Use, Uses};

use crate::palette::{Light, Place};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub(crate) enum Sign {
    Used,
    UsedFromDisk,
    ReadAhead,
    UseUnknown,
    UsedLately,
    Dropped,
    InRam,
    PartlyInRam,
    PlaceUnknown,
    NotInRam,
}

/// Everything about a sign except when it applies, which [`of_piece`] and [`of_place`] say.
pub(crate) struct Entry {
    pub sign: Sign,
    pub character: char,
    /// A cell with several pieces shows the sign with the lowest number that applies to any of
    /// them. The signs without a number are about all bytes of the cell together.
    rank: Option<u8>,
    /// When it was used, as the brightness says it. None when that is not known.
    pub light: Option<Light>,
    /// For the legend, and in fewer letters when there are many signs.
    pub words: [&'static str; 2],
    /// For the help, and for a legend on paper, where nobody can press a key for the help.
    pub meaning: &'static str,
}

impl Entry {
    /// The other signs only say how much is in RAM.
    pub(crate) fn is_about_the_use(&self) -> bool {
        self.rank.is_some()
    }
}

/// All signs, in the order of the legend: first those that say something about the use, then those
/// that say how much is in RAM.
pub(crate) const SIGNS: [Entry; 10] = [
    Entry {
        sign: Sign::Used,
        character: '█',
        rank: Some(2),
        light: Some(Light::Bright),
        words: ["used", "used"],
        meaning: "used in this pass",
    },
    Entry {
        sign: Sign::UsedFromDisk,
        character: '●',
        rank: Some(1),
        light: Some(Light::Bright),
        words: ["used, from disk", "from disk"],
        meaning: "used, at least partly from the disk",
    },
    Entry {
        sign: Sign::ReadAhead,
        character: '○',
        rank: Some(4),
        light: Some(Light::Dim),
        words: ["read, not used", "unused"],
        meaning: "read from the disk, but not used",
    },
    Entry {
        sign: Sign::UseUnknown,
        character: '?',
        rank: Some(3),
        light: None,
        words: ["use not known", "not known"],
        meaning: "nobody knows whether it was used",
    },
    Entry {
        sign: Sign::UsedLately,
        character: '▒',
        rank: Some(6),
        light: Some(Light::Normal),
        words: ["used lately", "lately"],
        meaning: "used one to three passes ago",
    },
    Entry {
        sign: Sign::Dropped,
        character: 'x',
        rank: Some(5),
        light: Some(Light::Normal),
        words: ["used lately, dropped", "dropped"],
        meaning: "used lately, but no longer in RAM",
    },
    Entry {
        sign: Sign::InRam,
        character: '·',
        rank: None,
        light: Some(Light::Dim),
        words: ["in RAM", "in RAM"],
        meaning: "not used lately, in RAM",
    },
    Entry {
        sign: Sign::PartlyInRam,
        character: '-',
        rank: None,
        light: Some(Light::Dim),
        words: ["partly in RAM", "partly"],
        meaning: "not used lately, partly in RAM",
    },
    Entry {
        sign: Sign::PlaceUnknown,
        character: '_',
        rank: None,
        light: Some(Light::Dim),
        words: ["place not known", "where?"],
        meaning: "not used lately, place not known",
    },
    Entry {
        sign: Sign::NotInRam,
        character: ' ',
        rank: None,
        light: Some(Light::Dim),
        words: ["blank: not in RAM", "blank: not in RAM"],
        meaning: "blank: not used lately, not in RAM",
    },
];

/// So many passes after its last use, something still counts as used lately.
const LATELY: u64 = 3;

// Neighbouring experts share their first and last page, so a small share says nothing about an
// expert itself.
/// From this share on, in percent, something that was used counts as read from the disk, and
/// something counts as being in RAM at all.
const SOME: u64 = 5;
/// Above this share something counts as wholly in RAM.
const NEARLY_ALL: u64 = 95;
/// Above this share of its bytes in the file, something counts as read without being used.
const READ_AHEAD: u64 = 50;

/// What a cell shows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Mark {
    pub sign: Sign,
    pub place: Place,
}

/// The sign and the place of a cell. The facts are asked for each of its pieces, because the sum of
/// two experts does not say whether the one that was read is the one that was used. A reader takes
/// the sign and its colour for one statement, so the colour is about the pieces that the sign is
/// about: a used expert is not grey because the others in its cell are not in RAM.
pub(crate) fn mark(pieces: &[Facts], pass: Option<PassNo>) -> Mark {
    let signs = || pieces.iter().map(|facts| of_piece(facts, pass));
    let Some(sign) = signs().flatten().min_by_key(|sign| sign.entry().rank) else {
        return Mark {
            sign: of_place(pieces),
            place: place_of(pieces),
        };
    };
    let about = pieces.iter().zip(signs());
    let about = about.filter(|(_, other)| *other == Some(sign));
    let about: Vec<Facts> = about.map(|(facts, _)| facts.clone()).collect();
    let place = if about.iter().any(from_disk) {
        Place::Disk
    } else {
        place_of(&about)
    };
    Mark { sign, place }
}

/// The sign for the use of one piece. None when it was not used lately.
fn of_piece(facts: &Facts, pass: Option<PassNo>) -> Option<Sign> {
    let ago = |last: PassNo| Some(pass?.0.saturating_sub(last.0));
    match facts.used {
        Use::Yes(_) if from_disk(facts) => Some(Sign::UsedFromDisk),
        Use::Yes(_) => Some(Sign::Used),
        Use::Unknown(_) => Some(Sign::UseUnknown),
        Use::No if from_disk(facts) => Some(Sign::ReadAhead),
        Use::No
            if facts
                .last_use
                .and_then(ago)
                .is_some_and(|ago| ago <= LATELY) =>
        {
            match of_place(std::slice::from_ref(facts)) {
                Sign::NotInRam => Some(Sign::Dropped),
                _ => Some(Sign::UsedLately),
            }
        }
        Use::No => None,
    }
}

/// Whether enough of a piece came from the disk in this pass to say so. The kernel reads more of the
/// file than somebody asked for, also of a tensor that the engine reads from a copy. So of what was
/// used only that counts which was read and used.
fn from_disk(facts: &Facts) -> bool {
    let Some(disk) = facts.disk else {
        return false;
    };
    let in_file = facts.homes.file.bytes();
    let some = |bytes| bytes > 0 && at_least(bytes, facts.size_bytes, SOME);
    match facts.used {
        Use::Yes(_) => some(disk.used.bytes()),
        Use::Unknown(_) => in_file > 0 && some(disk.read_bytes),
        // Of several passes that share these numbers another one can have used it. When nobody knows
        // whether one did, it is not called read for nothing.
        Use::No => match disk.used {
            Amount::Exactly(used) => {
                let unused = disk.read_bytes.saturating_sub(used);
                in_file > 0 && above(unused, in_file, READ_AHEAD)
            }
            Amount::AtLeast(_) => false,
        },
    }
}

/// The sign for the share of all bytes that is in RAM.
pub(crate) fn of_place(pieces: &[Facts]) -> Sign {
    let sum = |bytes: fn(&AtHome) -> u64| {
        let homes = pieces.iter().flat_map(|facts| facts.homes.all());
        homes.map(|(_, at)| bytes(&at)).sum::<u64>()
    };
    let in_ram = sum(|at| at.in_ram_bytes);
    let unknown = sum(|at| at.unknown_bytes);
    let whole = in_ram + unknown + sum(|at| at.not_in_ram_bytes);
    let sign = |bytes: u64| {
        if bytes == whole || above(bytes, whole, NEARLY_ALL) {
            Sign::InRam
        } else if at_least(bytes, whole, SOME) {
            Sign::PartlyInRam
        } else {
            Sign::NotInRam
        }
    };
    // What is not known can lie in RAM or not. It matters only when the two give another sign.
    let least = sign(in_ram);
    if least == sign(in_ram + unknown) {
        least
    } else {
        Sign::PlaceUnknown
    }
}

/// The place that holds most of the bytes.
pub(crate) fn place_of(pieces: &[Facts]) -> Place {
    let sum = |bytes: fn(&Homes) -> u64| pieces.iter().map(|f| bytes(&f.homes)).sum::<u64>();
    let places = [
        (
            sum(|h| h.unknown.bytes() + h.file.unknown_bytes + copies(h).unknown_bytes),
            Place::Unknown,
        ),
        (
            sum(|h| h.file.not_in_ram_bytes + copies(h).not_in_ram_bytes),
            Place::NotInRam,
        ),
        (sum(|h| h.gpu.bytes()), Place::Gpu),
        (sum(|h| copies(h).in_ram_bytes), Place::Copy),
        (sum(|h| h.file.in_ram_bytes), Place::File),
    ];
    // Of two that hold the same, the last one in this list.
    let most = places.into_iter().max_by_key(|(bytes, _)| *bytes);
    most.map_or(Place::Unknown, |(_, place)| place)
}

fn copies(homes: &Homes) -> AtHome {
    AtHome {
        in_ram_bytes: homes.converted.in_ram_bytes + homes.copied.in_ram_bytes,
        not_in_ram_bytes: homes.converted.not_in_ram_bytes + homes.copied.not_in_ram_bytes,
        unknown_bytes: homes.converted.unknown_bytes + homes.copied.unknown_bytes,
    }
}

/// Whether a part is more than so many percent of a whole.
fn above(part: u64, whole: u64, percent: u64) -> bool {
    u128::from(part) * 100 > u128::from(whole) * u128::from(percent)
}

fn at_least(part: u64, whole: u64, percent: u64) -> bool {
    u128::from(part) * 100 >= u128::from(whole) * u128::from(percent)
}

impl Sign {
    pub(crate) fn entry(self) -> &'static Entry {
        // The test below holds every sign against the table.
        SIGNS
            .iter()
            .find(|entry| entry.sign == self)
            .unwrap_or(&SIGNS[0])
    }
}

/// How many of the last passes used something, as a bar. Every step stands for twice as many: on
/// an even scale most of what is used at all would stand on the lowest one.
pub(crate) fn bar(uses: Uses) -> char {
    match uses {
        Uses {
            used: 0,
            unknown: 0,
        } => ' ',
        Uses { used: 0, .. } => '?',
        Uses { used, .. } => {
            let step = usize::try_from(used.ilog2()).unwrap_or(usize::MAX);
            BARS.get(step).copied().unwrap_or('█')
        }
    }
}

/// How bright something is by the number of the last passes that used it, where there is no room
/// for a bar. None when nobody knows it.
pub(crate) fn light_of(uses: Uses) -> Option<Light> {
    match uses.used {
        OFTEN.. => Some(Light::Bright),
        1.. => Some(Light::Normal),
        0 if uses.unknown == 0 => Some(Light::Dim),
        0 => None,
    }
}

/// So many of the last passes, or more, count as often.
pub(crate) const OFTEN: u32 = 8;

/// For one pass, two, four, and so on.
pub(crate) const BARS: [char; 7] = ['▁', '▂', '▃', '▄', '▅', '▆', '█'];
/// The passes that a bar can count.
pub(crate) const WINDOW: u32 = 64;

#[cfg(test)]
mod tests {
    use tt_session::{FromDisk, Reason};

    use super::*;

    const PASS: u64 = 10;

    /// 100 bytes in the file, all of them in RAM. Nobody has used them.
    fn idle() -> Facts {
        in_ram(100)
    }

    fn in_ram(bytes: u64) -> Facts {
        let homes = Homes {
            file: AtHome {
                in_ram_bytes: bytes,
                not_in_ram_bytes: 100 - bytes,
                unknown_bytes: 0,
            },
            ..Homes::default()
        };
        at(homes)
    }

    fn at(homes: Homes) -> Facts {
        Facts {
            size_bytes: 100,
            homes,
            beside_copy: Amount::Exactly(0),
            used: Use::No,
            disk: Some(FromDisk::default()),
            last_use: None,
        }
    }

    fn copied(file: u64) -> Homes {
        Homes {
            file: known(file),
            converted: known(100 - file),
            ..Homes::default()
        }
    }

    fn known(bytes: u64) -> AtHome {
        AtHome {
            in_ram_bytes: bytes,
            ..AtHome::default()
        }
    }

    fn unknown(bytes: u64) -> AtHome {
        AtHome {
            unknown_bytes: bytes,
            ..AtHome::default()
        }
    }

    trait With: Sized {
        fn used(self) -> Self;
        fn read(self, bytes: u64) -> Self;
        fn last_used(self, pass: u64) -> Self;
        fn use_unknown(self) -> Self;
    }

    impl With for Facts {
        fn used(self) -> Facts {
            Facts {
                used: Use::Yes(Amount::Exactly(100)),
                last_use: Some(PassNo(PASS)),
                ..self
            }
        }

        /// Whoever has used it has used these bytes, too.
        fn read(self, read_bytes: u64) -> Facts {
            let used = matches!(self.used, Use::Yes(_));
            let disk = FromDisk {
                read_bytes,
                used: Amount::Exactly(if used { read_bytes } else { 0 }),
                ..FromDisk::default()
            };
            Facts {
                disk: Some(disk),
                ..self
            }
        }

        fn last_used(self, pass: u64) -> Facts {
            Facts {
                last_use: Some(PassNo(pass)),
                ..self
            }
        }

        fn use_unknown(self) -> Facts {
            Facts {
                used: Use::Unknown(Reason::ComputedOnGpu),
                ..self
            }
        }
    }

    fn drawn(pieces: &[Facts]) -> (char, Place) {
        let mark = mark(pieces, Some(PassNo(PASS)));
        (mark.sign.entry().character, mark.place)
    }

    #[test]
    fn a_sign_says_what_the_words_about_it_say() {
        let gpu = Homes {
            gpu: known(100),
            ..Homes::default()
        };
        let lost = Homes {
            unknown: unknown(100),
            ..Homes::default()
        };
        for (what, facts, sign, place) in [
            ("used", idle().used(), '█', Place::File),
            (
                "used, from the disk",
                idle().used().read(100),
                '●',
                Place::Disk,
            ),
            (
                "used, and nobody watched the disk",
                Facts {
                    disk: None,
                    ..idle().used()
                },
                '█',
                Place::File,
            ),
            ("read, not used", idle().read(100), '○', Place::Disk),
            ("used one pass ago", idle().last_used(9), '▒', Place::File),
            (
                "used three passes ago",
                idle().last_used(7),
                '▒',
                Place::File,
            ),
            (
                "used four passes ago",
                idle().last_used(6),
                '·',
                Place::File,
            ),
            (
                "used lately, now dropped",
                in_ram(0).last_used(9),
                'x',
                Place::NotInRam,
            ),
            (
                "used lately, half of it dropped",
                in_ram(50).last_used(9),
                '▒',
                Place::File,
            ),
            ("in RAM", idle(), '·', Place::File),
            ("not in RAM", in_ram(0), ' ', Place::NotInRam),
            (
                "nobody knows whether it was used",
                idle().use_unknown(),
                '?',
                Place::File,
            ),
            ("nobody knows where it is", at(lost), '_', Place::Unknown),
            ("a copy", at(copied(0)).used(), '█', Place::Copy),
            (
                "two slices copied, one not",
                at(copied(33)).used(),
                '█',
                Place::Copy,
            ),
            (
                "one slice copied, two not",
                at(copied(67)).used(),
                '█',
                Place::File,
            ),
            ("on the GPU", at(gpu).use_unknown(), '?', Place::Gpu),
        ] {
            assert_eq!(drawn(&[facts]), (sign, place), "{what}");
        }
    }

    /// Neighbouring experts share pages, so a few bytes say nothing about an expert.
    #[test]
    fn a_small_share_does_not_count() {
        for (what, facts, sign) in [
            ("4 % read", idle().used().read(4), '█'),
            ("5 % read", idle().used().read(5), '●'),
            ("half read ahead", idle().read(50), '·'),
            ("more than half read ahead", idle().read(51), '○'),
            ("4 % in RAM", in_ram(4), ' '),
            ("5 % in RAM", in_ram(5), '-'),
            ("95 % in RAM", in_ram(95), '-'),
            ("96 % in RAM", in_ram(96), '·'),
        ] {
            assert_eq!(drawn(&[facts]).0, sign, "{what}");
        }
    }

    /// What was read ahead can only be what the engine reads in the file.
    #[test]
    fn read_ahead_counts_the_bytes_in_the_file_and_not_those_of_a_copy() {
        assert_eq!(drawn(&[at(copied(30)).read(20)]).0, '○');
        assert_eq!(drawn(&[at(copied(30)).read(15)]).0, '·');
    }

    /// The kernel reads the pages of the file for a neighbour, and the engine reads the copy.
    #[test]
    fn what_arrives_of_the_file_says_nothing_about_a_copy() {
        let arrives = Some(FromDisk {
            read_bytes: 100,
            ..FromDisk::default()
        });
        for (what, facts, sign) in [
            ("used", at(copied(0)).used(), '█'),
            ("not used", at(copied(0)), '·'),
            ("nobody knows", at(copied(0)).use_unknown(), '?'),
        ] {
            let facts = Facts {
                disk: arrives,
                ..facts
            };
            assert_eq!(drawn(&[facts]), (sign, Place::Copy), "{what}");
        }
    }

    /// Two passes share what they read from the disk, and only one of them used this.
    #[test]
    fn what_another_pass_has_used_was_not_read_for_nothing() {
        let shared = |used| Facts {
            disk: Some(FromDisk {
                read_bytes: 100,
                used,
                ..FromDisk::default()
            }),
            ..idle().last_used(9)
        };
        let used = |amount| drawn(&[shared(amount)]);
        assert_eq!(used(Amount::Exactly(100)), ('▒', Place::File));
        assert_eq!(used(Amount::AtLeast(0)), ('▒', Place::File));
        assert_eq!(used(Amount::Exactly(0)), ('○', Place::Disk));
    }

    #[test]
    fn a_cell_with_several_pieces_shows_the_first_sign_that_applies_to_one_of_them() {
        let in_order = [
            idle().used().read(100),
            idle().used(),
            idle().use_unknown(),
            idle().read(100),
            in_ram(0).last_used(9),
            idle().last_used(9),
        ];
        let signs = ['●', '█', '?', '○', 'x', '▒'];
        for (first, sign) in signs.iter().enumerate() {
            let mut pieces = in_order[first..].to_vec();
            assert_eq!(drawn(&pieces).0, *sign);
            pieces.reverse();
            assert_eq!(drawn(&pieces).0, *sign);
        }
    }

    #[test]
    fn a_cell_that_nothing_used_shows_the_share_of_all_its_bytes() {
        assert_eq!(drawn(&[idle(), idle()]).0, '·');
        assert_eq!(drawn(&[idle(), in_ram(0)]).0, '-');
        assert_eq!(drawn(&[in_ram(0), in_ram(8)]).0, ' ');
        assert_eq!(drawn(&[idle(), in_ram(92)]).0, '·');
    }

    /// Half of the experts of a cell can be on the disk while the used one is in RAM.
    #[test]
    fn the_colour_is_that_of_the_pieces_that_the_sign_is_about() {
        let used = idle().used();
        assert_eq!(
            drawn(&[used.clone(), in_ram(0), in_ram(0)]),
            ('█', Place::File)
        );
        assert_eq!(drawn(&[used, idle().read(100)]), ('█', Place::File));
        assert_eq!(
            drawn(&[in_ram(0), in_ram(0), idle()]),
            ('-', Place::NotInRam)
        );
    }

    /// Bytes at an unknown place change a sign only when they could.
    #[test]
    fn a_place_that_is_not_known_shows_only_where_it_matters() {
        let partly = |known, unknown_bytes| {
            let file = AtHome {
                in_ram_bytes: known,
                not_in_ram_bytes: 100 - known - unknown_bytes,
                unknown_bytes,
            };
            at(Homes {
                file,
                ..Homes::default()
            })
        };
        assert_eq!(drawn(&[partly(98, 2)]).0, '·');
        assert_eq!(drawn(&[partly(40, 20)]).0, '-');
        assert_eq!(drawn(&[partly(0, 3)]).0, ' ');
        assert_eq!(drawn(&[partly(0, 50)]).0, '_');
        assert_eq!(drawn(&[partly(80, 20)]).0, '_');
    }

    #[test]
    fn before_the_first_pass_nothing_was_used_lately() {
        let mark = mark(&[idle()], None);
        assert_eq!(mark.sign, Sign::InRam);
    }

    #[test]
    fn every_sign_stands_once_in_the_table_with_a_character_of_its_own() {
        for entry in &SIGNS {
            assert_eq!(entry.sign.entry().character, entry.character);
            let same = SIGNS
                .iter()
                .filter(|other| other.character == entry.character);
            assert_eq!(same.count(), 1, "{}", entry.character);
        }
    }

    #[test]
    fn a_bar_doubles_with_every_step() {
        let known = |used| Uses { used, unknown: 0 };
        let bars: String = [0, 1, 2, 3, 4, 8, 16, 32, 63, 64]
            .map(|used| bar(known(used)))
            .iter()
            .collect();
        assert_eq!(bars, " ▁▂▂▃▄▅▆▆█");
        assert_eq!(
            bar(Uses {
                used: 0,
                unknown: 1
            }),
            '?'
        );
        assert_eq!(
            bar(Uses {
                used: 2,
                unknown: 9
            }),
            '▂'
        );
        let lights = [0, 1, 7, 8, 64].map(|used| light_of(known(used)));
        let [none, few, many] = [Light::Dim, Light::Normal, Light::Bright].map(Some);
        assert_eq!(lights, [none, few, few, many, many]);
        assert_eq!(
            light_of(Uses {
                used: 0,
                unknown: 1
            }),
            None
        );
    }
}
