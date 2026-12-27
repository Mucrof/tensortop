//! Chooses the symbol and the color of a map cell from the facts in the session.
//!
//! The symbol shows whether something was used, and the color shows where its bytes are. The map
//! also has to work without colors, so if something wasn't used recently, its symbol shows whether
//! it's in RAM.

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

/// Properties of a symbol. [`of_piece`] and [`of_place`] decide when it applies.
pub(crate) struct Entry {
    pub sign: Sign,
    pub character: char,
    /// If a cell has several pieces, it shows the symbol with the lowest rank that applies to any
    /// of them. `None` if the symbol describes all bytes of the cell together.
    rank: Option<u8>,
    /// Brightness, which shows when something was used. `None` if that's unknown.
    pub light: Option<Light>,
    /// Description for the legend, and a shorter one in case there isn't enough room.
    pub words: [&'static str; 2],
    /// Description for the help page, and for the legend of printed output, where the help page
    /// isn't available.
    pub meaning: &'static str,
}

impl Entry {
    /// Whether the symbol describes use. The others only show how much is in RAM.
    pub(crate) fn is_about_the_use(&self) -> bool {
        self.rank.is_some()
    }
}

/// All symbols in legend order: first those that describe use, then those that show how much is in
/// RAM.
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
        meaning: "used, at least partly read from disk",
    },
    Entry {
        sign: Sign::ReadAhead,
        character: '○',
        rank: Some(4),
        light: Some(Light::Dim),
        words: ["read, not used", "unused"],
        meaning: "read from disk but not used",
    },
    Entry {
        sign: Sign::UseUnknown,
        character: '?',
        rank: Some(3),
        light: None,
        words: ["usage unknown", "unknown"],
        meaning: "unknown whether it was used",
    },
    Entry {
        sign: Sign::UsedLately,
        character: '▒',
        rank: Some(6),
        light: Some(Light::Normal),
        words: ["used recently", "recent"],
        meaning: "used 1 to 3 passes ago",
    },
    Entry {
        sign: Sign::Dropped,
        character: 'x',
        rank: Some(5),
        light: Some(Light::Normal),
        words: ["used recently, evicted", "evicted"],
        meaning: "used recently, evicted from RAM",
    },
    Entry {
        sign: Sign::InRam,
        character: '·',
        rank: None,
        light: Some(Light::Dim),
        words: ["in RAM", "in RAM"],
        meaning: "not used recently, in RAM",
    },
    Entry {
        sign: Sign::PartlyInRam,
        character: '-',
        rank: None,
        light: Some(Light::Dim),
        words: ["partly in RAM", "partly"],
        meaning: "not used recently, partly in RAM",
    },
    Entry {
        sign: Sign::PlaceUnknown,
        character: '_',
        rank: None,
        light: Some(Light::Dim),
        words: ["location unknown", "where?"],
        meaning: "not used recently, location unknown",
    },
    Entry {
        sign: Sign::NotInRam,
        character: ' ',
        rank: None,
        light: Some(Light::Dim),
        words: ["blank: not in RAM", "blank: not in RAM"],
        meaning: "blank: not used recently, not in RAM",
    },
];

/// Something counts as recently used for this many passes after its last use.
const LATELY: u64 = 3;

// Adjacent experts share the pages at their boundaries, so a small percentage says nothing about
// the expert itself.
/// Minimum percentage for something to count as read from disk, or as partly in RAM.
const SOME: u64 = 5;
/// Above this percentage, something counts as completely in RAM.
const NEARLY_ALL: u64 = 95;
/// An unused piece counts as read ahead if more than this percentage of its bytes in the file was
/// read from disk.
const READ_AHEAD: u64 = 50;

/// Symbol and location of a cell. The location determines the color.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Mark {
    pub sign: Sign,
    pub place: Place,
}

/// Returns what a cell with these pieces shows. Each piece has its own facts, because the sum of
/// two experts doesn't show whether the one that was read from disk is the one that was used.
///
/// The color only describes the pieces that the symbol is about. A used expert isn't gray just
/// because the others in its cell are not in RAM.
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

/// Returns the symbol for the use of one piece. `None` if it was neither used recently nor read
/// ahead.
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

/// Whether enough of a piece was read from disk in this pass to show it. Read-ahead also loads file
/// pages that the engine doesn't need, even those of a tensor that it reads from a copy. For a used
/// piece, only the bytes that were both read and used count.
fn from_disk(facts: &Facts) -> bool {
    let Some(disk) = facts.disk else {
        return false;
    };
    let in_file = facts.homes.file.bytes();
    let some = |bytes| bytes > 0 && at_least(bytes, facts.size_bytes, SOME);
    match facts.used {
        Use::Yes(_) => some(disk.used.bytes()),
        Use::Unknown(_) => in_file > 0 && some(disk.read_bytes),
        // If several passes share these numbers, another one may have used the bytes. If that's
        // unknown, don't show them as read ahead.
        Use::No => match disk.used {
            Amount::Exactly(used) => {
                let unused = disk.read_bytes.saturating_sub(used);
                in_file > 0 && above(unused, in_file, READ_AHEAD)
            }
            Amount::AtLeast(_) => false,
        },
    }
}

/// Returns the symbol that shows how much of these pieces is in RAM.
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
    // Unknown bytes only matter if the symbol depends on whether they are in RAM.
    let least = sign(in_ram);
    if least == sign(in_ram + unknown) {
        least
    } else {
        Sign::PlaceUnknown
    }
}

/// Returns the location of most of the bytes.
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
    // On a tie, `max_by_key` returns the last entry of this list.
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

/// Whether `part` is more than `percent` percent of `whole`.
fn above(part: u64, whole: u64, percent: u64) -> bool {
    u128::from(part) * 100 > u128::from(whole) * u128::from(percent)
}

fn at_least(part: u64, whole: u64, percent: u64) -> bool {
    u128::from(part) * 100 >= u128::from(whole) * u128::from(percent)
}

impl Sign {
    pub(crate) fn entry(self) -> &'static Entry {
        // Every symbol has an entry, so the fallback is never used.
        SIGNS
            .iter()
            .find(|entry| entry.sign == self)
            .unwrap_or(&SIGNS[0])
    }
}

/// Returns a bar for the number of passes in the window that used something. Each step stands for
/// twice as many passes, because on a linear scale most used experts would be on the lowest step.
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

/// Returns the brightness for the number of passes in the window that used something, for cells
/// without room for a bar. `None` if the number is unknown.
pub(crate) fn light_of(uses: Uses) -> Option<Light> {
    match uses.used {
        OFTEN.. => Some(Light::Bright),
        1.. => Some(Light::Normal),
        0 if uses.unknown == 0 => Some(Light::Dim),
        0 => None,
    }
}

/// Minimum number of passes in the window for something to count as used often.
pub(crate) const OFTEN: u32 = 8;

/// Bars for 1, 2, 4, ... and 64 passes.
pub(crate) const BARS: [char; 7] = ['▁', '▂', '▃', '▄', '▅', '▆', '█'];
/// Number of passes in the window.
pub(crate) const WINDOW: u32 = 64;

#[cfg(test)]
mod tests {
    use tt_session::{FromDisk, Reason};

    use super::*;

    const PASS: u64 = 10;

    /// 100 bytes in the file, all of them in RAM and not used.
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

        /// Reads some bytes from disk. If the piece was used, these bytes were used as well.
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
    fn symbol_and_location_match_the_facts() {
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
                "used, read from disk",
                idle().used().read(100),
                '●',
                Place::Disk,
            ),
            (
                "used, disk reads unknown",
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
                "used recently, now evicted",
                in_ram(0).last_used(9),
                'x',
                Place::NotInRam,
            ),
            (
                "used recently, half of it evicted",
                in_ram(50).last_used(9),
                '▒',
                Place::File,
            ),
            ("in RAM", idle(), '·', Place::File),
            ("not in RAM", in_ram(0), ' ', Place::NotInRam),
            ("use unknown", idle().use_unknown(), '?', Place::File),
            ("location unknown", at(lost), '_', Place::Unknown),
            ("repacked", at(copied(0)).used(), '█', Place::Copy),
            (
                "two thirds repacked",
                at(copied(33)).used(),
                '█',
                Place::Copy,
            ),
            (
                "one third repacked",
                at(copied(67)).used(),
                '█',
                Place::File,
            ),
            ("on the GPU", at(gpu).use_unknown(), '?', Place::Gpu),
        ] {
            assert_eq!(drawn(&[facts]), (sign, place), "{what}");
        }
    }

    #[test]
    fn small_percentages_are_ignored() {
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

    /// The engine reads 30 of the 100 bytes from the file. The others are repacked.
    #[test]
    fn read_ahead_is_relative_to_the_bytes_in_the_file() {
        assert_eq!(drawn(&[at(copied(30)).read(20)]).0, '○');
        assert_eq!(drawn(&[at(copied(30)).read(15)]).0, '·');
    }

    /// Read-ahead for an adjacent tensor can also load the file pages of a repacked one, but the
    /// engine doesn't use them.
    #[test]
    fn file_reads_are_ignored_for_repacked_tensors() {
        let arrives = Some(FromDisk {
            read_bytes: 100,
            ..FromDisk::default()
        });
        for (what, facts, sign) in [
            ("used", at(copied(0)).used(), '█'),
            ("not used", at(copied(0)), '·'),
            ("use unknown", at(copied(0)).use_unknown(), '?'),
        ] {
            let facts = Facts {
                disk: arrives,
                ..facts
            };
            assert_eq!(drawn(&[facts]), (sign, Place::Copy), "{what}");
        }
    }

    /// Two passes share their disk reads, and the other one may have used these bytes.
    #[test]
    fn bytes_used_by_another_pass_are_not_shown_as_read_ahead() {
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
    fn cell_shows_the_symbol_with_the_lowest_rank() {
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
    fn unused_cell_shows_how_much_of_all_pieces_is_in_ram() {
        assert_eq!(drawn(&[idle(), idle()]).0, '·');
        assert_eq!(drawn(&[idle(), in_ram(0)]).0, '-');
        assert_eq!(drawn(&[in_ram(0), in_ram(8)]).0, ' ');
        assert_eq!(drawn(&[idle(), in_ram(92)]).0, '·');
    }

    /// The other experts in the cell of a used one may be evicted or read ahead.
    #[test]
    fn color_only_depends_on_pieces_with_the_shown_symbol() {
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

    #[test]
    fn unknown_bytes_only_matter_if_they_could_change_the_symbol() {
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
    fn nothing_is_recently_used_before_the_first_pass() {
        let mark = mark(&[idle()], None);
        assert_eq!(mark.sign, Sign::InRam);
    }

    #[test]
    fn every_symbol_in_the_table_has_its_own_character() {
        for entry in &SIGNS {
            assert_eq!(entry.sign.entry().character, entry.character);
            let same = SIGNS
                .iter()
                .filter(|other| other.character == entry.character);
            assert_eq!(same.count(), 1, "{}", entry.character);
        }
    }

    #[test]
    fn each_bar_step_doubles_the_number_of_passes() {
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
