//! Chooses the symbol and the color of a map cell from the facts in the session.
//!
//! The symbol shows whether something was used, and the color shows where its bytes are. The map
//! also has to work without colors, so if something wasn't used recently, its symbol shows whether
//! it's in RAM.

use tt_session::{
    Accessed, Amount, BytesByLocation, PassNumber, Residency, Stats, Usage, UseCount,
};

use crate::frame_data::UsageSource;
use crate::palette::{Brightness, DataLocation};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub(crate) enum Symbol {
    /// Read from disk, if there is no pass. Whether it was used is unknown then.
    Read,
    /// These two are only shown if the passes can't be traced.
    Accessed,
    AccessUnknown,
    Used,
    UsedFromDisk,
    ReadAhead,
    UsageUnknown,
    RecentlyUsed,
    Evicted,
    InRam,
    PartlyInRam,
    LocationUnknown,
    NotInRam,
}

/// Properties of a symbol. [`usage_symbol`] and [`ram_symbol`] decide when it applies.
pub(crate) struct Entry {
    pub symbol: Symbol,
    pub character: char,
    /// If a cell has several pieces, it shows the symbol with the lowest rank that applies to any
    /// of them. `None` if the symbol describes all bytes of the cell together.
    priority: Option<u8>,
    /// Brightness, which shows when something was used. `None` if that's unknown.
    pub brightness: Option<Brightness>,
    /// Description for the legend, and a shorter one in case there isn't enough room.
    pub descriptions: [&'static str; 2],
    /// Description for the help page, and for the legend of printed output, where the help page
    /// isn't available.
    pub help: &'static str,
}

impl Entry {
    /// Whether the symbol only shows how much is in RAM. The others describe use or disk reads.
    pub(crate) fn is_about_ram(&self) -> bool {
        self.priority.is_none()
    }

    /// Returns the description for the help page and for printed output. Without a pass, nothing is
    /// said about use.
    pub(crate) fn full_description(&self, source: UsageSource) -> &'static str {
        if self.is_about_ram() && source != UsageSource::Pass {
            self.descriptions[0]
        } else {
            self.help
        }
    }
}

/// Returns the symbols that can be on a map with this source, in legend order.
pub(crate) fn possible_symbols(source: UsageSource) -> impl Iterator<Item = &'static Entry> {
    SYMBOLS.iter().filter(move |entry| match entry.symbol {
        Symbol::Read => source != UsageSource::Pass,
        Symbol::Accessed | Symbol::AccessUnknown => source == UsageSource::AccessedBits,
        _ => source == UsageSource::Pass || entry.is_about_ram(),
    })
}

/// All symbols in legend order: first those that describe use or disk reads, then those that show
/// how much is in RAM.
const SYMBOLS: [Entry; 13] = [
    Entry {
        symbol: Symbol::Read,
        character: '●',
        priority: Some(1),
        brightness: Some(Brightness::Bright),
        descriptions: ["read from disk", "from disk"],
        help: "read from disk in the last second",
    },
    Entry {
        symbol: Symbol::Accessed,
        character: '█',
        priority: Some(2),
        brightness: Some(Brightness::Bright),
        descriptions: ["accessed", "accessed"],
        help: "accessed since the last check",
    },
    Entry {
        symbol: Symbol::AccessUnknown,
        character: '?',
        priority: Some(3),
        brightness: None,
        descriptions: ["access unknown", "unknown"],
        help: "unknown whether it was accessed",
    },
    Entry {
        symbol: Symbol::Used,
        character: '█',
        priority: Some(2),
        brightness: Some(Brightness::Bright),
        descriptions: ["used", "used"],
        help: "used in this pass",
    },
    Entry {
        symbol: Symbol::UsedFromDisk,
        character: '●',
        priority: Some(1),
        brightness: Some(Brightness::Bright),
        descriptions: ["used, from disk", "from disk"],
        help: "used, at least partly read from disk",
    },
    Entry {
        symbol: Symbol::ReadAhead,
        character: '○',
        priority: Some(4),
        brightness: Some(Brightness::Dim),
        descriptions: ["read, not used", "unused"],
        help: "read from disk but not used",
    },
    Entry {
        symbol: Symbol::UsageUnknown,
        character: '?',
        priority: Some(3),
        brightness: None,
        descriptions: ["usage unknown", "unknown"],
        help: "unknown whether it was used",
    },
    Entry {
        symbol: Symbol::RecentlyUsed,
        character: '▒',
        priority: Some(6),
        brightness: Some(Brightness::Normal),
        descriptions: ["used recently", "recent"],
        help: "used 1 to 3 passes ago",
    },
    Entry {
        symbol: Symbol::Evicted,
        character: 'x',
        priority: Some(5),
        brightness: Some(Brightness::Normal),
        descriptions: ["used recently, evicted", "evicted"],
        help: "used recently, evicted from RAM",
    },
    Entry {
        symbol: Symbol::InRam,
        character: '·',
        priority: None,
        brightness: Some(Brightness::Dim),
        descriptions: ["in RAM", "in RAM"],
        help: "not used recently, in RAM",
    },
    Entry {
        symbol: Symbol::PartlyInRam,
        character: '-',
        priority: None,
        brightness: Some(Brightness::Dim),
        descriptions: ["partly in RAM", "partly"],
        help: "not used recently, partly in RAM",
    },
    Entry {
        symbol: Symbol::LocationUnknown,
        character: '_',
        priority: None,
        brightness: Some(Brightness::Dim),
        descriptions: ["location unknown", "where?"],
        help: "not used recently, location unknown",
    },
    Entry {
        symbol: Symbol::NotInRam,
        character: ' ',
        priority: None,
        brightness: Some(Brightness::Dim),
        descriptions: ["blank: not in RAM", "blank: not in RAM"],
        help: "blank: not used recently, not in RAM",
    },
];

/// Something counts as recently used for this many passes after its last use.
const RECENT_PASSES: u64 = 3;

// Adjacent experts share the pages at their boundaries, so a small percentage says nothing about
// the expert itself.
/// Minimum percentage for something to count as read from disk, or as partly in RAM.
const MIN_PERCENT: u64 = 5;
/// Above this percentage, something counts as completely in RAM.
const FULL_PERCENT: u64 = 95;
/// An unused piece counts as read ahead if more than this percentage of its bytes in the file was
/// read from disk.
const READ_AHEAD_PERCENT: u64 = 50;

/// Symbol and location of a cell. The location determines the color.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct CellMark {
    pub symbol: Symbol,
    pub location: DataLocation,
}

/// How it's known whether the pieces of a cell were used. Corresponds to [`UsageSource`].
#[derive(Clone, Copy, Debug)]
pub(crate) enum Evidence<'a> {
    /// The number of the shown pass. What it used is in [`Stats`].
    Pass(PassNumber),
    /// One entry per piece.
    Accessed(&'a [Accessed]),
    None,
}

/// Returns what a cell with these pieces shows. Each piece has its own facts, because the sum of
/// two experts doesn't show whether the one that was read from disk is the one that was used.
///
/// The color only describes the pieces that the symbol is about. A used expert isn't gray just
/// because the others in its cell are not in RAM.
pub(crate) fn cell_mark(pieces: &[Stats], evidence: Evidence) -> CellMark {
    let symbols = || {
        let pieces = pieces.iter().enumerate();
        pieces.map(|(index, stats)| match evidence {
            Evidence::Pass(pass) => usage_symbol(stats, pass),
            Evidence::Accessed(accessed) => {
                read_symbol(stats).or_else(|| access_symbol(accessed.get(index)?))
            }
            Evidence::None => read_symbol(stats),
        })
    };
    let Some(symbol) = symbols()
        .flatten()
        .min_by_key(|symbol| symbol.entry().priority)
    else {
        return CellMark {
            symbol: ram_symbol(pieces),
            location: main_location(pieces),
        };
    };
    let about = pieces.iter().zip(symbols());
    let about = about.filter(|(_, other)| *other == Some(symbol));
    let about: Vec<Stats> = about.map(|(stats, _)| stats.clone()).collect();
    let location = if symbol == Symbol::Read || about.iter().any(is_from_disk) {
        DataLocation::Disk
    } else {
        main_location(&about)
    };
    CellMark { symbol, location }
}

/// Returns the symbol for the use of one piece by a pass. `None` if it was neither used recently nor
/// read from disk.
fn usage_symbol(stats: &Stats, pass: PassNumber) -> Option<Symbol> {
    let passes_since = |last: PassNumber| pass.0.saturating_sub(last.0);
    match stats.used {
        Usage::Yes(_) if is_from_disk(stats) => Some(Symbol::UsedFromDisk),
        Usage::Yes(_) => Some(Symbol::Used),
        Usage::Unknown(_) => Some(Symbol::UsageUnknown),
        Usage::No if is_from_disk(stats) => Some(Symbol::ReadAhead),
        Usage::No
            if stats
                .last_use
                .is_some_and(|last| passes_since(last) <= RECENT_PASSES) =>
        {
            match ram_symbol(std::slice::from_ref(stats)) {
                Symbol::NotInRam => Some(Symbol::Evicted),
                _ => Some(Symbol::RecentlyUsed),
            }
        }
        Usage::No => None,
    }
}

/// Returns the symbol for the disk reads of one piece without a pass. `None` if it wasn't read.
fn read_symbol(stats: &Stats) -> Option<Symbol> {
    let read = stats.disk.map_or(0, |disk| disk.read_bytes);
    is_enough_of_file(read, stats).then_some(Symbol::Read)
}

/// Returns the symbol for the accesses to one piece. `None` if no access was seen. That doesn't
/// prove that it wasn't used, so there is no symbol for it.
fn access_symbol(accessed: &Accessed) -> Option<Symbol> {
    let unknown = [
        accessed.table_bytes,
        accessed.shared_bytes,
        accessed.changed_bytes,
        accessed.not_mapped_bytes,
    ];
    if accessed.accessed_bytes > 0 {
        Some(Symbol::Accessed)
    } else {
        let is_unknown = unknown.iter().any(|bytes| *bytes > 0);
        is_unknown.then_some(Symbol::AccessUnknown)
    }
}

/// Whether enough of a piece was read from disk in this pass to show it. Read-ahead also loads file
/// pages that the engine doesn't need, even those of a tensor that it reads from a copy. For a used
/// piece, only the bytes that were both read and used count.
fn is_from_disk(stats: &Stats) -> bool {
    let Some(disk) = stats.disk else {
        return false;
    };
    let in_file = stats.locations.file.bytes();
    match stats.used {
        Usage::Yes(_) => is_enough(disk.used.bytes(), stats),
        Usage::Unknown(_) => is_enough_of_file(disk.read_bytes, stats),
        // If several passes share these numbers, another one may have used the bytes. If that's
        // unknown, don't show them as read ahead.
        Usage::No => match disk.used {
            Amount::Exactly(used) => {
                let unused = disk.read_bytes.saturating_sub(used);
                in_file > 0 && exceeds_percent(unused, in_file, READ_AHEAD_PERCENT)
            }
            Amount::AtLeast(_) => false,
        },
    }
}

/// Whether this many bytes of a piece are enough to show that it was read from disk.
fn is_enough(bytes: u64, stats: &Stats) -> bool {
    bytes > 0 && reaches_percent(bytes, stats.size_bytes, MIN_PERCENT)
}

/// The same for bytes that may not have been used. They don't matter if the engine reads a copy.
fn is_enough_of_file(bytes: u64, stats: &Stats) -> bool {
    stats.locations.file.bytes() > 0 && is_enough(bytes, stats)
}

/// Returns the symbol that shows how much of these pieces is in RAM. That includes GPU memory, so an
/// expert in the engine's expert cache counts even if the original isn't in RAM.
pub(crate) fn ram_symbol(pieces: &[Stats]) -> Symbol {
    let sum = |bytes: fn(&Residency) -> u64| {
        let pieces = pieces.iter();
        let locations = pieces.flat_map(|stats| stats.locations_with_cache.all());
        locations.map(|(_, at)| bytes(&at)).sum::<u64>()
    };
    let in_ram = sum(|at| at.in_ram_bytes);
    let unknown = sum(|at| at.unknown_bytes);
    let total = in_ram + unknown + sum(|at| at.not_in_ram_bytes);
    let symbol_of = |bytes: u64| {
        if bytes == total || exceeds_percent(bytes, total, FULL_PERCENT) {
            Symbol::InRam
        } else if reaches_percent(bytes, total, MIN_PERCENT) {
            Symbol::PartlyInRam
        } else {
            Symbol::NotInRam
        }
    };
    // Unknown bytes only matter if the symbol depends on whether they are in RAM.
    let least = symbol_of(in_ram);
    if least == symbol_of(in_ram + unknown) {
        least
    } else {
        Symbol::LocationUnknown
    }
}

/// Returns the location of most of the bytes. For an expert in the engine's expert cache, that's GPU
/// memory, because the GPU computes with this copy.
pub(crate) fn main_location(pieces: &[Stats]) -> DataLocation {
    let sum = |bytes: fn(&BytesByLocation) -> u64| {
        let pieces = pieces.iter();
        pieces.map(|f| bytes(&f.locations_with_cache)).sum::<u64>()
    };
    let locations = [
        (
            sum(|h| h.unknown.bytes() + h.file.unknown_bytes + copy_residency(h).unknown_bytes),
            DataLocation::Unknown,
        ),
        (
            sum(|h| h.file.not_in_ram_bytes + copy_residency(h).not_in_ram_bytes),
            DataLocation::NotInRam,
        ),
        (sum(|h| h.gpu.bytes()), DataLocation::Gpu),
        (sum(|h| copy_residency(h).in_ram_bytes), DataLocation::Copy),
        (sum(|h| h.file.in_ram_bytes), DataLocation::File),
    ];
    // On a tie, `max_by_key` returns the last entry of this list.
    let largest = locations.into_iter().max_by_key(|(bytes, _)| *bytes);
    largest.map_or(DataLocation::Unknown, |(_, location)| location)
}

fn copy_residency(locations: &BytesByLocation) -> Residency {
    Residency {
        in_ram_bytes: locations.repacked.in_ram_bytes + locations.copied.in_ram_bytes,
        not_in_ram_bytes: locations.repacked.not_in_ram_bytes + locations.copied.not_in_ram_bytes,
        unknown_bytes: locations.repacked.unknown_bytes + locations.copied.unknown_bytes,
    }
}

/// Whether `part` is more than `percent` percent of `total`.
fn exceeds_percent(part: u64, total: u64, percent: u64) -> bool {
    u128::from(part) * 100 > u128::from(total) * u128::from(percent)
}

fn reaches_percent(part: u64, total: u64, percent: u64) -> bool {
    u128::from(part) * 100 >= u128::from(total) * u128::from(percent)
}

impl Symbol {
    pub(crate) fn entry(self) -> &'static Entry {
        // Every symbol has an entry, so the fallback is never used.
        SYMBOLS
            .iter()
            .find(|entry| entry.symbol == self)
            .unwrap_or(&SYMBOLS[0])
    }
}

/// Returns a bar for the number of passes in the window that used something. Each step stands for
/// twice as many passes, because on a linear scale most used experts would be on the lowest step.
pub(crate) fn bar(count: UseCount) -> char {
    match count {
        UseCount {
            used: 0,
            unknown: 0,
        } => ' ',
        UseCount { used: 0, .. } => '?',
        UseCount { used, .. } => {
            let step = usize::try_from(used.ilog2()).unwrap_or(usize::MAX);
            BARS.get(step).copied().unwrap_or('█')
        }
    }
}

/// Returns the brightness for the number of passes in the window that used something, for cells
/// without room for a bar. `None` if the number is unknown.
pub(crate) fn brightness(count: UseCount) -> Option<Brightness> {
    match count.used {
        FREQUENT_USES.. => Some(Brightness::Bright),
        1.. => Some(Brightness::Normal),
        0 if count.unknown == 0 => Some(Brightness::Dim),
        0 => None,
    }
}

/// Minimum number of passes in the window for something to count as used often.
pub(crate) const FREQUENT_USES: u32 = 8;

/// Bars for 1, 2, 4, ... and 64 passes.
pub(crate) const BARS: [char; 7] = ['▁', '▂', '▃', '▄', '▅', '▆', '█'];
/// Number of passes in the window.
pub(crate) const WINDOW: u32 = 64;

#[cfg(test)]
mod tests {
    use tt_session::{DiskActivity, Reason};

    use super::*;

    const PASS: u64 = 10;

    /// 100 bytes in the file, all of them in RAM and not used.
    fn idle() -> Stats {
        in_ram(100)
    }

    fn in_ram(bytes: u64) -> Stats {
        let locations = BytesByLocation {
            file: Residency {
                in_ram_bytes: bytes,
                not_in_ram_bytes: 100 - bytes,
                unknown_bytes: 0,
            },
            ..BytesByLocation::default()
        };
        at(locations)
    }

    fn at(locations: BytesByLocation) -> Stats {
        Stats {
            size_bytes: 100,
            locations,
            locations_with_cache: locations,
            unused_cache: Amount::Exactly(0),
            used: Usage::No,
            disk: Some(DiskActivity::default()),
            last_use: None,
        }
    }

    fn copied(file: u64) -> BytesByLocation {
        BytesByLocation {
            file: known(file),
            repacked: known(100 - file),
            ..BytesByLocation::default()
        }
    }

    fn known(bytes: u64) -> Residency {
        Residency {
            in_ram_bytes: bytes,
            ..Residency::default()
        }
    }

    fn unknown(bytes: u64) -> Residency {
        Residency {
            unknown_bytes: bytes,
            ..Residency::default()
        }
    }

    trait With: Sized {
        fn used(self) -> Self;
        fn read(self, bytes: u64) -> Self;
        fn last_used(self, pass: u64) -> Self;
        fn use_unknown(self) -> Self;
    }

    impl With for Stats {
        fn used(self) -> Stats {
            Stats {
                used: Usage::Yes(Amount::Exactly(100)),
                last_use: Some(PassNumber(PASS)),
                ..self
            }
        }

        /// Reads some bytes from disk. If the piece was used, these bytes were used as well.
        fn read(self, read_bytes: u64) -> Stats {
            let used = matches!(self.used, Usage::Yes(_));
            let disk = DiskActivity {
                read_bytes,
                used: Amount::Exactly(if used { read_bytes } else { 0 }),
                ..DiskActivity::default()
            };
            Stats {
                disk: Some(disk),
                ..self
            }
        }

        fn last_used(self, pass: u64) -> Stats {
            Stats {
                last_use: Some(PassNumber(pass)),
                ..self
            }
        }

        fn use_unknown(self) -> Stats {
            Stats {
                used: Usage::Unknown(Reason::ComputedOnGpu),
                ..self
            }
        }
    }

    fn drawn(pieces: &[Stats]) -> (char, DataLocation) {
        let mark = cell_mark(pieces, Evidence::Pass(PassNumber(PASS)));
        (mark.symbol.entry().character, mark.location)
    }

    #[test]
    fn symbol_and_location_match_the_facts() {
        let gpu = BytesByLocation {
            gpu: known(100),
            ..BytesByLocation::default()
        };
        let lost = BytesByLocation {
            unknown: unknown(100),
            ..BytesByLocation::default()
        };
        for (what, stats, symbol, location) in [
            ("used", idle().used(), '█', DataLocation::File),
            (
                "used, read from disk",
                idle().used().read(100),
                '●',
                DataLocation::Disk,
            ),
            (
                "used, disk reads unknown",
                Stats {
                    disk: None,
                    ..idle().used()
                },
                '█',
                DataLocation::File,
            ),
            ("read, not used", idle().read(100), '○', DataLocation::Disk),
            (
                "used one pass ago",
                idle().last_used(9),
                '▒',
                DataLocation::File,
            ),
            (
                "used three passes ago",
                idle().last_used(7),
                '▒',
                DataLocation::File,
            ),
            (
                "used four passes ago",
                idle().last_used(6),
                '·',
                DataLocation::File,
            ),
            (
                "used recently, now evicted",
                in_ram(0).last_used(9),
                'x',
                DataLocation::NotInRam,
            ),
            (
                "used recently, half of it evicted",
                in_ram(50).last_used(9),
                '▒',
                DataLocation::File,
            ),
            ("in RAM", idle(), '·', DataLocation::File),
            ("not in RAM", in_ram(0), ' ', DataLocation::NotInRam),
            ("use unknown", idle().use_unknown(), '?', DataLocation::File),
            ("location unknown", at(lost), '_', DataLocation::Unknown),
            ("repacked", at(copied(0)).used(), '█', DataLocation::Copy),
            (
                "two thirds repacked",
                at(copied(33)).used(),
                '█',
                DataLocation::Copy,
            ),
            (
                "one third repacked",
                at(copied(67)).used(),
                '█',
                DataLocation::File,
            ),
            ("on the GPU", at(gpu).use_unknown(), '?', DataLocation::Gpu),
        ] {
            assert_eq!(drawn(&[stats]), (symbol, location), "{what}");
        }
    }

    #[test]
    fn small_percentages_are_ignored() {
        for (what, stats, symbol) in [
            ("4 % read", idle().used().read(4), '█'),
            ("5 % read", idle().used().read(5), '●'),
            ("half read ahead", idle().read(50), '·'),
            ("more than half read ahead", idle().read(51), '○'),
            ("4 % in RAM", in_ram(4), ' '),
            ("5 % in RAM", in_ram(5), '-'),
            ("95 % in RAM", in_ram(95), '-'),
            ("96 % in RAM", in_ram(96), '·'),
        ] {
            assert_eq!(drawn(&[stats]).0, symbol, "{what}");
        }
    }

    /// The engine has a copy of an expert in its expert cache, and the original was evicted.
    #[test]
    fn expert_in_the_expert_cache_is_shown_like_gpu_memory() {
        let cached = Stats {
            locations_with_cache: BytesByLocation {
                gpu: known(100),
                ..BytesByLocation::default()
            },
            ..in_ram(0)
        };
        for (what, stats, symbol) in [
            ("used", cached.clone().used(), '█'),
            ("used recently", cached.clone().last_used(9), '▒'),
            ("not used", cached, '·'),
        ] {
            assert_eq!(drawn(&[stats]), (symbol, DataLocation::Gpu), "{what}");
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
        let disk = Some(DiskActivity {
            read_bytes: 100,
            ..DiskActivity::default()
        });
        for (what, stats, symbol) in [
            ("used", at(copied(0)).used(), '█'),
            ("not used", at(copied(0)), '·'),
            ("use unknown", at(copied(0)).use_unknown(), '?'),
        ] {
            let stats = Stats { disk, ..stats };
            assert_eq!(drawn(&[stats]), (symbol, DataLocation::Copy), "{what}");
        }
    }

    /// Two passes share their disk reads, and the other one may have used these bytes.
    #[test]
    fn bytes_used_by_another_pass_are_not_shown_as_read_ahead() {
        let shared = |used| Stats {
            disk: Some(DiskActivity {
                read_bytes: 100,
                used,
                ..DiskActivity::default()
            }),
            ..idle().last_used(9)
        };
        let used = |amount| drawn(&[shared(amount)]);
        assert_eq!(used(Amount::Exactly(100)), ('▒', DataLocation::File));
        assert_eq!(used(Amount::AtLeast(0)), ('▒', DataLocation::File));
        assert_eq!(used(Amount::Exactly(0)), ('○', DataLocation::Disk));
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
        let symbols = ['●', '█', '?', '○', 'x', '▒'];
        for (first, symbol) in symbols.iter().enumerate() {
            let mut pieces = in_order[first..].to_vec();
            assert_eq!(drawn(&pieces).0, *symbol);
            pieces.reverse();
            assert_eq!(drawn(&pieces).0, *symbol);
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
            ('█', DataLocation::File)
        );
        assert_eq!(drawn(&[used, idle().read(100)]), ('█', DataLocation::File));
        assert_eq!(
            drawn(&[in_ram(0), in_ram(0), idle()]),
            ('-', DataLocation::NotInRam)
        );
    }

    #[test]
    fn unknown_bytes_only_matter_if_they_could_change_the_symbol() {
        let partly = |known, unknown_bytes| {
            let file = Residency {
                in_ram_bytes: known,
                not_in_ram_bytes: 100 - known - unknown_bytes,
                unknown_bytes,
            };
            at(BytesByLocation {
                file,
                ..BytesByLocation::default()
            })
        };
        assert_eq!(drawn(&[partly(98, 2)]).0, '·');
        assert_eq!(drawn(&[partly(40, 20)]).0, '-');
        assert_eq!(drawn(&[partly(0, 3)]).0, ' ');
        assert_eq!(drawn(&[partly(0, 50)]).0, '_');
        assert_eq!(drawn(&[partly(80, 20)]).0, '_');
    }

    /// Without a pass, it's unknown whether the engine used what was read.
    #[test]
    fn only_ram_and_disk_reads_are_shown_without_a_pass() {
        let of_file = |bytes| Stats {
            disk: Some(DiskActivity {
                used: Amount::AtLeast(0),
                read_bytes: bytes,
                ..DiskActivity::default()
            }),
            ..in_ram(50)
        };
        for (pieces, symbol, location) in [
            (vec![idle()], Symbol::InRam, DataLocation::File),
            (vec![in_ram(0)], Symbol::NotInRam, DataLocation::NotInRam),
            (vec![of_file(4)], Symbol::PartlyInRam, DataLocation::File),
            (vec![of_file(5)], Symbol::Read, DataLocation::Disk),
            (
                vec![in_ram(0), of_file(5)],
                Symbol::Read,
                DataLocation::Disk,
            ),
            // Read-ahead of the file next to a tensor that the engine reads from a copy.
            (
                vec![Stats {
                    disk: of_file(100).disk,
                    ..at(copied(0))
                }],
                Symbol::InRam,
                DataLocation::Copy,
            ),
        ] {
            let mark = cell_mark(&pieces, Evidence::None);
            assert_eq!(mark, CellMark { symbol, location }, "{pieces:?}");
            let mut possible = possible_symbols(UsageSource::None);
            assert!(possible.any(|entry| entry.symbol == symbol));
        }
    }

    #[test]
    fn accesses_are_shown_if_the_passes_cannot_be_traced() {
        let accessed = Accessed {
            accessed_bytes: 100,
            ..Accessed::default()
        };
        let not_seen = Accessed {
            not_seen_bytes: 100,
            never_seen_bytes: 100,
            ..Accessed::default()
        };
        let [table, shared, changed, not_mapped] = [
            |unknown: &mut Accessed| unknown.table_bytes = 100,
            |unknown: &mut Accessed| unknown.shared_bytes = 100,
            |unknown: &mut Accessed| unknown.changed_bytes = 100,
            |unknown: &mut Accessed| unknown.not_mapped_bytes = 100,
        ]
        .map(|set: fn(&mut Accessed)| {
            let mut unknown = Accessed::default();
            set(&mut unknown);
            unknown
        });
        let in_file = DataLocation::File;
        for (pieces, symbol, location) in [
            (vec![(idle(), accessed)], Symbol::Accessed, in_file),
            (vec![(idle(), not_seen)], Symbol::InRam, in_file),
            (
                vec![(in_ram(0), not_seen)],
                Symbol::NotInRam,
                DataLocation::NotInRam,
            ),
            (vec![(idle(), table)], Symbol::AccessUnknown, in_file),
            (vec![(idle(), shared)], Symbol::AccessUnknown, in_file),
            (vec![(idle(), changed)], Symbol::AccessUnknown, in_file),
            (vec![(idle(), not_mapped)], Symbol::AccessUnknown, in_file),
            // A certain access is more important than an unknown one, and a disk read than both. The
            // color only describes the piece with the symbol.
            (
                vec![
                    (in_ram(0), shared),
                    (idle(), accessed),
                    (in_ram(0), not_seen),
                ],
                Symbol::Accessed,
                in_file,
            ),
            (
                vec![(idle(), not_seen), (in_ram(0), shared)],
                Symbol::AccessUnknown,
                DataLocation::NotInRam,
            ),
            (
                vec![(idle(), accessed), (idle().read(100), not_seen)],
                Symbol::Read,
                DataLocation::Disk,
            ),
        ] {
            let (stats, accessed): (Vec<Stats>, Vec<Accessed>) = pieces.into_iter().unzip();
            let mark = cell_mark(&stats, Evidence::Accessed(&accessed));
            assert_eq!(mark, CellMark { symbol, location }, "{accessed:?}");
            let mut possible = possible_symbols(UsageSource::AccessedBits);
            assert!(possible.any(|entry| entry.symbol == symbol));
        }
    }

    #[test]
    fn every_symbol_on_a_map_has_its_own_character() {
        for source in [
            UsageSource::Pass,
            UsageSource::AccessedBits,
            UsageSource::None,
        ] {
            for entry in possible_symbols(source) {
                assert_eq!(entry.symbol.entry().character, entry.character);
                let is_same =
                    possible_symbols(source).filter(|other| other.character == entry.character);
                assert_eq!(is_same.count(), 1, "{}", entry.character);
            }
        }
    }

    #[test]
    fn each_bar_step_doubles_the_number_of_passes() {
        let known = |used| UseCount { used, unknown: 0 };
        let bars: String = [0, 1, 2, 3, 4, 8, 16, 32, 63, 64]
            .map(|used| bar(known(used)))
            .iter()
            .collect();
        assert_eq!(bars, " ▁▂▂▃▄▅▆▆█");
        assert_eq!(
            bar(UseCount {
                used: 0,
                unknown: 1
            }),
            '?'
        );
        assert_eq!(
            bar(UseCount {
                used: 2,
                unknown: 9
            }),
            '▂'
        );
        let levels = [0, 1, 7, 8, 64].map(|used| brightness(known(used)));
        let [none, few, many] = [Brightness::Dim, Brightness::Normal, Brightness::Bright].map(Some);
        assert_eq!(levels, [none, few, few, many, many]);
        assert_eq!(
            brightness(UseCount {
                used: 0,
                unknown: 1
            }),
            None
        );
    }
}
