//! The legend below a map: one line for the symbols and one for the colors. The descriptions
//! themselves are in [`SIGNS`] and [`PAINTS`].

use std::collections::BTreeSet;

use ratatui::style::Style;
use ratatui::text::{Line, Span};

use crate::Colours;
use crate::beside::Letter;
use crate::live::Look;
use crate::palette::{Light, PAINTS, Place, shade};
use crate::paper::{FAINT, PLAIN};
use crate::seen::Seen;
use crate::signs::{BARS, OFTEN, SIGNS, Sign, WINDOW};

/// A symbol or color with its description, in full and shortened.
struct Entry {
    mark: Span<'static>,
    words: [&'static str; 2],
}

/// Returns the lines of the legend, the most important one first. `passes` is the number of passes
/// in the window.
pub(crate) fn lines(
    seen: &Seen,
    look: &Look,
    passes: u32,
    letters: &[Letter],
    colours: Colours,
    width: u16,
    printed: bool,
) -> Vec<Line<'static>> {
    let first = match (look.halves, look.window) {
        (true, window) => vec![brightness(seen, window, colours)],
        (false, true) => {
            let unsure = [seen.uses_at_least(), seen.uses_unknown()];
            vec![bars(passes, unsure, width)]
        }
        (false, false) if printed => in_full(&look.shown),
        (false, false) => vec![signs(&look.shown, width)],
    };
    let second = match colours {
        Colours::None => places_by_letter(letters, width),
        Colours::Full | Colours::Of256 | Colours::Of16 => {
            places(&seen.places(), look.window, colours, width)
        }
    };
    let lines = first.into_iter().chain([second]);
    lines.filter(|line| line.width() > 0).collect()
}

/// Returns the legend for the pages of a tensor. Its location is also written above them, so
/// without colors only the symbols need an explanation.
pub(crate) fn of_pages(
    shown: &BTreeSet<Sign>,
    in_places: &BTreeSet<Place>,
    colours: Colours,
    width: u16,
) -> Vec<Line<'static>> {
    let mut lines = vec![signs(shown, width)];
    if colours != Colours::None {
        lines.push(places(in_places, false, colours, width));
    }
    lines.retain(|line| line.width() > 0);
    lines
}

/// Symbols that are left out if the legend is too long, in this order: first those whose meaning is
/// easy to guess, then the rare ones.
const LEFT_OUT: [Sign; 4] = [
    Sign::UseUnknown,
    Sign::PlaceUnknown,
    Sign::ReadAhead,
    Sign::Dropped,
];

/// `█ used  ● used, from disk  ▒ used lately  · in RAM  - partly  blank: not in RAM`
fn signs(shown: &BTreeSet<Sign>, width: u16) -> Line<'static> {
    let mut listed: Vec<Sign> = SIGNS.iter().map(|entry| entry.sign).collect();
    listed.retain(|sign| shown.contains(sign));
    let mut left_out = LEFT_OUT.iter();
    loop {
        let entries: Vec<Entry> = listed.iter().map(|sign| of_sign(*sign)).collect();
        let line = one_line(&entries, width);
        let next = left_out
            .next()
            .filter(|_| line.width() > usize::from(width));
        let Some(next) = next else {
            return line;
        };
        listed.retain(|sign| sign != next);
    }
}

/// Lists the symbols with their full descriptions, for printed output, where the help page isn't
/// available. Symbols that describe use are on the left, those that only show how much is in RAM
/// are on the right.
///
/// ```text
/// █ used in this pass                     · not used recently, in RAM
/// ▒ used 1 to 3 passes ago                  blank: not used recently, not in RAM
/// ```
fn in_full(shown: &BTreeSet<Sign>) -> Vec<Line<'static>> {
    /// Column of the right half. The longest description on the left ends two columns before it.
    const RIGHT: usize = 40;
    let shown = SIGNS.iter().filter(|entry| shown.contains(&entry.sign));
    let (left, right): (Vec<_>, Vec<_>) = shown.partition(|entry| entry.is_about_the_use());
    let rows = 0..left.len().max(right.len());
    let lines = rows.map(|row| {
        let mut line = Line::default();
        for (column, half) in [(0, &left), (RIGHT, &right)] {
            if let Some(entry) = half.get(row) {
                line.push_span(" ".repeat(column.saturating_sub(line.width())));
                line.push_span(Span::styled(format!("{} ", entry.character), PLAIN));
                line.push_span(Span::styled(entry.meaning, FAINT));
            }
        }
        line
    });
    lines.collect()
}

fn of_sign(sign: Sign) -> Entry {
    let entry = sign.entry();
    let mark = match entry.character {
        // The description itself says `blank`.
        ' ' => String::new(),
        character => format!("{character} "),
    };
    Entry {
        mark: Span::styled(mark, PLAIN),
        words: entry.words,
    }
}

/// Returns the entries next to each other. If they don't fit, the descriptions are shortened,
/// starting with the last one, and then the gaps between them.
fn one_line(entries: &[Entry], width: u16) -> Line<'static> {
    let line = |shortened: usize, gap: &'static str| -> Line<'static> {
        let in_full = entries.len().saturating_sub(shortened);
        let mut line = Line::default();
        for (place, Entry { mark, words }) in entries.iter().enumerate() {
            if place > 0 {
                line.push_span(gap);
            }
            let [full, short] = words;
            line.push_span(mark.clone());
            line.push_span(Span::styled(
                if place < in_full { *full } else { *short },
                FAINT,
            ));
        }
        line
    };
    (0..=entries.len())
        .map(|shortened| line(shortened, "  "))
        .find(|line| line.width() <= usize::from(width))
        .unwrap_or_else(|| line(entries.len(), " "))
}

/// `passes using it:  ▁ 1  ▂ 2  ▃ 4  ▄ 8  ▅ 16  ▆ 32  █ all 64  blank: none`
///
/// `at_least` is set if some bars only show a lower bound, `unknown` if some cells have a question
/// mark instead of a bar.
fn bars(passes: u32, [at_least, unknown]: [bool; 2], width: u16) -> Line<'static> {
    let name = match (at_least, unknown) {
        (false, _) => "passes using it:",
        (true, false) => "passes using it, at least:",
        // The full text wouldn't fit.
        (true, true) => "passes, at least:",
    };
    let mut line = Line::from(Span::styled(name, FAINT));
    let mut add = |sign: char, words: String| {
        line.push_span(Span::styled(format!("  {sign} "), PLAIN));
        line.push_span(Span::styled(words, FAINT));
    };
    for (bar, step) in BARS.into_iter().zip(0..) {
        match 1_u32 << step {
            WINDOW if passes >= WINDOW => add(bar, format!("all {WINDOW}")),
            number if number <= passes => add(bar, number.to_string()),
            _ => {}
        }
    }
    if unknown {
        add('?', "unknown".to_owned());
    }
    let blank = Span::styled("  blank: none", FAINT);
    if line.width() + blank.width() <= usize::from(width) {
        line.push_span(blank);
    }
    line
}

/// Explains the brightness of half-height cells, which have no room for a symbol.
fn brightness(seen: &Seen, window: bool, colours: Colours) -> Line<'static> {
    // Any location with a color will do.
    let coloured = |place: &Place| !matches!(place, Place::Unknown | Place::NotInRam);
    let place = seen.places().into_iter().find(coloured);
    let place = place.unwrap_or(Place::File);
    let words = if window {
        let fewer = match seen.uses_at_least() {
            true => "by at least one",
            false => "by fewer",
        };
        [
            format!("used by {OFTEN} or more passes"),
            fewer.into(),
            "by none".into(),
        ]
    } else {
        ["used", "used recently", "not used recently"].map(str::to_owned)
    };
    let lights = [Light::Bright, Light::Normal, Light::Dim];
    let mut line = Line::default();
    for (light, words) in lights.into_iter().zip(words) {
        line.push_span(block(place, light, colours));
        line.push_span(Span::styled(format!("{words}  "), FAINT));
    }
    if seen.use_unknown() {
        line.push_span(block(Place::Unknown, Light::Normal, colours));
        line.push_span(Span::styled("unknown", FAINT));
    }
    line
}

/// `█ in RAM, from the file  █ read from disk in this pass  █ not in RAM`
fn places(places: &BTreeSet<Place>, window: bool, colours: Colours, width: u16) -> Line<'static> {
    let entries = PAINTS.iter().filter(|paint| places.contains(&paint.place));
    let entries = entries.map(|paint| Entry {
        mark: match paint.place {
            // On the map of a single pass, only small symbols have this color, and none is bright.
            Place::NotInRam if !window => block(paint.place, Light::Normal, colours),
            _ => block(paint.place, Light::Bright, colours),
        },
        words: paint.words,
    });
    one_line(&entries.collect::<Vec<_>>(), width)
}

fn block(place: Place, light: Light, colours: Colours) -> Span<'static> {
    Span::styled("█ ", Style::new().fg(shade(place, light, colours)))
}

fn places_by_letter(letters: &[Letter], width: u16) -> Line<'static> {
    let entries = letters.iter().map(|letter| {
        let (mark, words) = match letter {
            Letter::Copy => (
                "c ",
                [
                    "most of this row is read from a copy",
                    "mostly read from a copy",
                ],
            ),
            Letter::Gpu => (
                "g ",
                ["most of this row is in GPU memory", "mostly in GPU memory"],
            ),
        };
        Entry {
            mark: Span::styled(mark, PLAIN),
            words,
        }
    });
    one_line(&entries.collect::<Vec<_>>(), width)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The smallest window has 80 columns, and the first one stays empty.
    const WIDTH: u16 = 79;

    /// Returns every combination of symbols.
    fn choices() -> impl Iterator<Item = BTreeSet<Sign>> {
        (1_u32..1 << SIGNS.len()).map(|chosen| {
            let shown = SIGNS.iter().zip(0..);
            let shown = shown.filter(|(_, bit)| chosen >> bit & 1 == 1);
            shown.map(|(entry, _)| entry.sign).collect()
        })
    }

    #[test]
    fn legend_fits_and_only_omits_unimportant_symbols() {
        for shown in choices() {
            let line = signs(&shown, WIDTH);
            assert!(line.width() <= usize::from(WIDTH), "{line}");
            let text = line.to_string();
            for sign in &shown {
                let [full, short] = sign.entry().words;
                let named = text.contains(full) || text.contains(short);
                assert!(
                    named || LEFT_OUT.contains(sign),
                    "{sign:?} is not in {text}"
                );
            }
        }
    }

    #[test]
    fn printed_legend_has_the_full_descriptions_in_two_columns() {
        for shown in choices() {
            let lines = in_full(&shown);
            let text: Vec<String> = lines.iter().map(ToString::to_string).collect();
            for entry in SIGNS.iter().filter(|entry| shown.contains(&entry.sign)) {
                let words = format!("{} {}", entry.character, entry.meaning);
                let begins = text.iter().find_map(|line| {
                    let before = line.find(&words)?;
                    Some(Span::raw(&line[..before]).width())
                });
                let column = if entry.is_about_the_use() { 0 } else { 40 };
                assert_eq!(begins, Some(column), "{words} in {text:#?}");
            }
            assert!(lines.iter().all(|line| line.width() <= usize::from(WIDTH)));
        }
    }

    #[test]
    fn descriptions_are_only_shortened_as_far_as_necessary() {
        let shown = [
            Sign::Used,
            Sign::UsedFromDisk,
            Sign::UsedLately,
            Sign::InRam,
            Sign::PartlyInRam,
            Sign::NotInRam,
        ];
        assert_eq!(
            signs(&shown.into(), WIDTH).to_string(),
            "█ used  ● used, from disk  ▒ recent  · in RAM  - partly  blank: not in RAM"
        );
        assert_eq!(
            signs(&shown.into(), 100).to_string(),
            "█ used  ● used, from disk  ▒ used recently  · in RAM  - partly in RAM  blank: not in RAM"
        );
        let more = [Sign::ReadAhead].into_iter().chain(shown).collect();
        assert_eq!(
            signs(&more, WIDTH).to_string(),
            "█ used  ● from disk  ○ unused  ▒ recent  · in RAM  - partly  blank: not in RAM"
        );
    }

    #[test]
    fn bar_legend_only_lists_steps_that_can_occur() {
        let text = |passes, unsure| bars(passes, unsure, WIDTH).to_string();
        assert_eq!(
            text(64, [false, false]),
            "passes using it:  ▁ 1  ▂ 2  ▃ 4  ▄ 8  ▅ 16  ▆ 32  █ all 64  blank: none"
        );
        assert_eq!(
            text(5, [false, true]),
            "passes using it:  ▁ 1  ▂ 2  ▃ 4  ? unknown  blank: none"
        );
        // `blank: none` is left out if it doesn't fit.
        assert_eq!(
            text(64, [false, true]),
            "passes using it:  ▁ 1  ▂ 2  ▃ 4  ▄ 8  ▅ 16  ▆ 32  █ all 64  ? unknown"
        );
        assert_eq!(
            text(64, [true, false]),
            "passes using it, at least:  ▁ 1  ▂ 2  ▃ 4  ▄ 8  ▅ 16  ▆ 32  █ all 64"
        );
        assert_eq!(
            text(64, [true, true]),
            "passes, at least:  ▁ 1  ▂ 2  ▃ 4  ▄ 8  ▅ 16  ▆ 32  █ all 64  ? unknown"
        );
    }

    #[test]
    fn letter_legend_fits_the_smallest_window() {
        let text = |letters: &[Letter]| places_by_letter(letters, WIDTH).to_string();
        let copy = "c most of this row is read from a copy";
        assert_eq!(text(&[Letter::Copy]), copy);
        assert_eq!(
            text(&[Letter::Copy, Letter::Gpu]),
            format!("{copy}  g most of this row is in GPU memory")
        );
    }
}
