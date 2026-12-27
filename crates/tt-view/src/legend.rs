//! What the signs and the colours of a map mean, each in one line below it. The words themselves
//! stand in the tables of the signs and of the colours.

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

/// A sign or a colour, and the words for it, in full and in short.
struct Entry {
    mark: Span<'static>,
    words: [&'static str; 2],
}

/// The lines, the most important first. `passes` is the number of those that the window has.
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

/// The lines for the pages of one tensor. Its place stands in words above them, so without colours
/// there is nothing more to say about it.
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

/// What the legend leaves out first when it is too long: what a reader can guess, then what is
/// seldom seen.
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

/// Everything about every sign, for a picture on paper: there nobody can look it up. What says
/// something about the use stands at the left, and what only says where the bytes are at the right.
///
/// ```text
/// █ used in this pass                       · not used lately, in RAM
/// ▒ used one to three passes ago              blank: not used lately, not in RAM
/// ```
fn in_full(shown: &BTreeSet<Sign>) -> Vec<Line<'static>> {
    /// Where the right half begins, as on the page with the help.
    const RIGHT: usize = 42;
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
        // The words say that it is a blank.
        ' ' => String::new(),
        character => format!("{character} "),
    };
    Entry {
        mark: Span::styled(mark, PLAIN),
        words: entry.words,
    }
}

/// The entries side by side. When they do not fit, the words get shorter, the last ones first, and
/// then the gaps between them.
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

/// `passes that used it:  ▁ 1  ▂ 2  ▃ 4  ▄ 8  ▅ 16  ▆ 32  █ all 64  blank: none`. Some bars can be too
/// short, or a question mark can stand in their place.
fn bars(passes: u32, [at_least, unknown]: [bool; 2], width: u16) -> Line<'static> {
    let name = match (at_least, unknown) {
        (false, _) => "passes that used it:",
        (true, false) => "passes that used it, at least:",
        // All of it together would not fit.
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
        add('?', "not known".to_owned());
    }
    let blank = Span::styled("  blank: none", FAINT);
    if line.width() + blank.width() <= usize::from(width) {
        line.push_span(blank);
    }
    line
}

/// What the brightness means where there is no room for a sign.
fn brightness(seen: &Seen, window: bool, colours: Colours) -> Line<'static> {
    // Any place will do, as long as it has a colour.
    let coloured = |place: &Place| !matches!(place, Place::Unknown | Place::NotInRam);
    let place = seen.places().into_iter().find(coloured);
    let place = place.unwrap_or(Place::File);
    let words = if window {
        let fewer = match seen.uses_at_least() {
            true => "by at least one",
            false => "by fewer",
        };
        [
            format!("used by {OFTEN} passes or more"),
            fewer.into(),
            "by none".into(),
        ]
    } else {
        ["used", "used lately", "not used lately"].map(str::to_owned)
    };
    let lights = [Light::Bright, Light::Normal, Light::Dim];
    let mut line = Line::default();
    for (light, words) in lights.into_iter().zip(words) {
        line.push_span(block(place, light, colours));
        line.push_span(Span::styled(format!("{words}  "), FAINT));
    }
    if seen.use_unknown() {
        line.push_span(block(Place::Unknown, Light::Normal, colours));
        line.push_span(Span::styled("not known", FAINT));
    }
    line
}

/// `█ in RAM, from the file  █ from the disk in this pass  █ not in RAM`
fn places(places: &BTreeSet<Place>, window: bool, colours: Colours, width: u16) -> Line<'static> {
    let entries = PAINTS.iter().filter(|paint| places.contains(&paint.place));
    let entries = entries.map(|paint| Entry {
        mark: match paint.place {
            // On the map of a pass, only small signs have this colour, and never the bright one.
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
                    "the engine reads most of this row from a copy",
                    "mostly read from a copy",
                ],
            ),
            Letter::Gpu => (
                "g ",
                [
                    "most of this row is in the GPU's memory",
                    "mostly in the GPU's memory",
                ],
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

    /// Of the smallest window, without its edges.
    const WIDTH: u16 = 79;

    /// Every choice of signs that a map can show.
    fn choices() -> impl Iterator<Item = BTreeSet<Sign>> {
        (1_u32..1 << SIGNS.len()).map(|chosen| {
            let shown = SIGNS.iter().zip(0..);
            let shown = shown.filter(|(_, bit)| chosen >> bit & 1 == 1);
            shown.map(|(entry, _)| entry.sign).collect()
        })
    }

    #[test]
    fn whatever_the_map_shows_the_legend_fits_and_names_the_signs_that_matter() {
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
    fn on_paper_every_sign_is_explained_in_a_column_of_its_own() {
        for shown in choices() {
            let lines = in_full(&shown);
            let text: Vec<String> = lines.iter().map(ToString::to_string).collect();
            for entry in SIGNS.iter().filter(|entry| shown.contains(&entry.sign)) {
                let words = format!("{} {}", entry.character, entry.meaning);
                let begins = text.iter().find_map(|line| {
                    let before = line.find(&words)?;
                    Some(Span::raw(&line[..before]).width())
                });
                let column = if entry.is_about_the_use() { 0 } else { 42 };
                assert_eq!(begins, Some(column), "{words} in {text:#?}");
            }
            assert!(lines.iter().all(|line| line.width() <= usize::from(WIDTH)));
        }
    }

    #[test]
    fn what_is_seen_every_day_has_its_words_in_full() {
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
            "█ used  ● used, from disk  ▒ used lately  · in RAM  - partly  blank: not in RAM"
        );
        assert_eq!(
            signs(&shown.into(), 100).to_string(),
            "█ used  ● used, from disk  ▒ used lately  · in RAM  - partly in RAM  blank: not in RAM"
        );
        let more = [Sign::ReadAhead].into_iter().chain(shown).collect();
        assert_eq!(
            signs(&more, WIDTH).to_string(),
            "█ used  ● from disk  ○ unused  ▒ lately  · in RAM  - partly  blank: not in RAM"
        );
    }

    #[test]
    fn the_bars_are_explained_as_far_as_there_are_passes() {
        let text = |passes, unsure| bars(passes, unsure, WIDTH).to_string();
        assert_eq!(
            text(64, [false, false]),
            "passes that used it:  ▁ 1  ▂ 2  ▃ 4  ▄ 8  ▅ 16  ▆ 32  █ all 64  blank: none"
        );
        assert_eq!(
            text(5, [false, true]),
            "passes that used it:  ▁ 1  ▂ 2  ▃ 4  ? not known  blank: none"
        );
        // A reader can guess what a blank means.
        assert_eq!(
            text(64, [false, true]),
            "passes that used it:  ▁ 1  ▂ 2  ▃ 4  ▄ 8  ▅ 16  ▆ 32  █ all 64  ? not known"
        );
        assert_eq!(
            text(64, [true, false]),
            "passes that used it, at least:  ▁ 1  ▂ 2  ▃ 4  ▄ 8  ▅ 16  ▆ 32  █ all 64"
        );
        assert_eq!(
            text(64, [true, true]),
            "passes, at least:  ▁ 1  ▂ 2  ▃ 4  ▄ 8  ▅ 16  ▆ 32  █ all 64  ? not known"
        );
    }

    /// Without colours, letters say from where a row is read.
    #[test]
    fn the_words_about_the_letters_fit_the_smallest_window() {
        let text = |letters: &[Letter]| places_by_letter(letters, WIDTH).to_string();
        let copy = "c the engine reads most of this row from a copy";
        assert_eq!(text(&[Letter::Copy]), copy);
        assert_eq!(
            text(&[Letter::Copy, Letter::Gpu]),
            format!("{copy}  g mostly in the GPU's memory")
        );
    }
}
