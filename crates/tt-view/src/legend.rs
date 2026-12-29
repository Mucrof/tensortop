//! The legend below a map: one line for the symbols and one for the colors. The descriptions
//! themselves are in the modules `symbols` and `palette`.

use std::collections::BTreeSet;

use ratatui::style::Style;
use ratatui::text::{Line, Span};

use crate::ColorSupport;
use crate::canvas::{DIM, PLAIN};
use crate::live::ViewSettings;
use crate::map_cells::MapCells;
use crate::map_text::LocationLetter;
use crate::palette::{Brightness, DataLocation, LOCATION_COLORS, cell_color};
use crate::symbols::{BARS, FREQUENT_USES, Symbol, WINDOW, possible_symbols};

/// A symbol or color with its description, in full and shortened.
struct Entry {
    symbol: Span<'static>,
    descriptions: [&'static str; 2],
}

/// Returns the lines of the legend, the most important one first. `passes` is the number of passes
/// in the window.
pub(crate) fn lines(
    cells: &MapCells,
    settings: &ViewSettings,
    passes: u32,
    letters: &[LocationLetter],
    colors: ColorSupport,
    width: u16,
    printed: bool,
) -> Vec<Line<'static>> {
    let has_pass = cells.has_pass;
    let window = settings.window && has_pass;
    let first = match (settings.half_rows, window) {
        // The brightness shows when something was used.
        (true, _) if !has_pass => Vec::new(),
        (true, window) => vec![brightness(cells, window, colors)],
        (false, true) => {
            let uncertain = [cells.has_lower_bounds(), cells.has_unknown_counts()];
            vec![bars(passes, uncertain, width)]
        }
        (false, false) if printed => full(&settings.shown_symbols, has_pass),
        (false, false) => vec![symbols(&settings.shown_symbols, has_pass, width)],
    };
    let second = match colors {
        ColorSupport::None => location_letters(letters, width),
        ColorSupport::Full | ColorSupport::Ansi256 | ColorSupport::Ansi16 => {
            let visible = cells.locations(settings.half_rows);
            locations(&visible, has_pass, window, colors, width)
        }
    };
    let lines = first.into_iter().chain([second]);
    lines.filter(|line| line.width() > 0).collect()
}

/// Returns the legend for the pages of a tensor. Its location is also written above them, so
/// without colors only the symbols need an explanation.
pub(crate) fn strip_legend(
    visible: &BTreeSet<Symbol>,
    shown_locations: &BTreeSet<DataLocation>,
    colors: ColorSupport,
    width: u16,
) -> Vec<Line<'static>> {
    // These symbols and locations have the same description with and without a pass.
    let mut lines = vec![symbols(visible, true, width)];
    if colors != ColorSupport::None {
        lines.push(locations(shown_locations, true, false, colors, width));
    }
    lines.retain(|line| line.width() > 0);
    lines
}

/// Symbols that are left out if the legend is too long, in this order: first those whose meaning is
/// easy to guess, then the rare ones.
const OMIT_ORDER: [Symbol; 4] = [
    Symbol::UsageUnknown,
    Symbol::LocationUnknown,
    Symbol::ReadAhead,
    Symbol::Evicted,
];

/// `█ used  ● used, from disk  ▒ used lately  · in RAM  - partly  blank: not in RAM`
fn symbols(symbols: &BTreeSet<Symbol>, has_pass: bool, width: u16) -> Line<'static> {
    let listed = possible_symbols(has_pass).map(|entry| entry.symbol);
    let mut listed: Vec<Symbol> = listed.filter(|symbol| symbols.contains(symbol)).collect();
    let mut omitted = OMIT_ORDER.iter();
    loop {
        let entries: Vec<Entry> = listed.iter().map(|symbol| entry(*symbol)).collect();
        let line = one_line(&entries, width);
        let next = omitted.next().filter(|_| line.width() > usize::from(width));
        let Some(next) = next else {
            return line;
        };
        listed.retain(|symbol| symbol != next);
    }
}

/// Lists the symbols with their full descriptions, for printed output, where the help page isn't
/// available. Symbols that describe use or disk reads are on the left, those that only show how
/// much is in RAM are on the right.
///
/// ```text
/// █ used in this pass                     · not used recently, in RAM
/// ▒ used 1 to 3 passes ago                  blank: not used recently, not in RAM
/// ```
fn full(symbols: &BTreeSet<Symbol>, has_pass: bool) -> Vec<Line<'static>> {
    /// Column of the right half. The longest description on the left ends two columns before it.
    const RIGHT_COLUMN: usize = 40;
    let shown = possible_symbols(has_pass).filter(|entry| symbols.contains(&entry.symbol));
    let (right, left): (Vec<_>, Vec<_>) = shown.partition(|entry| entry.is_about_ram());
    let rows = 0..left.len().max(right.len());
    let lines = rows.map(|row| {
        let mut line = Line::default();
        for (column, half) in [(0, &left), (RIGHT_COLUMN, &right)] {
            if let Some(entry) = half.get(row) {
                line.push_span(" ".repeat(column.saturating_sub(line.width())));
                line.push_span(Span::styled(format!("{} ", entry.character), PLAIN));
                line.push_span(Span::styled(entry.full_description(has_pass), DIM));
            }
        }
        line
    });
    lines.collect()
}

fn entry(symbol: Symbol) -> Entry {
    let entry = symbol.entry();
    let prefix = match entry.character {
        // The description itself says `blank`.
        ' ' => String::new(),
        character => format!("{character} "),
    };
    Entry {
        symbol: Span::styled(prefix, PLAIN),
        descriptions: entry.descriptions,
    }
}

/// Returns the entries next to each other. If they don't fit, the descriptions are shortened,
/// starting with the last one, and then the gaps between them.
fn one_line(entries: &[Entry], width: u16) -> Line<'static> {
    let line = |shortened: usize, gap: &'static str| -> Line<'static> {
        let full_count = entries.len().saturating_sub(shortened);
        let mut line = Line::default();
        for (
            index,
            Entry {
                symbol,
                descriptions,
            },
        ) in entries.iter().enumerate()
        {
            if index > 0 {
                line.push_span(gap);
            }
            let [full, short] = descriptions;
            line.push_span(symbol.clone());
            line.push_span(Span::styled(
                if index < full_count { *full } else { *short },
                DIM,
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
    let mut line = Line::from(Span::styled(name, DIM));
    let mut add = |symbol: char, text: String| {
        line.push_span(Span::styled(format!("  {symbol} "), PLAIN));
        line.push_span(Span::styled(text, DIM));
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
    let blank = Span::styled("  blank: none", DIM);
    if line.width() + blank.width() <= usize::from(width) {
        line.push_span(blank);
    }
    line
}

/// Explains the brightness of half-height cells, which have no room for a symbol.
fn brightness(cells: &MapCells, window: bool, colors: ColorSupport) -> Line<'static> {
    // Any location with a color will do.
    let colored = |location: &DataLocation| {
        !matches!(location, DataLocation::Unknown | DataLocation::NotInRam)
    };
    let example = cells.locations(true).into_iter().find(colored);
    let location = example.unwrap_or(DataLocation::File);
    let descriptions = if window {
        let fewer = match cells.has_lower_bounds() {
            true => "by at least one",
            false => "by fewer",
        };
        [
            format!("used by {FREQUENT_USES} or more passes"),
            fewer.into(),
            "by none".into(),
        ]
    } else {
        ["used", "used recently", "not used recently"].map(str::to_owned)
    };
    let levels = [Brightness::Bright, Brightness::Normal, Brightness::Dim];
    let mut line = Line::default();
    for (light, text) in levels.into_iter().zip(descriptions) {
        line.push_span(block(location, light, colors));
        line.push_span(Span::styled(format!("{text}  "), DIM));
    }
    if cells.has_unknown_usage() {
        line.push_span(block(DataLocation::Unknown, Brightness::Normal, colors));
        line.push_span(Span::styled("unknown", DIM));
    }
    line
}

/// `█ in RAM, from the file  █ read from disk in this pass  █ not in RAM`
fn locations(
    locations: &BTreeSet<DataLocation>,
    has_pass: bool,
    window: bool,
    colors: ColorSupport,
    width: u16,
) -> Line<'static> {
    let entries = LOCATION_COLORS
        .iter()
        .filter(|entry| locations.contains(&entry.location));
    let entries = entries.map(|entry| Entry {
        symbol: match window {
            // The bars of a window are always bright.
            true => block(entry.location, Brightness::Bright, colors),
            false => block(entry.location, entry.location.default_brightness(), colors),
        },
        descriptions: entry.descriptions(has_pass),
    });
    one_line(&entries.collect::<Vec<_>>(), width)
}

fn block(location: DataLocation, light: Brightness, colors: ColorSupport) -> Span<'static> {
    Span::styled("█ ", Style::new().fg(cell_color(location, light, colors)))
}

fn location_letters(letters: &[LocationLetter], width: u16) -> Line<'static> {
    let entries = letters.iter().map(|letter| {
        let (prefix, descriptions) = match letter {
            LocationLetter::Copy => (
                "c ",
                [
                    "most of this row is read from a copy",
                    "mostly read from a copy",
                ],
            ),
            LocationLetter::Gpu => (
                "g ",
                ["most of this row is in GPU memory", "mostly in GPU memory"],
            ),
        };
        Entry {
            symbol: Span::styled(prefix, PLAIN),
            descriptions,
        }
    });
    one_line(&entries.collect::<Vec<_>>(), width)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The smallest window has 80 columns, and the first one stays empty.
    const WIDTH: u16 = 79;

    /// Returns every combination of symbols, with and without a pass.
    fn symbol_combinations() -> impl Iterator<Item = (bool, BTreeSet<Symbol>)> {
        [false, true].into_iter().flat_map(|has_pass| {
            (1_u32..1 << possible_symbols(has_pass).count()).map(move |chosen| {
                let shown = possible_symbols(has_pass).zip(0..);
                let shown = shown.filter(|(_, bit)| chosen >> bit & 1 == 1);
                (has_pass, shown.map(|(entry, _)| entry.symbol).collect())
            })
        })
    }

    #[test]
    fn legend_fits_and_only_omits_unimportant_symbols() {
        for (has_pass, visible) in symbol_combinations() {
            let line = symbols(&visible, has_pass, WIDTH);
            assert!(line.width() <= usize::from(WIDTH), "{line}");
            let text = line.to_string();
            for symbol in &visible {
                let [full, short] = symbol.entry().descriptions;
                let named = text.contains(full) || text.contains(short);
                assert!(
                    named || OMIT_ORDER.contains(symbol),
                    "{symbol:?} is not in {text}"
                );
            }
        }
    }

    #[test]
    fn printed_legend_has_the_full_descriptions_in_two_columns() {
        for (has_pass, symbols) in symbol_combinations() {
            let lines = full(&symbols, has_pass);
            let text: Vec<String> = lines.iter().map(ToString::to_string).collect();
            for entry in possible_symbols(has_pass).filter(|entry| symbols.contains(&entry.symbol))
            {
                let description = entry.full_description(has_pass);
                assert!(has_pass || !description.contains("used"), "{description}");
                let entry_text = format!("{} {description}", entry.character);
                let begins = text.iter().find_map(|line| {
                    let before = line.find(&entry_text)?;
                    Some(Span::raw(&line[..before]).width())
                });
                let column = if entry.is_about_ram() { 40 } else { 0 };
                assert_eq!(begins, Some(column), "{entry_text} in {text:#?}");
            }
            assert!(lines.iter().all(|line| line.width() <= usize::from(WIDTH)));
        }
    }

    #[test]
    fn descriptions_are_only_shortened_as_far_as_necessary() {
        let shown = [
            Symbol::Used,
            Symbol::UsedFromDisk,
            Symbol::RecentlyUsed,
            Symbol::InRam,
            Symbol::PartlyInRam,
            Symbol::NotInRam,
        ];
        assert_eq!(
            symbols(&shown.into(), true, WIDTH).to_string(),
            "█ used  ● used, from disk  ▒ recent  · in RAM  - partly  blank: not in RAM"
        );
        assert_eq!(
            symbols(&shown.into(), true, 100).to_string(),
            "█ used  ● used, from disk  ▒ used recently  · in RAM  - partly in RAM  blank: not in RAM"
        );
        let more = [Symbol::ReadAhead].into_iter().chain(shown).collect();
        assert_eq!(
            symbols(&more, true, WIDTH).to_string(),
            "█ used  ● from disk  ○ unused  ▒ recent  · in RAM  - partly  blank: not in RAM"
        );
    }

    #[test]
    fn bar_legend_only_lists_steps_that_can_occur() {
        let text = |passes, uncertain| bars(passes, uncertain, WIDTH).to_string();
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
        let text = |letters: &[LocationLetter]| location_letters(letters, WIDTH).to_string();
        let copy = "c most of this row is read from a copy";
        assert_eq!(text(&[LocationLetter::Copy]), copy);
        assert_eq!(
            text(&[LocationLetter::Copy, LocationLetter::Gpu]),
            format!("{copy}  g most of this row is in GPU memory")
        );
    }
}
