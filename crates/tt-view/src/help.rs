//! The help page: symbols, colors, column headings and keys.

use std::borrow::Cow;

use ratatui::style::Style;
use tt_model::Model;

use crate::Colours;
use crate::below::{Hint, always, keys};
use crate::file;
use crate::head::title;
use crate::moment::Moment;
use crate::palette::{Light, PAINTS, Place, of_sign};
use crate::paper::{FAINT, PLAIN, Paper, STRONG, columns, in_window};
use crate::signs::{SIGNS, WINDOW};

/// Width of the page, even if the window is wider.
const WIDTH: u16 = 80;
/// Column of the right half.
const RIGHT: u16 = 43;
/// Blank columns between a term and its explanation.
const GAP: u16 = 2;

/// The column headings of the map.
const COLUMNS: [(&str, &str); 6] = [
    ("n", "norms, router, other small tensors"),
    ("qkvo", "attention matrices"),
    ("attn", "other attention matrices"),
    ("s", "shared experts, always used"),
    ("ffn", "dense feed-forward network"),
    ("0-63", "experts by number"),
];

/// Keys for moving through the model.
const THROUGH: [(&str, &str); 2] = [
    ("↑ ↓", "select a layer"),
    ("enter", "open it, esc to go back"),
];

/// Draws the help for a running engine.
pub(crate) fn page(paper: &mut Paper, moment: &Moment, colours: Colours) {
    title(paper, moment, WIDTH);
    let plain = |lines: &[(&str, &str)]| -> Vec<(String, Style, String)> {
        let lines = lines.iter();
        lines
            .map(|(name, words)| ((*name).to_owned(), PLAIN, (*words).to_owned()))
            .collect()
    };
    let signs = SIGNS.iter().map(|entry| {
        let sign = entry.character.to_string();
        (sign, PLAIN, entry.meaning.to_owned())
    });
    let signs: Vec<_> = signs.collect();
    let left = list(paper, 1, 1, "Cells", &signs);
    let left = list(paper, 1, left + 1, "Columns", &plain(&COLUMNS));

    let right = if colours == Colours::None {
        let letters = [
            ("c", "mostly read from a copy"),
            ("g", "mostly in GPU memory"),
        ];
        list(paper, RIGHT, 1, "Row markers", &plain(&letters))
    } else {
        let paints = PAINTS.iter().map(|paint| {
            let light = match paint.place {
                Place::NotInRam => Light::Normal,
                _ => Light::Bright,
            };
            let colour = Style::new().fg(of_sign(paint.place, light, colours));
            ("█".to_owned(), colour, paint.words[0].to_owned())
        });
        let paints: Vec<_> = paints.collect();
        list(paper, RIGHT, 1, "Colors", &paints)
    };
    let window = format!("the last {WINDOW} passes combined");
    let mut does = THROUGH.to_vec();
    does.extend([
        ("← →", "previous or next pass"),
        ("space", "pause or resume"),
        ("End", "go to the latest pass"),
        ("w", window.as_str()),
        ("t", "text, this pass underlined"),
        ("p", "list of passes"),
        ("s", "data sources"),
        ("m", "switch between models"),
    ]);
    if matches!(colours, Colours::Full | Colours::Of256) {
        does.push(("h", "two layers per row"));
    }
    let right = list(paper, RIGHT, right + 1, "Keys", &plain(&does));

    let words = [
        // Must be short, because in the smallest window the last key is in the same row.
        ("▂▅█", "disk reads of each pass"),
        (
            "used",
            "bytes of the model that these passes used, each counted once",
        ),
        (
            "need",
            "RAM needed to cache these bytes, counted in whole page cache folios",
        ),
    ];
    // If the lists are long, there is no room for an empty row above these lines.
    let keys = paper.height().saturating_sub(1);
    let row = (left.max(right) + 1).min(keys.saturating_sub(in_window(words.len())));
    lines(paper, 1, row, &plain(&words));
    leave(paper);
}

/// Draws the help for a model file.
pub(crate) fn of_a_file(paper: &mut Paper, model: &Model) {
    file::title(paper, model, WIDTH);
    let plain = |lines: &[(&str, &str)]| -> Vec<(String, Style, String)> {
        let lines = lines.iter();
        lines
            .map(|(name, words)| ((*name).to_owned(), PLAIN, (*words).to_owned()))
            .collect()
    };
    let mut cells = plain(&[
        ("█", "largest cell size"),
        ("▇", "at least half of that"),
        ("▆", "at least a quarter, and so on"),
    ]);
    cells.push((
        "▅".to_owned(),
        STRONG,
        "bright: every token reads all of it".to_owned(),
    ));
    cells.push((
        "▅".to_owned(),
        FAINT,
        "dim: a token reads part of it, or nothing".to_owned(),
    ));
    let left = list(paper, 1, 1, "Cells", &cells);
    list(paper, 1, left + 1, "Columns", &plain(&COLUMNS));
    list(paper, RIGHT, 1, "Keys", &plain(&THROUGH));
    leave(paper);
}

fn leave(paper: &mut Paper) {
    let [help, quit] = always();
    let help = Hint {
        short: Cow::Borrowed("back"),
        ..help
    };
    let last = paper.height().saturating_sub(1);
    keys(paper, last, WIDTH, &[help, quit]);
}

/// Draws a heading with entries below it. Returns the first free row.
fn list(
    paper: &mut Paper,
    column: u16,
    row: u16,
    heading: &str,
    entries: &[(String, Style, String)],
) -> u16 {
    paper.text(column, row, heading, STRONG);
    lines(paper, column, row + 1, entries)
}

/// Draws terms in their style, and their explanations aligned in a second column. Returns the first
/// free row.
fn lines(paper: &mut Paper, column: u16, row: u16, entries: &[(String, Style, String)]) -> u16 {
    let names = entries.iter().map(|(name, ..)| columns(name));
    let words = column + names.max().unwrap_or(0) + GAP;
    for (row, (name, style, text)) in (row..).zip(entries) {
        paper.text(column, row, name, *style);
        paper.text(words, row, text, PLAIN);
    }
    row.saturating_add(in_window(entries.len()))
}
