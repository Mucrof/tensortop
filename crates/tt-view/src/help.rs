//! The words for everything on the map, and the keys.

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

/// The page takes no more than this of a wide window.
const WIDTH: u16 = 80;
/// Where the right half begins.
const RIGHT: u16 = 43;
/// Between what is explained and the words for it.
const GAP: u16 = 2;

/// The letters above the columns of every map.
const COLUMNS: [(&str, &str); 6] = [
    ("n", "norms, router, other small tensors"),
    ("qkvo", "the matrices of the attention"),
    ("attn", "the same, when there are others"),
    ("s", "experts that every token uses"),
    ("ffn", "in a layer without experts"),
    ("0-63", "experts, by their numbers"),
];

/// The keys that go through a model.
const THROUGH: [(&str, &str); 2] = [
    ("↑ ↓", "choose a layer"),
    ("enter", "look into it, esc goes back"),
];

/// Below a map of a running engine.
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
    let left = list(paper, 1, 1, "In a cell", &signs);
    let left = list(paper, 1, left + 1, "Above the columns", &plain(&COLUMNS));

    let right = if colours == Colours::None {
        let letters = [
            ("c", "most of the row is a copy"),
            ("g", "most is in the GPU's memory"),
        ];
        list(paper, RIGHT, 1, "At the start of a row", &plain(&letters))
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
        list(paper, RIGHT, 1, "Colours", &paints)
    };
    let window = format!("the last {WINDOW} passes together");
    let mut does = THROUGH.to_vec();
    does.extend([
        ("← →", "one pass back or forward"),
        ("space", "pause, and go on"),
        ("End", "the latest pass"),
        ("w", window.as_str()),
        ("t", "the text, this pass underlined"),
        ("p", "the list of passes"),
        ("s", "where all this comes from"),
        ("m", "the other model, if any"),
    ]);
    if matches!(colours, Colours::Full | Colours::Of256) {
        does.push(("h", "two layers in a row"));
    }
    let right = list(paper, RIGHT, right + 1, "Keys", &plain(&does));

    let words = [
        // So short that the last key finds room beside it.
        ("▂▅█", "what each pass read from the disk"),
        (
            "used",
            "what the passes read of the model, each byte counted once",
        ),
        (
            "need",
            "the RAM it takes to keep all that: the kernel keeps only whole pieces",
        ),
    ];
    // Where the lists are long, no blank row is left before these.
    let keys = paper.height().saturating_sub(1);
    let row = (left.max(right) + 1).min(keys.saturating_sub(in_window(words.len())));
    lines(paper, 1, row, &plain(&words));
    leave(paper);
}

/// For the map of a model file.
pub(crate) fn of_a_file(paper: &mut Paper, model: &Model) {
    file::title(paper, model, WIDTH);
    let plain = |lines: &[(&str, &str)]| -> Vec<(String, Style, String)> {
        let lines = lines.iter();
        lines
            .map(|(name, words)| ((*name).to_owned(), PLAIN, (*words).to_owned()))
            .collect()
    };
    let mut cells = plain(&[
        ("█", "the largest cells"),
        ("▇", "at least half as many bytes"),
        ("▆", "at least a quarter, and so on"),
    ]);
    cells.push((
        "▅".to_owned(),
        STRONG,
        "bright: every token reads it all".to_owned(),
    ));
    cells.push((
        "▅".to_owned(),
        FAINT,
        "dim: a token reads a part, or none".to_owned(),
    ));
    let left = list(paper, 1, 1, "In a cell", &cells);
    list(paper, 1, left + 1, "Above the columns", &plain(&COLUMNS));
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

/// A heading and lines below it. Returns the first row that is free.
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

/// What is explained, its style, and the words for it, which all begin at the same column.
fn lines(paper: &mut Paper, column: u16, row: u16, entries: &[(String, Style, String)]) -> u16 {
    let names = entries.iter().map(|(name, ..)| columns(name));
    let words = column + names.max().unwrap_or(0) + GAP;
    for (row, (name, style, text)) in (row..).zip(entries) {
        paper.text(column, row, name, *style);
        paper.text(words, row, text, PLAIN);
    }
    row.saturating_add(in_window(entries.len()))
}
