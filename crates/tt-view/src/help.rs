//! The help page: symbols, colors, column headings and keys.

use std::borrow::Cow;

use ratatui::style::Style;
use tt_model::Model;

use crate::ColorSupport;
use crate::canvas::{BOLD, Canvas, DIM, PLAIN, display_width, to_column};
use crate::file;
use crate::footer::{Hint, common_hints, draw_hints};
use crate::frame_data::{FrameData, UsageSource};
use crate::header::draw_title;
use crate::layout::has_adapters;
use crate::palette::{LOCATION_COLORS, symbol_color};
use crate::state::passes_are_unavailable;
use crate::symbols::{WINDOW, possible_symbols};

/// Width of the page, even if the window is wider.
const WIDTH: u16 = 80;
/// Column of the right half.
const RIGHT_COLUMN: u16 = 43;
/// Blank columns between a term and its explanation.
const GAP: u16 = 2;

/// The column headings of the map.
const MAP_COLUMNS: [(&str, &str); 6] = [
    ("n", "norms, router, other small tensors"),
    ("qkvo", "attention matrices"),
    ("attn", "other attention matrices"),
    ("s", "shared experts, always used"),
    ("ffn", "dense feed-forward network"),
    ("0-63", "experts by number"),
];
/// Replaces the line about the experts if the model has LoRA adapters instead.
const ADAPTER_COLUMNS: (&str, &str) = ("0-9", "LoRA adapter slots, 0 is for none");

/// Keys for moving through the model.
const NAVIGATION_KEYS: [(&str, &str); 2] = [
    ("↑ ↓", "select a layer"),
    ("enter", "open it, esc to go back"),
];

/// Draws the help for a running engine. If its passes can't be traced, everything about passes is
/// left out.
pub(crate) fn draw(canvas: &mut Canvas, frame: &FrameData, colors: ColorSupport) {
    draw_title(canvas, frame, WIDTH);
    let columns = map_columns(frame.model.as_ref().map(|shown| shown.model));
    let source = match &frame.model {
        Some(shown) if passes_are_unavailable(frame) => shown.usage_source(),
        _ => UsageSource::Pass,
    };
    let has_passes = source == UsageSource::Pass;
    let plain = |lines: &[(&str, &str)]| -> Vec<(String, Style, String)> {
        let lines = lines.iter();
        lines
            .map(|(name, text)| ((*name).to_owned(), PLAIN, (*text).to_owned()))
            .collect()
    };
    let symbols = possible_symbols(source).map(|entry| {
        let character = entry.character.to_string();
        let description = entry.full_description(source);
        (character, PLAIN, description.to_owned())
    });
    let symbols: Vec<_> = symbols.collect();
    let left = draw_section(canvas, 1, 1, "Cells", &symbols);
    let left = draw_section(canvas, 1, left + 1, "Columns", &plain(&columns));

    let right = if colors == ColorSupport::None {
        let letters = [
            ("c", "mostly read from a copy"),
            ("g", "mostly in GPU memory"),
        ];
        draw_section(canvas, RIGHT_COLUMN, 1, "Row markers", &plain(&letters))
    } else {
        let color_entries = LOCATION_COLORS.iter().map(|entry| {
            let brightness = entry.location.default_brightness();
            let color = Style::new().fg(symbol_color(entry.location, brightness, colors));
            let [description, _] = entry.descriptions(source);
            ("█".to_owned(), color, description.to_owned())
        });
        let color_lines: Vec<_> = color_entries.collect();
        draw_section(canvas, RIGHT_COLUMN, 1, "Colors", &color_lines)
    };
    let window = format!("the last {WINDOW} passes combined");
    let mut entries = NAVIGATION_KEYS.to_vec();
    if has_passes {
        entries.extend([
            ("← →", "previous or next pass"),
            ("space", "pause or resume"),
            ("End", "go to the latest pass"),
            ("w", window.as_str()),
            ("t", "text, this pass underlined"),
            ("p", "list of passes"),
        ]);
    }
    entries.extend([("s", "data sources"), ("m", "switch between models")]);
    if matches!(colors, ColorSupport::Full | ColorSupport::Ansi256) {
        entries.push(("h", "two layers per row"));
    }
    let right = draw_section(canvas, RIGHT_COLUMN, right + 1, "Keys", &plain(&entries));

    let of_passes = [
        // Must be short, because in the smallest window the last key is in the same row.
        ("▂▅█", "disk reads of each pass"),
        (
            "used",
            "bytes of the model that these passes used, each counted once",
        ),
        (
            "need",
            "RAM needed to cache those not on the GPU, in whole page cache folios",
        ),
    ];
    let of_seconds = ("▂▅█", "disk reads of each second");
    let of_checks = (
        "accessed",
        "size of the tensors and experts with an access since the last check",
    );
    let texts: &[_] = match source {
        UsageSource::Pass => &of_passes,
        UsageSource::AccessedBits => &[of_seconds, of_checks],
        UsageSource::None => &[of_seconds],
    };
    // If the lists are long, there is no room for an empty row above these lines.
    let keys = canvas.height().saturating_sub(1);
    let row = (left.max(right) + 1).min(keys.saturating_sub(to_column(texts.len())));
    draw_entries(canvas, 1, row, &plain(texts));
    draw_close_hint(canvas);
}

/// Draws the help for a model file.
pub(crate) fn draw_for_file(canvas: &mut Canvas, model: &Model) {
    file::draw_title(canvas, model, WIDTH);
    let columns = map_columns(Some(model));
    let plain = |lines: &[(&str, &str)]| -> Vec<(String, Style, String)> {
        let lines = lines.iter();
        lines
            .map(|(name, text)| ((*name).to_owned(), PLAIN, (*text).to_owned()))
            .collect()
    };
    let mut cells = plain(&[
        ("█", "largest cell size"),
        ("▇", "at least half of that"),
        ("▆", "at least a quarter, and so on"),
    ]);
    cells.push((
        "▅".to_owned(),
        BOLD,
        "bright: every token reads all of it".to_owned(),
    ));
    cells.push((
        "▅".to_owned(),
        DIM,
        "dim: a token reads part of it, or nothing".to_owned(),
    ));
    let left = draw_section(canvas, 1, 1, "Cells", &cells);
    draw_section(canvas, 1, left + 1, "Columns", &plain(&columns));
    draw_section(canvas, RIGHT_COLUMN, 1, "Keys", &plain(&NAVIGATION_KEYS));
    draw_close_hint(canvas);
}

fn map_columns(model: Option<&Model>) -> [(&'static str, &'static str); 6] {
    let mut columns = MAP_COLUMNS;
    if model.is_some_and(has_adapters) {
        columns[5] = ADAPTER_COLUMNS;
    }
    columns
}

fn draw_close_hint(canvas: &mut Canvas) {
    let [help, quit] = common_hints();
    let help = Hint {
        short: Cow::Borrowed("back"),
        ..help
    };
    let last = canvas.height().saturating_sub(1);
    draw_hints(canvas, last, WIDTH, &[help, quit]);
}

/// Draws a heading with entries below it. Returns the first free row.
fn draw_section(
    canvas: &mut Canvas,
    column: u16,
    row: u16,
    heading: &str,
    entries: &[(String, Style, String)],
) -> u16 {
    canvas.text(column, row, heading, BOLD);
    draw_entries(canvas, column, row + 1, entries)
}

/// Draws terms in their style, and their explanations aligned in a second column. Returns the first
/// free row.
fn draw_entries(
    canvas: &mut Canvas,
    column: u16,
    row: u16,
    entries: &[(String, Style, String)],
) -> u16 {
    let names = entries.iter().map(|(name, ..)| display_width(name));
    let text_column = column + names.max().unwrap_or(0) + GAP;
    for (row, (name, style, text)) in (row..).zip(entries) {
        canvas.text(column, row, name, *style);
        canvas.text(text_column, row, text, PLAIN);
    }
    row.saturating_add(to_column(entries.len()))
}
