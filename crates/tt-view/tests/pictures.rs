//! Snapshot tests. Each stored picture is a part of one view, drawn from simulated data. After an
//! intended change to the look, update them with `RENEW_PICTURES=1 cargo test -p tt-view --test
//! pictures` and review the diff.
//!
//! Below the text, the same rows are repeated with a letter for the style of each cell. This makes
//! the pictures readable without a terminal, and changes of colors show up in the diff.

// The clippy option that allows unwrap in tests only covers functions marked `#[test]`, not the
// helpers in this file.
#![allow(clippy::unwrap_used)]

// Each test binary only uses part of this module.
#[allow(dead_code)]
mod made_up;

use std::fmt::Write;
use std::ops::RangeInclusive;
use std::path::PathBuf;

use made_up::{models, scenes};
use ratatui::buffer::{Buffer, Cell};
use ratatui::style::{Color, Modifier};
use tt_view::{Colours, FileScreen, Key, Look, Page, picture};

type Rows = RangeInclusive<usize>;

fn letters() -> impl Iterator<Item = char> {
    ('a'..='z').chain('A'..='Z')
}

/// Describes the style of a cell. Empty for the default style.
fn style(cell: &Cell) -> String {
    let mut words = Vec::new();
    if cell.fg != Color::Reset {
        words.push(cell.fg.to_string());
    }
    if cell.bg != Color::Reset {
        words.push(format!("on {}", cell.bg));
    }
    for (modifier, word) in [(Modifier::BOLD, "bold"), (Modifier::DIM, "faint")] {
        if cell.modifier.contains(modifier) {
            words.push(word.to_owned());
        }
    }
    words.join(" ")
}

/// Returns these rows as text, the same rows as style letters, and the meaning of the letters.
fn part(buffer: &Buffer, rows: Rows) -> String {
    let width = usize::from(buffer.area.width);
    let rows: Vec<&[Cell]> = buffer.content.chunks(width).collect::<Vec<_>>()[rows].to_vec();
    let mut text = String::new();
    for row in &rows {
        let signs: String = row.iter().map(Cell::symbol).collect();
        writeln!(text, "{}", signs.trim_end()).unwrap();
    }
    writeln!(text, "{}", "-".repeat(width)).unwrap();
    let mut styles: Vec<String> = Vec::new();
    for row in &rows {
        let letters: String = row
            .iter()
            .map(|cell| {
                let style = style(cell);
                if cell.symbol() == " " && cell.bg == Color::Reset {
                    return ' ';
                }
                if style.is_empty() {
                    return '.';
                }
                let known = styles.iter().position(|other| *other == style);
                let place = known.unwrap_or_else(|| {
                    styles.push(style);
                    styles.len() - 1
                });
                letters().nth(place).unwrap()
            })
            .collect();
        writeln!(text, "{}", letters.trim_end()).unwrap();
    }
    writeln!(text, "{}", "-".repeat(width)).unwrap();
    for (letter, style) in letters().zip(&styles) {
        writeln!(text, "{letter}: {style}").unwrap();
    }
    text
}

fn stored(name: &str) -> PathBuf {
    let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/pictures");
    directory.join(format!("{name}.txt"))
}

/// Returns the lines that differ, with `-` for the stored picture and `+` for the new one.
fn difference(stored: &str, drawn: &str) -> String {
    let mut text = String::new();
    let (mut stored, mut drawn) = (stored.lines(), drawn.lines());
    loop {
        match (stored.next(), drawn.next()) {
            (None, None) => return text,
            (before, now) if before == now => {}
            (before, now) => {
                for (sign, line) in [('-', before), ('+', now)] {
                    if let Some(line) = line {
                        writeln!(text, "{sign} {line}").unwrap();
                    }
                }
            }
        }
    }
}

#[test]
fn views_match_the_stored_pictures() {
    let map = |scene: &made_up::Scene, colours, choose: fn(&mut Look)| {
        let mut look = Look::default();
        choose(&mut look);
        picture(&scene.moment(), &mut look, colours, 80, 24)
    };
    let unchanged: fn(&mut Look) = |_| {};
    let of16 = Colours::Of16;
    let (low, copies, deepseek) = (scenes::low_memory(), scenes::copies(), scenes::deepseek());
    let gpu = map(&scenes::on_the_gpu(), of16, unchanged);
    let halves = map(&deepseek, Colours::Of256, |look| look.halves = true);
    let with_text = scenes::text();
    let large = picture(&with_text.moment(), &mut Look::default(), of16, 80, 36);
    let mut file = FileScreen::new(of16);
    let of_file = file.picture(&models::olmoe(), 80, 24);
    let of_dense_file = file.picture(&models::dense(), 80, 24);
    file.press(Key::Enter, &models::olmoe());
    let of_layer = file.picture(&models::olmoe(), 80, 24);
    for key in [Key::Up, Key::Enter, Key::Down] {
        file.press(key, &models::olmoe());
    }
    let of_tensor = file.picture(&models::olmoe(), 80, 24);
    file.press(Key::Character('?'), &models::olmoe());

    let drawn: Vec<(&str, Buffer, Rows)> = vec![
        ("head", map(&low, of16, unchanged), 0..=3),
        ("map", map(&low, of16, unchanged), 4..=9),
        ("below-the-map", map(&low, of16, unchanged), 20..=23),
        ("text", map(&with_text, of16, unchanged), 21..=23),
        ("text-in-a-large-window", large, 21..=35),
        ("copies", map(&copies, of16, unchanged), 1..=7),
        ("no-colors", map(&copies, Colours::None, unchanged), 4..=8),
        ("window", map(&low, of16, |look| look.window = true), 4..=8),
        ("gpu-head", gpu.clone(), 0..=5),
        ("gpu-messages", gpu, 18..=23),
        (
            "experts-on-the-cpu",
            map(&scenes::experts_on_the_cpu(), of16, unchanged),
            1..=6,
        ),
        ("no-experts", map(&scenes::dense(), of16, unchanged), 4..=8),
        ("other-layers", map(&deepseek, of16, unchanged), 4..=9),
        (
            "selected-layer",
            map(&copies, of16, |look| look.chosen = Some(1)),
            4..=7,
        ),
        (
            "tensor",
            map(&low, of16, |look| {
                (look.page, look.chosen, look.tensor) = (Page::Tensor, Some(2), 9);
            }),
            3..=23,
        ),
        (
            "layer",
            map(&low, of16, |look| {
                (look.page, look.chosen, look.tensor) = (Page::Layer, Some(2), 9);
            }),
            3..=23,
        ),
        ("halves", halves.clone(), 5..=8),
        ("halves-messages", halves, 19..=22),
        ("prompt", map(&scenes::prompt(), of16, unchanged), 1..=3),
        (
            "draft-model",
            map(&scenes::helper(), of16, unchanged),
            1..=1,
        ),
        (
            "shared-disk",
            map(&scenes::shared_disk(), of16, unchanged),
            2..=2,
        ),
        (
            "shared-disk-incomplete",
            map(&scenes::shared_without_an_end(), of16, unchanged),
            2..=2,
        ),
        (
            "passes",
            map(&low, of16, |look| look.page = Page::Passes),
            2..=6,
        ),
        (
            "sources",
            map(&copies, of16, |look| look.page = Page::Sources),
            2..=14,
        ),
        (
            "sources-missing",
            map(&scenes::sources_missing(), of16, |look| {
                look.page = Page::Sources
            }),
            2..=8,
        ),
        (
            "help",
            map(&low, of16, |look| look.page = Page::Help),
            1..=23,
        ),
        ("file", of_file, 0..=6),
        ("file-no-experts", of_dense_file, 4..=6),
        ("file-layer", of_layer, 0..=6),
        ("file-tensor", of_tensor, 0..=9),
        ("file-help", file.picture(&models::olmoe(), 80, 24), 0..=15),
    ];
    let renew = std::env::var_os("RENEW_PICTURES").is_some();
    let mut wrong = String::new();
    for (name, buffer, rows) in &drawn {
        let now = part(buffer, rows.clone());
        let path = stored(name);
        if renew {
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, now).unwrap();
            continue;
        }
        let before = std::fs::read_to_string(&path).unwrap_or_default();
        if before != now {
            writeln!(wrong, "{name}\n{}", difference(&before, &now)).unwrap();
        }
    }
    assert!(
        wrong.is_empty(),
        "these pictures are not the stored ones:\n{wrong}"
    );

    let files = std::fs::read_dir(stored("map").parent().unwrap()).unwrap();
    for file in files {
        let path = file.unwrap().path();
        let known = drawn.iter().any(|(name, ..)| stored(name) == path);
        assert!(known, "no test draws {}", path.display());
    }
}
