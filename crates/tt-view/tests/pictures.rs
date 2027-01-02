//! Snapshot tests. Each stored picture is a part of one view, drawn from simulated data, or a
//! report. After an intended change to the look, update them with `RENEW_PICTURES=1 cargo test -p
//! tt-view --test pictures` and review the diff.
//!
//! Below the text of a view, the same rows are repeated with a letter for the style of each cell.
//! This makes the pictures readable without a terminal, and changes of colors show up in the diff.

// The clippy option that allows unwrap in tests only covers functions marked `#[test]`, not the
// helpers in this file.
#![allow(clippy::unwrap_used)]

// Each test binary only uses part of this module.
#[allow(dead_code)]
mod synthetic;

use std::fmt::Write;
use std::ops::RangeInclusive;
use std::path::PathBuf;

use ratatui::buffer::{Buffer, Cell};
use ratatui::style::{Color, Modifier};
use synthetic::{models, scenes};
use tt_session::Session;
use tt_session::recording::Reader;
use tt_view::report::reports;
use tt_view::{ColorSupport, FileScreen, Key, Page, ViewSettings, draw};

type Rows = RangeInclusive<usize>;

fn letters() -> impl Iterator<Item = char> {
    ('a'..='z').chain('A'..='Z')
}

/// Describes the style of a cell. Empty for the default style.
fn style(cell: &Cell) -> String {
    let mut parts = Vec::new();
    if cell.fg != Color::Reset {
        parts.push(cell.fg.to_string());
    }
    if cell.bg != Color::Reset {
        parts.push(format!("on {}", cell.bg));
    }
    for (modifier, word) in [(Modifier::BOLD, "bold"), (Modifier::DIM, "faint")] {
        if cell.modifier.contains(modifier) {
            parts.push(word.to_owned());
        }
    }
    parts.join(" ")
}

/// Returns these rows as text, the same rows as style letters, and the meaning of the letters.
fn describe(buffer: &Buffer, rows: Rows) -> String {
    let width = usize::from(buffer.area.width);
    let rows: Vec<&[Cell]> = buffer.content.chunks(width).collect::<Vec<_>>()[rows].to_vec();
    let mut text = String::new();
    for row in &rows {
        let symbols: String = row.iter().map(Cell::symbol).collect();
        writeln!(text, "{}", symbols.trim_end()).unwrap();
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
                let index = known.unwrap_or_else(|| {
                    styles.push(style);
                    styles.len() - 1
                });
                letters().nth(index).unwrap()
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

fn stored_picture(name: &str) -> PathBuf {
    let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/pictures");
    directory.join(format!("{name}.txt"))
}

/// Returns the report for a recording of 80 passes.
fn report() -> String {
    let recordings = tt_fixtures::recordings().into_iter();
    let long = recordings.filter(|recording| recording.label == "long");
    let mut session = Session::new(usize::MAX);
    for recording in long {
        for observation in Reader::new(recording.text.as_bytes()).unwrap() {
            session.observe(observation.unwrap()).unwrap();
        }
    }
    reports(&session).concat()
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
                for (symbol, line) in [('-', before), ('+', now)] {
                    if let Some(line) = line {
                        writeln!(text, "{symbol} {line}").unwrap();
                    }
                }
            }
        }
    }
}

#[test]
fn views_match_the_stored_pictures() {
    let map = |scene: &synthetic::Scene, colors, choose: fn(&mut ViewSettings)| {
        let mut settings = ViewSettings::default();
        choose(&mut settings);
        draw(&scene.frame_data(), &mut settings, colors, 80, 24)
    };
    let unchanged: fn(&mut ViewSettings) = |_| {};
    let of16 = ColorSupport::Ansi16;
    let (low, copies, deepseek) = (scenes::low_memory(), scenes::repacked(), scenes::deepseek());
    let encoder = scenes::encoded_images();
    let gpu = map(&scenes::on_the_gpu(), of16, unchanged);
    let half_rows = map(&deepseek, ColorSupport::Ansi256, |settings| {
        settings.half_rows = true
    });
    let file_only = map(&scenes::file_only(), of16, unchanged);
    let accessed = scenes::accessed_bits();
    let huge_pages = map(&scenes::accessed_huge_pages(), of16, unchanged);
    let with_text = scenes::text();
    let large = draw(
        &with_text.frame_data(),
        &mut ViewSettings::default(),
        of16,
        80,
        36,
    );
    let mut file = FileScreen::new(of16);
    let of_file = file.draw_frame(&models::olmoe(), 80, 24);
    let of_dense_file = file.draw_frame(&models::dense(), 80, 24);
    file.handle_key(Key::Enter, &models::olmoe());
    let of_layer = file.draw_frame(&models::olmoe(), 80, 24);
    for key in [Key::Up, Key::Enter, Key::Down] {
        file.handle_key(key, &models::olmoe());
    }
    let of_tensor = file.draw_frame(&models::olmoe(), 80, 24);
    file.handle_key(Key::Character('?'), &models::olmoe());

    let drawn: Vec<(&str, Buffer, Rows)> = vec![
        ("head", map(&low, of16, unchanged), 0..=3),
        ("map", map(&low, of16, unchanged), 4..=9),
        ("below-the-map", map(&low, of16, unchanged), 20..=23),
        ("text", map(&with_text, of16, unchanged), 21..=23),
        ("text-in-a-large-window", large, 21..=35),
        ("copies", map(&copies, of16, unchanged), 1..=7),
        (
            "no-colors",
            map(&copies, ColorSupport::None, unchanged),
            4..=8,
        ),
        (
            "window",
            map(&low, of16, |settings| settings.window = true),
            4..=8,
        ),
        ("gpu-head", gpu.clone(), 0..=5),
        ("gpu-messages", gpu, 18..=23),
        (
            "experts-on-the-cpu",
            map(&scenes::experts_on_the_cpu(), of16, unchanged),
            1..=6,
        ),
        (
            "expert-cache",
            map(&scenes::expert_cache(), of16, unchanged),
            1..=6,
        ),
        ("no-experts", map(&scenes::dense(), of16, unchanged), 4..=8),
        ("adapters", map(&scenes::adapters(), of16, unchanged), 4..=8),
        ("encoder", map(&encoder, of16, unchanged), 0..=23),
        (
            "encoder-passes",
            map(&encoder, of16, |settings| settings.page = Page::Passes),
            1..=5,
        ),
        ("file-only", file_only.clone(), 0..=4),
        ("file-only-below-the-map", file_only, 10..=23),
        ("accessed", map(&accessed, of16, unchanged), 0..=5),
        (
            "accessed-below-the-map",
            map(&accessed, of16, unchanged),
            20..=23,
        ),
        (
            "accessed-halves",
            map(&accessed, ColorSupport::Ansi256, |settings| {
                settings.half_rows = true
            }),
            12..=18,
        ),
        (
            "accessed-layer",
            map(&accessed, of16, |settings| {
                (
                    settings.page,
                    settings.selected_layer,
                    settings.selected_tensor,
                ) = (Page::Layer, Some(7), 9);
            }),
            3..=23,
        ),
        (
            "accessed-help",
            map(&accessed, of16, |settings| settings.page = Page::Help),
            1..=21,
        ),
        ("accessed-huge-pages-head", huge_pages.clone(), 0..=2),
        ("accessed-huge-pages", huge_pages, 9..=23),
        ("other-layers", map(&deepseek, of16, unchanged), 4..=9),
        (
            "selected-layer",
            map(&copies, of16, |settings| settings.selected_layer = Some(1)),
            4..=7,
        ),
        (
            "tensor",
            map(&low, of16, |settings| {
                (
                    settings.page,
                    settings.selected_layer,
                    settings.selected_tensor,
                ) = (Page::Tensor, Some(2), 9);
            }),
            3..=23,
        ),
        (
            "layer",
            map(&low, of16, |settings| {
                (
                    settings.page,
                    settings.selected_layer,
                    settings.selected_tensor,
                ) = (Page::Layer, Some(2), 9);
            }),
            3..=23,
        ),
        ("halves", half_rows.clone(), 5..=8),
        ("halves-messages", half_rows, 19..=22),
        ("prompt", map(&scenes::prompt(), of16, unchanged), 1..=3),
        (
            "draft-model",
            map(&scenes::draft_model(), of16, unchanged),
            1..=1,
        ),
        (
            "shared-disk",
            map(&scenes::shared_interval(), of16, unchanged),
            2..=2,
        ),
        (
            "shared-disk-incomplete",
            map(&scenes::shared_interval_without_end(), of16, unchanged),
            2..=2,
        ),
        (
            "passes",
            map(&low, of16, |settings| settings.page = Page::Passes),
            2..=6,
        ),
        (
            "sources",
            map(&copies, of16, |settings| settings.page = Page::Sources),
            2..=14,
        ),
        (
            "sources-missing",
            map(&scenes::sources_missing(), of16, |settings| {
                settings.page = Page::Sources
            }),
            2..=8,
        ),
        (
            "help",
            map(&low, of16, |settings| settings.page = Page::Help),
            1..=23,
        ),
        ("file", of_file, 0..=6),
        ("file-no-experts", of_dense_file, 4..=6),
        ("file-layer", of_layer, 0..=6),
        ("file-tensor", of_tensor, 0..=9),
        (
            "file-help",
            file.draw_frame(&models::olmoe(), 80, 24),
            0..=15,
        ),
    ];
    let drawn = drawn.into_iter();
    let pictures = drawn.map(|(name, buffer, rows)| (name, describe(&buffer, rows)));
    let pictures: Vec<(&str, String)> = pictures.chain([("report", report())]).collect();
    let renew = std::env::var_os("RENEW_PICTURES").is_some();
    let mut wrong = String::new();
    for (name, now) in &pictures {
        let path = stored_picture(name);
        if renew {
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, now).unwrap();
            continue;
        }
        let before = std::fs::read_to_string(&path).unwrap_or_default();
        if before != *now {
            writeln!(wrong, "{name}\n{}", difference(&before, now)).unwrap();
        }
    }
    assert!(
        wrong.is_empty(),
        "these pictures are not the stored ones:\n{wrong}"
    );

    let files = std::fs::read_dir(stored_picture("map").parent().unwrap()).unwrap();
    for file in files {
        let path = file.unwrap().path();
        let known = pictures
            .iter()
            .any(|(name, _)| stored_picture(name) == path);
        assert!(known, "no test draws {}", path.display());
    }
}
