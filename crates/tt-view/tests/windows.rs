//! Draws all generated models in windows of many sizes.

// The clippy option that allows unwrap in tests only covers functions marked `#[test]`, not the
// helpers in this file.
#![allow(clippy::unwrap_used)]

// Each test binary only uses part of this module.
#[allow(dead_code)]
mod made_up;

use std::path::Path;

use made_up::{ONE_TOKEN, Scene, models, scenes};
use ratatui::buffer::Buffer;
use tt_fixtures::{Made, Place, Row};
use tt_model::{Model, PageSize};
use tt_session::{ModelNo, Observation, Session, Start, Time};
use tt_view::{Colours, FileScreen, Key, Look, Origin, Page, Screen, picture};

/// Returns every model of the generator, together with the result of reading its file.
fn generated(test: &str) -> Vec<(Made, Model)> {
    let directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join(test);
    // Left over from an earlier run.
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).unwrap();
    let made = tt_fixtures::models(&directory).unwrap();
    let opened = made.into_iter().map(|made| {
        let model = tt_model::open(&made.files[0]).unwrap();
        (made, model)
    });
    opened.collect()
}

fn rows(buffer: &Buffer) -> Vec<String> {
    let rows = buffer.content.chunks(usize::from(buffer.area.width));
    rows.map(|row| {
        row.iter()
            .map(|cell| cell.symbol())
            .collect::<String>()
            .trim_end()
            .to_owned()
    })
    .collect()
}

/// Returns every page and mode that the user can select.
fn looks() -> Vec<(Look, Colours)> {
    let mut looks = Vec::new();
    let pages = [
        Page::Map,
        Page::Layer,
        Page::Tensor,
        Page::Passes,
        Page::Sources,
        Page::Help,
    ];
    for page in pages {
        let mut look = Look::default();
        look.page = page;
        looks.push((look, Colours::None));
    }
    // With full colors, the help page explains one more key.
    let mut help = Look::default();
    help.page = Page::Help;
    looks.push((help, Colours::Full));
    let mut text = Look::default();
    text.text = Some(true);
    looks.push((text, Colours::Of16));
    let mut window = Look::default();
    window.window = true;
    looks.push((window.clone(), Colours::Of16));
    for (mut look, colours) in [(window, Colours::Full), (Look::default(), Colours::Of256)] {
        look.halves = true;
        looks.push((look, colours));
    }
    looks
}

/// Checks for `#`, which is drawn where two texts would overlap.
fn assert_no_overlap(what: &str, rows: &[String]) {
    let covered = rows.iter().any(|row| row.contains('#'));
    assert!(!covered, "{what}: {rows:#?}");
}

fn check(what: &str, rows: &[String], (width, height): (u16, u16)) {
    assert_no_overlap(what, rows);
    if width < 80 || height < 24 {
        let words = format!("The window is too small ({width}x{height}). The map needs 80x24.");
        let all = rows.join(" ");
        // A narrow window only shows the beginning.
        let first = words.split(' ').next().unwrap();
        let first = &first[..first.len().min(width.into())];
        assert!(all.trim_start().starts_with(first), "{what}: {all}");
        if width >= 60 {
            assert_eq!(rows[0], words, "{what}");
        }
    } else {
        assert!(rows[0].starts_with(" tensortop"), "{what}: {}", rows[0]);
        let last = rows.last().unwrap();
        assert!(last.ends_with("q quit"), "{what}: {last}");
    }
}

#[test]
fn every_window_size_shows_the_map_or_a_size_message() {
    let too_small = [1, 2, 7, 60, 79].map(|width| [1, 23, 100].map(|height| (width, height)));
    let too_low = [(80, 1), (300, 23)];
    let large = [(80, 24), (81, 25), (120, 100), (300, 24), (300, 100)];
    let sizes = [too_small.as_flattened(), &too_low, &large].concat();
    for (made, model) in generated("sizes") {
        let scene = Scene::new(model, 1 << 20).with_text().run(2, ONE_TOKEN);
        let mut file = FileScreen::new(Colours::None);
        for (width, height) in sizes.iter().copied() {
            let what = format!("{} at {width} by {height}", made.label);
            for (mut look, colours) in looks() {
                // The user scrolled to the end and then made the window larger.
                look.top = 1000;
                look.chosen = Some(1000);
                look.tensor = 1000;
                let drawn = picture(&scene.moment(), &mut look, colours, width, height);
                assert_eq!((drawn.area.width, drawn.area.height), (width, height));
                check(&what, &rows(&drawn), (width, height));
            }
            for key in [Key::Enter, Key::Enter, Key::Escape, Key::Escape] {
                check(
                    &what,
                    &rows(&file.picture(&scene.model, width, height)),
                    (width, height),
                );
                file.press(key, &scene.model);
            }
        }
        file.press(Key::Character('?'), &scene.model);
        for (width, height) in sizes.iter().copied() {
            check(
                "help",
                &rows(&file.picture(&scene.model, width, height)),
                (width, height),
            );
        }
    }
}

/// Some generated models only have experts in a single layer.
#[test]
fn number_of_layers_with_experts_is_worded_correctly() {
    let mut single = 0;
    for (made, model) in generated("one_token") {
        let mut screen = FileScreen::new(Colours::None);
        let head = rows(&screen.picture(&model, 120, 40))[1..3].join(" ");
        assert!(!head.contains(" 1 layers"), "{}: {head}", made.label);
        single += usize::from(head.contains(" experts in one layer"));
    }
    assert!(single > 0);
}

/// The smallest window has the least space, and each scene shows different messages.
#[test]
fn texts_do_not_overlap_in_the_smallest_window() {
    // Two passes share their disk reads, and the file is cached in addition to the copies. That
    // makes for a very long line.
    let mut zero = scenes::copies();
    zero.share_disk_reads(2);
    for scene in scenes::ALL.iter().map(|scene| scene()).chain([zero]) {
        for (mut look, colours) in looks() {
            for chosen in [None, Some(1)] {
                look.chosen = chosen;
                let drawn = rows(&picture(&scene.moment(), &mut look, colours, 80, 24));
                assert_no_overlap("the smallest window", &drawn);
            }
        }
    }
}

/// The help page has a fixed layout, so each text has to fit into its half of the page.
#[test]
fn help_texts_are_complete() {
    let mut look = Look::default();
    look.page = Page::Help;
    let scene = scenes::low_memory();
    for colours in [Colours::None, Colours::Of16, Colours::Full] {
        let mut page = |width| rows(&picture(&scene.moment(), &mut look, colours, width, 24));
        let small = page(80);
        assert_eq!(small, page(200));
        let lists = small.iter().skip(1);
        for row in lists.take_while(|row| !row.starts_with(" used ")) {
            assert_eq!(row.chars().nth(42).unwrap_or(' '), ' ', "{row}");
        }
    }
}

/// Returns the layer numbers at the left edge of the map. `>` marks the selected one.
fn layers(rows: &[String]) -> Vec<u32> {
    let numbers = rows.iter().filter_map(|row| {
        let number = row.get(..4)?;
        number
            .strip_prefix('>')
            .unwrap_or(number)
            .trim()
            .parse()
            .ok()
    });
    numbers.collect()
}

/// Returns the label of the selected row.
fn chosen(rows: &[String]) -> Option<String> {
    let chosen = rows.iter().find_map(|row| row.strip_prefix('>'))?;
    chosen.split_whitespace().next().map(str::to_owned)
}

/// Forty layers don't fit into a small window.
#[test]
fn map_scrolls_with_the_selected_layer() {
    let (_, model) = generated("forty")
        .into_iter()
        .find(|(made, _)| made.label == "many-layers")
        .unwrap();
    let mut screen = FileScreen::new(Colours::None);
    let mut drawn = |key: Option<Key>| {
        if let Some(key) = key {
            screen.press(key, &model);
        }
        rows(&screen.picture(&model, 80, 24))
    };
    let at_first = drawn(None);
    assert_eq!(chosen(&at_first), None);
    let in_window = u32::try_from(layers(&at_first).len()).unwrap();
    assert!((5..30).contains(&in_window), "{at_first:#?}");
    for layer in 0..40_u32 {
        let rows = drawn(Some(Key::Down));
        assert_eq!(chosen(&rows), Some(layer.to_string()));
        let first = (layer + 1).saturating_sub(in_window);
        assert_eq!(
            layers(&rows),
            (first..first + in_window).collect::<Vec<_>>()
        );
    }
    // The last row is for tensors that don't belong to a layer. It can't be left with the down key.
    for _ in 0..3 {
        assert_eq!(chosen(&drawn(Some(Key::Down))), Some("end".to_owned()));
    }
    for layer in (0..40).rev() {
        let rows = drawn(Some(Key::Up));
        assert_eq!(chosen(&rows), Some(layer.to_string()));
        assert_eq!(layers(&rows)[0], layer.min(40 - in_window));
    }
    assert_eq!(chosen(&drawn(Some(Key::Escape))), None);
}

#[test]
fn cells_represent_several_experts_in_a_narrow_window() {
    let (_, model) = generated("many")
        .into_iter()
        .find(|(made, _)| made.label == "many-experts")
        .unwrap();
    let scene = Scene::new(model, 1 << 30).run(2, ONE_TOKEN);
    let text = |width| {
        rows(&picture(
            &scene.moment(),
            &mut Look::default(),
            Colours::None,
            width,
            30,
        ))
    };
    let narrow = text(80);
    assert!(narrow[4].ends_with(" 129"), "{}", narrow[4]);
    assert!(narrow.contains(&" Each cell represents 2 experts.".to_owned()));
    let wide = text(200);
    assert!(wide[4].ends_with(" 129"), "{}", wide[4]);
    assert!(!wide.join("\n").contains("Each cell represents"));
}

/// Creates a session with this model, but without any passes.
fn loaded(model: &Model) -> Session {
    let start = Start {
        version: "0".to_owned(),
        date: None,
        made_up: true,
        page: PageSize::new(4096).unwrap(),
        machine: None,
        target: None,
        engine: None,
        sources: Vec::new(),
    };
    let loaded = Observation::ModelFound {
        model: ModelNo(1),
        at: Time(0),
        table: model.table().clone(),
        read_ahead_bytes: None,
    };
    let mut session = Session::new(1 << 20);
    session.observe(Observation::Start(start)).unwrap();
    session.observe(loaded).unwrap();
    session
}

/// A printed map isn't limited to a window, so it has all layers and no line with keys.
#[test]
fn printed_map_has_a_row_for_every_layer() {
    for (made, model) in generated("printed") {
        let of_the_file = rows(&FileScreen::new(Colours::None).printed(&model, 80));
        let mut screen = Screen::new(Colours::None, Origin::Recording);
        let of_the_session = rows(&screen.printed(&loaded(&model), 80));
        let mut written: Vec<u32> = made
            .tensors
            .iter()
            .filter_map(|tensor| match tensor.row {
                Row::Layer(number) => Some(number),
                Row::End => None,
            })
            .collect();
        written.sort_unstable();
        written.dedup();
        for rows in [&of_the_file, &of_the_session] {
            assert_eq!(layers(rows), written, "{}: {rows:#?}", made.label);
            assert!(!rows.join("\n").contains("quit"), "{}", made.label);
        }
        assert_ne!(of_the_session.last().unwrap(), "", "{}", made.label);
        let has_table = made
            .tensors
            .iter()
            .any(|tensor| tensor.place == Place::Table);
        assert_eq!(
            of_the_file.iter().any(|row| row.contains("token_embd")),
            has_table,
            "{}",
            made.label
        );
    }
}

#[test]
fn example_models_have_the_size_of_the_real_ones() {
    let gib = |model: Model| model.size_bytes() >> 30;
    assert_eq!(
        [
            models::olmoe(),
            models::dense(),
            models::gpt_oss(),
            models::deepseek()
        ]
        .map(gib),
        [3, 4, 58, 379]
    );
}
