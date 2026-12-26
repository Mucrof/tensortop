//! Windows of every size, with every model that the generator knows.

// The setting that lets tests unwrap does not reach the functions beside them.
#![allow(clippy::unwrap_used)]

// Every program of tests uses another part of it.
#[allow(dead_code)]
mod made_up;

use std::path::Path;

use made_up::{ONE_TOKEN, Scene, models};
use ratatui::buffer::Buffer;
use tt_fixtures::{Made, Place, Row};
use tt_model::Model;
use tt_view::{Colours, FileScreen, Key, Look, Page, picture};

/// Every model of the generator, as it was written and as it was read.
fn generated(test: &str) -> Vec<(Made, Model)> {
    let directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join(test);
    // It is there when the test ran before.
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

/// All that a user can look at.
fn looks() -> Vec<(Look, Colours)> {
    let mut looks = Vec::new();
    for page in [Page::Map, Page::Passes, Page::Sources, Page::Help] {
        let mut look = Look::default();
        look.page = page;
        looks.push((look, Colours::None));
    }
    let mut window = Look::default();
    window.window = true;
    looks.push((window.clone(), Colours::Of16));
    for (mut look, colours) in [(window, Colours::Full), (Look::default(), Colours::Of256)] {
        look.halves = true;
        looks.push((look, colours));
    }
    looks
}

fn check(what: &str, rows: &[String], (width, height): (u16, u16)) {
    if width < 80 || height < 24 {
        let words = format!("The map needs 80 by 24. This window has {width} by {height}.");
        let all = rows.join(" ");
        // As much of it as finds room.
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
fn a_window_of_any_size_has_a_picture_or_says_that_it_is_too_small() {
    let too_small = [1, 2, 7, 60, 79].map(|width| [1, 23, 100].map(|height| (width, height)));
    let too_low = [(80, 1), (300, 23)];
    let large = [(80, 24), (81, 25), (120, 100), (300, 24), (300, 100)];
    let sizes = [too_small.as_flattened(), &too_low, &large].concat();
    for (made, model) in generated("sizes") {
        let scene = Scene::new(model, 1 << 20).run(2, ONE_TOKEN);
        let mut file = FileScreen::new(Colours::None);
        for (width, height) in sizes.iter().copied() {
            let what = format!("{} at {width} by {height}", made.label);
            for (mut look, colours) in looks() {
                // Someone has moved the map as far down as it goes, and then made the window larger.
                look.top = 1000;
                let drawn = picture(&scene.moment(), &mut look, colours, width, height);
                assert_eq!((drawn.area.width, drawn.area.height), (width, height));
                check(&what, &rows(&drawn), (width, height));
            }
            check(
                &what,
                &rows(&file.picture(&scene.model, width, height)),
                (width, height),
            );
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

/// The numbers of the layers at the left edge of the map.
fn layers(rows: &[String]) -> Vec<u32> {
    let numbers = rows
        .iter()
        .filter_map(|row| row.get(..4)?.trim().parse().ok());
    numbers.collect()
}

#[test]
fn a_model_with_forty_layers_can_be_looked_through_with_the_arrow_keys() {
    let (_, model) = generated("forty")
        .into_iter()
        .find(|(made, _)| made.label == "many-layers")
        .unwrap();
    let mut screen = FileScreen::new(Colours::None);
    let mut seen = layers(&rows(&screen.picture(&model, 80, 24)));
    let first = seen.clone();
    assert_eq!(first[0], 0);
    for _ in 0..50 {
        screen.press(Key::Down, &model);
        let now = layers(&rows(&screen.picture(&model, 80, 24)));
        assert_eq!(now.len(), first.len());
        seen.extend(now);
    }
    let last = layers(&rows(&screen.picture(&model, 80, 24)));
    assert_eq!(last.last(), Some(&39));
    seen.sort_unstable();
    seen.dedup();
    assert_eq!(seen, (0..40).collect::<Vec<u32>>());
    // It was pressed more often than there are layers, and the first press back moves all the same.
    screen.press(Key::Up, &model);
    let back = layers(&rows(&screen.picture(&model, 80, 24)));
    assert_eq!(back[0], last[0] - 1);
}

#[test]
fn a_model_with_a_hundred_and_thirty_experts_says_how_many_share_a_cell() {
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
    assert!(narrow.contains(&" Every cell stands for 2 experts.".to_owned()));
    let wide = text(200);
    assert!(wide[4].ends_with(" 129"), "{}", wide[4]);
    assert!(!wide.join("\n").contains("Every cell stands"));
}

/// Without a window there is no keys' line and nothing to scroll, so all layers are there.
#[test]
fn a_printed_map_has_a_row_for_every_layer() {
    for (made, model) in generated("printed") {
        let rows = rows(&FileScreen::new(Colours::None).printed(&model, 80));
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
        assert_eq!(layers(&rows), written, "{}: {rows:#?}", made.label);
        assert!(!rows.join("\n").contains("quit"), "{}", made.label);
        let has_table = made
            .tensors
            .iter()
            .any(|tensor| tensor.place == Place::Table);
        assert_eq!(
            rows.iter().any(|row| row.contains("token table")),
            has_table,
            "{}",
            made.label
        );
    }
}

#[test]
fn the_pictures_in_the_example_have_models_of_the_real_size() {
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
