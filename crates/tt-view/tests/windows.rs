//! Windows of every size, with every model that the generator knows.

// The setting that lets tests unwrap does not reach the functions beside them.
#![allow(clippy::unwrap_used)]

// Every program of tests uses another part of it.
#[allow(dead_code)]
mod made_up;

use std::path::Path;

use made_up::{ONE_TOKEN, Scene, models, scenes};
use ratatui::buffer::Buffer;
use tt_fixtures::{Made, Place, Row};
use tt_model::{Model, PageSize};
use tt_session::{ModelNo, Observation, Session, Start, Time};
use tt_view::{Colours, FileScreen, Key, Look, Origin, Page, Screen, picture};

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
    // With all colours there is one key more to explain.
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

/// Where something would cover something else, there is this sign.
fn nothing_is_covered(what: &str, rows: &[String]) {
    let covered = rows.iter().any(|row| row.contains('#'));
    assert!(!covered, "{what}: {rows:#?}");
}

fn check(what: &str, rows: &[String], (width, height): (u16, u16)) {
    nothing_is_covered(what, rows);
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
        let scene = Scene::new(model, 1 << 20).with_text().run(2, ONE_TOKEN);
        let mut file = FileScreen::new(Colours::None);
        for (width, height) in sizes.iter().copied() {
            let what = format!("{} at {width} by {height}", made.label);
            for (mut look, colours) in looks() {
                // Someone has moved the map as far down as it goes, and then made the window larger.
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

/// A model can have its experts in a single layer.
#[test]
fn the_line_about_one_token_says_in_how_many_layers_there_are_experts() {
    let mut single = 0;
    for (made, model) in generated("one_token") {
        let mut screen = FileScreen::new(Colours::None);
        let head = rows(&screen.picture(&model, 120, 40))[1..3].join(" ");
        assert!(!head.contains(" 1 layers"), "{}: {head}", made.label);
        single += usize::from(head.contains(" experts in one layer"));
    }
    assert!(single > 0);
}

/// The smallest window has the least room, and every scene says something else in it.
#[test]
fn nothing_covers_anything_in_the_smallest_window() {
    // Two passes share a zero, and the file lies unused beside the copies: much for one line.
    let mut zero = scenes::copies();
    zero.share_the_disk(2);
    for scene in scenes::ALL.iter().map(|scene| scene()).chain([zero]) {
        for (mut look, colours) in looks() {
            for chosen in [None, Some(1)] {
                look.chosen = chosen;
                let drawn = rows(&picture(&scene.moment(), &mut look, colours, 80, 24));
                nothing_is_covered("the smallest window", &drawn);
            }
        }
    }
}

/// The numbers of the layers at the left edge of the map. The chosen one has a mark before it.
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

/// What stands behind the mark of the chosen row.
fn chosen(rows: &[String]) -> Option<String> {
    let chosen = rows.iter().find_map(|row| row.strip_prefix('>'))?;
    chosen.split_whitespace().next().map(str::to_owned)
}

/// Forty layers have no room in a small window.
#[test]
fn the_map_moves_along_when_the_chosen_layer_would_leave_the_window() {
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
    // Behind the last layer stands what belongs to none, and nothing behind that.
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

/// A session that knows this model, and no pass.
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
    let loaded = Observation::ModelLoaded {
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

/// Without a window there is no keys' line and nothing to scroll, so all layers are there.
#[test]
fn a_printed_map_has_a_row_for_every_layer() {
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
            of_the_file.iter().any(|row| row.contains("token table")),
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
