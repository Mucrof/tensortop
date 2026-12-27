//! Tests of the text below the map: its position, the highlighted tokens, and that lines don't move
//! while the text grows.

// The clippy option that allows unwrap in tests only covers functions marked `#[test]`, not the
// helpers in this file.
#![allow(clippy::unwrap_used)]

// Each test binary only uses part of this module.
#[allow(dead_code)]
mod synthetic;

use ratatui::buffer::{Buffer, Cell};
use ratatui::style::Modifier;
use synthetic::{ONE_TOKEN, PassParams, Scene, scenes};
use tt_session::{PassKind, Reason, Source, SourceState};
use tt_view::{ColorSupport, Origin, Page, ViewSettings, draw};

fn drawn(scene: &Scene, settings: &mut ViewSettings, width: u16, height: u16) -> Buffer {
    draw(
        &scene.frame_data(),
        settings,
        ColorSupport::Ansi16,
        width,
        height,
    )
}

fn rows(buffer: &Buffer) -> Vec<String> {
    let rows = buffer.content.chunks(usize::from(buffer.area.width));
    let text = |row: &[Cell]| row.iter().map(Cell::symbol).collect::<String>();
    rows.map(|row| text(row).trim_end().to_owned()).collect()
}

/// Returns the row where the text begins, and its lines without the label.
fn text(rows: &[String]) -> Option<(usize, Vec<String>)> {
    let first = rows.iter().position(|row| row.starts_with(" text  "))?;
    let is_text = |(index, row): &(usize, &String)| *index == 0 || row.starts_with("       ");
    let text = rows[first..].iter().enumerate().take_while(is_text);
    let text = text.map(|(_, row)| row.chars().skip(7).collect());
    Some((first, text.collect()))
}

/// Returns the highlighted text below the map.
fn highlighted(buffer: &Buffer) -> String {
    let below = buffer
        .content
        .iter()
        .skip(20 * usize::from(buffer.area.width));
    let highlighted_cells = below.filter(|cell| cell.modifier.contains(Modifier::UNDERLINED));
    highlighted_cells.map(Cell::symbol).collect()
}

#[test]
fn text_is_shown_if_available_and_can_be_hidden() {
    let without = rows(&drawn(
        &scenes::low_memory(),
        &mut ViewSettings::default(),
        80,
        24,
    ));
    assert_eq!(text(&without), None);
    let mut settings = ViewSettings::default();
    let with = rows(&drawn(&scenes::text(), &mut settings, 80, 24));
    // There is only room for one row, which also shows the text of earlier passes.
    let line = " text  …nd in the morning the river stood at the willow. The boat felt its rope";
    assert_eq!(with[22], line);
    assert_eq!(with[..22], without[..22]);
    settings.show_text = Some(false);
    assert_eq!(
        rows(&drawn(&scenes::text(), &mut settings, 80, 24)),
        without
    );
}

/// If the text is enabled with the key but unavailable, its row says how to get it.
#[test]
fn reason_for_missing_text_is_shown() {
    let mut settings = ViewSettings::default();
    settings.show_text = Some(true);
    let mut line = |scene: &Scene| rows(&drawn(scene, &mut settings, 80, 24))[22].clone();
    let mut scene = scenes::low_memory();
    let not_asked = " text  disabled. Start tensortop with --text to see it.";
    assert_eq!(line(&scene), not_asked);
    scene.sources.insert(Source::Text, SourceState::Off);
    assert_eq!(line(&scene), not_asked);
    scene.origin = Origin::Recording;
    let not_there = " text  not in this recording. Record with --text to include it.";
    assert_eq!(line(&scene), not_there);
    let lost = SourceState::Unavailable(Reason::NeedsRoot);
    scene.sources.insert(Source::Text, lost);
    assert_eq!(line(&scene), " text  unavailable: root is required");
}

/// A larger window has several rows for the text. While tokens are added, existing lines only move
/// up when a new line begins.
#[test]
fn lines_do_not_jump_while_the_text_grows() {
    let mut scene = scenes::prompt().with_text();
    let mut settings = ViewSettings::default();
    let mut before: Option<(Vec<String>, Vec<String>)> = None;
    let (mut same, mut moved) = (0, 0);
    for _ in 0..150 {
        scene = scene.run(1, ONE_TOKEN);
        let buffer = drawn(&scene, &mut settings, 80, 40);
        let mut rows = rows(&buffer);
        let (first, lines) = text(&rows).unwrap();
        assert_eq!((first, lines.len()), (23, 6), "{rows:#?}");
        // Only compare the line with the keys, because the legend changes from pass to pass.
        let below = rows.split_off(rows.len() - 1);
        let kept = lines.len() - 1;
        if let Some((last_below, last)) = before {
            if last[..kept] == lines[..kept] {
                assert!(lines[kept].starts_with(last[kept].trim_end()), "{lines:#?}");
                same += 1;
            } else {
                // A growing word can wrap to the next line.
                let without_a_word = |line: &str| line.rsplit_once(' ').unwrap().0.to_owned();
                assert_eq!(last[1..kept], lines[..kept - 1], "{last:#?} {lines:#?}");
                let full = without_a_word(&last[kept]);
                assert!(lines[kept - 1].starts_with(&full), "{last:#?} {lines:#?}");
                moved += 1;
            }
            assert_eq!(last_below, below);
        }
        before = Some((below, lines));
    }
    assert!(same > 100 && moved > 5, "{same} {moved}");
}

#[test]
fn text_of_the_shown_pass_is_highlighted() {
    let mut scene = scenes::text();
    for width in [80, 200] {
        for height in [24, 40] {
            let buffer = drawn(&scene, &mut ViewSettings::default(), width, height);
            assert_eq!(highlighted(&buffer), " rope", "{width} {height}");
        }
    }
    // The story ends with two line breaks, and the second one is an empty line.
    let to_the_end = " grow tight. It had waited so long for this that it forgot to be afraid.";
    for (tokens, expected) in [(17, to_the_end), (1, "¶¶"), (1, "Tell")] {
        scene = scene.run(
            1,
            PassParams {
                tokens,
                ..ONE_TOKEN
            },
        );
        for height in [24, 40] {
            let buffer = drawn(&scene, &mut ViewSettings::default(), 80, height);
            // Spaces at the end of a line aren't drawn.
            let shown = highlighted(&buffer).replace(' ', "");
            assert_eq!(shown, expected.replace(' ', ""), "{height}");
        }
    }
    let lines = text(&rows(&drawn(&scene, &mut ViewSettings::default(), 80, 40)));
    let (_, lines) = lines.unwrap();
    assert_eq!(lines[4..], ["this that it forgot to be afraid.¶¶", "Tell"]);
}

/// The answer continues the end of the prompt, so that's the part to show.
#[test]
fn end_of_a_long_prompt_is_shown() {
    let of_a_prompt = PassParams {
        tokens: 512,
        kind: PassKind::Prompt,
        ..ONE_TOKEN
    };
    let scene = scenes::text().run(1, of_a_prompt);
    let buffer = drawn(&scene, &mut ViewSettings::default(), 80, 40);
    let (_, lines) = text(&rows(&buffer)).unwrap();
    assert_eq!(lines.len(), 6);
    let all = lines.join("");
    let shown = highlighted(&buffer);
    assert_eq!(all.replace(' ', ""), shown.replace(' ', ""));
    // A new prompt starts on its own line, even if the previous answer ended in the middle of one.
    let scene = scenes::text().run(
        1,
        PassParams {
            tokens: 5,
            ..of_a_prompt
        },
    );
    let (_, lines) = text(&rows(&drawn(&scene, &mut ViewSettings::default(), 80, 40))).unwrap();
    assert_eq!(lines[5], " grow tight. It had");
    assert!(lines[4].ends_with(" boat felt its rope"), "{lines:#?}");
}

/// The list shows the text of each pass, next to its time and disk reads.
#[test]
fn list_of_passes_shows_their_text() {
    let of_a_prompt = PassParams {
        tokens: 40,
        kind: PassKind::Prompt,
        ..ONE_TOKEN
    };
    let scene = scenes::text().run(1, of_a_prompt).run(2, ONE_TOKEN);
    let mut settings = ViewSettings::default();
    settings.page = Page::Passes;
    let work = |scene: &Scene, settings: &mut ViewSettings| -> Vec<String> {
        let rows = rows(&drawn(scene, settings, 80, 24));
        let of_row = |row: &String| row.chars().skip(20).take(20).collect::<String>();
        let rows = rows[2..7].iter().map(of_row);
        rows.map(|row| row.trim_end().to_owned()).collect()
    };
    let listed = ["tokens", "1   lay", "1   It", "40 (prompt)", "1   rope"];
    assert_eq!(work(&scene, &mut settings), listed);
    let mut lost = scene;
    lost.lose_text(2);
    let listed = ["tokens", "1  [?]", "1  [?]", "40 (prompt)", "1   rope"];
    assert_eq!(work(&lost, &mut settings), listed);
    let without = ["tokens", "1", "1", "40 (prompt)", "1"];
    let scene = scenes::low_memory().run(1, of_a_prompt).run(2, ONE_TOKEN);
    assert_eq!(work(&scene, &mut settings), without);
    // Without --text nothing was recorded, so the list doesn't show the text as lost. The key can't
    // change that.
    settings.show_text = Some(true);
    assert_eq!(work(&scene, &mut settings), without);
}

/// A pass that processes two tokens may belong to two requests, unless one of the tokens was
/// proposed by a draft model.
#[test]
fn note_about_mixed_text_is_shown_for_parallel_requests() {
    let two = PassParams {
        tokens: 2,
        ..ONE_TOKEN
    };
    let helped = PassParams {
        draft_passes: 3,
        ..two
    };
    let of_a_prompt = PassParams {
        kind: PassKind::Prompt,
        ..two
    };
    for (like, expected) in [
        (ONE_TOKEN, false),
        (two, true),
        (helped, false),
        (of_a_prompt, false),
    ] {
        let scene = scenes::text().run(3, like).run(2, ONE_TOKEN);
        for page in [Page::Map, Page::Passes] {
            let mut settings = ViewSettings::default();
            settings.page = page;
            let mut says_it = || {
                let rows = rows(&drawn(&scene, &mut settings, 80, 40));
                let message =
                    " If the engine processes several requests at once, their text is mixed.";
                rows.iter().any(|row| row == message)
            };
            assert_eq!(says_it(), expected, "{page:?} {like:?}");
        }
        let mut settings = ViewSettings::default();
        settings.show_text = Some(false);
        let rows = rows(&drawn(&scene, &mut settings, 80, 40));
        assert!(!rows.iter().any(|row| row.ends_with("mixed.")), "{like:?}");
    }
}

/// The events of some passes were lost, so there is a gap in the text.
#[test]
fn lost_text_is_shown_as_a_single_gap() {
    let mut scene = scenes::lost_text();
    let end = |scene: &Scene| {
        let buffer = drawn(scene, &mut ViewSettings::default(), 80, 24);
        let rows = rows(&buffer);
        let tokens: Vec<&str> = rows[22].rsplitn(3, ' ').collect();
        (tokens[0].to_owned(), highlighted(&buffer))
    };
    assert_eq!(end(&scene), ("boat[?][?]".to_owned(), "[?]".to_owned()));
    scene = scene.run(1, ONE_TOKEN);
    assert_eq!(end(&scene), ("grow".to_owned(), " grow".to_owned()));
    let rows = rows(&drawn(&scene, &mut ViewSettings::default(), 80, 24));
    assert!(rows[22].ends_with(" The boat[?] grow"), "{}", rows[22]);
}
