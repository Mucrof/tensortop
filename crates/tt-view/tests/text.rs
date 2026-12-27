//! The text under the map: where it stands, what stands out in it, and that it does not jump.

// The setting that lets tests unwrap does not reach the functions beside them.
#![allow(clippy::unwrap_used)]

// Every program of tests uses another part of it.
#[allow(dead_code)]
mod made_up;

use made_up::{Like, ONE_TOKEN, Scene, scenes};
use ratatui::buffer::{Buffer, Cell};
use ratatui::style::Modifier;
use tt_session::{PassKind, Reason, Source, SourceState};
use tt_view::{Colours, Look, Origin, Page, picture};

fn drawn(scene: &Scene, look: &mut Look, width: u16, height: u16) -> Buffer {
    picture(&scene.moment(), look, Colours::Of16, width, height)
}

fn rows(buffer: &Buffer) -> Vec<String> {
    let rows = buffer.content.chunks(usize::from(buffer.area.width));
    let text = |row: &[Cell]| row.iter().map(Cell::symbol).collect::<String>();
    rows.map(|row| text(row).trim_end().to_owned()).collect()
}

/// The rows of the text, without its name, and the place of the first one.
fn text(rows: &[String]) -> Option<(usize, Vec<String>)> {
    let first = rows.iter().position(|row| row.starts_with(" text  "))?;
    let is_text = |(no, row): &(usize, &String)| *no == 0 || row.starts_with("       ");
    let text = rows[first..].iter().enumerate().take_while(is_text);
    let text = text.map(|(_, row)| row.chars().skip(7).collect());
    Some((first, text.collect()))
}

/// What stands out below the map.
fn words_of_this_pass(buffer: &Buffer) -> String {
    let below = buffer
        .content
        .iter()
        .skip(20 * usize::from(buffer.area.width));
    let stand_out = below.filter(|cell| cell.modifier.contains(Modifier::UNDERLINED));
    stand_out.map(Cell::symbol).collect()
}

#[test]
fn the_text_is_shown_when_it_is_known_and_a_key_takes_it_away() {
    let without = rows(&drawn(&scenes::low_memory(), &mut Look::default(), 80, 24));
    assert_eq!(text(&without), None);
    let mut look = Look::default();
    let with = rows(&drawn(&scenes::text(), &mut look, 80, 24));
    // One row is all there is, and it holds the words before this pass as well.
    let line = " text  …nd in the morning the river stood at the willow. The boat felt its rope";
    assert_eq!(with[22], line);
    assert_eq!(with[..22], without[..22]);
    look.text = Some(false);
    assert_eq!(rows(&drawn(&scenes::text(), &mut look, 80, 24)), without);
}

/// Somebody presses the key and sees nothing: then the place of the text says how to get it.
#[test]
fn a_text_that_is_not_known_says_why() {
    let mut look = Look::default();
    look.text = Some(true);
    let mut line = |scene: &Scene| rows(&drawn(scene, &mut look, 80, 24))[22].clone();
    let mut scene = scenes::low_memory();
    let not_asked = " text  not asked for. Start tensortop with --text to see it.";
    assert_eq!(line(&scene), not_asked);
    scene.sources.insert(Source::Text, SourceState::Off);
    assert_eq!(line(&scene), not_asked);
    scene.origin = Origin::Recording;
    let not_there = " text  not in this recording. It takes --text to record it.";
    assert_eq!(line(&scene), not_there);
    let lost = SourceState::Missing(Reason::NeedsRoot);
    scene.sources.insert(Source::Text, lost);
    assert_eq!(line(&scene), " text  not known: that needs root");
}

/// In a larger window the text has some rows of its own. Word after word comes, and what stands
/// there already only moves up by a whole line.
#[test]
fn the_lines_keep_their_places_while_the_text_grows() {
    let mut scene = scenes::prompt().with_text();
    let mut look = Look::default();
    let mut before: Option<(Vec<String>, Vec<String>)> = None;
    let (mut same, mut moved) = (0, 0);
    for _ in 0..150 {
        scene = scene.run(1, ONE_TOKEN);
        let buffer = drawn(&scene, &mut look, 80, 40);
        let mut rows = rows(&buffer);
        let (first, lines) = text(&rows).unwrap();
        assert_eq!((first, lines.len()), (23, 6), "{rows:#?}");
        // Only the keys: the legend learns new signs from pass to pass.
        let below = rows.split_off(rows.len() - 1);
        let kept = lines.len() - 1;
        if let Some((last_below, last)) = before {
            if last[..kept] == lines[..kept] {
                assert!(lines[kept].starts_with(last[kept].trim_end()), "{lines:#?}");
                same += 1;
            } else {
                // A word can go to the next line when it grows.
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
fn the_words_of_the_pass_that_is_shown_stand_out() {
    let mut scene = scenes::text();
    for width in [80, 200] {
        for height in [24, 40] {
            let buffer = drawn(&scene, &mut Look::default(), width, height);
            assert_eq!(words_of_this_pass(&buffer), " rope", "{width} {height}");
        }
    }
    // Two lines end with the last word of the story, and one of them is empty.
    let to_the_end = " grow tight. It had waited so long for this that it forgot to be afraid.";
    for (words, expected) in [(17, to_the_end), (1, "¶¶"), (1, "Tell")] {
        scene = scene.run(
            1,
            Like {
                tokens: words,
                ..ONE_TOKEN
            },
        );
        for height in [24, 40] {
            let buffer = drawn(&scene, &mut Look::default(), 80, height);
            // A blank where a line breaks is not drawn.
            let shown = words_of_this_pass(&buffer).replace(' ', "");
            assert_eq!(shown, expected.replace(' ', ""), "{height}");
        }
    }
    let lines = text(&rows(&drawn(&scene, &mut Look::default(), 80, 40)));
    let (_, lines) = lines.unwrap();
    assert_eq!(lines[4..], ["this that it forgot to be afraid.¶¶", "Tell"]);
}

/// The end of a long prompt is what the answer goes on from.
#[test]
fn of_a_prompt_that_is_longer_than_the_room_the_end_is_shown() {
    let of_a_prompt = Like {
        tokens: 512,
        kind: PassKind::Prompt,
        ..ONE_TOKEN
    };
    let scene = scenes::text().run(1, of_a_prompt);
    let buffer = drawn(&scene, &mut Look::default(), 80, 40);
    let (_, lines) = text(&rows(&buffer)).unwrap();
    assert_eq!(lines.len(), 6);
    let all = lines.join("");
    let shown = words_of_this_pass(&buffer);
    assert_eq!(all.replace(' ', ""), shown.replace(' ', ""));
    // Another question begins a new line, wherever the answer before it ended.
    let scene = scenes::text().run(
        1,
        Like {
            tokens: 5,
            ..of_a_prompt
        },
    );
    let (_, lines) = text(&rows(&drawn(&scene, &mut Look::default(), 80, 40))).unwrap();
    assert_eq!(lines[5], " grow tight. It had");
    assert!(lines[4].ends_with(" boat felt its rope"), "{lines:#?}");
}

/// The list of passes has the words of each of them, and there one can see what a word has cost.
#[test]
fn the_list_of_passes_names_their_words() {
    let of_a_prompt = Like {
        tokens: 40,
        kind: PassKind::Prompt,
        ..ONE_TOKEN
    };
    let scene = scenes::text().run(1, of_a_prompt).run(2, ONE_TOKEN);
    let mut look = Look::default();
    look.page = Page::Passes;
    let work = |scene: &Scene, look: &mut Look| -> Vec<String> {
        let rows = rows(&drawn(scene, look, 80, 24));
        let of_row = |row: &String| row.chars().skip(20).take(20).collect::<String>();
        let rows = rows[2..7].iter().map(of_row);
        rows.map(|row| row.trim_end().to_owned()).collect()
    };
    let listed = ["tokens", "1   lay", "1   It", "40 of a prompt", "1   rope"];
    assert_eq!(work(&scene, &mut look), listed);
    let mut lost = scene;
    lost.forget_the_words(2);
    let listed = ["tokens", "1  [?]", "1  [?]", "40 of a prompt", "1   rope"];
    assert_eq!(work(&lost, &mut look), listed);
    let without = ["tokens", "1", "1", "40 of a prompt", "1"];
    let scene = scenes::low_memory().run(1, of_a_prompt).run(2, ONE_TOKEN);
    assert_eq!(work(&scene, &mut look), without);
    // Nothing is lost when nobody has asked for it, and this key asks too late.
    look.text = Some(true);
    assert_eq!(work(&scene, &mut look), without);
}

/// A pass that reads two words can go on with two answers, unless a helper model has proposed one of
/// them.
#[test]
fn words_that_can_be_those_of_several_answers_are_said_to_be_mixed() {
    let two = Like {
        tokens: 2,
        ..ONE_TOKEN
    };
    let helped = Like { helpers: 3, ..two };
    let of_a_prompt = Like {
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
            let mut look = Look::default();
            look.page = page;
            let mut says_it = || {
                let rows = rows(&drawn(&scene, &mut look, 80, 40));
                let sentence =
                    " When the engine answers several requests at once, their words are mixed.";
                rows.iter().any(|row| row == sentence)
            };
            assert_eq!(says_it(), expected, "{page:?} {like:?}");
        }
        let mut look = Look::default();
        look.text = Some(false);
        let rows = rows(&drawn(&scene, &mut look, 80, 40));
        assert!(!rows.iter().any(|row| row.ends_with("mixed.")), "{like:?}");
    }
}

/// The records of some passes are lost, and the text has a gap.
#[test]
fn words_that_are_not_known_leave_one_sign() {
    let mut scene = scenes::words_lost();
    let end = |scene: &Scene| {
        let buffer = drawn(scene, &mut Look::default(), 80, 24);
        let rows = rows(&buffer);
        let words: Vec<&str> = rows[22].rsplitn(3, ' ').collect();
        (words[0].to_owned(), words_of_this_pass(&buffer))
    };
    assert_eq!(end(&scene), ("boat[?][?]".to_owned(), "[?]".to_owned()));
    scene = scene.run(1, ONE_TOKEN);
    assert_eq!(end(&scene), ("grow".to_owned(), " grow".to_owned()));
    let rows = rows(&drawn(&scene, &mut Look::default(), 80, 24));
    assert!(rows[22].ends_with(" The boat[?] grow"), "{}", rows[22]);
}
