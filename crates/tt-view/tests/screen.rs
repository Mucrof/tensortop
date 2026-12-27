//! Tests of the screen with sessions from synthetic recordings: what the keys do, and whether the
//! pictures match the known answers.

// The clippy option that allows unwrap in tests only covers functions marked `#[test]`, not the
// helpers in this file.
#![allow(clippy::unwrap_used)]

use std::collections::BTreeSet;

use ratatui::buffer::Buffer;
use ratatui::style::Modifier;
use tt_fixtures::{Answer, InMemory, MadePass, MadeRecording, OfNoPiece, Part, Used, recordings};
use tt_model::Reading;
use tt_session::recording::{Reader, from_line};
use tt_session::{ModelNo, Observation, PassNo, Session, Source, SourceState};
use tt_view::{Colours, Key, Origin, Screen, Wish};

fn observations(recording: &MadeRecording) -> Vec<Observation> {
    let reader = Reader::new(recording.text.as_bytes()).unwrap();
    reader.map(Result::unwrap).collect()
}

fn empty() -> Session {
    Session::new(64 << 20)
}

fn played(recording: &MadeRecording) -> Session {
    let mut session = empty();
    for observation in observations(recording) {
        session.observe(observation).unwrap();
    }
    session
}

fn recording(label: &str) -> MadeRecording {
    let found = recordings().into_iter().find(|made| made.label == label);
    found.unwrap()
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

fn live() -> Screen {
    Screen::new(Colours::Full, Origin::Live)
}

fn drawn(screen: &mut Screen, session: &Session) -> Vec<String> {
    rows(&screen.picture(session, 80, 24))
}

/// Maximum number of pictures to draw per recording. Short ones are drawn after every observation.
const LOOKS: usize = 200;

#[test]
fn every_state_of_a_recording_can_be_drawn() {
    for made in recordings() {
        let mut session = empty();
        let letters = ['w', 'h', 'p', 's'].map(|letter| vec![Key::Character(letter)]);
        let into_a_layer = vec![Key::Down, Key::Down, Key::Enter, Key::Down];
        let into_a_tensor = [Key::Enter, Key::Down, Key::Down, Key::Down, Key::Enter];
        let mut keys = vec![vec![], into_a_layer, into_a_tensor.to_vec()];
        keys.extend(letters);
        let screens = keys.iter().map(|keys| {
            let mut screen = live();
            for key in keys {
                screen.press(*key, &session);
            }
            screen
        });
        let mut screens: Vec<Screen> = screens.collect();
        let observations = observations(&made);
        let every = observations.len().div_ceil(LOOKS);
        for (no, observation) in observations.into_iter().enumerate() {
            session.observe(observation).unwrap();
            if no % every != 0 {
                continue;
            }
            // Use the screens in turn, so that each of them draws parts of every recording.
            let next = no / every % screens.len();
            let screen = &mut screens[next];
            let rows = drawn(screen, &session);
            let what = format!("{}, observation {no}", made.label);
            assert!(rows[0].starts_with(" tensortop"), "{what}: {}", rows[0]);
            assert!(rows[23].ends_with("q quit"), "{what}: {}", rows[23]);
            // This character marks overlapping text.
            assert!(!rows.join("").contains('#'), "{what}: {rows:#?}");
        }
    }
}

/// A screen caches what old passes read from disk. That must not make a difference, neither in the
/// lines above the map nor in the list of passes.
#[test]
fn long_running_screen_matches_a_new_one() {
    for made in recordings() {
        let (mut session, mut old) = (empty(), live());
        let observations = observations(&made);
        let every = observations.len().div_ceil(LOOKS);
        for (no, observation) in observations.into_iter().enumerate() {
            session.observe(observation).unwrap();
            if no % every != 0 {
                continue;
            }
            let mut new = live();
            let both = [&mut old, &mut new].map(|screen| {
                let head = drawn(screen, &session)[..4].to_vec();
                screen.press(Key::Character('p'), &session);
                let passes = drawn(screen, &session);
                screen.press(Key::Escape, &session);
                (head, passes)
            });
            assert_eq!(both[0], both[1], "{}, observation {no}", made.label);
        }
    }
}

/// Formats an amount in the unit of the total. Only supports the sizes that occur in the
/// recordings.
fn amount(bytes: u64, whole: u64) -> String {
    assert!((1 << 10..1 << 20).contains(&bytes), "{bytes}");
    let tenths = (bytes * 10 + 512) / 1024;
    match (whole, tenths) {
        (0x10_0000.., _) => format!("0.{:02} MiB", (bytes * 100 + (1 << 19)) >> 20),
        (_, ..100) => format!("{}.{} KiB", tenths / 10, tenths % 10),
        _ => format!("{} KiB", (bytes + 512) / 1024),
    }
}

/// Returns the pass that an answer is about.
fn pass_of<'a>(made: &'a MadeRecording, answer: &Answer) -> &'a MadePass {
    let mut passes = made.passes.iter();
    let pass = passes.find(|pass| (pass.model, pass.pass) == (answer.model, answer.pass));
    pass.unwrap()
}

/// Returns how many bytes this pass read from disk: from the model, and from anywhere else.
fn read_by(pass: &MadePass, about_all: &Answer) -> Option<(u64, u64)> {
    let OfNoPiece {
        again_bytes,
        other_bytes,
        ..
    } = pass.read_of_no_piece?;
    Some((about_all.traffic?.read_bytes + again_bytes, other_bytes))
}

fn percent(part: u64, whole: u64) -> String {
    match (part * 1000 + whole / 2) / whole {
        tenths @ 1..10 => format!("0.{tenths} %"),
        _ => format!("{} %", (part * 100 + whole / 2) / whole),
    }
}

#[test]
fn head_matches_the_expected_answers() {
    let (mut compared, mut others) = (0, 0);
    for made in recordings() {
        let session = played(&made);
        let whole = made
            .answers
            .iter()
            .filter(|answer| answer.part == Part::Everything);
        for answer in whole {
            let mut screen = live();
            screen.stay_at(ModelNo(answer.model), PassNo(answer.pass));
            let rows = drawn(&mut screen, &session);
            let what = format!("{}, pass {}: {rows:#?}", made.label, answer.pass);
            assert!(
                rows[1].starts_with(&format!(" pass {} ", answer.pass)),
                "{what}"
            );
            let least = match answer.used {
                Used::Yes { at_least: true, .. } => "≥ ",
                _ => "",
            };
            // If there's little room, only one of the two numbers is shown.
            let [first, second] = match answer.used {
                Used::No => ["used 0".to_owned(), "used 0".to_owned()],
                Used::Yes { bytes, .. } => [
                    amount(bytes, answer.size_bytes),
                    percent(bytes, answer.size_bytes),
                ]
                .map(|amount| format!("used {least}{amount}")),
                Used::Unknown(_) => ["used: unknown".to_owned(), "used: unknown".to_owned()],
            };
            let row = rows[1].replace("at least", "≥");
            assert!(
                row.contains(&first) || row.contains(&second),
                "{first} {what}"
            );
            let row = rows[2].strip_prefix(" from disk   ");
            let row = row.unwrap_or_else(|| panic!("{what}"));
            match read_by(pass_of(&made, answer), answer) {
                None => assert!(row.starts_with("unknown"), "{what}"),
                Some((read, other)) => {
                    let words: Vec<&str> = row.split([' ', ',']).take(2).collect();
                    let shown = if read == 0 {
                        words[0].to_owned()
                    } else {
                        words.join(" ")
                    };
                    assert!(matches_amount(&shown, Some(read)), "{what}");
                    let is_named = row.contains(" other data");
                    let counts = other > 0 && other >= read / 10;
                    assert_eq!(is_named, counts, "{what}");
                    others += u32::from(is_named && row.contains(" in passes "));
                }
            }
            compared += 1;
        }
    }
    assert!(
        compared > 10 && others > 0,
        "{compared} passes compared, {others} with other reads in a shared interval"
    );
}

/// If some numbers of a pass may be wrong, every page about it has to say so, not just the map.
#[test]
fn uncertain_and_lost_numbers_are_reported_on_every_page() {
    let (mut uncertain, mut incomplete, mut compared) = (0, 0, 0);
    for made in recordings() {
        let session = played(&made);
        let lost: u64 = made.lost.iter().map(|(_, lost)| lost).sum();
        for answer in made.answers.iter().filter(|answer| answer.pass > 0) {
            if answer.part != Part::Everything {
                continue;
            }
            let mut screen = live();
            screen.stay_at(ModelNo(answer.model), PassNo(answer.pass));
            let in_doubt = answer.traffic.is_some_and(|read| read.uncertain);
            for page in ["map", "layer", "tensor"] {
                let text = rows(&screen.picture(&session, 120, 60)).join("\n");
                let what = format!("{}, pass {}, {page}: {text}", made.label, answer.pass);
                let doubt = " may belong to other passes or programs.";
                assert_eq!(text.contains(doubt), in_doubt, "{what}");
                let lost_events = " lost. Press s for details.";
                assert_eq!(text.contains(lost_events), lost > 0, "{what}");
                screen.press(Key::Enter, &session);
            }
            uncertain += u32::from(in_doubt);
            incomplete += u32::from(lost > 0);
            compared += 1;
        }
    }
    assert!((1..compared).contains(&uncertain) && (1..compared).contains(&incomplete));
}

/// The columns are at the same positions in every picture. The disk reads of a pass can still grow
/// after its end, and have to be marked as incomplete until then.
#[test]
fn pass_list_matches_the_expected_answers() {
    let (mut compared, mut so_far, mut bounds, mut between) = (0, 0, 0, 0);
    let mut uncertain = 0;
    for made in recordings() {
        let session = played(&made);
        let answers = made.answers.iter();
        for answer in answers.filter(|answer| answer.part == Part::Everything) {
            let pass = pass_of(&made, answer);
            let mut screen = live();
            screen.stay_at(ModelNo(pass.model), PassNo(pass.pass));
            screen.press(Key::Character('p'), &session);
            let rows = drawn(&mut screen, &session);
            let what = format!("{}, pass {}: {rows:#?}", made.label, pass.pass);
            let chosen = rows.iter().position(|row| row.starts_with('>'));
            let chosen = chosen.unwrap_or_else(|| panic!("{what}"));
            let of_row = |row: &str, from: usize, to: usize| -> String {
                let text: String = row.chars().skip(from).take(to - from).collect();
                text.trim().to_owned()
            };
            let column = |from, to| of_row(&rows[chosen], from, to);

            // The latest pass is at the top, so what was read after a pass is in the row above it.
            let traffic = pass.read_afterwards.unwrap_or_default();
            let again = pass.of_no_piece_afterwards.map_or(0, |of| of.again_bytes);
            let read = traffic.read_bytes + again;
            let above = &rows[chosen - 1];
            assert_eq!(above.contains("between passes"), read > 0, "{what}");
            if read > 0 {
                let shown = of_row(above, 60, 70);
                assert_eq!(shown.starts_with("≤ "), traffic.uncertain, "{what}");
                let shown = shown.trim_start_matches("≤ ");
                assert!(matches_amount(shown, Some(read)), "{what}");
                between += u32::from(again > 0);
            }

            let whole = answer.size_bytes;
            let (least, used_bytes) = match answer.used {
                Used::Yes { bytes, at_least } => (if at_least { "≥ " } else { "" }, bytes),
                Used::No | Used::Unknown(_) => ("", 0),
            };
            let used = match answer.used {
                Used::No => ["0".to_owned(), "0 %".to_owned()],
                Used::Unknown(_) => ["?".to_owned(), String::new()],
                Used::Yes { bytes, .. } => [amount(bytes, whole), percent(bytes, whole)]
                    .map(|amount| format!("{least}{amount}")),
            };
            assert_eq!([column(38, 50), column(50, 59)], used, "{what}");

            let later = pass.disk_shared_with.iter().max();
            let (disk, share) = (column(60, 70), column(70, 80));
            let shared = !pass.disk_shared_with.is_empty();
            let read = read_by(pass, answer);
            match (later.filter(|later| **later > pass.pass), read) {
                (Some(later), _) => {
                    assert_eq!([disk, share], [format!("with {later}"), String::new()])
                }
                (None, None) => assert_eq!([&*disk, &*share], ["?", ""], "{what}"),
                (None, Some((read, _))) => {
                    let traffic = answer.traffic.unwrap();
                    assert_eq!(disk.starts_with("≤ "), traffic.uncertain, "{what}");
                    let disk = disk.trim_start_matches("≤ ");
                    assert!(matches_amount(disk, Some(read)), "{what}");
                    let part = percent(traffic.used_bytes, used_bytes.max(1));
                    let expected = match (traffic.at_least, least.is_empty()) {
                        _ if traffic.so_far => "so far".to_owned(),
                        _ if used_bytes == 0 || shared => String::new(),
                        // If both are lower bounds, the percentage is unknown.
                        (true, false) => "?".to_owned(),
                        (true, true) if traffic.used_bytes == 0 => "?".to_owned(),
                        (true, true) => format!("≥ {part}"),
                        (false, false) if traffic.used_bytes > 0 => format!("≤ {part}"),
                        (false, _) => part,
                    };
                    so_far += u32::from(traffic.so_far);
                    bounds += u32::from(expected.starts_with(['≤', '≥']));
                    assert_eq!(share, expected, "{what}");
                }
            }
            // The explanation below the list begins with the same symbol.
            let signs = rows[3..]
                .iter()
                .filter(|row| !row.contains("other passes or programs"));
            let marked = signs
                .map(|row| of_row(row, 60, 70))
                .any(|disk| disk.starts_with('≤'));
            let explained = rows.iter().any(|row| row.starts_with(" ≤ means that "));
            assert_eq!(explained, marked, "{what}");
            uncertain += u32::from(marked);
            compared += 1;
        }
    }
    assert!(compared > 10, "only {compared} passes were compared");
    let seen = [so_far, bounds, between, uncertain];
    assert!(seen.iter().all(|seen| *seen > 0), "{seen:?}");
}

/// A recording can contain any character. The highlighted part of the picture must be the text of
/// the pass, except for characters that a terminal can't display.
#[test]
fn highlighted_text_matches_the_recording() {
    let mut compared = 0;
    for made in recordings() {
        let session = played(&made);
        let sources = session.sources();
        let is_there = sources.get(&Source::Text) == Some(&SourceState::Working);
        for answer in &made.answers {
            if answer.part != Part::Everything {
                continue;
            }
            let pass = pass_of(&made, answer);
            let mut screen = live();
            screen.stay_at(ModelNo(pass.model), PassNo(pass.pass));
            let buffer = screen.picture(&session, 80, 40);
            let what = format!("{}, pass {}: {:#?}", made.label, pass.pass, rows(&buffer));
            let named = rows(&buffer).iter().any(|row| row.starts_with(" text  "));
            assert_eq!(named, is_there, "{what}");
            let cells = buffer.content.iter();
            let words = cells.filter(|cell| cell.modifier.contains(Modifier::UNDERLINED));
            let words: String = words.map(|cell| cell.symbol()).collect();
            let shown = |character| match character {
                '\n' => Some('¶'),
                '\t' => Some(' '),
                _ if character.is_control() => None,
                _ if character.is_whitespace() => Some(' '),
                _ => Some(character),
            };
            let expected = match &pass.text {
                _ if !is_there => String::new(),
                Some(text) => text.chars().filter_map(shown).collect(),
                None => "[?]".to_owned(),
            };
            // The second cell of a wide character contains a space.
            assert_eq!(words.replace(' ', ""), expected.replace(' ', ""), "{what}");
            compared += u32::from(is_there && pass.text.is_some());
        }
    }
    assert!(compared > 3, "only {compared} passes were compared");
}

/// Read-ahead brings in pages of the file that belong to a copied tensor and to the next one, which
/// is on the GPU. The engine reads neither of them from the file, so they must not be shown as read
/// from disk.
#[test]
fn tensors_outside_the_file_are_not_shown_as_read_from_disk() {
    let made = recording("homes");
    let copied = Part::Tensor("blk.1.attn_output.weight".to_owned());
    let mut answers = made.answers.iter().filter(|answer| answer.part == copied);
    let answer = answers.find(|answer| answer.traffic.is_some_and(|disk| disk.read_bytes > 0));
    let answer = answer.unwrap();
    assert_eq!(answer.traffic.map(|disk| disk.used_bytes), Some(0));
    assert!(matches!(answer.used, Used::Yes { .. }));

    let mut screen = live();
    screen.stay_at(ModelNo(answer.model), PassNo(answer.pass));
    let rows = drawn(&mut screen, &played(&made));
    let layer = rows.iter().find(|row| row.starts_with("   1 "));
    assert_eq!(layer.unwrap(), "   1      █ █", "{rows:#?}");
}

/// Recordings are untrusted input and can contain any number.
#[test]
fn maximum_numbers_in_a_recording_do_not_overflow() {
    for (label, name) in [
        ("passes", "again"),
        ("passes", "other"),
        ("models", "count"),
    ] {
        let mut made = recording(label);
        let key = format!("\"{name}\":");
        let mut parts = made.text.split(&key);
        let mut text = parts.next().unwrap().to_owned();
        for part in parts {
            let behind = part.trim_start_matches(|digit: char| digit.is_ascii_digit());
            text += &format!("{key}{}{behind}", u64::MAX);
        }
        assert_ne!(text, made.text);
        made.text = text;
        let session = played(&made);
        for pass in &made.passes {
            for key in [Key::Escape, Key::Character('p'), Key::Character('s')] {
                let mut screen = live();
                screen.stay_at(ModelNo(pass.model), PassNo(pass.pass));
                screen.press(key, &session);
                drawn(&mut screen, &session);
            }
        }
    }
}

/// Returns the label at the right end of the title, and the number of the shown pass.
fn state(screen: &mut Screen, session: &Session) -> (String, u64) {
    let rows = drawn(screen, session);
    let (_, word) = rows[0].rsplit_once("  ").unwrap();
    let pass = rows[1].split_whitespace().nth(1).unwrap();
    (word.trim().to_owned(), pass.parse().unwrap())
}

#[test]
fn pause_and_arrow_keys_select_a_pass() {
    let made = recording("first");
    let session = played(&made);
    let latest = made.passes.last().unwrap().pass;
    let mut screen = live();
    let following = ("SYNTHETIC LIVE".to_owned(), latest);
    let paused = |pass| ("SYNTHETIC PAUSED".to_owned(), pass);
    assert_eq!(state(&mut screen, &session), following);
    for (key, expected) in [
        (Key::Character(' '), paused(latest)),
        (Key::Left, paused(latest - 1)),
        (Key::Left, paused(latest - 2)),
        (Key::Right, paused(latest - 1)),
        (Key::Right, paused(latest)),
        // There is no later pass.
        (Key::Right, paused(latest)),
        (Key::Character(' '), following.clone()),
        (Key::Left, paused(latest - 1)),
        (Key::End, following.clone()),
    ] {
        assert_eq!(screen.press(key, &session), Wish::GoOn);
        assert_eq!(state(&mut screen, &session), expected, "{key:?}");
    }
    for _ in 0..latest + 3 {
        screen.press(Key::Left, &session);
    }
    assert_eq!(state(&mut screen, &session).1, 1);
}

/// A model with a single tensor.
fn small_model(no: u32, at: u64) -> Observation {
    let line = format!(
        r#"{{"model":{no},"at":{at},"name":"","architecture":"llama","experts_used":[],"value_experts_used":[],"files":[["m",4096]],"tensors":[["output.weight",0,[1024],0,0,4096]]}}"#
    );
    from_line(&line).unwrap().unwrap()
}

/// Each model numbers its own passes, so the number alone would refer to a different pass once the
/// engine has another model.
#[test]
fn paused_screen_keeps_an_unloaded_model_until_it_is_dropped() {
    let (mut session, mut screen) = (empty(), live());
    let mut held = Vec::new();
    let mut observations = observations(&recording("models"));
    observations.retain(|told| !matches!(told, Observation::TargetGone { .. }));
    for observation in observations {
        if matches!(observation, Observation::ModelGone { model, .. } if model == ModelNo(1)) {
            screen.press(Key::Character(' '), &session);
            held = drawn(&mut screen, &session);
        }
        session.observe(observation).unwrap();
    }
    assert!(held[1].starts_with(" pass 2 "), "{held:#?}");
    let map = held.iter().position(String::is_empty).unwrap();
    let rows = drawn(&mut screen, &session);
    assert_eq!(rows[1..map], held[1..map]);
    let sentence = "This model has been unloaded.";
    assert!(rows.join("\n").contains(sentence), "{rows:#?}");
    assert!(rows[23].contains(" m next model "), "{rows:#?}");
    assert!(!held.join("\n").contains(sentence), "{held:#?}");

    let following = ("SYNTHETIC LIVE, DATA LOST".to_owned(), 5);
    let mut other = live();
    other.stay_at(ModelNo(1), PassNo(2));
    for (screen, key) in [(&mut screen, Key::End), (&mut other, Key::Character('m'))] {
        screen.press(key, &session);
        assert_eq!(state(screen, &session), following, "{key:?}");
    }

    // The session keeps the last 16 unloaded models. The first one is dropped once 16 others have
    // been unloaded after it.
    screen.stay_at(ModelNo(1), PassNo(2));
    for no in 10..10 + 16 {
        assert_eq!(state(&mut screen, &session).1, 2, "{no}");
        let at = session.engine().now.0;
        session.observe(small_model(no, at)).unwrap();
        let gone = format!(r#"{{"model_gone":{no},"at":{at}}}"#);
        session.observe(from_line(&gone).unwrap().unwrap()).unwrap();
    }
    assert_eq!(state(&mut screen, &session), following);
}

/// Each engine has its own session, in which the same numbers refer to other models and passes.
#[test]
fn screen_switches_to_the_next_engine_unless_paused() {
    let (mut first, mut next) = (played(&recording("passes")), played(&recording("reasons")));
    // Both get a second model without any passes.
    for session in [&mut first, &mut next] {
        let at = session.engine().now.0;
        session.observe(small_model(9, at)).unwrap();
    }
    for page in [&[][..], &[Key::Character('p')], &[Key::Enter]] {
        let open = |screen: &mut Screen, session| {
            for key in page {
                screen.press(*key, session);
            }
        };
        let mut fresh = live();
        open(&mut fresh, &next);
        let expected = drawn(&mut fresh, &next);

        let mut screen = live();
        for key in [Key::Down, Key::Down] {
            screen.press(key, &first);
        }
        open(&mut screen, &first);
        drawn(&mut screen, &first);
        // The user selects a pass, and later returns to the latest one.
        screen.press(Key::Left, &first);
        assert!(!screen.turns_to_next());
        let text = drawn(&mut screen, &first).join("\n");
        let sentence = "Another engine is active. Press End to switch to it.";
        assert!(text.contains(sentence), "{text}");
        // On the map, the second key also selects the other model.
        for key in [Key::End, Key::Character('m')] {
            screen.press(key, &first);
        }
        assert!(screen.turns_to_next());
        assert_eq!(drawn(&mut screen, &next), expected, "{page:?}");
    }
}

/// A server unloads its model and loads it again. After that, the tensor locations are unknown
/// until a new pass shows them. An earlier pass still has the old locations.
#[test]
fn tensor_locations_are_unknown_after_a_reload() {
    let (mut session, mut screen) = (empty(), live());
    let mut now = None;
    let mut seen = BTreeSet::new();
    for told in observations(&recording("sleep")) {
        match told {
            Observation::ModelFound { .. } | Observation::ModelLoading { .. } => {
                now = Some(("?", "unknown until the first pass"));
            }
            Observation::ModelGone { .. } => {
                now = Some(("unloaded", "not loaded"));
            }
            Observation::List(_) | Observation::PassBegan(_) => {
                now = Some(("repacked", "repacked"));
            }
            _ => {}
        }
        session.observe(told).unwrap();
        let Some((in_list, in_words)) = now else {
            continue;
        };
        seen.insert(in_list);
        screen.press(Key::Enter, &session);
        let layer = drawn(&mut screen, &session);
        let tensor = layer.iter().find(|row| row.starts_with(">attn_output "));
        assert!(tensor.unwrap().ends_with(in_list), "{layer:#?}");
        screen.press(Key::Enter, &session);
        let tensor = drawn(&mut screen, &session);
        let row = tensor.iter().find(|row| row.starts_with(" read from "));
        assert!(row.unwrap().ends_with(in_words), "{tensor:#?}");
        for _ in 0..2 {
            screen.press(Key::Escape, &session);
        }
    }
    assert_eq!(seen.len(), 3);
    screen.stay_at(ModelNo(1), PassNo(2));
    for _ in 0..2 {
        screen.press(Key::Enter, &session);
    }
    let text = drawn(&mut screen, &session).join("\n");
    for words in [
        " NO MODEL",
        " read from   16 KiB repacked",
        " This model has been unloaded.",
    ] {
        assert!(text.contains(words), "{text}");
    }
}

#[test]
fn page_keys_open_and_close_pages() {
    let session = played(&recording("first"));
    let mut screen = live();
    let map = drawn(&mut screen, &session);
    for (key, words) in [
        ('p', "from disk  of used"),
        ('s', "Data sources"),
        ('?', " Columns"),
    ] {
        for back in [Key::Character(key), Key::Escape, Key::Enter] {
            screen.press(Key::Character(key), &session);
            let page = drawn(&mut screen, &session).join("\n");
            assert!(page.contains(words), "{key}: {page}");
            screen.press(back, &session);
            assert_eq!(drawn(&mut screen, &session), map);
        }
    }
    assert_eq!(screen.press(Key::Character('q'), &session), Wish::Quit);
}

/// Presses the keys that open the layer of a tensor, starting from the map.
fn open_layer(screen: &mut Screen, session: &Session, model: ModelNo, name: &str) {
    let model = session.model(model).unwrap();
    let layer = model.tensor(model.find(name).unwrap()).unwrap().layer;
    let mut layers = model.layers().iter();
    let place = layers.position(|other| Some(other.number) == layer);
    // The first press selects the first layer.
    for _ in 0..=place.unwrap_or(model.layers().len()) {
        screen.press(Key::Down, session);
    }
    screen.press(Key::Enter, session);
}

/// Whether the text shows this amount, within the precision of two digits. An unknown amount has to
/// be shown as `?`.
fn matches_amount(text: &str, bytes: Option<u64>) -> bool {
    let Some(bytes) = bytes else {
        return text == "?";
    };
    let (number, unit) = text.split_once(' ').unwrap_or((text, "B"));
    let unit = 1_u64
        << (10
            * ["B", "KiB", "MiB"]
                .iter()
                .position(|name| *name == unit)
                .unwrap());
    let shown = number.parse::<f64>().unwrap() * unit as f64;
    (shown - bytes as f64).abs() <= bytes as f64 / 20.0
}

/// The columns are at the same positions in every picture of this size.
#[test]
fn layer_page_matches_the_expected_answers() {
    let mut compared = 0;
    for made in recordings() {
        let session = played(&made);
        for answer in &made.answers {
            let Part::Tensor(name) = &answer.part else {
                continue;
            };
            if answer.pass == 0 {
                continue;
            }
            let mut screen = live();
            screen.stay_at(ModelNo(answer.model), PassNo(answer.pass));
            open_layer(&mut screen, &session, ModelNo(answer.model), name);
            let rows = rows(&screen.picture(&session, 120, 60));
            let what = format!("{}, pass {}, {name}: {rows:#?}", made.label, answer.pass);
            let short = name.strip_suffix(".weight").unwrap_or(name);
            let short = short.splitn(3, '.').nth(2).unwrap_or(short);
            let row = rows
                .iter()
                .find(|row| row[1..].starts_with(&format!("{short} ")));
            let row = row.unwrap_or_else(|| panic!("no row: {what}"));
            let column = |from, to| -> String {
                let text: String = row.chars().skip(from).take(to - from).collect();
                text.trim().to_owned()
            };

            assert!(
                matches_amount(&column(28, 37), Some(answer.size_bytes)),
                "{what}"
            );
            let sum = |of: fn(&InMemory) -> u64| answer.homes.iter().map(of).sum::<u64>();
            let (in_ram, unknown) = (sum(|at| at.in_ram_bytes), sum(|at| at.unknown_bytes));
            let text = column(37, 47);
            assert_eq!(text.starts_with("≥ "), unknown > 0 && in_ram > 0, "{what}");
            let known = (unknown == 0 || in_ram > 0).then_some(in_ram);
            assert!(
                matches_amount(text.trim_start_matches("≥ "), known),
                "{what}"
            );
            let window = answer.window;
            let passes = match (window.used_in, window.unknown_in) {
                (0, 1..) => "?".to_owned(),
                (used, 0) => format!("{used} of {}", window.passes),
                (used, _) => format!("≥ {used} of {}", window.passes),
            };
            assert_eq!(column(47, 58), passes, "{what}");
            let read = answer.traffic.map(|disk| disk.read_bytes);
            assert!(matches_amount(&column(58, 69), read), "{what}");
            let at =
                |home: &InMemory| home.in_ram_bytes + home.not_in_ram_bytes + home.unknown_bytes;
            let names = ["file", "repacked", "copied", "GPU", "unknown"];
            let mut bytes: Vec<u64> = answer.homes.iter().map(at).collect();
            // Tensors with an unknown location count under the file, but are shown as unknown.
            bytes[0] -= answer.unnamed_bytes;
            bytes[4] += answer.unnamed_bytes;
            for (name, bytes) in names.iter().zip(bytes) {
                assert_eq!(column(70, 120).contains(name), bytes > 0, "{name}: {what}");
            }
            compared += 1;
        }
    }
    assert!(compared > 50, "only {compared} tensors were compared");
}

/// The window view shows how many of the last passes used something. If that's unknown for some of
/// them, the number is a lower bound and has to be marked as one.
#[test]
fn window_map_marks_lower_bounds() {
    let (mut exact, mut bounds) = (0, 0);
    for made in recordings() {
        let session = played(&made);
        for answer in made.answers.iter().filter(|answer| answer.pass > 0) {
            let Part::Tensor(name) = &answer.part else {
                continue;
            };
            let model = session.model(ModelNo(answer.model)).unwrap();
            let tensor = model.tensor(model.find(name).unwrap()).unwrap();
            if !matches!(tensor.reading, Reading::ByRow { .. }) {
                continue;
            }
            let mut screen = live();
            screen.stay_at(ModelNo(answer.model), PassNo(answer.pass));
            screen.press(Key::Character('w'), &session);
            let rows = rows(&screen.picture(&session, 120, 60));
            let window = answer.window;
            let used = match (window.used_in, window.unknown_in) {
                (0, 1..) => "number of passes unknown".to_owned(),
                (used, 0) => format!("used by {used} of {} passes", window.passes),
                (used, _) => format!("used by at least {used} of {} passes", window.passes),
            };
            let what = format!("{}, pass {}, {used}: {rows:#?}", made.label, answer.pass);
            let table = format!("  {used}, ");
            assert!(rows.iter().any(|row| row.contains(&table)), "{what}");

            // In a window of this size, every tensor and every expert has its own cells.
            let mut others = made.answers.iter();
            let one_is_a_bound = others.any(|other| {
                let window = other.window;
                let is_a_bound = window.used_in > 0 && window.unknown_in > 0;
                (other.model, other.pass) == (answer.model, answer.pass) && is_a_bound
            });
            let legend = rows.iter().find(|row| row.starts_with(" passes"));
            let legend = legend.unwrap_or_else(|| panic!("no legend: {what}"));
            assert_eq!(legend.contains(", at least: "), one_is_a_bound, "{what}");
            exact += u32::from(!one_is_a_bound);
            bounds += u32::from(one_is_a_bound);
        }
    }
    assert!(exact > 10 && bounds > 10, "{exact} exact, {bounds} bounds");
}

const ROWS_NOT_TOLD: &str = "individual rows would reveal the text";
const ONLY_THE_SUM: &str = "this may be an embedding table";

/// In a wide window, every page of these small tensors has its own cell, and there's a line between
/// two experts. The bytes in RAM can therefore be added up from the picture.
#[test]
fn tensor_strip_matches_the_expected_answers() {
    let (mut compared, mut partly_in_ram) = (0, 0);
    for made in recordings() {
        let session = played(&made);
        let page = session.start().unwrap().page.bytes();
        for answer in &made.answers {
            let Part::Tensor(name) = &answer.part else {
                continue;
            };
            if answer.pass == 0 {
                continue;
            }
            let mut screen = live();
            screen.stay_at(ModelNo(answer.model), PassNo(answer.pass));
            open_layer(&mut screen, &session, ModelNo(answer.model), name);
            let model = session.model(ModelNo(answer.model)).unwrap();
            let no = model.find(name).unwrap();
            let tensor = model.tensor(no).unwrap();
            let of_layer = model
                .tensors()
                .filter(|(_, other)| other.layer == tensor.layer);
            let before = of_layer.take_while(|(other, _)| *other != no);
            for _ in 0..before.count() {
                screen.press(Key::Down, &session);
            }
            screen.press(Key::Enter, &session);
            let rows = rows(&screen.picture(&session, 400, 80));
            let what = format!("{}, pass {}, {name}: {rows:#?}", made.label, answer.pass);
            assert!(
                rows.iter().any(|row| row.starts_with(&format!(" {name} "))),
                "{what}"
            );
            let unnamed = " read from   unknown, not used since the model was loaded";
            let is_unnamed = rows.iter().any(|row| row == unnamed);
            assert_eq!(is_unnamed, answer.unnamed_bytes > 0, "{what}");
            let strip: Vec<&String> = rows.iter().filter(|row| row.ends_with('|')).collect();
            if matches!(tensor.reading, Reading::ByRow { .. }) {
                assert!(strip.is_empty(), "{what}");
                assert!(rows.iter().any(|row| row.contains(ROWS_NOT_TOLD)), "{what}");
                continue;
            }
            if !rows
                .iter()
                .any(|row| row.contains(" Each cell is one page of "))
            {
                continue;
            }
            // Skip the expert numbers before the first line and the empty text after the last one.
            let experts = strip.iter().flat_map(|row| {
                let experts = row.trim_end_matches('|').split('|');
                experts.skip(1).collect::<Vec<_>>()
            });
            let experts: Vec<&str> = experts.collect();
            let expert_bytes = answer.size_bytes / u64::try_from(experts.len()).unwrap();
            let mut seen = [0; 4];
            let mut start = tensor.range.start;
            for expert in experts {
                let end = start + expert_bytes;
                let pages = start / page..end.div_ceil(page);
                assert_eq!(expert.chars().count(), pages.clone().count(), "{what}");
                for (page_no, sign) in pages.zip(expert.chars()) {
                    let bytes = end.min((page_no + 1) * page) - start.max(page_no * page);
                    let place = ['·', ' ', '-', '_'].iter().position(|known| *known == sign);
                    seen[place.unwrap()] += bytes;
                }
                start = end;
            }
            let sum = |of: fn(&InMemory) -> u64| answer.homes.iter().map(of).sum::<u64>();
            let [in_ram, not_in_ram, partly, unknown] = seen;
            assert!(in_ram <= sum(|at| at.in_ram_bytes), "{what}");
            assert!(not_in_ram <= sum(|at| at.not_in_ram_bytes), "{what}");
            // If the strip shows less than the total above it, the page has to explain why.
            let says = |words: &str| rows.iter().any(|row| row.contains(words));
            let table = matches!(tensor.reading, Reading::ByRowAndWhole { .. });
            let hidden = unknown > 0 && sum(|at| at.unknown_bytes) == 0;
            assert_eq!(says(ROWS_NOT_TOLD), hidden && table, "{what}");
            assert_eq!(says(ONLY_THE_SUM), hidden && !table, "{what}");
            // A tensor in two locations counts in both, but the strip shows it once.
            let at_homes = sum(|at| at.in_ram_bytes + at.not_in_ram_bytes + at.unknown_bytes);
            if partly == 0 && unknown == 0 && at_homes == answer.size_bytes {
                assert_eq!(in_ram, sum(|at| at.in_ram_bytes), "{what}");
                assert_eq!(not_in_ram, sum(|at| at.not_in_ram_bytes), "{what}");
                partly_in_ram += u32::from(in_ram > 0 && not_in_ram > 0);
            }
            compared += 1;
        }
    }
    let enough = compared > 50 && partly_in_ram > 5;
    assert!(
        enough,
        "{compared} compared, {partly_in_ram} of them partly in RAM"
    );
}

/// Tensors that the engine never loads count under the file, but must not be shown as mapped.
#[test]
fn sources_page_shows_tensor_locations() {
    let (mut all_used, mut partly_used, mut without_graph) = (0, 0, 0);
    for made in recordings() {
        let session = played(&made);
        let now = made.now.iter().filter(|_| made.models.len() == 1);
        let passes = made.answers.iter().filter(|answer| answer.pass > 0);
        let now = now.map(|answer| (answer, None));
        let passes = passes.map(|answer| (answer, Some(PassNo(answer.pass))));
        for (answer, pass) in passes.chain(now) {
            if answer.part != Part::Everything {
                continue;
            }
            let mut screen = live();
            if let Some(pass) = pass {
                screen.stay_at(ModelNo(answer.model), pass);
            }
            screen.press(Key::Character('s'), &session);
            let rows = rows(&screen.picture(&session, 100, 40));
            let what = format!("{}, {pass:?}: {rows:#?}", made.label);
            let text = rows.iter().map(|row| row.trim()).collect::<Vec<_>>();
            let text = text.join(" ");
            let has = |source: &str| {
                let line = format!(" {source:<14} yes");
                rows.iter().any(|row| row.starts_with(&line))
            };

            let bytes =
                |home: &InMemory| home.in_ram_bytes + home.not_in_ram_bytes + home.unknown_bytes;
            let [file, copies @ ..] = answer.homes.each_ref().map(bytes);
            let locations = [
                ("mapped from the file", file - answer.unnamed_bytes),
                ("repacked", copies[0]),
                ("copied to RAM", copies[1]),
                ("on the GPU", copies[2]),
                ("at an unknown location", copies[3]),
            ];
            for (words, bytes) in locations {
                let expected = has("in RAM") && bytes > 0;
                assert_eq!(text.contains(words), expected, "{words}: {what}");
            }
            // Tensors that no compute graph has used since the model was loaded.
            let unused = answer.unnamed_bytes + answer.only_placed_bytes;
            let has_graph = unused < answer.size_bytes;
            let is_known = has("in RAM") && locations.iter().any(|(_, bytes)| *bytes > 0);
            let expected = is_known && has_graph && unused > 0;
            assert_eq!(text.contains("No pass has used "), expected, "{what}");
            let expected = is_known && !has_graph && answer.unnamed_bytes > 0;
            assert_eq!(text.contains("The location of "), expected, "{what}");
            let is_searched = answer.pass == 0 && answer.only_placed_bytes > 0;
            assert_eq!(text.contains("Found by searching"), is_searched, "{what}");
            all_used += u32::from(is_known && unused == 0);
            partly_used += u32::from(is_known && has_graph && unused > 0);
            without_graph += u32::from(is_known && !has_graph);
        }
    }
    let counts = [all_used, partly_used, without_graph];
    assert!(
        all_used > 5 && partly_used > 5 && without_graph > 0,
        "{counts:?}"
    );
}

#[test]
fn locations_are_unknown_before_the_first_pass() {
    let session = played(&recording("waiting"));
    let mut screen = live();
    let [down, enter] = [Key::Down, Key::Enter];
    let page = |screen: &mut Screen, keys: &[Key]| {
        for key in keys {
            screen.press(*key, &session);
        }
        drawn(screen, &session)
    };
    let layer = page(&mut screen, &[down, enter]);
    let of_it = layer.iter().filter(|row| row.contains(" F32 "));
    let columns: Vec<char> = of_it.filter_map(|row| row.chars().nth(71)).collect();
    assert!(!columns.is_empty(), "{layer:#?}");
    assert!(columns.iter().all(|sign| *sign == '?'), "{layer:#?}");
    let tensor = page(&mut screen, &[enter]);
    let has = |line: &str| tensor.iter().any(|row| row == line);
    assert!(
        has(" read from   unknown until the first pass"),
        "{tensor:#?}"
    );
    assert!(has(" used        no passes yet"), "{tensor:#?}");
}

#[test]
fn locations_found_by_a_memory_search_are_shown() {
    let session = played(&recording("idle"));
    let mut screen = live();
    screen.press(Key::Down, &session);
    screen.press(Key::Enter, &session);
    let layer = drawn(&mut screen, &session);
    let locations = layer.iter().filter(|row| row.contains(" F32 "));
    let locations: Vec<&str> = locations
        .filter_map(|row| row.split_whitespace().last())
        .collect();
    assert_eq!(locations, ["?", "repacked", "file"], "{layer:#?}");
}

/// Pages such as the help open on top of the current page.
#[test]
fn escape_returns_to_the_previous_page() {
    let session = played(&recording("first"));
    let mut screen = live();
    let map = drawn(&mut screen, &session);
    screen.press(Key::Enter, &session);
    let layer = drawn(&mut screen, &session);
    assert!(
        layer.iter().any(|row| row.starts_with(" layer 0 ")),
        "{layer:#?}"
    );
    for key in [
        Key::Character('?'),
        Key::Character('s'),
        Key::Character('p'),
    ] {
        for back in [key, Key::Escape, Key::Enter] {
            screen.press(key, &session);
            assert_ne!(drawn(&mut screen, &session), layer);
            screen.press(back, &session);
            assert_eq!(drawn(&mut screen, &session), layer);
        }
    }
    screen.press(Key::Escape, &session);
    let chosen = drawn(&mut screen, &session);
    assert!(
        chosen.iter().any(|row| row.starts_with(">  0 ")),
        "{chosen:#?}"
    );
    screen.press(Key::Escape, &session);
    assert_eq!(drawn(&mut screen, &session), map);
}

/// The latest pass is at the top of the list, so the down key goes back in time.
#[test]
fn pass_selected_in_the_list_is_shown_on_the_map() {
    let made = recording("first");
    let session = played(&made);
    let latest = made.passes.last().unwrap().pass;
    let mut screen = live();
    screen.press(Key::Character('p'), &session);
    screen.press(Key::Down, &session);
    let rows = drawn(&mut screen, &session);
    let chosen = rows.iter().find(|row| row.starts_with('>')).unwrap();
    assert_eq!(
        chosen.split_whitespace().nth(1),
        Some(&*(latest - 1).to_string())
    );
    screen.press(Key::Enter, &session);
    assert_eq!(state(&mut screen, &session).1, latest - 1);
}

/// File names and error messages can contain escape sequences.
#[test]
fn notes_are_escaped_and_stay_on_the_screen() {
    let session = played(&recording("first"));
    let mut screen = live();
    let notes = screen.notes();
    let elsewhere = notes.clone();
    std::thread::spawn(move || elsewhere.say("The recording ended: no\x1b[2Jspace."))
        .join()
        .unwrap();
    let text = drawn(&mut screen, &session).join("\n");
    assert!(
        text.contains("The recording ended: no\\u{1b}[2Jspace."),
        "{text}"
    );
    let (before, _) = state(&mut screen, &session);
    assert_ne!(before, "DETACHED");

    notes.say_last("Following ended: the engine is stuck.");
    let rows = rows(&screen.picture(&session, 80, 40));
    let place = |start: &str| rows.iter().position(|row| row.contains(start)).unwrap();
    // The latest message comes first.
    assert!(place("Following ended") < place("The recording ended"));
}

#[test]
fn empty_session_can_be_drawn() {
    let session = empty();
    let mut screen = live();
    for key in [
        Key::Left,
        Key::Right,
        Key::Down,
        Key::Character(' '),
        Key::Character('m'),
    ] {
        screen.press(key, &session);
        let rows = drawn(&mut screen, &session);
        assert!(rows[0].ends_with("NO MODEL"), "{}", rows[0]);
    }
}
