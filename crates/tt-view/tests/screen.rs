//! Tests of the screen with sessions from synthetic recordings: what the keys do, and whether the
//! pictures match the known answers.

// The clippy option that allows unwrap in tests only covers functions marked `#[test]`, not the
// helpers in this file.
#![allow(clippy::unwrap_used)]

use std::collections::BTreeSet;

use ratatui::buffer::Buffer;
use ratatui::style::Modifier;
use tt_fixtures::{
    ExpectedPass, ExpectedStats, ExpectedUsage, Part, RamBytes, SyntheticRecording,
    UnattributedTraffic, recordings,
};
use tt_model::ReadPattern;
use tt_session::recording::{Reader, from_line};
use tt_session::{ModelId, Observation, PassNumber, Session, Source, SourceState};
use tt_view::{Action, ColorSupport, Key, Origin, Screen};

fn observations(recording: &SyntheticRecording) -> Vec<Observation> {
    let reader = Reader::new(recording.text.as_bytes()).unwrap();
    reader.map(Result::unwrap).collect()
}

fn empty_session() -> Session {
    Session::new(64 << 20)
}

fn played_session(recording: &SyntheticRecording) -> Session {
    let mut session = empty_session();
    for observation in observations(recording) {
        session.observe(observation).unwrap();
    }
    session
}

fn recording(label: &str) -> SyntheticRecording {
    let found = recordings()
        .into_iter()
        .find(|recording| recording.label == label);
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

fn live_screen() -> Screen {
    Screen::new(ColorSupport::Full, Origin::Live)
}

fn drawn(screen: &mut Screen, session: &Session) -> Vec<String> {
    rows(&screen.draw_frame(session, 80, 24))
}

/// Maximum number of pictures to draw per recording. Short ones are drawn after every observation.
const MAX_PICTURES: usize = 200;

#[test]
fn every_state_of_a_recording_can_be_drawn() {
    for recording in recordings() {
        let mut session = empty_session();
        let letters = ['w', 'h', 'p', 's'].map(|letter| vec![Key::Character(letter)]);
        let into_a_layer = vec![Key::Down, Key::Down, Key::Enter, Key::Down];
        let into_a_tensor = [Key::Enter, Key::Down, Key::Down, Key::Down, Key::Enter];
        let mut keys = vec![vec![], into_a_layer, into_a_tensor.to_vec()];
        keys.extend(letters);
        let screens = keys.iter().map(|keys| {
            let mut screen = live_screen();
            for key in keys {
                screen.handle_key(*key, &session);
            }
            screen
        });
        let mut screens: Vec<Screen> = screens.collect();
        let observations = observations(&recording);
        let every = observations.len().div_ceil(MAX_PICTURES);
        for (index, observation) in observations.into_iter().enumerate() {
            session.observe(observation).unwrap();
            if index % every != 0 {
                continue;
            }
            // Use the screens in turn, so that each of them draws parts of every recording.
            let next = index / every % screens.len();
            let screen = &mut screens[next];
            let rows = drawn(screen, &session);
            let context = format!("{}, observation {index}", recording.label);
            assert!(rows[0].starts_with(" tensortop"), "{context}: {}", rows[0]);
            assert!(rows[23].ends_with("q quit"), "{context}: {}", rows[23]);
            // This character marks overlapping text.
            assert!(!rows.join("").contains('#'), "{context}: {rows:#?}");
        }
    }
}

/// A screen caches what old passes read from disk. That must not make a difference, neither in the
/// lines above the map nor in the list of passes.
#[test]
fn long_running_screen_matches_a_new_one() {
    for recording in recordings() {
        let (mut session, mut old) = (empty_session(), live_screen());
        let observations = observations(&recording);
        let every = observations.len().div_ceil(MAX_PICTURES);
        for (index, observation) in observations.into_iter().enumerate() {
            session.observe(observation).unwrap();
            if index % every != 0 {
                continue;
            }
            let mut new = live_screen();
            let both = [&mut old, &mut new].map(|screen| {
                let head = drawn(screen, &session)[..4].to_vec();
                screen.handle_key(Key::Character('p'), &session);
                let passes = drawn(screen, &session);
                screen.handle_key(Key::Escape, &session);
                (head, passes)
            });
            assert_eq!(both[0], both[1], "{}, observation {index}", recording.label);
        }
    }
}

/// Formats an amount in the unit of the total. Only supports the sizes that occur in the
/// recordings.
fn amount(bytes: u64, total: u64) -> String {
    assert!((1 << 10..1 << 20).contains(&bytes), "{bytes}");
    let tenths = (bytes * 10 + 512) / 1024;
    match (total, tenths) {
        (0x10_0000.., _) => format!("0.{:02} MiB", (bytes * 100 + (1 << 19)) >> 20),
        (_, ..100) => format!("{}.{} KiB", tenths / 10, tenths % 10),
        _ => format!("{} KiB", (bytes + 512) / 1024),
    }
}

/// Returns the pass that an answer is about.
fn pass_of<'a>(recording: &'a SyntheticRecording, expected: &ExpectedStats) -> &'a ExpectedPass {
    let mut passes = recording.passes.iter();
    let pass = passes.find(|pass| (pass.model, pass.pass) == (expected.model, expected.pass));
    pass.unwrap()
}

/// Returns how many bytes this pass read from disk: from the model, and from anywhere else.
fn disk_reads(pass: &ExpectedPass, about_all: &ExpectedStats) -> Option<(u64, u64)> {
    let UnattributedTraffic {
        reread_bytes,
        other_bytes,
        ..
    } = pass.unattributed_reads?;
    Some((about_all.traffic?.read_bytes + reread_bytes, other_bytes))
}

fn percent(part: u64, total: u64) -> String {
    match (part * 1000 + total / 2) / total {
        tenths @ 1..10 => format!("0.{tenths} %"),
        _ => format!("{} %", (part * 100 + total / 2) / total),
    }
}

#[test]
fn head_matches_the_expected_answers() {
    let (mut compared, mut others) = (0, 0);
    for recording in recordings() {
        let session = played_session(&recording);
        let whole = recording
            .answers
            .iter()
            .filter(|expected| expected.part == Part::WholeModel);
        for expected in whole {
            let mut screen = live_screen();
            screen.select_pass(ModelId(expected.model), PassNumber(expected.pass));
            let rows = drawn(&mut screen, &session);
            let context = format!("{}, pass {}: {rows:#?}", recording.label, expected.pass);
            assert!(
                rows[1].starts_with(&format!(" pass {} ", expected.pass)),
                "{context}"
            );
            let least = match expected.usage {
                ExpectedUsage::Yes { at_least: true, .. } => "≥ ",
                _ => "",
            };
            // If there's little room, only one of the two numbers is shown.
            let [first, second] = match expected.usage {
                ExpectedUsage::No => ["used 0".to_owned(), "used 0".to_owned()],
                ExpectedUsage::Yes { bytes, .. } => [
                    amount(bytes, expected.size_bytes),
                    percent(bytes, expected.size_bytes),
                ]
                .map(|amount| format!("used {least}{amount}")),
                ExpectedUsage::Unknown(_) => {
                    ["used: unknown".to_owned(), "used: unknown".to_owned()]
                }
            };
            let row = rows[1].replace("at least", "≥");
            assert!(
                row.contains(&first) || row.contains(&second),
                "{first} {context}"
            );
            let row = rows[2].strip_prefix(" from disk   ");
            let row = row.unwrap_or_else(|| panic!("{context}"));
            match disk_reads(pass_of(&recording, expected), expected) {
                None => assert!(row.starts_with("unknown"), "{context}"),
                Some((read, other)) => {
                    let words: Vec<&str> = row.split([' ', ',']).take(2).collect();
                    let shown = if read == 0 {
                        words[0].to_owned()
                    } else {
                        words.join(" ")
                    };
                    assert!(matches_amount(&shown, Some(read)), "{context}");
                    let is_named = row.contains(" other data");
                    let counts = other > 0 && other >= read / 10;
                    assert_eq!(is_named, counts, "{context}");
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
    for recording in recordings() {
        let session = played_session(&recording);
        let lost: u64 = recording.lost.iter().map(|(_, lost)| lost).sum();
        for expected in recording
            .answers
            .iter()
            .filter(|expected| expected.pass > 0)
        {
            if expected.part != Part::WholeModel {
                continue;
            }
            let mut screen = live_screen();
            screen.select_pass(ModelId(expected.model), PassNumber(expected.pass));
            let in_doubt = expected.traffic.is_some_and(|read| read.uncertain);
            for page in ["map", "layer", "tensor"] {
                let text = rows(&screen.draw_frame(&session, 120, 60)).join("\n");
                let context = format!(
                    "{}, pass {}, {page}: {text}",
                    recording.label, expected.pass
                );
                let uncertain_reason = " may be for other passes or programs, or ZFS cache hits.";
                assert_eq!(text.contains(uncertain_reason), in_doubt, "{context}");
                let lost_events = " lost. Press s for details.";
                assert_eq!(text.contains(lost_events), lost > 0, "{context}");
                screen.handle_key(Key::Enter, &session);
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
    for recording in recordings() {
        let session = played_session(&recording);
        let answers = recording.answers.iter();
        for stats in answers.filter(|expected| expected.part == Part::WholeModel) {
            let pass = pass_of(&recording, stats);
            let mut screen = live_screen();
            screen.select_pass(ModelId(pass.model), PassNumber(pass.pass));
            screen.handle_key(Key::Character('p'), &session);
            let rows = drawn(&mut screen, &session);
            let context = format!("{}, pass {}: {rows:#?}", recording.label, pass.pass);
            let selected = rows.iter().position(|row| row.starts_with('>'));
            let selected = selected.unwrap_or_else(|| panic!("{context}"));
            let cells = |row: &str, from: usize, to: usize| -> String {
                let text: String = row.chars().skip(from).take(to - from).collect();
                text.trim().to_owned()
            };
            let column = |from, to| cells(&rows[selected], from, to);

            // The latest pass is at the top, so what was read after a pass is in the row above it.
            let traffic = pass.traffic_after_pass.unwrap_or_default();
            let reread_pages = pass
                .unattributed_reads_after_pass
                .map_or(0, |traffic| traffic.reread_bytes);
            let read = traffic.read_bytes + reread_pages;
            let above = &rows[selected - 1];
            assert_eq!(above.contains("between passes"), read > 0, "{context}");
            if read > 0 {
                let shown = cells(above, 60, 70);
                assert_eq!(shown.starts_with("≤ "), traffic.uncertain, "{context}");
                let shown = shown.trim_start_matches("≤ ");
                assert!(matches_amount(shown, Some(read)), "{context}");
                between += u32::from(reread_pages > 0);
            }

            let total = stats.size_bytes;
            let (least, used_bytes) = match stats.usage {
                ExpectedUsage::Yes { bytes, at_least } => (if at_least { "≥ " } else { "" }, bytes),
                ExpectedUsage::No | ExpectedUsage::Unknown(_) => ("", 0),
            };
            let used = match stats.usage {
                ExpectedUsage::No => ["0".to_owned(), "0 %".to_owned()],
                ExpectedUsage::Unknown(_) => ["?".to_owned(), String::new()],
                ExpectedUsage::Yes { bytes, .. } => [amount(bytes, total), percent(bytes, total)]
                    .map(|amount| format!("{least}{amount}")),
            };
            assert_eq!([column(38, 50), column(50, 59)], used, "{context}");

            let later = pass.disk_shared_with.iter().max();
            let (disk, share) = (column(60, 70), column(70, 80));
            let shared = !pass.disk_shared_with.is_empty();
            let read = disk_reads(pass, stats);
            match (later.filter(|later| **later > pass.pass), read) {
                (Some(later), _) => {
                    assert_eq!([disk, share], [format!("with {later}"), String::new()])
                }
                (None, None) => assert_eq!([&*disk, &*share], ["?", ""], "{context}"),
                (None, Some((read, _))) => {
                    let traffic = stats.traffic.unwrap();
                    assert_eq!(disk.starts_with("≤ "), traffic.uncertain, "{context}");
                    let disk = disk.trim_start_matches("≤ ");
                    assert!(matches_amount(disk, Some(read)), "{context}");
                    let part = percent(traffic.used_bytes, used_bytes.max(1));
                    let expected = match (traffic.at_least, least.is_empty()) {
                        _ if traffic.is_partial => "so far".to_owned(),
                        _ if used_bytes == 0 || shared => String::new(),
                        // If both are lower bounds, the percentage is unknown.
                        (true, false) => "?".to_owned(),
                        (true, true) if traffic.used_bytes == 0 => "?".to_owned(),
                        (true, true) => format!("≥ {part}"),
                        (false, false) if traffic.used_bytes > 0 => format!("≤ {part}"),
                        (false, _) => part,
                    };
                    so_far += u32::from(traffic.is_partial);
                    bounds += u32::from(expected.starts_with(['≤', '≥']));
                    assert_eq!(share, expected, "{context}");
                }
            }
            // The explanation below the list begins with the same symbol.
            let symbols = rows[3..]
                .iter()
                .filter(|row| !row.contains("other passes or programs"));
            let marked = symbols
                .map(|row| cells(row, 60, 70))
                .any(|disk| disk.starts_with('≤'));
            let explained = rows.iter().any(|row| row.starts_with(" ≤ means that "));
            assert_eq!(explained, marked, "{context}");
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
    for recording in recordings() {
        let session = played_session(&recording);
        let sources = session.sources();
        let is_present = sources.get(&Source::Text) == Some(&SourceState::Working);
        for stats in &recording.answers {
            if stats.part != Part::WholeModel {
                continue;
            }
            let pass = pass_of(&recording, stats);
            let mut screen = live_screen();
            screen.select_pass(ModelId(pass.model), PassNumber(pass.pass));
            let buffer = screen.draw_frame(&session, 80, 40);
            let context = format!(
                "{}, pass {}: {:#?}",
                recording.label,
                pass.pass,
                rows(&buffer)
            );
            let named = rows(&buffer).iter().any(|row| row.starts_with(" text  "));
            assert_eq!(named, is_present, "{context}");
            let cells = buffer.content.iter();
            let words = cells.filter(|cell| cell.modifier.contains(Modifier::UNDERLINED));
            let underlined_text: String = words.map(|cell| cell.symbol()).collect();
            let shown = |character| match character {
                '\n' => Some('¶'),
                '\t' => Some(' '),
                _ if character.is_control() => None,
                _ if character.is_whitespace() => Some(' '),
                _ => Some(character),
            };
            let expected = match &pass.text {
                _ if !is_present => String::new(),
                Some(text) => text.chars().filter_map(shown).collect(),
                None => "[?]".to_owned(),
            };
            // The second cell of a wide character contains a space.
            assert_eq!(
                underlined_text.replace(' ', ""),
                expected.replace(' ', ""),
                "{context}"
            );
            compared += u32::from(is_present && pass.text.is_some());
        }
    }
    assert!(compared > 3, "only {compared} passes were compared");
}

/// Read-ahead brings in pages of the file that belong to a copied tensor and to the next one, which
/// is on the GPU. The engine reads neither of them from the file, so they must not be shown as read
/// from disk.
#[test]
fn tensors_outside_the_file_are_not_shown_as_read_from_disk() {
    let recording = recording("locations");
    let copied = Part::Tensor("blk.1.attn_output.weight".to_owned());
    let mut answers = recording
        .answers
        .iter()
        .filter(|expected| expected.part == copied);
    let answer = answers.find(|expected| expected.traffic.is_some_and(|disk| disk.read_bytes > 0));
    let expected = answer.unwrap();
    assert_eq!(expected.traffic.map(|disk| disk.used_bytes), Some(0));
    assert!(matches!(expected.usage, ExpectedUsage::Yes { .. }));

    let mut screen = live_screen();
    screen.select_pass(ModelId(expected.model), PassNumber(expected.pass));
    let rows = drawn(&mut screen, &played_session(&recording));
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
        let mut recording = recording(label);
        let key = format!("\"{name}\":");
        let mut parts = recording.text.split(&key);
        let mut text = parts.next().unwrap().to_owned();
        for part in parts {
            let rest = part.trim_start_matches(|digit: char| digit.is_ascii_digit());
            text += &format!("{key}{}{rest}", u64::MAX);
        }
        assert_ne!(text, recording.text);
        recording.text = text;
        let session = played_session(&recording);
        for pass in &recording.passes {
            for key in [Key::Escape, Key::Character('p'), Key::Character('s')] {
                let mut screen = live_screen();
                screen.select_pass(ModelId(pass.model), PassNumber(pass.pass));
                screen.handle_key(key, &session);
                drawn(&mut screen, &session);
            }
        }
    }
}

/// Returns the label at the right end of the title, and the number of the shown pass.
fn title_state(screen: &mut Screen, session: &Session) -> (String, u64) {
    let rows = drawn(screen, session);
    let (_, word) = rows[0].rsplit_once("  ").unwrap();
    let pass = rows[1].split_whitespace().nth(1).unwrap();
    (word.trim().to_owned(), pass.parse().unwrap())
}

#[test]
fn pause_and_arrow_keys_select_a_pass() {
    let recording = recording("first");
    let session = played_session(&recording);
    let latest = recording.passes.last().unwrap().pass;
    let mut screen = live_screen();
    let following = ("SYNTHETIC LIVE".to_owned(), latest);
    let paused = |pass| ("SYNTHETIC PAUSED".to_owned(), pass);
    assert_eq!(title_state(&mut screen, &session), following);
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
        assert_eq!(screen.handle_key(key, &session), Action::Continue);
        assert_eq!(title_state(&mut screen, &session), expected, "{key:?}");
    }
    for _ in 0..latest + 3 {
        screen.handle_key(Key::Left, &session);
    }
    assert_eq!(title_state(&mut screen, &session).1, 1);
}

/// A model with a single tensor.
fn small_model(number: u32, at: u64) -> Observation {
    let line = format!(
        r#"{{"model":{number},"at":{at},"name":"","architecture":"llama","experts_used":[],"value_experts_used":[],"files":[["m",4096]],"tensors":[["output.weight",0,[1024],0,0,4096]]}}"#
    );
    from_line(&line).unwrap().unwrap()
}

/// Each model numbers its own passes, so the number alone would refer to a different pass once the
/// engine has another model.
#[test]
fn paused_screen_keeps_an_unloaded_model_until_it_is_dropped() {
    let (mut session, mut screen) = (empty_session(), live_screen());
    let mut paused = Vec::new();
    let mut observations = observations(&recording("models"));
    observations.retain(|observation| !matches!(observation, Observation::TargetExited { .. }));
    for observation in observations {
        if matches!(observation, Observation::ModelUnloaded { model, .. } if model == ModelId(1)) {
            screen.handle_key(Key::Character(' '), &session);
            paused = drawn(&mut screen, &session);
        }
        session.observe(observation).unwrap();
    }
    assert!(paused[1].starts_with(" pass 2 "), "{paused:#?}");
    let map = paused.iter().position(String::is_empty).unwrap();
    let rows = drawn(&mut screen, &session);
    assert_eq!(rows[1..map], paused[1..map]);
    let message = "This model has been unloaded.";
    assert!(rows.join("\n").contains(message), "{rows:#?}");
    assert!(rows[23].contains(" m next model "), "{rows:#?}");
    assert!(!paused.join("\n").contains(message), "{paused:#?}");

    let latest = ("SYNTHETIC LIVE, DATA LOST".to_owned(), 5);
    let mut other = live_screen();
    other.select_pass(ModelId(1), PassNumber(2));
    for (screen, key) in [(&mut screen, Key::End), (&mut other, Key::Character('m'))] {
        screen.handle_key(key, &session);
        assert_eq!(title_state(screen, &session), latest, "{key:?}");
    }

    // The session keeps the last 16 unloaded models. The first one is dropped once 16 others have
    // been unloaded after it.
    screen.select_pass(ModelId(1), PassNumber(2));
    for number in 10..10 + 16 {
        assert_eq!(title_state(&mut screen, &session).1, 2, "{number}");
        let at = session.engine().now.0;
        session.observe(small_model(number, at)).unwrap();
        let unload = format!(r#"{{"model_gone":{number},"at":{at}}}"#);
        session
            .observe(from_line(&unload).unwrap().unwrap())
            .unwrap();
    }
    assert_eq!(title_state(&mut screen, &session), latest);
}

/// Each engine has its own session, in which the same numbers refer to other models and passes.
#[test]
fn screen_switches_to_the_next_engine_unless_paused() {
    let (mut first, mut next) = (
        played_session(&recording("passes")),
        played_session(&recording("reasons")),
    );
    // Both get a second model without any passes.
    for session in [&mut first, &mut next] {
        let at = session.engine().now.0;
        session.observe(small_model(9, at)).unwrap();
    }
    for page in [&[][..], &[Key::Character('p')], &[Key::Enter]] {
        let open = |screen: &mut Screen, session| {
            for key in page {
                screen.handle_key(*key, session);
            }
        };
        let mut fresh = live_screen();
        open(&mut fresh, &next);
        let expected = drawn(&mut fresh, &next);

        let mut screen = live_screen();
        for key in [Key::Down, Key::Down] {
            screen.handle_key(key, &first);
        }
        open(&mut screen, &first);
        drawn(&mut screen, &first);
        // The user selects a pass, and later returns to the latest one.
        screen.handle_key(Key::Left, &first);
        assert!(!screen.switch_to_next_engine());
        let text = drawn(&mut screen, &first).join("\n");
        let message = "Another engine is active. Press End to switch to it.";
        assert!(text.contains(message), "{text}");
        // On the map, the second key also selects the other model.
        for key in [Key::End, Key::Character('m')] {
            screen.handle_key(key, &first);
        }
        assert!(screen.switch_to_next_engine());
        assert_eq!(drawn(&mut screen, &next), expected, "{page:?}");
    }
}

/// A server unloads its model and loads it again. After that, the tensor locations are unknown
/// until a new pass shows them. An earlier pass still has the old locations.
#[test]
fn tensor_locations_are_unknown_after_a_reload() {
    let (mut session, mut screen) = (empty_session(), live_screen());
    let mut now = None;
    let mut seen = BTreeSet::new();
    for observation in observations(&recording("sleep")) {
        match observation {
            Observation::ModelFound { .. } | Observation::ModelLoading { .. } => {
                now = Some(("?", "unknown until the first pass"));
            }
            Observation::ModelUnloaded { .. } => {
                now = Some(("unloaded", "not loaded"));
            }
            Observation::Graph(_) | Observation::PassBegan(_) => {
                now = Some(("repacked", "repacked"));
            }
            _ => {}
        }
        session.observe(observation).unwrap();
        let Some((in_list, in_words)) = now else {
            continue;
        };
        seen.insert(in_list);
        screen.handle_key(Key::Enter, &session);
        let layer = drawn(&mut screen, &session);
        let tensor = layer.iter().find(|row| row.starts_with(">attn_output "));
        assert!(tensor.unwrap().ends_with(in_list), "{layer:#?}");
        screen.handle_key(Key::Enter, &session);
        let tensor = drawn(&mut screen, &session);
        let row = tensor.iter().find(|row| row.starts_with(" read from "));
        assert!(row.unwrap().ends_with(in_words), "{tensor:#?}");
        for _ in 0..2 {
            screen.handle_key(Key::Escape, &session);
        }
    }
    assert_eq!(seen.len(), 3);
    screen.select_pass(ModelId(1), PassNumber(2));
    for _ in 0..2 {
        screen.handle_key(Key::Enter, &session);
    }
    let text = drawn(&mut screen, &session).join("\n");
    for expected in [
        " NO MODEL",
        " read from   16 KiB repacked",
        " This model has been unloaded.",
    ] {
        assert!(text.contains(expected), "{text}");
    }
}

#[test]
fn page_keys_open_and_close_pages() {
    let session = played_session(&recording("first"));
    let mut screen = live_screen();
    let map = drawn(&mut screen, &session);
    for (key, text) in [
        ('p', "from disk  of used"),
        ('s', "Data sources"),
        ('?', " Columns"),
    ] {
        for back in [Key::Character(key), Key::Escape, Key::Enter] {
            screen.handle_key(Key::Character(key), &session);
            let page = drawn(&mut screen, &session).join("\n");
            assert!(page.contains(text), "{key}: {page}");
            screen.handle_key(back, &session);
            assert_eq!(drawn(&mut screen, &session), map);
        }
    }
    assert_eq!(
        screen.handle_key(Key::Character('q'), &session),
        Action::Quit
    );
}

/// Presses the keys that open the layer of a tensor, starting from the map.
fn open_layer(screen: &mut Screen, session: &Session, model: ModelId, name: &str) {
    let model = session.model(model).unwrap();
    let layer = model.tensor(model.find(name).unwrap()).unwrap().layer;
    let mut layers = model.layers().iter();
    let index = layers.position(|other| Some(other.number) == layer);
    // The first press selects the first layer.
    for _ in 0..=index.unwrap_or(model.layers().len()) {
        screen.handle_key(Key::Down, session);
    }
    screen.handle_key(Key::Enter, session);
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
    for recording in recordings() {
        let session = played_session(&recording);
        for expected in &recording.answers {
            let Part::Tensor(name) = &expected.part else {
                continue;
            };
            if expected.pass == 0 {
                continue;
            }
            let mut screen = live_screen();
            screen.select_pass(ModelId(expected.model), PassNumber(expected.pass));
            open_layer(&mut screen, &session, ModelId(expected.model), name);
            let rows = rows(&screen.draw_frame(&session, 120, 60));
            let context = format!(
                "{}, pass {}, {name}: {rows:#?}",
                recording.label, expected.pass
            );
            let short = name.strip_suffix(".weight").unwrap_or(name);
            let short = short.splitn(3, '.').nth(2).unwrap_or(short);
            let row = rows
                .iter()
                .find(|row| row[1..].starts_with(&format!("{short} ")));
            let row = row.unwrap_or_else(|| panic!("no row: {context}"));
            let column = |from, to| -> String {
                let text: String = row.chars().skip(from).take(to - from).collect();
                text.trim().to_owned()
            };

            assert!(
                matches_amount(&column(28, 37), Some(expected.size_bytes)),
                "{context}"
            );
            let sum =
                |field: fn(&RamBytes) -> u64| expected.locations.iter().map(field).sum::<u64>();
            let (in_ram, unknown) = (sum(|at| at.in_ram_bytes), sum(|at| at.unknown_bytes));
            let text = column(37, 47);
            assert_eq!(
                text.starts_with("≥ "),
                unknown > 0 && in_ram > 0,
                "{context}"
            );
            let known = (unknown == 0 || in_ram > 0).then_some(in_ram);
            assert!(
                matches_amount(text.trim_start_matches("≥ "), known),
                "{context}"
            );
            let window = expected.window;
            let passes = match (window.used_in, window.unknown_in) {
                (0, 1..) => "?".to_owned(),
                (used, 0) => format!("{used} of {}", window.passes),
                (used, _) => format!("≥ {used} of {}", window.passes),
            };
            assert_eq!(column(47, 58), passes, "{context}");
            let read = expected.traffic.map(|disk| disk.read_bytes);
            assert!(matches_amount(&column(58, 69), read), "{context}");
            let at = |bytes: &RamBytes| {
                bytes.in_ram_bytes + bytes.not_in_ram_bytes + bytes.unknown_bytes
            };
            let names = ["file", "repacked", "copied", "GPU", "unknown"];
            let mut bytes: Vec<u64> = expected.locations.iter().map(at).collect();
            // Tensors with an unknown location count under the file, but are shown as unknown.
            bytes[0] -= expected.assumed_file_bytes;
            bytes[4] += expected.assumed_file_bytes;
            for (name, bytes) in names.iter().zip(bytes) {
                assert_eq!(
                    column(70, 120).contains(name),
                    bytes > 0,
                    "{name}: {context}"
                );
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
    for recording in recordings() {
        let session = played_session(&recording);
        for expected in recording
            .answers
            .iter()
            .filter(|expected| expected.pass > 0)
        {
            let Part::Tensor(name) = &expected.part else {
                continue;
            };
            let model = session.model(ModelId(expected.model)).unwrap();
            let tensor = model.tensor(model.find(name).unwrap()).unwrap();
            if !matches!(tensor.read_pattern, ReadPattern::ByRow { .. }) {
                continue;
            }
            let mut screen = live_screen();
            screen.select_pass(ModelId(expected.model), PassNumber(expected.pass));
            screen.handle_key(Key::Character('w'), &session);
            let rows = rows(&screen.draw_frame(&session, 120, 60));
            let window = expected.window;
            let used = match (window.used_in, window.unknown_in) {
                (0, 1..) => "number of passes unknown".to_owned(),
                (used, 0) => format!("used by {used} of {} passes", window.passes),
                (used, _) => format!("used by at least {used} of {} passes", window.passes),
            };
            let context = format!(
                "{}, pass {}, {used}: {rows:#?}",
                recording.label, expected.pass
            );
            let table = format!("  {used}, ");
            assert!(rows.iter().any(|row| row.contains(&table)), "{context}");

            // In a window of this size, every tensor and every expert has its own cells.
            let mut others = recording.answers.iter();
            let one_is_a_bound = others.any(|other| {
                let window = other.window;
                let is_a_bound = window.used_in > 0 && window.unknown_in > 0;
                (other.model, other.pass) == (expected.model, expected.pass) && is_a_bound
            });
            let legend = rows.iter().find(|row| row.starts_with(" passes"));
            let legend = legend.unwrap_or_else(|| panic!("no legend: {context}"));
            assert_eq!(legend.contains(", at least: "), one_is_a_bound, "{context}");
            exact += u32::from(!one_is_a_bound);
            bounds += u32::from(one_is_a_bound);
        }
    }
    assert!(exact > 10 && bounds > 10, "{exact} exact, {bounds} bounds");
}

const ROWS_NOT_RECORDED: &str = "individual rows would reveal the text";
const ONLY_TOTAL_RECORDED: &str = "this may be an embedding table";

/// In a wide window, every page of these small tensors has its own cell, and there's a line between
/// two experts. The bytes in RAM can therefore be added up from the picture.
#[test]
fn tensor_strip_matches_the_expected_answers() {
    let (mut compared, mut partly_in_ram) = (0, 0);
    for recording in recordings() {
        let session = played_session(&recording);
        let page = session.start().unwrap().page.bytes();
        for expected in &recording.answers {
            let Part::Tensor(name) = &expected.part else {
                continue;
            };
            if expected.pass == 0 {
                continue;
            }
            let mut screen = live_screen();
            screen.select_pass(ModelId(expected.model), PassNumber(expected.pass));
            open_layer(&mut screen, &session, ModelId(expected.model), name);
            let model = session.model(ModelId(expected.model)).unwrap();
            let id = model.find(name).unwrap();
            let tensor = model.tensor(id).unwrap();
            let layer_tensors = model
                .tensors()
                .filter(|(_, other)| other.layer == tensor.layer);
            let before = layer_tensors.take_while(|(other, _)| *other != id);
            for _ in 0..before.count() {
                screen.handle_key(Key::Down, &session);
            }
            screen.handle_key(Key::Enter, &session);
            let rows = rows(&screen.draw_frame(&session, 400, 80));
            let context = format!(
                "{}, pass {}, {name}: {rows:#?}",
                recording.label, expected.pass
            );
            assert!(
                rows.iter().any(|row| row.starts_with(&format!(" {name} "))),
                "{context}"
            );
            let unnamed = " read from   unknown, not used since the model was loaded";
            let is_unnamed = rows.iter().any(|row| row == unnamed);
            assert_eq!(is_unnamed, expected.assumed_file_bytes > 0, "{context}");
            let strip: Vec<&String> = rows.iter().filter(|row| row.ends_with('|')).collect();
            if matches!(tensor.read_pattern, ReadPattern::ByRow { .. }) {
                assert!(strip.is_empty(), "{context}");
                assert!(
                    rows.iter().any(|row| row.contains(ROWS_NOT_RECORDED)),
                    "{context}"
                );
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
            let expert_bytes = expected.size_bytes / u64::try_from(experts.len()).unwrap();
            let mut seen = [0; 4];
            let mut start = tensor.range.start;
            for expert in experts {
                let end = start + expert_bytes;
                let pages = start / page..end.div_ceil(page);
                assert_eq!(expert.chars().count(), pages.clone().count(), "{context}");
                for (page_no, symbol) in pages.zip(expert.chars()) {
                    let bytes = end.min((page_no + 1) * page) - start.max(page_no * page);
                    let index = ['·', ' ', '-', '_']
                        .iter()
                        .position(|known| *known == symbol);
                    seen[index.unwrap()] += bytes;
                }
                start = end;
            }
            let sum =
                |field: fn(&RamBytes) -> u64| expected.locations.iter().map(field).sum::<u64>();
            let [in_ram, not_in_ram, partly, unknown] = seen;
            assert!(in_ram <= sum(|at| at.in_ram_bytes), "{context}");
            assert!(not_in_ram <= sum(|at| at.not_in_ram_bytes), "{context}");
            // If the strip shows less than the total above it, the page has to explain why.
            let says = |text: &str| rows.iter().any(|row| row.contains(text));
            let table = matches!(tensor.read_pattern, ReadPattern::ByRowAndWhole { .. });
            let is_hidden = unknown > 0 && sum(|at| at.unknown_bytes) == 0;
            assert_eq!(says(ROWS_NOT_RECORDED), is_hidden && table, "{context}");
            assert_eq!(says(ONLY_TOTAL_RECORDED), is_hidden && !table, "{context}");
            // A tensor in two locations counts in both, but the strip shows it once.
            let by_location = sum(|at| at.in_ram_bytes + at.not_in_ram_bytes + at.unknown_bytes);
            if partly == 0 && unknown == 0 && by_location == expected.size_bytes {
                assert_eq!(in_ram, sum(|at| at.in_ram_bytes), "{context}");
                assert_eq!(not_in_ram, sum(|at| at.not_in_ram_bytes), "{context}");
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
    for recording in recordings() {
        let session = played_session(&recording);
        let now = recording
            .answers_at_end
            .iter()
            .filter(|_| recording.models.len() == 1);
        let passes = recording
            .answers
            .iter()
            .filter(|expected| expected.pass > 0);
        let now = now.map(|expected| (expected, None));
        let passes = passes.map(|expected| (expected, Some(PassNumber(expected.pass))));
        for (stats, pass) in passes.chain(now) {
            if stats.part != Part::WholeModel {
                continue;
            }
            let mut screen = live_screen();
            if let Some(pass) = pass {
                screen.select_pass(ModelId(stats.model), pass);
            }
            screen.handle_key(Key::Character('s'), &session);
            let rows = rows(&screen.draw_frame(&session, 100, 40));
            let context = format!("{}, {pass:?}: {rows:#?}", recording.label);
            let text = rows.iter().map(|row| row.trim()).collect::<Vec<_>>();
            let text = text.join(" ");
            let has = |source: &str| {
                let line = format!(" {source:<14} yes");
                rows.iter().any(|row| row.starts_with(&line))
            };

            let bytes = |bytes: &RamBytes| {
                bytes.in_ram_bytes + bytes.not_in_ram_bytes + bytes.unknown_bytes
            };
            let [file, copies @ ..] = stats.locations.each_ref().map(bytes);
            let locations = [
                ("mapped from the file", file - stats.assumed_file_bytes),
                ("repacked", copies[0]),
                ("copied to RAM", copies[1]),
                ("on the GPU", copies[2]),
                ("at an unknown location", copies[3]),
            ];
            for (label, bytes) in locations {
                let expected = has("in RAM") && bytes > 0;
                assert_eq!(text.contains(label), expected, "{label}: {context}");
            }
            // Tensors that no compute graph has used since the model was loaded.
            let unused = stats.assumed_file_bytes + stats.scan_only_bytes;
            let has_graph = unused < stats.size_bytes;
            let is_known = has("in RAM") && locations.iter().any(|(_, bytes)| *bytes > 0);
            let expected = is_known && has_graph && unused > 0;
            assert_eq!(text.contains("No pass has used "), expected, "{context}");
            let expected = is_known && !has_graph && stats.assumed_file_bytes > 0;
            assert_eq!(text.contains("The location of "), expected, "{context}");
            let is_searched = stats.pass == 0 && stats.scan_only_bytes > 0;
            assert_eq!(
                text.contains("Found by searching"),
                is_searched,
                "{context}"
            );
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
    let session = played_session(&recording("waiting"));
    let mut screen = live_screen();
    let [down, enter] = [Key::Down, Key::Enter];
    let page = |screen: &mut Screen, keys: &[Key]| {
        for key in keys {
            screen.handle_key(*key, &session);
        }
        drawn(screen, &session)
    };
    let layer = page(&mut screen, &[down, enter]);
    let f32_rows = layer.iter().filter(|row| row.contains(" F32 "));
    let columns: Vec<char> = f32_rows.filter_map(|row| row.chars().nth(71)).collect();
    assert!(!columns.is_empty(), "{layer:#?}");
    assert!(columns.iter().all(|symbol| *symbol == '?'), "{layer:#?}");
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
    let session = played_session(&recording("idle"));
    let mut screen = live_screen();
    screen.handle_key(Key::Down, &session);
    screen.handle_key(Key::Enter, &session);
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
    let session = played_session(&recording("first"));
    let mut screen = live_screen();
    let map = drawn(&mut screen, &session);
    screen.handle_key(Key::Enter, &session);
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
            screen.handle_key(key, &session);
            assert_ne!(drawn(&mut screen, &session), layer);
            screen.handle_key(back, &session);
            assert_eq!(drawn(&mut screen, &session), layer);
        }
    }
    screen.handle_key(Key::Escape, &session);
    let selected = drawn(&mut screen, &session);
    assert!(
        selected.iter().any(|row| row.starts_with(">  0 ")),
        "{selected:#?}"
    );
    screen.handle_key(Key::Escape, &session);
    assert_eq!(drawn(&mut screen, &session), map);
}

/// The latest pass is at the top of the list, so the down key goes back in time.
#[test]
fn pass_selected_in_the_list_is_shown_on_the_map() {
    let recording = recording("first");
    let session = played_session(&recording);
    let latest = recording.passes.last().unwrap().pass;
    let mut screen = live_screen();
    screen.handle_key(Key::Character('p'), &session);
    screen.handle_key(Key::Down, &session);
    let rows = drawn(&mut screen, &session);
    let selected = rows.iter().find(|row| row.starts_with('>')).unwrap();
    assert_eq!(
        selected.split_whitespace().nth(1),
        Some(&*(latest - 1).to_string())
    );
    screen.handle_key(Key::Enter, &session);
    assert_eq!(title_state(&mut screen, &session).1, latest - 1);
}

/// File names and error messages can contain escape sequences.
#[test]
fn notes_are_escaped_and_stay_on_the_screen() {
    let session = played_session(&recording("first"));
    let mut screen = live_screen();
    let notes = screen.notes();
    let elsewhere = notes.clone();
    std::thread::spawn(move || elsewhere.add("The recording ended: no\x1b[2Jspace."))
        .join()
        .unwrap();
    let text = drawn(&mut screen, &session).join("\n");
    assert!(
        text.contains("The recording ended: no\\u{1b}[2Jspace."),
        "{text}"
    );
    let (before, _) = title_state(&mut screen, &session);
    assert_ne!(before, "DETACHED");

    notes.add_last("Following ended: the engine is stuck.");
    let rows = rows(&screen.draw_frame(&session, 80, 40));
    let column_of = |start: &str| rows.iter().position(|row| row.contains(start)).unwrap();
    // The latest message comes first.
    assert!(column_of("Following ended") < column_of("The recording ended"));
}

#[test]
fn empty_session_can_be_drawn() {
    let session = empty_session();
    let mut screen = live_screen();
    for key in [
        Key::Left,
        Key::Right,
        Key::Down,
        Key::Character(' '),
        Key::Character('m'),
    ] {
        screen.handle_key(key, &session);
        let rows = drawn(&mut screen, &session);
        assert!(rows[0].ends_with("NO MODEL"), "{}", rows[0]);
    }
}

/// A pass uses the experts 1 and 3. The experts 0 and 1 are in the engine's expert cache. Expert 0 is
/// the only one whose original isn't in RAM.
#[test]
fn experts_in_the_expert_cache_are_shown_in_gpu_memory() {
    let draw = |cached: &str| {
        let pass = format!(r#"{{"pass":1,"ns":1000,"experts":[[1,3]]{cached},"rows":[]}}"#);
        let mut session = empty_session();
        for line in [
            r#"{"tensortop":1,"version":"0.1.0","page":4096,"sources":{"tensors":"working","experts":"working","ram":"working"}}"#,
            r#"{"model":1,"at":0,"name":"Tiny","architecture":"llama","experts_used":[2],"value_experts_used":[],"files":[["m",36864]],"tensors":[["blk.0.ffn_gate_inp.weight",0,[64,4],0,0,1024],["blk.0.ffn_up_exps.weight",0,[64,32,4],0,4096,32768]]}"#,
            r#"{"list":7,"model":1,"scheduler":1,"reads":[[0,"whole","gpu"],[1,"experts","file"]],"experts":[[1,2]],"matched":2,"expert_cache":true}"#,
            r#"{"ram":1,"at":500,"pages":[[0,3,6,0]],"copies":[],"tables":[]}"#,
            r#"{"begin":1,"at":1000,"list":7,"tokens":1,"outputs":1}"#,
            &pass,
        ] {
            session.observe(from_line(line).unwrap().unwrap()).unwrap();
        }
        // With 16 colors, the brightness of a color doesn't depend on the symbol.
        let buffer = Screen::new(ColorSupport::Ansi16, Origin::Live).draw_frame(&session, 80, 24);
        let rows = rows(&buffer);
        let layer = rows.iter().position(|row| row.starts_with("   0 "));
        let cells = buffer.content.chunks(80).nth(layer.unwrap()).unwrap();
        // The router is in front of the experts.
        let router = cells[5..].iter().position(|cell| cell.symbol() != " ");
        let gpu = cells[5 + router.unwrap()].fg;
        let end = rows[layer.unwrap()].chars().count();
        let experts = cells[end - 4..end].iter();
        let experts = experts.map(|cell| (cell.symbol().to_owned(), cell.fg == gpu));
        // A message can have two rows.
        let words: Vec<&str> = rows.iter().flat_map(|row| row.split_whitespace()).collect();
        (experts.collect::<Vec<_>>(), words.join(" "))
    };
    let expected =
        |experts: [(&str, bool); 4]| experts.map(|(symbol, gpu)| (symbol.to_owned(), gpu));

    let (experts, text) = draw(r#","cached":["3"]"#);
    let message = "Expert cache: 1 of 2 used experts were in it (50 %). It holds 16 KiB.";
    assert!(text.contains(message), "{text}");
    let shown = [("·", true), ("█", true), ("·", false), ("█", false)];
    assert_eq!(experts, expected(shown), "{text}");

    // Recordings of earlier versions don't contain what was in the cache.
    let (experts, text) = draw("");
    let message = "Used experts that aren't in RAM can be in the engine's expert cache.";
    assert!(text.contains(message), "{text}");
    let shown = [(" ", false), ("█", false), ("·", false), ("█", false)];
    assert_eq!(experts, expected(shown), "{text}");
}

/// The embedding table has 16 KiB, attn_output 16 KiB and each expert 4 KiB. The other three tensors
/// have 1 KiB together, and two of them share a page.
#[test]
fn latest_accessed_window_is_shown_if_the_passes_cannot_be_traced() {
    let mut session = empty_session();
    let mut screen = live_screen();
    let mut after_windows = Vec::new();
    for observation in observations(&recording("accessed")) {
        let is_window = matches!(observation, Observation::Accessed(_));
        session.observe(observation).unwrap();
        let rows = drawn(&mut screen, &session);
        if after_windows.is_empty() && !is_window {
            let is_known = rows.iter().any(|row| row.contains("accessed"));
            assert!(!is_known, "{rows:#?}");
        }
        if is_window {
            assert!(rows[0].ends_with(" ACCESSED BITS"), "{rows:#?}");
            let [accessed, _] = rows[1].split_once("  in RAM ").unwrap().into();
            let of_layer = rows.iter().find(|row| row.starts_with("   0 "));
            let of_rest = rows.iter().find(|row| row.starts_with(" end "));
            let map = [of_layer, of_rest].map(|row| row.unwrap().clone());
            after_windows.push((accessed.trim().to_owned(), map));
        }
    }
    let table = format!("token_embd   {}", "?".repeat(48));
    let expected = [
        // attn_output, the last norm and expert 1. Expert 2 was read from disk, and expert 0 was
        // evicted.
        (
            "accessed    at least 20 KiB 41 % in the last 1.0 s",
            ["   0 ?    █ ?█●".to_owned(), format!(" end █      {table}")],
        ),
        // attn_output and experts 1 and 2. The last norm is no longer mapped.
        (
            "accessed    at least 24 KiB 49 % in the last 1.0 s",
            ["   0 ?    █  ██".to_owned(), format!(" end ?      {table}")],
        ),
    ];
    let expected = expected.map(|(accessed, map)| (accessed.to_owned(), map));
    assert_eq!(after_windows, expected);
}

/// The compute graphs are more precise, so the pages of the model don't change, not even before the
/// first pass.
#[test]
fn accessed_window_is_not_shown_if_the_passes_can_be_traced() {
    for label in ["first", "waiting"] {
        let mut session = played_session(&recording(label));
        let pages = |session: &Session| {
            [vec![], vec![Key::Down, Key::Enter]].map(|keys| {
                let mut screen = live_screen();
                for key in keys {
                    screen.handle_key(key, session);
                }
                drawn(&mut screen, session)
            })
        };
        let before = pages(&session);
        for line in [
            r#"{"source":"accessed","state":"working","at":1}"#,
            r#"{"accessed":1,"from":1,"at":2,"tensors":[],"experts":[],"unchecked":[]}"#,
        ] {
            session.observe(from_line(line).unwrap().unwrap()).unwrap();
        }
        assert!(session.accessed(ModelId(1), &[]).is_some());
        assert_eq!(pages(&session), before, "{label}");
    }
}
