//! Draws the sessions of damaged recordings and creates their reports. Also draws the pages that
//! `tensortop model` shows for their models. Nothing may panic, texts may not overlap, and the
//! terminal must never receive a control character from a recording, or one that changes the
//! direction of the text.
//!
//! Use `-max_len=32768`, as for `recording`.

#![no_main]

mod mutator;
mod size;

use libfuzzer_sys::{fuzz_mutator, fuzz_target};
use mutator::Random;
use tt_session::recording::from_line;
use tt_session::{Observation, Session};
use tt_view::{ColorSupport, FileScreen, Key, Origin, Screen, report, show};

/// Memory limits for the history. With the second one, old passes are dropped.
const HISTORY_BYTES: [usize; 2] = [usize::MAX, 20_000];

const COLORS: [ColorSupport; 4] = [
    ColorSupport::Full,
    ColorSupport::Ansi256,
    ColorSupport::Ansi16,
    ColorSupport::None,
];

const KEYS: [Key; 17] = [
    Key::Up,
    Key::Down,
    Key::Left,
    Key::Right,
    Key::End,
    Key::Enter,
    Key::Enter,
    Key::Escape,
    Key::Character(' '),
    Key::Character('?'),
    Key::Character('s'),
    Key::Character('p'),
    Key::Character('w'),
    Key::Character('t'),
    Key::Character('m'),
    Key::Character('h'),
    Key::Character('x'),
];

/// The canvas writes this where two texts overlap.
const OVERLAP_MARK: char = '#';
/// A number with this many digits is too long for the columns of the tables. In nanoseconds, it is
/// more than eleven days.
const LONG_NUMBER_DIGITS: usize = 16;

fuzz_mutator!(|data: &mut [u8], size: usize, max_size: usize, seed: u32| {
    mutator::mutate(data, size, max_size, seed)
});

fuzz_target!(|data: &[u8]| {
    let text = String::from_utf8_lossy(data);
    // The recording selects the keys and the sizes, so that the same one always does the same.
    let seed = data.iter().fold(0u64, |sum, byte| {
        sum.wrapping_mul(31).wrapping_add(u64::from(*byte))
    });
    let mut random = Random(seed);
    let has_long_number = data
        .split(|byte| !byte.is_ascii_digit())
        .any(|digits| digits.len() >= LONG_NUMBER_DIGITS);
    let may_have_mark = has_long_number || text.contains(OVERLAP_MARK) || text.contains("\\u");
    let new_screen = |random: &mut Random| Screen::new(COLORS[random.below(4)], Origin::Recording);
    let history_bytes = HISTORY_BYTES[data.len() % 2];
    let (mut session, mut screen) = (Session::new(history_bytes), new_screen(&mut random));
    let check_picture = |drawn: String| {
        check(&drawn);
        assert!(
            may_have_mark || !drawn.contains(OVERLAP_MARK),
            "texts overlap: {drawn}"
        );
    };
    let draw = |screen: &mut Screen, session: &Session, random: &mut Random| {
        let (width, height) = window_size(random);
        let picture = match random.below(8) {
            0 => screen.draw_full(session, width),
            _ => screen.draw_frame(session, width, height),
        };
        check_picture(picture.content.iter().map(|cell| cell.symbol()).collect());
        screen.handle_key(KEYS[random.below(KEYS.len())], session);
    };
    for line in text.lines() {
        let Some(observation) = from_line(line).ok().flatten() else {
            continue;
        };
        if matches!(observation, Observation::Start(_)) {
            describe(&session);
            (session, screen) = (Session::new(history_bytes), new_screen(&mut random));
        }
        _ = session.observe(observation);
        if random.below(8) == 0 {
            draw(&mut screen, &session, &mut random);
        }
    }
    for _ in 0..12 {
        draw(&mut screen, &session, &mut random);
    }
    describe(&session);
    if !size::is_small(&session) {
        return;
    }
    let models = session.known_models().into_iter();
    for model in models.filter_map(|model| session.model(model)).take(3) {
        let mut screen = FileScreen::new(ColorSupport::None);
        for _ in 0..8 {
            let (width, height) = window_size(&mut random);
            let picture = match random.below(8) {
                0 => screen.draw_full(model, width),
                _ => screen.draw_frame(model, width, height),
            };
            check_picture(picture.content.iter().map(|cell| cell.symbol()).collect());
            screen.handle_key(KEYS[random.below(KEYS.len())], model);
        }
    }
});

/// Returns a width and a height.
fn window_size(random: &mut Random) -> (u16, u16) {
    // Almost all keys only do something if the window is large enough.
    let (width, height) = match random.below(4) {
        0 => (random.below(100), random.below(40)),
        1 => (80, 24),
        _ => (80 + random.below(200), 24 + random.below(60)),
    };
    let size = |length: usize| u16::try_from(length).unwrap();
    (size(width), size(height))
}

/// Creates all texts about a session.
fn describe(session: &Session) {
    if !size::is_small(session) {
        return;
    }
    for report in report::reports(session) {
        check(&report.replace('\n', " "));
    }
    let models = session.known_models().into_iter();
    let models: Vec<_> = models.filter_map(|model| session.current(model)).collect();
    check(&show::table(&models).replace('\n', " "));
    show::completeness(session);
}

/// Fails if the terminal would interpret a character instead of printing it.
fn check(text: &str) {
    let changes_direction = |c: char| {
        matches!(c, '\u{61c}' | '\u{200e}' | '\u{200f}')
            || matches!(c, '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}')
    };
    let found = text.find(|c: char| c.is_control() || changes_direction(c));
    assert_eq!(found, None, "{text:?}");
}
