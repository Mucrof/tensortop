//! The program in a terminal.

// The setting that lets a test unwrap knows only functions that are marked as tests. The helpers
// here run in tests alone.
#![allow(clippy::unwrap_used, clippy::expect_used)]

mod pty;
mod recording;

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Duration;
use std::{env, fs, thread};

use pty::{Terminal, place, wait};
use tt_view::terminal::{self, Before, End};
use tt_view::{Colours, FileScreen};

const PROGRAM: &str = env!("CARGO_BIN_EXE_tensortop");

/// Waits until the command has ended in this way and nothing is left of it on the terminal but the
/// ordinary text that this returns.
#[track_caller]
fn left_as_it_was(terminal: Terminal, status: &str) -> String {
    let ended = terminal.ended();
    assert_eq!(ended.status, status);
    let [before, after] = ended.settings;
    assert_eq!(before, after, "the settings of the terminal");
    let shown = terminal.left();
    assert!(!shown.on_other_screen());
    assert!(!shown.cursor_hidden);
    shown.text()
}

fn a_model(place: &Path) -> PathBuf {
    tt_fixtures::model(place, "dense").unwrap().files.remove(0)
}

/// The program shows a small model.
fn browse(test: &str) -> Terminal {
    let place = place(test);
    let file = a_model(&place);
    let terminal = Terminal::start(&place, &[PROGRAM, "model", file.to_str().unwrap()]);
    wait("the screen", || terminal.shown().on_other_screen());
    terminal
}

/// The program plays a recording with so many passes at this pace.
fn play(test: &str, passes: u64, pace_ms: u64, arguments: &[&str]) -> Terminal {
    play_text(test, &recording::text(passes, pace_ms), arguments)
}

/// The program plays this recording.
fn play_text(test: &str, text: &str, arguments: &[&str]) -> Terminal {
    let place = place(test);
    recording::write(&place, text);
    Terminal::start(
        &place,
        &[&[PROGRAM, "replay", "recording"], arguments].concat(),
    )
}

#[test]
fn a_key_is_answered_with_another_picture() {
    let mut terminal = browse("key");
    terminal.wait_for("one token");
    terminal.press("?");
    terminal.wait_for("Above the columns");
    terminal.press("?");
    terminal.wait_for("one token");
}

/// The keys stand in the last row of every picture. A window that is too small has one line, which
/// says so.
#[test]
fn the_picture_fits_a_window_of_any_size() {
    let terminal = browse("sizes");
    let sizes = [
        (100, 30, 30),
        (60, 20, 1),
        // A terminal that does not know its size says 0.
        (0, 0, 24),
        (1, 1, 1),
        (120, 40, 40),
    ];
    for (columns, rows, filled) in sizes {
        terminal.resize(columns, rows);
        wait(&format!("a picture of {filled} rows"), || {
            terminal.shown().lines().len() == filled
        });
    }
}

#[test]
fn quitting_gives_the_terminal_back() {
    for (test, key) in [("quit_with_q", "q"), ("quit_with_control_c", "\u{3}")] {
        let mut terminal = browse(test);
        terminal.press(key);
        left_as_it_was(terminal, "0");
    }
}

#[test]
fn a_signal_gives_the_terminal_back_and_ends_the_program_as_usual() {
    for (signal, status) in [("TERM", "143"), ("INT", "130"), ("HUP", "129")] {
        let terminal = browse(&format!("signal_{signal}"));
        terminal.signal(signal);
        left_as_it_was(terminal, status);
    }
}

/// A terminal that takes nothing cannot be told to show the ordinary screen again, but its settings
/// can be put back.
#[test]
fn a_signal_ends_the_program_while_nobody_reads_the_terminal() {
    let terminal = browse("signal_unread");
    terminal.stop_reading();
    terminal.signal("TERM");
    wait("the end of the program", || !terminal.runs());
    // The shell has something to say as well before it writes down how the program ended.
    terminal.read_on();
    let ended = terminal.ended();
    assert_eq!(ended.status, "143");
    assert_eq!(ended.settings[0], ended.settings[1]);
}

#[test]
fn the_program_ends_with_its_terminal() {
    let mut terminal = browse("hangup");
    terminal.close();
    wait("the end of the program", || !terminal.runs());
}

/// A test that starts itself once more in a terminal finds the path of a model in this variable.
const INSIDE: &str = "TENSORTOP_TEST_INSIDE";

/// Starts this test once more in a terminal, and waits until it shows a model there.
fn itself(place: &Path, test: &str) -> Terminal {
    let inside = format!("{INSIDE}={}", a_model(place).display());
    let program = env::current_exe().unwrap();
    let again = [program.to_str().unwrap(), "--exact", test, "--nocapture"];
    let terminal = Terminal::start(place, &[["env", &inside].as_slice(), &again].concat());
    wait("the screen", || terminal.shown().on_other_screen());
    terminal
}

/// Printed on the other screen, the message would vanish with it.
#[test]
fn a_panic_gives_the_terminal_back_before_its_message() {
    if let Some(file) = env::var_os(INSIDE) {
        return fail_behind_the_screen(Path::new(&file));
    }
    let place = place("panic");
    let terminal = itself(&place, "a_panic_gives_the_terminal_back_before_its_message");
    fs::write(place.join("fail"), "").unwrap();
    let text = left_as_it_was(terminal, "0");
    assert!(text.contains("a fault behind the screen"), "{text}");
}

/// Shows a model until another thread panics.
fn fail_behind_the_screen(file: &Path) {
    let model = tt_model::open(file).unwrap();
    let failing = thread::spawn(|| {
        wait("the word to fail", || Path::new("fail").exists());
        panic!("a fault behind the screen");
    });
    assert!(terminal::browse(&model, FileScreen::new(Colours::None)).is_err());
    assert!(failing.join().is_err());
}

/// Something that ends the program, and its name.
type Way = (&'static str, fn(&mut Terminal));

/// Probes that are being taken out of an engine must not be cut off, neither by a second signal nor
/// because the terminal is gone or takes nothing.
#[test]
fn nothing_ends_the_program_before_what_comes_first_is_done() {
    if let Some(file) = env::var_os(INSIDE) {
        return do_something_before_leaving(Path::new(&file));
    }
    let test = "nothing_ends_the_program_before_what_comes_first_is_done";
    let ways: [Way; 5] = [
        ("key", |terminal| terminal.press("q")),
        ("signal", |terminal| terminal.signal("TERM")),
        ("two_signals", |terminal| {
            terminal.signal("HUP");
            terminal.signal("TERM");
        }),
        ("closed", Terminal::close),
        ("unread", |terminal| {
            terminal.stop_reading();
            terminal.signal("TERM");
        }),
    ];
    for (way, leave) in ways {
        let place = place(&format!("first_{way}"));
        let mut terminal = itself(&place, test);
        leave(&mut terminal);
        let has = |name: &str| place.join(name).exists();
        wait("the work to begin", || has("begun"));
        // A picture that was on its way when the program was asked to end may still arrive.
        thread::sleep(Duration::from_millis(100));
        let before = terminal.written_bytes();
        assert!(!has("done"), "{way}: the work is too short for this test");
        loop {
            let (runs, written) = (terminal.runs(), terminal.written_bytes());
            let shown = terminal.shown();
            if has("done") {
                break;
            }
            assert!(runs, "{way}: the program ended too early");
            assert_eq!(written, before, "{way}: a picture came too late");
            assert!(shown.on_other_screen(), "{way}: given back too early");
            thread::sleep(Duration::from_millis(5));
        }
        wait("the end of the program", || !terminal.runs());
        if way != "closed" {
            terminal.read_on();
            terminal.ended();
        }
    }
}

/// Shows a model, and has something to do that takes a while before it leaves.
fn do_something_before_leaving(file: &Path) {
    static DONE: OnceLock<()> = OnceLock::new();
    let model = tt_model::open(file).unwrap();
    let work = || {
        DONE.get_or_init(|| {
            fs::write("begun", "").unwrap();
            thread::sleep(Duration::from_millis(1500));
            fs::write("done", "").unwrap();
        });
    };
    let _first = Before::leaving(work).unwrap();
    if let End::Signal(signal) = terminal::browse(&model, FileScreen::new(Colours::None)).unwrap() {
        signal.end_program();
    }
}

/// An engine does not wait until somebody looks, so whatever listens to it must not wait either.
#[test]
fn a_terminal_that_nobody_reads_does_not_hold_up_the_session() {
    let mut terminal = play("unread", 100, 50, &[]);
    terminal.wait_for("pass 1");
    terminal.stop_reading();
    let too_short = "the recording is too short for this test";
    assert!(terminal.has_open("recording"), "{too_short}");
    let before = terminal.written_bytes();
    wait("the end of the recording", || {
        !terminal.has_open("recording")
    });
    assert_eq!(terminal.written_bytes(), before, "somebody has read");
    terminal.read_on();
    terminal.wait_for("pass 100");
    terminal.press("q");
    left_as_it_was(terminal, "0");
}

#[test]
fn a_recording_begins_at_the_pass_that_was_asked_for() {
    let mut terminal = play("begin_at", 9, 1000, &["--pass", "3"]);
    terminal.wait_for("PAUSED");
    let text = terminal.shown().text();
    assert!(text.contains("pass 3 "), "{text}");
    terminal.press("q");
    left_as_it_was(terminal, "0");
}

/// Whoever looks at the last picture learns at once why nothing comes after it, and not only when
/// they quit.
#[test]
fn a_recording_that_ends_too_early_says_so_on_the_screen() {
    let whole = recording::text(3, 20);
    // What the last pass read from the disk is missing, so the one before it is the last whole one.
    let half_a_line = &whole[..whole.len() - 20];
    let without_fields = format!("{whole}{{\"begin\":4}}\n");
    let cannot = "tensortop could not play recording to its end: line ";
    let table = [
        (
            half_a_line,
            "The recording breaks off here.",
            "pass 2 ",
            "0",
        ),
        (
            &without_fields,
            "The recording cannot be played further: line ",
            "pass 3 ",
            "1",
        ),
    ];
    for (text, says, pass, status) in table {
        let mut terminal = play_text("ends_too_early", text, &[]);
        terminal.wait_for(says);
        let shown = terminal.shown().text();
        assert!(shown.contains(pass), "{shown}");
        terminal.press("q");
        let left = left_as_it_was(terminal, status);
        assert_eq!(left.contains(cannot), status == "1", "{left}");
    }
}

/// Whoever looks at a pass of one engine keeps it on the screen when another one comes.
#[test]
fn a_recording_goes_on_with_the_next_engine() {
    let other = recording::text(2000, 50).replace("Small", "Other");
    // Nobody has asked the first one anything.
    let mut terminal = play_text("next_engine", &(recording::text(0, 50) + &other), &[]);
    terminal.wait_for("Small");
    // What the user has chosen stays from picture to picture.
    terminal.press("\u{1b}[B");
    terminal.wait_for(">");
    terminal.wait_for("Other");
    terminal.press("q");
    left_as_it_was(terminal, "0");

    // The passes of the first one lie minutes apart, and the next one has a clock of its own.
    let both = recording::text(3, 100_000) + &other;
    let mut terminal = play_text("next_engine", &both, &["--pass", "2"]);
    terminal.wait_for("Another engine has come. Press End to see it.");
    let text = terminal.shown().text();
    assert!(text.contains("Small") && text.contains("pass 2 "), "{text}");
    terminal.press("\u{1b}[F");
    terminal.wait_for("Other");
    // It begins at once, and has 100 seconds to go.
    terminal.wait_for("tokens/s");
    thread::sleep(Duration::from_millis(500));
    let text = terminal.shown().text();
    assert!(!text.contains("pass 2000 "), "played too fast: {text}");
    terminal.press("q");
    left_as_it_was(terminal, "0");
}

/// Terminals do not agree on what the End key sends.
#[test]
fn the_end_key_returns_to_the_latest_pass() {
    let mut terminal = play("end_key", 600, 50, &[]);
    terminal.wait_for("pass 1");
    for end in ["\u{1b}[F", "\u{1b}[4~", "\u{1b}OF"] {
        terminal.press(" ");
        terminal.wait_for("PAUSED");
        terminal.press(end);
        wait("the latest pass", || {
            !terminal.shown().text().contains("PAUSED")
        });
    }
    terminal.press("q");
    left_as_it_was(terminal, "0");
}
