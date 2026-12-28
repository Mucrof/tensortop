//! Tests of the program in a terminal.

// The clippy option that allows unwrap in tests only covers functions marked `#[test]`, not the
// helpers in this file.
#![allow(clippy::unwrap_used, clippy::expect_used)]

mod pty;
mod recording;

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Duration;
use std::{env, fs, thread};

use pty::{Terminal, test_dir, wait_until};
use tt_view::terminal::{self, CleanupGuard, ExitReason};
use tt_view::{ColorSupport, FileScreen};

const PROGRAM: &str = env!("CARGO_BIN_EXE_tensortop");

/// Waits until the command has exited with this status, checks that the terminal is back in its
/// original state, and returns the text on it.
#[track_caller]
fn assert_terminal_restored(terminal: Terminal, status: &str) -> String {
    let ended = terminal.wait_for_exit();
    assert_eq!(ended.status, status);
    let [before, after] = ended.settings;
    assert_eq!(before, after, "the terminal settings have changed");
    let shown = terminal.final_contents();
    assert!(!shown.is_alternate_screen());
    assert!(!shown.cursor_hidden);
    shown.text()
}

fn write_model(dir: &Path) -> PathBuf {
    tt_fixtures::model(dir, "dense").unwrap().files.remove(0)
}

/// Starts the program with a small model.
fn browse(test: &str) -> Terminal {
    let dir = test_dir(test);
    let file = write_model(&dir);
    let terminal = Terminal::start(&dir, &[PROGRAM, "model", file.to_str().unwrap()]);
    wait_until("the screen", || terminal.contents().is_alternate_screen());
    terminal
}

/// Plays a recording with this number of passes at this pace.
fn play(test: &str, passes: u64, pace_ms: u64, arguments: &[&str]) -> Terminal {
    play_text(test, &recording::text(passes, pace_ms), arguments)
}

/// Plays this recording.
fn play_text(test: &str, text: &str, arguments: &[&str]) -> Terminal {
    let dir = test_dir(test);
    recording::write(&dir, text);
    Terminal::start(
        &dir,
        &[&[PROGRAM, "replay", "recording"], arguments].concat(),
    )
}

#[test]
fn help_key_toggles_the_help() {
    let mut terminal = browse("key");
    terminal.wait_for_text("one token");
    terminal.press("?");
    terminal.wait_for_text("norms, router");
    terminal.press("?");
    terminal.wait_for_text("one token");
}

/// Every picture fills the window, with the keys in the last row. A window that is too small gets a
/// single line that says so.
#[test]
fn picture_fits_every_window_size() {
    let terminal = browse("sizes");
    let sizes = [
        (100, 30, 30),
        (60, 20, 1),
        // A terminal that doesn't know its size reports 0.
        (0, 0, 24),
        (1, 1, 1),
        (120, 40, 40),
    ];
    for (columns, rows, filled) in sizes {
        terminal.resize(columns, rows);
        wait_until(&format!("a picture of {filled} rows"), || {
            terminal.contents().lines().len() == filled
        });
    }
}

#[test]
fn quitting_restores_the_terminal() {
    for (test, key) in [("quit_with_q", "q"), ("quit_with_control_c", "\u{3}")] {
        let mut terminal = browse(test);
        terminal.press(key);
        assert_terminal_restored(terminal, "0");
    }
}

#[test]
fn signals_restore_the_terminal_and_set_the_exit_status() {
    for (signal, status) in [("TERM", "143"), ("INT", "130"), ("HUP", "129")] {
        let terminal = browse(&format!("signal_{signal}"));
        terminal.signal(signal);
        assert_terminal_restored(terminal, status);
    }
}

/// If the terminal doesn't accept output, the program can't leave the alternate screen, but it can
/// still restore the terminal settings.
#[test]
fn signal_ends_the_program_if_the_terminal_is_blocked() {
    let terminal = browse("signal_unread");
    terminal.stop_reading();
    terminal.signal("TERM");
    wait_until("the end of the program", || !terminal.is_running());
    // The shell also prints something before it writes the exit status to a file.
    terminal.resume_reading();
    let ended = terminal.wait_for_exit();
    assert_eq!(ended.status, "143");
    assert_eq!(ended.settings[0], ended.settings[1]);
}

#[test]
fn program_ends_when_the_terminal_closes() {
    let mut terminal = browse("hangup");
    terminal.close();
    wait_until("the end of the program", || !terminal.is_running());
}

/// Set to the path of a model if a test has started itself in a terminal.
const INSIDE: &str = "TENSORTOP_TEST_INSIDE";

/// Starts this test again in a terminal and waits until it shows the model.
fn start_this_test_in_a_terminal(dir: &Path, test: &str) -> Terminal {
    let inside = format!("{INSIDE}={}", write_model(dir).display());
    let program = env::current_exe().unwrap();
    let again = [program.to_str().unwrap(), "--exact", test, "--nocapture"];
    let terminal = Terminal::start(dir, &[["env", &inside].as_slice(), &again].concat());
    wait_until("the screen", || terminal.contents().is_alternate_screen());
    terminal
}

/// The message would disappear together with the alternate screen.
#[test]
fn panic_restores_the_terminal_before_its_message() {
    if let Some(file) = env::var_os(INSIDE) {
        return panic_in_another_thread(Path::new(&file));
    }
    let dir = test_dir("panic");
    let terminal =
        start_this_test_in_a_terminal(&dir, "panic_restores_the_terminal_before_its_message");
    fs::write(dir.join("fail"), "").unwrap();
    let text = assert_terminal_restored(terminal, "0");
    assert!(text.contains("a fault behind the screen"), "{text}");
}

/// Shows a model until another thread panics.
fn panic_in_another_thread(file: &Path) {
    let model = tt_model::open(file).unwrap();
    let failing = thread::spawn(|| {
        wait_until("the file that triggers the panic", || {
            Path::new("fail").exists()
        });
        panic!("a fault behind the screen");
    });
    assert!(terminal::show_file(&model, FileScreen::new(ColorSupport::None)).is_err());
    assert!(failing.join().is_err());
}

/// A way to end the program, with its name.
type ExitPath = (&'static str, fn(&mut Terminal));

/// Detaching the probes from the engine must not be interrupted by a second signal, a closed
/// terminal or a terminal that doesn't accept output. The same applies to stopping the engine,
/// which begins after that.
#[test]
fn exit_waits_for_registered_work() {
    if let Some(file) = env::var_os(INSIDE) {
        return run_with_registered_work(Path::new(&file));
    }
    let test = "exit_waits_for_registered_work";
    let ways: [ExitPath; 5] = [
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
    thread::scope(|scope| {
        for way in ways {
            scope.spawn(move || check_exit(test, way));
        }
    });
}

fn check_exit(test: &str, (way, leave): ExitPath) {
    let dir = test_dir(&format!("first_{way}"));
    let mut terminal = start_this_test_in_a_terminal(&dir, test);
    leave(&mut terminal);
    let has = |name: &str| dir.join(name).exists();
    wait_until("the work to begin", || has("begun"));
    // A picture may still arrive that was being drawn when the program was asked to exit.
    thread::sleep(Duration::from_millis(100));
    let before = terminal.written_bytes();
    assert!(!has("done"), "{way}: the work is too short for this test");
    loop {
        let (runs, written) = (terminal.is_running(), terminal.written_bytes());
        let shown = terminal.contents();
        if has("done") {
            break;
        }
        assert!(runs, "{way}: the program ended too early");
        assert_eq!(
            written, before,
            "{way}: a picture was drawn during the exit"
        );
        assert!(
            shown.is_alternate_screen(),
            "{way}: the terminal was restored too early"
        );
        thread::sleep(Duration::from_millis(5));
    }
    wait_until("the end of the program", || !terminal.is_running());
    assert!(has("all done"), "{way}: the outer work was interrupted");
    if way != "closed" {
        terminal.resume_reading();
        terminal.wait_for_exit();
    }
}

/// Shows a model and registers slow work that has to finish before the program exits, once for the
/// time that the model is shown and once for the whole program.
fn run_with_registered_work(file: &Path) {
    static DONE: OnceLock<()> = OnceLock::new();
    static ALL_DONE: OnceLock<()> = OnceLock::new();
    let model = tt_model::open(file).unwrap();
    let last_work = || {
        ALL_DONE.get_or_init(|| {
            assert!(DONE.get().is_some(), "the outer work began too early");
            thread::sleep(Duration::from_millis(1500));
            fs::write("all done", "").unwrap();
        });
    };
    let _outer = CleanupGuard::before_exit(last_work).unwrap();
    let work = || {
        DONE.get_or_init(|| {
            fs::write("begun", "").unwrap();
            thread::sleep(Duration::from_millis(1500));
            fs::write("done", "").unwrap();
        });
    };
    let inner = CleanupGuard::before_exit(work).unwrap();
    // If the terminal closes, this can fail before the signal arrives.
    let reason = terminal::show_file(&model, FileScreen::new(ColorSupport::None));
    drop(inner);
    last_work();
    if let Ok(ExitReason::Signal(signal)) = reason {
        signal.end_program();
    }
}

/// The engine keeps running while the terminal is blocked, so the session must keep reading its
/// events.
#[test]
fn blocked_terminal_does_not_block_the_session() {
    let mut terminal = play("unread", 100, 50, &[]);
    terminal.wait_for_text("pass 1");
    terminal.stop_reading();
    let too_short = "the recording is too short for this test";
    assert!(terminal.has_open("recording"), "{too_short}");
    let before = terminal.written_bytes();
    wait_until("the end of the recording", || {
        !terminal.has_open("recording")
    });
    assert_eq!(
        terminal.written_bytes(),
        before,
        "the terminal still accepts output"
    );
    terminal.resume_reading();
    terminal.wait_for_text("pass 100");
    terminal.press("q");
    assert_terminal_restored(terminal, "0");
}

#[test]
fn replay_starts_at_the_requested_pass() {
    let mut terminal = play("begin_at", 9, 1000, &["--pass", "3"]);
    terminal.wait_for_text("PAUSED");
    let text = terminal.contents().text();
    assert!(text.contains("pass 3 "), "{text}");
    terminal.press("q");
    assert_terminal_restored(terminal, "0");
}

/// The screen must say immediately why the recording has stopped, not only after the user has quit.
#[test]
fn truncated_recording_is_reported_on_the_screen() {
    let whole = recording::text(3, 20);
    // The disk reads of the last pass are cut off, so the previous pass is the last complete one.
    let half_a_line = &whole[..whole.len() - 20];
    let without_fields = format!("{whole}{{\"begin\":4}}\n");
    let cannot = "Could not play recording to the end: line ";
    let table = [
        (
            half_a_line,
            "The recording is truncated here.",
            "pass 2 ",
            "0",
        ),
        (
            &without_fields,
            "Playback has stopped: line ",
            "pass 3 ",
            "1",
        ),
    ];
    for (text, says, pass, status) in table {
        let mut terminal = play_text("ends_too_early", text, &[]);
        terminal.wait_for_text(says);
        let shown = terminal.contents().text();
        assert!(shown.contains(pass), "{shown}");
        terminal.press("q");
        let left = assert_terminal_restored(terminal, status);
        assert_eq!(left.contains(cannot), status == "1", "{left}");
    }
}

/// If the user has selected a pass of one engine, it stays on the screen when the next engine
/// starts.
#[test]
fn replay_continues_with_the_next_engine() {
    let other = recording::text(2000, 50).replace("Small", "Other");
    // The first engine has no passes.
    let mut terminal = play_text("next_engine", &(recording::text(0, 50) + &other), &[]);
    terminal.wait_for_text("Small");
    // The selected cell is kept from picture to picture.
    terminal.press("\u{1b}[B");
    terminal.wait_for_text(">");
    terminal.wait_for_text("Other");
    terminal.press("q");
    assert_terminal_restored(terminal, "0");

    // The passes of the first engine are minutes apart. The second engine has its own clock.
    let both = recording::text(3, 100_000) + &other;
    let mut terminal = play_text("next_engine", &both, &["--pass", "2"]);
    terminal.wait_for_text("Another engine is active. Press End to switch to it.");
    let text = terminal.contents().text();
    assert!(text.contains("Small") && text.contains("pass 2 "), "{text}");
    terminal.press("\u{1b}[F");
    terminal.wait_for_text("Other");
    // The second part starts immediately and takes 100 seconds.
    terminal.wait_for_text("tokens/s");
    thread::sleep(Duration::from_millis(500));
    let text = terminal.contents().text();
    assert!(!text.contains("pass 2000 "), "played too fast: {text}");
    terminal.press("q");
    assert_terminal_restored(terminal, "0");
}

/// Terminals send different sequences for the End key.
#[test]
fn end_key_returns_to_the_latest_pass() {
    let mut terminal = play("end_key", 600, 50, &[]);
    terminal.wait_for_text("pass 1");
    for end in ["\u{1b}[F", "\u{1b}[4~", "\u{1b}OF"] {
        terminal.press(" ");
        terminal.wait_for_text("PAUSED");
        terminal.press(end);
        wait_until("the latest pass", || {
            !terminal.contents().text().contains("PAUSED")
        });
    }
    terminal.press("q");
    assert_terminal_restored(terminal, "0");
}
