//! Tests of the program without a terminal.

// The clippy option that allows unwrap in tests only covers functions marked `#[test]`, not the
// helpers in this file.
#![allow(clippy::unwrap_used)]

mod recording;

use std::fs;
use std::io;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

const PROGRAM: &str = env!("CARGO_BIN_EXE_tensortop");

/// Creates an empty directory for one test.
fn place(test: &str) -> PathBuf {
    let place = Path::new(env!("CARGO_TARGET_TMPDIR")).join(test);
    let _ = fs::remove_dir_all(&place);
    fs::create_dir_all(&place).unwrap();
    place
}

fn tensortop(place: &Path, arguments: &[&str]) -> Command {
    let mut command = Command::new(PROGRAM);
    command
        .current_dir(place)
        .args(arguments)
        .stdin(Stdio::null());
    command
}

fn text(bytes: &[u8]) -> &str {
    str::from_utf8(bytes).unwrap()
}

#[track_caller]
fn succeeds(output: &Output) -> &str {
    assert_eq!(text(&output.stderr), "");
    assert_eq!(output.status.code(), Some(0));
    text(&output.stdout)
}

#[test]
fn help_lists_all_commands() {
    let place = place("help");
    let output = tensortop(&place, &[]).output().unwrap();
    let help = succeeds(&output);
    let commands = help.split("Commands:\n").nth(1).unwrap();
    let commands: Vec<&str> = commands
        .lines()
        .take_while(|line| !line.is_empty())
        .filter_map(|line| line.split_whitespace().next())
        .collect();
    let known = ["model", "attach", "show", "record", "replay", "doctor"];
    assert_eq!(commands, known);
    for command in commands {
        succeeds(&tensortop(&place, &[command, "--help"]).output().unwrap());
    }
}

#[test]
fn doctor_reports_untested_sources() {
    let place = place("doctor");
    let output = tensortop(&place, &["doctor"]).output().unwrap();
    let said = succeeds(&output);
    // The user who runs the tests has just created this directory.
    let is_root = fs::metadata(&place).unwrap().uid() == 0;
    let untested = said.matches("  not tested\n").count();
    assert_eq!(untested, if is_root { 0 } else { 5 }, "{said}");
    let how = "Run \"sudo tensortop doctor\"";
    assert_eq!(said.contains(how), !is_root, "{said}");
}

/// All errors that can occur before anything is drawn, with the exit status and the message on
/// stderr.
#[test]
fn errors_are_printed_on_one_line() {
    let place = place("mistakes");
    fs::write(place.join("text"), "once upon a time").unwrap();
    let table: [(&[&str], i32, &str); 16] = [
        (
            &["model", "none.gguf"],
            1,
            "Cannot read none.gguf: no such file.",
        ),
        (&["model", "."], 1, "Cannot read .: not a regular file."),
        (
            &["model", "a\u{1b}[31m\nb"],
            1,
            "Cannot read a\\u{1b}[31m\\nb: no such file.",
        ),
        (
            &["replay", "none", "--print"],
            1,
            "Cannot play none: no such file.",
        ),
        (
            &["replay", "none"],
            1,
            "\"tensortop replay\" needs a terminal, but the output is redirected. \
             Use --print to print a single pass as text.",
        ),
        (
            &["attach"],
            1,
            "\"tensortop attach\" needs a terminal, but the output is redirected.",
        ),
        (
            &["show", "no such program"],
            1,
            "No process has the PID or name \"no such program\".",
        ),
        (
            &["record", "--out", "none", "no such program"],
            1,
            "No process has the PID or name \"no such program\".",
        ),
        (
            &["record"],
            2,
            "Invalid command: \
             the following required arguments were not provided: --out <FILE>. \
             Run \"tensortop --help\" for usage.",
        ),
        (
            &["model"],
            2,
            "Invalid command: \
             the following required arguments were not provided: <FILE>. \
             Run \"tensortop --help\" for usage.",
        ),
        (
            &["replay", "none", "--pass", "0"],
            2,
            "Invalid command: \
             invalid value '0' for '--pass <N>': passes are numbered from 1. \
             Run \"tensortop --help\" for usage.",
        ),
        (
            &["replay", ".", "--print"],
            1,
            "Cannot play .: it is a directory.",
        ),
        // Keep clap's suggestion of a similar option, but not the tip about values that look like
        // options.
        (
            &["replay", "none", "--pas", "3"],
            2,
            "Invalid command: \
             unexpected argument '--pas' found; tip: a similar argument exists: '--pass'. \
             Run \"tensortop --help\" for usage.",
        ),
        (
            &["show", "--passes", "3"],
            2,
            "Invalid command: \
             unexpected argument '--passes' found. \
             Run \"tensortop --help\" for usage.",
        ),
        // clap removes escape sequences itself, but not other control characters.
        (
            &["a\u{1b}[31m\u{202e}b"],
            2,
            "Invalid command: \
             unrecognized subcommand 'a\\u{202e}b'. \
             Run \"tensortop --help\" for usage.",
        ),
        (&["model", "text"], 1, "Cannot read text: not a GGUF file."),
    ];
    for (arguments, status, line) in table {
        let output = tensortop(&place, arguments).output().unwrap();
        assert_eq!(text(&output.stderr), format!("{line}\n"), "{arguments:?}");
        assert_eq!(output.status.code(), Some(status), "{arguments:?}");
        assert_eq!(text(&output.stdout), "", "{arguments:?}");
    }
}

/// As in `tensortop model FILE | head`.
#[test]
fn closed_pipe_is_not_an_error() {
    let place = place("closed_pipe");
    let file = tt_fixtures::model(&place, "dense").unwrap().files.remove(0);
    let file = file.to_str().unwrap();
    for arguments in [&["model", file][..], &["--help"]] {
        let (reader, writer) = io::pipe().unwrap();
        drop(reader);
        let mut command = tensortop(&place, arguments);
        let child = command.stdout(writer).stderr(Stdio::piped()).spawn();
        // The command keeps the write end of the pipe open until it is dropped.
        drop(command);
        let output = child.unwrap().wait_with_output().unwrap();
        assert_eq!(succeeds(&output), "");
    }
}

#[test]
fn files_get_no_colors_unless_requested() {
    let place = place("colours");
    let file = tt_fixtures::model(&place, "dense").unwrap().files.remove(0);
    let printed = |colours: &[&str]| {
        let mut command = tensortop(&place, &["model", file.to_str().unwrap()]);
        let output = command.args(colours).output().unwrap();
        succeeds(&output).to_owned()
    };
    let plain = printed(&[]);
    assert!(plain.contains("one token"), "{plain}");
    assert!(!plain.contains('\u{1b}'));
    assert_eq!(printed(&["--color", "never"]), plain);
    assert!(printed(&["--color", "256"]).contains("\u{1b}["));
}

#[test]
fn print_shows_the_requested_pass() {
    let place = place("print");
    recording::write(&place, &recording::text(9, 1000));
    let printed = |arguments: &[&str]| {
        let mut command = tensortop(&place, &["replay", "recording", "--print"]);
        let output = command.args(arguments).output().unwrap();
        succeeds(&output).to_owned()
    };
    for (arguments, pass) in [(&["--pass", "3"][..], "pass 3"), (&[], "pass 9")] {
        let picture = printed(arguments);
        assert!(picture.contains("Small"), "{picture}");
        assert!(picture.contains(&format!("{pass} ")), "{picture}");
        // Printed output must not mention keys.
        let has_keys = ["PAUSED", "Press", "quit"].map(|word| picture.contains(word));
        assert_eq!(has_keys, [false; 3], "{picture}");
    }
}

/// Each model numbers its own passes, and the numbering continues after the engine has reloaded it.
#[test]
fn pass_option_selects_the_first_model_with_enough_passes() {
    let place = place("several_models");
    let print = |label: &str, pass: u64| {
        let mut made = tt_fixtures::recordings().into_iter();
        let made = made.find(|made| made.label == label);
        recording::write(&place, &made.unwrap().text);
        let mut command = tensortop(&place, &["replay", "recording", "--print"]);
        let pass = pass.to_string();
        command.args(["--pass", &pass]).output().unwrap()
    };
    for (label, pass, worked_on) in [
        // The first model has two passes, the second one five.
        ("models", 1, " 3 prompt tokens "),
        ("models", 2, " 3 tokens, incl. drafts "),
        ("models", 3, " 1,111 passes/s, 1 token "),
        // Four passes before the model is unloaded, and one after it is loaded again.
        ("states", 2, " 0.33 passes/s, 2 tokens "),
        ("states", 5, " 1,111 tokens/s "),
    ] {
        let output = print(label, pass);
        let picture = succeeds(&output);
        let line = picture.lines().nth(1).unwrap();
        assert!(line.starts_with(&format!(" pass {pass} ")), "{picture}");
        assert!(line.contains(worked_on), "{picture}");
    }
    let said = print("states", 6);
    assert_eq!(
        text(&said.stderr),
        "Cannot play recording: there is no pass 6, the last one is 5.\n"
    );
}

/// A recording of a router contains several engines, one after the other.
#[test]
fn recording_with_several_engines_is_printed() {
    let place = place("several_engines");
    let other = recording::text(5, 1000).replace("Small", "Other");
    recording::write(&place, &(recording::text(3, 1000) + &other));
    let print = |arguments: &[&str]| {
        let mut command = tensortop(&place, &["replay", "recording", "--print"]);
        command.args(arguments).output().unwrap()
    };
    for (arguments, model, pass) in [
        (&[][..], "Other", 5),
        (&["--pass", "3"], "Small", 3),
        (&["--pass", "4"], "Other", 4),
    ] {
        let output = print(arguments);
        let picture = succeeds(&output);
        assert!(picture.contains(model), "{picture}");
        assert!(picture.contains(&format!(" pass {pass} ")), "{picture}");
    }
    let said = print(&["--pass", "6"]);
    assert_eq!(
        text(&said.stderr),
        "Cannot play recording: there is no pass 6, the last one is 5.\n"
    );
}

/// Recordings may come from other people, so every kind of damage needs an understandable message.
#[test]
fn damaged_recordings_are_rejected_with_a_reason() {
    let place = place("damaged");
    let whole = recording::text(9, 1000);
    let passes_ended_twice = whole.replace(r#"{"pass":4,"#, r#"{"pass":3,"#);
    let table = [
        (
            whole.clone(),
            "99",
            "there is no pass 99, the last one is 9",
        ),
        (
            whole.replace(r#"{"begin":4,"at""#, r#"{"begin":4,"it""#),
            "9",
            "line 14: ",
        ),
        (
            whole.lines().take(1).collect(),
            "1",
            "it contains no passes",
        ),
        (
            passes_ended_twice,
            "9",
            "line 15 contradicts earlier lines: ",
        ),
        (String::new(), "1", "the recording is empty"),
        (
            "once upon a time\n".to_owned(),
            "1",
            "line 1: this is not a tensortop recording",
        ),
    ];
    for (text, pass, reason) in table {
        recording::write(&place, &text);
        let mut command = tensortop(&place, &["replay", "recording", "--print", "--pass", pass]);
        let output = command.output().unwrap();
        let said = self::text(&output.stderr);
        let begins = format!("Cannot play recording: {reason}");
        assert!(said.starts_with(&begins), "{said}");
        assert!(said.ends_with(".\n") && said.lines().count() == 1, "{said}");
        assert_eq!(output.status.code(), Some(1), "{said}");
        assert_eq!(self::text(&output.stdout), "");
    }
}

/// A recording ends like this if the machine crashed.
#[test]
fn truncated_recording_is_played_up_to_the_cut() {
    let place = place("cut_off");
    let whole = recording::text(9, 1000);
    let end = whole.find(r#""pass":5,"#).unwrap();
    recording::write(&place, &whole[..end]);
    let mut command = tensortop(&place, &["replay", "recording", "--print", "--pass", "4"]);
    let output = command.output().unwrap();
    assert_eq!(
        text(&output.stderr),
        "The recording is truncated, for example because of a crash. \
         Everything before the cut was played.\n"
    );
    assert_eq!(output.status.code(), Some(0));
    assert!(text(&output.stdout).contains("pass 4 "));
}
