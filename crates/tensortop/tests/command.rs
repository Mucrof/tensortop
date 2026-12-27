//! The program without a terminal.

// The setting that lets a test unwrap knows only functions that are marked as tests. The helpers
// here run in tests alone.
#![allow(clippy::unwrap_used)]

mod recording;

use std::fs;
use std::io;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

const PROGRAM: &str = env!("CARGO_BIN_EXE_tensortop");

/// An empty directory for the files of one test.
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
fn the_help_names_only_commands_that_exist() {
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
fn the_doctor_says_what_it_could_not_try() {
    let place = place("doctor");
    let output = tensortop(&place, &["doctor"]).output().unwrap();
    let said = succeeds(&output);
    // Whoever has made the directory runs the program.
    let is_root = fs::metadata(&place).unwrap().uid() == 0;
    let not_tried = said.matches("  not tried\n").count();
    assert_eq!(not_tried, if is_root { 0 } else { 5 }, "{said}");
    let how = "run \"sudo tensortop doctor\"";
    assert_eq!(said.contains(how), !is_root, "{said}");
}

/// Everything that can go wrong before a picture stands: status, and the one line on the error output.
#[test]
fn a_mistake_is_answered_in_one_line() {
    let place = place("mistakes");
    fs::write(place.join("text"), "once upon a time").unwrap();
    let table: [(&[&str], i32, &str); 16] = [
        (
            &["model", "none.gguf"],
            1,
            "tensortop cannot read none.gguf: there is no such file.",
        ),
        (
            &["model", "."],
            1,
            "tensortop cannot read .: it is no ordinary file.",
        ),
        (
            &["model", "a\u{1b}[31m\nb"],
            1,
            "tensortop cannot read a\\u{1b}[31m\\nb: there is no such file.",
        ),
        (
            &["replay", "none", "--print"],
            1,
            "tensortop cannot play none: there is no such file.",
        ),
        (
            &["replay", "none"],
            1,
            "A recording is played on a terminal, and the output does not go to one. \
             Add --print to print one picture as text.",
        ),
        (
            &["attach"],
            1,
            "The map of a running engine is drawn on a terminal, and the output does not go to one.",
        ),
        (
            &["show", "no such program"],
            1,
            "No process has the number or name no such program.",
        ),
        (
            &["record", "--out", "none", "no such program"],
            1,
            "No process has the number or name no such program.",
        ),
        (
            &["record"],
            2,
            "tensortop does not understand this command: \
             the following required arguments were not provided: --out <FILE>. \
             Run \"tensortop --help\" to see what it can do.",
        ),
        (
            &["model"],
            2,
            "tensortop does not understand this command: \
             the following required arguments were not provided: <FILE>. \
             Run \"tensortop --help\" to see what it can do.",
        ),
        (
            &["replay", "none", "--pass", "0"],
            2,
            "tensortop does not understand this command: \
             invalid value '0' for '--pass <N>': the passes are counted 1, 2, 3 and so on. \
             Run \"tensortop --help\" to see what it can do.",
        ),
        (
            &["replay", ".", "--print"],
            1,
            "tensortop cannot play .: it is a directory.",
        ),
        // What clap advises for another option is of use, and that a word could look like one is not.
        (
            &["replay", "none", "--pas", "3"],
            2,
            "tensortop does not understand this command: \
             unexpected argument '--pas' found; tip: a similar argument exists: '--pass'. \
             Run \"tensortop --help\" to see what it can do.",
        ),
        (
            &["show", "--passes", "3"],
            2,
            "tensortop does not understand this command: \
             unexpected argument '--passes' found. \
             Run \"tensortop --help\" to see what it can do.",
        ),
        // clap leaves out an escape sequence, and only that.
        (
            &["a\u{1b}[31m\u{202e}b"],
            2,
            "tensortop does not understand this command: \
             unrecognized subcommand 'a\\u{202e}b'. \
             Run \"tensortop --help\" to see what it can do.",
        ),
        (
            &["model", "text"],
            1,
            "tensortop cannot read text: it is no GGUF file.",
        ),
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
fn a_reader_that_has_seen_enough_is_no_mistake() {
    let place = place("closed_pipe");
    let file = tt_fixtures::model(&place, "dense").unwrap().files.remove(0);
    let file = file.to_str().unwrap();
    for arguments in [&["model", file][..], &["--help"]] {
        let (reader, writer) = io::pipe().unwrap();
        drop(reader);
        let mut command = tensortop(&place, arguments);
        let child = command.stdout(writer).stderr(Stdio::piped()).spawn();
        // The command holds the other end of the pipe as long as it exists.
        drop(command);
        let output = child.unwrap().wait_with_output().unwrap();
        assert_eq!(succeeds(&output), "");
    }
}

#[test]
fn colours_are_written_into_a_file_only_when_they_are_asked_for() {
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
fn one_pass_of_a_recording_is_printed() {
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
        // Nobody can press a key.
        let has_keys = ["PAUSED", "Press", "quit"].map(|word| picture.contains(word));
        assert_eq!(has_keys, [false; 3], "{picture}");
    }
}

/// Every model counts its own passes, and keeps them when the engine gives it back and loads it again.
#[test]
fn a_pass_is_that_of_the_first_model_that_has_so_many() {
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
        // The first model has two passes. The one that comes after it has five.
        ("models", 1, " 3 tokens of a prompt "),
        ("models", 2, " 3 tokens, some only proposed "),
        ("models", 3, " 1,111 passes/s, 1 token "),
        // Four passes, and a fifth one when the model has come back.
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
        "tensortop cannot play recording: it has no pass 6, the last one is 5.\n"
    );
}

/// Some programs start an engine for every model. A recording of them goes on with the next one.
#[test]
fn a_recording_can_hold_several_engines() {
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
        "tensortop cannot play recording: it has no pass 6, the last one is 5.\n"
    );
}

/// What can be wrong with a recording that somebody has sent, and what is said about it.
#[test]
fn a_damaged_recording_is_refused_with_a_reason() {
    let place = place("damaged");
    let whole = recording::text(9, 1000);
    let passes_ended_twice = whole.replace(r#"{"pass":4,"#, r#"{"pass":3,"#);
    let table = [
        (whole.clone(), "99", "it has no pass 99, the last one is 9"),
        (
            whole.replace(r#"{"begin":4,"at""#, r#"{"begin":4,"it""#),
            "9",
            "line 14: ",
        ),
        (
            whole.lines().take(1).collect(),
            "1",
            "it has no passes at all",
        ),
        (
            passes_ended_twice,
            "9",
            "line 15: it contradicts what stands before it: ",
        ),
        (String::new(), "1", "there is nothing in it"),
        (
            "once upon a time\n".to_owned(),
            "1",
            "line 1: no recording begins like this",
        ),
    ];
    for (text, pass, reason) in table {
        recording::write(&place, &text);
        let mut command = tensortop(&place, &["replay", "recording", "--print", "--pass", pass]);
        let output = command.output().unwrap();
        let said = self::text(&output.stderr);
        let begins = format!("tensortop cannot play recording: {reason}");
        assert!(said.starts_with(&begins), "{said}");
        assert!(said.ends_with(".\n") && said.lines().count() == 1, "{said}");
        assert_eq!(output.status.code(), Some(1), "{said}");
        assert_eq!(self::text(&output.stdout), "");
    }
}

/// As after a crash of the machine that recorded it.
#[test]
fn a_recording_that_breaks_off_is_played_as_far_as_it_goes() {
    let place = place("cut_off");
    let whole = recording::text(9, 1000);
    let end = whole.find(r#""pass":5,"#).unwrap();
    recording::write(&place, &whole[..end]);
    let mut command = tensortop(&place, &["replay", "recording", "--print", "--pass", "4"]);
    let output = command.output().unwrap();
    assert_eq!(
        text(&output.stderr),
        "The recording breaks off in the middle, as after a crash. \
         Everything before that was played.\n"
    );
    assert_eq!(output.status.code(), Some(0));
    assert!(text(&output.stdout).contains("pass 4 "));
}
