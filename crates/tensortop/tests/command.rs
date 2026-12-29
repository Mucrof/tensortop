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
fn test_dir(test: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(test);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn tensortop(dir: &Path, arguments: &[&str]) -> Command {
    let mut command = Command::new(PROGRAM);
    command
        .current_dir(dir)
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
    let dir = test_dir("help");
    let output = tensortop(&dir, &[]).output().unwrap();
    let help = succeeds(&output);
    let commands = help.split("Commands:\n").nth(1).unwrap();
    let commands: Vec<&str> = commands
        .lines()
        .take_while(|line| !line.is_empty())
        .filter_map(|line| line.split_whitespace().next())
        .collect();
    let known = [
        "model", "attach", "run", "show", "record", "replay", "report", "doctor",
    ];
    assert_eq!(commands, known);
    for command in commands {
        succeeds(&tensortop(&dir, &[command, "--help"]).output().unwrap());
    }
}

#[test]
fn doctor_reports_untested_sources() {
    let dir = test_dir("doctor");
    let output = tensortop(&dir, &["doctor"]).output().unwrap();
    let output_text = succeeds(&output);
    // The user who runs the tests has just created this directory.
    let is_root = fs::metadata(&dir).unwrap().uid() == 0;
    let untested = output_text.matches("  not tested\n").count();
    assert_eq!(untested, if is_root { 0 } else { 6 }, "{output_text}");
    let access = "Run \"sudo tensortop doctor\"";
    assert_eq!(output_text.contains(access), !is_root, "{output_text}");
}

/// All errors that can occur before anything is drawn, with the exit status and the message on
/// stderr.
#[test]
fn errors_are_printed_on_one_line() {
    let dir = test_dir("mistakes");
    fs::write(dir.join("text"), "once upon a time").unwrap();
    let table: [(&[&str], i32, &str); 20] = [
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
            &["run", "llama-server"],
            1,
            "\"tensortop run\" needs a terminal, but the output is redirected.",
        ),
        (
            &["run"],
            2,
            "Invalid command: \
             the following required arguments were not provided: <COMMAND>.... \
             Run \"tensortop --help\" for usage.",
        ),
        (
            &["run", "--no-expert", "llama-server"],
            2,
            "Invalid command: unexpected argument '--no-expert' found; \
             tip: a similar argument exists: '--no-experts'. \
             Run \"tensortop --help\" for usage.",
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
            &["report", "none"],
            1,
            "Cannot create a report from none: no such file.",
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
        let output = tensortop(&dir, arguments).output().unwrap();
        assert_eq!(text(&output.stderr), format!("{line}\n"), "{arguments:?}");
        assert_eq!(output.status.code(), Some(status), "{arguments:?}");
        assert_eq!(text(&output.stdout), "", "{arguments:?}");
    }
}

/// As in `tensortop model FILE | head`.
#[test]
fn closed_pipe_is_not_an_error() {
    let dir = test_dir("closed_pipe");
    let file = tt_fixtures::model(&dir, "dense").unwrap().files.remove(0);
    let file = file.to_str().unwrap();
    for arguments in [&["model", file][..], &["--help"]] {
        let (reader, writer) = io::pipe().unwrap();
        drop(reader);
        let mut command = tensortop(&dir, arguments);
        let child = command.stdout(writer).stderr(Stdio::piped()).spawn();
        // The command keeps the write end of the pipe open until it is dropped.
        drop(command);
        let output = child.unwrap().wait_with_output().unwrap();
        assert_eq!(succeeds(&output), "");
    }
}

#[test]
fn files_get_no_colors_unless_requested() {
    let dir = test_dir("colors");
    let file = tt_fixtures::model(&dir, "dense").unwrap().files.remove(0);
    let printed = |colors: &[&str]| {
        let mut command = tensortop(&dir, &["model", file.to_str().unwrap()]);
        let output = command.args(colors).output().unwrap();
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
    let dir = test_dir("print");
    recording::write(&dir, &recording::text(9, 1000));
    let printed = |arguments: &[&str]| {
        let mut command = tensortop(&dir, &["replay", "recording", "--print"]);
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
    let dir = test_dir("several_models");
    let print = |label: &str, pass: u64| {
        let mut recordings = tt_fixtures::recordings().into_iter();
        let recording = recordings.find(|recording| recording.label == label);
        recording::write(&dir, &recording.unwrap().text);
        let mut command = tensortop(&dir, &["replay", "recording", "--print"]);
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
    let output_text = print("states", 6);
    assert_eq!(
        text(&output_text.stderr),
        "Cannot play recording: there is no pass 6, the last one is 5.\n"
    );
}

/// tensortop reads a few passes past the requested one, because the disk reads of a pass are recorded
/// later. A larger model that appears in these passes must not be selected instead.
#[test]
fn pass_option_keeps_the_model_if_a_larger_one_appears() {
    let dir = test_dir("larger_model");
    let mut text = String::from(
        r#"{"tensortop":1,"version":"0.1.0","page":4096,"sources":{"tensors":"working"}}"#,
    );
    let mut call = 0;
    for (id, name, rows, passes) in [(1, "Small", 32, 3), (2, "Large", 64, 9)] {
        let (at, tensor_bytes) = (call * 1000, rows * 256);
        let file_bytes = 4096 + tensor_bytes;
        text += &format!(
            r#"
{{"model":{id},"at":{at},"name":"{name}","architecture":"llama","experts_used":[],"value_experts_used":[],"files":[["{name}.gguf",{file_bytes}]],"tensors":[["blk.0.ffn_up.weight",0,[64,{rows}],0,4096,{tensor_bytes}]]}}
{{"list":{id},"model":{id},"scheduler":{id},"reads":[[0,"whole","file"]],"experts":[],"matched":1}}"#
        );
        for _ in 0..passes {
            call += 1;
            let at = call * 1000;
            text += &format!(
                r#"
{{"begin":{call},"at":{at},"list":{id},"tokens":1,"outputs":1}}
{{"pass":{call},"ns":500,"experts":[],"rows":[]}}"#
            );
        }
    }
    recording::write(&dir, &(text + "\n"));
    for (pass, model) in [("3", "Small"), ("4", "Large")] {
        let mut command = tensortop(&dir, &["replay", "recording", "--print"]);
        let output = command.args(["--pass", pass]).output().unwrap();
        let picture = succeeds(&output);
        assert!(picture.contains(model), "{picture}");
        assert!(picture.contains(&format!(" pass {pass} ")), "{picture}");
    }
}

/// A recording of a router contains several engines, one after the other.
#[test]
fn recording_with_several_engines_is_printed() {
    let dir = test_dir("several_engines");
    let other = recording::text(5, 1000).replace("Small", "Other");
    recording::write(&dir, &(recording::text(3, 1000) + &other));
    let print = |arguments: &[&str]| {
        let mut command = tensortop(&dir, &["replay", "recording", "--print"]);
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
    let output_text = print(&["--pass", "6"]);
    assert_eq!(
        text(&output_text.stderr),
        "Cannot play recording: there is no pass 6, the last one is 5.\n"
    );
}

/// Recordings may come from other people, so every kind of damage needs an understandable message.
#[test]
fn damaged_recordings_are_rejected_with_a_reason() {
    let dir = test_dir("damaged");
    let check = |text: &str, arguments: &[&str], message: String| {
        recording::write(&dir, text);
        let output = tensortop(&dir, arguments).output().unwrap();
        let output_text = self::text(&output.stderr);
        assert!(output_text.starts_with(&message), "{output_text}");
        assert!(
            output_text.ends_with(".\n") && output_text.lines().count() == 1,
            "{output_text}"
        );
        assert_eq!(output.status.code(), Some(1), "{output_text}");
        assert_eq!(self::text(&output.stdout), "");
    };
    let replay = |text: &str, pass, reason: &str| {
        let arguments = ["replay", "recording", "--print", "--pass", pass];
        check(text, &arguments, format!("Cannot play recording: {reason}"));
    };
    let report = |text: &str, reason: &str| {
        let message = format!("Cannot create a report from recording: {reason}");
        check(text, &["report", "recording"], message);
    };

    let whole = recording::text(9, 1000);
    replay(&whole, "99", "there is no pass 99, the last one is 9");
    let without_passes: String = whole.lines().take(1).collect();
    replay(&without_passes, "1", "it contains no passes");
    report(&without_passes, "it contains no generated text");
    let prompts_only = whole.replace(r#""tokens":1,"outputs":1"#, r#""tokens":9,"outputs":1"#);
    report(&prompts_only, "it contains no generated text");

    let table = [
        (
            whole.replace(r#"{"begin":4,"at""#, r#"{"begin":4,"it""#),
            "line 14: ",
        ),
        (
            whole.replace(r#"{"pass":4,"#, r#"{"pass":3,"#),
            "line 15 contradicts earlier lines: ",
        ),
        (String::new(), "the recording is empty"),
        (
            "once upon a time\n".to_owned(),
            "line 1: this is not a tensortop recording",
        ),
    ];
    for (text, reason) in table {
        replay(&text, "9", reason);
        report(&text, reason);
    }
}

/// A recording ends like this if the machine crashed.
#[test]
fn truncated_recordings_are_used_up_to_the_cut() {
    let dir = test_dir("cut_off");
    let whole = recording::text(9, 1000);
    let end = whole.find(r#""pass":5,"#).unwrap();
    recording::write(&dir, &whole[..end]);
    let mut command = tensortop(&dir, &["replay", "recording", "--print", "--pass", "4"]);
    let output = command.output().unwrap();
    assert_eq!(
        text(&output.stderr),
        "The recording is truncated, for example because of a crash. \
         Everything before the cut was played.\n"
    );
    assert_eq!(output.status.code(), Some(0));
    assert!(text(&output.stdout).contains("pass 4 "));

    let output = tensortop(&dir, &["report", "recording"]).output().unwrap();
    assert_eq!(
        text(&output.stderr),
        "The recording is truncated, for example because of a crash. \
         The report covers everything before the cut.\n"
    );
    assert_eq!(output.status.code(), Some(0));
    let report = text(&output.stdout);
    let unfinished = "1 pass is not included, because its end was not recorded.";
    assert!(report.contains(unfinished), "{report}");
}

#[test]
fn report_covers_all_engines_of_a_recording() {
    let dir = test_dir("report");
    let other = recording::text(5, 1000).replace("Small", "Other");
    recording::write(&dir, &(recording::text(3, 1000) + &other));
    let output = tensortop(&dir, &["report", "recording"]).output().unwrap();
    let report = succeeds(&output);
    let models: Vec<&str> = report.split("\n\n Other ").collect();
    let [first, second] = models[..] else {
        panic!("{report}");
    };
    assert!(first.starts_with(" Small "), "{report}");
    assert!(first.contains(" 3 tokens in 3 passes,"), "{report}");
    assert!(second.contains(" 5 tokens in 5 passes,"), "{report}");
    assert!(!report.contains('\u{1b}'), "{report}");
}
