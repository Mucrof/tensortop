//! The program and a running engine.

// The setting that lets a test unwrap knows only functions that are marked as tests. The helpers
// here run in tests alone.
#![allow(clippy::unwrap_used, clippy::expect_used)]

// Every program of tests uses another part of it.
#[allow(dead_code)]
mod pty;

use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::process::{Child, ChildStderr, Command, ExitStatus, Stdio};
use std::thread;
use std::time::Duration;

use pty::{Terminal, place, wait};
use tt_fixtures::{Routed, Server, routed};
use tt_session::recording::Reader;
use tt_session::{CallNo, Observation, PassEnded};

const PROGRAM: &str = env!("CARGO_BIN_EXE_tensortop");

/// An engine that has computed enough for its first list to be known. A pass of this model is over
/// in less than a millisecond, and nobody reads the list in that time.
fn engine(place: &Path) -> (Routed, Server) {
    let model = routed(place, 6).unwrap();
    let server = Server::start(&model.file, &[], &[]).unwrap();
    (model, server)
}

/// `tensortop record`, from the moment on in which it follows the engine.
struct Recording {
    program: Child,
    said: BufReader<ChildStderr>,
}

impl Recording {
    fn start(place: &Path, arguments: &[&str]) -> Recording {
        let mut program = Command::new(PROGRAM)
            .current_dir(place)
            .args([&["record", "--out", "recording"], arguments].concat())
            .stdin(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut said = BufReader::new(program.stderr.take().unwrap());
        let mut line = String::new();
        said.read_line(&mut line).unwrap();
        assert!(line.starts_with("Recording process "), "{line}");
        Recording { program, said }
    }

    fn signal(&self, signal: &str) {
        let pid = self.program.id().to_string();
        let sent = Command::new("kill").args(["-s", signal, &pid]).status();
        assert!(sent.unwrap().success());
    }

    /// Waits for its end. The answer is what it has said since the beginning.
    fn ended(mut self) -> (ExitStatus, String) {
        let mut said = String::new();
        while self.said.read_line(&mut said).unwrap() > 0 {}
        (self.program.wait().unwrap(), said)
    }
}

/// Every line of the recording in this directory.
fn recorded(place: &Path) -> Vec<Observation> {
    let mut lines = Reader::new(File::open(place.join("recording")).unwrap()).unwrap();
    let all = lines.by_ref().map(Result::unwrap).collect();
    assert!(!lines.cut_off(), "the last line is whole");
    all
}

/// Which experts each layer used in the passes of the recording, in the order of their ends.
fn ends(recorded: &[Observation]) -> Vec<&PassEnded> {
    fn end(observation: &Observation) -> Option<&PassEnded> {
        match observation {
            Observation::PassEnded(end) => Some(end),
            _ => None,
        }
    }
    recorded.iter().filter_map(end).collect()
}

/// What `tensortop replay --print` prints about the recording in this directory.
fn printed(place: &Path) -> String {
    let output = Command::new(PROGRAM)
        .current_dir(place)
        .args(["replay", "recording", "--print"])
        .output()
        .unwrap();
    assert_eq!(str::from_utf8(&output.stderr).unwrap(), "");
    assert!(output.status.success());
    String::from_utf8(output.stdout).unwrap()
}

#[test]
#[ignore = "needs root and the engine"]
fn root_a_recording_holds_the_experts_of_every_pass() {
    let place = place("record_passes");
    let (model, server) = engine(&place);
    let recording = Recording::start(&place, &["--passes", "60", &server.pid().to_string()]);
    assert!(server.complete(&[1, 2, 3], 80).unwrap());
    let (status, said) = recording.ended();
    assert_eq!(said, "recording holds 60 passes.\n");
    assert_eq!(status.code(), Some(0));

    let recorded = recorded(&place);
    let ends = ends(&recorded);
    assert_eq!(ends.len(), 60);
    // The prompt is the first pass, and each later one computes the token that came out before.
    let mut tokens = vec![3];
    for _ in 1..80 {
        tokens.push(model.next(*tokens.last().unwrap()));
    }
    let mut compared = 0;
    for end in &ends {
        // The calls are counted from 1, in the order in which the engine made them.
        let CallNo(call) = end.call;
        if call < 2 || end.experts.len() != 6 {
            continue;
        }
        let token = tokens[usize::try_from(call).unwrap() - 1];
        for (layer, experts) in (0..).zip(&end.experts) {
            let mut known = model.experts(token, layer).to_vec();
            known.sort_unstable();
            assert_eq!(experts.seen, known, "pass {call}, layer {layer}");
        }
        compared += 1;
    }
    assert!(compared >= 50, "{compared} of 60 passes had their experts");

    let file = fs::metadata(place.join("recording")).unwrap();
    assert_eq!(file.mode() & 0o777, 0o600);
    let user = std::env::var("SUDO_UID").map_or(0, |id| id.parse().unwrap());
    assert_eq!(file.uid(), user, "it belongs to whoever has called sudo");
    assert!(printed(&place).contains("pass "));
}

#[test]
#[ignore = "needs root and the engine"]
fn root_a_recording_is_whole_however_it_ends() {
    for signal in ["INT", "TERM", "HUP"] {
        let place = place(&format!("record_{signal}"));
        let (_, server) = engine(&place);
        let recording = Recording::start(&place, &[&server.pid().to_string()]);
        assert!(server.complete(&[1, 2, 3], 40).unwrap());
        thread::sleep(Duration::from_millis(200));
        recording.signal(signal);
        let (status, said) = recording.ended();
        assert_eq!(status.code(), Some(0));
        let ends = ends(&recorded(&place)).len();
        assert_eq!(said, format!("recording holds {ends} passes.\n"));
        assert!(ends >= 30, "{ends} of 40 passes");
    }

    // The engine goes first.
    let place = place("record_engine_ends");
    let (_, server) = engine(&place);
    let pid = server.pid().to_string();
    let recording = Recording::start(&place, &[&pid]);
    assert!(server.complete(&[1, 2, 3], 40).unwrap());
    drop(server);
    let (status, said) = recording.ended();
    assert_eq!(status.code(), Some(0), "{said}");
    let all = recorded(&place);
    assert!(matches!(all.last(), Some(Observation::TargetGone { .. })));

    // An older recording is not written over.
    let (_, server) = engine(&place);
    let before = fs::read(place.join("recording")).unwrap();
    let again = Command::new(PROGRAM)
        .current_dir(&place)
        .args(["record", "-o", "recording", &server.pid().to_string()])
        .output()
        .unwrap();
    assert_eq!(again.status.code(), Some(1));
    let said = String::from_utf8(again.stderr).unwrap();
    assert!(said.starts_with("recording cannot be written: "), "{said}");
    assert_eq!(fs::read(place.join("recording")).unwrap(), before);
}

#[test]
#[ignore = "needs root and the engine"]
fn root_the_live_map_goes_on_until_a_key_ends_it() {
    let place = place("attach");
    let (_, server) = engine(&place);
    let pid = server.pid().to_string();
    let command = [PROGRAM, "attach", &pid, "--record", "recording"];
    let mut terminal = Terminal::start(&place, &command);
    wait("the screen", || terminal.shown().on_other_screen());
    assert!(server.complete(&[1, 2, 3], 40).unwrap());
    terminal.wait_for("pass 40");
    terminal.press("q");
    let ended = terminal.ended();
    assert_eq!(ended.status, "0");
    assert_eq!(ended.settings[0], ended.settings[1]);
    let left = terminal.left();
    assert!(!left.on_other_screen() && !left.cursor_hidden);
    assert_eq!(left.text().trim(), "the end", "nothing went wrong");
    assert!(ends(&recorded(&place)).len() >= 30);
    assert!(printed(&place).contains("pass 40"));
    // The engine has not noticed anything.
    assert!(server.complete(&[1, 2, 3], 5).unwrap());
}

/// The file cannot grow beyond a limit, as on a full disk. The map goes on, and says at once that
/// the recording does not.
#[test]
#[ignore = "needs root and the engine"]
fn root_a_recording_that_ends_early_is_named_on_the_screen() {
    let place = place("attach_limit");
    let (_, server) = engine(&place);
    let pid = server.pid().to_string();
    // The shell counts in blocks of 512 bytes. Without the first command the kernel would end the
    // program.
    let limited = r#"trap "" XFSZ; ulimit -f 4; exec "$@""#;
    let command = ["sh", "-c", limited, "sh", PROGRAM, "attach", &pid];
    let mut terminal =
        Terminal::start(&place, &[&command[..], &["--record", "recording"]].concat());
    wait("the screen", || terminal.shown().on_other_screen());
    assert!(server.complete(&[1, 2, 3], 200).unwrap());
    terminal.wait_for("The recording broke off: File too large. The map goes on without it.");
    terminal.wait_for("pass 200");
    terminal.press("q");
    let ended = terminal.ended();
    assert_eq!(ended.status, "1");
    let left = terminal.left().text();
    assert!(
        left.contains("The recording broke off: File too large."),
        "{left}"
    );
    assert_eq!(
        fs::metadata(place.join("recording")).unwrap().len(),
        4 * 512
    );
}

#[test]
#[ignore = "needs root and the engine"]
fn root_several_engines_are_listed() {
    let place = place("several");
    let (_, one) = engine(&place);
    let (_, two) = engine(&place);
    let output = Command::new(PROGRAM)
        .args(["record", "--out", "none"])
        .current_dir(&place)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    let said = String::from_utf8(output.stderr).unwrap();
    for server in [one, two] {
        let line = format!("  {}  llama-server  ", server.pid());
        assert!(said.contains(&line), "{line:?} in {said}");
    }
    let last = "Several engines run, and these are they. Name one of them by its number.\n";
    assert!(said.ends_with(last), "{said}");
    assert!(!place.join("none").exists(), "no file without an engine");
}
