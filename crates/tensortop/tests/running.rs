//! The program and a running engine.

// The setting that lets a test unwrap knows only functions that are marked as tests. The helpers
// here run in tests alone.
#![allow(clippy::unwrap_used, clippy::expect_used)]

// Every program of tests uses another part of it.
#[allow(dead_code)]
mod pty;

use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::Path;
use std::process::{Child, ChildStderr, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, SystemTime};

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

/// So many passes are asked for, and so many of them at least have an end. That of the first ones is
/// not seen: only the first call says where the probe for it belongs, and this model is so small that
/// a dozen passes are over until it is there, more on a busy machine.
const PASSES: usize = 100;
const WITH_AN_END: usize = 50;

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
        assert!(server.complete(&[1, 2, 3], PASSES).unwrap());
        thread::sleep(Duration::from_millis(200));
        recording.signal(signal);
        let (status, said) = recording.ended();
        assert_eq!(status.code(), Some(0));
        let ends = ends(&recorded(&place)).len();
        assert_eq!(said, format!("recording holds {ends} passes.\n"));
        assert!(ends >= WITH_AN_END, "{ends} of {PASSES} passes");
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
    assert!(server.complete(&[1, 2, 3], PASSES).unwrap());
    let last = format!("pass {PASSES}");
    terminal.wait_for(&last);
    terminal.press("q");
    let ended = terminal.ended();
    assert_eq!(ended.status, "0");
    assert_eq!(ended.settings[0], ended.settings[1]);
    let left = terminal.left();
    assert!(!left.on_other_screen() && !left.cursor_hidden);
    assert_eq!(left.text().trim(), "the end", "nothing went wrong");
    assert!(ends(&recorded(&place)).len() >= WITH_AN_END);
    assert!(printed(&place).contains(&last));
    // The engine has not noticed anything.
    assert!(server.complete(&[1, 2, 3], 5).unwrap());
}

/// The code of the engine that lies in its memory otherwise than in its files. A probe is a changed
/// byte in it.
fn changed_code(pid: u32) -> Vec<String> {
    let maps = fs::read_to_string(format!("/proc/{pid}/maps")).unwrap();
    let memory = File::open(format!("/proc/{pid}/mem")).unwrap();
    let number = |text: &str| u64::from_str_radix(text, 16).unwrap();
    let mut changed = Vec::new();
    let mut compared = 0;
    for line in maps.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        let [place, rights, offset, _, _, path] = parts[..] else {
            continue;
        };
        if !rights.contains('x') || !path.contains("ggml") {
            continue;
        }
        let (start, end) = place.split_once('-').unwrap();
        let bytes = usize::try_from(number(end) - number(start)).unwrap();
        let (mut there, mut here) = (vec![0; bytes], vec![0; bytes]);
        memory.read_exact_at(&mut there, number(start)).unwrap();
        // The last page of the memory goes on behind the end of the file.
        let of_file = File::open(path).unwrap();
        let bytes = of_file.read_at(&mut here, number(offset)).unwrap();
        compared += 1;
        for at in (0..bytes).filter(|at| there[*at] != here[*at]) {
            changed.push(format!("{path} at {at:#x}: {:#x}", there[at]));
        }
    }
    assert!(compared >= 2, "{compared} libraries of the engine compared");
    changed
}

/// How often the kernel has given up taking a probe away, since it was started or since its log has
/// been emptied.
fn probes_left_behind() -> usize {
    let log = Command::new("dmesg").output().unwrap();
    assert!(log.status.success());
    let log = String::from_utf8_lossy(&log.stdout).into_owned();
    log.matches("leaking uprobe").count()
}

/// Numbers below a limit, in no order that means anything.
struct Dice(u64);

impl Dice {
    fn new() -> Dice {
        let now = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH);
        Dice(now.unwrap().as_nanos() as u64 | 1)
    }

    /// The well-known generator of Marsaglia with the shifts 13, 7 and 17.
    fn below(&mut self, limit: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % limit
    }

    fn wait_up_to(&mut self, milliseconds: u64) -> String {
        let time = Duration::from_micros(self.below(milliseconds * 1000));
        thread::sleep(time);
        format!("{time:?}")
    }
}

/// Waits until this process is gone, whoever its parent is now. While a process ends, its program is
/// gone already and its probes are not.
fn gone(pid: &str) {
    wait("the end of the program", || {
        !Path::new("/proc").join(pid).exists()
    });
}

/// A probe that stays costs the engine time until it ends, and the kernel leaves one behind when the
/// program ends while it takes its probes away. So the program is asked to end at any moment: before
/// it has attached, while it does, while it follows the engine, and once more while it leaves.
/// `sudo` does the last when a terminal is closed.
#[test]
#[ignore = "needs root and the engine"]
fn root_no_probe_stays_however_and_whenever_the_program_ends() {
    let place = place("leave");
    let (_, server) = engine(&place);
    let pid = server.pid().to_string();
    let (before, over) = (probes_left_behind(), AtomicBool::new(false));
    let mut dice = Dice::new();
    let mut wrong = Vec::new();
    thread::scope(|scope| {
        scope.spawn(|| {
            while !over.load(Ordering::Relaxed) {
                server.complete(&[1, 2, 3], 200).unwrap();
            }
        });
        // Three times each way with each signal.
        for round in 0..45 {
            let place = self::place("leave_once");
            let name = ["HUP", "TERM", "INT"][round % 3];
            let what = match round / 3 % 5 {
                0 => {
                    // Without a terminal, into a file.
                    let mut program = Command::new(PROGRAM)
                        .current_dir(&place)
                        .args(["record", "--out", "recording", &pid])
                        .stdin(Stdio::null())
                        .stderr(Stdio::null())
                        .spawn()
                        .unwrap();
                    let first = dice.wait_up_to(600);
                    let own = program.id().to_string();
                    let signal = |name| Command::new("kill").args(["-s", name, &own]).status();
                    signal(name).unwrap();
                    let second = dice.wait_up_to(100);
                    signal("TERM").unwrap();
                    program.wait().unwrap();
                    format!("record, {name} after {first}, TERM {second} later")
                }
                way => {
                    let mut terminal = Terminal::start(&place, &[PROGRAM, "attach", &pid]);
                    let own = terminal.pid();
                    let first = dice.wait_up_to(900);
                    let what = match way {
                        1 => {
                            terminal.signal(name);
                            format!("{name} after {first}")
                        }
                        2 => {
                            terminal.signal(name);
                            let second = dice.wait_up_to(100);
                            terminal.signal("TERM");
                            format!("{name} after {first}, TERM {second} later")
                        }
                        3 => {
                            terminal.press("q");
                            let second = dice.wait_up_to(300);
                            terminal.signal(name);
                            format!("q after {first}, {name} {second} later")
                        }
                        _ => {
                            terminal.close();
                            format!("its terminal closed after {first}")
                        }
                    };
                    gone(&own);
                    format!("attach, {what}")
                }
            };
            let changed = changed_code(server.pid());
            if !changed.is_empty() {
                wrong.push(format!("round {round}, {what}: {}", changed.join(", ")));
                break;
            }
        }
        over.store(true, Ordering::Relaxed);
    });
    assert_eq!(wrong, [""; 0]);
    assert_eq!(probes_left_behind(), before, "the kernel log says so");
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

/// What the program prints about the engines, without the help that follows.
fn listed(command: &mut Command) -> String {
    let output = command.output().unwrap();
    assert_eq!(str::from_utf8(&output.stderr).unwrap(), "");
    assert!(output.status.success());
    let printed = String::from_utf8(output.stdout).unwrap();
    let (list, help) = printed.split_once("\nShows which tensors").unwrap();
    assert!(help.contains("Commands:"));
    list.to_owned()
}

/// Whether a list names this engine, with its model. The list can hold other engines too, which have
/// nothing to do with the test, and its columns are as wide as they need.
fn names(list: &str, pid: u32) -> bool {
    let line = format!("{pid} llama-server 3.0 MiB routed-6.gguf");
    let mut lines = list.lines();
    lines.any(|words| words.split_whitespace().eq(line.split(' ')))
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
    let list = listed(&mut Command::new(PROGRAM));
    for server in [one, two] {
        assert!(names(&said, server.pid()), "{said}");
        assert!(names(&list, server.pid()), "{list}");
    }
    let last = "Several engines run, and these are they. Name one of them by its number.\n";
    assert!(said.ends_with(last), "{said}");
    assert!(!place.join("none").exists(), "no file without an engine");
    assert!(list.ends_with("to follow the first of them.\n"), "{list}");

    // As in a container.
    let without_rights = ["--inh-caps=-all", "--bounding-set=-all", PROGRAM];
    let list = listed(Command::new("setpriv").args(without_rights));
    assert!(
        list.contains("closed to tensortop, although it runs as root"),
        "{list}"
    );
}

#[test]
#[ignore = "needs the engine"]
fn engine_of_our_own_is_listed_without_root() {
    let is_root = fs::metadata("/proc/self").unwrap().uid() == 0;
    assert!(!is_root, "this is what somebody sees who is not root");
    let place = place("own");
    let (_, server) = engine(&place);
    let pid = server.pid().to_string();
    let list = listed(&mut Command::new(PROGRAM));
    assert!(names(&list, server.pid()), "{list}");
    assert!(list.contains("shown to root only"), "{list}");

    let output = Command::new(PROGRAM)
        .args(["record", "--out", "none", &pid])
        .current_dir(&place)
        .output()
        .unwrap();
    let why = format!(
        "tensortop cannot follow process {pid}: \
         only root may look into it, so start tensortop with sudo.\n"
    );
    assert_eq!(str::from_utf8(&output.stderr).unwrap(), why);
}

/// What `tensortop doctor` says about the sources, line by line.
fn diagnosis(command: &mut Command) -> Vec<String> {
    let output = command.output().unwrap();
    assert_eq!(str::from_utf8(&output.stderr).unwrap(), "");
    assert!(output.status.success());
    let printed = String::from_utf8(output.stdout).unwrap();
    let sources = printed.split("\n\n").nth(1).unwrap();
    sources.lines().map(str::to_owned).collect()
}

#[test]
#[ignore = "needs root"]
fn root_the_doctor_names_what_is_missing() {
    let last = "  touched       missing: tensortop cannot look at this yet.";
    let lines = diagnosis(Command::new(PROGRAM).arg("doctor"));
    let works = [
        "  used tensors  works",
        "  used experts  works",
        "  in RAM        works",
        "  from disk     works",
        last,
    ];
    assert_eq!(lines, works);

    // The events of the page cache are listed in two places. Only this one process sees both empty.
    let hide = "for place in /sys/kernel/tracing /sys/kernel/debug; do \
                [ ! -d $place ] || mount -t tmpfs none $place || exit; done; exec \"$0\" doctor";
    let hidden = ["--mount", "sh", "-c", hide, PROGRAM];
    let lines = diagnosis(Command::new("unshare").args(hidden));
    assert_eq!(
        lines[..2],
        works[..2],
        "one source fails without the others"
    );
    let ram = "  in RAM        missing: the kernel refused a probe on the page cache: ";
    assert!(lines[2].starts_with(ram), "{lines:?}");
    let end = ["  from disk     missing for the same reason.", last];
    assert_eq!(lines[lines.len() - 2..], end);

    // As in a container.
    let without_rights = ["--inh-caps=-all", "--bounding-set=-all", PROGRAM, "doctor"];
    let lines = diagnosis(Command::new("setpriv").args(without_rights));
    let first = "  used tensors  missing: root has fewer rights here than that takes.";
    assert_eq!(lines[0], first);
}
