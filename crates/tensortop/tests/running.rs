//! The program and a running engine.

// The setting that lets a test unwrap knows only functions that are marked as tests. The helpers
// here run in tests alone.
#![allow(clippy::unwrap_used, clippy::expect_used)]

// Every program of tests uses another part of it.
#[allow(dead_code)]
mod pty;

use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read};
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::thread;
use std::time::{Duration, Instant, SystemTime};

use pty::{PATIENCE, Terminal, place, wait};
use rustix::pipe::fcntl_setpipe_size;
use tt_fixtures::{Routed, Server, routed};
use tt_model::Tensor;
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
    /// Every line that it says, until it ends.
    said: Receiver<String>,
}

impl Recording {
    fn start(place: &Path, arguments: &[&str]) -> Recording {
        let (recording, before) = Recording::by(&mut Command::new(PROGRAM), place, arguments);
        assert_eq!(before, "");
        recording
    }

    /// Through a command that starts it. The answer is also what was said before it began.
    fn by(command: &mut Command, place: &Path, arguments: &[&str]) -> (Recording, String) {
        let mut program = command
            .current_dir(place)
            .args([&["record", "--out", "recording"], arguments].concat())
            .stdin(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let lines = BufReader::new(program.stderr.take().unwrap()).lines();
        let (to_here, said) = channel();
        // Nobody listens any more when the test has failed.
        thread::spawn(move || {
            lines
                .map_while(Result::ok)
                .try_for_each(|line| to_here.send(line))
        });
        let recording = Recording { program, said };
        let mut before = String::new();
        while let Some(line) = recording.line() {
            if line.starts_with("Recording process ") {
                return (recording, before);
            }
            before += &(line + "\n");
        }
        panic!("it has not begun: {before}");
    }

    /// The next line that it says. None when it has ended.
    fn line(&self) -> Option<String> {
        match self.said.recv_timeout(PATIENCE) {
            Ok(line) => Some(line),
            Err(RecvTimeoutError::Disconnected) => None,
            Err(RecvTimeoutError::Timeout) => panic!("it goes on and says nothing"),
        }
    }

    fn signal(&self, signal: &str) {
        let pid = self.program.id().to_string();
        let sent = Command::new("kill").args(["-s", signal, &pid]).status();
        assert!(sent.unwrap().success());
    }

    /// Waits for its end. The answer is what it has said since the beginning.
    fn ended(mut self) -> (ExitStatus, String) {
        let mut said = String::new();
        while let Some(line) = self.line() {
            said += &(line + "\n");
        }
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
    let pid = server.pid().to_string();
    let recording = Recording::start(&place, &["--passes", "60", "--text", &pid]);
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
        assert_eq!(end.text, Some(format!("tok_{token}")), "pass {call}");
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
    let shown = printed(&place);
    assert!(shown.contains("pass "));
    // A recording holds all that it takes to show it.
    fs::remove_file(&model.file).unwrap();
    assert_eq!(printed(&place), shown);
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

    // The engine goes first. That is no mistake, unless more passes were asked for.
    let asked = ["--passes", "1000"];
    let last = "The engine ended before pass 1000.\n";
    for (name, options, status, last) in [
        ("record_engine_ends", &[][..], 0, ""),
        ("record_engine_ends_early", &asked, 1, last),
    ] {
        let place = place(name);
        let (_, server) = engine(&place);
        let pid = server.pid().to_string();
        let recording = Recording::start(&place, &[options, &[&pid]].concat());
        assert!(server.complete(&[1, 2, 3], 40).unwrap());
        drop(server);
        let (ended, said) = recording.ended();
        assert_eq!(ended.code(), Some(status), "{said}");
        let all = recorded(&place);
        let ends = ends(&all).len();
        assert_eq!(said, format!("recording holds {ends} passes.\n{last}"));
        assert!(matches!(all.last(), Some(Observation::TargetGone { .. })));
    }

    // An older recording is not written over.
    let place = place("record_again");
    let (_, server) = engine(&place);
    fs::write(place.join("recording"), "an older one").unwrap();
    let again = Command::new(PROGRAM)
        .current_dir(&place)
        .args(["record", "-o", "recording", &server.pid().to_string()])
        .output()
        .unwrap();
    assert_eq!(again.status.code(), Some(1));
    let said = String::from_utf8(again.stderr).unwrap();
    let why = "there is a file of this name already";
    assert_eq!(said, format!("recording cannot be written: {why}.\n"));
    let after = fs::read(place.join("recording")).unwrap();
    assert_eq!(after, b"an older one");
}

/// As on a disk that knows no owners. There the kernel refuses it in the same way.
#[test]
#[ignore = "needs root and the engine"]
fn root_a_recording_begins_also_when_it_cannot_be_given_to_the_user() {
    let place = place("record_no_owner");
    let (_, server) = engine(&place);
    let mut command = Command::new("setpriv");
    command.args(["--bounding-set=-chown", PROGRAM]);
    command.env("SUDO_UID", "1234").env("SUDO_GID", "1234");
    let pid = server.pid().to_string();
    let (recording, before) = Recording::by(&mut command, &place, &["--passes", "1", &pid]);
    let refused = "recording cannot be given to you: Operation not permitted.\n";
    assert_eq!(before, refused);
    assert!(server.complete(&[1, 2, 3], PASSES).unwrap());
    let (status, said) = recording.ended();
    assert_eq!(
        (status.code(), &*said),
        (Some(0), "recording holds 1 pass.\n")
    );
    assert_eq!(ends(&recorded(&place)).len(), 1);
    let file = fs::metadata(place.join("recording")).unwrap();
    assert_eq!((file.uid(), file.mode() & 0o777), (0, 0o600));
}

/// Everything may be looked at, and no program may be loaded.
#[test]
#[ignore = "needs root and the engine"]
fn root_a_recording_that_cannot_begin_leaves_no_file() {
    let place = place("cannot_begin");
    let (_, server) = engine(&place);
    let output = Command::new("setpriv")
        .args(["--bounding-set=-bpf,-perfmon,-sys_admin", PROGRAM])
        .args(["record", "--out", "recording", &server.pid().to_string()])
        .current_dir(&place)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    let said = String::from_utf8(output.stderr).unwrap();
    assert!(said.contains("root has fewer rights here"), "{said}");
    assert!(!place.join("recording").exists());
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

/// A server that has the models `routed-5` and `routed-6`, and room for so many engines at a time.
struct Router(Server);

impl Router {
    fn start(place: &Path, room: &str) -> Router {
        let models = place.join("models");
        fs::create_dir(&models).unwrap();
        for layers in [5, 6] {
            routed(&models, layers).unwrap();
        }
        Router(Server::start_router(&models, &["--models-max", room]).unwrap())
    }

    fn pid(&self) -> String {
        self.0.pid().to_string()
    }

    fn ask(&self, model: &str, tokens: usize) {
        let answers = self.0.complete_with(model, &[1, 2, 3], tokens);
        assert!(answers.unwrap());
    }
}

/// A router starts an engine for every model and ends it when it needs the room for another one. The map
/// goes from one to the next, but not while somebody looks at a pass.
#[test]
#[ignore = "needs root and the engine"]
fn root_the_map_goes_on_with_the_next_engine_of_a_router() {
    let place = place("router");
    let router = Router::start(&place, "1");
    let pid = router.pid();
    let command = [PROGRAM, "attach", &pid, "--record", "recording"];
    let mut terminal = Terminal::start(&place, &command);
    terminal.wait_for("llama-server has no model loaded. Ask it something and the map appears.");
    // It computes for so long that somebody can press a key meanwhile.
    thread::scope(|scope| {
        scope.spawn(|| router.ask("routed-5", 1500));
        terminal.wait_for("routed-5");
        terminal.wait_for(" tokens/s ");
        terminal.press(" ");
        terminal.wait_for("PAUSED");
    });
    thread::scope(|scope| {
        scope.spawn(|| router.ask("routed-6", 1500));
        terminal.wait_for("Another engine has come. Press End to see it.");
        assert!(terminal.shown().text().contains("routed-5"));
        terminal.press("\u{1b}[F");
        terminal.wait_for("routed-6");
        terminal.wait_for(" tokens/s ");
    });
    drop(router);
    terminal.wait_for("The engine ended after ");
    // The router itself has ended, so nothing can come after it.
    terminal.wait_for("You can go back");
    terminal.press("q");
    assert_eq!(terminal.ended().status, "0");

    let starts = recorded(&place).into_iter().filter_map(|told| match told {
        Observation::Start(start) => start.target,
        _ => None,
    });
    let pids: Vec<u32> = starts.map(|target| target.pid).collect();
    assert!(pids.len() == 3 && pids[0].to_string() == pid, "{pids:?}");
    assert!(printed(&place).contains("routed-6"));
}

/// With room for two of them no engine has to end. The one before keeps its model and does nothing, so the
/// map leaves it, and it comes back as soon as that one works again.
#[test]
#[ignore = "needs root and the engine"]
fn root_the_map_goes_where_the_work_is() {
    let place = place("two_at_a_time");
    let router = Router::start(&place, "2");
    let mut terminal = Terminal::start(&place, &[PROGRAM, "attach", &router.pid()]);
    terminal.wait_for("llama-server has no model loaded.");
    for model in ["routed-5", "routed-6", "routed-5"] {
        thread::scope(|scope| {
            scope.spawn(|| router.ask(model, 3000));
            terminal.wait_for(model);
            terminal.wait_for(" tokens/s ");
        });
    }
    terminal.press("q");
    assert_eq!(terminal.ended().status, "0");
}

/// The recording ends after 100 passes. The first engine runs at most 80 of them, because the request
/// that starts it finishes before tensortop is attached. The second engine has to run the rest.
#[test]
#[ignore = "needs root and the engine"]
fn root_a_recording_holds_the_engines_of_a_router_one_after_the_other() {
    let place = place("recorded_router");
    let router = Router::start(&place, "1");
    let recording = Recording::start(&place, &["--text", "--passes", "100", &router.pid()]);
    let none = "No model was found in it so far. One that it loads is recorded.";
    assert_eq!(recording.line().unwrap(), none);
    let mut children = Vec::new();
    for model in ["routed-5", "routed-6"] {
        router.ask(model, 1);
        let line = recording.line().unwrap();
        let (process, rest) = line.split_once(", and ").unwrap();
        assert_eq!(rest, "from here on that one is recorded.");
        let pid = process.strip_prefix("The work has gone to process ");
        let pid = pid.unwrap();
        children.push(pid.parse::<u32>().unwrap());
        router.ask(model, 80);
    }
    let (status, said) = recording.ended();
    let expected = ("recording holds 100 passes.\n", Some(0));
    assert_eq!((&*said, status.code()), expected);

    // Each with its number, how many passes it has, and how many of those with their words.
    let mut engines: Vec<(u32, usize, usize)> = Vec::new();
    for told in recorded(&place) {
        match told {
            Observation::Start(start) => engines.push((start.target.unwrap().pid, 0, 0)),
            Observation::PassEnded(pass) => {
                let (_, passes, with_words) = engines.last_mut().unwrap();
                *passes += 1;
                *with_words += usize::from(pass.text.is_some());
            }
            _ => {}
        }
    }
    let expected = [router.0.pid(), children[0], children[1]];
    assert_eq!(engines.iter().map(|of| of.0).collect::<Vec<_>>(), expected);
    assert_eq!(engines.iter().map(|of| of.1).sum::<usize>(), 100);
    let [of_router, of_children @ ..] = &engines[..] else {
        unreachable!();
    };
    assert_eq!(of_router.1, 0);
    assert!(of_children.iter().all(|of| of.2 >= 20), "{engines:?}");

    // Somebody ends a recording while the router has no engine. That is no failure.
    let again = || {
        fs::remove_file(place.join("recording")).unwrap();
        Recording::start(&place, &["--passes", "1000", &router.pid()])
    };
    let recording = again();
    assert!(router.0.unload("routed-6").unwrap());
    let child = format!("/proc/{}", children[1]);
    wait("its end", || !Path::new(&child).exists());
    thread::sleep(Duration::from_millis(500));
    recording.signal("INT");
    assert_eq!(recording.ended().0.code(), Some(0));

    // It is one when the router itself ends before there are enough passes.
    let recording = again();
    router.ask("routed-5", 80);
    drop(router);
    let (status, said) = recording.ended();
    assert_eq!(status.code(), Some(1), "{said}");
    assert!(
        said.ends_with("The engine ended before pass 1000.\n"),
        "{said}"
    );
}

/// The process that is named by its number runs no engine, but starts one later. Here that is the
/// program of this test.
#[test]
#[ignore = "needs root and the engine"]
fn root_a_recording_begins_when_the_process_has_started_an_engine() {
    let place = place("starts_later");
    let own = std::process::id().to_string();
    let (recording, before, server) = thread::scope(|scope| {
        let server = scope.spawn(|| {
            thread::sleep(Duration::from_millis(500));
            engine(&place).1
        });
        let arguments = ["--passes", "60", &own];
        let (recording, before) = Recording::by(&mut Command::new(PROGRAM), &place, &arguments);
        (recording, before, server.join().unwrap())
    });
    let waits = " has no model loaded. tensortop waits until it has one.\n";
    assert!(before.ends_with(waits), "{before}");
    assert!(server.complete(&[1, 2, 3], 80).unwrap());
    let (status, said) = recording.ended();
    assert_eq!(
        (&*said, status.code()),
        ("recording holds 60 passes.\n", Some(0))
    );
}

/// Whoever names an engine by its name can start it again, and the map goes on. A recording ends with the
/// last one that has the name.
#[test]
#[ignore = "needs root and the engine"]
fn root_an_engine_that_was_named_can_be_started_again() {
    let place = place("started_again");
    let model = routed(&place, 6).unwrap();
    let name = format!("llama-server-{}", std::process::id());
    let with_model = ["-m", model.file.to_str().unwrap()];
    let server = || Server::start_called(&name, &with_model).unwrap();
    let first = server();
    let recording = Recording::start(&place, &[&name]);
    let mut terminal = Terminal::start(&place, &[PROGRAM, "attach", &name]);
    wait("the screen", || terminal.shown().on_other_screen());
    assert!(first.complete(&[1, 2, 3], PASSES).unwrap());
    terminal.wait_for(&format!("pass {PASSES}"));
    drop(first);
    let next =
        format!("The engine ended after {PASSES} passes. The map goes on with the next one.");
    terminal.wait_for(&next);
    let (status, _) = recording.ended();
    assert_eq!(status.code(), Some(0));

    let second = server();
    wait("the second one", || {
        assert!(second.complete(&[1, 2, 3], 20).unwrap());
        terminal.shown().text().contains("LIVE")
    });
    let third = server();
    for server in [&third, &second] {
        server.busy_during(|| terminal.wait_for(&server.pid().to_string()));
    }
    terminal.press("q");
    assert_eq!(terminal.ended().status, "0");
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
    let before = probes_left_behind();
    let mut dice = Dice::new();
    let mut wrong = Vec::new();
    server.busy_during(|| {
        // Three times each way with each signal.
        for round in 0..54 {
            let place = self::place("leave_once");
            let name = ["HUP", "TERM", "INT"][round % 3];
            let what = match round / 3 % 6 {
                way @ (0 | 1) => {
                    // Without a terminal. The second one also ends by itself.
                    let command: &[&str] = match way {
                        0 => &["record", "--out", "recording", &pid],
                        _ => &["show", &pid],
                    };
                    let mut program = Command::new(PROGRAM)
                        .current_dir(&place)
                        .args(command)
                        .stdin(Stdio::null())
                        .stdout(Stdio::null())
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
                    format!("{}, {name} after {first}, TERM {second} later", command[0])
                }
                way => {
                    let mut terminal = Terminal::start(&place, &[PROGRAM, "attach", &pid]);
                    let own = terminal.pid();
                    let first = dice.wait_up_to(900);
                    let what = match way {
                        2 => {
                            terminal.signal(name);
                            format!("{name} after {first}")
                        }
                        3 => {
                            terminal.signal(name);
                            let second = dice.wait_up_to(100);
                            terminal.signal("TERM");
                            format!("{name} after {first}, TERM {second} later")
                        }
                        4 => {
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
            let changed = server.changed_code().unwrap();
            if !changed.is_empty() {
                wrong.push(format!("round {round}, {what}: {}", changed.join(", ")));
                break;
            }
        }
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

/// What `tensortop show` prints about this engine, with one space between the words, and what it says
/// beside that. While it prints, none of its probes is left in the engine.
fn shown(server: &Server) -> (Vec<String>, String) {
    let mut program = Command::new(PROGRAM)
        .args(["show", &server.pid().to_string()])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut out = program.stdout.take().unwrap();
    // The table is longer than that, so the program waits in the middle of it until somebody reads on.
    fcntl_setpipe_size(&out, 4096).unwrap();
    let mut printed = String::new();
    out.by_ref().take(1).read_to_string(&mut printed).unwrap();
    let changed = server.changed_code().unwrap();
    let still_prints = program.try_wait().unwrap().is_none();
    out.read_to_string(&mut printed).unwrap();
    let mut said = String::new();
    let mut error = program.stderr.take().unwrap();
    error.read_to_string(&mut said).unwrap();
    assert!(program.wait().unwrap().success(), "{said}");
    assert_eq!((changed.as_slice(), still_prints), (&[][..], true));
    let words = |line: &str| line.split_whitespace().collect::<Vec<_>>().join(" ");
    (printed.lines().map(words).collect(), said)
}

const TITLES: &str = "name type bytes in RAM read from";

#[test]
#[ignore = "needs root and the engine"]
fn root_show_tells_where_the_engine_reads_each_tensor() {
    // The way of loading, and where the engine then reads its experts and everything else.
    let ways = [
        (&[][..], "converted", "file"),
        (&["--no-repack"], "file", "file"),
        (&["--load-mode", "none"], "converted", "copied"),
    ];
    for (options, of_experts, of_others) in ways {
        let place = place("show");
        let model = routed(&place, 6).unwrap();
        let server = Server::start(&model.file, options, &[]).unwrap();
        let (printed, said) = server.busy_during(|| shown(&server));
        assert_eq!(said, "");

        let file = tt_model::open(&model.file).unwrap();
        let tensors: Vec<&Tensor> = file.tensors().map(|(_, tensor)| tensor).collect();
        // Each begins at a multiple of 4096, and they fill the file from the first one on.
        let bytes = |tensor: &&Tensor| tensor.range.len_bytes();
        let filled = tensors.iter().map(bytes).map(|b| b.next_multiple_of(4096));
        let end = tensors[0].range.start + filled.sum::<u64>();
        assert_eq!(end, fs::metadata(&model.file).unwrap().len());

        let home = |tensor: &&Tensor| match tensor.name.contains("_exps.") {
            true => of_experts,
            false => of_others,
        };
        let read_from = |wanted: &str| -> u64 {
            let there = tensors.iter().filter(|tensor| home(tensor) == wanted);
            there.map(bytes).sum()
        };
        let mut homes = vec![of_others, of_experts];
        homes.dedup();
        let homes = homes
            .iter()
            .map(|home| format!("{home} {}", read_from(home)));
        // All of them are in RAM: the engine has just loaded the model, and it is small.
        let line = |tensor: &&Tensor| {
            let bytes = bytes(tensor);
            format!(
                "{} {} {bytes} {bytes} {}",
                tensor.name,
                tensor.ty,
                home(tensor)
            )
        };
        let all: u64 = tensors.iter().map(bytes).sum();
        let homes = homes.collect::<Vec<_>>().join(", ");
        let mut expected = vec![TITLES.to_owned()];
        expected.extend(tensors.iter().map(line));
        expected.push(format!("75 tensors {all} {all} {homes}"));
        assert_eq!(printed, expected, "{options:?}");
    }
}

/// Throws a file out of RAM that nobody has mapped. Pages that were just written take another try.
fn throw_out(file: &Path) {
    let output = format!("of={}", file.display());
    let drop = [
        &*output,
        "oflag=nocache",
        "conv=notrunc,fdatasync",
        "count=0",
    ];
    let count = ["--bytes", "--noheadings", "--output", "RES"];
    wait("the end of the file in RAM", || {
        let dropped = Command::new("dd").args(drop).output().unwrap();
        assert!(dropped.status.success());
        let left = Command::new("fincore").args(count).arg(file).output();
        left.unwrap().stdout.trim_ascii() == b"0"
    });
}

/// It computes nothing, so nobody learns where it reads its tensors. It does so from copies here,
/// and the file is not in RAM any more.
#[test]
#[ignore = "needs root and the engine"]
fn root_show_does_not_wait_long_for_an_idle_engine() {
    let place = place("show_idle");
    let model = routed(&place, 6).unwrap();
    let server = Server::start(&model.file, &["--load-mode", "none"], &[]).unwrap();
    throw_out(&model.file);
    let begin = Instant::now();
    let (printed, said) = shown(&server);
    let took = begin.elapsed();
    let seconds = Duration::from_secs;
    assert!((seconds(3)..seconds(10)).contains(&took), "{took:?}");
    let idle = "The engine is idle, so it is not known where it reads its tensors, and the bytes in \
                RAM are those of the file. A request while \"tensortop show\" runs tells the rest.\n";
    assert_eq!(said, idle);

    let [titles, tensors @ .., sums] = &printed[..] else {
        panic!("{printed:?}");
    };
    assert_eq!(titles, TITLES);
    assert_eq!(tensors.len(), 75);
    assert!(tensors.iter().all(|line| line.ends_with(" unknown")));
    // Whoever reads the front of the file brings some of the first tensors back.
    let (behind, _): (Vec<&String>, _) = tensors.iter().partition(|l| l.starts_with("blk.5."));
    assert_eq!(behind.len(), 12);
    assert!(
        behind.iter().all(|line| line.ends_with(" 0 unknown")),
        "{behind:?}"
    );
    assert!(sums.ends_with(" unknown 3088384"), "{sums}");
}

/// It has copied the model and closed the file, and nothing in it names the file. Such an engine looks
/// like one without a model until it computes.
#[test]
#[ignore = "needs root and the engine"]
fn root_a_model_that_nobody_finds_can_be_named() {
    let place = place("unnamed");
    let model = routed(&place, 6).unwrap();
    let server = Server::start_unnamed(&model.file, &["--load-mode", "none"]).unwrap();
    let pid = server.pid().to_string();
    let missing = "The file of the engine's model was not found. Name it with --model.\n";

    let recording = Recording::start(&place, &["--passes", "5", &pid]);
    assert!(server.complete(&[1, 2, 3], 80).unwrap());
    let (status, said) = recording.ended();
    let none = "No model was found in it so far. One that it loads is recorded.\n";
    let expected = format!("{none}recording holds 0 passes.\n{missing}");
    assert_eq!((said, status.code()), (expected, Some(1)));
    fs::remove_file(place.join("recording")).unwrap();

    let mut show = Command::new(PROGRAM);
    let output = show.args(["show", &pid]).output().unwrap();
    assert_eq!(output.status.code(), Some(1));
    let said = str::from_utf8(&output.stderr).unwrap();
    let none = "No model was found in the engine. If it has one, name the file with --model.";
    assert!(said.starts_with(none), "{said}");

    let named = ["--model", model.file.to_str().unwrap()];
    let recording = Recording::start(&place, &[&["--passes", "60", &pid], &named[..]].concat());
    assert!(server.complete(&[1, 2, 3], 80).unwrap());
    let (status, said) = recording.ended();
    assert_eq!(
        (&*said, status.code()),
        ("recording holds 60 passes.\n", Some(0))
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
    place_in(list, pid, "3.0 MiB routed-6.gguf").is_some()
}

/// The line that says this about an engine.
fn place_in(list: &str, pid: u32, about: &str) -> Option<usize> {
    let line = format!("{pid} llama-server {about}");
    let mut lines = list.lines();
    lines.position(|words| words.split_whitespace().eq(line.split(' ')))
}

#[test]
#[ignore = "needs root and the engine"]
fn root_several_engines_are_listed() {
    let place = place("several");
    let model = routed(&place, 6).unwrap();
    // It has the lowest number, and still it comes last.
    let unnamed = Server::start_unnamed(&model.file, &["--load-mode", "none"]).unwrap();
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
    for list in [&said, &list] {
        let last = place_in(list, unnamed.pid(), "no model found");
        for server in [&one, &two] {
            let place = place_in(list, server.pid(), "3.0 MiB routed-6.gguf");
            assert!(place.is_some() && place < last, "{list}");
        }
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
    let (model, server) = engine(&place);
    let unnamed = Server::start_unnamed(&model.file, &["--load-mode", "none"]).unwrap();
    let pid = server.pid().to_string();
    let list = listed(&mut Command::new(PROGRAM));
    assert!(names(&list, server.pid()), "{list}");
    let has_none = place_in(&list, unnamed.pid(), "no model found");
    assert!(has_none.is_some(), "{list}");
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
    let lines = diagnosis(Command::new(PROGRAM).arg("doctor"));
    let works = [
        "  used tensors  works",
        "  used experts  works",
        "  in RAM        works",
        "  from disk     works",
        "  touched       missing: tensortop cannot look at this yet.",
        "  text          works",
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
    let disk = "  from disk     missing for the same reason.";
    let end = [&[disk], &works[4..]].concat();
    assert_eq!(lines[lines.len() - 3..], end);

    // As in a container.
    let without_rights = ["--inh-caps=-all", "--bounding-set=-all", PROGRAM, "doctor"];
    let lines = diagnosis(Command::new("setpriv").args(without_rights));
    let first = "  used tensors  missing: root has fewer rights here than that takes.";
    assert_eq!(lines[0], first);
}
