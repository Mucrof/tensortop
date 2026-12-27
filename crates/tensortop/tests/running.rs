//! Tests of the program with a running engine.

// The clippy option that allows unwrap in tests only covers functions marked `#[test]`, not the
// helpers in this file.
#![allow(clippy::unwrap_used, clippy::expect_used)]

// Each test program only uses a part of this module.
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

/// Starts a server with a small MoE model.
fn engine(place: &Path) -> (Routed, Server) {
    let model = routed(place, 6).unwrap();
    let server = Server::start(&model.file, &[], &[]).unwrap();
    (model, server)
}

/// A running `tensortop record` that has attached to the engine.
struct Recording {
    program: Child,
    /// The lines that it prints to stderr.
    said: Receiver<String>,
}

impl Recording {
    fn start(place: &Path, arguments: &[&str]) -> Recording {
        let (recording, before) = Recording::by(&mut Command::new(PROGRAM), place, arguments);
        assert_eq!(before, "");
        recording
    }

    /// Starts the program through another command. Also returns what it printed before the
    /// recording began.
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
        // Sending fails if the test has failed and dropped the receiver.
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
        panic!("the recording did not start: {before}");
    }

    /// Returns the next line, or `None` when the program has ended.
    fn line(&self) -> Option<String> {
        match self.said.recv_timeout(PATIENCE) {
            Ok(line) => Some(line),
            Err(RecvTimeoutError::Disconnected) => None,
            Err(RecvTimeoutError::Timeout) => panic!("no output, but the program is still running"),
        }
    }

    fn signal(&self, signal: &str) {
        let pid = self.program.id().to_string();
        let sent = Command::new("kill").args(["-s", signal, &pid]).status();
        assert!(sent.unwrap().success());
    }

    /// Waits until the program has ended. Returns everything that it printed since the recording
    /// began.
    fn ended(mut self) -> (ExitStatus, String) {
        let mut said = String::new();
        while let Some(line) = self.line() {
            said += &(line + "\n");
        }
        (self.program.wait().unwrap(), said)
    }
}

/// Reads all observations from the recording in this directory.
fn recorded(place: &Path) -> Vec<Observation> {
    let mut lines = Reader::new(File::open(place.join("recording")).unwrap()).unwrap();
    let all = lines.by_ref().map(Result::unwrap).collect();
    assert!(!lines.cut_off(), "the recording is truncated");
    all
}

/// Number of passes to run, and how many of them must have a recorded end. The end of the first
/// passes is missing, because the address for that probe is only known after the first call. With
/// this tiny model a dozen passes are over by then, or more on a busy machine.
const PASSES: usize = 100;
const WITH_AN_END: usize = 50;

/// Returns the ends of all recorded passes, in the order in which they ended.
fn pass_ends(recorded: &[Observation]) -> Vec<&PassEnded> {
    fn end(observation: &Observation) -> Option<&PassEnded> {
        match observation {
            Observation::PassEnded(end) => Some(end),
            _ => None,
        }
    }
    recorded.iter().filter_map(end).collect()
}

/// Returns the output of `tensortop replay --print` for the recording in this directory.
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
fn root_recording_contains_the_experts_of_each_pass() {
    let place = place("record_passes");
    let (model, server) = engine(&place);
    let pid = server.pid().to_string();
    let recording = Recording::start(&place, &["--passes", "60", "--text", &pid]);
    assert!(server.complete(&[1, 2, 3], 80).unwrap());
    let (status, said) = recording.ended();
    assert_eq!(said, "Recorded 60 passes to recording.\n");
    assert_eq!(status.code(), Some(0));

    let recorded = recorded(&place);
    let pass_ends = pass_ends(&recorded);
    assert_eq!(pass_ends.len(), 60);
    // The prompt is the first pass. Each later pass processes the token that the previous one
    // generated.
    let mut tokens = vec![3];
    for _ in 1..80 {
        tokens.push(model.next(*tokens.last().unwrap()));
    }
    let mut compared = 0;
    for end in &pass_ends {
        // Calls are numbered from 1.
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
    assert!(
        compared >= 50,
        "only {compared} of 60 passes have expert data"
    );

    let file = fs::metadata(place.join("recording")).unwrap();
    assert_eq!(file.mode() & 0o777, 0o600);
    let user = std::env::var("SUDO_UID").map_or(0, |id| id.parse().unwrap());
    assert_eq!(
        file.uid(),
        user,
        "the file must belong to the user who ran sudo"
    );
    let shown = printed(&place);
    assert!(shown.contains("pass "));
    // The recording must not need the model file.
    fs::remove_file(&model.file).unwrap();
    assert_eq!(printed(&place), shown);
}

#[test]
#[ignore = "needs root and the engine"]
fn root_recording_is_complete_after_a_signal_or_engine_exit() {
    for signal in ["INT", "TERM", "HUP"] {
        let place = place(&format!("record_{signal}"));
        let (_, server) = engine(&place);
        let recording = Recording::start(&place, &[&server.pid().to_string()]);
        assert!(server.complete(&[1, 2, 3], PASSES).unwrap());
        thread::sleep(Duration::from_millis(200));
        recording.signal(signal);
        let (status, said) = recording.ended();
        assert_eq!(status.code(), Some(0));
        let pass_ends = pass_ends(&recorded(&place)).len();
        assert_eq!(said, format!("Recorded {pass_ends} passes to recording.\n"));
        assert!(pass_ends >= WITH_AN_END, "{pass_ends} of {PASSES} passes");
    }

    // If the engine exits first, that is only an error if more passes were requested.
    let asked = ["--passes", "1000"];
    let last = "The engine exited before pass 1000.\n";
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
        let pass_ends = pass_ends(&all).len();
        assert_eq!(
            said,
            format!("Recorded {pass_ends} passes to recording.\n{last}")
        );
        assert!(matches!(all.last(), Some(Observation::TargetGone { .. })));
    }

    // An existing recording is not overwritten.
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
    let why = "the file already exists";
    assert_eq!(said, format!("Cannot write recording: {why}.\n"));
    let after = fs::read(place.join("recording")).unwrap();
    assert_eq!(after, b"an older one");
}

/// Without CAP_CHOWN, changing the owner fails as it does on a file system without owners.
#[test]
#[ignore = "needs root and the engine"]
fn root_recording_starts_if_chown_fails() {
    let place = place("record_no_owner");
    let (_, server) = engine(&place);
    let mut command = Command::new("setpriv");
    command.args(["--bounding-set=-chown", PROGRAM]);
    command.env("SUDO_UID", "1234").env("SUDO_GID", "1234");
    let pid = server.pid().to_string();
    let (recording, before) = Recording::by(&mut command, &place, &["--passes", "1", &pid]);
    let refused = "Cannot change the owner of recording: Operation not permitted.\n";
    assert_eq!(before, refused);
    assert!(server.complete(&[1, 2, 3], PASSES).unwrap());
    let (status, said) = recording.ended();
    assert_eq!(
        (status.code(), &*said),
        (Some(0), "Recorded 1 pass to recording.\n")
    );
    assert_eq!(pass_ends(&recorded(&place)).len(), 1);
    let file = fs::metadata(place.join("recording")).unwrap();
    assert_eq!((file.uid(), file.mode() & 0o777), (0, 0o600));
}

/// Without these capabilities tensortop can inspect the engine but can't load eBPF programs.
#[test]
#[ignore = "needs root and the engine"]
fn root_failed_recording_leaves_no_file() {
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
    assert!(
        said.contains("root lacks the required capabilities"),
        "{said}"
    );
    assert!(!place.join("recording").exists());
}

#[test]
#[ignore = "needs root and the engine"]
fn root_live_map_runs_until_q_is_pressed() {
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
    assert_eq!(left.text().trim(), "the end", "unexpected output");
    assert!(pass_ends(&recorded(&place)).len() >= WITH_AN_END);
    assert!(printed(&place).contains(&last));
    // The engine still works after tensortop has detached.
    assert!(server.complete(&[1, 2, 3], 5).unwrap());
}

/// A router with the models `routed-5` and `routed-6`. `room` limits the number of running engines.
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

/// With room for one engine, the router stops the first one when the second model is needed. The
/// map switches to the new engine, except while it is paused.
#[test]
#[ignore = "needs root and the engine"]
fn root_map_continues_with_the_next_engine_of_a_router() {
    let place = place("router");
    let router = Router::start(&place, "1");
    let pid = router.pid();
    let command = [PROGRAM, "attach", &pid, "--record", "recording"];
    let mut terminal = Terminal::start(&place, &command);
    terminal.wait_for("llama-server has no model loaded. Send it a request to load one.");
    // This request runs long enough to press a key meanwhile.
    thread::scope(|scope| {
        scope.spawn(|| router.ask("routed-5", 1500));
        terminal.wait_for("routed-5");
        terminal.wait_for(" tokens/s ");
        terminal.press(" ");
        terminal.wait_for("PAUSED");
    });
    thread::scope(|scope| {
        scope.spawn(|| router.ask("routed-6", 1500));
        terminal.wait_for("Another engine is active. Press End to switch to it.");
        assert!(terminal.shown().text().contains("routed-5"));
        terminal.press("\u{1b}[F");
        terminal.wait_for("routed-6");
        terminal.wait_for(" tokens/s ");
    });
    drop(router);
    terminal.wait_for("The engine exited after ");
    // The router has exited too, so no other engine can appear.
    terminal.wait_for("are still available.");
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

/// With room for two engines, the first one keeps running but is idle. The map switches to the
/// second one, and back as soon as the first one works again.
#[test]
#[ignore = "needs root and the engine"]
fn root_map_switches_to_the_engine_that_is_working() {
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

/// The first engine contributes at most 80 of the 100 passes, because the request that starts it is
/// over before tensortop has attached. The second engine has to run the rest.
#[test]
#[ignore = "needs root and the engine"]
fn root_recording_contains_all_engines_of_a_router() {
    let place = place("recorded_router");
    let router = Router::start(&place, "1");
    let recording = Recording::start(&place, &["--text", "--passes", "100", &router.pid()]);
    let none = "No model is loaded yet. It will be recorded as soon as it is.";
    assert_eq!(recording.line().unwrap(), none);
    let mut children = Vec::new();
    for model in ["routed-5", "routed-6"] {
        router.ask(model, 1);
        let line = recording.line().unwrap();
        let pid = line.strip_prefix("Switched to process ").unwrap();
        let pid = pid.strip_suffix(", which is working now.").unwrap();
        children.push(pid.parse::<u32>().unwrap());
        router.ask(model, 80);
    }
    let (status, said) = recording.ended();
    let expected = ("Recorded 100 passes to recording.\n", Some(0));
    assert_eq!((&*said, status.code()), expected);

    // For each engine: PID, number of passes, and number of passes with text.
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

    // Stopping the recording while the router has no engine is not an error.
    let again = || {
        fs::remove_file(place.join("recording")).unwrap();
        Recording::start(&place, &["--passes", "1000", &router.pid()])
    };
    let recording = again();
    assert!(router.0.unload("routed-6").unwrap());
    let child = format!("/proc/{}", children[1]);
    wait("the engine to exit", || !Path::new(&child).exists());
    thread::sleep(Duration::from_millis(500));
    recording.signal("INT");
    assert_eq!(recording.ended().0.code(), Some(0));

    // It is an error if the router exits before enough passes were recorded.
    let recording = again();
    router.ask("routed-5", 80);
    drop(router);
    let (status, said) = recording.ended();
    assert_eq!(status.code(), Some(1), "{said}");
    assert!(
        said.ends_with("The engine exited before pass 1000.\n"),
        "{said}"
    );
}

/// The named process has no engine yet and starts one later. Here this is the test program itself.
#[test]
#[ignore = "needs root and the engine"]
fn root_recording_waits_for_the_process_to_start_an_engine() {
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
    let waits = " has no model loaded. Waiting for one.\n";
    assert!(before.ends_with(waits), "{before}");
    assert!(server.complete(&[1, 2, 3], 80).unwrap());
    let (status, said) = recording.ended();
    assert_eq!(
        (&*said, status.code()),
        ("Recorded 60 passes to recording.\n", Some(0))
    );
}

/// An engine that was selected by name can be started again, and the map continues. A recording
/// ends when no process with that name is left.
#[test]
#[ignore = "needs root and the engine"]
fn root_restarted_engine_is_traced_again_by_name() {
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
    terminal.wait_for(&format!(
        "The engine exited after {PASSES} passes. Waiting for the next one."
    ));
    let (status, _) = recording.ended();
    assert_eq!(status.code(), Some(0));

    let second = server();
    wait("the second engine", || {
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

/// Number of "leaking uprobe" messages in the kernel log. The kernel prints one when it can't
/// remove a probe.
fn probes_left_behind() -> usize {
    let log = Command::new("dmesg").output().unwrap();
    assert!(log.status.success());
    let log = String::from_utf8_lossy(&log.stdout).into_owned();
    log.matches("leaking uprobe").count()
}

/// A pseudorandom number generator.
struct Random(u64);

impl Random {
    fn new() -> Random {
        let now = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH);
        Random(now.unwrap().as_nanos() as u64 | 1)
    }

    /// Marsaglia's xorshift with the shifts 13, 7 and 17.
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

/// Waits until the process has disappeared from /proc. An exiting process has no executable any
/// more while its probes are still being removed, so checking /proc/PID/exe would be too early.
fn wait_for_exit(pid: &str) {
    wait("the end of the program", || {
        !Path::new("/proc").join(pid).exists()
    });
}

/// If the program is killed while it detaches its probes, the kernel can leave one in the engine,
/// which slows it down until it exits. This test ends the program at random times: before, during and
/// after attaching, and a second time while it is detaching. The last case happens with `sudo` when
/// a terminal is closed.
#[test]
#[ignore = "needs root and the engine"]
fn root_no_probes_remain_after_exit() {
    let place = place("leave");
    let (_, server) = engine(&place);
    let pid = server.pid().to_string();
    let before = probes_left_behind();
    let mut random = Random::new();
    let mut wrong = Vec::new();
    server.busy_during(|| {
        // Three rounds for each combination of method and signal.
        for round in 0..54 {
            let place = self::place("leave_once");
            let name = ["HUP", "TERM", "INT"][round % 3];
            let what = match round / 3 % 6 {
                way @ (0 | 1) => {
                    // Without a terminal. `show` also ends on its own.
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
                    let first = random.wait_up_to(600);
                    let own = program.id().to_string();
                    let signal = |name| Command::new("kill").args(["-s", name, &own]).status();
                    signal(name).unwrap();
                    let second = random.wait_up_to(100);
                    signal("TERM").unwrap();
                    program.wait().unwrap();
                    format!("{}, {name} after {first}, TERM {second} later", command[0])
                }
                way => {
                    let mut terminal = Terminal::start(&place, &[PROGRAM, "attach", &pid]);
                    let own = terminal.pid();
                    let first = random.wait_up_to(900);
                    let what = match way {
                        2 => {
                            terminal.signal(name);
                            format!("{name} after {first}")
                        }
                        3 => {
                            terminal.signal(name);
                            let second = random.wait_up_to(100);
                            terminal.signal("TERM");
                            format!("{name} after {first}, TERM {second} later")
                        }
                        4 => {
                            terminal.press("q");
                            let second = random.wait_up_to(300);
                            terminal.signal(name);
                            format!("q after {first}, {name} {second} later")
                        }
                        _ => {
                            terminal.close();
                            format!("its terminal closed after {first}")
                        }
                    };
                    wait_for_exit(&own);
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
    assert_eq!(
        probes_left_behind(),
        before,
        "the kernel log has new uprobe leaks"
    );
}

/// A file size limit has the same effect as a full disk. The map continues, but shows immediately
/// that the recording has failed.
#[test]
#[ignore = "needs root and the engine"]
fn root_write_errors_of_the_recording_are_shown_on_the_map() {
    let place = place("attach_limit");
    let (_, server) = engine(&place);
    let pid = server.pid().to_string();
    // `ulimit -f` counts blocks of 512 bytes. Without the trap, SIGXFSZ would kill the program.
    let limited = r#"trap "" XFSZ; ulimit -f 4; exec "$@""#;
    let command = ["sh", "-c", limited, "sh", PROGRAM, "attach", &pid];
    let mut terminal =
        Terminal::start(&place, &[&command[..], &["--record", "recording"]].concat());
    wait("the screen", || terminal.shown().on_other_screen());
    assert!(server.complete(&[1, 2, 3], 200).unwrap());
    terminal.wait_for("The recording has stopped: File too large. The map continues.");
    terminal.wait_for("pass 200");
    terminal.press("q");
    let ended = terminal.ended();
    assert_eq!(ended.status, "1");
    let left = terminal.left().text();
    assert!(
        left.contains("The recording has stopped: File too large."),
        "{left}"
    );
    assert_eq!(
        fs::metadata(place.join("recording")).unwrap().len(),
        4 * 512
    );
}

/// Returns the output of `tensortop show` with single spaces between the columns, and its messages.
/// Also checks that the probes are already detached while it prints.
fn shown(server: &Server) -> (Vec<String>, String) {
    let mut program = Command::new(PROGRAM)
        .args(["show", &server.pid().to_string()])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut out = program.stdout.take().unwrap();
    // The table is larger than the pipe, so the program blocks until the test reads the rest.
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
fn root_show_prints_the_same_table_for_idle_and_busy_engines() {
    // Load options, and the resulting location of the expert tensors and of the other tensors.
    let ways = [
        (&[][..], "repacked", "file"),
        (&["--no-repack"], "file", "file"),
        (&["--load-mode", "none"], "repacked", "copied"),
    ];
    for (options, of_experts, of_others) in ways {
        let place = place("show");
        let model = routed(&place, 6).unwrap();
        let server = Server::start(&model.file, options, &[]).unwrap();
        if options.contains(&"none") {
            // The engine only uses its copies now, so the page cache of the file must not matter.
            evict_from_page_cache(&model.file);
        }
        let begin = Instant::now();
        let idle = shown(&server);
        let took = begin.elapsed();
        assert!(took < Duration::from_secs(2), "{took:?}");
        let (printed, said) = server.busy_during(|| shown(&server));
        assert_eq!(said, "");
        assert_eq!(idle, (printed.clone(), said));

        let file = tt_model::open(&model.file).unwrap();
        let tensors: Vec<&Tensor> = file.tensors().map(|(_, tensor)| tensor).collect();
        // Each tensor starts at a multiple of 4096, and together they fill the file up to its end.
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
        // Everything is in RAM, because the engine has just loaded the model and it is small.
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

/// Evicts a file that is not mapped from the page cache. Pages that were just written may need a
/// retry.
fn evict_from_page_cache(file: &Path) {
    let output = format!("of={}", file.display());
    let drop = [
        &*output,
        "oflag=nocache",
        "conv=notrunc,fdatasync",
        "count=0",
    ];
    let count = ["--bytes", "--noheadings", "--output", "RES"];
    wait("the file to be evicted", || {
        let dropped = Command::new("dd").args(drop).output().unwrap();
        assert!(dropped.status.success());
        let left = Command::new("fincore").args(count).arg(file).output();
        left.unwrap().stdout.trim_ascii() == b"0"
    });
}

/// With `--load-mode none` the engine has copied the model and closed the file. Until the first
/// pass it looks like an engine without a model.
#[test]
#[ignore = "needs root and the engine"]
fn root_model_file_can_be_passed_if_not_detected() {
    let place = place("unnamed");
    let model = routed(&place, 6).unwrap();
    let server = Server::start_unnamed(&model.file, &["--load-mode", "none"]).unwrap();
    let pid = server.pid().to_string();
    let missing = "The model file was not found. Pass its path with --model.\n";

    let recording = Recording::start(&place, &["--passes", "5", &pid]);
    assert!(server.complete(&[1, 2, 3], 80).unwrap());
    let (status, said) = recording.ended();
    let none = "No model is loaded yet. It will be recorded as soon as it is.\n";
    let expected = format!("{none}Recorded 0 passes to recording.\n{missing}");
    assert_eq!((said, status.code()), (expected, Some(1)));
    fs::remove_file(place.join("recording")).unwrap();

    let mut show = Command::new(PROGRAM);
    let output = show.args(["show", &pid]).output().unwrap();
    assert_eq!(output.status.code(), Some(1));
    let said = str::from_utf8(&output.stderr).unwrap();
    let none = "No model was found in the engine. If it has one, pass its path with --model.";
    assert!(said.starts_with(none), "{said}");

    let named = ["--model", model.file.to_str().unwrap()];
    let recording = Recording::start(&place, &[&["--passes", "60", &pid], &named[..]].concat());
    assert!(server.complete(&[1, 2, 3], 80).unwrap());
    let (status, said) = recording.ended();
    assert_eq!(
        (&*said, status.code()),
        ("Recorded 60 passes to recording.\n", Some(0))
    );
}

/// Returns the list of engines that the program prints, without the help below it.
fn listed(command: &mut Command) -> String {
    let output = command.output().unwrap();
    assert_eq!(str::from_utf8(&output.stderr).unwrap(), "");
    assert!(output.status.success());
    let printed = String::from_utf8(output.stdout).unwrap();
    let (list, help) = printed.split_once("\nShows which tensors").unwrap();
    assert!(help.contains("Commands:"));
    list.to_owned()
}

/// Whether the list contains this engine with its model. Other engines may be running on the
/// machine, and the column widths depend on them.
fn lists_engine(list: &str, pid: u32) -> bool {
    line_of(list, pid, "3.0 MiB routed-6.gguf").is_some()
}

/// Finds the line of an engine with this description.
fn line_of(list: &str, pid: u32, about: &str) -> Option<usize> {
    let line = format!("{pid} llama-server {about}");
    let mut lines = list.lines();
    lines.position(|words| words.split_whitespace().eq(line.split(' ')))
}

#[test]
#[ignore = "needs root and the engine"]
fn root_multiple_engines_are_listed() {
    let place = place("several");
    let model = routed(&place, 6).unwrap();
    // Has the lowest PID, but must be listed last because it has no model.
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
        let last = line_of(list, unnamed.pid(), "no model");
        for server in [&one, &two] {
            let place = line_of(list, server.pid(), "3.0 MiB routed-6.gguf");
            assert!(place.is_some() && place < last, "{list}");
        }
    }
    let last = "Several engines are running. Select one of them by its PID.\n";
    assert!(said.ends_with(last), "{said}");
    assert!(
        !place.join("none").exists(),
        "a failed command must not create a file"
    );
    assert!(list.ends_with("to trace the first one.\n"), "{list}");

    // Without capabilities, as in a container.
    let without_rights = ["--inh-caps=-all", "--bounding-set=-all", PROGRAM];
    let list = listed(Command::new("setpriv").args(without_rights));
    assert!(list.contains("can't be inspected, even as root"), "{list}");
}

#[test]
#[ignore = "needs the engine"]
fn engine_of_the_same_user_is_listed_without_root() {
    let is_root = fs::metadata("/proc/self").unwrap().uid() == 0;
    assert!(!is_root, "run this test as a normal user");
    let place = place("own");
    let (model, server) = engine(&place);
    let unnamed = Server::start_unnamed(&model.file, &["--load-mode", "none"]).unwrap();
    let pid = server.pid().to_string();
    let list = listed(&mut Command::new(PROGRAM));
    assert!(lists_engine(&list, server.pid()), "{list}");
    let has_none = line_of(&list, unnamed.pid(), "no model");
    assert!(has_none.is_some(), "{list}");
    assert!(
        list.contains("to include the engines of other users"),
        "{list}"
    );

    let output = Command::new(PROGRAM)
        .args(["record", "--out", "none", &pid])
        .current_dir(&place)
        .output()
        .unwrap();
    let why =
        format!("Cannot attach to process {pid}: root is required, run tensortop with sudo.\n");
    assert_eq!(str::from_utf8(&output.stderr).unwrap(), why);
}

/// Returns the lines about the data sources that `tensortop doctor` prints.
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
fn root_doctor_reports_missing_sources() {
    let lines = diagnosis(Command::new(PROGRAM).arg("doctor"));
    let works = [
        "  used tensors  works",
        "  used experts  works",
        "  in RAM        works",
        "  from disk     works",
        "  accessed      not implemented yet.",
        "  text          works",
    ];
    assert_eq!(lines, works);

    // Hides both directories that list the page cache tracepoints, in a mount namespace of its own.
    let hide = "for place in /sys/kernel/tracing /sys/kernel/debug; do \
                [ ! -d $place ] || mount -t tmpfs none $place || exit; done; exec \"$0\" doctor";
    let hidden = ["--mount", "sh", "-c", hide, PROGRAM];
    let lines = diagnosis(Command::new("unshare").args(hidden));
    assert_eq!(lines[..2], works[..2], "the other sources must still work");
    let ram = "  in RAM        unavailable: the kernel rejected a page cache probe:";
    assert!(lines[2].starts_with(ram), "{lines:?}");
    let disk = "  from disk     unavailable for the same reason.";
    let end = [&[disk], &works[4..]].concat();
    assert_eq!(lines[lines.len() - 3..], end);

    // Without capabilities, as in a container.
    let without_rights = ["--inh-caps=-all", "--bounding-set=-all", PROGRAM, "doctor"];
    let lines = diagnosis(Command::new("setpriv").args(without_rights));
    let first = "  used tensors  unavailable: root lacks the required capabilities.";
    assert_eq!(lines[0], first);
}
