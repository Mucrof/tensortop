//! Tests of the program with a running engine.

// The clippy option that allows unwrap in tests only covers functions marked `#[test]`, not the
// helpers in this file.
#![allow(clippy::unwrap_used, clippy::expect_used)]

mod pty;
mod recording;

use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Read};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::thread;
use std::time::{Duration, SystemTime};

use pty::{TIMEOUT, Terminal, test_dir, wait_until};
use rustix::pipe::fcntl_setpipe_size;
use tt_fixtures::{Mapper, Routed, Server, encoders, is_ik_llama_cpp, lock_engine_search, routed};
use tt_model::Tensor;
use tt_session::{CallId, Observation, PassEnded, PieceList};

const PROGRAM: &str = env!("CARGO_BIN_EXE_tensortop");

/// Starts a server with a small MoE model.
fn engine(dir: &Path) -> (Routed, Server) {
    let model = routed(dir, 6).unwrap();
    let server = Server::start(&model.file, &[], &[]).unwrap();
    (model, server)
}

/// A running `tensortop record` that has attached to the engine.
struct Recording {
    program: Child,
    /// The lines that it prints to stderr.
    messages: Receiver<String>,
}

impl Recording {
    fn start(dir: &Path, arguments: &[&str]) -> Recording {
        let (recording, before) = Recording::start_with(&mut Command::new(PROGRAM), dir, arguments);
        assert_eq!(before, "");
        recording
    }

    /// Starts the program through another command. Also returns what it printed before the
    /// recording began.
    fn start_with(command: &mut Command, dir: &Path, arguments: &[&str]) -> (Recording, String) {
        let recording = Recording::launch(command, dir, arguments);
        let before = recording.wait_until_attached();
        (recording, before)
    }

    /// Starts the program without waiting for an engine.
    fn launch(command: &mut Command, dir: &Path, arguments: &[&str]) -> Recording {
        let mut program = command
            .current_dir(dir)
            .args([&["record", "--out", "recording"], arguments].concat())
            .stdin(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let lines = BufReader::new(program.stderr.take().unwrap()).lines();
        let (message_sender, output_text) = channel();
        // Sending fails if the test has failed and dropped the receiver.
        thread::spawn(move || {
            lines
                .map_while(Result::ok)
                .try_for_each(|line| message_sender.send(line))
        });
        Recording {
            program,
            messages: output_text,
        }
    }

    /// Waits until the recording begins. Returns what the program printed before that.
    fn wait_until_attached(&self) -> String {
        let mut before = String::new();
        while let Some(line) = self.next_message() {
            if line.starts_with("Recording process ") {
                return before;
            }
            before += &(line + "\n");
        }
        panic!("the recording did not start: {before}");
    }

    /// Returns the next line, or `None` when the program has ended.
    fn next_message(&self) -> Option<String> {
        match self.messages.recv_timeout(TIMEOUT) {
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
    fn wait_for_exit(mut self) -> (ExitStatus, String) {
        let mut output_text = String::new();
        while let Some(line) = self.next_message() {
            output_text += &(line + "\n");
        }
        (self.program.wait().unwrap(), output_text)
    }
}

/// Number of passes to run, and how many of them must have a recorded end. The end of the first
/// passes is missing, because the address for that probe is only known after the first call. With
/// this tiny model a dozen passes are over by then, or more on a busy machine.
const PASSES: usize = 100;
const MIN_PASS_ENDS: usize = 50;

/// The pass over these 255 tokens takes about 12 ms. On a busy machine, a debug build of tensortop needs
/// several milliseconds to read the first compute graph, and would lose the pass of a short prompt.
const LONG_PROMPT: &[u32] = [[4, 5, 6]; 85].as_flattened();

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
fn print_recording(dir: &Path) -> String {
    let output = Command::new(PROGRAM)
        .current_dir(dir)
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
    let dir = test_dir("record_passes");
    let (model, server) = engine(&dir);
    let pid = server.pid().to_string();
    let recording = Recording::start(&dir, &["--passes", "60", "--text", &pid]);
    assert!(server.complete(&[1, 2, 3], 80).unwrap());
    let (status, output_text) = recording.wait_for_exit();
    assert_eq!(output_text, "Recorded 60 passes to recording.\n");
    assert_eq!(status.code(), Some(0));

    let recorded = recording::read(&dir);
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
        let CallId(call) = end.call;
        if call < 2 || end.experts.len() != 6 {
            continue;
        }
        let token = tokens[usize::try_from(call).unwrap() - 1];
        assert_eq!(end.text, Some(format!("tok_{token}")), "pass {call}");
        for (layer, experts) in (0..).zip(&end.experts) {
            let mut known = model.experts(token, layer).to_vec();
            known.sort_unstable();
            assert_eq!(experts.experts, known, "pass {call}, layer {layer}");
        }
        compared += 1;
    }
    assert!(
        compared >= 50,
        "only {compared} of 60 passes have expert data"
    );

    let file = fs::metadata(dir.join("recording")).unwrap();
    assert_eq!(file.mode() & 0o777, 0o600);
    let user = std::env::var("SUDO_UID").map_or(0, |id| id.parse().unwrap());
    assert_eq!(
        file.uid(),
        user,
        "the file must belong to the user who ran sudo"
    );
    let shown = print_recording(&dir);
    assert!(shown.contains("pass "));
    // The recording must not need the model file.
    fs::remove_file(&model.file).unwrap();
    assert_eq!(print_recording(&dir), shown);
}

#[test]
#[ignore = "needs root and the engine"]
fn root_recording_is_complete_after_a_signal_or_engine_exit() {
    for signal in ["INT", "TERM", "HUP"] {
        let dir = test_dir(&format!("record_{signal}"));
        let (_, server) = engine(&dir);
        let recording = Recording::start(&dir, &[&server.pid().to_string()]);
        assert!(server.complete(LONG_PROMPT, PASSES).unwrap());
        thread::sleep(Duration::from_millis(200));
        recording.signal(signal);
        let (status, output_text) = recording.wait_for_exit();
        assert_eq!(status.code(), Some(0));
        let pass_ends = pass_ends(&recording::read(&dir)).len();
        assert_eq!(
            output_text,
            format!("Recorded {pass_ends} passes to recording.\n")
        );
        assert!(pass_ends >= MIN_PASS_ENDS, "{pass_ends} of {PASSES} passes");
    }

    // If the engine exits first, that is only an error if more passes were requested.
    let with_passes = ["--passes", "1000"];
    let last = "The engine exited before pass 1000.\n";
    for (name, options, status, last) in [
        ("record_engine_ends", &[][..], 0, ""),
        ("record_engine_ends_early", &with_passes, 1, last),
    ] {
        let dir = test_dir(name);
        let (_, server) = engine(&dir);
        let pid = server.pid().to_string();
        let recording = Recording::start(&dir, &[options, &[&pid]].concat());
        assert!(server.complete(LONG_PROMPT, 40).unwrap());
        drop(server);
        let (ended, output_text) = recording.wait_for_exit();
        assert_eq!(ended.code(), Some(status), "{output_text}");
        let all = recording::read(&dir);
        let pass_ends = pass_ends(&all).len();
        assert_eq!(
            output_text,
            format!("Recorded {pass_ends} passes to recording.\n{last}")
        );
        assert!(matches!(all.last(), Some(Observation::TargetExited { .. })));
    }

    // An existing recording is not overwritten.
    let dir = test_dir("record_again");
    let (_, server) = engine(&dir);
    fs::write(dir.join("recording"), "an older one").unwrap();
    let second = Command::new(PROGRAM)
        .current_dir(&dir)
        .args(["record", "-o", "recording", &server.pid().to_string()])
        .output()
        .unwrap();
    assert_eq!(second.status.code(), Some(1));
    let output_text = String::from_utf8(second.stderr).unwrap();
    let reason = "the file already exists";
    assert_eq!(output_text, format!("Cannot write recording: {reason}.\n"));
    let after = fs::read(dir.join("recording")).unwrap();
    assert_eq!(after, b"an older one");
}

/// The program maps a model file, but doesn't contain ggml.
#[test]
#[ignore = "needs root"]
fn root_recording_without_passes_says_what_it_contains() {
    let dir = test_dir("record_file_only");
    let model = routed(&dir, 6).unwrap();
    let process = Mapper::start(&model.file, &[]).unwrap();
    let pid = process.pid().to_string();
    let reason = "it has no symbols of ggml, llama.cpp's library";

    // It would never reach a number of passes.
    let output = Command::new(PROGRAM)
        .current_dir(&dir)
        .args(["record", "--out", "recording", "--passes", "1", &pid])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert_eq!(
        str::from_utf8(&output.stderr).unwrap(),
        format!("The passes of process {pid} can't be traced: {reason}.\n")
    );
    assert!(!dir.join("recording").exists());

    let _lock = tt_fixtures::lock_idle_page_tracking().unwrap();
    let file = "which parts of the model file are in RAM and what is read from disk";
    let mut process = Some(process);
    for (options, contents) in [
        (
            &[][..],
            format!(
                "only show {file}. Use --accessed-bits to also record which tensors the engine \
                 accesses."
            ),
        ),
        (
            &["--accessed-bits"],
            format!("show which tensors and experts the engine accesses, {file}."),
        ),
    ] {
        let process = process
            .take()
            .unwrap_or_else(|| Mapper::start(&model.file, &[]).unwrap());
        let pid = process.pid().to_string();
        let recording = Recording::start(&dir, &[options, &[&pid]].concat());
        process.exit().unwrap();
        let (status, output_text) = recording.wait_for_exit();
        assert_eq!(status.code(), Some(0));
        let expected = format!(
            "Tensor usage is unavailable: this engine is not supported ({reason}). The recording \
             will {contents}\nRecorded 0 passes to recording.\n"
        );
        assert_eq!(output_text, expected);
        fs::remove_file(dir.join("recording")).unwrap();
    }
}

/// The program maps a model file, but doesn't contain ggml. It reads a single tensor.
#[test]
#[ignore = "needs root"]
fn root_accessed_tensor_is_shown_and_recorded() {
    let _lock = tt_fixtures::lock_idle_page_tracking().unwrap();
    let dir = test_dir("accessed_bits");
    let routed = routed(&dir, 6).unwrap();
    let model = tt_model::open(&routed.file).unwrap();
    let file = File::open(&routed.file).unwrap();
    // The kernel skips pages that are being written to disk when it clears accessed bits.
    file.sync_all().unwrap();
    let mut process = Mapper::start(&routed.file, &[]).unwrap();
    process.read(0, file.metadata().unwrap().len()).unwrap();
    process.flush().unwrap();

    let pid = process.pid().to_string();
    let arguments = ["attach", &pid, "--accessed-bits", "--record", "recording"];
    let mut terminal = Terminal::start(&dir, &[&[PROGRAM], &arguments[..]].concat());
    terminal.wait_for_text(" ACCESSED BITS");
    let matrix = model.find("blk.1.attn_k.weight").unwrap();
    let range = model.tensor(matrix).unwrap().range;
    wait_until("the access", || {
        process.fill_tlb().unwrap();
        process.read(range.start, range.end).unwrap();
        terminal.contents().text().contains("   1 · ·█·· ········")
    });
    terminal.press("q");
    assert_eq!(terminal.wait_for_exit().status, "0");

    let recorded = recording::read(&dir);
    let windows = recorded.iter().filter_map(|observation| match observation {
        Observation::Accessed(window) => Some(&window.accessed),
        _ => None,
    });
    let accessed: Vec<_> = windows
        .filter(|list| **list != PieceList::default())
        .collect();
    assert!(!accessed.is_empty());
    for list in accessed {
        assert_eq!((&list.tensors, list.experts.len()), (&vec![matrix], 0));
    }
}

/// Without CAP_CHOWN, changing the owner fails as it does on a file system without owners.
#[test]
#[ignore = "needs root and the engine"]
fn root_recording_starts_if_chown_fails() {
    let dir = test_dir("record_no_owner");
    let (_, server) = engine(&dir);
    let mut command = Command::new("setpriv");
    command.args(["--bounding-set=-chown", PROGRAM]);
    command.env("SUDO_UID", "1234").env("SUDO_GID", "1234");
    let pid = server.pid().to_string();
    let (recording, before) = Recording::start_with(&mut command, &dir, &["--passes", "1", &pid]);
    let refused = "Cannot change the owner of recording: Operation not permitted.\n";
    assert_eq!(before, refused);
    assert!(server.complete(&[1, 2, 3], PASSES).unwrap());
    let (status, output_text) = recording.wait_for_exit();
    assert_eq!(
        (status.code(), &*output_text),
        (Some(0), "Recorded 1 pass to recording.\n")
    );
    assert_eq!(pass_ends(&recording::read(&dir)).len(), 1);
    let file = fs::metadata(dir.join("recording")).unwrap();
    assert_eq!((file.uid(), file.mode() & 0o777), (0, 0o600));
}

/// Without these capabilities tensortop can inspect the engine but can't load eBPF programs.
#[test]
#[ignore = "needs root and the engine"]
fn root_failed_recording_leaves_no_file() {
    let dir = test_dir("cannot_begin");
    let (_, server) = engine(&dir);
    let output = Command::new("setpriv")
        .args(["--bounding-set=-bpf,-perfmon,-sys_admin", PROGRAM])
        .args(["record", "--out", "recording", &server.pid().to_string()])
        .current_dir(&dir)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    let output_text = String::from_utf8(output.stderr).unwrap();
    assert!(
        output_text.contains("root lacks the required capabilities"),
        "{output_text}"
    );
    assert!(!dir.join("recording").exists());
}

#[test]
#[ignore = "needs root and the engine"]
fn root_live_map_runs_until_q_is_pressed() {
    let dir = test_dir("attach");
    let (_, server) = engine(&dir);
    let pid = server.pid().to_string();
    let command = [PROGRAM, "attach", &pid, "--record", "recording"];
    let mut terminal = Terminal::start(&dir, &command);
    wait_until("the screen", || terminal.contents().is_alternate_screen());
    assert!(server.complete(&[1, 2, 3], PASSES).unwrap());
    let last = format!("pass {PASSES}");
    terminal.wait_for_text(&last);
    terminal.press("q");
    let ended = terminal.wait_for_exit();
    assert_eq!(ended.status, "0");
    assert_eq!(ended.settings[0], ended.settings[1]);
    let left = terminal.final_contents();
    assert!(!left.is_alternate_screen() && !left.cursor_hidden);
    assert_eq!(left.text().trim(), "the end", "unexpected output");
    assert!(pass_ends(&recording::read(&dir)).len() >= MIN_PASS_ENDS);
    assert!(print_recording(&dir).contains(&last));
    // The engine still works after tensortop has detached.
    assert!(server.complete(&[1, 2, 3], 5).unwrap());
}

/// A router with the models `routed-5` and `routed-6`. `max_engines` limits the number of running
/// engines.
struct Router(Server);

impl Router {
    fn start(dir: &Path, max_engines: &str) -> Router {
        let models = dir.join("models");
        fs::create_dir(&models).unwrap();
        for layers in [5, 6] {
            routed(&models, layers).unwrap();
        }
        Router(Server::start_router(&models, &["--models-max", max_engines]).unwrap())
    }

    fn pid(&self) -> String {
        self.0.pid().to_string()
    }

    fn request(&self, model: &str, tokens: usize) {
        let answers = self.0.complete_with(model, &[1, 2, 3], tokens);
        assert!(answers.unwrap());
    }
}

/// With room for one engine, the router stops the first one when the second model is needed. The
/// map switches to the new engine, except while it is paused.
#[test]
#[ignore = "needs root and the engine"]
fn root_map_continues_with_the_next_engine_of_a_router() {
    let dir = test_dir("router");
    let router = Router::start(&dir, "1");
    let pid = router.pid();
    let command = [PROGRAM, "attach", &pid, "--record", "recording"];
    let mut terminal = Terminal::start(&dir, &command);
    terminal.wait_for_text("llama-server has no model loaded. Send it a request to load one.");
    router.0.busy_with("routed-5", || {
        terminal.wait_for_text("routed-5");
        terminal.wait_for_text(" tokens/s ");
        terminal.press(" ");
        terminal.wait_for_text("PAUSED");
    });
    router.0.busy_with("routed-6", || {
        terminal.wait_for_text("Another engine is active. Press End to switch to it.");
        assert!(terminal.contents().text().contains("routed-5"));
        terminal.press("\u{1b}[F");
        terminal.wait_for_text("routed-6");
        terminal.wait_for_text(" tokens/s ");
    });
    drop(router);
    terminal.wait_for_text("The engine exited after ");
    // The router has exited too, so no other engine can appear.
    terminal.wait_for_text("are still available.");
    terminal.press("q");
    assert_eq!(terminal.wait_for_exit().status, "0");

    let starts = recording::read(&dir)
        .into_iter()
        .filter_map(|observation| match observation {
            Observation::Start(start) => start.target,
            _ => None,
        });
    let pids: Vec<u32> = starts.map(|target| target.pid).collect();
    assert!(pids.len() == 3 && pids[0].to_string() == pid, "{pids:?}");
    assert!(print_recording(&dir).contains("routed-6"));
}

/// With room for two engines, the first one keeps running but is idle. The map switches to the
/// second one, and back as soon as the first one works again.
#[test]
#[ignore = "needs root and the engine"]
fn root_map_switches_to_the_engine_that_is_working() {
    let dir = test_dir("two_at_a_time");
    let router = Router::start(&dir, "2");
    let mut terminal = Terminal::start(&dir, &[PROGRAM, "attach", &router.pid()]);
    terminal.wait_for_text("llama-server has no model loaded.");
    for model in ["routed-5", "routed-6", "routed-5"] {
        router.0.busy_with(model, || {
            terminal.wait_for_text(model);
            terminal.wait_for_text(" tokens/s ");
        });
    }
    terminal.press("q");
    assert_eq!(terminal.wait_for_exit().status, "0");
}

/// The first engine contributes at most 80 of the 100 passes, because the request that starts it is
/// over before tensortop has attached. The second engine has to run the rest.
#[test]
#[ignore = "needs root and the engine"]
fn root_recording_contains_all_engines_of_a_router() {
    let dir = test_dir("recorded_router");
    let router = Router::start(&dir, "1");
    let recording = Recording::start(&dir, &["--text", "--passes", "100", &router.pid()]);
    let none = "No model is loaded yet. It will be recorded as soon as it is.";
    assert_eq!(recording.next_message().unwrap(), none);
    let mut children = Vec::new();
    for model in ["routed-5", "routed-6"] {
        router.request(model, 1);
        let line = recording.next_message().unwrap();
        let pid = line.strip_prefix("Switched to process ").unwrap();
        let pid = pid.strip_suffix(", which is working now.").unwrap();
        children.push(pid.parse::<u32>().unwrap());
        router.request(model, 80);
    }
    let (status, output_text) = recording.wait_for_exit();
    let expected = ("Recorded 100 passes to recording.\n", Some(0));
    assert_eq!((&*output_text, status.code()), expected);

    // For each engine: PID, number of passes, and number of passes with text.
    let mut engines: Vec<(u32, usize, usize)> = Vec::new();
    for observation in recording::read(&dir) {
        match observation {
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
    assert_eq!(
        engines.iter().map(|engine| engine.0).collect::<Vec<_>>(),
        expected
    );
    assert_eq!(engines.iter().map(|engine| engine.1).sum::<usize>(), 100);
    let [of_router, of_children @ ..] = &engines[..] else {
        unreachable!();
    };
    assert_eq!(of_router.1, 0);
    assert!(
        of_children.iter().all(|engine| engine.2 >= 20),
        "{engines:?}"
    );

    // Stopping the recording while the router has no engine is not an error.
    let record_again = || {
        fs::remove_file(dir.join("recording")).unwrap();
        Recording::start(&dir, &["--passes", "1000", &router.pid()])
    };
    let recording = record_again();
    assert!(router.0.unload("routed-6").unwrap());
    let child = format!("/proc/{}", children[1]);
    wait_until("the engine to exit", || !Path::new(&child).exists());
    thread::sleep(Duration::from_millis(500));
    recording.signal("INT");
    assert_eq!(recording.wait_for_exit().0.code(), Some(0));

    // It is an error if the router exits before enough passes were recorded.
    let recording = record_again();
    router.request("routed-5", 80);
    drop(router);
    let (status, output_text) = recording.wait_for_exit();
    assert_eq!(status.code(), Some(1), "{output_text}");
    assert!(
        output_text.ends_with("The engine exited before pass 1000.\n"),
        "{output_text}"
    );
}

/// The named process has no engine yet and starts one later. Here this is the test program itself.
#[test]
#[ignore = "needs root and the engine"]
fn root_recording_waits_for_the_process_to_start_an_engine() {
    let dir = test_dir("starts_later");
    let own = std::process::id().to_string();
    let arguments = ["--passes", "60", &own];
    let recording = Recording::launch(&mut Command::new(PROGRAM), &dir, &arguments);
    let message = recording.next_message().unwrap();
    let waits =
        message.starts_with("No model was found in ") && message.ends_with(". Waiting for one.");
    assert!(waits, "{message}");
    let (_, server) = engine(&dir);
    assert_eq!(recording.wait_until_attached(), "");
    let (status, output_text) = server.busy_during(|| recording.wait_for_exit());
    assert_eq!(
        (&*output_text, status.code()),
        ("Recorded 60 passes to recording.\n", Some(0))
    );
}

/// While the dynamic linker is working, ggml looks like an unsupported version.
#[test]
#[ignore = "needs root and the engine"]
fn root_engine_is_traced_if_it_is_still_loading_its_libraries() {
    let dir = test_dir("linking");
    let model = routed(&dir, 6).unwrap();
    let (server, mut messages) = Server::start_unlinked(&model.file).unwrap();
    let pid = server.pid().to_string();
    wait_until("a full pipe", || {
        let blocked_in = fs::read_to_string(format!("/proc/{pid}/wchan")).unwrap();
        blocked_in.contains("pipe_write")
    });
    let recording = Recording::launch(&mut Command::new(PROGRAM), &dir, &[&pid]);
    thread::sleep(Duration::from_millis(500));
    thread::spawn(move || io::copy(&mut messages, &mut io::sink()));
    assert_eq!(recording.wait_until_attached(), "");
    recording.signal("INT");
    assert_eq!(recording.wait_for_exit().0.code(), Some(0));
}

/// An engine that was selected by name can be started again, and the map continues. A recording
/// ends when no process with that name is left.
#[test]
#[ignore = "needs root and the engine"]
fn root_restarted_engine_is_traced_again_by_name() {
    let dir = test_dir("started_again");
    let model = routed(&dir, 6).unwrap();
    let name = format!("llama-server-{}", std::process::id());
    let with_model = ["-m", model.file.to_str().unwrap()];
    let server = || Server::start_called(&name, &with_model).unwrap();
    let first = server();
    let recording = Recording::start(&dir, &[&name]);
    let mut terminal = Terminal::start(&dir, &[PROGRAM, "attach", &name]);
    wait_until("the screen", || terminal.contents().is_alternate_screen());
    assert!(first.complete(&[1, 2, 3], PASSES).unwrap());
    terminal.wait_for_text(&format!("pass {PASSES}"));
    drop(first);
    terminal.wait_for_text(&format!(
        "The engine exited after {PASSES} passes. Waiting for the next one."
    ));
    let (status, _) = recording.wait_for_exit();
    assert_eq!(status.code(), Some(0));

    let second = server();
    wait_until("the second engine", || {
        assert!(second.complete(&[1, 2, 3], 20).unwrap());
        terminal.contents().text().contains("LIVE")
    });
    let third = server();
    for server in [&third, &second] {
        server.busy_during(|| terminal.wait_for_text(&server.pid().to_string()));
    }
    terminal.press("q");
    assert_eq!(terminal.wait_for_exit().status, "0");
}

/// Number of "leaking uprobe" messages in the kernel log. The kernel prints one when it can't
/// remove a probe.
fn leaked_probe_count() -> usize {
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
fn wait_until_gone(pid: &str) {
    wait_until("the end of the program", || {
        !Path::new("/proc").join(pid).exists()
    });
}

/// If the program is killed while it detaches its probes, the kernel can leave one in the engine,
/// which slows it down until it exits. This test ends the program at random times: before, during
/// and after attaching, and a second time while it is detaching. The last case happens with `sudo`
/// when a terminal is closed.
#[test]
#[ignore = "needs root and the engine"]
fn root_no_probes_remain_after_exit() {
    let dir = test_dir("leave");
    let (_, server) = engine(&dir);
    let pid = server.pid().to_string();
    let before = leaked_probe_count();
    let mut random = Random::new();
    let mut wrong = Vec::new();
    server.busy_during(|| {
        // Three rounds for each combination of method and signal.
        for round in 0..54 {
            let dir = self::test_dir("leave_once");
            let name = ["HUP", "TERM", "INT"][round % 3];
            let context = match round / 3 % 6 {
                way @ (0 | 1) => {
                    // Without a terminal. `show` also ends on its own.
                    let command: &[&str] = match way {
                        0 => &["record", "--out", "recording", &pid],
                        _ => &["show", &pid],
                    };
                    let mut program = Command::new(PROGRAM)
                        .current_dir(&dir)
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
                    let mut terminal = Terminal::start(&dir, &[PROGRAM, "attach", &pid]);
                    let own = terminal.pid();
                    let first = random.wait_up_to(900);
                    let context = match way {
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
                    wait_until_gone(&own);
                    format!("attach, {context}")
                }
            };
            let changed = server.modified_code().unwrap();
            if !changed.is_empty() {
                wrong.push(format!("round {round}, {context}: {}", changed.join(", ")));
                break;
            }
        }
    });
    assert_eq!(wrong, [""; 0]);
    assert_eq!(
        leaked_probe_count(),
        before,
        "the kernel log has new uprobe leaks"
    );
}

/// A file size limit has the same effect as a full disk. The map continues, but shows immediately
/// that the recording has failed.
#[test]
#[ignore = "needs root and the engine"]
fn root_write_errors_of_the_recording_are_shown_on_the_map() {
    let dir = test_dir("attach_limit");
    let (_, server) = engine(&dir);
    let pid = server.pid().to_string();
    // `ulimit -f` counts blocks of 512 bytes. Without the trap, SIGXFSZ would kill the program.
    let limited = r#"trap "" XFSZ; ulimit -f 4; exec "$@""#;
    let command = ["sh", "-c", limited, "sh", PROGRAM, "attach", &pid];
    let mut terminal = Terminal::start(&dir, &[&command[..], &["--record", "recording"]].concat());
    wait_until("the screen", || terminal.contents().is_alternate_screen());
    assert!(server.complete(&[1, 2, 3], 200).unwrap());
    terminal.wait_for_text("The recording has stopped: File too large. The map continues.");
    terminal.wait_for_text("pass 200");
    terminal.press("q");
    let ended = terminal.wait_for_exit();
    assert_eq!(ended.status, "1");
    let left = terminal.final_contents().text();
    assert!(
        left.contains("The recording has stopped: File too large."),
        "{left}"
    );
    assert_eq!(fs::metadata(dir.join("recording")).unwrap().len(), 4 * 512);
}

/// Returns the output of `tensortop show` with single spaces between the columns, and its messages.
/// Also checks that the probes are already detached while it prints.
fn show_output(server: &Server) -> (Vec<String>, String) {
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
    let changed = server.modified_code().unwrap();
    let still_prints = program.try_wait().unwrap().is_none();
    out.read_to_string(&mut printed).unwrap();
    let mut output_text = String::new();
    let mut error = program.stderr.take().unwrap();
    error.read_to_string(&mut output_text).unwrap();
    assert!(program.wait().unwrap().success(), "{output_text}");
    assert_eq!((changed.as_slice(), still_prints), (&[][..], true));
    let normalize = |line: &str| line.split_whitespace().collect::<Vec<_>>().join(" ");
    (printed.lines().map(normalize).collect(), output_text)
}

/// Returns the table that `tensortop show` prints if all tensors are in RAM or in GPU memory.
/// `location_of` returns the location of the tensor with this name.
fn expected_table(model: &Routed, location_of: impl Fn(&str) -> &'static str) -> Vec<String> {
    let file = tt_model::open(&model.file).unwrap();
    let tensors: Vec<&Tensor> = file.tensors().map(|(_, tensor)| tensor).collect();
    // Each tensor starts at a multiple of 4096, and together they fill the file up to its end.
    let bytes = |tensor: &&Tensor| tensor.range.len_bytes();
    let filled = tensors.iter().map(bytes).map(|b| b.next_multiple_of(4096));
    let end = tensors[0].range.start + filled.sum::<u64>();
    assert_eq!(end, fs::metadata(&model.file).unwrap().len());

    let line = |tensor: &&Tensor| {
        let (name, bytes) = (&tensor.name, bytes(tensor));
        format!("{name} {} {bytes} {bytes} {}", tensor.ty, location_of(name))
    };
    let mut table = vec!["name type bytes in RAM read from".to_owned()];
    table.extend(tensors.iter().map(line));
    let parts = ["file", "copied", "repacked", "GPU"].map(|location| {
        let is_there = |tensor: &&&Tensor| location_of(&tensor.name) == location;
        let bytes: u64 = tensors.iter().filter(is_there).map(bytes).sum();
        (bytes > 0).then(|| format!("{location} {bytes}"))
    });
    let parts: Vec<String> = parts.into_iter().flatten().collect();
    let (count, all) = (model.tensors, tensors.iter().map(bytes).sum::<u64>());
    table.push(format!("{count} tensors {all} {all} {}", parts.join(", ")));
    table
}

#[test]
#[ignore = "needs root and the engine"]
fn root_show_prints_the_same_table_for_idle_and_busy_engines() {
    // By default, ik_llama.cpp doesn't repack tensors.
    let by_default = match is_ik_llama_cpp().unwrap() {
        true => "file",
        false => "repacked",
    };
    // Load options, and the resulting location of the expert tensors and of the other tensors.
    let cases = [
        (&[][..], by_default, "file"),
        (&["--no-repack"], "file", "file"),
        (&["--load-mode", "none"], "repacked", "copied"),
    ];
    for (options, expert_location, other_location) in cases {
        let dir = test_dir("show");
        let model = routed(&dir, 6).unwrap();
        let server = Server::start(&model.file, options, &[]).unwrap();
        if options.contains(&"none") {
            // The engine only uses its copies now, so the page cache of the file must not matter.
            evict_from_page_cache(&model.file);
        }
        let idle = show_output(&server);
        let (printed, output_text) = server.busy_during(|| show_output(&server));
        assert_eq!(output_text, "");
        assert_eq!(idle, (printed.clone(), output_text));

        // Everything is in RAM, because the engine has just loaded the model and it is small.
        let location_of = |name: &str| match name.contains("_exps.") {
            true => expert_location,
            false => other_location,
        };
        assert_eq!(printed, expected_table(&model, location_of), "{options:?}");
    }
}

/// The server gets the path of the encoder from an environment variable, so it's only in its memory.
#[test]
#[ignore = "needs root and the engine"]
fn root_show_includes_an_encoder_that_is_not_on_the_command_line() {
    let dir = test_dir("show-encoder");
    let model = routed(&dir, 6).unwrap();
    let encoders = encoders(&dir).unwrap();
    let variables = [("LLAMA_ARG_MMPROJ", encoders.file.to_str().unwrap())];
    let server = Server::start(&model.file, &[], &variables).unwrap();
    let (printed, output_text) = show_output(&server);
    assert_eq!(output_text, "");
    for name in encoders.image_tensors.union(&encoders.audio_tensors) {
        let is_it = |line: &&String| line.split(' ').next() == Some(name);
        let line = printed.iter().find(is_it);
        assert!(
            line.is_some_and(|line| line.ends_with(" copied")),
            "{name}: {line:?}"
        );
    }
}

/// The locations of an idle engine come from a memory search, those of a busy one from its compute
/// graph.
#[test]
#[ignore = "needs root and an engine with Vulkan"]
fn root_gpu_show_prints_the_location_of_each_tensor() {
    let dir = test_dir("show-gpu");
    let model = routed(&dir, 6).unwrap();
    let server = Server::start_on_gpu(&model.file, &["--n-cpu-moe", "3"], &[]).unwrap();
    let on_cpu = ["blk.0.", "blk.1.", "blk.2."];
    let location_of = |name: &str| {
        let is_in_layer = |layer: &&str| name.starts_with(*layer);
        let is_expert = name.contains("_exps.") && on_cpu.iter().any(is_in_layer);
        match is_expert || name == "token_embd.weight" {
            true => "file",
            false => "GPU",
        }
    };
    let expected = (expected_table(&model, location_of), String::new());
    assert_eq!(show_output(&server), expected);
    assert_eq!(server.busy_during(|| show_output(&server)), expected);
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
    wait_until("the file to be evicted", || {
        let dropped = Command::new("dd").args(drop).output().unwrap();
        assert!(dropped.status.success());
        let left = Command::new("fincore").args(count).arg(file).output();
        left.unwrap().stdout.trim_ascii() == b"0"
    });
}

/// Starts a server that has copied its model, and then moves the file. Until the first pass it looks
/// like an engine without a model. Returns the new path as well.
fn engine_with_a_moved_model(dir: &Path) -> (PathBuf, Server) {
    let model = routed(dir, 6).unwrap();
    let server = Server::start_unnamed(&model.file, &["--load-mode", "none"], &[]).unwrap();
    let moved = dir.join("moved.gguf");
    fs::rename(&model.file, &moved).unwrap();
    (moved, server)
}

#[test]
#[ignore = "needs root and the engine"]
fn root_model_file_can_be_passed_if_not_detected() {
    let dir = test_dir("unnamed");
    let (moved, server) = engine_with_a_moved_model(&dir);
    let pid = server.pid().to_string();
    let missing = "The model file was not found. Pass its path with --model.\n";

    let recording = Recording::start(&dir, &["--passes", "5", &pid]);
    let (status, output_text) = server.busy_during(|| recording.wait_for_exit());
    // The passes of an unknown model count as lost events. How many there are until the recording
    // ends depends on the time.
    let begin = "No model is loaded yet. It will be recorded as soon as it is.\n\
                 Recorded 0 passes to recording. ";
    let end = format!(" lost, so the recording is incomplete.\n{missing}");
    assert!(output_text.starts_with(begin), "{output_text}");
    assert!(output_text.ends_with(&end), "{output_text}");
    assert_eq!(status.code(), Some(1));
    fs::remove_file(dir.join("recording")).unwrap();

    let mut show = Command::new(PROGRAM);
    let output = show.args(["show", &pid]).output().unwrap();
    assert_eq!(output.status.code(), Some(1));
    let output_text = str::from_utf8(&output.stderr).unwrap();
    let none = "No model was found in the engine. If it has one, pass its path with --model.";
    assert!(output_text.starts_with(none), "{output_text}");

    let named = ["--model", moved.to_str().unwrap()];
    let recording = Recording::start(&dir, &[&["--passes", "60", &pid], &named[..]].concat());
    let (status, output_text) = server.busy_during(|| recording.wait_for_exit());
    assert_eq!(
        (&*output_text, status.code()),
        ("Recorded 60 passes to recording.\n", Some(0))
    );
}

/// Returns the list of engines that the program prints, without the help below it.
fn engine_list(command: &mut Command) -> String {
    let lock = lock_engine_search().unwrap();
    let output = command.output().unwrap();
    drop(lock);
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
    engine_line(list, pid, "3.0 MiB routed-6.gguf").is_some()
}

/// Finds the line of an engine with this description.
fn engine_line(list: &str, pid: u32, description: &str) -> Option<usize> {
    let line = format!("{pid} llama-server {description}");
    let mut lines = list.lines();
    lines.position(|text| text.split_whitespace().eq(line.split(' ')))
}

#[test]
#[ignore = "needs root and the engine"]
fn root_multiple_engines_are_listed() {
    let dir = test_dir("several");
    // Has the lowest PID, but must be listed last because its model is unknown.
    let (_, unnamed) = engine_with_a_moved_model(&test_dir("several-moved"));
    let (_, one) = engine(&dir);
    let (_, two) = engine(&dir);
    let lock = lock_engine_search().unwrap();
    let output = Command::new(PROGRAM)
        .args(["record", "--out", "none"])
        .current_dir(&dir)
        .output()
        .unwrap();
    drop(lock);
    assert_eq!(output.status.code(), Some(1));
    let output_text = String::from_utf8(output.stderr).unwrap();
    let list = engine_list(&mut Command::new(PROGRAM));
    for list in [&output_text, &list] {
        let last = engine_line(list, unnamed.pid(), "no model found");
        for server in [&one, &two] {
            let index = engine_line(list, server.pid(), "3.0 MiB routed-6.gguf");
            assert!(index.is_some() && index < last, "{list}");
        }
    }
    let last = "Several engines are running. Select one of them by its PID.\n";
    assert!(output_text.ends_with(last), "{output_text}");
    assert!(
        !dir.join("none").exists(),
        "a failed command must not create a file"
    );
    assert!(list.ends_with("to trace the first one.\n"), "{list}");

    // Without capabilities, as in a container.
    let without_rights = ["--inh-caps=-all", "--bounding-set=-all", PROGRAM];
    let list = engine_list(Command::new("setpriv").args(without_rights));
    assert!(list.contains("can't be inspected, even as root"), "{list}");
}

#[test]
#[ignore = "needs the engine"]
fn engine_of_the_same_user_is_listed_without_root() {
    let is_root = fs::metadata("/proc/self").unwrap().uid() == 0;
    assert!(!is_root, "run this test as a normal user");
    let dir = test_dir("own");
    let (model, server) = engine(&dir);
    let unnamed = Server::start_unnamed(&model.file, &["--load-mode", "none"], &[]).unwrap();
    let pid = server.pid().to_string();
    let list = engine_list(&mut Command::new(PROGRAM));
    assert!(lists_engine(&list, server.pid()), "{list}");
    let has_none = engine_line(&list, unnamed.pid(), "no model found");
    assert!(has_none.is_some(), "{list}");
    assert!(
        list.contains("to include the engines of other users"),
        "{list}"
    );

    let output = Command::new(PROGRAM)
        .args(["record", "--out", "none", &pid])
        .current_dir(&dir)
        .output()
        .unwrap();
    let reason =
        format!("Cannot attach to process {pid}: root is required, run tensortop with sudo.\n");
    assert_eq!(str::from_utf8(&output.stderr).unwrap(), reason);
}

/// Returns what `tensortop doctor` prints about each data source.
fn source_lines(command: &mut Command) -> Vec<String> {
    // The program also lists all engines.
    let lock = lock_engine_search().unwrap();
    let output = command.output().unwrap();
    drop(lock);
    assert_eq!(str::from_utf8(&output.stderr).unwrap(), "");
    assert!(output.status.success());
    let printed = String::from_utf8(output.stdout).unwrap();
    let sources = printed.split("\n\n").nth(1).unwrap();
    // Long lines are wrapped and indented.
    let sources = sources.replace(&format!("\n{:16}", ""), " ");
    sources.lines().map(str::to_owned).collect()
}

#[test]
#[ignore = "needs root"]
fn root_doctor_reports_missing_sources() {
    let _lock = tt_fixtures::lock_idle_page_tracking().unwrap();
    let lines = source_lines(Command::new(PROGRAM).arg("doctor"));
    let works = [
        "  used tensors  works",
        "  used experts  works",
        "  in RAM        works",
        "  from disk     works",
        "  accessed      works",
        "  text          works",
    ];
    assert_eq!(lines, works);

    // In a PID namespace, as in a container with all capabilities.
    let inside = ["--pid", "--fork", "--mount-proc", PROGRAM, "doctor"];
    let mut lines = source_lines(Command::new("unshare").args(inside));
    let symbols = fs::read_to_string("/proc/kallsyms").unwrap();
    if !symbols.contains(" bpf_task_from_vpid\n") {
        let missing = "  accessed      unavailable: this kernel has no support for reading page \
                       tables from inside a container.";
        assert_eq!(lines[4], missing);
        works[4].clone_into(&mut lines[4]);
    }
    assert_eq!(lines, works);

    // Hides directories of the kernel in a separate mount namespace.
    let without = |directories: &str| {
        let hide = format!(
            "for place in {directories}; do \
             [ ! -d $place ] || mount -t tmpfs none $place || exit; done; exec \"$0\" doctor"
        );
        source_lines(Command::new("unshare").args(["--mount", "sh", "-c", &hide, PROGRAM]))
    };
    // Both directories list the page cache tracepoints. The other sources must still work.
    let mut expected = works;
    expected[2] = "  in RAM        unavailable: the kernel rejected a page cache probe: tracefs is \
                   not mounted at /sys/kernel/tracing.";
    expected[3] = "  from disk     unavailable for the same reason.";
    let lines = without("/sys/kernel/tracing /sys/kernel/debug");
    assert_eq!(lines, expected);
    let first = "  used tensors  unavailable: the kernel rejected the engine probes: it has no type \
                 information (CONFIG_DEBUG_INFO_BTF).";
    let lines = without("/sys/kernel/btf");
    assert_eq!(lines[0], first);
    let same_reason = |line: &String| line.ends_with("  unavailable for the same reason.");
    assert!(lines[1..].iter().all(same_reason), "{lines:?}");

    let without_capability = |name: &str| {
        let sets = ["--inh-caps", "--bounding-set"].map(|set| format!("{set}=-{name}"));
        let mut command = Command::new("setpriv");
        source_lines(command.args(sets).args([PROGRAM, "doctor"]))
    };
    // Without this capability, the kernel hides its addresses from root. With the setting
    // kernel.kptr_restrict=2, it always does.
    let mut expected = works;
    expected[4] = "  accessed      unavailable: the kernel rejected a query of the page tables: it \
                   hides its addresses, because kernel.kptr_restrict is 2 or CAP_SYSLOG is missing.";
    assert_eq!(without_capability("syslog"), expected);

    // The page cache programs also work if the kernel hides page frame numbers.
    assert_eq!(without_capability("sys_admin")[2..4], works[2..4]);

    // As in a container.
    let first = "  used tensors  unavailable: root lacks the required capabilities.";
    assert_eq!(without_capability("all")[0], first);
}
