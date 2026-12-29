//! Starts an engine and shows the live map from the beginning.

use std::collections::VecDeque;
use std::io::{self, ErrorKind, IsTerminal, Read, Write};
use std::mem;
use std::os::unix::process::ExitStatusExt;
use std::path::Path;
use std::process::{Command, ExitStatus, Stdio};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, anyhow, bail};
use tt_target::{
    EngineSearch, Error, LaunchedEngine, RunningEngine, StopSignal, adopt_orphans, engines,
    find_engines, is_root,
};
use tt_view::ColorSupport;
use tt_view::terminal::{CleanupGuard, ExitReason};

use crate::attach::show_live;
use crate::engines::{Until, apply_options, tracing_error, wait_for};
use crate::message::{self, print_message};
use crate::options::{EngineArgs, RunArgs, TraceArgs};
use crate::record::Recording;
use crate::user_file::{self, sudo_user};

/// Most engines load their model within a fraction of a second. If it takes longer than this, we
/// show what the engine prints, because it may be downloading a model or waiting for a request.
const QUIET_TIME: Duration = Duration::from_secs(2);
/// How long a signal waits for the main thread after it has stopped the engine. A blocked terminal
/// also blocks the main thread.
const EXIT_TIMEOUT: Duration = Duration::from_secs(1);

pub fn run(args: &RunArgs, colors: ColorSupport) -> anyhow::Result<ExitReason> {
    if !io::stdout().is_terminal() {
        bail!("\"tensortop run\" needs a terminal, but the output is redirected");
    }
    if !is_root() {
        bail!("Tracing an engine requires root. Run tensortop with sudo");
    }
    for file in &args.model {
        crate::open_model(file)?;
    }
    let stop = Arc::new(StopSignal::new().map_err(|error| anyhow!("{error}"))?);
    let launched = Arc::new(OnceLock::new());
    // Variables are dropped in reverse order, so this is dropped after everything else.
    let (_disconnect_on_drop, is_finished) = channel();
    let guard = stop_before_exit(&stop, &launched, is_finished)?;
    let recording = args.record.as_deref().map(Recording::create);
    let recording = recording.transpose()?;
    adopt_orphans()?;
    let (engine, output) = start(args)?;
    let engine = launched.get_or_init(|| engine);
    let (program, pid) = (program_name(args), engine.pid().to_string());
    print_message(&format!(
        "Started {program} as process {pid}. The map appears when it loads a model."
    ));

    let mut search = EngineSearch::new(Some(&pid), &args.model);
    let mut wait = Wait::new(&pid);
    let found = wait_for(&mut search, Until::UserQuits, &stop, || wait.check(&output));
    output.hide();
    let has_loaded = found.is_some();
    let shown = match (found, guard.signal()) {
        (_, Some(signal)) => Ok(ExitReason::Signal(signal)),
        // The engine has exited.
        (None, None) => Ok(ExitReason::Quit),
        (Some((found_pid, engine)), None) => {
            let which = TraceArgs {
                engine: EngineArgs {
                    process: Some(pid),
                    model: args.model.clone(),
                },
                options: args.options,
            };
            let (engine, text) = apply_options(args.options, engine);
            text.map_err(|error| tracing_error(found_pid, &error))
                .and_then(|()| show_live(&which, (found_pid, engine), recording, colors))
        }
    };
    // If the engine has failed, that is probably the reason for all other errors.
    finish(engine, &output, &program, has_loaded)?;
    shown
}

/// Stops the engine before a signal ends the program. The signal thread does this itself, because
/// the main thread can be blocked by the terminal. Usually it isn't, so the program only ends when
/// the main thread has disconnected `is_finished`: it may still print why the engine has failed or
/// delete an empty recording.
fn stop_before_exit(
    stop: &Arc<StopSignal>,
    launched: &Arc<OnceLock<LaunchedEngine>>,
    is_finished: Receiver<()>,
) -> io::Result<CleanupGuard> {
    let (stop, launched) = (Arc::clone(stop), Arc::clone(launched));
    let is_finished = Mutex::new(is_finished);
    CleanupGuard::before_exit(move || {
        stop.trigger();
        // If the engine is just being started, the kernel stops it when we exit.
        if let Some(engine) = launched.get() {
            // The main thread reports the error.
            let _ = engine.stop();
        }
        let _ = lock(&is_finished).recv_timeout(EXIT_TIMEOUT);
    })
}

fn program_name(args: &RunArgs) -> String {
    let path = args.command.first().map(Path::new);
    let name = path.and_then(Path::file_name).unwrap_or_default();
    message::escape(&name.to_string_lossy())
}

/// Starts the engine as the user who ran `sudo`.
fn start(args: &RunArgs) -> anyhow::Result<(LaunchedEngine, Output)> {
    let (program, options) = args.command.split_first().context("No command was given")?;
    let mut command = Command::new(program);
    command.args(options).stdin(Stdio::null());
    let (output, delete) = match &args.engine_output {
        Some(path) => {
            let (file, delete) = user_file::create(path)?;
            command.stdout(file.try_clone()?).stderr(file);
            (Output::File(message::file_name(path)), Some(delete))
        }
        None => {
            let (reader, writer) = io::pipe()?;
            command.stdout(writer.try_clone()?).stderr(writer);
            (Output::Buffer(OutputBuffer::fill_from(reader)), None)
        }
    };
    let user = sudo_user();
    let engine = LaunchedEngine::start(&mut command, user).map_err(|error| {
        let is_name = Path::new(program).components().count() == 1;
        let reason = match error.kind() {
            ErrorKind::NotFound if is_name => {
                "not found in the PATH that sudo sets. Specify the full path".to_owned()
            }
            _ => message::file_error(&error),
        };
        anyhow!(
            "Cannot start {}: {reason}",
            message::file_name(Path::new(program))
        )
    })?;
    if let Some(mut delete) = delete {
        delete.keep();
    }
    if user.is_none() {
        print_message("The engine runs as root, because tensortop was not started with sudo.");
    }
    Ok((engine, output))
}

/// Stops the engine if it is still running. Otherwise prints its last output, and returns an error
/// if it has failed.
fn finish(
    engine: &LaunchedEngine,
    output: &Output,
    program: &str,
    has_loaded: bool,
) -> anyhow::Result<()> {
    if !engine.has_exited() {
        print_message(&format!("Stopping {program}."));
    }
    let exit = engine.stop();
    let exit = exit.with_context(|| format!("Cannot stop {program}"))?;
    if exit.by_itself {
        output.print_last_lines(program);
        if let Some(problem) = exit_problem(exit.status, has_loaded) {
            bail!("{program} {problem}");
        }
    }
    Ok(())
}

/// Describes how an engine that has exited by itself has failed.
fn exit_problem(status: ExitStatus, has_loaded: bool) -> Option<String> {
    let how = match (status.code(), status.signal()) {
        (Some(0), _) if has_loaded => return None,
        (Some(0), _) => "exited".to_owned(),
        (Some(code), _) => format!("exited with status {code}"),
        (None, signal) => format!("was killed by signal {}", signal.unwrap_or(0)),
    };
    let when = if has_loaded {
        ""
    } else {
        " before it loaded a model"
    };
    Some(how + when)
}

/// The time until the engine loads a model.
struct Wait<'a> {
    pid: &'a str,
    started: Instant,
    last_check: Instant,
    problem: Problem,
}

impl Wait<'_> {
    fn new(pid: &str) -> Wait<'_> {
        let now = Instant::now();
        Wait {
            pid,
            started: now,
            last_check: now,
            problem: Problem::default(),
        }
    }

    /// Shows the output of the engine if it takes long to load a model, and tells the user if the
    /// engine can't be traced.
    fn check(&mut self, output: &Output) {
        if self.started.elapsed() < QUIET_TIME {
            return;
        }
        output.show();
        if self.last_check.elapsed() < Duration::from_secs(1) {
            return;
        }
        self.last_check = Instant::now();
        let running = engines(&find_engines(Some(self.pid), &[]));
        if let Some((pid, error)) = self.problem.update(running) {
            print_message(&format!("{}.", tracing_error(pid, &error)));
        }
    }
}

/// Why the engine can't be traced, according to the last check.
#[derive(Default)]
struct Problem {
    error: Option<Error>,
    was_printed: bool,
}

impl Problem {
    /// Takes the result of a check. Returns the error and the PID of the engine if they have to be
    /// printed now, which is when two checks in a row have found the same error. A single check
    /// isn't enough, because an engine can look unsupported while it's still loading its libraries.
    fn update(&mut self, running: Vec<RunningEngine>) -> Option<(u32, Error)> {
        // A model file can't be read while it's being downloaded. If it is broken, the engine
        // reports that itself.
        let is_final = |error: &Error| !matches!(error, Error::BadModel(_));
        let mut errors = running
            .into_iter()
            .filter_map(|engine| Some((engine.pid, engine.error.filter(is_final)?)));
        let found = errors.next();
        let error = found.as_ref().map(|(_, error)| error.clone());
        if self.error != error {
            (self.error, self.was_printed) = (error, false);
            return None;
        }
        let was_printed = mem::replace(&mut self.was_printed, true);
        found.filter(|_| !was_printed)
    }
}

/// What the engine prints. It would disturb the map.
enum Output {
    /// It's written to the file with this name.
    File(String),
    Buffer(OutputBuffer),
}

impl Output {
    /// Shows everything that the engine has printed and will print, until `hide` is called.
    fn show(&self) {
        if let Output::Buffer(buffer) = self {
            let mut state = buffer.lock();
            let _ = io::stderr().write_all(state.tail.bytes.make_contiguous());
            (state.tail, state.is_shown) = (Tail::default(), true);
        }
    }

    fn hide(&self) {
        if let Output::Buffer(buffer) = self {
            buffer.lock().is_shown = false;
        }
    }

    /// Prints the last lines that were not shown yet. The engine must have exited.
    fn print_last_lines(&self, program: &str) {
        match self {
            Output::File(name) => print_message(&format!("The output of {program} is in {name}.")),
            Output::Buffer(buffer) => {
                // The pipe stays open if the engine has left another process behind.
                let _ = buffer.end.recv_timeout(Duration::from_millis(500));
                let (lines, is_complete) = buffer.lock().tail.lines();
                if !lines.is_empty() {
                    print_message(&format!("Last output of {program}:"));
                }
                for line in lines {
                    print_message(&format!("  {line}"));
                }
                if !is_complete {
                    print_message("Use --engine-output FILE to store the complete output.");
                }
            }
        }
    }
}

/// Reads the output of the engine from a pipe.
struct OutputBuffer {
    state: Arc<Mutex<BufferState>>,
    /// Disconnected at the end of the output.
    end: Receiver<()>,
}

#[derive(Default)]
struct BufferState {
    /// Output that was not shown yet.
    tail: Tail,
    /// Whether new output is shown immediately.
    is_shown: bool,
}

impl OutputBuffer {
    fn fill_from(mut reader: impl Read + Send + 'static) -> OutputBuffer {
        let (at_end, end) = channel();
        let buffer = OutputBuffer {
            state: Arc::default(),
            end,
        };
        let state = Arc::clone(&buffer.state);
        thread::spawn(move || {
            let _disconnect_on_drop: Sender<()> = at_end;
            let mut bytes = [0; 4096];
            while let Ok(count @ 1..) = reader.read(&mut bytes) {
                let mut state = lock(&state);
                match state.is_shown {
                    true => drop(io::stderr().write_all(&bytes[..count])),
                    false => state.tail.push(&bytes[..count]),
                }
            }
        });
        buffer
    }

    fn lock(&self) -> MutexGuard<'_, BufferState> {
        lock(&self.state)
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The last part of a text.
#[derive(Default)]
struct Tail {
    bytes: VecDeque<u8>,
    /// Whether the beginning of the text was dropped.
    is_cut: bool,
}

impl Tail {
    const MAX_BYTES: usize = 16 << 10;
    const MAX_LINES: usize = 20;

    fn push(&mut self, bytes: &[u8]) {
        self.bytes.extend(bytes);
        let excess = self.bytes.len().saturating_sub(Tail::MAX_BYTES);
        self.bytes.drain(..excess);
        self.is_cut |= excess > 0;
    }

    /// Returns the last lines, and whether this is the complete text. If the reason of a crash comes
    /// before them, it's the first line. If a line was overwritten with carriage returns, as
    /// progress bars do, only its last version is returned.
    fn lines(&self) -> (Vec<String>, bool) {
        let bytes: Vec<u8> = self.bytes.iter().copied().collect();
        let text = String::from_utf8_lossy(&bytes);
        let last_version = |line: &str| {
            let line = line.trim_end().rsplit('\r').next()?;
            Some(line.replace('\t', "    "))
        };
        let mut lines: Vec<String> = text.trim_end().lines().filter_map(last_version).collect();
        let last_lines = lines.split_off(lines.len().saturating_sub(Tail::MAX_LINES));
        let is_complete = lines.is_empty() && !self.is_cut;
        let reason = lines.into_iter().rfind(|line| is_crash_reason(line));
        let reason = reason.map(|reason| [reason, "...".to_owned()]);
        let lines = reason.into_iter().flatten().chain(last_lines).collect();
        (lines, is_complete)
    }
}

/// Whether this is the message of a failed assertion or another fatal error of ggml, such as
/// `/src/ggml.c:123: GGML_ASSERT(a == b) failed`. It's followed by a backtrace. If gdb is installed,
/// that also has a line for each thread, so it can have hundreds of lines.
/// ENGINE(llama.cpp b13710): ggml/src/ggml.c ggml_abort
fn is_crash_reason(line: &str) -> bool {
    let mut parts = line.splitn(3, ':');
    let (Some(file), Some(number), Some(_)) = (parts.next(), parts.next(), parts.next()) else {
        return false;
    };
    file.contains('/') && number.parse::<u32>().is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tail_keeps_the_last_lines() {
        let mut tail = Tail::default();
        assert_eq!(tail.lines(), (vec![], true));
        tail.push(b"first\n\n 10%\r 20%\r100%\r\n\tla");
        tail.push(b"st\n\n");
        let expected = ["first", "", "100%", "    last"].map(str::to_owned);
        assert_eq!(tail.lines(), (expected.to_vec(), true));
        for number in 0..10_000 {
            tail.push(format!("line {number}\n").as_bytes());
        }
        let (lines, is_complete) = tail.lines();
        assert_eq!((lines.len(), is_complete), (Tail::MAX_LINES, false));
        assert_eq!((&*lines[0], &*lines[19]), ("line 9980", "line 9999"));
        assert_eq!(tail.bytes.len(), Tail::MAX_BYTES);
    }

    #[test]
    fn reason_of_a_crash_is_kept_if_the_backtrace_is_long() {
        let reason = "/src/ggml/src/ggml.c:3214: GGML_ASSERT(a->ne[2] == b->ne[0]) failed";
        let gdb = [
            "[New LWP 4711]",
            "#3  0x00007f1c in ggml_abort (line=3214) at /src/ggml/src/ggml.c:270",
            "270\t    abort();",
            "#4  0x00007f1d in std::thread::_M_run (this=0x7f) at /usr/include/thread:290",
        ];
        for length in [10, 30] {
            let mut tail = Tail::default();
            tail.push(format!("load_model: loading\n{reason}\n").as_bytes());
            for line in gdb.iter().cycle().take(length) {
                tail.push(format!("{line}\n").as_bytes());
            }
            let (lines, is_complete) = tail.lines();
            let is_cut = length > Tail::MAX_LINES;
            assert_eq!(is_complete, !is_cut);
            let begin = ["load_model: loading", reason, "..."];
            let begin = if is_cut { &begin[1..] } else { &begin[..2] };
            assert_eq!(lines[..2], *begin);
        }
    }

    #[test]
    fn problem_is_printed_once_after_two_checks() {
        let mut problem = Problem::default();
        let mut is_printed = |error: Option<Error>| {
            let engine = RunningEngine {
                pid: 1,
                program: String::new(),
                models: Vec::new(),
                error,
                limitation: None,
            };
            problem.update(vec![engine]).is_some()
        };
        for (error, expected) in [
            // It was still loading its libraries.
            (Some(Error::NoEngine), false),
            (None, false),
            (Some(Error::NoEngine), false),
            (Some(Error::NoEngine), true),
            (Some(Error::NoEngine), false),
            (Some(Error::MultipleEngines(2)), false),
            (Some(Error::MultipleEngines(2)), true),
            (None, false),
            (None, false),
            // The engine reports a broken model file itself.
            (Some(Error::BadModel("cut off".to_owned())), false),
            (Some(Error::BadModel("cut off".to_owned())), false),
        ] {
            assert_eq!(is_printed(error.clone()), expected, "{error:?}");
        }
    }

    #[test]
    fn failed_engine_is_described() {
        // The first byte of a wait status is the signal, the second one the exit status.
        for (status, has_loaded, expected) in [
            (0, true, None),
            (0, false, Some("exited before it loaded a model")),
            (0x100, true, Some("exited with status 1")),
            (
                0x100,
                false,
                Some("exited with status 1 before it loaded a model"),
            ),
            (9, true, Some("was killed by signal 9")),
        ] {
            let problem = exit_problem(ExitStatus::from_raw(status), has_loaded);
            assert_eq!(problem.as_deref(), expected);
        }
    }
}
