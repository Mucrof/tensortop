//! Lists the running engines and selects the one to trace.

use std::ops::ControlFlow;
use std::path::PathBuf;
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail};
use tt_session::Observation;
use tt_target::{
    Engine, EngineSearch, Error, FoundProcess, RunningEngine, StopSignal, engines, find_engines,
    is_root,
};
use tt_view::engines as view;

use crate::message;
use crate::options::{EngineArgs, TraceArgs, TraceOptions};

/// How long to wait for an engine that may still be loading its libraries. This usually takes a few
/// milliseconds, but longer if they have to be read from disk.
const MAX_LINKING_TIME: Duration = Duration::from_secs(2);

/// Returns the list of running engines as text. If the machine lacks a required feature, no engine
/// can be traced and the list says so.
pub fn all(tracing_unavailable: bool) -> String {
    let processes = find_engines(None, &[]);
    let is_inaccessible = |process: &FoundProcess| matches!(process.engine, Err(Error::NeedsRoot));
    let visibility = match (is_root(), processes.iter().any(is_inaccessible)) {
        (false, _) => view::Visibility::Own,
        (true, false) => view::Visibility::All,
        (true, true) => view::Visibility::Some,
    };
    let mut shown = to_view(&engines(&processes));
    if tracing_unavailable {
        for engine in shown.iter_mut().filter(|engine| engine.problem.is_none()) {
            engine.problem = Some("not supported on this machine, see above".to_owned());
        }
    }
    view::page(&shown, visibility)
}

fn to_view(engines: &[RunningEngine]) -> Vec<view::RunningEngine> {
    let shown = |engine: &RunningEngine| {
        // All engines need root, so this is printed only once, below the list.
        let known = |error: &&Error| is_root() || **error != Error::NeedsRoot;
        view::RunningEngine {
            pid: engine.pid,
            program: engine.program.clone(),
            models: engine.models.clone(),
            problem: engine.error.as_ref().filter(known).map(reason),
            limitation: engine.limitation.as_ref().map(reason),
        }
    };
    engines.iter().map(shown).collect()
}

/// Why an engine can't be traced, worded as the end of a sentence.
pub fn reason(error: &Error) -> String {
    match error {
        Error::NeedsRoot if is_root() => {
            "root lacks the required capabilities, which is normal in a container".to_owned()
        }
        error => error.to_string(),
    }
}

pub fn tracing_error(pid: u32, error: &Error) -> anyhow::Error {
    anyhow!("Cannot attach to process {pid}: {}", reason(error))
}

/// Like `find_engines`, but searches again if no engine can be traced and one of them looks
/// unsupported. An engine that was just started looks like that, because the tables of ggml are empty
/// until the dynamic linker has processed them.
fn find_linked_engines(which: Option<&str>, models: &[PathBuf]) -> Vec<FoundProcess> {
    let began = Instant::now();
    loop {
        let found = find_engines(which, models);
        let can_trace = found.iter().any(|one| one.engine.is_ok());
        let is_unsupported =
            |one: &FoundProcess| matches!(one.engine, Err(Error::UnknownLayout(_)));
        let may_be_linking = !can_trace && found.iter().any(is_unsupported);
        if !may_be_linking || began.elapsed() > MAX_LINKING_TIME {
            return found;
        }
        thread::sleep(Duration::from_millis(100));
    }
}

/// Returns the only matching engine. By default its experts are traced, but not its text.
pub fn select_engine(which: &EngineArgs) -> anyhow::Result<(u32, Engine)> {
    let process = which.process.as_deref();
    single_engine(process, find_linked_engines(process, &which.model))
}

/// Like `select_engine`, but applies the tracing options. If the named process has not started an
/// engine yet, this waits until it has started one that has a model loaded. Ctrl+C ends the wait.
pub fn select_for_tracing(args: &TraceArgs) -> anyhow::Result<(u32, Engine)> {
    let EngineArgs { process, model } = &args.engine;
    let processes = find_linked_engines(process.as_deref(), model);
    // Child processes may have exited since the search.
    let has_no_engine =
        |one: &FoundProcess| matches!(one.engine, Err(Error::NoEngine | Error::NoProcess));
    let is_running = |one: &&FoundProcess| matches!(one.engine, Err(Error::NoEngine));
    let (pid, engine) = match (process, processes.first().filter(is_running)) {
        (Some(name), Some(first)) if processes.iter().all(has_no_engine) => {
            message::print_message(&format!(
                "No model was found in {}. Waiting for one.",
                first.program
            ));
            let mut next = EngineSearch::new(Some(name), model);
            let stop = StopSignal::new().map_err(|error| anyhow!("{error}"))?;
            let engine = wait_for(&mut next, Until::UserQuits, &stop, || {});
            engine.ok_or_else(|| anyhow!("Process {name} has exited"))?
        }
        _ => single_engine(process.as_deref(), processes)?,
    };
    let (engine, text) = apply_options(args.options, engine);
    text.map_err(|error| tracing_error(pid, &error))?;
    Ok((pid, engine))
}

/// Applies the tracing options. The error says why the text can't be read. The engine can still be
/// traced without it.
pub fn apply_options(options: TraceOptions, engine: Engine) -> (Engine, Result<(), Error>) {
    let mut engine = match options.no_experts {
        true => engine.without_experts(),
        false => engine,
    };
    if options.accessed_bits {
        engine = engine.with_accessed_bits();
    }
    let text = match options.text {
        true => engine.enable_text(),
        false => Ok(()),
    };
    (engine, text)
}

/// When to stop tracing.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Until {
    /// When the user quits. An engine that exits may be started again.
    UserQuits,
    /// When all selected processes have exited.
    AllExited,
}

/// Waits for the next engine. Returns `None` if no other engine can appear or the user quits.
/// `on_miss` is called after every search that found nothing, which is several times per second.
pub fn wait_for(
    next: &mut EngineSearch,
    span: Until,
    stop: &StopSignal,
    mut on_miss: impl FnMut(),
) -> Option<(u32, Engine)> {
    let mut pause = Duration::ZERO;
    while !stop.wait(pause) {
        pause = match next.poll(None) {
            Ok(found) => return Some(found),
            Err(pause) => pause,
        };
        let is_over = match span {
            Until::UserQuits => next.has_ended(),
            Until::AllExited => next.none_running(),
        };
        if is_over {
            break;
        }
        on_miss();
    }
    None
}

/// Traces an engine. When it exits, or is idle while another selected engine is working, this
/// switches to the other one. The first observation of each engine is its `Start`.
///
/// `awaits_next` is called with true while this waits for another engine, and with false when no
/// other one can follow. Returns true if tracing ended because no engine is left, and false if the
/// user stopped it. An error contains the PID of the process that can't be traced.
pub fn trace(
    args: &TraceArgs,
    first: (u32, Engine),
    span: Until,
    stop: &StopSignal,
    awaits_next: impl Fn(bool),
    mut report: impl FnMut(Observation) -> ControlFlow<()>,
) -> Result<bool, (u32, Error)> {
    let (mut pid, mut engine) = first;
    let which = match (&args.engine.process, span) {
        // Without a name, only the first engine is recorded.
        (None, Until::AllExited) => Some(pid.to_string()),
        (which, _) => which.clone(),
    };
    let mut next = EngineSearch::new(which.as_deref(), &args.engine.model);
    let mut is_first = true;
    loop {
        let (mut found, mut has_exited) = (None, false);
        let end = engine.trace_or_leave(
            stop,
            |observation| {
                has_exited |= matches!(observation, Observation::TargetExited { .. });
                report(observation)
            },
            |reason| match next.poll(Some((pid, reason))) {
                Ok(other) => {
                    found = Some(other);
                    ControlFlow::Break(())
                }
                Err(pause) => ControlFlow::Continue(pause),
            },
        );
        let has_ended = match end {
            Ok(()) => has_exited,
            // A new engine can exit before all probes are attached.
            Err(Error::ProcessExited) if !is_first => true,
            Err(error) => return Err((pid, error)),
        };
        if has_ended {
            found = wait_for(&mut next, span, stop, || awaits_next(true));
        }
        let Some((found, new)) = found else {
            awaits_next(false);
            return Ok(has_ended && !stop.wait(Duration::ZERO));
        };
        // The text of the new model may be unreadable. Trace the engine anyway.
        (pid, engine) = (found, apply_options(args.options, new).0);
        is_first = false;
    }
}

/// Whether the choice is unambiguous. Engines with a model take precedence over those without, and
/// among them those whose passes can be traced.
fn is_unambiguous(engines: &[RunningEngine]) -> bool {
    let can_be = engines.iter().filter(|engine| engine.error.is_none());
    let rank = |engine: &RunningEngine| (engine.models.is_empty(), engine.limitation.is_some());
    let ranks: Vec<_> = can_be.map(rank).collect();
    let best = ranks.iter().min();
    ranks.iter().filter(|rank| Some(*rank) == best).count() <= 1
}

/// Returns the only engine of the best kind (see [`is_unambiguous`]).
fn single_engine(
    which: Option<&str>,
    processes: Vec<FoundProcess>,
) -> anyhow::Result<(u32, Engine)> {
    let candidates = engines(&processes);
    if !is_unambiguous(&candidates) {
        for line in view::list(&to_view(&candidates)) {
            message::print_message(&line);
        }
        bail!("Several engines are running. Select one of them by its PID");
    }
    // The best match is first in the list, and a process comes before its children.
    let first = processes
        .into_iter()
        .next()
        .map(|first| (first.pid, first.engine));
    let candidates = candidates.into_iter().next();
    let candidates = candidates.and_then(|engine| Some((engine.pid, engine.error?)));
    let (pid, error) = match (first, candidates, which) {
        (Some((pid, Ok(engine))), ..) => return Ok((pid, engine)),
        (_, Some(candidates), _) => candidates,
        (Some((pid, Err(error))), None, Some(_)) => (pid, error),
        (None, None, Some(which)) => bail!("No process has the PID or name \"{which}\""),
        (_, None, None) if is_root() => bail!("No supported engine is running"),
        (_, None, None) => bail!("Attaching to an engine requires root. Run tensortop with sudo"),
    };
    Err(tracing_error(pid, &error))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engines_with_a_model_take_precedence() {
        let engine = |symbol| RunningEngine {
            pid: 1,
            program: "llama-server".to_owned(),
            models: Vec::from_iter("ml".contains(symbol).then(|| ("a.gguf".to_owned(), 1))),
            error: (symbol == 'x').then_some(Error::NeedsRoot),
            limitation: (symbol == 'l').then_some(Error::NoEngine),
        };
        // m has a model, o has none, x can't be traced, and of l only the model file can be traced.
        for (engines, expected) in [
            ("", true),
            ("x", true),
            ("o", true),
            ("ox", true),
            ("oo", false),
            ("m", true),
            ("moox", true),
            ("mm", false),
            ("mmo", false),
            ("l", true),
            ("lm", true),
            ("lo", true),
            ("ll", false),
        ] {
            let engines: Vec<RunningEngine> = engines.chars().map(engine).collect();
            assert_eq!(is_unambiguous(&engines), expected);
        }
    }
}
