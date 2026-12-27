//! Lists the running engines and selects the one to trace.

use std::ops::ControlFlow;
use std::time::Duration;

use anyhow::{anyhow, bail};
use tt_session::Observation;
use tt_target::{Engine, Error, Found, Next, Running, Stop, engines, find, is_root};
use tt_view::engines as view;

use crate::options::{Wanted, Which};
use crate::say;

/// Returns the list of running engines as text. If the machine lacks a required feature, no engine
/// can be traced and the list says so.
pub fn all(machine_lacks_something: bool) -> String {
    let found = find(None, &[]);
    let is_closed = |found: &Found| matches!(found.engine, Err(Error::NeedsRoot));
    let seen = match (is_root(), found.iter().any(is_closed)) {
        (false, _) => view::Seen::Own,
        (true, false) => view::Seen::All,
        (true, true) => view::Seen::Some,
    };
    let mut shown = shown(&engines(&found));
    if machine_lacks_something {
        for engine in shown.iter_mut().filter(|engine| engine.why_not.is_none()) {
            engine.why_not = Some("not supported on this machine, see above".to_owned());
        }
    }
    view::page(&shown, seen)
}

fn shown(engines: &[Running]) -> Vec<view::Running> {
    let shown = |engine: &Running| {
        // All engines need root, so this is printed only once, below the list.
        let known = |why: &&Error| is_root() || **why != Error::NeedsRoot;
        view::Running {
            pid: engine.pid,
            program: engine.program.clone(),
            models: engine.models.clone(),
            why_not: engine.why_not.as_ref().filter(known).map(reason),
        }
    };
    engines.iter().map(shown).collect()
}

/// Why an engine can't be traced, worded as the end of a sentence.
fn reason(why: &Error) -> String {
    match why {
        Error::NeedsRoot if is_root() => {
            "root lacks the required capabilities, which is normal in a container".to_owned()
        }
        why => why.to_string(),
    }
}

pub fn cannot_follow(pid: u32, why: &Error) -> anyhow::Error {
    anyhow!("Cannot attach to process {pid}: {}", reason(why))
}

/// Returns the only matching engine. By default its experts are traced, but not its text.
pub fn the_one(which: &Which) -> anyhow::Result<(u32, Engine)> {
    let process = which.process.as_deref();
    only_one(process, find(process, &which.model))
}

/// Like `the_one`, but applies the tracing options. If the named process has not started an engine
/// yet, this waits until it has started one that has a model loaded. Ctrl+C ends the wait.
pub fn choose(wanted: &Wanted) -> anyhow::Result<(u32, Engine)> {
    let Which { process, model } = &wanted.engine;
    let found = find(process.as_deref(), model);
    // Child processes may have exited since the search.
    let runs_none = |one: &Found| matches!(one.engine, Err(Error::NoEngine | Error::Gone));
    let is_there = |one: &&Found| matches!(one.engine, Err(Error::NoEngine));
    let (pid, engine) = match (process, found.first().filter(is_there)) {
        (Some(name), Some(first)) if found.iter().all(runs_none) => {
            say::say(&format!(
                "{} has no model loaded. Waiting for one.",
                first.program
            ));
            let mut next = Next::new(Some(name), model);
            let stop = Stop::new().map_err(|why| anyhow!("{why}"))?;
            let engine = wait_for(&mut next, Span::Endless, &stop);
            engine.ok_or_else(|| anyhow!("Process {name} has exited"))?
        }
        _ => only_one(process.as_deref(), found)?,
    };
    let (engine, text) = as_wanted(wanted, engine);
    text.map_err(|why| cannot_follow(pid, &why))?;
    Ok((pid, engine))
}

/// Applies `--no-experts` and `--text`. The error says why the text can't be read. The engine can
/// still be traced without it.
fn as_wanted(wanted: &Wanted, engine: Engine) -> (Engine, Result<(), Error>) {
    let mut engine = match wanted.no_experts {
        true => engine.without_experts(),
        false => engine,
    };
    let text = match wanted.text {
        true => engine.read_text(),
        false => Ok(()),
    };
    (engine, text)
}

/// When to stop tracing.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Span {
    /// When the user quits. An engine that exits may be started again.
    Endless,
    /// When all selected processes have exited.
    WhileTheyLast,
}

/// Waits for the next engine. Returns `None` if no other engine can appear or the user quits.
fn wait_for(next: &mut Next, span: Span, stop: &Stop) -> Option<(u32, Engine)> {
    let mut pause = Duration::ZERO;
    while !stop.wait(pause) {
        pause = match next.look(None) {
            Ok(found) => return Some(found),
            Err(pause) => pause,
        };
        let is_over = match span {
            Span::Endless => next.is_over(),
            Span::WhileTheyLast => next.are_gone(),
        };
        if is_over {
            break;
        }
    }
    None
}

/// Traces an engine. When it exits, or is idle while another selected engine is working, this
/// switches to the other one. The first observation of each engine is its `Start`.
///
/// `awaits_next` is called with whether another engine can take over from the current one. Returns
/// true if tracing ended because no engine is left, and false if the user stopped it. An error
/// contains the PID of the process that can't be traced.
pub fn follow(
    wanted: &Wanted,
    first: (u32, Engine),
    span: Span,
    stop: &Stop,
    awaits_next: impl Fn(bool),
    mut tell: impl FnMut(Observation) -> ControlFlow<()>,
) -> Result<bool, (u32, Error)> {
    let (mut pid, mut engine) = first;
    let which = match (&wanted.engine.process, span) {
        // Without a name, only the first engine is recorded.
        (None, Span::WhileTheyLast) => Some(pid.to_string()),
        (which, _) => which.clone(),
    };
    let mut next = Next::new(which.as_deref(), &wanted.engine.model);
    let mut is_first = true;
    loop {
        awaits_next(!next.is_only(pid));
        let (mut found, mut is_gone) = (None, false);
        let end = engine.follow_or_leave(
            stop,
            |observation| {
                is_gone |= matches!(observation, Observation::TargetGone { .. });
                tell(observation)
            },
            |rest| match next.look(Some((pid, rest))) {
                Ok(other) => {
                    found = Some(other);
                    ControlFlow::Break(())
                }
                Err(pause) => ControlFlow::Continue(pause),
            },
        );
        let has_ended = match end {
            Ok(()) => is_gone,
            // A new engine can exit before all probes are attached.
            Err(Error::Ended) if !is_first => true,
            Err(why) => return Err((pid, why)),
        };
        if has_ended {
            found = wait_for(&mut next, span, stop);
        }
        let Some((found, new)) = found else {
            awaits_next(false);
            return Ok(has_ended && !stop.wait(Duration::ZERO));
        };
        // The text of the new model may be unreadable. Trace the engine anyway.
        (pid, engine) = (found, as_wanted(wanted, new).0);
        is_first = false;
    }
}

/// Whether the choice is unambiguous. Engines with a model take precedence over those without.
fn is_one_meant(engines: &[Running]) -> bool {
    let can_be = engines.iter().filter(|engine| engine.why_not.is_none());
    let (with, without): (Vec<_>, Vec<_>) = can_be.partition(|engine| !engine.models.is_empty());
    match with.len() {
        0 => without.len() <= 1,
        with => with == 1,
    }
}

/// Returns the only traceable engine that has a model. If none has a model, returns the only
/// traceable engine.
fn only_one(which: Option<&str>, found: Vec<Found>) -> anyhow::Result<(u32, Engine)> {
    let there = engines(&found);
    if !is_one_meant(&there) {
        for line in view::list(&shown(&there)) {
            say::say(&line);
        }
        bail!("Several engines are running. Select one of them by its PID");
    }
    // The best match is first in the list, and a process comes before its children.
    let first = found
        .into_iter()
        .next()
        .map(|first| (first.pid, first.engine));
    let there = there.into_iter().next();
    let there = there.and_then(|engine| Some((engine.pid, engine.why_not?)));
    let (pid, why) = match (first, there, which) {
        (Some((pid, Ok(engine))), ..) => return Ok((pid, engine)),
        (_, Some(there), _) => there,
        (Some((pid, Err(why))), None, Some(_)) => (pid, why),
        (None, None, Some(which)) => bail!("No process has the PID or name \"{which}\""),
        (_, None, None) if is_root() => bail!("No supported engine is running"),
        (_, None, None) => bail!("Attaching to an engine requires root. Run tensortop with sudo"),
    };
    Err(cannot_follow(pid, &why))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engines_with_a_model_take_precedence() {
        let engine = |sign| Running {
            pid: 1,
            program: "llama-server".to_owned(),
            models: Vec::from_iter((sign == 'm').then(|| ("a.gguf".to_owned(), 1))),
            why_not: (sign == 'x').then_some(Error::NeedsRoot),
        };
        // m has a model, o has none, x can't be traced.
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
        ] {
            let engines: Vec<Running> = engines.chars().map(engine).collect();
            assert_eq!(is_one_meant(&engines), expected);
        }
    }
}
