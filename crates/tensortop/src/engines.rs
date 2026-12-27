//! The engines that run here: the list of them, and the one that is meant.

use std::ops::ControlFlow;
use std::time::Duration;

use anyhow::{anyhow, bail};
use tt_session::Observation;
use tt_target::{Engine, Error, Found, Next, Running, Stop, engines, find, is_root};
use tt_view::engines as view;

use crate::options::{Wanted, Which};
use crate::say;

/// All of them, and what can be done with them. On a machine that lacks something for it, no engine
/// can be followed.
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
            engine.why_not = Some("this machine lacks what it takes, see above".to_owned());
        }
    }
    view::page(&shown, seen)
}

fn shown(engines: &[Running]) -> Vec<view::Running> {
    let shown = |engine: &Running| {
        // What all of them need is said once, below the list.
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

/// Why an engine cannot be followed, as the end of a sentence.
fn reason(why: &Error) -> String {
    match why {
        Error::NeedsRoot if is_root() => {
            "root has fewer rights here than that takes, which is usual in a container".to_owned()
        }
        why => why.to_string(),
    }
}

pub fn cannot_follow(pid: u32, why: &Error) -> anyhow::Error {
    anyhow!("tensortop cannot follow process {pid}: {}", reason(why))
}

/// The only engine that fits, with its experts and without the text.
pub fn the_one(which: &Which) -> anyhow::Result<(u32, Engine)> {
    let process = which.process.as_deref();
    only_one(process, find(process, &which.model))
}

/// The same, as somebody wants it who follows it for longer. When a process was named that runs no engine
/// yet, this waits until it has started one that has a model. The user can end that with Ctrl+C.
pub fn choose(wanted: &Wanted) -> anyhow::Result<(u32, Engine)> {
    let Which { process, model } = &wanted.engine;
    let found = find(process.as_deref(), model);
    // Some of those that it has started can have ended just now.
    let runs_none = |one: &Found| matches!(one.engine, Err(Error::NoEngine | Error::Gone));
    let is_there = |one: &&Found| matches!(one.engine, Err(Error::NoEngine));
    let (pid, engine) = match (process, found.first().filter(is_there)) {
        (Some(name), Some(first)) if found.iter().all(runs_none) => {
            say::say(&format!(
                "{} has no model loaded. tensortop waits until it has one.",
                first.program
            ));
            let mut next = Next::new(Some(name), model);
            let stop = Stop::new().map_err(|why| anyhow!("{why}"))?;
            let engine = wait_for(&mut next, Span::Endless, &stop);
            engine.ok_or_else(|| anyhow!("Process {name} has ended"))?
        }
        _ => only_one(process.as_deref(), found)?,
    };
    let (engine, text) = as_wanted(wanted, engine);
    text.map_err(|why| cannot_follow(pid, &why))?;
    Ok((pid, engine))
}

/// Leaves out what is not wanted. The error says why the text that is wanted cannot be read, and without
/// it the engine can be followed all the same.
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

/// How long tensortop follows the engines that were asked for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Span {
    /// Until somebody ends the program. An engine that was named can be started again.
    Endless,
    /// Until none of the processes is there any more.
    WhileTheyLast,
}

/// The next engine. None when none can come any more, or when somebody ends the program.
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

/// Follows this engine. When it does nothing or has ended, another one that was asked for takes its
/// place as soon as that one works. The first observation of each is its start.
/// `awaits_next` is told whether another one can come after the engine that is followed now. The answer
/// is whether this ends because no engine is left, and not because somebody has said so. An error comes
/// with the number of the process that cannot be followed.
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
        // Nobody has named one, so it is the first.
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
            // One that was found just now can end before everything is attached to it.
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
        // Its model can be one without words.
        (pid, engine) = (found, as_wanted(wanted, new).0);
        is_first = false;
    }
}

/// Whether nobody has to choose. An engine with a model comes before all that have none.
fn is_one_meant(engines: &[Running]) -> bool {
    let can_be = engines.iter().filter(|engine| engine.why_not.is_none());
    let (with, without): (Vec<_>, Vec<_>) = can_be.partition(|engine| !engine.models.is_empty());
    match with.len() {
        0 => without.len() <= 1,
        with => with == 1,
    }
}

/// The only one among these processes that can be followed and has a model. When none has one, the only
/// one that can be followed.
fn only_one(which: Option<&str>, found: Vec<Found>) -> anyhow::Result<(u32, Engine)> {
    let there = engines(&found);
    if !is_one_meant(&there) {
        for line in view::list(&shown(&there)) {
            say::say(&line);
        }
        bail!("Several engines run, and these are they. Name one of them by its number");
    }
    // The one that is meant comes first, and a process before those that it has started.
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
        (None, None, Some(which)) => bail!("No process has the number or name {which}"),
        (_, None, None) if is_root() => bail!("No engine runs here that tensortop knows"),
        (_, None, None) => bail!("Only root can follow an engine, so start tensortop with sudo"),
    };
    Err(cannot_follow(pid, &why))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_engine_with_a_model_is_meant_before_those_without() {
        let engine = |sign| Running {
            pid: 1,
            program: "llama-server".to_owned(),
            models: Vec::from_iter((sign == 'm').then(|| ("a.gguf".to_owned(), 1))),
            why_not: (sign == 'x').then_some(Error::NeedsRoot),
        };
        // m has a model, o has none, and x cannot be followed.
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
