//! The engines that run here: the list of them, and the one that is meant.

use anyhow::{anyhow, bail};
use tt_target::{Engine, Error, Found, Running, engines, find, is_root};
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

/// The only engine that fits.
pub fn choose(wanted: &Wanted) -> anyhow::Result<(u32, Engine)> {
    let (pid, mut engine) = the_one(&wanted.engine)?;
    if wanted.no_experts {
        engine = engine.without_experts();
    }
    if wanted.text {
        engine = engine.with_text().map_err(|why| cannot_follow(pid, &why))?;
    }
    Ok((pid, engine))
}

/// The same, with its experts and without the text.
pub fn the_one(which: &Which) -> anyhow::Result<(u32, Engine)> {
    let process = which.process.as_deref();
    only_one(process, find(process, &which.model))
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
