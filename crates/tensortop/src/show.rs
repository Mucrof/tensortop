//! Follows a running engine until it is known where each of its tensors is, and prints that.

use std::ops::ControlFlow;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail};
use tt_session::{Observation, Session};
use tt_target::Stop;
use tt_view::show::{Known, known, left_open, models, no_model, table};
use tt_view::terminal::End;

use crate::attach::leaving;
use crate::engines::{cannot_follow, the_one};
use crate::options::Which;
use crate::replay::KEEP_BYTES;
use crate::say;

/// How long to wait for tensor locations, which come from a pass or a memory search.
const LOCATIONS_TIMEOUT: Duration = Duration::from_secs(3);
/// How long to wait for the page cache query. It can take a second for a large model.
const RAM_TIMEOUT: Duration = Duration::from_secs(10);

pub fn show(which: &Which) -> anyhow::Result<End> {
    let (pid, engine) = the_one(which)?;
    let stop = Arc::new(Stop::new().map_err(|why| anyhow!("{why}"))?);
    let (leaving, gone) = leaving(&stop)?;
    let mut session = Session::new(KEEP_BYTES);
    let (mut since, mut wrong, mut has_ended) = (Instant::now(), None, false);
    // Which experts are used is not printed, and seeing them costs the engine time.
    let end = engine.without_experts().follow(&stop, |observation| {
        match observation {
            Observation::Start(_) => since = Instant::now(),
            Observation::TargetGone { .. } => has_ended = true,
            _ => {}
        }
        // Only these observations can complete the table. `Alive` arrives once a second, which
        // guarantees that the timeouts are checked.
        let can_be_enough = matches!(
            observation,
            Observation::Placed(_) | Observation::InRam(_) | Observation::Alive(_)
        );
        let taken = session.observe(observation);
        wrong = wrong.take().or(taken.err());
        match can_be_enough && is_enough(known(&session), since.elapsed()) {
            true => ControlFlow::Break(()),
            false => ControlFlow::Continue(()),
        }
    });
    drop(gone);
    if let Some(signal) = leaving.signal() {
        return Ok(End::Signal(signal));
    }
    end.map_err(|why| cannot_follow(pid, &why))?;
    if has_ended {
        bail!("The engine ended before tensortop had seen where its tensors are");
    }
    let models = models(&session);
    if models.is_empty() {
        bail!(no_model(&session));
    }
    let printed = crate::print(&table(&models))?;
    for sentence in left_open(&session) {
        say::say(&sentence);
    }
    if let Some(wrong) = wrong {
        say::say(&format!(
            "Something in this table was wrong, because tensortop contradicts itself: {wrong}."
        ));
    }
    Ok(printed)
}

/// Whether the table is complete or the timeouts have expired.
fn is_enough(known: Known, waited: Duration) -> bool {
    (known.homes || waited >= LOCATIONS_TIMEOUT) && (known.in_ram || waited >= RAM_TIMEOUT)
}
