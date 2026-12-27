//! Follows a running engine until it is known where each of its tensors is, and prints that.

use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail};
use tt_session::{Observation, Session};
use tt_target::Stop;
use tt_view::show::{Known, known, left_open, models, table};
use tt_view::terminal::End;

use crate::attach::leaving;
use crate::engines::{cannot_follow, the_one};
use crate::options::Which;
use crate::replay::KEEP_BYTES;
use crate::say;

/// So long the engine has time to begin a pass that names its tensors. One that is idle begins none.
const FOR_A_PASS: Duration = Duration::from_secs(3);
/// So long the kernel has time to say what is in RAM. With a large model that can take a second.
const FOR_RAM: Duration = Duration::from_secs(10);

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
        // The other observations change nothing that is waited for. One of these comes every second.
        let can_be_enough = matches!(observation, Observation::InRam(_) | Observation::Alive(_));
        let taken = session.observe(observation);
        wrong = wrong.take().or(taken.err());
        if can_be_enough && is_enough(known(&session), since.elapsed()) {
            stop.now();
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
        bail!(
            "Process {pid} has no model loaded. An engine can give its model back while nobody asks \
             it anything, and then it loads it for the next request"
        );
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

/// Whether nothing more is worth waiting for.
fn is_enough(known: Known, waited: Duration) -> bool {
    (known.homes || waited >= FOR_A_PASS) && (known.in_ram || waited >= FOR_RAM)
}
