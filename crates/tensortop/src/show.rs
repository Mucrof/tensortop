//! Prints the location of each tensor and how much of it is in RAM.

use std::ops::ControlFlow;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail};
use tt_session::{Observation, Session};
use tt_target::StopSignal;
use tt_view::show::{
    Completeness, completeness, explain_unknown_values, models, no_model_message, table,
};
use tt_view::terminal::ExitReason;

use crate::attach::finish_before_exit;
use crate::engines::{select_engine, tracing_error};
use crate::message;
use crate::options::EngineArgs;
use crate::replay::MAX_HISTORY_BYTES;

/// How long to wait for tensor locations, which come from a pass or a memory search.
const LOCATIONS_TIMEOUT: Duration = Duration::from_secs(3);
/// How long to wait for the page cache query. It can take a second for a large model.
const RAM_TIMEOUT: Duration = Duration::from_secs(10);

pub fn show(which: &EngineArgs) -> anyhow::Result<ExitReason> {
    let (pid, engine) = select_engine(which)?;
    let stop = Arc::new(StopSignal::new().map_err(|error| anyhow!("{error}"))?);
    let (cancelled, detached) = finish_before_exit(&stop)?;
    let mut session = Session::new(MAX_HISTORY_BYTES);
    let (mut since, mut wrong, mut has_ended) = (Instant::now(), None, false);
    // The table has no expert usage, and tracing the experts slows down the engine.
    let end = engine.without_experts().trace(&stop, |observation| {
        match observation {
            Observation::Start(_) => since = Instant::now(),
            Observation::TargetExited { .. } => has_ended = true,
            _ => {}
        }
        // Only these observations can complete the table. `Counters` arrives once a second, which
        // guarantees that the timeouts are checked.
        let may_stop_early = matches!(
            observation,
            Observation::LocationsFound(_) | Observation::Ram(_) | Observation::Counters(_)
        );
        let result = session.observe(observation);
        wrong = wrong.take().or(result.err());
        match may_stop_early && is_enough(completeness(&session), since.elapsed()) {
            true => ControlFlow::Break(()),
            false => ControlFlow::Continue(()),
        }
    });
    drop(detached);
    if let Some(signal) = cancelled.signal() {
        return Ok(ExitReason::Signal(signal));
    }
    end.map_err(|error| tracing_error(pid, &error))?;
    if has_ended {
        bail!("The engine exited before its tensors were located");
    }
    let models = models(&session);
    if models.is_empty() {
        bail!(no_model_message(&session));
    }
    let printed = crate::print(&table(&models))?;
    for message in explain_unknown_values(&session) {
        message::print_message(&message);
    }
    if let Some(wrong) = wrong {
        message::print_message(&format!("Internal error, the table may be wrong: {wrong}."));
    }
    Ok(printed)
}

/// Whether the table is complete or the timeouts have expired.
fn is_enough(completeness: Completeness, elapsed: Duration) -> bool {
    (completeness.locations || elapsed >= LOCATIONS_TIMEOUT)
        && (completeness.in_ram || elapsed >= RAM_TIMEOUT)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_is_printed_when_complete_or_after_a_timeout() {
        for (locations, in_ram, seconds, expected) in [
            (true, true, 0, true),
            (false, true, 2, false),
            (false, true, 3, true),
            (true, false, 9, false),
            (true, false, 10, true),
            (false, false, 3, false),
            (false, false, 10, true),
        ] {
            let completeness = Completeness { locations, in_ram };
            let is_printed = is_enough(completeness, Duration::from_secs(seconds));
            assert_eq!(is_printed, expected, "{locations} {in_ram} {seconds}");
        }
    }
}
