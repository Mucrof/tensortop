//! Traces a running engine and shows the live map.

use std::io::{self, IsTerminal};
use std::ops::ControlFlow;
use std::path::Path;
use std::sync::{Arc, OnceLock, mpsc};
use std::thread;

use anyhow::{Context, anyhow, bail};
use tt_session::Observation;
use tt_target::{Engine, StopSignal};
use tt_view::terminal::{self, CleanupGuard, ExitReason};
use tt_view::{ColorSupport, Origin, Screen, Sessions};

use crate::engines::{Until, select_for_tracing, trace, tracing_error};
use crate::message;
use crate::options::TraceArgs;
use crate::record::Recording;
use crate::replay::MAX_HISTORY_BYTES;

pub fn attach(
    args: &TraceArgs,
    record: Option<&Path>,
    colors: ColorSupport,
) -> anyhow::Result<ExitReason> {
    if !io::stdout().is_terminal() {
        bail!("\"tensortop attach\" needs a terminal, but the output is redirected");
    }
    let first = select_for_tracing(args)?;
    let recording = record.map(Recording::create).transpose()?;
    show_live(args, first, recording, colors)
}

/// Traces the engine and shows the map until the user quits.
pub fn show_live(
    args: &TraceArgs,
    first: (u32, Engine),
    mut recording: Option<Recording>,
    colors: ColorSupport,
) -> anyhow::Result<ExitReason> {
    let sessions = Arc::new(Sessions::new(MAX_HISTORY_BYTES));
    let stop = Arc::new(StopSignal::new().map_err(|error| anyhow!("{error}"))?);
    let screen = Screen::new(colors, Origin::Live);
    let (_cancelled, detached) = finish_before_exit(&stop)?;
    let (ready, is_ready) = mpsc::sync_channel(1);
    let following = thread::spawn({
        let (sessions, stop, notes) = (Arc::clone(&sessions), Arc::clone(&stop), screen.notes());
        let args = args.clone();
        move || {
            // Dropped at the end of the thread, after the recording is complete.
            let _detach_on_drop = detached;
            let (mut wrong, mut lost) = (None, None);
            let set_awaits_next = |awaits_next| notes.set_awaits_next(awaits_next);
            let end = trace(
                &args,
                first,
                Until::UserQuits,
                &stop,
                set_awaits_next,
                |observation| {
                    if lost.is_none()
                        && let Some(recording) = &mut recording
                        && let Err(error) = recording.write(&observation)
                    {
                        let reason = message::system_error(&error);
                        notes.add(&format!(
                            "The recording has stopped: {reason}. The map continues."
                        ));
                        lost = Some(error);
                    }
                    // The first counters follow the first check of the engine. Before that, a model
                    // that is still being loaded would be shown as loaded.
                    let is_checked = matches!(
                        observation,
                        Observation::Counters(_) | Observation::TargetExited { .. }
                    );
                    let result = sessions.observe(observation);
                    wrong = wrong.take().or(result.err());
                    if is_checked {
                        // Fails if the message was already sent.
                        let _ = ready.try_send(());
                    }
                    ControlFlow::Continue(())
                },
            );
            if let Err((_, error)) = &end {
                notes.add_last(&format!("Tracing has stopped: {error}."));
            }
            let recorded = match (lost, recording) {
                (Some(error), _) => Err(anyhow!(
                    "The recording has stopped: {}",
                    message::system_error(&error)
                )),
                (None, Some(recording)) => recording.finish(),
                (None, None) => Ok(()),
            };
            (end, wrong, recorded)
        }
    });
    // If tracing did not start, there is nothing to show. The thread returns the reason.
    let shown = is_ready
        .recv()
        .is_ok()
        .then(|| terminal::show_sessions(&sessions, screen).context("Cannot use the terminal"));
    stop.trigger();
    let (end, wrong, recorded) = following
        .join()
        .map_err(|_| anyhow!("The tracing thread has panicked"))?;
    end.map_err(|(pid, error)| tracing_error(pid, &error))?;
    if let Some(wrong) = wrong {
        message::print_message(&format!(
            "Internal error, the map may have been wrong: {wrong}."
        ));
    }
    recorded?;
    shown.unwrap_or(Ok(ExitReason::Quit))
}

/// Before a signal or the end of the screen ends the program, this triggers `stop` and waits until
/// the returned `FinishedOnDrop` is dropped. This is needed for tracing, because the kernel leaves
/// a probe in the engine if the program exits while the probe is being detached.
pub fn finish_before_exit(stop: &Arc<StopSignal>) -> io::Result<(CleanupGuard, FinishedOnDrop)> {
    let finished = Arc::new(OnceLock::new());
    let guard = CleanupGuard::before_exit({
        let (stop, finished) = (Arc::clone(stop), Arc::clone(&finished));
        move || {
            stop.trigger();
            finished.wait();
        }
    })?;
    Ok((guard, FinishedOnDrop(finished)))
}

/// Signals on drop that the work is finished, no matter how its thread ends.
pub struct FinishedOnDrop(Arc<OnceLock<()>>);

impl Drop for FinishedOnDrop {
    fn drop(&mut self) {
        let _ = self.0.set(());
    }
}
