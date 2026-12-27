//! Traces a running engine and shows the live map.

use std::io::{self, IsTerminal};
use std::ops::ControlFlow;
use std::path::Path;
use std::sync::{Arc, OnceLock, mpsc};
use std::thread;

use anyhow::{Context, anyhow, bail};
use tt_session::Observation;
use tt_target::StopSignal;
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
    let mut recording = record.map(Recording::create).transpose()?;
    let sessions = Arc::new(Sessions::new(MAX_HISTORY_BYTES));
    let stop = Arc::new(StopSignal::new().map_err(|error| anyhow!("{error}"))?);
    let screen = Screen::new(colors, Origin::Live);
    let (_cancelled, detached) = detach_before_exit(&stop)?;
    let (started, starts) = mpsc::channel();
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
                    let is_start = matches!(observation, Observation::Start(_));
                    let result = sessions.observe(observation);
                    wrong = wrong.take().or(result.err());
                    if is_start {
                        // Sending only fails during shutdown, when the receiver is gone.
                        let _ = started.send(());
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
    let shown = starts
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

/// If the program exits while a probe is being detached, the kernel leaves the probe in the engine.
/// So before a signal or the end of the screen ends the program, the tracing is stopped and
/// `DetachedOnDrop` has to be dropped.
pub fn detach_before_exit(stop: &Arc<StopSignal>) -> io::Result<(CleanupGuard, DetachedOnDrop)> {
    let detached = Arc::new(OnceLock::new());
    let before = CleanupGuard::before_exit({
        let (stop, detached) = (Arc::clone(stop), Arc::clone(&detached));
        move || {
            stop.trigger();
            detached.wait();
        }
    })?;
    Ok((before, DetachedOnDrop(detached)))
}

/// Signals on drop that the probes are detached, no matter how the tracing thread ends.
pub struct DetachedOnDrop(Arc<OnceLock<()>>);

impl Drop for DetachedOnDrop {
    fn drop(&mut self) {
        let _ = self.0.set(());
    }
}
