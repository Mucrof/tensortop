//! Traces a running engine and shows the live map.

use std::io::{self, IsTerminal};
use std::ops::ControlFlow;
use std::path::Path;
use std::sync::{Arc, OnceLock, mpsc};
use std::thread;

use anyhow::{Context, anyhow, bail};
use tt_session::Observation;
use tt_target::Stop;
use tt_view::terminal::{self, Before, End};
use tt_view::{Colours, Origin, Screen, Sessions};

use crate::engines::{Span, cannot_follow, choose, follow};
use crate::options::Wanted;
use crate::record::Recording;
use crate::replay::KEEP_BYTES;
use crate::say;

pub fn attach(wanted: &Wanted, record: Option<&Path>, colours: Colours) -> anyhow::Result<End> {
    if !io::stdout().is_terminal() {
        bail!("\"tensortop attach\" needs a terminal, but the output is redirected");
    }
    let first = choose(wanted)?;
    let mut recording = record.map(Recording::create).transpose()?;
    let sessions = Arc::new(Sessions::new(KEEP_BYTES));
    let stop = Arc::new(Stop::new().map_err(|why| anyhow!("{why}"))?);
    let screen = Screen::new(colours, Origin::Live);
    let (_leaving, gone) = leaving(&stop)?;
    let (started, starts) = mpsc::channel();
    let following = thread::spawn({
        let (sessions, stop, notes) = (Arc::clone(&sessions), Arc::clone(&stop), screen.notes());
        let wanted = wanted.clone();
        move || {
            // Dropped at the end of the thread, after the recording is complete.
            let _at_the_end = gone;
            let (mut wrong, mut lost) = (None, None);
            let awaits_next = |awaits| notes.await_next(awaits);
            let end = follow(
                &wanted,
                first,
                Span::Endless,
                &stop,
                awaits_next,
                |observation| {
                    if lost.is_none()
                        && let Some(recording) = &mut recording
                        && let Err(why) = recording.take(&observation)
                    {
                        let reason = say::reason(&why);
                        notes.say(&format!(
                            "The recording has stopped: {reason}. The map continues."
                        ));
                        lost = Some(why);
                    }
                    let is_start = matches!(observation, Observation::Start(_));
                    let taken = sessions.observe(observation);
                    wrong = wrong.take().or(taken.err());
                    if is_start {
                        // Sending only fails during shutdown, when the receiver is gone.
                        let _ = started.send(());
                    }
                    ControlFlow::Continue(())
                },
            );
            if let Err((_, why)) = &end {
                notes.say_last(&format!("Tracing has stopped: {why}."));
            }
            let recorded = match (lost, recording) {
                (Some(why), _) => Err(anyhow!("The recording has stopped: {}", say::reason(&why))),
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
        .then(|| terminal::follow(&sessions, screen).context("Cannot use the terminal"));
    stop.now();
    let (end, wrong, recorded) = following
        .join()
        .map_err(|_| anyhow!("The tracing thread has panicked"))?;
    end.map_err(|(pid, why)| cannot_follow(pid, &why))?;
    if let Some(wrong) = wrong {
        say::say(&format!(
            "Internal error, the map may have been wrong: {wrong}."
        ));
    }
    recorded?;
    shown.unwrap_or(Ok(End::Quit))
}

/// If the program exits while a probe is being detached, the kernel leaves the probe in the engine.
/// So before a signal or the end of the screen ends the program, the tracing is stopped and `Gone`
/// has to be dropped.
pub fn leaving(stop: &Arc<Stop>) -> io::Result<(Before, Gone)> {
    let gone = Arc::new(OnceLock::new());
    let before = Before::leaving({
        let (stop, gone) = (Arc::clone(stop), Arc::clone(&gone));
        move || {
            stop.now();
            gone.wait();
        }
    })?;
    Ok((before, Gone(gone)))
}

/// Signals on drop that the probes are detached, no matter how the tracing thread ends.
pub struct Gone(Arc<OnceLock<()>>);

impl Drop for Gone {
    fn drop(&mut self) {
        let _ = self.0.set(());
    }
}
