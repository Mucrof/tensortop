//! Follows a running engine, and shows what it does.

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
        bail!(
            "The map of a running engine is drawn on a terminal, and the output does not go to one"
        );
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
            // The recording is completed before that as well.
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
                            "The recording broke off: {reason}. The map goes on without it."
                        ));
                        lost = Some(why);
                    }
                    let is_start = matches!(observation, Observation::Start(_));
                    let taken = sessions.observe(observation);
                    wrong = wrong.take().or(taken.err());
                    if is_start {
                        // Nobody waits any more only when everything ends.
                        let _ = started.send(());
                    }
                    ControlFlow::Continue(())
                },
            );
            if let Err((_, why)) = &end {
                notes.say_last(&format!("tensortop no longer follows the engine: {why}."));
            }
            let recorded = match (lost, recording) {
                (Some(why), _) => Err(anyhow!("The recording broke off: {}", say::reason(&why))),
                (None, Some(recording)) => recording.finish(),
                (None, None) => Ok(()),
            };
            (end, wrong, recorded)
        }
    });
    // Without a start there is nothing to show, and the reason comes with the end of the thread.
    let shown = starts
        .recv()
        .is_ok()
        .then(|| terminal::follow(&sessions, screen).context("The screen has ended"));
    stop.now();
    let (end, wrong, recorded) = following
        .join()
        .map_err(|_| anyhow!("Following the engine failed"))?;
    end.map_err(|(pid, why)| cannot_follow(pid, &why))?;
    if let Some(wrong) = wrong {
        say::say(&format!(
            "Something in the picture was wrong, because tensortop contradicts itself: {wrong}."
        ));
    }
    recorded?;
    shown.unwrap_or(Ok(End::Quit))
}

/// Whatever ends the program, the probes are taken out of the engine first: it must not end in the
/// middle of that. `Gone` goes away when that is done.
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

/// Says that nothing of tensortop is left in the engine, whichever way the thread ends that followed
/// it.
pub struct Gone(Arc<OnceLock<()>>);

impl Drop for Gone {
    fn drop(&mut self) {
        let _ = self.0.set(());
    }
}
