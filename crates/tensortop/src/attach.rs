//! Follows a running engine, and shows what it does.

use std::io::{self, IsTerminal};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::thread;

use anyhow::{Context, anyhow, bail};
use tt_session::{Observation, Session};
use tt_target::{Engine, Error, Found, Stop, find};
use tt_view::terminal::{self, Before, End};
use tt_view::{Colours, Origin, Screen};

use crate::options::Wanted;
use crate::record::Recording;
use crate::replay::{KEEP_BYTES, locked};
use crate::say;

pub fn attach(wanted: &Wanted, record: Option<&Path>, colours: Colours) -> anyhow::Result<End> {
    if !io::stdout().is_terminal() {
        bail!(
            "The map of a running engine is drawn on a terminal, and the output does not go to one"
        );
    }
    let (pid, engine) = choose(wanted)?;
    let mut recording = record.map(Recording::create).transpose()?;
    let session = Arc::new(Mutex::new(Session::new(KEEP_BYTES)));
    let stop = Arc::new(Stop::new().map_err(|why| anyhow!("{why}"))?);
    let screen = Screen::new(colours, Origin::Live);
    let gone = Arc::new(OnceLock::new());
    // Whatever ends this, the probes are taken out of the engine first, and the recording is
    // completed. The program must not end in the middle of that.
    let _leaving = Before::leaving({
        let (stop, gone) = (Arc::clone(&stop), Arc::clone(&gone));
        move || {
            stop.now();
            gone.wait();
        }
    })?;
    let (started, starts) = mpsc::channel();
    let following = thread::spawn({
        let (session, stop, notes) = (Arc::clone(&session), Arc::clone(&stop), screen.notes());
        move || {
            let _at_the_end = Gone(gone);
            let (mut wrong, mut lost) = (None, None);
            let end = engine.follow(&stop, |observation| {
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
                let taken = locked(&session).observe(observation);
                wrong = wrong.take().or(taken.err());
                if is_start {
                    // Nobody waits any more only when everything ends.
                    let _ = started.send(());
                }
            });
            if let Err(why) = &end {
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
        .then(|| terminal::follow(&session, screen).context("The screen has ended"));
    stop.now();
    let (end, wrong, recorded) = following
        .join()
        .map_err(|_| anyhow!("Following the engine failed"))?;
    end.map_err(|why| cannot_follow(pid, &why))?;
    if let Some(wrong) = wrong {
        say::say(&format!(
            "Something in the picture was wrong, because tensortop contradicts itself: {wrong}."
        ));
    }
    recorded?;
    shown.unwrap_or(Ok(End::Quit))
}

/// Says that nothing of tensortop is left in the engine, whichever way the thread ends that followed
/// it.
struct Gone(Arc<OnceLock<()>>);

impl Drop for Gone {
    fn drop(&mut self) {
        let _ = self.0.set(());
    }
}

pub fn cannot_follow(pid: u32, why: &Error) -> anyhow::Error {
    anyhow!("tensortop cannot follow process {pid}: {why}")
}

/// The only engine that fits.
pub fn choose(wanted: &Wanted) -> anyhow::Result<(u32, Engine)> {
    let which = wanted.which.as_deref();
    let (pid, engine) = only_one(which, find(which, &wanted.model))?;
    Ok((
        pid,
        if wanted.no_experts {
            engine.without_experts()
        } else {
            engine
        },
    ))
}

/// The only engine among these processes.
fn only_one(which: Option<&str>, found: Vec<Found>) -> anyhow::Result<(u32, Engine)> {
    let mut why_not = None;
    let mut engines = Vec::new();
    for Found {
        pid,
        program,
        engine,
    } in found
    {
        match engine {
            Ok(engine) => engines.push((pid, program, engine)),
            // An engine that is there says more about the reason than a process without one.
            Err(why) if why_not.is_none() || !matches!(why, Error::NoEngine | Error::Gone) => {
                why_not = Some((pid, why));
            }
            Err(_) => {}
        }
    }
    if engines.len() > 1 {
        engines.iter().map(line).for_each(|line| say::say(&line));
        bail!("Several engines run, and these are they. Name one of them by its number");
    }
    match (engines.pop(), which, why_not) {
        (Some((pid, _, engine)), ..) => Ok((pid, engine)),
        (None, Some(_), Some((pid, why))) => Err(cannot_follow(pid, &why)),
        (None, Some(which), None) => bail!("No process has the number or name {which}"),
        (None, None, Some((pid, why))) if !matches!(why, Error::NoEngine | Error::Gone) => {
            Err(cannot_follow(pid, &why))
        }
        (None, None, _) => bail!("No engine runs here that tensortop knows"),
    }
}

/// An engine in a list: its number, its program, its models and their sizes.
fn line((pid, program, engine): &(u32, String, Engine)) -> String {
    let model = |(path, bytes): (&Path, u64)| {
        format!(
            "{} ({:.1} GiB)",
            say::name(path),
            bytes as f64 / (1_u64 << 30) as f64
        )
    };
    let models: Vec<String> = engine.models().map(model).collect();
    format!("  {pid}  {program}  {}", models.join(", "))
}
