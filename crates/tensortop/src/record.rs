//! Writes what is observed into a file.

use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::fs::{OpenOptionsExt, fchown};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, anyhow};
use signal_hook::consts::{SIGHUP, SIGINT, SIGQUIT, SIGTERM};
use signal_hook::iterator::Signals;
use tt_session::Observation;
use tt_session::recording::Writer;
use tt_target::Stop;
use tt_view::terminal::End;

use crate::engines::{cannot_follow, choose};
use crate::options::Wanted;
use crate::say;

/// A recording that is being written.
pub struct Recording {
    path: PathBuf,
    out: Writer<File>,
    /// When it last went to the disk.
    written: Instant,
}

impl Recording {
    /// The file belongs to the user who has called `sudo`, and nobody else can read it. An older
    /// file of this name is not written over.
    pub fn create(path: &Path) -> anyhow::Result<Recording> {
        let new = || {
            let file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(path)?;
            let id = |name: &str| std::env::var(name).ok()?.parse::<u32>().ok();
            if let (Some(user), Some(group)) = (id("SUDO_UID"), id("SUDO_GID")) {
                fchown(&file, Some(user), Some(group))?;
            }
            Writer::new(file)
        };
        let out = new().map_err(|why| anyhow!("{} cannot be written: {why}", say::name(path)))?;
        Ok(Recording {
            path: path.to_owned(),
            out,
            written: Instant::now(),
        })
    }

    /// A file that is cut off by a crash holds everything but the last second.
    pub fn take(&mut self, observation: &Observation) -> io::Result<()> {
        self.out.write(observation)?;
        if self.written.elapsed() >= Duration::from_secs(1) {
            self.out.flush()?;
            self.written = Instant::now();
        }
        Ok(())
    }

    pub fn finish(self) -> anyhow::Result<()> {
        let end = self.out.finish().and_then(|file| file.sync_all());
        end.with_context(|| format!("{} is not complete", say::name(&self.path)))
    }
}

/// Follows an engine without a screen until it ends, until so many passes have ended, or until a
/// signal comes.
pub fn record(out: &Path, wanted: &Wanted, most_passes: Option<u64>) -> anyhow::Result<End> {
    let (pid, engine) = choose(wanted)?;
    let mut recording = Recording::create(out)?;
    let stop = Arc::new(Stop::new().map_err(|why| anyhow!("{why}"))?);
    // From now on none of these ends the program, also not a second one.
    let mut signals = Signals::new([SIGHUP, SIGINT, SIGQUIT, SIGTERM])?;
    let handle = signals.handle();
    let listener = thread::spawn({
        let stop = Arc::clone(&stop);
        move || {
            if signals.forever().next().is_some() {
                stop.now();
            }
        }
    });

    let (mut passes, mut failed) = (0, None);
    let end = engine.follow(&stop, |observation| {
        if let Observation::Start(_) = observation {
            say::say(&format!(
                "Recording process {pid}. Which experts were used gives a part of the text away, so \
                 the file is as private as the conversation."
            ));
        }
        // The engine has gone on while the last pass was on its way here. What is told now of the
        // passes before it still counts.
        let enough = most_passes.is_some_and(|most| passes >= most);
        let of_the_whole = matches!(
            observation,
            Observation::Lost { .. }
                | Observation::SourceChanged { .. }
                | Observation::TargetGone { .. }
        );
        if enough && !of_the_whole {
            return;
        }
        if failed.is_none() && let Err(why) = recording.take(&observation) {
            failed = Some(why);
            stop.now();
        }
        if let Observation::PassEnded(_) = observation {
            passes += 1;
            if Some(passes) == most_passes {
                stop.now();
            }
        }
    });
    handle.close();
    let _ = listener.join();
    let finished = recording.finish();
    end.map_err(|why| cannot_follow(pid, &why))?;
    if let Some(why) = failed {
        return Err(why).with_context(|| format!("{} cannot be written", say::name(out)));
    }
    finished?;
    say::say(&format!("{} holds {passes} passes.", say::name(out)));
    Ok(End::Quit)
}
