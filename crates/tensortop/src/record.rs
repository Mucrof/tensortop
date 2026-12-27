//! Writes what is observed into a file.

use std::fs::{self, File, OpenOptions};
use std::io::{self, ErrorKind};
use std::ops::ControlFlow;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, fchown};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, anyhow, bail};
use signal_hook::consts::{SIGHUP, SIGINT, SIGQUIT, SIGTERM};
use signal_hook::iterator::Signals;
use tt_session::recording::Writer;
use tt_session::{CallNo, Observation, Source, SourceState};
use tt_target::Stop;
use tt_view::sees_nothing;
use tt_view::terminal::End;

use crate::engines::{Span, cannot_follow, choose, follow};
use crate::options::Wanted;
use crate::say;

/// A recording that is being written.
pub struct Recording {
    path: PathBuf,
    out: Writer<File>,
    /// When it last went to the disk.
    written: Instant,
    empty: Empty,
}

/// Deletes the file at the end when nothing was written into it. Otherwise the next try could not
/// have its name.
struct Empty(Option<PathBuf>);

impl Drop for Empty {
    fn drop(&mut self) {
        if let Some(path) = &self.0 {
            let _ = fs::remove_file(path);
        }
    }
}

impl Recording {
    /// The file belongs to the user who has called `sudo`, and nobody else can read it. An older
    /// file of this name is not written over.
    pub fn create(path: &Path) -> anyhow::Result<Recording> {
        let name = say::name(path);
        let cannot = |why: io::Error| {
            let why = match why.kind() {
                ErrorKind::AlreadyExists => "there is a file of this name already".to_owned(),
                ErrorKind::NotFound => "there is no such directory".to_owned(),
                ErrorKind::PermissionDenied => "you are not allowed to write there".to_owned(),
                _ => say::reason(&why),
            };
            anyhow!("{name} cannot be written: {why}")
        };
        let mut new = OpenOptions::new();
        let new = new.write(true).create_new(true).mode(0o600);
        let file = new.open(path).map_err(cannot)?;
        // From now on the file goes away again when something fails.
        let empty = Empty(Some(path.to_owned()));
        let id = |name: &str| std::env::var(name).ok()?.parse::<u32>().ok();
        // Not every disk keeps owners and rights, and that is no reason to record nothing.
        if let (Some(user), Some(group)) = (id("SUDO_UID"), id("SUDO_GID"))
            && let Err(why) = fchown(&file, Some(user), Some(group))
        {
            let why = say::reason(&why);
            say::say(&format!("{name} cannot be given to you: {why}."));
        }
        if file.metadata().is_ok_and(|file| file.mode() & 0o077 != 0) {
            say::say(&format!(
                "Others can read {name}, because its disk keeps no rights for single files."
            ));
        }
        Ok(Recording {
            path: path.to_owned(),
            out: Writer::new(file).map_err(cannot)?,
            written: Instant::now(),
            empty,
        })
    }

    /// A file that is cut off by a crash holds everything but the last second.
    pub fn take(&mut self, observation: &Observation) -> io::Result<()> {
        self.out.write(observation)?;
        self.empty.0 = None;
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
/// signal comes. When a process was asked for that starts others for its models, all of them are in the
/// recording, one after the other.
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

    let mut passes = Passes::until(most_passes);
    let (mut failed, mut blind) = (None, None);
    let private = if wanted.text {
        "The file will hold the words"
    } else {
        "Which experts were used gives a part of the text away"
    };
    let mut begins = vec![format!(
        "Recording process {pid}. {private}, so the file is as private as the conversation."
    )];
    if engine.models().next().is_none() {
        begins.push("No model was found in it so far. One that it loads is recorded.".to_owned());
    }
    let first = (pid, engine);
    let end = follow(
        wanted,
        first,
        Span::WhileTheyLast,
        &stop,
        |_| {},
        |observation| {
            match &observation {
                Observation::Start(start) => {
                    // That was about the engine before.
                    blind = None;
                    match &start.target {
                        Some(target) if target.pid != pid => say::say(&format!(
                            "The work has gone to process {}, and from here on that one is recorded.",
                            target.pid
                        )),
                        _ => begins.iter().for_each(|sentence| say::say(sentence)),
                    }
                }
                Observation::SourceChanged {
                    source: Source::Tensors,
                    state,
                    ..
                } => {
                    blind = match state {
                        SourceState::Missing(why) => Some(sees_nothing(why)),
                        _ => None,
                    };
                    if let Some(sentence) = blind.as_ref().filter(|_| most_passes.is_none()) {
                        say::say(sentence);
                    }
                }
                _ => {}
            }
            if passes.want(&observation) {
                if failed.is_none() {
                    failed = recording.take(&observation).err();
                }
                passes.took(&observation);
            }
            // When nobody can see them, none of the passes that are asked for would come.
            let is_blind = blind.is_some() && most_passes.is_some();
            match failed.is_some() || is_blind || passes.are_enough() {
                true => ControlFlow::Break(()),
                false => ControlFlow::Continue(()),
            }
        },
    );
    handle.close();
    let _ = listener.join();
    let finished = recording.finish();
    let is_none_left = end.map_err(|(pid, why)| cannot_follow(pid, &why))?;
    if let Some(why) = failed {
        return Err(why).with_context(|| format!("{} cannot be written", say::name(out)));
    }
    finished?;
    let held = match passes.ended {
        1 => "1 pass".to_owned(),
        ended => format!("{ended} passes"),
    };
    say::say(&format!("{} holds {held}.", say::name(out)));
    // Whoever has asked for a number of passes may count on them.
    if let Some(most) = most_passes
        && !passes.are_enough()
    {
        if let Some(sentence) = blind {
            bail!(sentence);
        }
        if is_none_left {
            bail!("The engine ended before pass {most}");
        }
    }
    Ok(End::Quit)
}

/// Decides what belongs into a recording that ends after so many passes.
struct Passes {
    /// None when it goes on until somebody stops it.
    most: Option<u64>,
    ended: u64,
    /// The last one whose start is in the recording.
    begun: Option<CallNo>,
    /// The one that has ended last. What it read at its end is told after the end itself, and then
    /// this is None.
    last: Option<CallNo>,
}

impl Passes {
    fn until(most: Option<u64>) -> Passes {
        Passes {
            most,
            ended: 0,
            begun: None,
            last: None,
        }
    }

    fn are_enough(&self) -> bool {
        self.most.is_some_and(|most| self.ended >= most)
    }

    /// The engine has gone on while the end of the last pass was on its way here.
    fn want(&self, observation: &Observation) -> bool {
        if !self.are_enough() {
            return true;
        }
        match observation {
            Observation::Lost { .. }
            | Observation::SourceChanged { .. }
            | Observation::TargetGone { .. } => true,
            // Nobody could read a line that names a pass without a start.
            Observation::Disk(period) => {
                self.last.is_some_and(|last| period.calls.contains(&last))
                    && period.calls.iter().all(|call| Some(*call) <= self.begun)
            }
            // They say which pages that line lists, and which ones it only counts.
            Observation::List(_) | Observation::InRam(_) => self.last.is_some(),
            _ => false,
        }
    }

    fn took(&mut self, observation: &Observation) {
        match observation {
            // Every engine counts its calls anew.
            Observation::Start(_) => (self.begun, self.last) = (None, None),
            Observation::PassBegan(pass) => self.begun = self.begun.max(Some(pass.call)),
            Observation::PassEnded(pass) => {
                self.ended += 1;
                self.last = Some(pass.call);
            }
            Observation::Disk(_) if self.are_enough() => self.last = None,
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{env, process};

    use tt_session::recording::from_line;

    use super::*;

    #[test]
    fn a_recording_of_nothing_leaves_no_file() {
        let path = env::temp_dir().join(format!("tensortop-nothing-{}", process::id()));
        for finished in [true, false] {
            let recording = Recording::create(&path).unwrap();
            assert!(path.exists());
            if finished {
                recording.finish().unwrap();
            } else {
                drop(recording);
            }
            assert!(!path.exists());
        }
        let mut recording = Recording::create(&path).unwrap();
        let line = from_line(r#"{"ended":9}"#).unwrap().unwrap();
        recording.take(&line).unwrap();
        recording.finish().unwrap();
        fs::remove_file(&path).expect("what was observed stays");
    }

    #[test]
    fn a_file_that_cannot_be_written_is_answered_with_a_reason() {
        let place = env::temp_dir().join(format!("tensortop-reasons-{}", process::id()));
        fs::create_dir(&place).unwrap();
        let taken = place.join("taken");
        fs::write(&taken, "an older recording").unwrap();
        for (path, why) in [
            (taken.clone(), "there is a file of this name already"),
            (place.join("none/a"), "there is no such directory"),
            (taken.join("a"), "Not a directory"),
        ] {
            let error = Recording::create(&path).err().unwrap().to_string();
            assert_eq!(
                error,
                format!("{} cannot be written: {why}", path.display())
            );
        }
        assert_eq!(fs::read(&taken).unwrap(), b"an older recording");
        fs::remove_dir_all(&place).unwrap();
    }

    #[test]
    fn what_the_last_pass_read_at_its_end_is_in_the_recording() {
        let mut passes = Passes::until(Some(2));
        let list = r#"{"list":7,"model":1,"scheduler":1,"reads":[],"experts":[],"matched":0}"#;
        let ram = r#"{"ram":1,"at":9,"pages":[],"copies":[],"tables":[]}"#;
        let begin = |call| format!(r#"{{"begin":{call},"at":9,"list":7,"tokens":1,"outputs":1}}"#);
        let end = |call| format!(r#"{{"pass":{call},"ns":9,"experts":[],"rows":[]}}"#);
        let read = |calls| {
            format!(r#"{{"disk":{calls},"at":9,"model":1,"read":[],"gone":[],"tables":[]}}"#)
        };
        for (line, wanted) in [
            (list.to_owned(), true),
            (begin(1), true),
            (end(1), true),
            (begin(2), true),
            (read("[1]"), true),
            // A long pass is told in several parts.
            (read("[2]"), true),
            (end(2), true),
            // The third one does not belong here, and neither does a period that it shares.
            (list.to_owned(), true),
            (begin(3), false),
            (ram.to_owned(), true),
            (read("[2,3]"), false),
            (read("[2]"), true),
            (ram.to_owned(), false),
            (read("[3]"), false),
            (read("[]"), false),
            (end(3), false),
            (r#"{"lost":"disk","count":3,"at":9}"#.to_owned(), true),
            (r#"{"ended":9}"#.to_owned(), true),
        ] {
            let told = from_line(&line).unwrap().unwrap();
            assert_eq!(passes.want(&told), wanted, "{line}");
            if wanted {
                passes.took(&told);
            }
        }
        assert_eq!(passes.ended, 2);
    }

    #[test]
    fn the_passes_of_all_engines_count_together() {
        let mut passes = Passes::until(Some(3));
        let start = r#"{"tensortop":1,"version":"0.1.0","page":4096,"sources":{}}"#;
        let begin = |call| format!(r#"{{"begin":{call},"at":9,"list":7,"tokens":1,"outputs":1}}"#);
        let end = |call| format!(r#"{{"pass":{call},"ns":9,"experts":[],"rows":[]}}"#);
        let read = |calls| {
            format!(r#"{{"disk":{calls},"at":9,"model":1,"read":[],"gone":[],"tables":[]}}"#)
        };
        for (line, wanted) in [
            (start.to_owned(), true),
            (begin(8), true),
            (end(8), true),
            // This one counts its calls from 1.
            (start.to_owned(), true),
            (begin(1), true),
            (end(1), true),
            (begin(2), true),
            (end(2), true),
            (begin(3), false),
            (read("[2,3]"), false),
            (read("[2]"), true),
        ] {
            let told = from_line(&line).unwrap().unwrap();
            assert_eq!(passes.want(&told), wanted, "{line}");
            if wanted {
                passes.took(&told);
            }
        }
        assert_eq!(passes.ended, 3);
    }

    #[test]
    fn without_a_limit_everything_is_recorded() {
        let mut passes = Passes::until(None);
        let end = from_line(r#"{"pass":1,"ns":9,"experts":[],"rows":[]}"#);
        let end = end.unwrap().unwrap();
        for _ in 0..3 {
            assert!(passes.want(&end) && !passes.are_enough());
            passes.took(&end);
        }
    }
}
