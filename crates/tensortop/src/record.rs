//! Records the observations of an engine to a file.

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

/// An open recording file.
pub struct Recording {
    path: PathBuf,
    out: Writer<File>,
    /// Time of the last flush.
    written: Instant,
    empty: Empty,
}

/// Deletes the file on drop if nothing was written to it. Otherwise the user could not reuse the
/// file name, because existing files are not overwritten.
struct Empty(Option<PathBuf>);

impl Drop for Empty {
    fn drop(&mut self) {
        if let Some(path) = &self.0 {
            let _ = fs::remove_file(path);
        }
    }
}

impl Recording {
    /// Creates the file with mode 0600 and gives it to the user who ran `sudo`. Fails if the file
    /// exists.
    pub fn create(path: &Path) -> anyhow::Result<Recording> {
        let name = say::name(path);
        let cannot = |why: io::Error| {
            let why = match why.kind() {
                ErrorKind::AlreadyExists => "the file already exists".to_owned(),
                ErrorKind::NotFound => "no such directory".to_owned(),
                ErrorKind::PermissionDenied => "permission denied".to_owned(),
                _ => say::reason(&why),
            };
            anyhow!("Cannot write {name}: {why}")
        };
        let mut new = OpenOptions::new();
        let new = new.write(true).create_new(true).mode(0o600);
        let file = new.open(path).map_err(cannot)?;
        // From here on, the file is deleted if something fails.
        let empty = Empty(Some(path.to_owned()));
        let id = |name: &str| std::env::var(name).ok()?.parse::<u32>().ok();
        // Some file systems don't store owners and permissions. Record anyway, but tell the user.
        if let (Some(user), Some(group)) = (id("SUDO_UID"), id("SUDO_GID"))
            && let Err(why) = fchown(&file, Some(user), Some(group))
        {
            let why = say::reason(&why);
            say::say(&format!("Cannot change the owner of {name}: {why}."));
        }
        if file.metadata().is_ok_and(|file| file.mode() & 0o077 != 0) {
            say::say(&format!(
                "Other users can read {name}, because the file system does not support permissions."
            ));
        }
        Ok(Recording {
            path: path.to_owned(),
            out: Writer::new(file).map_err(cannot)?,
            written: Instant::now(),
            empty,
        })
    }

    /// Writes one observation. The file is flushed once a second, so a crash loses at most the last
    /// second.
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
        end.with_context(|| format!("{} is incomplete", say::name(&self.path)))
    }
}

/// Records an engine until it exits, `most_passes` have ended, or a signal arrives. If the named
/// process starts several engines, they are recorded one after the other.
pub fn record(out: &Path, wanted: &Wanted, most_passes: Option<u64>) -> anyhow::Result<End> {
    let (pid, engine) = choose(wanted)?;
    let mut recording = Recording::create(out)?;
    let stop = Arc::new(Stop::new().map_err(|why| anyhow!("{why}"))?);
    // From now on these signals only stop the recording, even if the user sends them twice.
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
        "The file will contain the text of the conversation"
    } else {
        "Part of the text can be reconstructed from the experts used"
    };
    let mut begins = vec![format!(
        "Recording process {pid}. {private}, so keep the file private."
    )];
    if engine.models().next().is_none() {
        begins.push("No model is loaded yet. It will be recorded as soon as it is.".to_owned());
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
                    // The previous value belongs to the previous engine.
                    blind = None;
                    match &start.target {
                        Some(target) if target.pid != pid => say::say(&format!(
                            "Switched to process {}, which is working now.",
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
            // If passes can't be observed, the requested number would never be reached.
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
        return Err(why).with_context(|| format!("Cannot write {}", say::name(out)));
    }
    finished?;
    let held = match passes.ended {
        1 => "1 pass".to_owned(),
        ended => format!("{ended} passes"),
    };
    say::say(&format!("Recorded {held} to {}.", say::name(out)));
    // Scripts that request a number of passes must be able to rely on it.
    if let Some(most) = most_passes
        && !passes.are_enough()
    {
        if let Some(sentence) = blind {
            bail!(sentence);
        }
        if is_none_left {
            bail!("The engine exited before pass {most}");
        }
    }
    Ok(End::Quit)
}

/// Decides which observations belong in a recording that ends after a number of passes.
struct Passes {
    /// Number of passes to record. `None` means no limit.
    most: Option<u64>,
    ended: u64,
    /// The last pass whose start is in the recording.
    begun: Option<CallNo>,
    /// The last pass that ended. Its final disk reads are reported after its end, and this is reset
    /// to `None` once they have been recorded.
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

    /// Whether to record this observation. By the time the last pass has ended, the engine may
    /// already be running the next one, whose events don't belong in the recording.
    fn want(&self, observation: &Observation) -> bool {
        if !self.are_enough() {
            return true;
        }
        match observation {
            Observation::Lost { .. }
            | Observation::SourceChanged { .. }
            | Observation::TargetGone { .. } => true,
            // An interval may only name passes whose start is in the recording. The reader rejects
            // any other.
            Observation::Disk(period) => {
                self.last.is_some_and(|last| period.calls.contains(&last))
                    && period.calls.iter().all(|call| Some(*call) <= self.begun)
            }
            // These define which tensors a disk event covers page by page, and which only as a
            // total.
            Observation::List(_) | Observation::InRam(_) => self.last.is_some(),
            _ => false,
        }
    }

    fn took(&mut self, observation: &Observation) {
        match observation {
            // Each engine numbers its calls from 1.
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
    fn empty_recording_is_deleted() {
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
        fs::remove_file(&path).expect("a recording with content is kept");
    }

    #[test]
    fn create_errors_state_the_reason() {
        let place = env::temp_dir().join(format!("tensortop-reasons-{}", process::id()));
        fs::create_dir(&place).unwrap();
        let taken = place.join("taken");
        fs::write(&taken, "an older recording").unwrap();
        for (path, why) in [
            (taken.clone(), "the file already exists"),
            (place.join("none/a"), "no such directory"),
            (taken.join("a"), "Not a directory"),
        ] {
            let error = Recording::create(&path).err().unwrap().to_string();
            assert_eq!(error, format!("Cannot write {}: {why}", path.display()));
        }
        assert_eq!(fs::read(&taken).unwrap(), b"an older recording");
        fs::remove_dir_all(&place).unwrap();
    }

    #[test]
    fn limited_recording_includes_disk_reads_of_the_last_pass() {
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
            // The disk reads of a long pass arrive in several events.
            (read("[2]"), true),
            (end(2), true),
            // The third pass is past the limit, and so is an interval that includes it.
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
    fn pass_limit_counts_the_passes_of_all_engines() {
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
            // The second engine numbers its calls from 1 again.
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
    fn recording_without_a_limit_keeps_everything() {
        let mut passes = Passes::until(None);
        let end = from_line(r#"{"pass":1,"ns":9,"experts":[],"rows":[]}"#);
        let end = end.unwrap().unwrap();
        for _ in 0..3 {
            assert!(passes.want(&end) && !passes.are_enough());
            passes.took(&end);
        }
    }
}
