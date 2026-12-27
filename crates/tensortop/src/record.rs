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
use tt_session::{CallId, Observation, Source, SourceState};
use tt_target::StopSignal;
use tt_view::no_tensors_message;
use tt_view::terminal::ExitReason;

use crate::engines::{Until, select_for_tracing, trace, tracing_error};
use crate::message;
use crate::options::TraceArgs;

/// An open recording file.
pub struct Recording {
    path: PathBuf,
    writer: Writer<File>,
    /// Time of the last flush.
    last_flush: Instant,
    cleanup: DeleteIfEmpty,
}

/// Deletes the file on drop if nothing was written to it. Otherwise the user could not reuse the
/// file name, because existing files are not overwritten.
struct DeleteIfEmpty(Option<PathBuf>);

impl Drop for DeleteIfEmpty {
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
        let name = message::file_name(path);
        let cannot = |error: io::Error| {
            let reason = match error.kind() {
                ErrorKind::AlreadyExists => "the file already exists".to_owned(),
                ErrorKind::NotFound => "no such directory".to_owned(),
                ErrorKind::PermissionDenied => "permission denied".to_owned(),
                _ => message::system_error(&error),
            };
            anyhow!("Cannot write {name}: {reason}")
        };
        let mut new = OpenOptions::new();
        let new = new.write(true).create_new(true).mode(0o600);
        let file = new.open(path).map_err(cannot)?;
        // From here on, the file is deleted if something fails.
        let empty = DeleteIfEmpty(Some(path.to_owned()));
        let id = |name: &str| std::env::var(name).ok()?.parse::<u32>().ok();
        // Some file systems don't store owners and permissions. Record anyway, but tell the user.
        if let (Some(user), Some(group)) = (id("SUDO_UID"), id("SUDO_GID"))
            && let Err(error) = fchown(&file, Some(user), Some(group))
        {
            let reason = message::system_error(&error);
            message::print_message(&format!("Cannot change the owner of {name}: {reason}."));
        }
        if file.metadata().is_ok_and(|file| file.mode() & 0o077 != 0) {
            message::print_message(&format!(
                "Other users can read {name}, because the file system does not support permissions."
            ));
        }
        Ok(Recording {
            path: path.to_owned(),
            writer: Writer::new(file).map_err(cannot)?,
            last_flush: Instant::now(),
            cleanup: empty,
        })
    }

    /// Writes one observation. The file is flushed once a second, so a crash loses at most the last
    /// second.
    pub fn write(&mut self, observation: &Observation) -> io::Result<()> {
        self.writer.write(observation)?;
        self.cleanup.0 = None;
        if self.last_flush.elapsed() >= Duration::from_secs(1) {
            self.writer.flush()?;
            self.last_flush = Instant::now();
        }
        Ok(())
    }

    pub fn finish(self) -> anyhow::Result<()> {
        let end = self.writer.finish().and_then(|file| file.sync_all());
        end.with_context(|| format!("{} is incomplete", message::file_name(&self.path)))
    }
}

/// Records an engine until it exits, `most_passes` have ended, or a signal arrives. If the named
/// process starts several engines, they are recorded one after the other.
pub fn record(
    out: &Path,
    args: &TraceArgs,
    most_passes: Option<u64>,
) -> anyhow::Result<ExitReason> {
    let (pid, engine) = select_for_tracing(args)?;
    let mut recording = Recording::create(out)?;
    let stop = Arc::new(StopSignal::new().map_err(|error| anyhow!("{error}"))?);
    // From now on these signals only stop the recording, even if the user sends them twice.
    let mut signals = Signals::new([SIGHUP, SIGINT, SIGQUIT, SIGTERM])?;
    let handle = signals.handle();
    let listener = thread::spawn({
        let stop = Arc::clone(&stop);
        move || {
            if signals.forever().next().is_some() {
                stop.trigger();
            }
        }
    });

    let mut passes = PassLimit::new(most_passes);
    let (mut write_error, mut unavailable) = (None, None);
    let text_warning = if args.text {
        "The file will contain the text of the conversation"
    } else {
        "Part of the text can be reconstructed from the experts used"
    };
    let mut begins = vec![format!(
        "Recording process {pid}. {text_warning}, so keep the file private."
    )];
    if engine.models().next().is_none() {
        begins.push("No model is loaded yet. It will be recorded as soon as it is.".to_owned());
    }
    let first = (pid, engine);
    let end = trace(
        args,
        first,
        Until::AllExited,
        &stop,
        |_| {},
        |observation| {
            match &observation {
                Observation::Start(start) => {
                    // The previous value belongs to the previous engine.
                    unavailable = None;
                    match &start.target {
                        Some(target) if target.pid != pid => message::print_message(&format!(
                            "Switched to process {}, which is working now.",
                            target.pid
                        )),
                        _ => begins
                            .iter()
                            .for_each(|message| message::print_message(message)),
                    }
                }
                Observation::SourceChanged {
                    source: Source::Tensors,
                    state,
                    ..
                } => {
                    unavailable = match state {
                        SourceState::Unavailable(reason) => Some(no_tensors_message(reason)),
                        _ => None,
                    };
                    if let Some(message) = unavailable.as_ref().filter(|_| most_passes.is_none()) {
                        message::print_message(message);
                    }
                }
                _ => {}
            }
            if passes.includes(&observation) {
                if write_error.is_none() {
                    write_error = recording.write(&observation).err();
                }
                passes.update(&observation);
            }
            // If passes can't be observed, the requested number would never be reached.
            let is_blind = unavailable.is_some() && most_passes.is_some();
            match write_error.is_some() || is_blind || passes.is_reached() {
                true => ControlFlow::Break(()),
                false => ControlFlow::Continue(()),
            }
        },
    );
    handle.close();
    let _ = listener.join();
    let result = recording.finish();
    let is_none_left = end.map_err(|(pid, error)| tracing_error(pid, &error))?;
    if let Some(error) = write_error {
        return Err(error).with_context(|| format!("Cannot write {}", message::file_name(out)));
    }
    result?;
    let pass_count = match passes.ended {
        1 => "1 pass".to_owned(),
        count => format!("{count} passes"),
    };
    message::print_message(&format!(
        "Recorded {pass_count} to {}.",
        message::file_name(out)
    ));
    // Scripts that request a number of passes must be able to rely on it.
    if let Some(max) = most_passes
        && !passes.is_reached()
    {
        if let Some(message) = unavailable {
            bail!(message);
        }
        if is_none_left {
            bail!("The engine exited before pass {max}");
        }
    }
    Ok(ExitReason::Quit)
}

/// Decides which observations belong in a recording that ends after a number of passes.
struct PassLimit {
    /// Number of passes to record. `None` means no limit.
    max: Option<u64>,
    ended: u64,
    /// The last pass whose start is in the recording.
    last_begun: Option<CallId>,
    /// The last pass that ended. Its final disk reads are reported after its end, and this is reset
    /// to `None` once they have been recorded.
    last_ended: Option<CallId>,
}

impl PassLimit {
    fn new(max: Option<u64>) -> PassLimit {
        PassLimit {
            max,
            ended: 0,
            last_begun: None,
            last_ended: None,
        }
    }

    fn is_reached(&self) -> bool {
        self.max.is_some_and(|max| self.ended >= max)
    }

    /// Whether to record this observation. By the time the last pass has ended, the engine may
    /// already be running the next one, whose events don't belong in the recording.
    fn includes(&self, observation: &Observation) -> bool {
        if !self.is_reached() {
            return true;
        }
        match observation {
            Observation::Lost { .. }
            | Observation::SourceChanged { .. }
            | Observation::TargetExited { .. } => true,
            // An interval may only name passes whose start is in the recording. The reader rejects
            // any other.
            Observation::Disk(interval) => {
                self.last_ended
                    .is_some_and(|last| interval.calls.contains(&last))
                    && interval
                        .calls
                        .iter()
                        .all(|call| Some(*call) <= self.last_begun)
            }
            // These define which tensors a disk event covers page by page, and which only as a
            // total.
            Observation::Graph(_) | Observation::Ram(_) => self.last_ended.is_some(),
            _ => false,
        }
    }

    fn update(&mut self, observation: &Observation) {
        match observation {
            // Each engine numbers its calls from 1.
            Observation::Start(_) => (self.last_begun, self.last_ended) = (None, None),
            Observation::PassBegan(pass) => self.last_begun = self.last_begun.max(Some(pass.call)),
            Observation::PassEnded(pass) => {
                self.ended += 1;
                self.last_ended = Some(pass.call);
            }
            Observation::Disk(_) if self.is_reached() => self.last_ended = None,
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
        recording.write(&line).unwrap();
        recording.finish().unwrap();
        fs::remove_file(&path).expect("a recording with content is kept");
    }

    #[test]
    fn create_errors_state_the_reason() {
        let dir = env::temp_dir().join(format!("tensortop-reasons-{}", process::id()));
        fs::create_dir(&dir).unwrap();
        let taken = dir.join("taken");
        fs::write(&taken, "an older recording").unwrap();
        for (path, reason) in [
            (taken.clone(), "the file already exists"),
            (dir.join("none/a"), "no such directory"),
            (taken.join("a"), "Not a directory"),
        ] {
            let error = Recording::create(&path).err().unwrap().to_string();
            assert_eq!(error, format!("Cannot write {}: {reason}", path.display()));
        }
        assert_eq!(fs::read(&taken).unwrap(), b"an older recording");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn limited_recording_includes_disk_reads_of_the_last_pass() {
        let mut passes = PassLimit::new(Some(2));
        let graph = r#"{"list":7,"model":1,"scheduler":1,"reads":[],"experts":[],"matched":0}"#;
        let ram = r#"{"ram":1,"at":9,"pages":[],"copies":[],"tables":[]}"#;
        let begin = |call| format!(r#"{{"begin":{call},"at":9,"list":7,"tokens":1,"outputs":1}}"#);
        let end = |call| format!(r#"{{"pass":{call},"ns":9,"experts":[],"rows":[]}}"#);
        let read = |calls| {
            format!(r#"{{"disk":{calls},"at":9,"model":1,"read":[],"gone":[],"tables":[]}}"#)
        };
        for (line, wanted) in [
            (graph.to_owned(), true),
            (begin(1), true),
            (end(1), true),
            (begin(2), true),
            (read("[1]"), true),
            // The disk reads of a long pass arrive in several events.
            (read("[2]"), true),
            (end(2), true),
            // The third pass is past the limit, and so is an interval that includes it.
            (graph.to_owned(), true),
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
            let observation = from_line(&line).unwrap().unwrap();
            assert_eq!(passes.includes(&observation), wanted, "{line}");
            if wanted {
                passes.update(&observation);
            }
        }
        assert_eq!(passes.ended, 2);
    }

    #[test]
    fn pass_limit_counts_the_passes_of_all_engines() {
        let mut passes = PassLimit::new(Some(3));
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
            let observation = from_line(&line).unwrap().unwrap();
            assert_eq!(passes.includes(&observation), wanted, "{line}");
            if wanted {
                passes.update(&observation);
            }
        }
        assert_eq!(passes.ended, 3);
    }

    #[test]
    fn recording_without_a_limit_keeps_everything() {
        let mut passes = PassLimit::new(None);
        let end = from_line(r#"{"pass":1,"ns":9,"experts":[],"rows":[]}"#);
        let end = end.unwrap().unwrap();
        for _ in 0..3 {
            assert!(passes.includes(&end) && !passes.is_reached());
            passes.update(&end);
        }
    }
}
