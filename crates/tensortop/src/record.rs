//! Records the observations of an engine to a file.

use std::collections::BTreeSet;
use std::fs::File;
use std::io;
use std::mem;
use std::ops::ControlFlow;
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
use tt_view::terminal::ExitReason;
use tt_view::{no_accesses_message, no_encoders_message, no_tensors_message, recording_messages};

use crate::engines::{Until, reason, select_for_tracing, trace, tracing_error};
use crate::message;
use crate::options::TraceArgs;
use crate::user_file::{self, DeleteOnDrop};

/// An open recording file.
pub struct Recording {
    path: PathBuf,
    writer: Writer<File>,
    /// Time of the last flush.
    last_flush: Instant,
    /// Deletes the file if nothing was recorded.
    cleanup: DeleteOnDrop,
}

impl Recording {
    /// Creates the file. Fails if it exists.
    pub fn create(path: &Path) -> anyhow::Result<Recording> {
        let (file, cleanup) = user_file::create(path)?;
        let writer = Writer::new(file);
        Ok(Recording {
            path: path.to_owned(),
            writer: writer.with_context(|| format!("Cannot write {}", message::file_name(path)))?,
            last_flush: Instant::now(),
            cleanup,
        })
    }

    /// Writes one observation. The file is flushed once a second, so a crash loses at most the last
    /// second.
    pub fn write(&mut self, observation: &Observation) -> io::Result<()> {
        self.writer.write(observation)?;
        self.cleanup.keep();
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
    if let (Some(_), Some(error)) = (most_passes, engine.passes_error()) {
        bail!(
            "The passes of process {pid} can't be traced: {}",
            reason(error)
        );
    }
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
    let mut lost_events: u64 = 0;
    let text_warning = if args.options.text {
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
    let mut traced_pid = None;
    let end = trace(
        args,
        first,
        Until::AllExited,
        &stop,
        |_| {},
        |observation| {
            match &observation {
                Observation::Start(start) => {
                    // This also replaces the value of the previous engine.
                    let mut sources = start.sources.iter();
                    let tensors = sources.find(|(source, _)| *source == Source::Tensors);
                    unavailable = tensors.and_then(|(_, state)| tensors_unavailable(state));
                    let now = start.target.as_ref().map_or(pid, |target| target.pid);
                    let messages = match traced_pid.replace(now) {
                        None => mem::take(&mut begins),
                        Some(before) if before == now => {
                            vec!["It has loaded ggml, so its passes can be traced now.".to_owned()]
                        }
                        Some(_) => {
                            vec![format!("Switched to process {now}, which is working now.")]
                        }
                    };
                    for message in messages {
                        message::print_message(&message);
                    }
                    // If the requested number of passes can't be reached, the recording ends with
                    // an error message.
                    if unavailable.is_none() || most_passes.is_none() {
                        for message in recording_messages(&start.sources) {
                            message::print_message(&message);
                        }
                    }
                }
                Observation::SourceChanged {
                    source: Source::Tensors,
                    state,
                    ..
                } => {
                    unavailable = tensors_unavailable(state);
                    if let Some(message) = unavailable.as_ref().filter(|_| most_passes.is_none()) {
                        message::print_message(message);
                    }
                }
                Observation::SourceChanged {
                    source: Source::Accessed,
                    state: SourceState::Unavailable(reason),
                    ..
                } => message::print_message(&no_accesses_message(reason)),
                Observation::SourceChanged {
                    source: Source::Encoders,
                    state: SourceState::Unavailable(reason),
                    ..
                } => message::print_message(&no_encoders_message(reason)),
                Observation::Lost { count, .. } => lost_events = lost_events.saturating_add(*count),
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
    message::print_message(&summary(out, passes.ended, lost_events));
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

/// Returns the last message, which says whether the recording is complete.
fn summary(out: &Path, pass_count: u64, lost_events: u64) -> String {
    let passes = match pass_count {
        1 => "1 pass".to_owned(),
        count => format!("{count} passes"),
    };
    let lost = match lost_events {
        0 => String::new(),
        1 => " 1 event was lost, so the recording is incomplete.".to_owned(),
        count => format!(" {count} events were lost, so the recording is incomplete."),
    };
    format!("Recorded {passes} to {}.{lost}", message::file_name(out))
}

/// Returns why the tensors that a pass uses are unknown, or `None` if they are known.
fn tensors_unavailable(state: &SourceState) -> Option<String> {
    match state {
        SourceState::Unavailable(reason) => Some(no_tensors_message(reason)),
        _ => None,
    }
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
    /// The compute calls without input tokens that haven't ended, for example those of an encoder for
    /// images. They don't count, so that the limit is the number of passes of the text model.
    without_tokens: BTreeSet<CallId>,
}

impl PassLimit {
    fn new(max: Option<u64>) -> PassLimit {
        PassLimit {
            max,
            ended: 0,
            last_begun: None,
            last_ended: None,
            without_tokens: BTreeSet::new(),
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
            Observation::Start(_) => {
                (self.last_begun, self.last_ended) = (None, None);
                self.without_tokens.clear();
            }
            Observation::PassBegan(pass) => {
                self.last_begun = self.last_begun.max(Some(pass.call));
                if pass.tokens == 0 {
                    self.without_tokens.insert(pass.call);
                }
            }
            Observation::PassEnded(pass) => {
                if !self.without_tokens.remove(&pass.call) {
                    self.ended += 1;
                    self.last_ended = Some(pass.call);
                }
            }
            Observation::Disk(_) if self.is_reached() => self.last_ended = None,
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{env, fs, process};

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
    fn summary_mentions_lost_events() {
        let complete = summary(Path::new("file"), 2, 0);
        assert_eq!(complete, "Recorded 2 passes to file.");
        let incomplete = summary(Path::new("file"), 1, 40);
        let expected =
            "Recorded 1 pass to file. 40 events were lost, so the recording is incomplete.";
        assert_eq!(incomplete, expected);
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

    /// The encoder of a draft model has no input tokens. The end of a call can be reported after the
    /// next one has begun.
    #[test]
    fn pass_limit_ignores_calls_without_tokens() {
        let mut passes = PassLimit::new(Some(1));
        let begin = |call, tokens| {
            format!(r#"{{"begin":{call},"at":9,"list":7,"tokens":{tokens},"outputs":0}}"#)
        };
        let end = |call| format!(r#"{{"pass":{call},"ns":9,"experts":[],"rows":[]}}"#);
        for (line, is_reached) in [
            (begin(1, 0), false),
            (begin(2, 3), false),
            (end(1), false),
            (end(2), true),
        ] {
            passes.update(&from_line(&line).unwrap().unwrap());
            assert_eq!(passes.is_reached(), is_reached, "{line}");
        }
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
