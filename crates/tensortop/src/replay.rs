//! Plays back a recording at its original speed.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, IsTerminal, Read, Write};
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, anyhow, bail};
use tt_session::recording::{ReadError, Reader};
use tt_session::{CallId, InvalidObservation, ModelId, Observation, PassNumber, Session, Time};
use tt_view::terminal::{self, ExitReason};
use tt_view::{ColorSupport, Origin, Screen, Sessions};

use crate::message;

/// Memory limit for past passes. This is enough for more than an hour of a MoE model.
pub const MAX_HISTORY_BYTES: usize = 256 << 20;

/// Number of passes to read past the requested one. The disk reads of a pass are recorded after the
/// next pass has started, and later still if several passes share an interval.
const EXTRA_PASSES: u64 = 4;

/// Pause between two engines. The real gap is not recorded and could be hours.
const ENGINE_GAP: Duration = Duration::from_secs(2);

pub fn replay(
    file: &Path,
    pass: Option<u64>,
    print: bool,
    colors: ColorSupport,
) -> anyhow::Result<ExitReason> {
    if !print && !io::stdout().is_terminal() {
        bail!(
            "\"tensortop replay\" needs a terminal, but the output is redirected. \
             Use --print to print a single pass as text."
        );
    }
    let error_text = || format!("Cannot play {}", message::file_name(file));
    let recording = File::open(file)
        .map_err(|error| anyhow!(message::file_error(&error)))
        .with_context(error_text)?;
    let sessions = Arc::new(Sessions::new(MAX_HISTORY_BYTES));
    let mut screen = Screen::new(colors, Origin::Recording);
    let player = Player::new(recording)
        .and_then(|player| player.prepare(&sessions, &mut screen, pass, print))
        .with_context(error_text)?;
    if print {
        let picture = screen.draw_full(&lock(&sessions.latest()), 80);
        let mut out = io::BufWriter::new(io::stdout().lock());
        terminal::print(&picture, colors, &mut out)?;
        out.flush()?;
        warn_if_truncated(player.lines.is_truncated());
        return Ok(ExitReason::Quit);
    }
    let (player_sessions, notes) = (Arc::clone(&sessions), screen.notes());
    let playing = thread::spawn(move || {
        let played = player.play(&player_sessions);
        // Without a message, the last picture would look like the normal end of the recording.
        match &played {
            Ok(true) => notes.add_last("The recording is truncated here."),
            Ok(false) => {}
            Err(error) => notes.add_last(&format!("Playback has stopped: {error:#}.")),
        }
        played
    });
    let end = terminal::show_sessions(&sessions, screen).context("Cannot use the terminal")?;
    // Don't wait for the rest of the recording.
    if playing.is_finished()
        && let Ok(played) = playing.join()
    {
        let cut_off = played
            .with_context(|| format!("Could not play {} to the end", message::file_name(file)))?;
        warn_if_truncated(cut_off);
    }
    Ok(end)
}

fn warn_if_truncated(cut_off: bool) {
    if cut_off {
        message::print_message(
            "The recording is truncated, for example because of a crash. \
             Everything before the cut was played.",
        );
    }
}

/// Explains why a line of a recording can't be read.
pub fn read_error(error: ReadError) -> anyhow::Error {
    match error {
        ReadError::Io(error) => anyhow!(message::file_error(&error)),
        ReadError::Line { number, error } => anyhow!("line {number}: {error}"),
    }
}

/// Explains why an observation is impossible after the ones before it.
pub fn contradiction(line: u64, error: &InvalidObservation) -> anyhow::Error {
    anyhow!("line {line} contradicts earlier lines: {error}")
}

/// Lock poisoning can be ignored, because a panic in any thread ends the program.
fn lock(session: &Mutex<Session>) -> std::sync::MutexGuard<'_, Session> {
    session.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The model that a new screen would show, and the number of its latest pass.
fn latest(session: &Session) -> Option<(ModelId, u64)> {
    let model = *session.models().first()?;
    Some((model, latest_pass(session, model)?))
}

fn latest_pass(session: &Session, model: ModelId) -> Option<u64> {
    Some(session.current(model)?.pass()?.number.0)
}

/// Reads a recording and feeds it to the sessions.
struct Player<R: Read> {
    lines: Reader<R>,
    /// The next observation, if it has been read but is not due yet.
    next_observation: Option<Observation>,
    /// Start times of the passes that have not ended yet.
    start_times: BTreeMap<CallId, Time>,
    /// Current position in the recording. Each engine has its own clock.
    now: Time,
}

impl<R: Read> Player<R> {
    fn new(recording: R) -> anyhow::Result<Player<R>> {
        Ok(Player {
            lines: Reader::new(recording).map_err(|error| anyhow!(message::file_error(&error)))?,
            next_observation: None,
            start_times: BTreeMap::new(),
            now: Time(0),
        })
    }

    /// Reads everything that the first picture needs, without waiting.
    fn prepare(
        mut self,
        sessions: &Sessions,
        screen: &mut Screen,
        pass: Option<u64>,
        print: bool,
    ) -> anyhow::Result<Player<R>> {
        if self.next_due()?.is_none() {
            bail!("the recording is empty");
        }
        match pass {
            Some(pass) => {
                let model = self.skip_to(sessions, pass)?;
                screen.select_pass(model, PassNumber(pass));
            }
            None if print => {
                while self.next_due()?.is_some() {
                    self.step(sessions)?;
                }
            }
            None => self.begin(sessions)?,
        }
        Ok(self)
    }

    /// Returns the time of the next observation, or `None` at the end of the recording.
    fn next_due(&mut self) -> anyhow::Result<Option<Time>> {
        if self.next_observation.is_none() {
            self.next_observation = self.lines.next().transpose().map_err(read_error)?;
        }
        Ok(self
            .next_observation
            .as_ref()
            .map(|next| self.time_of(next)))
    }

    /// Whether the next observation is the start of another engine.
    fn is_engine_start(&self) -> bool {
        matches!(self.next_observation, Some(Observation::Start(_)))
    }

    /// Returns the time of an observation. Those without a time belong to the previous one.
    fn time_of(&self, observation: &Observation) -> Time {
        match observation {
            Observation::Start(_) | Observation::Graph(_) => self.now,
            Observation::ModelFound { at, .. }
            | Observation::ModelLoading { at, .. }
            | Observation::ModelLoaded { at, .. }
            | Observation::ModelUnloaded { at, .. }
            | Observation::Lost { at, .. }
            | Observation::SourceChanged { at, .. }
            | Observation::TargetExited { at } => *at,
            Observation::LocationsFound(placed) => placed.at,
            Observation::Ram(ram) => ram.at,
            Observation::PassBegan(pass) => pass.at,
            Observation::PassEnded(pass) => {
                let start = self.start_times.get(&pass.call);
                let end = start.zip(pass.duration_ns);
                end.map_or(self.now, |(start, ns)| Time(start.0.saturating_add(ns)))
            }
            Observation::Disk(interval) => interval.end,
            Observation::Accessed(window) => window.end,
            Observation::Counters(counters) => counters.at,
        }
    }

    /// Passes the next observation to the sessions.
    fn step(&mut self, sessions: &Sessions) -> anyhow::Result<()> {
        let Some(due_time) = self.next_due()? else {
            return Ok(());
        };
        self.now = self.now.max(due_time);
        let Some(next) = self.next_observation.take() else {
            return Ok(());
        };
        match &next {
            Observation::Start(_) => self.now = Time(0),
            Observation::PassBegan(pass) => _ = self.start_times.insert(pass.call, pass.at),
            Observation::PassEnded(pass) => _ = self.start_times.remove(&pass.call),
            _ => {}
        }
        // This is still the number of the line that `next` came from: `next_due` only reads another
        // line if none is waiting.
        let line = self.lines.number();
        let result = sessions.observe(next);
        result.map_err(|error| contradiction(line, &error))
    }

    /// Processes the observations at time 0, so that the first picture shows the model.
    fn begin(&mut self, sessions: &Sessions) -> anyhow::Result<()> {
        self.step(sessions)?;
        while self.next_due()? == Some(Time(0)) && !self.is_engine_start() {
            self.step(sessions)?;
        }
        Ok(())
    }

    /// Reads without waiting until the disk reads of `pass` are complete, and returns the model it
    /// belongs to. Passes are numbered per model, so this is the first model that has enough of
    /// them.
    fn skip_to(&mut self, sessions: &Sessions, pass: u64) -> anyhow::Result<ModelId> {
        let (mut selected, mut last, mut has_begun) = (None, None, false);
        loop {
            let is_over = self.next_due()?.is_none() || self.is_engine_start();
            let unloaded = match &self.next_observation {
                Some(Observation::ModelUnloaded { model, .. }) => Some(*model),
                _ => None,
            };
            if is_over || has_begun || unloaded.is_some() {
                let session = sessions.latest();
                let session = lock(&session);
                let shown = latest(&session);
                // Later on, a larger model can take its place on the screen.
                let has_enough = shown.filter(|(_, latest)| *latest >= pass);
                selected = selected.or(has_enough.map(|(model, _)| model));
                if let Some(model) = selected {
                    // After the next line, the model could be gone.
                    let removes_model = is_over || unloaded == Some(model);
                    let has_extra_passes = latest_pass(&session, model)
                        .is_some_and(|latest| latest >= pass.saturating_add(EXTRA_PASSES));
                    if removes_model || has_extra_passes {
                        return Ok(model);
                    }
                }
                last = last.max(shown.map(|(_, latest)| latest));
            }
            if self.next_observation.is_none() {
                break;
            }
            has_begun = matches!(self.next_observation, Some(Observation::PassBegan(_)));
            self.step(sessions)?;
        }
        match last {
            Some(last) => bail!("there is no pass {pass}, the last one is {last}"),
            None => bail!("it contains no passes"),
        }
    }

    /// Plays the rest at the recorded speed. Returns whether the recording is cut off.
    fn play(mut self, sessions: &Sessions) -> anyhow::Result<bool> {
        let (mut start, mut from) = (Instant::now(), self.now);
        while let Some(due_time) = self.next_due()? {
            if self.is_engine_start() {
                thread::sleep(ENGINE_GAP);
                (start, from) = (Instant::now(), Time(0));
            } else {
                let delay = Duration::from_nanos(due_time.0.saturating_sub(from.0));
                thread::sleep(delay.saturating_sub(start.elapsed()));
            }
            self.step(sessions)?;
        }
        Ok(self.lines.is_truncated())
    }
}
