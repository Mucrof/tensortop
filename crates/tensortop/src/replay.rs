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
use tt_session::{CallNo, ModelNo, Observation, PassNo, Session, Time};
use tt_view::terminal::{self, End};
use tt_view::{Colours, Origin, Screen, Sessions};

use crate::say;

/// Memory limit for past passes. This is enough for more than an hour of a MoE model.
pub const KEEP_BYTES: usize = 256 << 20;

/// Number of passes to read past the requested one. The disk reads of a pass are recorded after the
/// next pass has started, and later still if several passes share an interval.
const BEYOND: u64 = 4;

/// Pause between two engines. The real gap is not recorded and could be hours.
const BETWEEN: Duration = Duration::from_secs(2);

pub fn replay(
    file: &Path,
    pass: Option<u64>,
    print: bool,
    colours: Colours,
) -> anyhow::Result<End> {
    if !print && !io::stdout().is_terminal() {
        bail!(
            "\"tensortop replay\" needs a terminal, but the output is redirected. \
             Use --print to print a single pass as text."
        );
    }
    let cannot_play = || format!("Cannot play {}", say::name(file));
    let recording = File::open(file)
        .map_err(|error| anyhow!(say::why(&error)))
        .with_context(cannot_play)?;
    let sessions = Arc::new(Sessions::new(KEEP_BYTES));
    let mut screen = Screen::new(colours, Origin::Recording);
    let player = Player::new(recording)
        .and_then(|player| player.prepare(&sessions, &mut screen, pass, print))
        .with_context(cannot_play)?;
    if print {
        let picture = screen.printed(&locked(&sessions.latest()), 80);
        let mut out = io::BufWriter::new(io::stdout().lock());
        terminal::print(&picture, colours, &mut out)?;
        out.flush()?;
        say_whether(player.lines.cut_off());
        return Ok(End::Quit);
    }
    let (fed, notes) = (Arc::clone(&sessions), screen.notes());
    let playing = thread::spawn(move || {
        let played = player.play(&fed);
        // Without a message, the last picture would look like the normal end of the recording.
        match &played {
            Ok(true) => notes.say_last("The recording is truncated here."),
            Ok(false) => {}
            Err(why) => notes.say_last(&format!("Playback has stopped: {why:#}.")),
        }
        played
    });
    let end = terminal::follow(&sessions, screen).context("Cannot use the terminal")?;
    // Don't wait for the rest of the recording.
    if playing.is_finished()
        && let Ok(played) = playing.join()
    {
        let cut_off =
            played.with_context(|| format!("Could not play {} to the end", say::name(file)))?;
        say_whether(cut_off);
    }
    Ok(end)
}

fn say_whether(cut_off: bool) {
    if cut_off {
        say::say(
            "The recording is truncated, for example because of a crash. \
             Everything before the cut was played.",
        );
    }
}

/// Lock poisoning can be ignored, because a panic in any thread ends the program.
fn locked(session: &Mutex<Session>) -> std::sync::MutexGuard<'_, Session> {
    session.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The model that a new screen would show, and the number of its latest pass.
fn latest(session: &Session) -> Option<(ModelNo, u64)> {
    let model = *session.models().first()?;
    Some((model, session.now(model)?.pass()?.no.0))
}

/// Reads a recording and feeds it to the sessions.
struct Player<R: Read> {
    lines: Reader<R>,
    /// The next observation, if it has been read but is not due yet.
    waiting: Option<Observation>,
    /// Start times of the passes that have not ended yet.
    began: BTreeMap<CallNo, Time>,
    /// Current position in the recording. Each engine has its own clock.
    now: Time,
}

impl<R: Read> Player<R> {
    fn new(recording: R) -> anyhow::Result<Player<R>> {
        Ok(Player {
            lines: Reader::new(recording).map_err(|error| anyhow!(say::why(&error)))?,
            waiting: None,
            began: BTreeMap::new(),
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
                let model = self.wind_to(sessions, pass)?;
                screen.stay_at(model, PassNo(pass));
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
        if self.waiting.is_none() {
            self.waiting = self.lines.next().transpose().map_err(|error| match error {
                ReadError::Io(error) => anyhow!(say::why(&error)),
                ReadError::Line { number, why } => anyhow!("line {number}: {why}"),
            })?;
        }
        Ok(self.waiting.as_ref().map(|next| self.time_of(next)))
    }

    /// Whether the next observation is the start of another engine.
    fn starts(&self) -> bool {
        matches!(self.waiting, Some(Observation::Start(_)))
    }

    /// Returns the time of an observation. Those without a time belong to the previous one.
    fn time_of(&self, observation: &Observation) -> Time {
        match observation {
            Observation::Start(_) | Observation::List(_) => self.now,
            Observation::ModelFound { at, .. }
            | Observation::ModelLoading { at, .. }
            | Observation::ModelLoaded { at, .. }
            | Observation::ModelGone { at, .. }
            | Observation::Lost { at, .. }
            | Observation::SourceChanged { at, .. }
            | Observation::TargetGone { at } => *at,
            Observation::Placed(placed) => placed.at,
            Observation::InRam(ram) => ram.at,
            Observation::PassBegan(pass) => pass.at,
            Observation::PassEnded(pass) => match self.began.get(&pass.call) {
                Some(began) => Time(began.0.saturating_add(pass.took_ns)),
                None => self.now,
            },
            Observation::Disk(period) => period.at,
            Observation::Alive(alive) => alive.at,
        }
    }

    /// Passes the next observation to the sessions.
    fn step(&mut self, sessions: &Sessions) -> anyhow::Result<()> {
        let Some(due) = self.next_due()? else {
            return Ok(());
        };
        self.now = self.now.max(due);
        let Some(next) = self.waiting.take() else {
            return Ok(());
        };
        match &next {
            Observation::Start(_) => self.now = Time(0),
            Observation::PassBegan(pass) => _ = self.began.insert(pass.call, pass.at),
            Observation::PassEnded(pass) => _ = self.began.remove(&pass.call),
            _ => {}
        }
        // This is still the number of the line that `next` came from: `next_due` only reads another
        // line if none is waiting.
        let line = self.lines.number();
        let taken = sessions.observe(next);
        taken.map_err(|why| anyhow!("line {line} contradicts earlier lines: {why}"))
    }

    /// Processes the observations at time 0, so that the first picture shows the model.
    fn begin(&mut self, sessions: &Sessions) -> anyhow::Result<()> {
        self.step(sessions)?;
        while self.next_due()? == Some(Time(0)) && !self.starts() {
            self.step(sessions)?;
        }
        Ok(())
    }

    /// Reads without waiting until the disk reads of `pass` are complete, and returns the model it
    /// belongs to. Passes are numbered per model, so this is the first model that has enough of
    /// them.
    fn wind_to(&mut self, sessions: &Sessions, pass: u64) -> anyhow::Result<ModelNo> {
        let mut last = None;
        loop {
            let is_over = self.next_due()?.is_none() || self.starts();
            let gone = match &self.waiting {
                Some(Observation::ModelGone { model, .. }) => Some(*model),
                _ => None,
            };
            let begins = matches!(self.waiting, Some(Observation::PassBegan(_)));
            if is_over || begins || gone.is_some() {
                let shown = latest(&locked(&sessions.latest()));
                if let Some((model, latest)) = shown.filter(|(_, latest)| *latest >= pass) {
                    // The next line could put another model on the screen.
                    let goes = is_over || gone == Some(model);
                    if goes || latest >= pass.saturating_add(BEYOND) {
                        return Ok(model);
                    }
                }
                last = last.max(shown.map(|(_, latest)| latest));
            }
            if self.waiting.is_none() {
                break;
            }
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
        while let Some(due) = self.next_due()? {
            if self.starts() {
                thread::sleep(BETWEEN);
                (start, from) = (Instant::now(), Time(0));
            } else {
                let due = Duration::from_nanos(due.0.saturating_sub(from.0));
                thread::sleep(due.saturating_sub(start.elapsed()));
            }
            self.step(sessions)?;
        }
        Ok(self.lines.cut_off())
    }
}
