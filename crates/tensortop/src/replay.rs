//! Plays a recording on a screen, at the speed at which it was made.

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

/// The memory for earlier passes. It holds more than an hour of a model with experts.
pub const KEEP_BYTES: usize = 256 << 20;

/// So many passes are read beyond the one that was asked for, because what a pass read from the disk
/// is told after the next one has begun, and later still when they share a period.
const BEYOND: u64 = 4;

/// So long the end of an engine is shown before the next one comes. How long it took is not recorded,
/// and nobody wants to wait for hours.
const BETWEEN: Duration = Duration::from_secs(2);

pub fn replay(
    file: &Path,
    pass: Option<u64>,
    print: bool,
    colours: Colours,
) -> anyhow::Result<End> {
    if !print && !io::stdout().is_terminal() {
        bail!(
            "A recording is played on a terminal, and the output does not go to one. \
             Add --print to print one picture as text."
        );
    }
    let cannot_play = || format!("tensortop cannot play {}", say::name(file));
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
        // Without a word the last picture would look like the end of what the engine did.
        match &played {
            Ok(true) => notes.say_last("The recording breaks off here. Its end is missing."),
            Ok(false) => {}
            Err(why) => {
                notes.say_last(&format!("The recording cannot be played further: {why:#}."))
            }
        }
        played
    });
    let end = terminal::follow(&sessions, screen).context("The screen has ended")?;
    // Nobody waits for the rest of a recording.
    if playing.is_finished()
        && let Ok(played) = playing.join()
    {
        let cut_off = played
            .with_context(|| format!("tensortop could not play {} to its end", say::name(file)))?;
        say_whether(cut_off);
    }
    Ok(end)
}

fn say_whether(cut_off: bool) {
    if cut_off {
        say::say(
            "The recording breaks off in the middle, as after a crash. \
             Everything before that was played.",
        );
    }
}

/// Nothing leaves a session half changed here: a panic ends the program.
fn locked(session: &Mutex<Session>) -> std::sync::MutexGuard<'_, Session> {
    session.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The model that a new screen would show, and the number of its latest pass.
fn latest(session: &Session) -> Option<(ModelNo, u64)> {
    let model = *session.models().first()?;
    Some((model, session.now(model)?.pass()?.no.0))
}

/// A recording on its way to the screen.
struct Player<R: Read> {
    lines: Reader<R>,
    /// An observation that was read before its time.
    waiting: Option<Observation>,
    /// When the passes began that have not ended.
    began: BTreeMap<CallNo, Time>,
    /// How far the engine has come that is shown. Each has a clock of its own.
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

    /// Plays without waiting as far as the first picture needs it.
    fn prepare(
        mut self,
        sessions: &Sessions,
        screen: &mut Screen,
        pass: Option<u64>,
        print: bool,
    ) -> anyhow::Result<Player<R>> {
        if self.next_due()?.is_none() {
            bail!("there is nothing in it");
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

    /// When the next observation is due. None at the end of the recording.
    fn next_due(&mut self) -> anyhow::Result<Option<Time>> {
        if self.waiting.is_none() {
            self.waiting = self.lines.next().transpose().map_err(|error| match error {
                ReadError::Io(error) => anyhow!(say::why(&error)),
                ReadError::Line { number, why } => anyhow!("line {number}: {why}"),
            })?;
        }
        Ok(self.waiting.as_ref().map(|next| self.time_of(next)))
    }

    /// Whether the next observation begins the part of another engine.
    fn starts(&self) -> bool {
        matches!(self.waiting, Some(Observation::Start(_)))
    }

    /// A line without a time belongs to the one before it.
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

    /// Hands the next observation on.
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
        // Nothing was read since then: another line is read only when none is waiting.
        let line = self.lines.number();
        let taken = sessions.observe(next);
        taken.map_err(|why| anyhow!("line {line}: it contradicts what stands before it: {why}"))
    }

    /// Takes in what is known at the beginning, so that the first picture shows the model.
    fn begin(&mut self, sessions: &Sessions) -> anyhow::Result<()> {
        self.step(sessions)?;
        while self.next_due()? == Some(Time(0)) && !self.starts() {
            self.step(sessions)?;
        }
        Ok(())
    }

    /// Goes on without waiting until enough is known about a pass, and says which model it belongs
    /// to. Every model counts its own passes, so this is the one of the first model that has so many.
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
                    // With the next line another model can take the place of this one on the screen.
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
            Some(last) => bail!("it has no pass {pass}, the last one is {last}"),
            None => bail!("it has no passes at all"),
        }
    }

    /// Goes on at the speed of the recording. Whether it was cut off.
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
