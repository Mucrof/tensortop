//! The state of the engine: a short label in the title line, and messages below the map that help
//! to interpret it.

use tt_model::Model;
use tt_session::{
    EngineState, Facts, Pass, PassEnd, PassNo, Presence, Reason, Source, SourceState,
};

use crate::Origin;
use crate::live::SMALLEST;
use crate::moment::{Loaded, Moment};
use crate::paper::columns;
use crate::words::{self, bytes, count, plain, several};

/// Returns the label at the right end of the title line. Every engine state has its own, so that an
/// idle engine doesn't look like a broken source. Lost observations are mentioned here too, because
/// the title is on every page, while the message about them doesn't always fit.
pub(crate) fn word(moment: &Moment) -> String {
    let engine = moment.engine;
    let lasts = words::since(engine.now.0.saturating_sub(engine.since.0));
    let state = match engine.state {
        // The last known state says nothing about the present.
        _ if lost_sight(moment) => "DETACHED".to_owned(),
        EngineState::Waiting => "WAITING".to_owned(),
        EngineState::Live => "LIVE".to_owned(),
        EngineState::Working => format!("WORKING {lasts}"),
        EngineState::Idle => format!("IDLE {lasts}"),
        EngineState::NoPasses => "NO PASSES".to_owned(),
        EngineState::NoModel => "NO MODEL".to_owned(),
        EngineState::Loading => "LOADING".to_owned(),
        EngineState::Ended => "ENDED".to_owned(),
    };
    let mut words = Vec::new();
    if moment.start.is_some_and(|start| start.made_up) {
        words.push("SYNTHETIC");
    }
    if moment.origin == Origin::Recording {
        words.push("REPLAY");
    }
    if moment.paused && !moment.printed {
        words.push("PAUSED");
    }
    // LIVE and DETACHED are left out if REPLAY or PAUSED is shown, because that says enough. If
    // a single pass is printed, the state of the engine after that pass is irrelevant.
    let usual = engine.state == EngineState::Live || lost_sight(moment);
    let is_past = moment.paused && moment.printed;
    if !is_past && (!usual || (moment.origin == Origin::Live && !moment.paused)) {
        words.push(&state);
    }
    let words = words.join(" ");
    if moment.losses.values().any(|lost| *lost > 0) {
        format!("{words}, DATA LOST")
    } else {
        words
    }
}

/// Whether tracing has stopped while the engine was still running.
fn lost_sight(moment: &Moment) -> bool {
    moment.over && moment.engine.state != EngineState::Ended
}

/// Results of drawing a page about a model. The messages below the page depend on them.
pub(crate) struct Found<'a> {
    /// Facts about all tensors, taken together, as shown at the top of the page.
    pub whole: &'a Facts,
    /// Why it's unknown for some parts of the page whether they were used.
    pub unknown_use: &'a [Reason],
    /// The page shows how many of the last passes used something.
    pub counts: bool,
}

/// Shown if some of the disk reads may not belong to the passes. Either another process read the
/// file at the same time, or there were passes that we know nothing about. The data doesn't show
/// which of the two it was.
const UNCERTAIN: &str = "Some of these disk reads may belong to other passes or programs.";

const SEES_NOTHING: &str = "Tensor usage is unavailable";

/// Explains why tensor usage can't be observed, for commands that have no screen.
pub fn sees_nothing(reason: &Reason) -> String {
    match reason {
        // The user can fix this one.
        Reason::NoFile => "The model file was not found. Pass its path with --model.".to_owned(),
        reason => format!("{SEES_NOTHING}: {}.", why(reason)),
    }
}

/// The kernel's default read-ahead, which applies unless a disk has its own setting.
/// KERNEL(7.0, 7.4): include/linux/pagemap.h VM_READAHEAD_PAGES
const USUAL: u64 = 128 << 10;

/// Describes the read-ahead setting of the disk. It determines how much data is read from disk that
/// no pass uses.
pub(crate) fn read_ahead(ahead: u64) -> String {
    let (what, usual) = (bytes(ahead), bytes(USUAL));
    match ahead {
        USUAL => format!("The disk read-ahead is {usual}, the default."),
        0 => format!("The disk read-ahead is off. The default is {usual}."),
        _ => format!("The disk read-ahead is {what}. The default is {usual}."),
    }
}

/// Messages that belong on every page, most important first.
pub(crate) fn notes(moment: &Moment) -> Vec<String> {
    let next = "Another engine is active. Press End to switch to it.";
    let next = moment.has_next.then(|| next.to_owned());
    let notes = moment.notes.iter().cloned();
    next.into_iter().chain(notes).collect()
}

/// All messages for a page, most important first. Each one is self-contained and fits into the
/// smallest window, because there may only be room for a single line. No two of them are about the
/// same thing.
pub(crate) fn sentences(moment: &Moment, found: Option<Found>) -> Vec<String> {
    let mut lines = notes(moment);
    match (&moment.model, moment.paused) {
        (Some(loaded), true) => {
            // The message about the next engine already mentions the End key.
            if !moment.printed && !moment.has_next {
                lines.push(looking_back(loaded));
            }
            if loaded.presence == Presence::Gone {
                lines.push("This model has been unloaded.".to_owned());
            }
            lines.extend(loaded.pass.and_then(end_not_seen));
        }
        _ if lost_sight(moment) => {}
        _ => lines.extend(about_engine(moment)),
    }
    let model = moment.model.as_ref();
    let passes = model.map(|loaded| loaded.window.passes);
    if passes == Some(0) && found.as_ref().is_some_and(|found| found.counts) {
        lines.push("No token has been generated yet, so there are no counts.".to_owned());
    }
    lines.extend(losses(moment));
    let Some(found) = found else {
        return lines;
    };
    if found.whole.disk.is_some_and(|disk| disk.uncertain) {
        lines.push(UNCERTAIN.to_owned());
    }
    let unknown = found.unknown_use.iter();
    lines.extend(unknown.flat_map(|reason| unknown_experts(moment, reason)));
    lines.extend(unknown_pages(moment));
    lines
}

/// Messages that are only shown on the map, because it's the only page about the whole model. None
/// of them is needed to interpret the numbers.
pub(crate) fn about_the_model(
    moment: &Moment,
    loaded: &Loaded,
    whole: &Facts,
    dense: bool,
) -> Vec<String> {
    let mut lines = Vec::new();
    if let (Some(place), several @ 2..) = (loaded.place, loaded.models) {
        let press = press(moment, "m to switch");
        lines.push(format!("Model {place} of {several}.{press}"));
    }
    if whole.disk.is_some_and(|disk| disk.read_bytes > 0) {
        let ahead = loaded.read_ahead_bytes;
        lines.extend(ahead.filter(|bytes| *bytes != USUAL).map(read_ahead));
    }
    let used = loaded
        .pass
        .is_some_and(|pass| matches!(pass.end, PassEnd::Took { .. }));
    if dense && used {
        lines.push("This model is dense, so every token uses all of its layers.".to_owned());
    }
    lines
}

/// Returns how many observations were lost and which page has the details. The title only says that
/// numbers are missing.
pub(crate) fn losses(moment: &Moment) -> Option<String> {
    let lost = moment.losses.values();
    let lost = lost.fold(0_u64, |sum, lost| sum.saturating_add(*lost));
    let press = press(moment, "s for details");
    (lost > 0).then(|| format!("{} lost.{press}", several(lost, "event was", "events were")))
}

/// Both sources usually fail for the same reason, which is then only mentioned once.
fn unknown_pages(moment: &Moment) -> Vec<String> {
    let why = |source| match moment.sources.get(&source) {
        Some(SourceState::Missing(why)) => Some(why),
        _ => None,
    };
    let [ram, disk] = [Source::Ram, Source::Disk].map(why);
    let say = |what: &str, why| because(moment, &format!("{what} unknown"), why);
    if let Some(why) = ram.filter(|_| ram == disk) {
        return vec![say("RAM usage and disk reads are", why)];
    }
    let ram = ram.map(|why| say("RAM usage is", why));
    let disk = disk.map(|why| say("Disk reads are", why));
    ram.into_iter().chain(disk).collect()
}

fn looking_back(loaded: &Loaded) -> String {
    let (Some(pass), Some((oldest, latest))) = (loaded.pass, loaded.kept) else {
        return "There are no passes to show. Press End to return.".to_owned();
    };
    match latest.0.saturating_sub(pass.no.0) {
        0 => "This is the latest pass. Press End to resume.".to_owned(),
        back if pass.no == oldest && oldest != PassNo(1) => {
            let back = several(back, "pass", "passes");
            format!("{back} back, the oldest pass in memory. Press End to return.")
        }
        back => format!(
            "{} back. Press End to return.",
            several(back, "pass", "passes")
        ),
    }
}

fn about_engine(moment: &Moment) -> Option<String> {
    let loaded = moment.model.as_ref();
    let pass = loaded.and_then(|loaded| loaded.pass);
    let recorded = moment.origin == Origin::Recording;
    // The passes of an unloaded model say nothing about what the engine is running now.
    let is_gone = loaded.is_some_and(|loaded| loaded.presence == Presence::Gone);
    let blind = match moment.sources.get(&Source::Tensors) {
        Some(SourceState::Missing(why)) if pass.is_none() || is_gone => Some(match why {
            Reason::NoFile if !recorded => sees_nothing(why),
            why => because(moment, SEES_NOTHING, why),
        }),
        _ => None,
    };
    Some(match moment.engine.state {
        EngineState::Live => return pass.and_then(end_not_seen),
        EngineState::Waiting | EngineState::NoPasses | EngineState::NoModel if blind.is_some() => {
            return blind;
        }
        // A model that was loaded again can already have passes from before.
        EngineState::Waiting | EngineState::Idle => match pass {
            Some(pass) => match end_not_seen(pass) {
                Some(sentence) => sentence,
                None => "Waiting for a request. The map shows the last pass.".to_owned(),
            },
            None if recorded => "No passes yet.".to_owned(),
            None => "Attached. Send a request to the engine to see its passes.".to_owned(),
        },
        EngineState::Working => {
            "This pass is still running, so its numbers are incomplete.".to_owned()
        }
        EngineState::NoPasses => {
            "The engine is busy, but no pass was detected. It may be loading a model.".to_owned()
        }
        EngineState::NoModel => {
            let target = moment.start.and_then(|start| start.target.as_ref());
            let program = target.map(|target| plain(&target.program));
            let program = program.unwrap_or_else(|| "The engine".to_owned());
            let map = match loaded {
                Some(_) => " The map shows the last one.",
                // The engine of a recording can't be sent a request.
                None if recorded => "",
                None => " Send it a request to load one.",
            };
            format!("{program} has no model loaded.{map}")
        }
        EngineState::Loading => loads(moment, loaded),
        EngineState::Ended => ended(moment),
    })
}

/// The map shows the progress of a load, because it shows which parts of the model are in RAM.
fn loads(moment: &Moment, loaded: Option<&Loaded>) -> String {
    let ram_known = moment.sources.get(&Source::Ram) == Some(&SourceState::Working);
    let sentence = match loaded.map(|loaded| (loaded.presence, loaded.pass)) {
        Some((Presence::Loading, Some(_))) => {
            "The engine is reloading the model. The map shows the last pass."
        }
        Some((Presence::Loading, None)) if ram_known => {
            "The engine is loading the model. The map shows what is in RAM so far."
        }
        Some((Presence::Loading, None)) => "The engine is loading the model.",
        Some((Presence::Loaded | Presence::Gone, _)) => "The engine is loading another model.",
        None => "The engine is loading a model.",
    };
    sentence.to_owned()
}

/// Doesn't give a reason, because it's unknown: the pass may have failed, or it may have ended
/// before the probe for its end was attached. The address for that probe is only known after the
/// first compute call.
fn end_not_seen(pass: &Pass) -> Option<String> {
    (pass.end == PassEnd::BrokenOff)
        .then(|| "The end of this pass was not recorded, so its usage is unknown.".to_owned())
}

fn ended(moment: &Moment) -> String {
    let kept = moment.model.as_ref().and_then(|loaded| loaded.kept);
    let ended = match kept {
        Some((_, latest)) => {
            let passes = several(latest.0, "pass", "passes");
            format!("The engine exited after {passes}.")
        }
        None => "The engine exited.".to_owned(),
    };
    if moment.awaits_next {
        return format!("{ended} Waiting for the next one.");
    }
    let Some((oldest, _)) = kept else {
        return ended;
    };
    match oldest {
        _ if moment.printed => ended,
        PassNo(1) => format!("{ended} All passes are still available."),
        PassNo(oldest) => {
            let oldest = count(oldest);
            format!("{ended} Passes from {oldest} on are still available.")
        }
    }
}

fn unknown_experts(moment: &Moment, reason: &Reason) -> Vec<String> {
    match reason {
        Reason::ComputedOnGpu => vec![
            "The GPU computes the experts, so their usage is unknown.".to_owned(),
            "Start the engine with --cpu-moe to see it. This changes the speed.".to_owned(),
        ],
        // Already covered by the message about the pass, or by the text next to the embedding
        // table.
        Reason::NotEnded | Reason::RowsAreText => Vec::new(),
        _ => vec![because(moment, "Expert usage is unknown", reason)],
    }
}

/// Adds the reason to a sentence. If the result doesn't fit into one line of the smallest window,
/// it refers to the sources page instead. Printed output has no such limit.
fn because(moment: &Moment, sentence: &str, reason: &Reason) -> String {
    let full = format!("{sentence}: {}.", why(reason));
    if moment.printed || columns(&full) + 2 <= SMALLEST.0 {
        full
    } else {
        format!("{sentence}. Press s for details.")
    }
}

/// A hint about a key, to be appended to a message. Empty for printed output.
fn press(moment: &Moment, what: &str) -> String {
    if moment.printed {
        String::new()
    } else {
        format!(" Press {what}.")
    }
}

/// Why something is unknown, worded as the end of a sentence.
pub(crate) fn why(reason: &Reason) -> String {
    match reason {
        Reason::NeedsRoot => "root is required".to_owned(),
        Reason::KernelLacks(what) => format!("this kernel has no {}", plain(what)),
        Reason::KernelRefused(what) => format!("the kernel rejected {}", plain(what)),
        Reason::EngineLacks(what) => format!("this engine has no {}", plain(what)),
        Reason::UnknownLayout(what) => {
            format!(
                "unknown layout of the engine's data structures ({})",
                plain(what)
            )
        }
        Reason::OtherFile(name) => {
            format!(
                "the engine reads the model from a different file, {}",
                plain(name)
            )
        }
        Reason::NoFile => "the model file was not found".to_owned(),
        Reason::BadFile(what) => {
            format!("the model file can't be read ({})", plain(what))
        }
        Reason::ComputedOnGpu => "they are computed on the GPU".to_owned(),
        Reason::LongPass { followed } => {
            let tokens = several((*followed).into(), "token", "tokens");
            format!("only the first {tokens} of a pass are traced")
        }
        Reason::Lost { records } => {
            format!("{} lost", several(*records, "event was", "events were"))
        }
        Reason::NotEnded => "the end of the pass was not recorded".to_owned(),
        Reason::RowsAreText => "the row numbers would reveal the text".to_owned(),
        Reason::NotAsked => "disabled by --no-experts".to_owned(),
    }
}

/// Returns the name of a model for display. It comes from a file, so it has to be escaped.
pub(crate) fn name(model: &Model) -> String {
    match model.name() {
        "" => "unnamed model".to_owned(),
        name => plain(name),
    }
}
