//! What the engine does, and what a reader has to know to read the map right: a word at the top,
//! and sentences below the map.

use tt_model::Model;
use tt_session::{
    EngineState, Facts, Pass, PassEnd, PassNo, Presence, Reason, Source, SourceState,
};

use crate::Origin;
use crate::live::SMALLEST;
use crate::moment::{Loaded, Moment};
use crate::paper::columns;
use crate::words::{self, bytes, count, plain, several};

/// The words at the right of the first line. An engine that waits must not look like a source that
/// went silent, so every state has a word of its own. That something was lost stands here as well,
/// because this line is on every page, and the sentence about it does not always find room.
pub(crate) fn word(moment: &Moment) -> String {
    let engine = moment.engine;
    let lasts = words::since(engine.now.0.saturating_sub(engine.since.0));
    let state = match engine.state {
        // What it did last is no answer to what it does now.
        _ if lost_sight(moment) => "NOT FOLLOWED".to_owned(),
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
        words.push("MADE UP");
    }
    if moment.origin == Origin::Recording {
        words.push("REPLAY");
    }
    if moment.paused && !moment.printed {
        words.push("PAUSED");
    }
    // Passes that arrive are the usual case, and the other words say more. A recording that is over
    // is one all the same. Beside one pass that is printed, no word is about what came after it.
    let usual = engine.state == EngineState::Live || lost_sight(moment);
    let is_past = moment.paused && moment.printed;
    if !is_past && (!usual || (moment.origin == Origin::Live && !moment.paused)) {
        words.push(&state);
    }
    let words = words.join(" ");
    if moment.losses.values().any(|lost| *lost > 0) {
        format!("{words}, NUMBERS MISSING")
    } else {
        words
    }
}

/// Nothing is observed any more, and the engine had not ended when it last was.
fn lost_sight(moment: &Moment) -> bool {
    moment.over && moment.engine.state != EngineState::Ended
}

/// What was found out while a page about a model was drawn.
pub(crate) struct Found<'a> {
    /// About all tensors together. The lines above every such page say it.
    pub whole: &'a Facts,
    /// Why it is not known of something on this page whether it was used.
    pub unknown_use: &'a [Reason],
    /// The page counts how many of the last passes used something.
    pub counts: bool,
}

/// About bytes from the disk that are not certain. Another program read the file meanwhile, or passes
/// ran of which nobody knows what they read. The numbers do not say which of the two it was.
const UNCERTAIN: &str = "Some of what came from the disk may have been read for something else.";

const SEES_NOTHING: &str = "tensortop cannot see what the engine uses";

/// Why nobody can see what the engine uses, for those who follow it without a screen.
pub fn sees_nothing(reason: &Reason) -> String {
    match reason {
        // This one has a remedy.
        Reason::NoFile => {
            "The file of the engine's model was not found. Name it with --model.".to_owned()
        }
        reason => format!("{SEES_NOTHING}: {}.", why(reason)),
    }
}

/// So far the kernel reads ahead when a disk asks for nothing else.
/// KERNEL(7.0, 7.4): include/linux/pagemap.h VM_READAHEAD_PAGES
const USUAL: u64 = 128 << 10;

/// How far the kernel reads ahead decides how much comes from the disk that no pass uses.
pub(crate) fn read_ahead(ahead: u64) -> String {
    let (what, usual) = (bytes(ahead), bytes(USUAL));
    match ahead {
        USUAL => format!("The disk is set to read {usual} ahead, as usual."),
        0 => format!("The disk is set to read nothing ahead. The usual value is {usual}."),
        _ => format!("The disk is set to read {what} ahead. The usual value is {usual}."),
    }
}

/// The sentences that belong on every page, the most important first.
pub(crate) fn notes(moment: &Moment) -> Vec<String> {
    let next = "Another engine has come. Press End to see it.";
    let next = moment.has_next.then(|| next.to_owned());
    let notes = moment.notes.iter().cloned();
    next.into_iter().chain(notes).collect()
}

/// The sentences, the most important first. Each can stand alone and fits the smallest window,
/// because there can be room for one line only. No two of them are about the same thing.
pub(crate) fn sentences(moment: &Moment, found: Option<Found>) -> Vec<String> {
    let mut lines = notes(moment);
    match (&moment.model, moment.paused) {
        (Some(loaded), true) => {
            // One sentence about the End key is enough.
            if !moment.printed && !moment.has_next {
                lines.push(looking_back(moment, loaded));
            }
            if loaded.presence == Presence::Gone {
                lines.push("This model is not loaded any more.".to_owned());
            }
            lines.extend(loaded.pass.and_then(end_not_seen));
        }
        _ if lost_sight(moment) => {}
        _ => lines.extend(about_engine(moment)),
    }
    let model = moment.model.as_ref();
    let passes = model.map(|loaded| loaded.window.passes);
    if passes == Some(0) && found.as_ref().is_some_and(|found| found.counts) {
        lines.push("No pass has generated a token yet, so there is nothing to count.".to_owned());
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

/// The sentences that stand on the map alone. No other page shows all of the model, and none of them
/// is needed to read a number right.
pub(crate) fn about_the_model(
    moment: &Moment,
    loaded: &Loaded,
    whole: &Facts,
    dense: bool,
) -> Vec<String> {
    let mut lines = Vec::new();
    if let (Some(place), several @ 2..) = (loaded.place, loaded.models) {
        let other = if several == 2 {
            "m to see the other"
        } else {
            "m to see the next"
        };
        let press = press(moment, other);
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
        lines.push("This model has no experts. Every token uses all of its layers.".to_owned());
    }
    lines
}

/// The word at the top says that numbers are missing, and this says how to find out which.
pub(crate) fn losses(moment: &Moment) -> Option<String> {
    let lost = moment.losses.values();
    let lost = lost.fold(0_u64, |sum, lost| sum.saturating_add(*lost));
    let press = press(moment, "s to see of what");
    let sentence = || several(lost, "observation is", "observations are");
    (lost > 0).then(|| format!("{} missing.{press}", sentence()))
}

/// The same source tells both, so most of the time one reason stands for the two of them.
fn unknown_pages(moment: &Moment) -> Vec<String> {
    let why = |source| match moment.sources.get(&source) {
        Some(SourceState::Missing(why)) => Some(why),
        _ => None,
    };
    let [ram, disk] = [Source::Ram, Source::Disk].map(why);
    let say = |what: &str, why| because(moment, &format!("{what} is not known"), why);
    if let Some(why) = ram.filter(|_| ram == disk) {
        return vec![say("What is in RAM and what comes from the disk", why)];
    }
    let ram = ram.map(|why| say("What is in RAM", why));
    let disk = disk.map(|why| say("What comes from the disk", why));
    ram.into_iter().chain(disk).collect()
}

fn looking_back(moment: &Moment, loaded: &Loaded) -> String {
    let (Some(pass), Some((oldest, latest))) = (loaded.pass, loaded.kept) else {
        return "No pass is kept. Press End to return.".to_owned();
    };
    match latest.0.saturating_sub(pass.no.0) {
        0 => {
            let go_on = match moment.origin {
                Origin::Live => "to follow the engine again",
                Origin::Recording => "to go on",
            };
            format!("This is the latest pass. Press End {go_on}.")
        }
        back if pass.no == oldest && oldest != PassNo(1) => {
            let back = several(back, "pass", "passes");
            format!("{back} back, and no earlier one is kept. Press End to return.")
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
    // Its passes say nothing about the model that the engine computes now.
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
        // The model can have passes from before it was loaded again.
        EngineState::Waiting | EngineState::Idle => match pass {
            Some(pass) => match end_not_seen(pass) {
                Some(sentence) => sentence,
                None => "The engine waits for a request. The map shows the last pass.".to_owned(),
            },
            None if recorded => "No pass has begun yet.".to_owned(),
            None => "Attached. Send the engine a request and the map fills.".to_owned(),
        },
        EngineState::Working => {
            "This pass still runs, and its numbers grow until it ends.".to_owned()
        }
        EngineState::NoPasses => {
            "The engine is busy, but tensortop sees no pass. It may be loading a model.".to_owned()
        }
        EngineState::NoModel => {
            let target = moment.start.and_then(|start| start.target.as_ref());
            let program = target.map(|target| plain(&target.program));
            let program = program.unwrap_or_else(|| "The engine".to_owned());
            let map = match loaded {
                Some(_) => " The map shows the last one.",
                // Nobody can ask an engine of which only a recording is left.
                None if recorded => "",
                None => " Ask it something and the map appears.",
            };
            format!("{program} has no model loaded.{map}")
        }
        EngineState::Loading => loads(moment, loaded),
        EngineState::Ended => ended(moment),
    })
}

/// How far the load has come is seen by what is in RAM of the model.
fn loads(moment: &Moment, loaded: Option<&Loaded>) -> String {
    let ram_known = moment.sources.get(&Source::Ram) == Some(&SourceState::Working);
    let sentence = match loaded.map(|loaded| (loaded.presence, loaded.pass)) {
        Some((Presence::Loading, Some(_))) => {
            "The engine loads the model again. The map shows the last pass."
        }
        Some((Presence::Loading, None)) if ram_known => {
            "The engine loads the model. The map shows what is in RAM so far."
        }
        Some((Presence::Loading, None)) => "The engine loads the model.",
        Some((Presence::Loaded | Presence::Gone, _)) => "The engine loads another model.",
        None => "The engine loads a model.",
    };
    sentence.to_owned()
}

/// An error in the engine can have ended the pass. The first passes after attaching can also have
/// ended before anybody looked for it, so no reason is given.
fn end_not_seen(pass: &Pass) -> Option<String> {
    (pass.end == PassEnd::BrokenOff)
        .then(|| "Nobody saw the end of this pass, so what it used is not known.".to_owned())
}

fn ended(moment: &Moment) -> String {
    let kept = moment.model.as_ref().and_then(|loaded| loaded.kept);
    let ended = match kept {
        Some((_, latest)) => {
            let passes = several(latest.0, "pass", "passes");
            format!("The engine ended after {passes}.")
        }
        None => "The engine ended.".to_owned(),
    };
    if moment.awaits_next {
        return format!("{ended} The map goes on with the next one.");
    }
    let Some((oldest, _)) = kept else {
        return ended;
    };
    match oldest {
        _ if moment.printed => ended,
        PassNo(1) => format!("{ended} You can go back to the first one."),
        PassNo(oldest) => {
            let oldest = count(oldest);
            format!("{ended} You can go back as far as pass {oldest}.")
        }
    }
}

fn unknown_experts(moment: &Moment, reason: &Reason) -> Vec<String> {
    match reason {
        Reason::ComputedOnGpu => vec![
            "The GPU computes the experts, so tensortop cannot see which ones ran.".to_owned(),
            "To see them, start the engine with --cpu-moe. That changes its speed.".to_owned(),
        ],
        // The state of the engine or of the pass says it already, and the words beside a table do.
        Reason::NotEnded | Reason::RowsAreText => Vec::new(),
        _ => vec![because(moment, "Which experts ran is not known", reason)],
    }
}

/// A sentence with its reason. When that is long, it has to be looked up, because the smallest
/// window can have a single line for all of it. What is printed has room for any.
fn because(moment: &Moment, sentence: &str, reason: &Reason) -> String {
    let full = format!("{sentence}: {}.", why(reason));
    if moment.printed || columns(&full) + 2 <= SMALLEST.0 {
        full
    } else {
        format!("{sentence}. Press s to see why.")
    }
}

/// What a key does, to follow another sentence. Empty when nobody can press it.
fn press(moment: &Moment, what: &str) -> String {
    if moment.printed {
        String::new()
    } else {
        format!(" Press {what}.")
    }
}

/// Why something is not known, as the end of a sentence.
pub(crate) fn why(reason: &Reason) -> String {
    match reason {
        Reason::NeedsRoot => "that needs root".to_owned(),
        Reason::KernelLacks(what) => format!("this kernel has no {}", plain(what)),
        Reason::KernelRefused(what) => format!("the kernel refused {}", plain(what)),
        Reason::EngineLacks(what) => format!("this engine has no {}", plain(what)),
        Reason::UnknownLayout(what) => {
            format!(
                "the engine's structures are not the known ones ({})",
                plain(what)
            )
        }
        Reason::OtherFile(name) => {
            format!(
                "the engine reads the model from another file, {}",
                plain(name)
            )
        }
        Reason::NoFile => "its model file was not found".to_owned(),
        Reason::BadFile(what) => {
            format!("its model file cannot be read ({})", plain(what))
        }
        Reason::ComputedOnGpu => "the GPU computes them".to_owned(),
        Reason::LongPass { followed } => {
            let tokens = several((*followed).into(), "token", "tokens");
            format!("tensortop follows only the first {tokens} of a pass")
        }
        Reason::Lost { records } => {
            format!("{} lost", several(*records, "record was", "records were"))
        }
        Reason::NotEnded => "nobody has seen the end of the pass".to_owned(),
        Reason::RowsAreText => "the rows are the text itself".to_owned(),
        Reason::NotAsked => "they were left out with --no-experts".to_owned(),
    }
}

/// The name of a model, which a file or a recording states.
pub(crate) fn name(model: &Model) -> String {
    match model.name() {
        "" => "a model without a name".to_owned(),
        name => plain(name),
    }
}
