//! The state of the engine: a short label in the title line, and messages below the map that help
//! to interpret it.

use tt_model::{Model, Piece};
use tt_session::{
    Accessed, CacheLookups, EngineState, LoadState, Pass, PassEnd, PassNumber, Reason, Session,
    Source, SourceState, Stats,
};

use crate::Origin;
use crate::canvas::display_width;
use crate::format::{self, bytes, count, escape, percent, plural};
use crate::frame_data::{FrameData, ShownModel, all_tensors};
use crate::layout::has_adapters;
use crate::live::MIN_SIZE;

/// Returns the label at the right end of the title line. Every engine state has its own, so that an
/// idle engine doesn't look like a broken source. Lost observations are mentioned here too, because
/// the title is on every page, while the message about them doesn't always fit.
pub(crate) fn label(frame: &FrameData) -> String {
    let engine = frame.engine;
    let lasts = format::elapsed(engine.now.0.saturating_sub(engine.since.0));
    let state = match engine.state {
        // The last known state says nothing about the present.
        _ if is_detached(frame) => "DETACHED".to_owned(),
        // These two are only derived from the lack of passes.
        EngineState::Waiting | EngineState::NoPasses if shows_accesses(frame) => {
            "ACCESSED BITS".to_owned()
        }
        EngineState::Waiting | EngineState::NoPasses if passes_are_unavailable(frame) => {
            "FILE ONLY".to_owned()
        }
        EngineState::Waiting => "WAITING".to_owned(),
        EngineState::Live => "LIVE".to_owned(),
        EngineState::Working => format!("WORKING {lasts}"),
        EngineState::Encoding => format!("ENCODING {lasts}"),
        EngineState::Idle => format!("IDLE {lasts}"),
        EngineState::NoPasses => "NO PASSES".to_owned(),
        EngineState::NoModel => "NO MODEL".to_owned(),
        EngineState::Loading => "LOADING".to_owned(),
        EngineState::Ended => "ENDED".to_owned(),
    };
    let mut parts = Vec::new();
    if frame.start.is_some_and(|start| start.is_synthetic) {
        parts.push("SYNTHETIC");
    }
    if frame.origin == Origin::Recording {
        parts.push("REPLAY");
    }
    if frame.paused && !frame.printed {
        parts.push("PAUSED");
    }
    // LIVE and DETACHED are left out if REPLAY or PAUSED is shown, because that says enough. If
    // a single pass is printed, the state of the engine after that pass is irrelevant.
    let is_normal = engine.state == EngineState::Live || is_detached(frame);
    let is_past = frame.paused && frame.printed;
    if !is_past && (!is_normal || (frame.origin == Origin::Live && !frame.paused)) {
        parts.push(&state);
    }
    let text = parts.join(" ");
    if frame.losses.values().any(|lost| *lost > 0) {
        format!("{text}, DATA LOST")
    } else {
        text
    }
}

/// Whether tracing has stopped while the engine was still running.
fn is_detached(frame: &FrameData) -> bool {
    frame.is_finished && frame.engine.state != EngineState::Ended
}

/// Whether the passes of the shown model aren't traced. The pages about it then only show how much of
/// the file is in RAM and what is read from disk.
pub(crate) fn passes_are_unavailable(frame: &FrameData) -> bool {
    let has_no_pass = |shown: &ShownModel| shown.pass.is_none();
    frame.model.as_ref().is_some_and(has_no_pass)
        && (no_tensors_reason(frame).is_some()
            || shows_encoder(frame) && !encoders_are_traced(frame))
}

/// Whether the pages are about an encoder for images or audio.
fn shows_encoder(frame: &FrameData) -> bool {
    let model = frame.model.as_ref();
    model.is_some_and(|shown| shown.model.is_encoder())
}

/// Recordings by earlier versions don't contain the passes of encoders.
fn encoders_are_traced(frame: &FrameData) -> bool {
    frame.sources.get(&Source::Encoders) == Some(&SourceState::Working)
}

/// Whether the pages show what the CPU accessed, because the passes can't be traced.
fn shows_accesses(frame: &FrameData) -> bool {
    let model = frame.model.as_ref();
    model.is_some_and(|shown| shown.accessed.is_some())
}

/// Returns why tensor usage can't be observed, which needs the compute graph of each pass.
fn no_tensors_reason<'a>(frame: &'a FrameData) -> Option<&'a Reason> {
    match frame.sources.get(&Source::Tensors) {
        Some(SourceState::Unavailable(reason)) => Some(reason),
        _ => None,
    }
}

/// Returns a message if the pages are about an encoder, because its file can have any name.
fn encoder_message(frame: &FrameData) -> Option<&'static str> {
    shows_encoder(frame).then(|| match frame.sources.get(&Source::Encoders) {
        None | Some(SourceState::Off) => {
            "This recording doesn't contain the passes for images and audio."
        }
        Some(_) => "This multimodal projector only runs for images or audio.",
    })
}

/// Explains why the passes of an encoder for images or audio are missing.
pub fn no_encoders_message(reason: &Reason) -> String {
    match reason {
        // The user can fix this one.
        Reason::NoFile => {
            "The encoder's file (mmproj) was not found. Pass its path with --model.".to_owned()
        }
        reason => format!("{NO_ENCODERS}: {}.", reason_text(reason)),
    }
}

/// Replaces the list of passes if there is none.
pub(crate) fn no_passes_message(frame: &FrameData) -> String {
    match (no_tensors_reason(frame), encoder_message(frame)) {
        (Some(reason), _) => format!(
            "The passes of this engine can't be traced: {}.",
            reason_text(reason)
        ),
        (None, Some(message)) => match frame.sources.get(&Source::Encoders) {
            Some(SourceState::Working) => format!("No passes yet. {message}"),
            Some(SourceState::Unavailable(reason)) => no_encoders_message(reason),
            None | Some(SourceState::Off) => message.to_owned(),
        },
        (None, None) => "No passes yet.".to_owned(),
    }
}

/// Results of drawing a page about a model. The messages below the page depend on them.
pub(crate) struct PageFindings<'a> {
    /// Facts about all tensors, taken together, as shown at the top of the page.
    pub total: &'a Stats,
    /// Why it's unknown for some parts of the page whether they were used.
    pub unknown_reasons: &'a [Reason],
    /// The page shows how many of the last passes used something.
    pub shows_use_counts: bool,
}

/// Shown if some of the disk reads may not belong to the passes. Either another process read the
/// file at the same time, or there were passes that we know nothing about, or the file is on ZFS,
/// which has its own cache. The data doesn't show which of these it was.
const UNCERTAIN: &str =
    "Some of these reads may be for other passes or programs, or ZFS cache hits.";
/// The same if there are no passes to which the reads could belong.
const UNCERTAIN_WITHOUT_PASS: &str =
    "Some of these reads may be for other programs, or ZFS cache hits.";

const NO_TENSORS: &str = "Tensor usage is unavailable";
const NO_ENCODERS: &str = "Passes for images and audio are unknown";
const NO_ACCESSES: &str = "Accessed tensors are unknown";

/// Explains why tensor usage can't be observed, for commands that have no screen.
pub fn no_tensors_message(reason: &Reason) -> String {
    match reason {
        // The user can fix this one.
        Reason::NoFile => "The model file was not found. Pass its path with --model.".to_owned(),
        reason => format!("{NO_TENSORS}: {}.", reason_text(reason)),
    }
}

/// The same for the accessed bits. Only needed if the user has enabled them.
pub fn no_accesses_message(reason: &Reason) -> String {
    format!("{NO_ACCESSES}: {}.", reason_text(reason))
}

/// Explains what a recording won't contain. The argument has the state of the sources at its start.
pub fn recording_messages(sources: &[(Source, SourceState)]) -> Vec<String> {
    let state = |wanted| {
        let found = sources.iter().find(|(source, _)| *source == wanted);
        found.map_or(&SourceState::Off, |(_, state)| state)
    };
    let mut messages = Vec::new();
    let accessed = state(Source::Accessed);
    if let SourceState::Unavailable(reason) = state(Source::Tensors) {
        let tensors = no_tensors_message(reason);
        let file = "which parts of the model file are in RAM and what is read from disk";
        messages.push(match accessed {
            SourceState::Working => format!(
                "{tensors} The recording will show which tensors and experts the engine accesses, \
                 {file}."
            ),
            SourceState::Off => format!(
                "{tensors} The recording will only show {file}. Use --accessed-bits to also \
                 record which tensors the engine accesses."
            ),
            SourceState::Unavailable(_) => {
                format!("{tensors} The recording will only show {file}.")
            }
        });
    }
    if let SourceState::Unavailable(reason) = accessed {
        messages.push(no_accesses_message(reason));
    }
    messages
}

/// The kernel's default read-ahead, which applies unless a disk has its own setting.
/// KERNEL(7.0, 7.4): include/linux/pagemap.h VM_READAHEAD_PAGES
const DEFAULT_READ_AHEAD: u64 = 128 << 10;

/// Describes the read-ahead setting of the disk. It determines how much data is read from disk that
/// no pass uses.
pub(crate) fn read_ahead_text(read_ahead_bytes: u64) -> String {
    let (detail, default) = (bytes(read_ahead_bytes), bytes(DEFAULT_READ_AHEAD));
    match read_ahead_bytes {
        DEFAULT_READ_AHEAD => format!("The disk read-ahead is {default}, the default."),
        0 => format!("The disk read-ahead is off. The default is {default}."),
        _ => format!("The disk read-ahead is {detail}. The default is {default}."),
    }
}

/// Messages that belong on every page, most important first.
pub(crate) fn common_messages(frame: &FrameData) -> Vec<String> {
    let next = "Another engine is active. Press End to switch to it.";
    let next = frame.has_next.then(|| next.to_owned());
    let notes = frame.notes.iter().cloned();
    next.into_iter().chain(notes).collect()
}

/// All messages for a page, most important first. Each one is self-contained and fits into the
/// smallest window, because there may only be room for a single line. No two of them are about the
/// same thing.
pub(crate) fn page_messages(frame: &FrameData, findings: Option<PageFindings>) -> Vec<String> {
    let mut lines = common_messages(frame);
    match (&frame.model, frame.paused) {
        (Some(shown), true) => {
            // The message about the next engine already mentions the End key.
            if !frame.printed && !frame.has_next {
                lines.push(history_message(shown));
            }
            if shown.load_state == LoadState::Unloaded {
                lines.push("This model has been unloaded.".to_owned());
            }
            lines.extend(shown.pass.and_then(missing_end_message));
            lines.extend(shown.pass.and_then(unknown_time_message));
        }
        _ if is_detached(frame) => {}
        _ => lines.extend(engine_message(frame)),
    }
    let model = frame.model.as_ref();
    let passes = model.map(|shown| shown.window.passes);
    if let Some(message) = encoder_message(frame) {
        lines.push(message.to_owned());
    } else if passes == Some(0)
        && findings
            .as_ref()
            .is_some_and(|findings| findings.shows_use_counts)
    {
        lines.push("No token has been generated yet, so there are no counts.".to_owned());
    }
    lines.extend(losses_text(frame));
    let Some(findings) = findings else {
        return lines;
    };
    if let Some((shown, accessed)) = model.and_then(|shown| Some((shown, shown.accessed.as_ref()?)))
    {
        let accessed = accessed(&all_tensors(shown.model));
        lines.extend(access_messages(frame, &accessed, findings.total));
    }
    if findings.total.disk.is_some_and(|disk| disk.uncertain) {
        let has_pass = model.is_some_and(|shown| shown.pass.is_some());
        let message = match has_pass {
            true => UNCERTAIN,
            false => UNCERTAIN_WITHOUT_PASS,
        };
        lines.push(message.to_owned());
    }
    let unknown = findings.unknown_reasons.iter();
    lines.extend(unknown.flat_map(|reason| expert_messages(frame, reason)));
    lines.extend(source_messages(frame));
    lines
}

/// Returns how many passes can't be shown, because they used another llama.cpp context. Otherwise it
/// would look as if the engine had only run the others.
pub(crate) fn passes_left_out_text(shown: &ShownModel) -> Option<String> {
    let one = "pass of another llama.cpp context is";
    let several = "passes of another llama.cpp context are";
    let passes = shown.passes_left_out;
    (passes > 0).then(|| format!("{} not shown.", plural(passes, one, several)))
}

/// Messages that are only shown on the map, because it's the only page about the whole model. None
/// of them is needed to interpret the numbers.
pub(crate) fn model_messages(
    frame: &FrameData,
    shown: &ShownModel,
    total: &Stats,
    dense: bool,
) -> Vec<String> {
    let mut lines = Vec::new();
    if passes_are_unavailable(frame) && shown.load_state == LoadState::Loaded {
        // The engine may have copied tensors to anonymous memory.
        lines.push(match shows_accesses(frame) {
            true => {
                let hint = key_hint(frame, "s for details");
                format!("Passes can't be traced, only accesses to the model file.{hint}")
            }
            false => "The map only shows the file: what is in RAM, and what is read from disk."
                .to_owned(),
        });
    }
    lines.extend(passes_left_out_text(shown));
    if let (Some(index), several @ 2..) = (shown.position, shown.model_count) {
        let hint = key_hint(frame, "m to switch");
        lines.push(format!("Model {index} of {several}.{hint}"));
    }
    match (shown.cache_lookups)(&all_tensors(shown.model)) {
        Some(lookups) => lines.push(cache_text(&lookups)),
        None if shown.uses_expert_cache => lines.push(
            "Used experts that aren't in RAM can be in the engine's expert cache.".to_owned(),
        ),
        None => {}
    }
    if total.disk.is_some_and(|disk| disk.read_bytes > 0) {
        let read_ahead_bytes = shown.read_ahead_bytes;
        lines.extend(
            read_ahead_bytes
                .filter(|bytes| *bytes != DEFAULT_READ_AHEAD)
                .map(read_ahead_text),
        );
    }
    let used = shown
        .pass
        .is_some_and(|pass| matches!(pass.end, PassEnd::Completed { .. }));
    if dense && used && shown.has_text() {
        lines.push("This model is dense, so every token uses all of its layers.".to_owned());
    }
    lines
}

/// Returns how many of the used experts of a pass were in the engine's expert cache, and the size of
/// all experts in it.
fn cache_text(lookups: &CacheLookups) -> String {
    let used = plural(lookups.used, "used expert was", "used experts were");
    format!(
        "Expert cache: {} of {used} in it ({}). It holds {}.",
        count(lookups.hits),
        percent(lookups.hits, lookups.used),
        bytes(lookups.cached_bytes)
    )
}

/// Explains accesses that are missing or unknown, so that these tensors don't look unused. The
/// arguments describe all tensors together.
fn access_messages(frame: &FrameData, accessed: &Accessed, total: &Stats) -> Vec<String> {
    let is_notable = |bytes: u64| bytes > total.size_bytes / 100;
    let mut lines = Vec::new();
    // Nothing has been accessed yet if the engine was idle since tensortop has attached.
    let is_in_use =
        accessed.accessed_bytes > 0 || accessed.never_seen_bytes < accessed.not_seen_bytes;
    let never = accessed.never_seen_bytes + accessed.not_mapped_bytes;
    if is_in_use && is_notable(never) {
        // llama.cpp repacks tensors when it loads a model.
        let never = bytes(never);
        lines.push(format!(
            "No access to {never} has been seen so far. The engine may read a copy."
        ));
    }
    if is_notable(accessed.shared_bytes) {
        let hint = key_hint(frame, "s for details");
        lines.push(format!(
            "Experts or tensors in the same page can't be told apart.{hint}"
        ));
    }
    if total.disk.is_some_and(|disk| disk.evicted_bytes > 0) {
        lines.push(
            "The kernel evicts pages of the model, so accesses may be missing or unknown."
                .to_owned(),
        );
    }
    lines
}

/// Returns how many observations were lost and which page has the details. The title only says that
/// numbers are missing.
pub(crate) fn losses_text(frame: &FrameData) -> Option<String> {
    let lost = frame.losses.values();
    let lost = lost.fold(0_u64, |sum, lost| sum.saturating_add(*lost));
    let hint = key_hint(frame, "s for details");
    (lost > 0).then(|| format!("{} lost.{hint}", plural(lost, "event was", "events were")))
}

/// The RAM usage and the disk reads usually fail for the same reason, which is then only mentioned
/// once.
fn source_messages(frame: &FrameData) -> Vec<String> {
    let reason = |source| match frame.sources.get(&source) {
        Some(SourceState::Unavailable(reason)) => Some(reason),
        _ => None,
    };
    let [ram, disk, accessed] = [Source::Ram, Source::Disk, Source::Accessed].map(reason);
    let say = |message: &str, reason| with_reason(frame, message, reason);
    // If nothing can be traced, there's another message about that.
    let encoders = reason(Source::Encoders).filter(|_| no_tensors_reason(frame).is_none());
    let encoders = encoders.map(|reason| match reason {
        Reason::NoFile if frame.origin == Origin::Live => no_encoders_message(reason),
        reason => say(NO_ENCODERS, reason),
    });
    // Only if the user has enabled this source. Otherwise it's off.
    let accessed = accessed.map(|reason| say(NO_ACCESSES, reason));
    if let Some(reason) = ram.filter(|_| ram == disk) {
        let both = say("RAM usage and disk reads are unknown", reason);
        return encoders.into_iter().chain([both]).chain(accessed).collect();
    }
    let ram = ram.map(|reason| say("RAM usage is unknown", reason));
    let disk = disk.map(|reason| say("Disk reads are unknown", reason));
    let all = encoders.into_iter().chain(ram).chain(disk);
    all.chain(accessed).collect()
}

fn history_message(shown: &ShownModel) -> String {
    let (Some(pass), Some((oldest, latest))) = (shown.pass, shown.available_passes) else {
        return "There are no passes to show. Press End to return.".to_owned();
    };
    match latest.0.saturating_sub(pass.number.0) {
        0 => "This is the latest pass. Press End to resume.".to_owned(),
        passes_back if pass.number == oldest && oldest != PassNumber(1) => {
            let distance = plural(passes_back, "pass", "passes");
            format!("{distance} back, the oldest pass in memory. Press End to return.")
        }
        passes_back => format!(
            "{} back. Press End to return.",
            plural(passes_back, "pass", "passes")
        ),
    }
}

fn engine_message(frame: &FrameData) -> Option<String> {
    let shown = frame.model.as_ref();
    let pass = shown.and_then(|shown| shown.pass);
    let recorded = frame.origin == Origin::Recording;
    // The passes of an unloaded model say nothing about what the engine is running now.
    let is_unloaded = shown.is_some_and(|shown| shown.load_state == LoadState::Unloaded);
    let unavailable = no_tensors_reason(frame).filter(|_| pass.is_none() || is_unloaded);
    let unavailable = unavailable.map(|reason| match reason {
        Reason::NoFile if !recorded => no_tensors_message(reason),
        reason => with_reason(frame, NO_TENSORS, reason),
    });
    Some(match frame.engine.state {
        EngineState::Live => {
            return pass
                .and_then(|pass| missing_end_message(pass).or_else(|| unknown_time_message(pass)));
        }
        // The map has its own message about this.
        EngineState::Waiting | EngineState::NoPasses if shows_accesses(frame) => return None,
        EngineState::Waiting | EngineState::NoPasses | EngineState::NoModel
            if unavailable.is_some() =>
        {
            return unavailable;
        }
        // A model that was loaded again can already have passes from before.
        EngineState::Waiting | EngineState::Idle => match pass {
            Some(pass) => match missing_end_message(pass) {
                Some(message) => message,
                None => "Waiting for a request. The map shows the last pass.".to_owned(),
            },
            // There's another message about this.
            None if encoder_message(frame).is_some() => return None,
            None if recorded => "No passes yet.".to_owned(),
            None => "Attached. Send a request to the engine to see its passes.".to_owned(),
        },
        EngineState::Working | EngineState::Encoding
            if pass.is_some_and(|pass| pass.end == PassEnd::Running) =>
        {
            "This pass is still running, so its numbers are incomplete.".to_owned()
        }
        // The shown pass is over, or the model hasn't had one yet.
        EngineState::Encoding => "The engine is encoding an image or audio.".to_owned(),
        EngineState::Working => "The engine is computing another pass.".to_owned(),
        // For example, the encoder in a model file by Ollama can't always be traced.
        EngineState::NoPasses => {
            "No pass was detected. The engine may be loading a model or encoding an image."
                .to_owned()
        }
        EngineState::NoModel => {
            let target = frame.start.and_then(|start| start.target.as_ref());
            let program = target.map(|target| escape(&target.program));
            let program = program.unwrap_or_else(|| "The engine".to_owned());
            let map = match shown {
                Some(_) => " The map shows the last one.",
                // The engine of a recording can't be sent a request.
                None if recorded => "",
                None => " Send it a request to load one.",
            };
            format!("{program} has no model loaded.{map}")
        }
        EngineState::Loading => loading_message(frame, shown),
        EngineState::Ended => exit_message(frame),
    })
}

/// The map shows the progress of a load, because it shows which parts of the model are in RAM.
fn loading_message(frame: &FrameData, shown: Option<&ShownModel>) -> String {
    let ram_known = frame.sources.get(&Source::Ram) == Some(&SourceState::Working);
    let message = match shown.map(|shown| (shown.load_state, shown.pass)) {
        Some((LoadState::Loading, Some(_))) => {
            "The engine is reloading the model. The map shows the last pass."
        }
        Some((LoadState::Loading, None)) if ram_known => {
            "The engine is loading the model. The map shows what is in RAM so far."
        }
        Some((LoadState::Loading, None)) => "The engine is loading the model.",
        Some((LoadState::Loaded | LoadState::Unloaded, _)) => {
            "The engine is loading another model."
        }
        None => "The engine is loading a model.",
    };
    message.to_owned()
}

/// Doesn't give a reason, because it's unknown: the pass may have failed, or it may have ended
/// before the probe for its end was attached. The address for that probe is only known after the
/// first compute call has begun, and only the next call shows that the first one is over.
fn missing_end_message(pass: &Pass) -> Option<String> {
    (pass.end == PassEnd::Missing)
        .then(|| "The end of this pass was not recorded, so its usage is unknown.".to_owned())
}

/// llama.cpp hands the parts of a long prompt to the GPU one after another, and only waits for the
/// last one. The time of the first pass after attaching can be unknown as well, also without a GPU.
fn unknown_time_message(pass: &Pass) -> Option<String> {
    let message = "The exact start or end of this pass is unknown, so no time is shown.";
    (pass.end == PassEnd::Completed { ns: None }).then(|| message.to_owned())
}

fn exit_message(frame: &FrameData) -> String {
    let kept = frame
        .model
        .as_ref()
        .and_then(|shown| shown.available_passes);
    let ended = match kept {
        Some((_, latest)) => {
            let passes = plural(latest.0, "pass", "passes");
            format!("The engine exited after {passes}.")
        }
        None => "The engine exited.".to_owned(),
    };
    if frame.awaits_next {
        return format!("{ended} Waiting for the next one.");
    }
    let Some((oldest, _)) = kept else {
        return ended;
    };
    match oldest {
        _ if frame.printed => ended,
        PassNumber(1) => format!("{ended} All passes are still available."),
        PassNumber(oldest) => {
            let oldest = count(oldest);
            format!("{ended} Passes from {oldest} on are still available.")
        }
    }
}

fn expert_messages(frame: &FrameData, reason: &Reason) -> Vec<String> {
    let has_adapters = frame
        .model
        .as_ref()
        .is_some_and(|shown| has_adapters(shown.model));
    match reason {
        Reason::ComputedOnGpu if has_adapters => {
            vec!["The GPU computes the adapters, so their usage is unknown.".to_owned()]
        }
        Reason::ComputedOnGpu if frame.model.as_ref().is_some_and(gpu_uses_expert_cache) => vec![
            "The GPU looks up the experts in its cache, so their usage is unknown.".to_owned(),
            "Set LLAMA_MOE_CACHE_IN_GRAPH=0 to see it. This changes the speed.".to_owned(),
        ],
        Reason::ComputedOnGpu => vec![
            "The GPU computes the experts, so their usage is unknown.".to_owned(),
            "Start the engine with --cpu-moe to see it. This changes the speed.".to_owned(),
        ],
        // Already covered by the message about the pass, or by the text next to the embedding
        // table.
        Reason::NotEnded | Reason::RowsRevealText => Vec::new(),
        _ if has_adapters => vec![with_reason(frame, "Adapter usage is unknown", reason)],
        _ => vec![with_reason(frame, "Expert usage is unknown", reason)],
    }
}

/// Whether the experts that a GPU computes are in the engine's expert cache. With `--n-cpu-moe`, the
/// experts of some layers can be in GPU memory instead.
fn gpu_uses_expert_cache(shown: &ShownModel) -> bool {
    let tensors = shown
        .model
        .expert_sets()
        .iter()
        .flat_map(|set| &set.tensors);
    let experts: Vec<Piece> = tensors.copied().map(Piece::Tensor).collect();
    shown.uses_expert_cache && (shown.stats)(&experts).locations.gpu.bytes() == 0
}

/// Adds the reason to a sentence. If the result doesn't fit into one line of the smallest window,
/// it refers to the sources page instead. Printed output has no such limit.
fn with_reason(frame: &FrameData, message: &str, reason: &Reason) -> String {
    let full = format!("{message}: {}.", reason_text(reason));
    if frame.printed || display_width(&full) + 2 <= MIN_SIZE.0 {
        full
    } else {
        format!("{message}. Press s for details.")
    }
}

/// A hint about a key, to be appended to a message. Empty for printed output.
fn key_hint(frame: &FrameData, detail: &str) -> String {
    if frame.printed {
        String::new()
    } else {
        format!(" Press {detail}.")
    }
}

/// Why something is unknown, worded as the end of a sentence.
pub(crate) fn reason_text(reason: &Reason) -> String {
    match reason {
        Reason::NeedsRoot => "root is required".to_owned(),
        Reason::KernelLacks(detail) => format!("this kernel has no {}", escape(detail)),
        Reason::KernelRejected(detail) => format!("the kernel rejected {}", escape(detail)),
        Reason::EngineLacks(detail) => format!("this engine has no {}", escape(detail)),
        Reason::UnknownLayout(detail) => {
            format!(
                "unknown layout of the engine's data structures ({})",
                escape(detail)
            )
        }
        Reason::UnsupportedEngine(detail) => {
            format!("this engine is not supported ({})", escape(detail))
        }
        Reason::OtherFile(name) => {
            format!(
                "the engine reads the model from a different file, {}",
                escape(name)
            )
        }
        Reason::NoFile => "the model file was not found".to_owned(),
        Reason::BadFile(detail) => {
            format!("the model file can't be used ({})", escape(detail))
        }
        Reason::ComputedOnGpu => "they are computed on the GPU".to_owned(),
        Reason::LongPass { traced } => {
            let tokens = plural((*traced).into(), "token", "tokens");
            format!("only the first {tokens} of a pass are traced")
        }
        Reason::Lost { events: records } => {
            format!("{} lost", plural(*records, "event was", "events were"))
        }
        Reason::NotEnded => "the end of the pass was not recorded".to_owned(),
        Reason::RowsRevealText => "the row numbers would reveal the text".to_owned(),
        Reason::Disabled => "disabled by --no-experts".to_owned(),
    }
}

/// Why a source has no data. `None` if it works.
pub(crate) fn unavailable_reason(session: &Session, source: Source) -> Option<String> {
    match session.sources().get(&source) {
        Some(SourceState::Unavailable(reason)) => Some(reason_text(reason)),
        _ => None,
    }
}

/// Returns the name of a model for display. It comes from a file, so it has to be escaped.
pub(crate) fn model_name(model: &Model) -> String {
    match model.name() {
        "" => "unnamed model".to_owned(),
        name => escape(name),
    }
}
