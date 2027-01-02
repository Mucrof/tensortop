//! The page about the data sources: what tensortop can observe of this engine, and why the rest is
//! unavailable.

use std::borrow::Cow;

use tt_session::{Accessed, GraphMatch, Machine, Source, SourceState, Start, Stats};

use crate::Origin;
use crate::canvas::{BOLD, Canvas, DIM, PLAIN, wrap};
use crate::footer::{Hint, common_hints, draw_footer};
use crate::format::{bytes, bytes_in_unit_of, count, enumerate, escape};
use crate::frame_data::{FrameData, ShownModel, all_tensors};
use crate::header::draw_title;
use crate::layout::has_adapters;
use crate::map_text::{bytes_read_from_file, located_bytes};
use crate::state::{common_messages, passes_are_unavailable, read_ahead_text, reason_text};

/// Columns of a source's state and of its description.
const STATE_COLUMN: u16 = 16;
const TEXT_COLUMN: u16 = 21;

pub(crate) const SOURCES: [(Source, &str); 7] = [
    (Source::Tensors, "used tensors"),
    (Source::Experts, "used experts"),
    (Source::Encoders, "encoders"),
    (Source::Ram, "in RAM"),
    (Source::Disk, "from disk"),
    (Source::Accessed, "accessed"),
    (Source::Text, "text"),
];

pub(crate) fn draw_page(canvas: &mut Canvas, frame: &FrameData) {
    let width = canvas.width().min(100);
    draw_title(canvas, frame, width);
    let hint = Hint {
        key: "s",
        short: Cow::Borrowed("back"),
        rank: 0,
    };
    let hints: Vec<Hint> = [hint].into_iter().chain(common_hints()).collect();
    let end = draw_footer(canvas, &common_messages(frame), width, &hints);
    canvas.text(1, 2, "Data sources", BOLD);
    let mut page = PageWriter {
        canvas,
        row: 3,
        end: end.saturating_sub(1),
        width,
    };
    if frame.start.is_some_and(|start| start.is_synthetic) {
        page.line("synthetic", "", "Demo data, not a measurement.");
        page.row += 1;
    }
    let total = frame
        .model
        .as_ref()
        .map(|shown| (shown.stats)(&all_tensors(shown.model)));
    let has_encoder = frame.model.as_ref().is_some_and(|shown| shown.has_encoder);
    for (source, name) in SOURCES {
        let Some(state) = frame.sources.get(&source) else {
            continue;
        };
        if source == Source::Encoders && !has_encoder && !matters_without_encoder(frame, state) {
            continue;
        }
        let (state, more) = match state {
            SourceState::Working => ("yes", source_text(source, frame, total.as_ref())),
            SourceState::Off => ("off", off_text(source, frame).to_owned()),
            SourceState::Unavailable(reason) => {
                ("no", format!("{}.", capitalize(&reason_text(reason))))
            }
        };
        page.line(name, state, &more);
    }
    let lost = frame.losses.iter().filter(|(_, lost)| **lost > 0);
    let lost: Vec<String> = lost
        .map(|(source, lost)| {
            let name = SOURCES.iter().find(|(other, _)| other == source);
            let name = name.map_or("", |(_, name)| *name);
            format!("{} for \"{name}\"", count(*lost))
        })
        .collect();
    page.line(
        "lost",
        if lost.is_empty() { "0" } else { "some" },
        &enumerate(&lost),
    );
    page.row += 1;
    if let Some(start) = frame.start {
        draw_engine(&mut page, start, frame.origin);
    }
}

/// Writes lines from top to bottom.
struct PageWriter<'a> {
    canvas: &'a mut Canvas,
    row: u16,
    /// The first row that isn't available.
    end: u16,
    width: u16,
}

impl PageWriter<'_> {
    /// If `state` is empty, the text starts in its column.
    fn line(&mut self, name: &str, state: &str, more: &str) {
        let column = if state.is_empty() {
            STATE_COLUMN
        } else {
            TEXT_COLUMN
        };
        if self.row < self.end {
            self.canvas.text(1, self.row, name, DIM);
            self.canvas.text(STATE_COLUMN, self.row, state, PLAIN);
        }
        for line in wrap(more, self.width.saturating_sub(column + 1)) {
            if self.row < self.end {
                self.canvas.text(column, self.row, &line, PLAIN);
            }
            self.row = self.row.saturating_add(1);
        }
    }
}

/// Whether the state of the source for encoders is of interest even if the engine has no known one:
/// if it has used one whose file wasn't found.
fn matters_without_encoder(frame: &FrameData, state: &SourceState) -> bool {
    matches!(state, SourceState::Unavailable(_))
        && frame.sources.get(&Source::Tensors) != Some(state)
}

fn off_text(source: Source, frame: &FrameData) -> &'static str {
    if source == Source::Encoders {
        return "This recording was made by a version of tensortop that didn't trace them.";
    }
    let would_help = source == Source::Accessed && passes_are_unavailable(frame);
    match would_help && frame.origin == Origin::Live {
        true => "Not enabled. --accessed-bits shows which tensors this engine accesses.",
        false => "Not enabled.",
    }
}

/// Describes where a working source gets its data.
fn source_text(source: Source, frame: &FrameData, stats: Option<&Stats>) -> String {
    match source {
        Source::Tensors => {
            let engine = frame.start.and_then(|start| start.engine.as_ref());
            let name = engine.map(|engine| format!(" of {}", escape(&engine.name)));
            let name = name.unwrap_or_default();
            let matched = frame.model.as_ref().and_then(|shown| shown.graph_match);
            match matched {
                Some(GraphMatch { tensors, matched }) => format!(
                    "From the compute graph{name}. {matched} of {tensors} tensors match the model file."
                ),
                None if stats.is_some_and(|total| total.locations.scan_only_bytes > 0) => {
                    "Found by searching the engine's memory, because no pass has run yet."
                        .to_owned()
                }
                None => format!("From the compute graph{name}."),
            }
        }
        Source::Experts => experts_text(frame.model.as_ref()),
        Source::Encoders => "From the compute graphs for images and audio.".to_owned(),
        Source::Ram => match stats.and_then(locations) {
            Some(locations) => locations,
            None => "From the page cache of the kernel.".to_owned(),
        },
        Source::Disk => match stats.map(|total| bytes_read_from_file(&total.locations)) {
            Some(0) if stats.is_some_and(|total| total.locations.assumed_file_bytes == 0) => {
                "The engine no longer reads from the file.".to_owned()
            }
            Some(file @ 1..) => {
                let read_ahead_bytes = frame
                    .model
                    .as_ref()
                    .and_then(|shown| shown.read_ahead_bytes);
                format!(
                    "For the {} mapped from the file.{}",
                    bytes_in_unit_of(file, stats.map_or(file, |total| total.size_bytes)),
                    read_ahead_bytes.map_or(String::new(), |read_ahead_bytes| format!(
                        " {}",
                        read_ahead_text(read_ahead_bytes)
                    ))
                )
            }
            _ => "From the kernel's page cache and direct I/O events.".to_owned(),
        },
        Source::Accessed if passes_are_unavailable(frame) => accessed_text(frame, stats),
        Source::Accessed => "Checked, but not shown: the compute graph is more precise.".to_owned(),
        Source::Text => "The input tokens of each pass.".to_owned(),
    }
}

/// Describes how the chosen experts are read, or why none are shown.
fn experts_text(shown: Option<&ShownModel<'_>>) -> String {
    if let Some(reason) = shown.and_then(no_experts_text) {
        return reason;
    }
    let text = "Read from the engine while it computes each layer.";
    match shown {
        Some(shown) if shown.uses_expert_cache => {
            let cache = match (shown.cache_lookups)(&all_tensors(shown.model)) {
                Some(_) => "The contents of its expert cache are read before each lookup.",
                None => "It's unknown which ones are in its expert cache.",
            };
            format!("{text} {cache}")
        }
        Some(shown) if has_adapters(shown.model) => {
            "The model has no experts, but LoRA adapters. Which of them a pass uses is read from \
             the engine while it computes the last layer."
                .to_owned()
        }
        _ => text.to_owned(),
    }
}

/// States how reliable the accessed bits are. The numbers come from comparing them with the traced
/// passes of OLMoE in llama.cpp.
fn accessed_text(frame: &FrameData, stats: Option<&Stats>) -> String {
    let mut text = "From the accessed bits of one page per tensor and expert. In tests with \
                    llama.cpp, no access was reported wrongly, and 1 to 4 % were missed if the \
                    model didn't fit into RAM. Copies in the engine's memory aren't checked."
        .to_owned();
    let shown = frame.model.as_ref();
    let accessed: Option<Accessed> = shown.and_then(|shown| {
        let accessed = shown.accessed.as_ref()?;
        Some(accessed(&all_tensors(shown.model)))
    });
    let shared = accessed.map_or(0, |accessed| accessed.shared_bytes);
    if stats.is_some_and(|total| shared > total.size_bytes / 100) {
        // KERNEL(7.4): mm/khugepaged.c collapse_file
        text += " A huge page can contain several experts or tensors. The kernel uses fewer huge \
                 pages if the disk read-ahead is small while the model is read. Since Linux 7.2, \
                 it also merges small pages later, unless transparent huge pages are set to \
                 madvise or never.";
    }
    text
}

/// Returns a message if the model has no experts.
fn no_experts_text(shown: &ShownModel) -> Option<String> {
    let sets = shown.model.expert_sets().iter();
    let tensors: Vec<_> = sets.flat_map(|set| &set.tensors).copied().collect();
    if tensors.is_empty() {
        return Some("The model has no experts.".to_owned());
    }
    None
}

/// `0.98 GiB mapped from the file, 2.94 GiB repacked.` Returns `None` if no location is known.
pub(crate) fn locations(total: &Stats) -> Option<String> {
    let locations = &total.locations;
    let format_bytes = |bytes| bytes_in_unit_of(bytes, total.size_bytes);
    let parts: Vec<String> = [
        (bytes_read_from_file(locations), "mapped from the file"),
        (locations.repacked.bytes(), "repacked"),
        (locations.copied.bytes(), "copied to RAM"),
        (locations.gpu.bytes(), "on the GPU"),
        (locations.unknown.bytes(), "at an unknown location"),
    ]
    .into_iter()
    .filter(|(bytes, _)| *bytes > 0)
    .map(|(bytes, location)| format!("{} {location}", format_bytes(bytes)))
    .collect();
    let more = match (located_bytes(total), locations.assumed_file_bytes) {
        (1.., unnamed) => match unnamed + locations.scan_only_bytes {
            0 => String::new(),
            unused => format!(
                " No pass has used {} since the model was loaded.",
                format_bytes(unused)
            ),
        },
        (0, 0) => String::new(),
        (0, unnamed) => format!(" The location of {} is unknown.", format_bytes(unnamed)),
    };
    (!parts.is_empty()).then(|| format!("{}.{more}", parts.join(", ")))
}

/// Shows the engine and the machine. For a recording, also when and by which version it was made.
fn draw_engine(page: &mut PageWriter, start: &Start, origin: Origin) {
    for (name, text) in engine_facts(start) {
        page.line(name, "", &text);
    }
    if origin == Origin::Recording {
        page.line("recorded", "", &recorded_text(start));
    }
}

/// Describes the engine and the machine, one line for each fact.
pub(crate) fn engine_facts(start: &Start) -> Vec<(&'static str, String)> {
    let mut facts = Vec::new();
    if let Some(engine) = &start.engine {
        let version = escape(&engine.version);
        facts.push(("engine", format!("{} {version}", escape(&engine.name))));
        let options = engine.options.iter().map(|(option, value)| match value {
            Some(value) => format!("{} {}", escape(option), escape(value)),
            None => escape(option),
        });
        let options: Vec<String> = options.collect();
        let options = match options.as_slice() {
            [] => "none".to_owned(),
            options => options.join(", "),
        };
        facts.push(("options", options));
    }
    if let Some(machine) = &start.machine {
        let kernel = escape(&machine.kernel);
        let processor = escape(&machine.processor);
        facts.push(("machine", format!("{processor}, Linux {kernel}")));
        facts.push(("memory", memory_text(machine)));
    }
    facts
}

/// When and by which version of tensortop a recording was made.
pub(crate) fn recorded_text(start: &Start) -> String {
    let date = start
        .date
        .as_deref()
        .map(|date| format!("{}, ", escape(date)));
    let version = escape(&start.version);
    format!("{}by tensortop {version}", date.unwrap_or_default())
}

/// `128 GiB installed, 64 GiB of it only for the GPU`
pub(crate) fn memory_text(machine: &Machine) -> String {
    let installed = format!("{} installed", bytes(machine.memory_bytes));
    match machine.gpu_bytes {
        0 => installed,
        gpu => format!("{installed}, {} of it reserved for the GPU", bytes(gpu)),
    }
}

/// Capitalizes the first letter.
fn capitalize(text: &str) -> String {
    let mut characters = text.chars();
    let first = characters.next().map(char::to_uppercase);
    first.into_iter().flatten().chain(characters).collect()
}
