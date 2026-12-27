//! The page about the data sources: what tensortop can observe of this engine, and why the rest is
//! unavailable.

use std::borrow::Cow;

use tt_session::{Facts, Machine, Matched, Source, SourceState, Start};

use crate::Origin;
use crate::below::{Hint, always, end_of_page};
use crate::beside::{named_bytes, read_at_the_file};
use crate::head::title;
use crate::moment::{Loaded, Moment, everything};
use crate::paper::{FAINT, PLAIN, Paper, STRONG, wrap};
use crate::state::{notes, read_ahead, why};
use crate::words::{bytes, count, like, list, plain};

/// Columns of a source's state and of its description.
const STATE: u16 = 16;
const MORE: u16 = 21;

pub(crate) const SOURCES: [(Source, &str); 6] = [
    (Source::Tensors, "used tensors"),
    (Source::Experts, "used experts"),
    (Source::Ram, "in RAM"),
    (Source::Disk, "from disk"),
    (Source::Touched, "accessed"),
    (Source::Text, "text"),
];

pub(crate) fn page(paper: &mut Paper, moment: &Moment) {
    let width = paper.width().min(100);
    title(paper, moment, width);
    let hint = Hint {
        key: "s",
        short: Cow::Borrowed("back"),
        rank: 0,
    };
    let hints: Vec<Hint> = [hint].into_iter().chain(always()).collect();
    let end = end_of_page(paper, &notes(moment), width, &hints);
    paper.text(1, 2, "Data sources", STRONG);
    let mut page = Page {
        paper,
        row: 3,
        end: end.saturating_sub(1),
        width,
    };
    if moment.start.is_some_and(|start| start.made_up) {
        page.line("synthetic", "", "Demo data, not a measurement.");
        page.row += 1;
    }
    let whole = moment
        .model
        .as_ref()
        .map(|loaded| (loaded.facts)(&everything(loaded.model)));
    for (source, name) in SOURCES {
        let Some(state) = moment.sources.get(&source) else {
            continue;
        };
        let (state, more) = match state {
            SourceState::Working => ("yes", works(source, moment, whole.as_ref())),
            SourceState::Off => ("off", "Not enabled.".to_owned()),
            SourceState::Missing(reason) => ("no", format!("{}.", capital(&why(reason)))),
        };
        page.line(name, state, &more);
    }
    let lost = moment.losses.iter().filter(|(_, lost)| **lost > 0);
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
        &list(&lost),
    );
    page.row += 1;
    if let Some(start) = moment.start {
        about(&mut page, start, moment.origin);
    }
}

/// Writes lines from top to bottom.
struct Page<'a> {
    paper: &'a mut Paper,
    row: u16,
    /// The first row that isn't available.
    end: u16,
    width: u16,
}

impl Page<'_> {
    /// If `state` is empty, the text starts in its column.
    fn line(&mut self, name: &str, state: &str, more: &str) {
        let column = if state.is_empty() { STATE } else { MORE };
        if self.row < self.end {
            self.paper.text(1, self.row, name, FAINT);
            self.paper.text(STATE, self.row, state, PLAIN);
        }
        for line in wrap(more, self.width.saturating_sub(column + 1)) {
            if self.row < self.end {
                self.paper.text(column, self.row, &line, PLAIN);
            }
            self.row = self.row.saturating_add(1);
        }
    }
}

/// Describes where a working source gets its data.
fn works(source: Source, moment: &Moment, whole: Option<&Facts>) -> String {
    match source {
        Source::Tensors => {
            let engine = moment.start.and_then(|start| start.engine.as_ref());
            let of = engine.map(|engine| format!(" of {}", plain(&engine.name)));
            let of = of.unwrap_or_default();
            let matched = moment.model.as_ref().and_then(|loaded| loaded.matched);
            match matched {
                Some(Matched { tensors, matched }) => format!(
                    "From the compute graph{of}. {matched} of {tensors} tensors match the model file."
                ),
                None if whole.is_some_and(|whole| whole.homes.only_placed_bytes > 0) => {
                    "Found by searching the engine's memory, because no pass has run yet."
                        .to_owned()
                }
                None => format!("From the compute graph{of}."),
            }
        }
        Source::Experts => match moment.model.as_ref().and_then(unseen_experts) {
            Some(why) => why,
            None => "Read from the engine while it computes each layer.".to_owned(),
        },
        Source::Ram => match whole.and_then(locations) {
            Some(locations) => locations,
            None => "From the page cache of the kernel.".to_owned(),
        },
        Source::Disk => match whole.map(|whole| read_at_the_file(&whole.homes)) {
            Some(0) if whole.is_some_and(|whole| whole.homes.unnamed_bytes == 0) => {
                "The engine no longer reads from the file.".to_owned()
            }
            Some(file @ 1..) => {
                let ahead = moment
                    .model
                    .as_ref()
                    .and_then(|loaded| loaded.read_ahead_bytes);
                format!(
                    "For the {} mapped from the file.{}",
                    like(file, whole.map_or(file, |whole| whole.size_bytes)),
                    ahead.map_or(String::new(), |ahead| format!(" {}", read_ahead(ahead)))
                )
            }
            _ => "From the page cache events of the kernel.".to_owned(),
        },
        Source::Touched => "From the accessed bits of the CPU.".to_owned(),
        Source::Text => "The input tokens of each pass.".to_owned(),
    }
}

/// Returns a message if the model has no experts.
fn unseen_experts(loaded: &Loaded) -> Option<String> {
    let sets = loaded.model.expert_sets().iter();
    let tensors: Vec<_> = sets.flat_map(|set| &set.tensors).copied().collect();
    if tensors.is_empty() {
        return Some("The model has no experts.".to_owned());
    }
    None
}

/// `0.98 GiB mapped from the file, 2.94 GiB repacked.` Returns `None` if no location is known.
fn locations(whole: &Facts) -> Option<String> {
    let homes = &whole.homes;
    let of_all = |bytes| like(bytes, whole.size_bytes);
    let parts: Vec<String> = [
        (read_at_the_file(homes), "mapped from the file"),
        (homes.converted.bytes(), "repacked"),
        (homes.copied.bytes(), "copied to RAM"),
        (homes.gpu.bytes(), "on the GPU"),
        (homes.unknown.bytes(), "at an unknown location"),
    ]
    .into_iter()
    .filter(|(bytes, _)| *bytes > 0)
    .map(|(bytes, location)| format!("{} {location}", of_all(bytes)))
    .collect();
    let more = match (named_bytes(whole), homes.unnamed_bytes) {
        (1.., unnamed) => match unnamed + homes.only_placed_bytes {
            0 => String::new(),
            unused => format!(
                " No pass has used {} since the model was loaded.",
                of_all(unused)
            ),
        },
        (0, 0) => String::new(),
        (0, unnamed) => format!(" The location of {} is unknown.", of_all(unnamed)),
    };
    (!parts.is_empty()).then(|| format!("{}.{more}", parts.join(", ")))
}

/// Shows the engine and the machine. For a recording, also when and by which version it was made.
fn about(page: &mut Page, start: &Start, origin: Origin) {
    if let Some(engine) = &start.engine {
        let version = plain(&engine.version);
        page.line("engine", "", &format!("{} {version}", plain(&engine.name)));
        let options = engine.options.iter().map(|(option, value)| match value {
            Some(value) => format!("{} {}", plain(option), plain(value)),
            None => plain(option),
        });
        let options: Vec<String> = options.collect();
        let options = match options.as_slice() {
            [] => "none".to_owned(),
            options => options.join(", "),
        };
        page.line("options", "", &options);
    }
    if let Some(machine) = &start.machine {
        let kernel = plain(&machine.kernel);
        let processor = plain(&machine.processor);
        page.line("machine", "", &format!("{processor}, Linux {kernel}"));
        page.line("memory", "", &memory(machine));
    }
    if origin == Origin::Recording {
        let date = start
            .date
            .as_deref()
            .map(|date| format!("{}, ", plain(date)));
        let version = plain(&start.version);
        let date = date.unwrap_or_default();
        page.line("recorded", "", &format!("{date}by tensortop {version}"));
    }
}

/// `128 GiB installed, 64 GiB of it only for the GPU`
pub(crate) fn memory(machine: &Machine) -> String {
    let installed = format!("{} installed", bytes(machine.memory_bytes));
    match machine.gpu_bytes {
        0 => installed,
        gpu => format!("{installed}, {} of it reserved for the GPU", bytes(gpu)),
    }
}

/// Capitalizes the first letter.
fn capital(words: &str) -> String {
    let mut characters = words.chars();
    let first = characters.next().map(char::to_uppercase);
    first.into_iter().flatten().chain(characters).collect()
}
