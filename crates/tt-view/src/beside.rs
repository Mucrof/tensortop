//! Text next to the cells of a running model: at the start of a row, after the name of an embedding
//! table, and to the right of the cells if the model has no experts.

use std::cmp::Reverse;

use ratatui::text::{Line, Span};
use tt_model::{Piece, Reading, Tensor, TensorNo};
use tt_session::{Amount, AtHome, Facts, Home, Homes, Presence, Use, Uses};

use crate::Colours;
use crate::layout::{self, About};
use crate::map::Map;
use crate::moment::Loaded;
use crate::palette::{Place, of_word};
use crate::paper::{FAINT, PLAIN, Paper};
use crate::seen::{pieces_of, rows_are_hidden};
use crate::words::{bytes, percent, several};

pub(crate) struct Beside<'a> {
    pub loaded: &'a Loaded<'a>,
    pub map: &'a Map<'a>,
    /// Whether the map shows all passes in the window instead of a single one.
    pub window: bool,
}

/// Why the location of a tensor is unknown.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Unnamed {
    /// The engine has unloaded the model.
    NotLoaded,
    /// No pass has begun since the model was loaded.
    NoPass,
    /// Passes have run since then, but none has used the tensor.
    NotUsed,
}

impl Unnamed {
    /// `whole` contains the facts about the entire model. Once a pass has started, its compute
    /// graph provides the location of at least some tensors.
    pub(crate) fn of(loaded: &Loaded, whole: &Facts) -> Unnamed {
        match loaded.presence {
            _ if named_bytes(whole) > 0 => Unnamed::NotUsed,
            Presence::Gone => Unnamed::NotLoaded,
            Presence::Loading | Presence::Loaded => Unnamed::NoPass,
        }
    }

    /// Shown in place of the name of a location.
    fn word(self) -> &'static str {
        match self {
            Unnamed::NotLoaded => "unloaded",
            Unnamed::NoPass | Unnamed::NotUsed => "unknown",
        }
    }
}

/// Letter at the start of a row, for terminals without colors.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Letter {
    Copy,
    Gpu,
}

impl Beside<'_> {
    /// Returns the lines of the map, each with the facts about everything in it. They aren't
    /// queried in advance, because only some maps need them and it takes long for a model with many
    /// experts.
    fn lines(&self) -> impl Iterator<Item = (&layout::Line, Facts)> {
        let ask = |line| (self.loaded.facts)(&pieces_of(self.loaded.model, line));
        let lines = self.map.layout.lines.iter();
        lines.map(move |line| (line, ask(line)))
    }

    /// Writes a letter at the start of each row, which shows where most of its bytes are if there
    /// are no colors: `c` for repacked or copied, `g` for GPU memory, and no letter for the file.
    /// Returns the letters that are in use.
    pub(crate) fn letters(&self, paper: &mut Paper) -> Vec<Letter> {
        let mut written = Vec::new();
        for (line, facts) in self.lines() {
            let homes = &facts.homes;
            let copies = homes.converted.bytes() + homes.copied.bytes();
            let (file, gpu) = (homes.file.bytes(), homes.gpu.bytes());
            let (sign, letter) = if copies > file.max(gpu) {
                ("c", Letter::Copy)
            } else if gpu > file {
                ("g", Letter::Gpu)
            } else {
                continue;
            };
            // The marker of the selected row is in the same column.
            if self.map.chosen != Some(line.place) {
                paper.text(0, self.map.row_of(line), sign, PLAIN);
            }
            if !written.contains(&letter) {
                written.push(letter);
            }
        }
        written
    }

    /// Writes text instead of cells for embedding tables whose rows are hidden (see
    /// [`rows_are_hidden`]).
    pub(crate) fn tables(&self, paper: &mut Paper) {
        for line in &self.map.layout.lines {
            let hidden = |no: &TensorNo| rows_are_hidden(self.loaded.model, *no);
            let Some(no) = line.table.filter(hidden) else {
                continue;
            };
            let Some(tensor) = self.loaded.model.tensor(no) else {
                continue;
            };
            let column = self.map.layout.columns.rows;
            let text = self.table(no, tensor);
            paper.text(column, self.map.row_of(line), &text, PLAIN);
        }
    }

    /// `512 rows looked up, 35 % in RAM`
    fn table(&self, no: TensorNo, tensor: &Tensor) -> String {
        let table = [Piece::Tensor(no)];
        let facts = (self.loaded.facts)(&table);
        let in_ram = match share_in_ram(&facts.homes) {
            Some(share) => format!("{share} in RAM"),
            None => "in RAM: unknown".to_owned(),
        };
        if self.window {
            let passes = self.loaded.window.passes;
            let used = match (self.loaded.uses)(&table) {
                Uses { used, unknown: 0 } => format!("used by {used} of {passes} passes"),
                Uses { used: 0, .. } => "number of passes unknown".to_owned(),
                Uses { used, .. } => format!("used by at least {used} of {passes} passes"),
            };
            return format!("{used}, {in_ram}");
        }
        let mut parts = vec![looked_up(tensor, &facts.used), in_ram];
        if let Some(disk) = facts.disk.filter(|disk| disk.read_bytes > 0) {
            parts.push(format!("{} read from disk", bytes(disk.read_bytes)));
        }
        parts.join(", ")
    }

    /// Writes how much of each layer is in RAM, how much was read from disk, and where the engine
    /// reads it. This is for models without experts: they use all layers for every token, so the
    /// cells alone don't show much.
    pub(crate) fn layers(&self, paper: &mut Paper, unnamed: Unnamed, colours: Colours) {
        let at = self.map.layout.columns.words;
        let [in_ram_at, disk_at, reads_at] = [at, at + 10, at + 21];
        let above = self.map.row;
        paper.text(in_ram_at, above, "in RAM", FAINT);
        paper.text(disk_at, above, "from disk", FAINT);
        paper.text(reads_at, above, "location", FAINT);
        let room = paper.width().saturating_sub(reads_at + 1);
        for (line, facts) in self.lines() {
            let About::Layer(_) = line.about else {
                continue;
            };
            let row = self.map.row_of(line);
            let unknown = || "unknown".to_owned();
            let in_ram = share_in_ram(&facts.homes).unwrap_or_else(unknown);
            paper.text(in_ram_at, row, &in_ram, PLAIN);
            let disk = facts.disk.map(|disk| bytes(disk.read_bytes));
            paper.text(disk_at, row, &disk.unwrap_or_else(unknown), PLAIN);
            paper.line(reads_at, row, &homes(&facts.homes, unnamed, colours), room);
        }
    }
}

/// `113 MiB converted, 29 MiB file`
pub(crate) fn homes(homes: &Homes, unnamed: Unnamed, colours: Colours) -> Line<'static> {
    let mut line = Line::default();
    for (home, at_home) in largest_first(homes, unnamed, colours) {
        let gap = if line.spans.is_empty() { "" } else { ", " };
        line.push_span(format!("{gap}{} ", bytes(at_home)));
        line.push_span(home);
    }
    line
}

/// `converted, file`
pub(crate) fn names_of(homes: &Homes, unnamed: Unnamed, colours: Colours) -> Line<'static> {
    let mut line = Line::default();
    for (home, _) in largest_first(homes, unnamed, colours) {
        if !line.spans.is_empty() {
            line.push_span(", ");
        }
        line.push_span(home);
    }
    line
}

/// Returns the name and size of every location with any bytes, largest first. Bytes whose location
/// is unknown are included with the text for `unnamed`.
fn largest_first(homes: &Homes, unnamed: Unnamed, colours: Colours) -> Vec<(Span<'static>, u64)> {
    let of_home = |(home, at): (Home, AtHome)| {
        let bytes = match home {
            Home::File => read_at_the_file(homes),
            _ => at.bytes(),
        };
        (home_name(home, colours), bytes)
    };
    let mut parts: Vec<_> = homes.all().map(of_home).into();
    parts.push((Span::from(unnamed.word()), homes.unnamed_bytes));
    parts.retain(|(_, bytes)| *bytes > 0);
    parts.sort_by_key(|(_, bytes)| Reverse(*bytes));
    parts
}

/// Size of the tensors that a compute graph has used since the model was loaded. The other tensors
/// were only found by a memory search, or their location is unknown.
pub(crate) fn named_bytes(whole: &Facts) -> u64 {
    let homes = &whole.homes;
    whole
        .size_bytes
        .saturating_sub(homes.unnamed_bytes + homes.only_placed_bytes)
}

/// Bytes that the engine is known to read from the file mapping.
pub(crate) fn read_at_the_file(homes: &Homes) -> u64 {
    homes.file.bytes().saturating_sub(homes.unnamed_bytes)
}

fn home_name(home: Home, colours: Colours) -> Span<'static> {
    let place = match home {
        Home::File => Place::File,
        Home::Converted | Home::Copied => Place::Copy,
        Home::Gpu => Place::Gpu,
        Home::Unknown => Place::Unknown,
    };
    Span::styled(home_word(home), of_word(place, colours, PLAIN))
}

pub(crate) fn home_word(home: Home) -> &'static str {
    match home {
        Home::File => "file",
        Home::Converted => "repacked",
        Home::Copied => "copied",
        Home::Gpu => "GPU",
        Home::Unknown => "unknown",
    }
}

/// Describes how many rows of an embedding table were looked up. Which ones isn't recorded, so a
/// row that was looked up twice counts twice.
fn looked_up(tensor: &Tensor, used: &Use) -> String {
    let (Reading::ByRow { rows } | Reading::ByRowAndWhole { rows }) = tensor.reading else {
        return String::new();
    };
    let size_bytes = tensor.range.len_bytes();
    let row_bytes = (size_bytes / rows.max(1)).max(1);
    let looked_up = |bytes: u64| several(bytes / row_bytes, "row used", "rows used");
    match used {
        Use::No => "not used".to_owned(),
        // The session caps the byte count at the size of the table, so it's a lower bound there.
        Use::Yes(Amount::Exactly(bytes)) if *bytes < size_bytes => looked_up(*bytes),
        Use::Yes(amount) => format!("at least {}", looked_up(amount.bytes())),
        Use::Unknown(_) => "number of rows unknown".to_owned(),
    }
}

fn share_in_ram(homes: &Homes) -> Option<String> {
    let whole = homes.all().iter().map(|(_, at)| at.bytes()).sum();
    Some(match in_ram(homes)? {
        Amount::Exactly(bytes) => percent(bytes, whole),
        Amount::AtLeast(bytes) => format!("≥ {}", percent(bytes, whole)),
    })
}

/// Returns how many of these bytes are in RAM, which includes GPU memory. `None` if some are
/// unknown and the others are not in RAM.
pub(crate) fn in_ram(homes: &Homes) -> Option<Amount> {
    let sum =
        |bytes: fn(&AtHome) -> u64| -> u64 { homes.all().iter().map(|(_, at)| bytes(at)).sum() };
    match (sum(|at| at.unknown_bytes), sum(|at| at.in_ram_bytes)) {
        (0, in_ram) => Some(Amount::Exactly(in_ram)),
        (_, 0) => None,
        (_, in_ram) => Some(Amount::AtLeast(in_ram)),
    }
}
