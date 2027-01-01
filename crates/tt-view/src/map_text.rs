//! Text next to the cells of a running model: at the start of a row, after the name of an embedding
//! table, and to the right of the cells if the model has no experts.

use std::cmp::Reverse;

use ratatui::text::{Line, Span};
use tt_model::{Piece, ReadPattern, Tensor, TensorId};
use tt_session::{
    Accessed, Amount, BytesByLocation, LoadState, Location, Residency, Stats, Usage, UseCount,
};

use crate::ColorSupport;
use crate::canvas::{Canvas, DIM, PLAIN};
use crate::format::{bytes, bytes_and_percent, percent, plural};
use crate::frame_data::{FrameData, ShownModel};
use crate::layout::{self, LineKind};
use crate::map::Map;
use crate::map_cells::{line_pieces, rows_are_hidden};
use crate::palette::{DataLocation, text_style};
use crate::state::passes_are_unavailable;

pub(crate) struct MapText<'a> {
    pub shown: &'a ShownModel<'a>,
    pub map: &'a Map<'a>,
    /// Whether the map shows all passes in the window instead of a single one. Not set if there is
    /// no pass.
    pub window: bool,
}

/// Why the location of a tensor is unknown.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum UnknownLocation {
    /// The engine has unloaded the model.
    Unloaded,
    /// No pass has begun since the model was loaded.
    NoPass,
    /// The passes of this engine can't be traced.
    NotTraced,
    /// Passes have run since then, but none has used the tensor.
    NotUsed,
}

impl UnknownLocation {
    /// `total` contains the facts about the entire model. Once a pass has started, its compute
    /// graph provides the location of at least some tensors.
    pub(crate) fn new(frame: &FrameData, shown: &ShownModel, total: &Stats) -> UnknownLocation {
        match shown.load_state {
            _ if located_bytes(total) > 0 => UnknownLocation::NotUsed,
            LoadState::Unloaded => UnknownLocation::Unloaded,
            _ if passes_are_unavailable(frame) => UnknownLocation::NotTraced,
            LoadState::Loading | LoadState::Loaded => UnknownLocation::NoPass,
        }
    }

    /// Shown in place of the name of a location.
    fn word(self) -> &'static str {
        match self {
            UnknownLocation::Unloaded => "unloaded",
            UnknownLocation::NoPass | UnknownLocation::NotTraced | UnknownLocation::NotUsed => {
                "unknown"
            }
        }
    }
}

/// Letter at the start of a row, for terminals without colors.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum LocationLetter {
    Copy,
    Gpu,
}

impl MapText<'_> {
    /// Returns the lines of the map, each with the facts about everything in it. They aren't
    /// queried in advance, because only some maps need them and it takes long for a model with many
    /// experts.
    fn lines(&self) -> impl Iterator<Item = (&layout::Line, Stats)> {
        let query_stats = |line| (self.shown.stats)(&line_pieces(self.shown.model, line));
        let lines = self.map.layout.lines.iter();
        lines.map(move |line| (line, query_stats(line)))
    }

    /// Writes a letter at the start of each row, which shows where most of its bytes are if there
    /// are no colors: `c` for repacked or copied, `g` for GPU memory, and no letter for the file.
    /// Returns the letters that are in use.
    pub(crate) fn draw_letters(&self, canvas: &mut Canvas) -> Vec<LocationLetter> {
        let mut written = Vec::new();
        for (line, stats) in self.lines() {
            let locations = &stats.locations;
            let copies = locations.repacked.bytes() + locations.copied.bytes();
            let (file, gpu) = (locations.file.bytes(), locations.gpu.bytes());
            let (marker, letter) = if copies > file.max(gpu) {
                ("c", LocationLetter::Copy)
            } else if gpu > file {
                ("g", LocationLetter::Gpu)
            } else {
                continue;
            };
            // The marker of the selected row is in the same column.
            if self.map.selected != Some(line.index) {
                canvas.text(0, self.map.row_of_line(line), marker, PLAIN);
            }
            if !written.contains(&letter) {
                written.push(letter);
            }
        }
        written
    }

    /// Writes text instead of cells for embedding tables whose rows are hidden (see
    /// [`rows_are_hidden`]).
    pub(crate) fn draw_tables(&self, canvas: &mut Canvas) {
        for line in &self.map.layout.lines {
            let is_hidden = |id: &TensorId| rows_are_hidden(self.shown.model, *id);
            let Some(id) = line.table.filter(is_hidden) else {
                continue;
            };
            let Some(tensor) = self.shown.model.tensor(id) else {
                continue;
            };
            let column = self.map.layout.columns.rows;
            let text = self.table_text(id, tensor);
            canvas.text(column, self.map.row_of_line(line), &text, PLAIN);
        }
    }

    /// `512 rows looked up, 35 % in RAM`
    fn table_text(&self, id: TensorId, tensor: &Tensor) -> String {
        let table = [Piece::Tensor(id)];
        let stats = (self.shown.stats)(&table);
        let in_ram = match percent_in_ram(&stats.locations) {
            Some(share) => format!("{share} in RAM"),
            None => "in RAM: unknown".to_owned(),
        };
        if self.window {
            let passes = self.shown.window.passes;
            let used = match (self.shown.use_count)(&table) {
                UseCount { used, unknown: 0 } => format!("used by {used} of {passes} passes"),
                UseCount { used: 0, .. } => "number of passes unknown".to_owned(),
                UseCount { used, .. } => format!("used by at least {used} of {passes} passes"),
            };
            return format!("{used}, {in_ram}");
        }
        let used = self.shown.pass.map(|_| lookup_text(tensor, &stats.used));
        let mut parts: Vec<String> = used.into_iter().chain([in_ram]).collect();
        if let Some(disk) = stats.disk.filter(|disk| disk.read_bytes > 0) {
            parts.push(format!("{} read from disk", bytes(disk.read_bytes)));
        }
        parts.join(", ")
    }

    /// Writes how much of each layer is in RAM, how much was read from disk, and where the engine
    /// reads it, starting at `column`. This is for models without experts: they use all layers for
    /// every token, so the cells alone don't show much.
    pub(crate) fn draw_layers(
        &self,
        canvas: &mut Canvas,
        column: u16,
        unnamed: UnknownLocation,
        colors: ColorSupport,
    ) {
        let [in_ram_at, disk_at, reads_at] = [column, column + 10, column + 21];
        let above = self.map.row;
        canvas.text(in_ram_at, above, "in RAM", DIM);
        canvas.text(disk_at, above, "from disk", DIM);
        canvas.text(reads_at, above, "location", DIM);
        let room = canvas.width().saturating_sub(reads_at + 1);
        for (line, stats) in self.lines() {
            let LineKind::Layer(_) = line.kind else {
                continue;
            };
            let row = self.map.row_of_line(line);
            let unknown = || "unknown".to_owned();
            let in_ram = percent_in_ram(&stats.locations).unwrap_or_else(unknown);
            canvas.text(in_ram_at, row, &in_ram, PLAIN);
            let disk = stats.disk.map(|disk| bytes(disk.read_bytes));
            canvas.text(disk_at, row, &disk.unwrap_or_else(unknown), PLAIN);
            canvas.line(
                reads_at,
                row,
                &locations(&stats.locations, unnamed, colors),
                room,
            );
        }
    }
}

/// `113 MiB converted, 29 MiB file`
pub(crate) fn locations(
    locations: &BytesByLocation,
    unnamed: UnknownLocation,
    colors: ColorSupport,
) -> Line<'static> {
    let mut line = Line::default();
    for (label, at_home) in largest_first(locations, unnamed, colors) {
        let gap = if line.spans.is_empty() { "" } else { ", " };
        line.push_span(format!("{gap}{} ", bytes(at_home)));
        line.push_span(label);
    }
    line
}

/// `converted, file`
pub(crate) fn location_names(
    locations: &BytesByLocation,
    unnamed: UnknownLocation,
    colors: ColorSupport,
) -> Line<'static> {
    let mut line = Line::default();
    for (label, _) in largest_first(locations, unnamed, colors) {
        if !line.spans.is_empty() {
            line.push_span(", ");
        }
        line.push_span(label);
    }
    line
}

/// Returns the name and size of every location with any bytes, largest first. Bytes whose location
/// is unknown are included with the text for `unnamed`.
fn largest_first(
    locations: &BytesByLocation,
    unnamed: UnknownLocation,
    colors: ColorSupport,
) -> Vec<(Span<'static>, u64)> {
    let name_and_bytes = |(location, at): (Location, Residency)| {
        let bytes = match location {
            Location::File => bytes_read_from_file(locations),
            _ => at.bytes(),
        };
        (location_name(location, colors), bytes)
    };
    let mut parts: Vec<_> = locations.all().map(name_and_bytes).into();
    parts.push((Span::from(unnamed.word()), locations.assumed_file_bytes));
    parts.retain(|(_, bytes)| *bytes > 0);
    parts.sort_by_key(|(_, bytes)| Reverse(*bytes));
    parts
}

/// Size of the tensors that a compute graph has used since the model was loaded. The other tensors
/// were only found by a memory search, or their location is unknown.
pub(crate) fn located_bytes(total: &Stats) -> u64 {
    let locations = &total.locations;
    total
        .size_bytes
        .saturating_sub(locations.assumed_file_bytes + locations.scan_only_bytes)
}

/// Bytes that the engine is known to read from the file mapping.
pub(crate) fn bytes_read_from_file(locations: &BytesByLocation) -> u64 {
    locations
        .file
        .bytes()
        .saturating_sub(locations.assumed_file_bytes)
}

fn location_name(location: Location, colors: ColorSupport) -> Span<'static> {
    let category = match location {
        Location::File => DataLocation::File,
        Location::Repacked | Location::Copied => DataLocation::Copy,
        Location::Gpu => DataLocation::Gpu,
        Location::Unknown => DataLocation::Unknown,
    };
    Span::styled(location_word(location), text_style(category, colors, PLAIN))
}

pub(crate) fn location_word(location: Location) -> &'static str {
    match location {
        Location::File => "file",
        Location::Repacked => "repacked",
        Location::Copied => "copied",
        Location::Gpu => "GPU",
        Location::Unknown => "unknown",
    }
}

/// Describes how many rows of an embedding table were looked up. Which ones isn't recorded, so a
/// row that was looked up twice counts twice.
fn lookup_text(tensor: &Tensor, used: &Usage) -> String {
    let (ReadPattern::ByRow { rows } | ReadPattern::ByRowAndWhole { rows }) = tensor.read_pattern
    else {
        return String::new();
    };
    let size_bytes = tensor.range.len_bytes();
    let row_bytes = (size_bytes / rows.max(1)).max(1);
    let looked_up = |bytes: u64| plural(bytes / row_bytes, "row used", "rows used");
    match used {
        Usage::No => "not used".to_owned(),
        // The session caps the byte count at the size of the table, so it's a lower bound there.
        Usage::Yes(Amount::Exactly(bytes)) if *bytes < size_bytes => looked_up(*bytes),
        Usage::Yes(amount) => format!("at least {}", looked_up(amount.bytes())),
        Usage::Unknown(_) => "number of rows unknown".to_owned(),
    }
}

fn percent_in_ram(locations: &BytesByLocation) -> Option<String> {
    let total = locations.all().iter().map(|(_, at)| at.bytes()).sum();
    Some(match in_ram(locations)? {
        Amount::Exactly(bytes) => percent(bytes, total),
        Amount::AtLeast(bytes) => format!("≥ {}", percent(bytes, total)),
    })
}

/// Returns how many of these bytes are in RAM, which includes GPU memory. `None` if some are
/// unknown and the others are not in RAM.
pub(crate) fn in_ram(locations: &BytesByLocation) -> Option<Amount> {
    let sum = |bytes: fn(&Residency) -> u64| -> u64 {
        locations.all().iter().map(|(_, at)| bytes(at)).sum()
    };
    match (sum(|at| at.unknown_bytes), sum(|at| at.in_ram_bytes)) {
        (0, in_ram) => Some(Amount::Exactly(in_ram)),
        (_, 0) => None,
        (_, in_ram) => Some(Amount::AtLeast(in_ram)),
    }
}

/// Returns how many of these bytes were accessed. `None` if that's unknown for some of them and no
/// access to the others was seen. Small tensors usually share their pages, so unknown bytes are
/// ignored if they are too few to change the displayed number.
pub(crate) fn accessed_amount(accessed: &Accessed, total_bytes: u64) -> Option<Amount> {
    let unknown = accessed.table_bytes
        + accessed.shared_bytes
        + accessed.changed_bytes
        + accessed.not_mapped_bytes;
    let (least, most) = (accessed.accessed_bytes, accessed.accessed_bytes + unknown);
    let text = |bytes| bytes_and_percent(bytes, total_bytes);
    match least {
        _ if text(least) == text(most) => Some(Amount::Exactly(least)),
        0 => None,
        _ => Some(Amount::AtLeast(least)),
    }
}
