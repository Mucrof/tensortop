//! The page about one layer: a list of its tensors, and how often each of its experts was used.
//! Without a pass, the experts look like on the map. The tensors outside the layers have such a page
//! as well.

use std::ops::Range;

use ratatui::text::Line;
use tt_model::{Model, Piece, Tensor, TensorId};
use tt_session::{Amount, CacheLookups, UseCount};

use crate::canvas::{BOLD, Canvas, DIM, PLAIN, display_width, scroll_offset, to_column, truncate};
use crate::file;
use crate::footer::{Footer, common_hints, tensor_hints};
use crate::format::{bytes, count, escape, percent};
use crate::frame_data::{FrameData, ShownModel, all_tensors};
use crate::layout::{CellKind, Layout};
use crate::live::{MIN_SIZE, ViewSettings, draw_detail_header, hints};
use crate::map::{Map, SELECTION_MARK};
use crate::map_cells::MapCells;
use crate::map_text::{UnknownLocation, accessed_amount, in_ram, location_names};
use crate::state::{PageFindings, page_messages, passes_are_unavailable, shows_encoder};
use crate::{ColorSupport, legend};

/// Alignment of a column. `Left` is the position where the text starts, `Right` is the position
/// after its end. Numbers are right-aligned so that they can be compared.
#[derive(Clone, Copy)]
enum Alignment {
    Left(u16),
    Right(u16),
}

impl Alignment {
    /// Writes text, shifted to the right by `more` columns.
    fn draw(self, canvas: &mut Canvas, more: u16, row: u16, text: &Line) {
        let width = to_column(text.width());
        match self {
            Alignment::Left(column) => {
                let room = canvas.width().saturating_sub(column + more);
                if width > room {
                    canvas.text(
                        column + more,
                        row,
                        &truncate(&text.to_string(), room),
                        PLAIN,
                    );
                } else {
                    canvas.line(column + more, row, text, room);
                }
            }
            Alignment::Right(column) => {
                canvas.line((column + more).saturating_sub(width), row, text, width);
            }
        }
    }
}

type ColumnSpec = (Alignment, &'static str);

/// The columns after the name of the tensor, for a running model.
const LIVE_COLUMNS: [ColumnSpec; 6] = [
    (Alignment::Left(21), "type"),
    (Alignment::Right(37), "size"),
    (Alignment::Right(47), "in RAM"),
    (Alignment::Right(58), "passes"),
    (Alignment::Right(69), "from disk"),
    (Alignment::Left(71), "read from"),
];
/// If the accessed bits are shown, this replaces the number of passes.
const ACCESSED_COLUMN: ColumnSpec = (Alignment::Right(58), "accessed");
/// The same for a model file without an engine.
const FILE_COLUMNS: [ColumnSpec; 3] = [
    (Alignment::Left(21), "type"),
    (Alignment::Right(37), "size"),
    (Alignment::Right(56), "offset"),
];
/// Only shown if the model has several files.
const FILE_NAME_COLUMN: ColumnSpec = (Alignment::Left(58), "in file");

/// Width of the tensor names in the smallest window. In a wider one, long names get more room and
/// the other columns move to the right.
const NAME_WIDTH: u16 = 19;
/// Maximum width of a type name in the list. Only ik_llama.cpp has longer ones, for repacked
/// tensors. The page about the tensor shows the complete name.
const TYPE_WIDTH: u16 = 8;
/// Maximum number of rows reserved for the text below the list.
const MAX_TEXT_ROWS: usize = 3;

pub(crate) fn draw_page(
    canvas: &mut Canvas,
    frame: &FrameData,
    shown: &ShownModel,
    settings: &mut ViewSettings,
    colors: ColorSupport,
) {
    let model = shown.model;
    let (index, all) = settings.open_layer(model);
    let layout = Layout::single_layer(model, canvas.width(), index);
    let width = layout.columns.text_width(canvas.width());
    let total = (shown.stats)(&all_tensors(model));
    let top = draw_detail_header(canvas, frame, shown, &total, colors, width);

    let cells = || layout.lines.iter().flat_map(|line| &line.cells);
    let has_experts = cells().any(|cell| cell.kind == CellKind::Experts);
    let has_pass = shown.pass.is_some();
    let usage_cells = has_experts.then(|| MapCells::new(shown, &layout, has_pass));
    let mut of_layer = settings.clone();
    (of_layer.window, of_layer.half_rows) = (has_pass, false);
    of_layer.shown_symbols = usage_cells.iter().flat_map(MapCells::symbols).collect();
    let passes = shown.window.passes;
    let text_width = width.saturating_sub(1);
    let legend = usage_cells.as_ref().map(|usage_cells| {
        legend::lines(
            usage_cells,
            &of_layer,
            passes,
            &[],
            colors,
            text_width,
            frame.printed,
        )
    });
    let findings = PageFindings {
        total: &total,
        unknown_reasons: usage_cells
            .as_ref()
            .map_or(&[], |usage_cells| &usage_cells.unknown_reasons),
        shows_use_counts: has_pass,
    };
    let mut messages = page_messages(frame, Some(findings));
    let pieces: Vec<Piece> = all.iter().map(|id| Piece::Tensor(*id)).collect();
    let in_cache = (shown.cache_lookups)(&pieces);
    messages.extend(in_cache.map(|lookups| cache_text(&lookups)));
    messages.extend(
        layout
            .columns
            .experts_per_cell_note(model)
            .filter(|_| has_experts),
    );
    let footer = Footer {
        text: Vec::new(),
        legend: legend.unwrap_or_default(),
        messages,
        hints: hints(frame, settings, tensor_hints(settings, all.len()), colors),
    };

    let rows_of_bars = if has_experts { 2 } else { 0 };
    let text_rows = to_column(footer.rows(width).min(MAX_TEXT_ROWS));
    let end = canvas.height().saturating_sub(1 + text_rows + rows_of_bars);
    let list = TensorList {
        model,
        layer: index,
        tensors: &all,
        selected: settings.selected_tensor,
        width,
    };
    let unnamed = UnknownLocation::new(frame, shown, &total);
    let passes_unavailable = passes_are_unavailable(frame) || shows_encoder(frame);
    let mut columns = LIVE_COLUMNS;
    if shown.accessed.is_some() {
        columns[3] = ACCESSED_COLUMN;
    }
    let mut row = list.draw(canvas, top..end, &columns, |id, tensor| {
        let piece = [Piece::Tensor(id)];
        let stats = (shown.stats)(&piece);
        let disk = stats.disk.map(|disk| bytes(disk.read_bytes));
        vec![
            type_name(tensor),
            Line::from(bytes(tensor.range.len_bytes())),
            Line::from(match in_ram(&stats.locations) {
                Some(Amount::Exactly(in_ram)) => bytes(in_ram),
                Some(Amount::AtLeast(in_ram)) => format!("≥ {}", bytes(in_ram)),
                None => "?".to_owned(),
            }),
            Line::from(match &shown.accessed {
                Some(accessed) => {
                    let (accessed, size_bytes) = (accessed(&piece), tensor.range.len_bytes());
                    match accessed_amount(&accessed, size_bytes) {
                        Some(Amount::Exactly(bytes)) => percent(bytes, size_bytes),
                        Some(Amount::AtLeast(bytes)) => format!("≥ {}", percent(bytes, size_bytes)),
                        None => "?".to_owned(),
                    }
                }
                None if passes_unavailable => "?".to_owned(),
                None => use_count_text((shown.use_count)(&piece), passes),
            }),
            Line::from(disk.unwrap_or_else(|| "?".to_owned())),
            match (stats.locations.assumed_file_bytes, unnamed) {
                // Unknown until the first pass has started.
                (1.., UnknownLocation::NoPass | UnknownLocation::NotTraced) => Line::from("?"),
                _ => location_names(&stats.locations, unnamed, colors),
            },
        ]
    });
    if let Some(usage_cells) = usage_cells {
        let map = Map {
            model,
            layout: &layout,
            // Leave an empty row between the list and the bars if there is room.
            row: end.min(row + 1),
            selected: None,
        };
        map.draw_frame(canvas);
        map.draw_symbols(canvas, |line, cell| usage_cells.symbol(line, cell, colors));
        row = map.end();
    }
    footer.draw(canvas, row, width);
}

/// Returns how many of the experts of this layer the pass found in the engine's expert cache.
fn cache_text(lookups: &CacheLookups) -> String {
    format!(
        "Expert cache: {} of {} used experts were in it, and {} of all {} ({}).",
        lookups.hits,
        lookups.used,
        lookups.cached,
        lookups.experts,
        bytes(lookups.cached_bytes)
    )
}

fn type_name(tensor: &Tensor) -> Line<'static> {
    Line::from(truncate(&tensor.ty.to_string(), TYPE_WIDTH))
}

/// `64 of 64`
fn use_count_text(count: UseCount, passes: u32) -> String {
    match count {
        UseCount {
            used: 0,
            unknown: 1..,
        } => "?".to_owned(),
        UseCount { used, unknown: 0 } => format!("{used} of {passes}"),
        UseCount { used, .. } => format!("≥ {used} of {passes}"),
    }
}

/// Draws the page for a model file without an engine.
pub(crate) fn draw_for_file(canvas: &mut Canvas, model: &Model, settings: &mut ViewSettings) {
    let (index, all) = settings.open_layer(model);
    file::draw_title(canvas, model, canvas.width().min(MIN_SIZE.0));
    let files = model.files().len();
    let mut columns = FILE_COLUMNS.to_vec();
    columns.extend((files > 1).then_some(FILE_NAME_COLUMN));
    let list = TensorList {
        model,
        layer: index,
        tensors: &all,
        selected: settings.selected_tensor,
        width: canvas.width(),
    };
    let end = canvas.height().saturating_sub(1);
    let row = list.draw(canvas, 2..end, &columns, |_, tensor| {
        vec![
            type_name(tensor),
            Line::from(bytes(tensor.range.len_bytes())),
            Line::from(count(tensor.range.start)),
            Line::from(format!("{} of {files}", tensor.range.file.0 + 1)),
        ]
    });
    let mut hints = tensor_hints(settings, all.len());
    hints.extend(common_hints());
    let footer = Footer {
        text: Vec::new(),
        legend: Vec::new(),
        messages: Vec::new(),
        hints,
    };
    footer.draw(canvas, row, canvas.width());
}

/// A table with one row for each tensor of a layer.
struct TensorList<'a> {
    model: &'a Model,
    /// Index of the layer.
    layer: usize,
    tensors: &'a [TensorId],
    /// Index of the selected tensor.
    selected: usize,
    width: u16,
}

impl TensorList<'_> {
    /// Draws the column headings into the first row of `rows` and the tensors below it. Returns the
    /// first free row.
    fn draw(
        &self,
        canvas: &mut Canvas,
        rows: Range<u16>,
        columns_after_name: &[ColumnSpec],
        values: impl Fn(TensorId, &Tensor) -> Vec<Line<'static>>,
    ) -> u16 {
        let names: Vec<String> = self.tensors.iter().map(|id| self.name(*id)).collect();
        let longest = names
            .iter()
            .map(|name| display_width(name))
            .max()
            .unwrap_or(0);
        let more = self.width.saturating_sub(MIN_SIZE.0);
        let more = longest.saturating_sub(NAME_WIDTH).min(more);

        canvas.text(1, rows.start, &heading(self.model, self.layer), BOLD);
        for (edge, name) in columns_after_name {
            edge.draw(canvas, more, rows.start, &Line::styled(*name, DIM));
        }
        let mut row = rows.start + 1;
        let room = usize::from(rows.end.saturating_sub(row));
        let first = scroll_offset(self.selected, names.len(), room);
        let shown = self.tensors.iter().zip(&names).enumerate();
        for (index, (id, name)) in shown.skip(first).take(room) {
            let Some(tensor) = self.model.tensor(*id) else {
                continue;
            };
            let mut style = PLAIN;
            if index == self.selected {
                style = BOLD;
                canvas.text(0, row, SELECTION_MARK, style);
            }
            canvas.text(1, row, &truncate(name, NAME_WIDTH + more), style);
            for ((edge, _), value) in columns_after_name.iter().zip(values(*id, tensor)) {
                edge.draw(canvas, more, row, &value);
            }
            row += 1;
        }
        row
    }

    /// Returns the name without the layer prefix, because the heading already shows the layer.
    fn name(&self, id: TensorId) -> String {
        let name = self.model.tensor(id).map(short_name).unwrap_or_default();
        match self.model.layers().get(self.layer) {
            Some(layer) => name.replacen(&format!("blk.{}.", layer.number), "", 1),
            None => name,
        }
    }
}

/// Returns the name without the `.weight` suffix that nearly all tensors have.
pub(crate) fn short_name(tensor: &Tensor) -> String {
    let name = tensor.name.as_str();
    escape(name.strip_suffix(".weight").unwrap_or(name))
}

/// Returns the heading for the pages about a layer and its tensors.
pub(crate) fn heading(model: &Model, index: usize) -> String {
    match model.layers().get(index) {
        Some(layer) => format!("layer {}", layer.number),
        None => "non-layer tensors".to_owned(),
    }
}
