//! Map of a model file without an engine. There is no use or location to show, so the cells show
//! sizes, and the text above the map shows what else can be computed from the file.

use std::collections::BTreeMap;

use ratatui::buffer::Buffer;
use ratatui::text::Line;
use tt_model::{Layer, Model, Piece, ReadPattern, TensorType};

use crate::canvas::{BOLD, Canvas, DIM, PLAIN, Segment, truncate, wrap};
use crate::footer::{Footer, Hint, common_hints, layer_hints};
use crate::format::{self, bytes, enumerate};
use crate::layout::{Cell, Layout, slices_name};
use crate::live::{Page, ViewSettings, is_large_enough};
use crate::map::{Map, table_name};
use crate::state::model_name;
use crate::{help, layer, tensor};

/// Column of the text above the map, after its labels.
const TEXT_COLUMN: u16 = 13;
/// From the largest cells to the smallest. Each step stands for half the size of the previous one.
const BARS: [char; 8] = ['█', '▇', '▆', '▅', '▄', '▃', '▂', '▁'];

/// Draws the current page. Without an engine there are no passes or sources, so the map is shown
/// instead of those pages.
pub(crate) fn draw_page(
    model: &Model,
    settings: &mut ViewSettings,
    width: u16,
    height: u16,
) -> Buffer {
    let mut canvas = Canvas::new(width, height);
    if is_large_enough(&mut canvas) {
        match settings.page {
            Page::Map | Page::Passes | Page::Sources => draw_map_page(&mut canvas, model, settings),
            Page::Layer => layer::draw_for_file(&mut canvas, model, settings),
            Page::Tensor => tensor::draw_for_file(&mut canvas, model, settings),
            Page::Help => help::draw_for_file(&mut canvas, model),
        }
    }
    canvas.into_buffer()
}

fn draw_map_page(canvas: &mut Canvas, model: &Model, settings: &mut ViewSettings) {
    let (width, height) = (canvas.width(), canvas.height());
    let map = FileMap::new(model, width);
    // Two more rows are needed for the column headings and the key hints.
    let room = height.saturating_sub(map.map_row() + 2);
    let rows = Layout::rows(model, width, room, 0, false);
    let layout = settings.layout(model, width, rows);
    let row = map.draw(canvas, &layout, settings.selected_layer);
    let mut hints = layer_hints(&layout, settings);
    hints.extend(common_hints());
    map.footer(&layout, hints).draw(canvas, row, width);
}

/// Draws the map with all layers and without key hints, for output that isn't a terminal.
pub(crate) fn draw_full(model: &Model, width: u16) -> Buffer {
    let map = FileMap::new(model, width);
    let rows = u16::try_from(Layout::rows_needed(model, width, false)).unwrap_or(u16::MAX);
    let layout = Layout::new(model, width, rows, 0, false);
    let footer = map.footer(&layout, Vec::new());
    let height = u16::try_from(footer.rows(width)).unwrap_or(u16::MAX);
    let height = height
        .saturating_add(map.map_row() + 1)
        .saturating_add(rows);
    // Leave one row empty below the map, and one where the key hints would be.
    let mut canvas = Canvas::new(width, height.saturating_add(2));
    let row = map.draw(&mut canvas, &layout, None);
    footer.draw(&mut canvas, row, width);
    canvas.into_buffer()
}

/// Draws the title line of all pages about a file.
pub(crate) fn draw_title(canvas: &mut Canvas, model: &Model, width: u16) {
    let name = model_name(model);
    let parts = [
        Segment::next([Line::styled("tensortop", DIM), Line::default()]),
        Segment::next([60, 36, 24].map(|width| Line::styled(truncate(&name, width), BOLD))),
        Segment::next([Line::from(bytes(model.size_bytes()))]),
        Segment::at_end([Line::from("estimated, not measured")]),
    ];
    canvas.segments(0, width, &parts, &[1, 1, 0]);
}

/// The parts of the map page that don't depend on which layers are visible.
struct FileMap<'a> {
    model: &'a Model,
    /// Width of the map and the text above it. The window can be wider.
    width: u16,
    /// The text below the title: labels, each with the lines next to it.
    texts: [(&'static str, Vec<String>); 2],
    /// The highest bar stands for 2^`max_power` bytes or more.
    max_power: u32,
}

impl<'a> FileMap<'a> {
    fn new(model: &'a Model, width: u16) -> FileMap<'a> {
        let all = Layout::new(model, width, u16::MAX, 0, false);
        let cells = all.lines.iter().flat_map(|line| &line.cells);
        let largest = cells.map(|cell| cell_bytes(model, cell)).max();
        let width = all.columns.text_width(width);
        let text = |text: String| wrap(&text, width.saturating_sub(TEXT_COLUMN + 1));
        FileMap {
            model,
            width,
            texts: [
                ("one token", text(one_token_text(model))),
                ("at load", text(repacking_text(model))),
            ],
            max_power: largest.and_then(u64::checked_ilog2).unwrap_or(0),
        }
    }

    /// Returns the row of the column headings.
    fn map_row(&self) -> u16 {
        let lines: usize = self.texts.iter().map(|(_, lines)| lines.len()).sum();
        u16::try_from(1 + lines).unwrap_or(u16::MAX)
    }

    /// Returns the first row below the map.
    fn draw(&self, canvas: &mut Canvas, layout: &Layout, selected: Option<usize>) -> u16 {
        draw_title(canvas, self.model, self.width);
        let mut row = 1;
        for (description, lines) in &self.texts {
            canvas.text(1, row, description, DIM);
            for line in lines {
                canvas.text(TEXT_COLUMN, row, line, PLAIN);
                row += 1;
            }
        }
        let map = Map {
            model: self.model,
            layout,
            row,
            selected,
        };
        map.draw_frame(canvas);
        map.draw_symbols(canvas, |line, cell| {
            let cell = layout.lines.get(line)?.cells.get(cell)?;
            let whole = cell
                .pieces
                .iter()
                .any(|piece| is_read_completely(self.model, *piece));
            let bar = self.bar(cell_bytes(self.model, cell));
            Some((bar, if whole { BOLD } else { DIM }))
        });
        if let Some(column) = layout.columns.text {
            self.draw_layer_text(canvas, &map, column);
        }
        map.end()
    }

    /// Writes the size and the tensor types of each layer next to its cells. `size` is the column
    /// where the text starts.
    fn draw_layer_text(&self, canvas: &mut Canvas, map: &Map, size: u16) {
        let column = size + 11;
        canvas.text(size, map.row, "size", DIM);
        canvas.text(column, map.row, "stored as", DIM);
        let layers = self.model.layers().get(map.layout.visible.clone());
        for (layer, line) in layers.unwrap_or_default().iter().zip(&map.layout.lines) {
            let row = map.row_of_line(line);
            let types = layer_types(self.model, layer);
            let sum = types.iter().map(|(_, bytes)| bytes).sum();
            canvas.text(size, row, &bytes(sum), PLAIN);
            let names: Vec<String> = types.iter().map(|(ty, _)| ty.to_string()).collect();
            canvas.text(column, row, &names.join(", "), PLAIN);
        }
    }

    fn bar(&self, bytes: u64) -> char {
        let Some(exponent) = bytes.checked_ilog2() else {
            return ' ';
        };
        let step = usize::try_from(self.max_power.saturating_sub(exponent)).unwrap_or(usize::MAX);
        BARS.get(step).copied().unwrap_or('▁')
    }

    fn footer(&self, layout: &Layout, hints: Vec<Hint>) -> Footer {
        Footer {
            text: Vec::new(),
            legend: vec![Line::from(self.legend())],
            messages: self.messages(layout),
            hints,
        }
    }

    /// `█ 64 MiB or more  ▇ 32  ▆ 16  ▅ 8  ▄ 4  ▃ 2  ▂ 1  ▁ less`
    fn legend(&self) -> String {
        let mut steps = Vec::new();
        let mut unit_before = "";
        for (bar, step) in BARS.iter().zip(0..) {
            let Some(exponent) = self.max_power.checked_sub(step) else {
                break;
            };
            let (number, unit) = format::power_of_two(exponent);
            steps.push(match step {
                0 => format!("{bar} {number} {unit} or more"),
                7 => format!("{bar} less"),
                _ if unit == unit_before => format!("{bar} {number}"),
                _ => format!("{bar} {number} {unit}"),
            });
            unit_before = unit;
        }
        steps.join("  ")
    }

    fn messages(&self, layout: &Layout) -> Vec<String> {
        let mut messages = Vec::new();
        messages.extend(skipped_text(self.model));
        messages.extend(layout.columns.experts_per_cell_note(self.model));
        messages
    }
}

fn cell_bytes(model: &Model, cell: &Cell) -> u64 {
    let pieces = cell.pieces.iter();
    pieces.map(|piece| model.piece_bytes(*piece)).sum()
}

/// Whether every token reads the whole piece.
fn is_read_completely(model: &Model, piece: Piece) -> bool {
    let (Piece::Tensor(id) | Piece::Rows { tensor: id, .. }) = piece else {
        return false;
    };
    model.tensor(id).is_some_and(|tensor| {
        let whole = matches!(
            tensor.read_pattern,
            ReadPattern::Whole | ReadPattern::ByRowAndWhole { .. }
        );
        whole && !tensor.skipped
    })
}

/// Returns the data types in a layer with the total size of their tensors, largest first.
fn layer_types(model: &Model, layer: &Layer) -> Vec<(TensorType, u64)> {
    let mut types: Vec<(TensorType, u64)> = Vec::new();
    let tensors = layer.tensors.iter().filter_map(|id| model.tensor(*id));
    for tensor in tensors.filter(|tensor| !tensor.range.is_empty()) {
        let bytes = tensor.range.len_bytes();
        match types.iter_mut().find(|(ty, _)| *ty == tensor.ty) {
            Some((_, sum)) => *sum += bytes,
            None => types.push((tensor.ty, bytes)),
        }
    }
    types.sort_by_key(|(_, bytes)| std::cmp::Reverse(*bytes));
    types
}

/// Describes what a pass over one token reads, as far as that's known from the file.
fn one_token_text(model: &Model) -> String {
    let token = model.one_token_reads();
    let all: u64 = model
        .tensors()
        .map(|(_, tensor)| tensor.range.len_bytes())
        .sum();
    let amount = format::bytes_and_percent(token.total_bytes(), all);
    let parts: Vec<String> = experts_text(model)
        .into_iter()
        .chain(lookup_text(model))
        .collect();
    let is_loaded = model.tensors().all(|(_, tensor)| !tensor.skipped);
    if parts.is_empty() && is_loaded {
        return format!("reads {amount}: everything");
    }
    let rest = if is_loaded {
        "all other tensors"
    } else {
        "all other loaded tensors"
    };
    let least = if token.incomplete { "at least " } else { "" };
    let mut text = format!("reads {least}{amount}: ");
    for part in &parts {
        text.push_str(part);
        text.push_str(", ");
    }
    text + "and " + rest
}

/// Describes how many experts or adapters one token uses. `None` if the engine doesn't load any.
fn experts_text(model: &Model) -> Option<String> {
    // Maps the expert sets of a layer, as (used per token, total), to the number of such layers.
    let mut kinds: BTreeMap<Vec<(Option<u32>, u32)>, usize> = BTreeMap::new();
    for layer in model.layers() {
        let sets = layer.expert_sets.iter().filter_map(|id| {
            let set = model.expert_set(*id)?;
            let mut tensors = set.tensors.iter().filter_map(|id| model.tensor(*id));
            let is_loaded = tensors.any(|tensor| !tensor.skipped);
            is_loaded.then_some((set.used_per_token, set.experts))
        });
        let sets: Vec<(Option<u32>, u32)> = sets.collect();
        if !sets.is_empty() {
            *kinds.entry(sets).or_default() += 1;
        }
    }
    let with_experts: usize = kinds.values().sum();
    let layers = model.layers().len();
    let describe_set = |(used, experts): &(Option<u32>, u32)| match used {
        Some(used) => format!("{used} of {experts}"),
        None => format!("an unknown number of {experts}"),
    };
    let which = match kinds.len() {
        0 => return None,
        1 => {
            let sets: Vec<String> = kinds.keys().flatten().map(describe_set).collect();
            format!("{} {}", enumerate(&sets), slices_name(model))
        }
        _ => format!("some of the {}", slices_name(model)),
    };
    Some(match with_experts {
        some if some == layers => format!("{which} in each layer"),
        1 => format!("{which} in one layer"),
        some => format!("{which} in each of {some} layers"),
    })
}

/// Describes the embedding tables from which one token reads a single row.
fn lookup_text(model: &Model) -> Option<String> {
    let mut tables = model
        .tensors()
        .filter(|(_, tensor)| {
            matches!(tensor.read_pattern, ReadPattern::ByRow { .. }) && !tensor.skipped
        })
        .map(|(id, _)| id);
    let first = tables.next()?;
    Some(match tables.count() {
        0 => format!("one row of {}", table_name(model, first)),
        others => format!("one row of each of {} embedding tables", others + 1),
    })
}

/// Describes how much of the file is repacked when the engine loads the model.
fn repacking_text(model: &Model) -> String {
    let copied: u64 = model
        .repacked_at_load()
        .map(|id| model.piece_bytes(Piece::Tensor(id)))
        .sum();
    let access = "by default, llama.cpp on x86 without a GPU repacks";
    match copied {
        0 => format!("{access} none of it"),
        _ => format!("{access} {} of it", bytes(copied)),
    }
}

/// Returns a message if the file contains tensors that a pass doesn't use by default.
fn skipped_text(model: &Model) -> Option<String> {
    let (mut layers, mut others, mut sum) = (Vec::new(), Vec::new(), 0);
    for (id, tensor) in model.tensors().filter(|(_, tensor)| tensor.skipped) {
        sum += tensor.range.len_bytes();
        match tensor.layer {
            Some(layer) => layers.push(layer),
            None => others.push(table_name(model, id)),
        }
    }
    if sum == 0 {
        return None;
    }
    layers.dedup();
    let numbers: Vec<String> = layers.iter().map(u32::to_string).collect();
    let mut labels = match numbers.as_slice() {
        [] => Vec::new(),
        [one] => vec![format!("layer {one}")],
        several => vec![format!("layers {}", enumerate(several))],
    };
    // An encoder for images can have hundreds of tensors.
    if others.len() > 3 {
        let more = others.len() - 1;
        others.truncate(1);
        others.push(format!("{more} other tensors"));
    }
    labels.append(&mut others);
    Some(format!(
        "By default, a pass does not use {} ({} of the file).",
        enumerate(&labels),
        bytes(sum)
    ))
}
