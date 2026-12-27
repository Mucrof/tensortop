//! Map of a model file without an engine. There is no use or location to show, so the cells show
//! sizes, and the text above the map shows what else can be computed from the file.

use std::collections::BTreeMap;

use ratatui::buffer::Buffer;
use ratatui::text::Line;
use tt_model::{Layer, Model, Piece, Reading, TensorNo, TensorType};

use crate::below::{Below, Hint, always, layers};
use crate::layout::{Cell, Layout};
use crate::live::{Look, Page, has_room};
use crate::map::{Map, table_name};
use crate::paper::{FAINT, PLAIN, Paper, Part, STRONG, cut, wrap};
use crate::state::name;
use crate::words::{self, bytes, list};
use crate::{help, layer, tensor};

/// Column of the text above the map, after its labels.
const TEXT: u16 = 13;
/// From the largest cells to the smallest. Each step stands for half the size of the previous one.
const BARS: [char; 8] = ['█', '▇', '▆', '▅', '▄', '▃', '▂', '▁'];

/// Draws the current page. Without an engine there are no passes or sources, so the map is shown
/// instead of those pages.
pub(crate) fn picture(model: &Model, look: &mut Look, width: u16, height: u16) -> Buffer {
    let mut paper = Paper::new(width, height);
    if has_room(&mut paper) {
        match look.page {
            Page::Map | Page::Passes | Page::Sources => map_page(&mut paper, model, look),
            Page::Layer => layer::of_a_file(&mut paper, model, look),
            Page::Tensor => tensor::of_a_file(&mut paper, model, look),
            Page::Help => help::of_a_file(&mut paper, model),
        }
    }
    paper.into_buffer()
}

fn map_page(paper: &mut Paper, model: &Model, look: &mut Look) {
    let (width, height) = (paper.width(), paper.height());
    let sheet = Sheet::new(model, width);
    // Two more rows are needed for the column headings and the key hints.
    let room = height.saturating_sub(sheet.map_row() + 2);
    let rows = Layout::rows(model, width, room, 0, false);
    let layout = look.lay_out(model, width, rows);
    let row = sheet.draw(paper, &layout, look.chosen);
    let mut hints = layers(&layout, look);
    hints.extend(always());
    sheet.below(&layout, hints).draw(paper, row, width);
}

/// Draws the map with all layers and without key hints, for output that isn't a terminal.
pub(crate) fn printed(model: &Model, width: u16) -> Buffer {
    let sheet = Sheet::new(model, width);
    let rows = u16::try_from(Layout::rows_needed(model, width, false)).unwrap_or(u16::MAX);
    let layout = Layout::new(model, width, rows, 0, false);
    let below = sheet.below(&layout, Vec::new());
    let height = u16::try_from(below.rows(width)).unwrap_or(u16::MAX);
    let height = height
        .saturating_add(sheet.map_row() + 1)
        .saturating_add(rows);
    // Leave one row empty below the map, and one where the key hints would be.
    let mut paper = Paper::new(width, height.saturating_add(2));
    let row = sheet.draw(&mut paper, &layout, None);
    below.draw(&mut paper, row, width);
    paper.into_buffer()
}

/// Draws the title line of all pages about a file.
pub(crate) fn title(paper: &mut Paper, model: &Model, width: u16) {
    let name = name(model);
    let parts = [
        Part::next([Line::styled("tensortop", FAINT), Line::default()]),
        Part::next([60, 36, 24].map(|width| Line::styled(cut(&name, width), STRONG))),
        Part::next([Line::from(bytes(model.size_bytes()))]),
        Part::at_end([Line::from("estimated, not measured")]),
    ];
    paper.parts(0, width, &parts, &[1, 1, 0]);
}

/// The parts of the map page that don't depend on which layers are visible.
struct Sheet<'a> {
    model: &'a Model,
    /// Width of the map and the text above it. The window can be wider.
    width: u16,
    /// The text below the title: labels, each with the lines next to it.
    texts: [(&'static str, Vec<String>); 2],
    /// The highest bar stands for 2^`highest` bytes or more.
    highest: u32,
}

impl<'a> Sheet<'a> {
    fn new(model: &'a Model, width: u16) -> Sheet<'a> {
        let all = Layout::new(model, width, u16::MAX, 0, false);
        let cells = all.lines.iter().flat_map(|line| &line.cells);
        let largest = cells.map(|cell| cell_bytes(model, cell)).max();
        let width = all.columns.width_of_words(width);
        let text = |text: String| wrap(&text, width.saturating_sub(TEXT + 1));
        Sheet {
            model,
            width,
            texts: [
                ("one token", text(one_token(model))),
                ("at load", text(at_load(model))),
            ],
            highest: largest.and_then(u64::checked_ilog2).unwrap_or(0),
        }
    }

    /// Returns the row of the column headings.
    fn map_row(&self) -> u16 {
        let lines: usize = self.texts.iter().map(|(_, lines)| lines.len()).sum();
        u16::try_from(1 + lines).unwrap_or(u16::MAX)
    }

    /// Returns the first row below the map.
    fn draw(&self, paper: &mut Paper, layout: &Layout, chosen: Option<usize>) -> u16 {
        title(paper, self.model, self.width);
        let mut row = 1;
        for (about, lines) in &self.texts {
            paper.text(1, row, about, FAINT);
            for line in lines {
                paper.text(TEXT, row, line, PLAIN);
                row += 1;
            }
        }
        let map = Map {
            model: self.model,
            layout,
            row,
            chosen,
        };
        map.frame(paper);
        map.signs(paper, |line, cell| {
            let cell = layout.lines.get(line)?.cells.get(cell)?;
            let whole = cell
                .pieces
                .iter()
                .any(|piece| read_whole(self.model, *piece));
            let bar = self.bar(cell_bytes(self.model, cell));
            Some((bar, if whole { STRONG } else { FAINT }))
        });
        if layout.columns.blocks.is_empty() {
            self.layers_in_words(paper, &map);
        }
        map.end()
    }

    /// Writes the size and the tensor types of each layer next to its cells. Only a model without
    /// experts has room for that.
    fn layers_in_words(&self, paper: &mut Paper, map: &Map) {
        let size = map.layout.columns.words;
        let stored = size + 11;
        paper.text(size, map.row, "size", FAINT);
        paper.text(stored, map.row, "stored as", FAINT);
        let layers = self.model.layers().get(map.layout.seen.clone());
        for (layer, line) in layers.unwrap_or_default().iter().zip(&map.layout.lines) {
            let row = map.row_of(line);
            let types = types(self.model, layer);
            let sum = types.iter().map(|(_, bytes)| bytes).sum();
            paper.text(size, row, &bytes(sum), PLAIN);
            let names: Vec<String> = types.iter().map(|(ty, _)| ty.to_string()).collect();
            paper.text(stored, row, &names.join(", "), PLAIN);
        }
    }

    fn bar(&self, bytes: u64) -> char {
        let Some(power) = bytes.checked_ilog2() else {
            return ' ';
        };
        let step = usize::try_from(self.highest.saturating_sub(power)).unwrap_or(usize::MAX);
        BARS.get(step).copied().unwrap_or('▁')
    }

    fn below(&self, layout: &Layout, hints: Vec<Hint>) -> Below {
        Below {
            text: Vec::new(),
            legend: vec![Line::from(self.legend())],
            sentences: self.sentences(layout),
            hints,
        }
    }

    /// `█ 64 MiB or more  ▇ 32  ▆ 16  ▅ 8  ▄ 4  ▃ 2  ▂ 1  ▁ less`
    fn legend(&self) -> String {
        let mut steps = Vec::new();
        let mut unit_before = "";
        for (bar, step) in BARS.iter().zip(0..) {
            let Some(power) = self.highest.checked_sub(step) else {
                break;
            };
            let (number, unit) = words::power_of_two(power);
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

    fn sentences(&self, layout: &Layout) -> Vec<String> {
        let mut sentences = Vec::new();
        sentences.extend(skipped(self.model));
        sentences.extend(layout.columns.several_in_a_cell());
        sentences
    }
}

fn cell_bytes(model: &Model, cell: &Cell) -> u64 {
    let pieces = cell.pieces.iter();
    pieces.map(|piece| model.piece_bytes(*piece)).sum()
}

/// Whether every token reads the whole piece.
fn read_whole(model: &Model, piece: Piece) -> bool {
    let (Piece::Tensor(no) | Piece::Rows { tensor: no, .. }) = piece else {
        return false;
    };
    model.tensor(no).is_some_and(|tensor| {
        let whole = matches!(
            tensor.reading,
            Reading::Whole | Reading::ByRowAndWhole { .. }
        );
        whole && !tensor.skipped
    })
}

/// Returns the data types in a layer with the total size of their tensors, largest first.
fn types(model: &Model, layer: &Layer) -> Vec<(TensorType, u64)> {
    let mut types: Vec<(TensorType, u64)> = Vec::new();
    let tensors = layer.tensors.iter().filter_map(|no| model.tensor(*no));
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
fn one_token(model: &Model) -> String {
    let token = model.one_token();
    let all: u64 = model
        .tensors()
        .map(|(_, tensor)| tensor.range.len_bytes())
        .sum();
    let amount = words::part(token.total_bytes(), all);
    let parts: Vec<String> = experts(model).into_iter().chain(rows(model)).collect();
    let loaded = model.tensors().all(|(_, tensor)| !tensor.skipped);
    if parts.is_empty() && loaded {
        return format!("reads {amount}: everything");
    }
    let rest = if loaded {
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

/// Describes how many experts one token uses. `None` if the engine doesn't load any.
fn experts(model: &Model) -> Option<String> {
    // Maps the expert sets of a layer, as (used per token, total), to the number of such layers.
    let mut kinds: BTreeMap<Vec<(Option<u32>, u32)>, usize> = BTreeMap::new();
    for layer in model.layers() {
        let sets = layer.expert_sets.iter().filter_map(|no| {
            let set = model.expert_set(*no)?;
            let mut tensors = set.tensors.iter().filter_map(|no| model.tensor(*no));
            let loaded = tensors.any(|tensor| !tensor.skipped);
            loaded.then_some((set.used_per_token, set.experts))
        });
        let sets: Vec<(Option<u32>, u32)> = sets.collect();
        if !sets.is_empty() {
            *kinds.entry(sets).or_default() += 1;
        }
    }
    let with_experts: usize = kinds.values().sum();
    let layers = model.layers().len();
    let of_set = |(used, experts): &(Option<u32>, u32)| match used {
        Some(used) => format!("{used} of {experts}"),
        None => format!("an unknown number of {experts}"),
    };
    let which = match kinds.len() {
        0 => return None,
        1 => {
            let sets: Vec<String> = kinds.keys().flatten().map(of_set).collect();
            format!("{} experts", list(&sets))
        }
        _ => "some of the experts".to_owned(),
    };
    Some(match with_experts {
        some if some == layers => format!("{which} in each layer"),
        1 => format!("{which} in one layer"),
        some => format!("{which} in each of {some} layers"),
    })
}

/// Describes the embedding tables from which one token reads a single row.
fn rows(model: &Model) -> Option<String> {
    let mut tables = model
        .tensors()
        .filter(|(_, tensor)| matches!(tensor.reading, Reading::ByRow { .. }) && !tensor.skipped)
        .map(|(no, _)| no);
    let first = tables.next()?;
    Some(match tables.count() {
        0 => format!("one row of {}", table_name(model, first)),
        others => format!("one row of each of {} embedding tables", others + 1),
    })
}

/// Describes how much of the file is repacked when the engine loads the model.
fn at_load(model: &Model) -> String {
    let copied: u64 = model
        .converted_at_load()
        .map(|no| model.piece_bytes(Piece::Tensor(no)))
        .sum();
    let how = "by default, llama.cpp on x86 without a GPU repacks";
    match copied {
        0 => format!("{how} none of it"),
        _ => format!("{how} {} of it", bytes(copied)),
    }
}

/// Returns a message if the file contains tensors that the engine doesn't load by default.
fn skipped(model: &Model) -> Option<String> {
    let skipped = || model.tensors().filter(|(_, tensor)| tensor.skipped);
    let sum: u64 = skipped().map(|(_, tensor)| tensor.range.len_bytes()).sum();
    let mut layers: Vec<u32> = skipped().filter_map(|(_, tensor)| tensor.layer).collect();
    layers.dedup();
    let names = |no: &TensorNo| table_name(model, *no);
    let what = match layers.as_slice() {
        _ if sum == 0 => return None,
        [] => list(&skipped().map(|(no, _)| names(&no)).collect::<Vec<_>>()),
        [one] => format!("layer {one}"),
        several => {
            let numbers: Vec<String> = several.iter().map(u32::to_string).collect();
            format!("layers {}", list(&numbers))
        }
    };
    Some(format!(
        "By default, llama.cpp does not load {what} ({} of the file).",
        bytes(sum)
    ))
}
