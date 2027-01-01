//! Layout of the map: what each cell stands for, and its position.
//!
//! Each layer has one line: a cell for all small tensors, one for each attention matrix, one for
//! the shared experts, and then the experts. A dense layer has its feed-forward matrices there, and
//! then its adapter slots if there are any. The tensors outside the layers are in the lines below.
//! Every byte of every tensor belongs to exactly one cell. The layout depends on the kind of a
//! tensor, how it's read, its layer and its expert set, but never on its name.

use std::ops::Range;

use tt_model::{
    AttentionPart, ExpertSet, Layer, Model, Piece, ReadPattern, SetId, TensorId, TensorKind,
};

use crate::canvas::to_column;
use crate::map::TABLE_NAME_WIDTH;

/// The map of a model for one window size: its columns and the visible lines.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct Layout {
    pub columns: Columns,
    /// From top to bottom.
    pub lines: Vec<Line>,
    /// Indices of the visible layers.
    pub visible: Range<usize>,
    /// Total number of layers, including those that aren't visible.
    pub layer_count: usize,
}

/// One layer, or tensors outside the layers.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct Line {
    /// Row on the map, starting at 0. If the cells have half the height, two layers share a row,
    /// and the first of them is the upper one.
    pub row: u16,
    pub kind: LineKind,
    /// Index of the layer, or the number of layers for tensors outside the layers.
    pub index: usize,
    pub cells: Vec<Cell>,
    /// The embedding table whose rows are at the end of the line, after its name.
    pub table: Option<TensorId>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum LineKind {
    /// The layer with this number.
    Layer(u32),
    /// The output matrix, all small tensors outside the layers, and the first embedding table.
    NonLayer,
    /// Another embedding table.
    Table,
}

/// One character of the map.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct Cell {
    pub column: u16,
    pub kind: CellKind,
    pub pieces: Vec<Piece>,
}

/// What a cell contains.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum CellKind {
    /// Norms, the router, and all other tensors without a cell of their own.
    Small,
    Attention,
    SharedExperts,
    FeedForward,
    /// Experts or adapter slots.
    Experts,
    Output,
    /// A range of rows of an embedding table.
    Rows,
}

/// Positions of the columns, which are the same for all layers.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct Columns {
    /// The column after the last digit of the layer number.
    pub number_end: u16,
    pub small: u16,
    /// Column of the first attention matrix, and the number of cells for these matrices.
    pub attention: u16,
    pub attention_cells: u16,
    /// Set if no layer has attention matrices other than one each for query, key, value and output.
    /// Each of the four then has a fixed column. Otherwise the matrices are in file order.
    pub only_qkvo: bool,
    pub shared: Option<u16>,
    /// Column of the first expert, or of the first feed-forward matrix in a layer without experts.
    pub experts: u16,
    /// Number of cells for feed-forward matrices, in the layer that has the most.
    pub feed_forward_cells: u16,
    /// Number of experts that share a cell.
    pub experts_per_cell: u32,
    /// One for each expert set, in the layer that has the most. If the sets contain adapters, the
    /// cells are to the right of the feed-forward matrices.
    pub blocks: Vec<Block>,
    /// Column of the output matrix.
    pub output: u16,
    /// Column of an embedding table's name, and of the first cell for its rows.
    pub table: u16,
    pub rows: u16,
    /// Column of the text about a layer. `None` if the experts need the room.
    pub text: Option<u16>,
    /// The column after the last cell of the map.
    pub end: u16,
}

/// The cells of one expert set.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Block {
    pub column: u16,
    pub cells: u16,
    /// Number of experts, in the layer that has the most.
    pub experts: u32,
}

/// The standard attention matrices, in the order of their columns.
const QKVO: [AttentionPart; 4] = [
    AttentionPart::Query,
    AttentionPart::Key,
    AttentionPart::Value,
    AttentionPart::Output,
];
/// Maximum number of cells for attention matrices, and for feed-forward matrices. If a layer has
/// more, the rest share the last cell. Encoder-decoder models have twelve attention matrices per
/// line: the encoder's self-attention, and the self-attention and cross-attention of the decoder
/// layer with the same number.
const MAX_MATRICES: u16 = 12;
/// Maximum number of expert sets with cells of their own. Further sets are shown with the small
/// tensors.
const MAX_SETS: usize = 4;
/// Maximum number of experts in a set. Larger sets are shown with the small tensors: llama.cpp
/// doesn't load such a model, and the cells for a malformed file could use up all memory.
// ENGINE(llama.cpp b13710): src/llama-hparams.h LLAMA_MAX_EXPERTS
const MAX_EXPERTS: u32 = 4096;
/// Maximum number of cells for the rows of an embedding table. With the name in front of them, the
/// line is about as wide as one with 64 experts.
const MAX_ROW_CELLS: u16 = 48;
/// Maximum number of embedding tables with cells for their rows. These are the first ones in the
/// file that have at least 1 % of the model's bytes, or the largest one if none has. The others are
/// shown with the small tensors.
const MAX_TABLES: usize = 3;

/// Minimum number of columns for the text about a layer.
const MIN_TEXT_WIDTH: u16 = 40;
/// Minimum number of rows between the map and the key hints, for the legend or a message.
const MIN_TEXT_ROWS: u16 = 1;
/// Minimum number of rows below a map that doesn't show all layers. They are reserved even if there
/// is no message, so that the map keeps its height when one appears.
const MIN_TEXT_ROWS_WHEN_SCROLLED: u16 = 3;

impl Layout {
    /// `rows` is the height of the map without its heading. `top` is the index of the first layer
    /// to show, which is reduced if there is room for more layers. With `half_rows`, two layers
    /// share a row.
    pub(crate) fn new(model: &Model, width: u16, rows: u16, top: usize, half_rows: bool) -> Layout {
        let columns = Columns::new(model, width);
        let end = non_layer_lines(model, &columns, width);
        let layers = model.layers();
        let per_row = if half_rows { 2 } else { 1 };
        let room = usize::from(rows)
            .saturating_sub(end.len())
            .saturating_mul(per_row);
        let first = top.min(layers.len().saturating_sub(room));
        let visible = first..layers.len().min(first.saturating_add(room));
        let mut lines: Vec<Line> = layers[visible.clone()]
            .iter()
            .zip(first..)
            .map(|(layer, index)| Line {
                row: u16::try_from((index - first) / per_row).unwrap_or(u16::MAX),
                ..layer_line(model, &columns, layer, index)
            })
            .collect();
        let next_row = lines.last().map_or(0, |line| line.row.saturating_add(1));
        lines.extend(
            (next_row..)
                .zip(end)
                .map(|(row, line)| Line { row, ..line }),
        );
        Layout {
            columns,
            lines,
            visible,
            layer_count: layers.len(),
        }
    }

    /// Returns a layout with only this layer, in the same columns as on the map.
    pub(crate) fn single_layer(model: &Model, width: u16, index: usize) -> Layout {
        let columns = Columns::new(model, width);
        let layers = model.layers();
        let layer = layers.get(index);
        let lines = layer.map(|layer| layer_line(model, &columns, layer, index));
        Layout {
            columns,
            lines: lines.into_iter().collect(),
            visible: index..index + usize::from(layer.is_some()),
            layer_count: layers.len(),
        }
    }

    /// Returns the number of rows needed to show all layers.
    pub(crate) fn rows_needed(model: &Model, width: u16, half_rows: bool) -> usize {
        let layers = model.layers().len();
        let end = non_layer_lines(model, &Columns::new(model, width), width).len();
        end + if half_rows {
            layers.div_ceil(2)
        } else {
            layers
        }
    }

    /// Returns the height of the map if there are `room` rows between its heading and the key hints
    /// and the text below the map needs `text_rows` of them.
    pub(crate) fn rows(
        model: &Model,
        width: u16,
        room: u16,
        text_rows: u16,
        half_rows: bool,
    ) -> u16 {
        let rows = room.saturating_sub(text_rows.max(MIN_TEXT_ROWS));
        if Layout::rows_needed(model, width, half_rows) > usize::from(rows) {
            rows.min(room.saturating_sub(MIN_TEXT_ROWS_WHEN_SCROLLED))
        } else {
            rows
        }
    }
}

impl Columns {
    fn new(model: &Model, width: u16) -> Columns {
        let layers = model.layers();
        let digits = layers
            .last()
            .map_or(1, |layer| layer.number.to_string().len());
        let number_end = 1 + to_column(digits.max(3));
        let small = number_end + 1;
        let output = small + 2;
        let attention = small + 2;

        let (mut attention_most, mut only_qkvo) = (0, true);
        let (mut feed_forward_most, mut any_shared) = (0, false);
        let mut experts_most: Vec<u32> = Vec::new();
        for layer in layers {
            let matrices = attention_matrices(model, layer);
            attention_most = matrices.len().max(attention_most);
            only_qkvo &= QKVO.iter().all(|four| {
                let is_same = matrices.iter().filter(|(part, _)| part == four);
                is_same.count() <= 1
            }) && matrices.iter().all(|(part, _)| QKVO.contains(part));
            let parts = || kinds_of(model, layer);
            any_shared |= parts().any(|(part, _)| part == CellKind::SharedExperts);
            let count = parts()
                .filter(|(part, _)| *part == CellKind::FeedForward)
                .count();
            feed_forward_most = count.max(feed_forward_most);
            for (index, (_, set)) in shown_sets(model, layer).enumerate() {
                match experts_most.get_mut(index) {
                    Some(max) => *max = set.experts.max(*max),
                    None => experts_most.push(set.experts),
                }
            }
        }

        let attention_cells = match to_column(attention_most) {
            0 => 0,
            _ if only_qkvo => 4,
            several => several.min(MAX_MATRICES),
        };
        // The heading above the attention matrices has four letters.
        let after_attention = match attention_cells {
            0 => attention,
            cells => attention + cells.max(4) + 1,
        };
        let shared = any_shared.then_some(after_attention);
        let experts = after_attention + if any_shared { 2 } else { 0 };
        let feed_forward_cells = to_column(feed_forward_most).min(MAX_MATRICES);
        let has_adapters = has_adapters(model);
        // The heading above the feed-forward matrices has three letters.
        let first_block = match has_adapters {
            true => experts + feed_forward_cells.max(3) + 1,
            false => experts,
        };
        let (experts_per_cell, blocks) = distribute(&experts_most, first_block, width);
        let table = experts.max(output + 2);
        let rows = table + TABLE_NAME_WIDTH;
        let experts_end = blocks.last().map_or(experts + feed_forward_cells, |block| {
            block.column.saturating_add(block.cells)
        });
        let text = experts_end.max(experts + 3) + 4;
        let has_room = text.saturating_add(MIN_TEXT_WIDTH) <= width;
        let text = (has_room && (blocks.is_empty() || has_adapters)).then_some(text);
        Columns {
            number_end,
            small,
            attention,
            attention_cells,
            only_qkvo,
            shared,
            experts,
            feed_forward_cells,
            experts_per_cell,
            blocks,
            output,
            table,
            rows,
            text,
            end: experts_end.max(rows + MAX_ROW_CELLS),
        }
    }
}

impl Columns {
    /// Returns the width of the text above and below the map. It's limited so that the text doesn't
    /// extend far beyond a small map in a wide window.
    pub(crate) fn text_width(&self, window: u16) -> u16 {
        self.end.saturating_add(1).max(80).min(window)
    }

    /// Returns a message if every cell stands for several experts.
    pub(crate) fn experts_per_cell_note(&self, model: &Model) -> Option<String> {
        let (each, slices) = (self.experts_per_cell, slices_name(model));
        (each > 1 && !self.blocks.is_empty())
            .then(|| format!("Each cell represents {each} {slices}."))
    }
}

/// Returns the number of experts per cell, which is as small as the width allows, and the cells of
/// each expert set. The sets are next to each other with a gap of one column.
fn distribute(largest: &[u32], column: u16, width: u16) -> (u32, Vec<Block>) {
    let room = u32::from(width.saturating_sub(column));
    let gaps = u32::try_from(largest.len())
        .unwrap_or(u32::MAX)
        .saturating_sub(1);
    let fits = |per_cell: &u32| {
        let cells = largest.iter().map(|experts| experts.div_ceil(*per_cell));
        cells.sum::<u32>() + gaps <= room
    };
    let per_cell = (1..MAX_EXPERTS).find(fits).unwrap_or(MAX_EXPERTS);
    let mut blocks = Vec::new();
    let mut column = column;
    for &experts in largest {
        // The cells fit into the window, so the conversion can't fail.
        let cells = u16::try_from(experts.div_ceil(per_cell)).unwrap_or(u16::MAX);
        blocks.push(Block {
            column,
            cells,
            experts,
        });
        column = column.saturating_add(cells).saturating_add(1);
    }
    (per_cell, blocks)
}

/// Whether the expert sets of this model contain LoRA adapters. If it also has experts, only those
/// have cells of their own, and the adapters are shown with the small tensors.
pub(crate) fn has_adapters(model: &Model) -> bool {
    let sets = model.expert_sets();
    !sets.is_empty() && sets.iter().all(|set| set.is_adapters)
}

/// Returns what the slices of this model's stacked tensors are called on the screen.
pub(crate) fn slices_name(model: &Model) -> &'static str {
    match has_adapters(model) {
        true => "adapter slots",
        false => "experts",
    }
}

/// Returns the expert sets of a layer that have cells of their own.
fn shown_sets<'a>(
    model: &'a Model,
    layer: &'a Layer,
) -> impl Iterator<Item = (SetId, &'a ExpertSet)> + 'a {
    let has_adapters = has_adapters(model);
    layer
        .expert_sets
        .iter()
        .filter_map(|id| Some((*id, model.expert_set(*id)?)))
        .filter(move |(_, set)| set.is_adapters == has_adapters && set.experts <= MAX_EXPERTS)
        .take(MAX_SETS)
}

/// Returns the tensors of a layer, each with the part of the line it belongs to.
fn kinds_of<'a>(
    model: &'a Model,
    layer: &'a Layer,
) -> impl Iterator<Item = (CellKind, TensorId)> + 'a {
    let sets: Vec<SetId> = shown_sets(model, layer).map(|(id, _)| id).collect();
    let has_experts = !sets.is_empty() && !has_adapters(model);
    layer.tensors.iter().filter_map(move |id| {
        let tensor = model.tensor(*id)?;
        let part = match tensor.kind {
            _ if tensor.expert_set.is_some_and(|set| sets.contains(&set)) => CellKind::Experts,
            TensorKind::Attention(_) => CellKind::Attention,
            TensorKind::SharedExperts => CellKind::SharedExperts,
            // Only without experts, because both use the same columns.
            TensorKind::FeedForward if !has_experts => CellKind::FeedForward,
            _ => CellKind::Small,
        };
        Some((part, *id))
    })
}

/// Returns the attention matrices of a layer in file order.
fn attention_matrices(model: &Model, layer: &Layer) -> Vec<(AttentionPart, TensorId)> {
    let kind = |id: &TensorId| model.tensor(*id).map(|tensor| tensor.kind);
    let matrices = layer.tensors.iter().filter_map(|id| match kind(id)? {
        TensorKind::Attention(part) => Some((part, *id)),
        _ => None,
    });
    matrices.collect()
}

/// Returns the number of entries that can be selected on the map: one for each layer, and one for
/// the tensors outside the layers if there are any.
pub(crate) fn line_count(model: &Model) -> usize {
    let layers = model.layers().len();
    layers + usize::from(!tensors_at(model, layers).is_empty())
}

pub(crate) fn tensors_at(model: &Model, index: usize) -> Vec<TensorId> {
    let non_layer_tensors = || model.tensors().filter(|(_, tensor)| tensor.layer.is_none());
    match model.layers().get(index) {
        Some(layer) => layer.tensors.clone(),
        None => non_layer_tensors().map(|(id, _)| id).collect(),
    }
}

fn layer_line(model: &Model, columns: &Columns, layer: &Layer, index: usize) -> Line {
    Line {
        row: 0,
        kind: LineKind::Layer(layer.number),
        index,
        cells: layer_cells(model, columns, layer),
        table: None,
    }
}

fn layer_cells(model: &Model, columns: &Columns, layer: &Layer) -> Vec<Cell> {
    let mut cells = Cells::default();
    let mut feed_forward = 0..MAX_MATRICES;
    for (part, id) in kinds_of(model, layer) {
        let column = match part {
            CellKind::Small => columns.small,
            CellKind::SharedExperts => columns.shared.unwrap_or(columns.small),
            CellKind::FeedForward => {
                columns.experts + feed_forward.next().unwrap_or(MAX_MATRICES - 1)
            }
            // Attention matrices and experts are added below.
            _ => continue,
        };
        cells.add(part, column, Piece::Tensor(id));
    }
    for (index, (part, id)) in attention_matrices(model, layer).into_iter().enumerate() {
        let named = QKVO.iter().position(|other| *other == part);
        let position = to_column(named.filter(|_| columns.only_qkvo).unwrap_or(index));
        let last = columns.attention_cells.saturating_sub(1);
        let column = columns.attention + position.min(last);
        cells.add(CellKind::Attention, column, Piece::Tensor(id));
    }
    for ((set, info), block) in shown_sets(model, layer).zip(&columns.blocks) {
        for expert in 0..info.experts {
            let offset = u16::try_from(expert / columns.experts_per_cell).unwrap_or(u16::MAX);
            let column = block.column.saturating_add(offset);
            cells.add(CellKind::Experts, column, Piece::Expert { set, expert });
        }
    }
    cells.0
}

/// Returns the lines for the tensors outside the layers. Each embedding table after the first one
/// has a line of its own, and everything else is in the first line.
fn non_layer_lines(model: &Model, columns: &Columns, width: u16) -> Vec<Line> {
    let non_layer_tensors = || model.tensors().filter(|(_, tensor)| tensor.layer.is_none());
    let mut tables: Vec<(TensorId, u64, u64)> = non_layer_tensors()
        .filter_map(|(id, tensor)| match tensor.read_pattern {
            ReadPattern::ByRow { rows } | ReadPattern::ByRowAndWhole { rows } => {
                Some((id, rows, tensor.range.len_bytes()))
            }
            ReadPattern::Whole | ReadPattern::ByExpert { .. } => None,
        })
        .collect();
    let hundredth = model.size_bytes() / 100;
    let largest = tables.iter().map(|(_, _, bytes)| *bytes).max();
    tables.retain(|(_, _, bytes)| *bytes >= hundredth || Some(*bytes) == largest);
    tables.truncate(MAX_TABLES);

    let mut cells = Cells::default();
    for (id, tensor) in non_layer_tensors() {
        if tables.iter().any(|(table, _, _)| *table == id) {
            continue;
        }
        match tensor.kind {
            TensorKind::Output => cells.add(CellKind::Output, columns.output, Piece::Tensor(id)),
            _ => cells.add(CellKind::Small, columns.small, Piece::Tensor(id)),
        }
    }
    let line = |kind, cells, table| Line {
        row: 0,
        kind,
        index: model.layers().len(),
        cells,
        table,
    };
    let mut lines = Vec::new();
    let mut tables = tables.into_iter();
    let first = tables.next();
    if let Some((table, rows, _)) = first {
        cells.0.extend(row_cells(table, rows, columns, width));
    }
    if !cells.0.is_empty() {
        lines.push(line(
            LineKind::NonLayer,
            cells.0,
            first.map(|(table, _, _)| table),
        ));
    }
    lines.extend(tables.map(|(table, rows, _)| {
        let cells = row_cells(table, rows, columns, width);
        line(LineKind::Table, cells, Some(table))
    }));
    lines
}

/// Returns the cells for the rows of an embedding table. The numbers of rows per cell differ by at
/// most one.
fn row_cells(tensor: TensorId, rows: u64, columns: &Columns, width: u16) -> Vec<Cell> {
    let room = width.saturating_sub(columns.rows).clamp(1, MAX_ROW_CELLS);
    let cells = rows.min(u64::from(room)).max(1);
    let first = |cell: u64| split_point(rows, cells, cell);
    (0..cells)
        .zip(columns.rows..)
        .map(|(cell, column)| Cell {
            column,
            kind: CellKind::Rows,
            pieces: vec![Piece::Rows {
                tensor,
                first: first(cell),
                count: first(cell + 1) - first(cell),
            }],
        })
        .collect()
}

/// Splits `total` into `parts` parts whose sizes differ by at most one, and returns the start of
/// part number `part`. This is `whole * part / parts`, but it doesn't overflow if a malformed file
/// contains a huge number.
pub(crate) fn split_point(total: u64, parts: u64, part: u64) -> u64 {
    total / parts * part + total % parts * part / parts
}

/// Collects the cells of a line, in the order of their first piece.
#[derive(Default)]
struct Cells(Vec<Cell>);

impl Cells {
    fn add(&mut self, part: CellKind, column: u16, piece: Piece) {
        // Consecutive pieces usually belong to the same cell, so search from the end.
        match self.0.iter_mut().rev().find(|cell| cell.column == column) {
            Some(cell) => cell.pieces.push(piece),
            None => self.0.push(Cell {
                column,
                kind: part,
                pieces: vec![piece],
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use tt_fixtures::{GeneratedModel, GeneratedTensor, MapPosition, Row};
    use tt_model::ByteRange;

    use super::*;
    use crate::generated::{model, models};

    /// From the smallest supported window to one with room for all experts of every model.
    const WIDTHS: [u16; 4] = [80, 81, 120, 300];

    fn full_layout(model: &Model, width: u16) -> Layout {
        Layout::new(model, width, u16::MAX, 0, false)
    }

    /// Returns the tensors that contain the bytes of a cell, according to the generator.
    fn tensors_in<'a>(
        generated: &'a GeneratedModel,
        model: &Model,
        cell: &Cell,
    ) -> Vec<&'a GeneratedTensor> {
        let ranges = cell.pieces.iter().flat_map(|piece| model.ranges(*piece));
        let ranges = ranges.filter(|bytes| !bytes.is_empty());
        ranges
            .map(|bytes| {
                let holds = |tensor: &&GeneratedTensor| {
                    tensor.file == bytes.file.0
                        && tensor.offset_bytes <= bytes.start
                        && bytes.end <= tensor.offset_bytes + tensor.size_bytes
                };
                let expected = generated.tensors.iter().find(holds);
                expected
                    .unwrap_or_else(|| panic!("{}: no tensor contains {bytes:?}", generated.label))
            })
            .collect()
    }

    fn expected_kind(position: MapPosition) -> CellKind {
        match position {
            MapPosition::Small => CellKind::Small,
            MapPosition::Attention(_) => CellKind::Attention,
            MapPosition::Shared => CellKind::SharedExperts,
            MapPosition::FeedForward(_) => CellKind::FeedForward,
            MapPosition::Experts | MapPosition::Adapters => CellKind::Experts,
            MapPosition::Table => CellKind::Rows,
            MapPosition::Output => CellKind::Output,
        }
    }

    #[test]
    fn every_byte_is_in_exactly_one_cell() {
        for (generated, model) in models() {
            for width in WIDTHS {
                let mut covered: Vec<ByteRange> = Vec::new();
                for line in &full_layout(model, width).lines {
                    let pieces = line.cells.iter().flat_map(|cell| &cell.pieces);
                    covered.extend(pieces.flat_map(|piece| model.ranges(*piece)));
                }
                covered.retain(|bytes| !bytes.is_empty());
                covered.sort_by_key(|bytes| (bytes.file, bytes.start));
                for two in covered.windows(2) {
                    let are_disjoint = two[0].file != two[1].file || two[0].end <= two[1].start;
                    assert!(are_disjoint, "{}: {two:?} at {width}", generated.label);
                }
                let covered: u64 = covered.iter().map(ByteRange::len_bytes).sum();
                let written: u64 = generated
                    .tensors
                    .iter()
                    .map(|tensor| tensor.size_bytes)
                    .sum();
                assert_eq!(covered, written, "{} at {width}", generated.label);
            }
        }
    }

    #[test]
    fn tensors_are_in_the_expected_line_and_part() {
        for (generated, model) in models() {
            for line in &full_layout(model, 80).lines {
                for cell in &line.cells {
                    for tensor in tensors_in(generated, model, cell) {
                        let context = format!("{}: {}", generated.label, tensor.name);
                        let right_row = match tensor.row {
                            Row::Layer(number) => line.kind == LineKind::Layer(number),
                            Row::NonLayer => {
                                matches!(line.kind, LineKind::NonLayer | LineKind::Table)
                            }
                        };
                        assert!(right_row, "{context} is in {:?}", line.kind);
                        assert_eq!(cell.kind, expected_kind(tensor.position), "{context}");
                    }
                }
            }
        }
    }

    #[test]
    fn attention_and_feed_forward_matrices_are_in_the_expected_order() {
        for (generated, model) in models() {
            for line in &full_layout(model, 80).lines {
                let mut cells: Vec<&Cell> = line.cells.iter().collect();
                cells.sort_by_key(|cell| cell.column);
                let (mut attention, mut feed_forward) = (Vec::new(), Vec::new());
                for tensor in cells
                    .iter()
                    .flat_map(|cell| tensors_in(generated, model, cell))
                {
                    match tensor.position {
                        MapPosition::Attention(number) => attention.push(number),
                        MapPosition::FeedForward(number) => feed_forward.push(number),
                        _ => {}
                    }
                }
                for numbers in [attention, feed_forward] {
                    assert!(
                        numbers
                            .iter()
                            .copied()
                            .eq(0..to_column(numbers.len()).into()),
                        "{}: {numbers:?}",
                        generated.label
                    );
                }
            }
        }
    }

    /// The second layer has no value matrix. Its output matrix is still below the `o`.
    #[test]
    fn missing_attention_matrix_leaves_its_column_empty() {
        let layout = full_layout(model("two-expert-sets"), 80);
        assert!(layout.columns.only_qkvo);
        let columns = |line: &Line| -> Vec<u16> {
            let cells = line
                .cells
                .iter()
                .filter(|cell| cell.kind == CellKind::Attention);
            let mut columns: Vec<u16> = cells
                .map(|cell| cell.column - layout.columns.attention)
                .collect();
            columns.sort_unstable();
            columns
        };
        assert_eq!(columns(&layout.lines[0]), [0, 1, 2, 3]);
        assert_eq!(columns(&layout.lines[1]), [0, 1, 3]);
    }

    /// A layer has both, and there is enough room for the text about it. Experts, in contrast, use
    /// the columns of the feed-forward matrices and the text.
    #[test]
    fn adapter_slots_are_to_the_right_of_the_feed_forward_matrices() {
        let columns = full_layout(model("stacked-adapters"), 80).columns;
        let block = columns.blocks[0];
        assert_eq!((columns.feed_forward_cells, block.cells), (3, 3));
        assert_eq!(block.column, columns.experts + 4);
        assert_eq!(columns.text, Some(block.column + 7));
        let columns = full_layout(model("experts"), 80).columns;
        assert_eq!(columns.blocks[0].column, columns.experts);
        assert_eq!(columns.text, None);
    }

    #[test]
    fn cells_are_inside_the_window_and_do_not_overlap() {
        for (generated, model) in models() {
            for width in WIDTHS {
                for line in &full_layout(model, width).lines {
                    let columns: Vec<u16> = line.cells.iter().map(|cell| cell.column).collect();
                    let mut unique = columns.clone();
                    unique.sort_unstable();
                    unique.dedup();
                    assert_eq!(
                        unique.len(),
                        columns.len(),
                        "{} at {width}",
                        generated.label
                    );
                    assert!(
                        unique.iter().all(|column| *column < width),
                        "{} at {width}",
                        generated.label
                    );
                }
            }
        }
    }

    #[test]
    fn experts_share_cells_only_if_the_window_is_too_narrow() {
        let many = model("many-experts");
        assert_eq!(full_layout(many, 80).columns.experts_per_cell, 2);
        assert_eq!(full_layout(many, 300).columns.experts_per_cell, 1);
        let blocks = full_layout(many, 300).columns.blocks;
        assert_eq!(blocks[0].cells, 130);
        // The exact width that the experts need, and one column less.
        let enough = blocks[0].column + 130;
        assert_eq!(full_layout(many, enough).columns.experts_per_cell, 1);
        assert_eq!(full_layout(many, enough - 1).columns.experts_per_cell, 2);
    }

    #[test]
    fn experts_in_a_cell_are_consecutive() {
        let many = model("many-experts");
        for line in &full_layout(many, 80).lines {
            let experts: Vec<Vec<u32>> = line
                .cells
                .iter()
                .filter(|cell| cell.kind == CellKind::Experts)
                .map(|cell| {
                    let number = |piece: &Piece| match piece {
                        Piece::Expert { expert, .. } => *expert,
                        other => panic!("{other:?}"),
                    };
                    cell.pieces.iter().map(number).collect()
                })
                .collect();
            if let Some(first) = experts.first() {
                assert_eq!(first, &[0, 1]);
                assert_eq!(experts.concat(), (0..130).collect::<Vec<u32>>());
            }
        }
    }

    #[test]
    fn map_scrolls_if_not_all_layers_fit() {
        let high = model("many-layers");
        let layers = |rows, top, half_rows| {
            let layout = Layout::new(high, 80, rows, top, half_rows);
            let rows_used = layout.lines.iter().map(|line| line.row).max().unwrap() + 1;
            assert!(rows_used <= rows, "{rows_used} rows of {rows}");
            // The tensors outside the layers are always visible.
            assert_eq!(layout.lines.last().unwrap().kind, LineKind::NonLayer);
            layout.visible
        };
        assert_eq!(layers(21, 0, false), 0..20);
        assert_eq!(layers(21, 7, false), 7..27);
        assert_eq!(layers(21, 1000, false), 20..40);
        assert_eq!(layers(21, 0, true), 0..40);
        assert_eq!(layers(11, 3, true), 3..23);
        assert_eq!(layers(1, 5, false), 5..5);
        assert_eq!(layers(100, 5, false), 0..40);
        assert_eq!(Layout::rows_needed(high, 80, false), 41);
        assert_eq!(Layout::rows_needed(high, 80, true), 21);
    }

    /// The height only changes if the text doesn't fit into the rows that are free anyway.
    #[test]
    fn map_leaves_rows_for_the_text_below_it() {
        let high = model("many-layers");
        assert_eq!(Layout::rows(high, 80, 20, 0, false), 17);
        assert_eq!(Layout::rows(high, 80, 20, 2, false), 17);
        assert_eq!(Layout::rows(high, 80, 20, 5, false), 15);
        assert_eq!(Layout::rows(high, 80, 42, 0, false), 41);
        assert_eq!(Layout::rows(high, 80, 42, 1, false), 41);
        assert_eq!(Layout::rows(high, 80, 42, 2, false), 39);
        assert_eq!(Layout::rows(high, 80, 2, 0, false), 0);
    }

    #[test]
    fn each_layer_has_its_own_row() {
        for (generated, model) in models() {
            let layout = full_layout(model, 80);
            let mut rows: BTreeMap<u16, usize> = BTreeMap::new();
            for line in &layout.lines {
                *rows.entry(line.row).or_default() += 1;
            }
            assert!(
                rows.values().all(|lines| *lines == 1),
                "{}",
                generated.label
            );
            let layers = layout
                .lines
                .iter()
                .filter(|line| matches!(line.kind, LineKind::Layer(_)));
            assert_eq!(layers.count(), model.layers().len(), "{}", generated.label);
        }
    }
}
