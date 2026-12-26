//! Which part of the model every character of the map stands for, and where it stands.
//!
//! A layer has one line: a cell for everything small, one for each matrix of the attention, one for
//! the shared experts, then the experts. Below the layers stands what belongs to none. Every byte
//! of every tensor belongs to exactly one cell. Nothing here looks at the name of a tensor: its
//! kind, the way it is read, its layer and its set of experts decide.

use std::ops::Range;

use tt_model::{AttentionPart, ExpertSet, Kind, Layer, Model, Piece, Reading, SetNo, TensorNo};

use crate::map::TABLE_NAME;
use crate::paper::in_window;

/// The map of a model in a window: its columns, and the lines that can be seen.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct Layout {
    pub columns: Columns,
    /// In the order in which they stand below each other.
    pub lines: Vec<Line>,
    /// The layers that can be seen, by their place in the model.
    pub seen: Range<usize>,
    /// How many layers there are.
    pub layers: usize,
}

/// One layer, or what belongs to none.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct Line {
    /// Counted from the top of the map. Two layers share a row when the cells have half the height,
    /// and the first of them is the upper one.
    pub row: u16,
    pub about: About,
    /// Its place among the layers. What belongs to none stands behind the last one.
    pub place: usize,
    pub cells: Vec<Cell>,
    /// The table whose rows stand at the end of the line. Its name stands before them.
    pub table: Option<TensorNo>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum About {
    /// The layer with this number.
    Layer(u32),
    /// What belongs to no layer: the output matrix, everything small, and a table.
    End,
    /// One more table.
    Table,
}

/// One character of the map.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct Cell {
    pub column: u16,
    pub part: Part,
    pub pieces: Vec<Piece>,
}

/// What a cell holds.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Part {
    /// Norms, the router, and everything without a place of its own.
    Small,
    Attention,
    SharedExperts,
    FeedForward,
    Experts,
    Output,
    /// Some rows of a table.
    Rows,
}

/// Where the columns of a map begin. They are the same for all layers.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct Columns {
    /// Behind the last digit of the number of a layer.
    pub number_end: u16,
    pub small: u16,
    /// Of the first matrix, and how many there are at most.
    pub attention: u16,
    pub attention_cells: u16,
    /// No layer has other matrices than query, key, value and output. Each has a column of its own.
    /// Otherwise they stand in the order of the file.
    pub four: bool,
    pub shared: Option<u16>,
    /// Of the first expert, and of the feed-forward matrices in a layer without experts.
    pub experts: u16,
    /// Of the layer that has the most of these matrices.
    pub feed_forward_cells: u16,
    /// How many experts share a cell.
    pub experts_per_cell: u32,
    /// One for each set of experts that a layer can have.
    pub blocks: Vec<Block>,
    /// Of the output matrix.
    pub output: u16,
    /// Of the name of a table, and of its rows.
    pub table: u16,
    pub rows: u16,
    /// Of the words about a layer, when there are no experts in the model.
    pub words: u16,
    /// Behind the last cell of the map.
    pub end: u16,
}

/// The cells of one set of experts.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Block {
    pub column: u16,
    pub cells: u16,
    /// In the layer that has the most of them.
    pub experts: u32,
}

/// The parts of an ordinary attention, in the order of their columns.
const FOUR: [AttentionPart; 4] = [
    AttentionPart::Query,
    AttentionPart::Key,
    AttentionPart::Value,
    AttentionPart::Output,
];
/// A layer with more matrices than this has the others in the last cell. A decoder that looks at an
/// input beside its own text has the most: twelve, with those of the encoder.
const MATRICES_MOST: u16 = 12;
/// A layer with more sets of experts than this has the others among the small tensors.
const SETS_MOST: usize = 4;
/// A larger set is drawn as one piece. No engine loads such a model, and its picture could take all
/// memory.
// ENGINE(llama.cpp b13710): src/llama-hparams.h LLAMA_MAX_EXPERTS
const EXPERTS_MOST: u32 = 4096;
/// A table has at most so many cells, so that they end where 64 experts do.
const ROWS_MOST: u16 = 48;
/// So many tables have a line of their own, and only those that hold a hundredth of the model or
/// more. The largest one always has it.
const TABLES_MOST: usize = 3;

/// Between a map and the keys there always is a row for the most important words.
const WORDS_LEAST: u16 = 1;
/// A map that shows only a part of the layers leaves more rows to the words. It is always the same
/// number, so that the map does not jump when a sentence comes.
const WORDS_BELOW_A_PART: u16 = 3;

impl Layout {
    /// `rows` is the height of the map without its heading. `top` is the place of the first layer
    /// that is wanted. With `halves` two layers share a row.
    pub(crate) fn new(model: &Model, width: u16, rows: u16, top: usize, halves: bool) -> Layout {
        let columns = Columns::new(model, width);
        let end = end_lines(model, &columns, width);
        let layers = model.layers();
        let per_row = if halves { 2 } else { 1 };
        let room = usize::from(rows)
            .saturating_sub(end.len())
            .saturating_mul(per_row);
        let first = top.min(layers.len().saturating_sub(room));
        let seen = first..layers.len().min(first.saturating_add(room));
        let mut lines: Vec<Line> = layers[seen.clone()]
            .iter()
            .zip(first..)
            .map(|(layer, place)| Line {
                row: u16::try_from((place - first) / per_row).unwrap_or(u16::MAX),
                ..layer_line(model, &columns, layer, place)
            })
            .collect();
        let below = lines.last().map_or(0, |line| line.row.saturating_add(1));
        lines.extend((below..).zip(end).map(|(row, line)| Line { row, ..line }));
        Layout {
            columns,
            lines,
            seen,
            layers: layers.len(),
        }
    }

    /// The line of the layer at this place and no other, in the columns that it has on the map.
    pub(crate) fn of_layer(model: &Model, width: u16, place: usize) -> Layout {
        let columns = Columns::new(model, width);
        let layers = model.layers();
        let layer = layers.get(place);
        let lines = layer.map(|layer| layer_line(model, &columns, layer, place));
        Layout {
            columns,
            lines: lines.into_iter().collect(),
            seen: place..place + usize::from(layer.is_some()),
            layers: layers.len(),
        }
    }

    /// How many rows a map needs to show all layers.
    pub(crate) fn rows_needed(model: &Model, width: u16, halves: bool) -> usize {
        let layers = model.layers().len();
        let end = end_lines(model, &Columns::new(model, width), width).len();
        end + if halves { layers.div_ceil(2) } else { layers }
    }

    /// How many of these rows the map gets when it stands between its heading and the keys, and the
    /// words that explain it follow it. At least `words` rows are left to them.
    pub(crate) fn rows(model: &Model, width: u16, room: u16, words: u16, halves: bool) -> u16 {
        let rows = room.saturating_sub(words.max(WORDS_LEAST));
        if Layout::rows_needed(model, width, halves) > usize::from(rows) {
            rows.min(room.saturating_sub(WORDS_BELOW_A_PART))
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
        let number_end = 1 + in_window(digits.max(3));
        let small = number_end + 1;
        let output = small + 2;
        let attention = small + 2;

        let (mut attention_most, mut four) = (0, true);
        let (mut feed_forward_most, mut any_shared) = (0, false);
        let mut experts_most: Vec<u32> = Vec::new();
        for layer in layers {
            let matrices = attention_of(model, layer);
            attention_most = matrices.len().max(attention_most);
            four &= FOUR.iter().all(|four| {
                let same = matrices.iter().filter(|(part, _)| part == four);
                same.count() <= 1
            }) && matrices.iter().all(|(part, _)| FOUR.contains(part));
            let parts = || parts_of(model, layer);
            any_shared |= parts().any(|(part, _)| part == Part::SharedExperts);
            let count = parts()
                .filter(|(part, _)| *part == Part::FeedForward)
                .count();
            feed_forward_most = count.max(feed_forward_most);
            for (place, (_, set)) in sets_of(model, layer).enumerate() {
                match experts_most.get_mut(place) {
                    Some(most) => *most = set.experts.max(*most),
                    None => experts_most.push(set.experts),
                }
            }
        }

        let attention_cells = match in_window(attention_most) {
            0 => 0,
            _ if four => 4,
            several => several.min(MATRICES_MOST),
        };
        // The heading of the attention has four letters, so no group is narrower than that.
        let after_attention = match attention_cells {
            0 => attention,
            cells => attention + cells.max(4) + 1,
        };
        let shared = any_shared.then_some(after_attention);
        let experts = after_attention + if any_shared { 2 } else { 0 };
        let (experts_per_cell, blocks) = share_out(&experts_most, experts, width);
        let table = experts.max(output + 2);
        let feed_forward_cells = in_window(feed_forward_most).min(MATRICES_MOST);
        let rows = table + TABLE_NAME;
        let behind_experts = blocks.last().map_or(experts + feed_forward_cells, |block| {
            block.column.saturating_add(block.cells)
        });
        Columns {
            number_end,
            small,
            attention,
            attention_cells,
            four,
            shared,
            experts,
            feed_forward_cells,
            experts_per_cell,
            blocks,
            output,
            table,
            rows,
            words: experts + feed_forward_cells.max(3) + 4,
            end: behind_experts.max(rows + ROWS_MOST),
        }
    }
}

impl Columns {
    /// How many columns the words around the map take. In a wide window they do not stand far away
    /// from a small map.
    pub(crate) fn width_of_words(&self, window: u16) -> u16 {
        self.end.saturating_add(1).max(80).min(window)
    }

    /// Says so when a cell stands for several experts.
    pub(crate) fn several_in_a_cell(&self) -> Option<String> {
        (self.experts_per_cell > 1 && !self.blocks.is_empty())
            .then(|| format!("Every cell stands for {} experts.", self.experts_per_cell))
    }
}

/// How many experts share a cell, and the cells of every set. The sets stand side by side with a
/// gap between them. As few experts as possible share a cell.
fn share_out(largest: &[u32], column: u16, width: u16) -> (u32, Vec<Block>) {
    let room = u32::from(width.saturating_sub(column));
    let gaps = u32::try_from(largest.len())
        .unwrap_or(u32::MAX)
        .saturating_sub(1);
    let fits = |per_cell: &u32| {
        let cells = largest.iter().map(|experts| experts.div_ceil(*per_cell));
        cells.sum::<u32>() + gaps <= room
    };
    let per_cell = (1..EXPERTS_MOST).find(fits).unwrap_or(EXPERTS_MOST);
    let mut blocks = Vec::new();
    let mut column = column;
    for &experts in largest {
        // Not more than there is room for, so this always fits.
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

/// The sets of experts that have cells of their own.
fn sets_of<'a>(
    model: &'a Model,
    layer: &'a Layer,
) -> impl Iterator<Item = (SetNo, &'a ExpertSet)> + 'a {
    layer
        .expert_sets
        .iter()
        .filter_map(|no| Some((*no, model.expert_set(*no)?)))
        .filter(|(_, set)| set.experts <= EXPERTS_MOST)
        .take(SETS_MOST)
}

/// Where the tensors of a layer belong.
fn parts_of<'a>(model: &'a Model, layer: &'a Layer) -> impl Iterator<Item = (Part, TensorNo)> + 'a {
    let sets: Vec<SetNo> = sets_of(model, layer).map(|(no, _)| no).collect();
    layer.tensors.iter().filter_map(move |no| {
        let tensor = model.tensor(*no)?;
        let part = match tensor.kind {
            _ if tensor.expert_set.is_some_and(|set| sets.contains(&set)) => Part::Experts,
            Kind::Attention(_) => Part::Attention,
            Kind::SharedExperts => Part::SharedExperts,
            // In a layer with experts their place is taken.
            Kind::FeedForward if sets.is_empty() => Part::FeedForward,
            _ => Part::Small,
        };
        Some((part, *no))
    })
}

/// The matrices of the attention, in the order of the file.
fn attention_of(model: &Model, layer: &Layer) -> Vec<(AttentionPart, TensorNo)> {
    let kind = |no: &TensorNo| model.tensor(*no).map(|tensor| tensor.kind);
    let matrices = layer.tensors.iter().filter_map(|no| match kind(no)? {
        Kind::Attention(part) => Some((part, *no)),
        _ => None,
    });
    matrices.collect()
}

/// How many places the map of a model has: one for each layer, and behind the last one another for
/// what belongs to none.
pub(crate) fn places(model: &Model) -> usize {
    let layers = model.layers().len();
    layers + usize::from(!tensors_at(model, layers).is_empty())
}

pub(crate) fn tensors_at(model: &Model, place: usize) -> Vec<TensorNo> {
    let outside = || model.tensors().filter(|(_, tensor)| tensor.layer.is_none());
    match model.layers().get(place) {
        Some(layer) => layer.tensors.clone(),
        None => outside().map(|(no, _)| no).collect(),
    }
}

fn layer_line(model: &Model, columns: &Columns, layer: &Layer, place: usize) -> Line {
    Line {
        row: 0,
        about: About::Layer(layer.number),
        place,
        cells: layer_cells(model, columns, layer),
        table: None,
    }
}

fn layer_cells(model: &Model, columns: &Columns, layer: &Layer) -> Vec<Cell> {
    let mut cells = Cells::default();
    let mut feed_forward = 0..MATRICES_MOST;
    for (part, no) in parts_of(model, layer) {
        let column = match part {
            Part::Small => columns.small,
            Part::SharedExperts => columns.shared.unwrap_or(columns.small),
            Part::FeedForward => columns.experts + feed_forward.next().unwrap_or(MATRICES_MOST - 1),
            // The attention and the experts have an order of their own.
            _ => continue,
        };
        cells.add(part, column, Piece::Tensor(no));
    }
    for (place, (part, no)) in attention_of(model, layer).into_iter().enumerate() {
        let named = FOUR.iter().position(|other| *other == part);
        let place = in_window(named.filter(|_| columns.four).unwrap_or(place));
        let last = columns.attention_cells.saturating_sub(1);
        let column = columns.attention + place.min(last);
        cells.add(Part::Attention, column, Piece::Tensor(no));
    }
    for ((set, about), block) in sets_of(model, layer).zip(&columns.blocks) {
        for expert in 0..about.experts {
            let place = u16::try_from(expert / columns.experts_per_cell).unwrap_or(u16::MAX);
            let column = block.column.saturating_add(place);
            cells.add(Part::Experts, column, Piece::Expert { set, expert });
        }
    }
    cells.0
}

/// What belongs to no layer: one line, and one more for every further table.
fn end_lines(model: &Model, columns: &Columns, width: u16) -> Vec<Line> {
    let outside = || model.tensors().filter(|(_, tensor)| tensor.layer.is_none());
    let mut tables: Vec<(TensorNo, u64, u64)> = outside()
        .filter_map(|(no, tensor)| match tensor.reading {
            Reading::ByRow { rows } | Reading::ByRowAndWhole { rows } => {
                Some((no, rows, tensor.range.len_bytes()))
            }
            Reading::Whole | Reading::ByExpert { .. } => None,
        })
        .collect();
    let hundredth = model.size_bytes() / 100;
    let largest = tables.iter().map(|(_, _, bytes)| *bytes).max();
    tables.retain(|(_, _, bytes)| *bytes >= hundredth || Some(*bytes) == largest);
    tables.truncate(TABLES_MOST);

    let mut cells = Cells::default();
    for (no, tensor) in outside() {
        if tables.iter().any(|(table, _, _)| *table == no) {
            continue;
        }
        match tensor.kind {
            Kind::Output => cells.add(Part::Output, columns.output, Piece::Tensor(no)),
            _ => cells.add(Part::Small, columns.small, Piece::Tensor(no)),
        }
    }
    let line = |about, cells, table| Line {
        row: 0,
        about,
        place: model.layers().len(),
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
        lines.push(line(About::End, cells.0, first.map(|(table, _, _)| table)));
    }
    lines.extend(tables.map(|(table, rows, _)| {
        let cells = row_cells(table, rows, columns, width);
        line(About::Table, cells, Some(table))
    }));
    lines
}

/// The cells of a table. Each has the same number of rows, or one more than another.
fn row_cells(tensor: TensorNo, rows: u64, columns: &Columns, width: u16) -> Vec<Cell> {
    let room = width.saturating_sub(columns.rows).clamp(1, ROWS_MOST);
    let cells = rows.min(u64::from(room)).max(1);
    let first = |cell: u64| border(rows, cells, cell);
    (0..cells)
        .zip(columns.rows..)
        .map(|(cell, column)| Cell {
            column,
            part: Part::Rows,
            pieces: vec![Piece::Rows {
                tensor,
                first: first(cell),
                count: first(cell + 1) - first(cell),
            }],
        })
        .collect()
}

/// Where a part of a whole begins that is shared out to so many parts, each as large as another or
/// larger by one. The same as `whole * part / parts`, but a hostile number does not overflow.
pub(crate) fn border(whole: u64, parts: u64, part: u64) -> u64 {
    whole / parts * part + whole % parts * part / parts
}

/// Cells in the making, in the order of their first piece.
#[derive(Default)]
struct Cells(Vec<Cell>);

impl Cells {
    fn add(&mut self, part: Part, column: u16, piece: Piece) {
        // The pieces of one cell usually follow each other, so the search begins at the end.
        match self.0.iter_mut().rev().find(|cell| cell.column == column) {
            Some(cell) => cell.pieces.push(piece),
            None => self.0.push(Cell {
                column,
                part,
                pieces: vec![piece],
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use tt_fixtures::{Made, MadeTensor, Place, Row};
    use tt_model::ByteRange;

    use super::*;
    use crate::generated::{model, models};

    /// The widths at which something changes: the smallest window, and one that is wide enough for
    /// every expert of every model.
    const WIDTHS: [u16; 4] = [80, 81, 120, 300];

    fn whole(model: &Model, width: u16) -> Layout {
        Layout::new(model, width, u16::MAX, 0, false)
    }

    /// The tensors that hold the bytes of a cell, as the generator wrote them.
    fn owners<'a>(made: &'a Made, model: &Model, cell: &Cell) -> Vec<&'a MadeTensor> {
        let ranges = cell.pieces.iter().flat_map(|piece| model.ranges(*piece));
        let ranges = ranges.filter(|bytes| !bytes.is_empty());
        ranges
            .map(|bytes| {
                let holds = |tensor: &&MadeTensor| {
                    tensor.file == bytes.file.0
                        && tensor.offset_bytes <= bytes.start
                        && bytes.end <= tensor.offset_bytes + tensor.size_bytes
                };
                let owner = made.tensors.iter().find(holds);
                owner.unwrap_or_else(|| panic!("{}: nobody wrote {bytes:?}", made.label))
            })
            .collect()
    }

    fn expected(place: Place) -> Part {
        match place {
            Place::Small => Part::Small,
            Place::Attention(_) => Part::Attention,
            Place::Shared => Part::SharedExperts,
            Place::FeedForward(_) => Part::FeedForward,
            Place::Experts => Part::Experts,
            Place::Table => Part::Rows,
            Place::Output => Part::Output,
        }
    }

    #[test]
    fn every_byte_of_a_model_belongs_to_exactly_one_cell() {
        for (made, model) in models() {
            for width in WIDTHS {
                let mut covered: Vec<ByteRange> = Vec::new();
                for line in &whole(model, width).lines {
                    let pieces = line.cells.iter().flat_map(|cell| &cell.pieces);
                    covered.extend(pieces.flat_map(|piece| model.ranges(*piece)));
                }
                covered.retain(|bytes| !bytes.is_empty());
                covered.sort_by_key(|bytes| (bytes.file, bytes.start));
                for two in covered.windows(2) {
                    let apart = two[0].file != two[1].file || two[0].end <= two[1].start;
                    assert!(apart, "{}: {two:?} at {width}", made.label);
                }
                let covered: u64 = covered.iter().map(ByteRange::len_bytes).sum();
                let written: u64 = made.tensors.iter().map(|tensor| tensor.size_bytes).sum();
                assert_eq!(covered, written, "{} at {width}", made.label);
            }
        }
    }

    #[test]
    fn the_bytes_behind_a_cell_are_those_that_the_generator_wrote_for_its_row_and_place() {
        for (made, model) in models() {
            for line in &whole(model, 80).lines {
                for cell in &line.cells {
                    for tensor in owners(made, model, cell) {
                        let what = format!("{}: {}", made.label, tensor.name);
                        let right_row = match tensor.row {
                            Row::Layer(number) => line.about == About::Layer(number),
                            Row::End => matches!(line.about, About::End | About::Table),
                        };
                        assert!(right_row, "{what} stands in {:?}", line.about);
                        assert_eq!(cell.part, expected(tensor.place), "{what}");
                    }
                }
            }
        }
    }

    #[test]
    fn the_matrices_of_a_layer_stand_in_the_order_that_the_generator_gives() {
        for (made, model) in models() {
            for line in &whole(model, 80).lines {
                let mut cells: Vec<&Cell> = line.cells.iter().collect();
                cells.sort_by_key(|cell| cell.column);
                let (mut attention, mut feed_forward) = (Vec::new(), Vec::new());
                for tensor in cells.iter().flat_map(|cell| owners(made, model, cell)) {
                    match tensor.place {
                        Place::Attention(number) => attention.push(number),
                        Place::FeedForward(number) => feed_forward.push(number),
                        _ => {}
                    }
                }
                for numbers in [attention, feed_forward] {
                    assert!(
                        numbers
                            .iter()
                            .copied()
                            .eq(0..in_window(numbers.len()).into()),
                        "{}: {numbers:?}",
                        made.label
                    );
                }
            }
        }
    }

    /// The second layer has no matrix for the values, and its output stands below the letter o all
    /// the same.
    #[test]
    fn query_key_value_and_output_keep_their_columns() {
        let layout = whole(model("two-expert-sets"), 80);
        assert!(layout.columns.four);
        let columns = |line: &Line| -> Vec<u16> {
            let cells = line
                .cells
                .iter()
                .filter(|cell| cell.part == Part::Attention);
            let mut columns: Vec<u16> = cells
                .map(|cell| cell.column - layout.columns.attention)
                .collect();
            columns.sort_unstable();
            columns
        };
        assert_eq!(columns(&layout.lines[0]), [0, 1, 2, 3]);
        assert_eq!(columns(&layout.lines[1]), [0, 1, 3]);
    }

    #[test]
    fn no_cell_stands_outside_of_the_window_or_on_another_one() {
        for (made, model) in models() {
            for width in WIDTHS {
                for line in &whole(model, width).lines {
                    let columns: Vec<u16> = line.cells.iter().map(|cell| cell.column).collect();
                    let mut once = columns.clone();
                    once.sort_unstable();
                    once.dedup();
                    assert_eq!(once.len(), columns.len(), "{} at {width}", made.label);
                    assert!(
                        once.iter().all(|column| *column < width),
                        "{} at {width}",
                        made.label
                    );
                }
            }
        }
    }

    #[test]
    fn experts_share_a_cell_only_when_the_window_is_too_narrow() {
        let many = model("many-experts");
        assert_eq!(whole(many, 80).columns.experts_per_cell, 2);
        assert_eq!(whole(many, 300).columns.experts_per_cell, 1);
        let blocks = whole(many, 300).columns.blocks;
        assert_eq!(blocks[0].cells, 130);
        // One column less than the experts need.
        let enough = blocks[0].column + 130;
        assert_eq!(whole(many, enough).columns.experts_per_cell, 1);
        assert_eq!(whole(many, enough - 1).columns.experts_per_cell, 2);
    }

    /// Every cell but the last has the same number of experts, and they follow each other.
    #[test]
    fn the_experts_of_a_cell_are_neighbours() {
        let many = model("many-experts");
        for line in &whole(many, 80).lines {
            let experts: Vec<Vec<u32>> = line
                .cells
                .iter()
                .filter(|cell| cell.part == Part::Experts)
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
    fn a_map_that_is_too_high_moves_through_the_layers() {
        let high = model("many-layers");
        let layers = |rows, top, halves| {
            let layout = Layout::new(high, 80, rows, top, halves);
            let rows_used = layout.lines.iter().map(|line| line.row).max().unwrap() + 1;
            assert!(rows_used <= rows, "{rows_used} rows of {rows}");
            // What belongs to no layer stays in sight.
            assert_eq!(layout.lines.last().unwrap().about, About::End);
            layout.seen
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

    /// A map keeps its height when a sentence comes, unless that needs the last free row.
    #[test]
    fn a_map_leaves_rows_to_the_words_below_it() {
        let high = model("many-layers");
        assert_eq!(Layout::rows(high, 80, 20, 0, false), 17);
        assert_eq!(Layout::rows(high, 80, 20, 2, false), 17);
        assert_eq!(Layout::rows(high, 80, 20, 5, false), 15);
        assert_eq!(Layout::rows(high, 80, 42, 0, false), 41);
        assert_eq!(Layout::rows(high, 80, 42, 1, false), 41);
        assert_eq!(Layout::rows(high, 80, 42, 2, false), 39);
        assert_eq!(Layout::rows(high, 80, 2, 0, false), 0);
    }

    /// The names of a file can say anything, so two layers can have the same number of tensors and
    /// other places.
    #[test]
    fn a_layer_has_a_row_and_no_row_has_two() {
        for (made, model) in models() {
            let layout = whole(model, 80);
            let mut rows: BTreeMap<u16, usize> = BTreeMap::new();
            for line in &layout.lines {
                *rows.entry(line.row).or_default() += 1;
            }
            assert!(rows.values().all(|lines| *lines == 1), "{}", made.label);
            let layers = layout
                .lines
                .iter()
                .filter(|line| matches!(line.about, About::Layer(_)));
            assert_eq!(layers.count(), model.layers().len(), "{}", made.label);
        }
    }
}
