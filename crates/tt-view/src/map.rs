//! Draws a layout: the column headings, the layer numbers, and a symbol or color in each cell.

use ratatui::style::{Color, Style};
use tt_model::{Model, TensorId};

use crate::canvas::{BOLD, Canvas, DIM, PLAIN, display_width, truncate};
use crate::format::escape;
use crate::layout::{Block, Cell, Layout, Line, LineKind};

/// Number of cells from one expert number in the heading to the next.
const LABEL_INTERVAL: u16 = 8;
/// Width of an embedding table's name, including the gap after it.
pub(crate) const TABLE_NAME_WIDTH: u16 = 13;

/// Marks the selected row at the left edge, on the map and in all lists.
pub(crate) const SELECTION_MARK: &str = ">";

const SMALL: &str = "n";
/// Heading for query, key, value and output, if these are the only attention matrices.
const QKVO: &str = "qkvo";
const ATTENTION: &str = "attn";
const SHARED: &str = "s";
const FEED_FORWARD: &str = "ffn";

/// A map and its position in the picture.
pub(crate) struct Map<'a> {
    pub model: &'a Model,
    pub layout: &'a Layout,
    /// Row of the column headings. The first line of the layout is in the row below.
    pub row: u16,
    /// Index of the selected layer (see [`Line::index`]).
    pub selected: Option<usize>,
}

impl Map<'_> {
    /// Returns the row of a line in the picture.
    pub(crate) fn row_of_line(&self, line: &Line) -> u16 {
        (self.row + 1).saturating_add(line.row)
    }

    /// Returns the first row below the map.
    pub(crate) fn end(&self) -> u16 {
        let last = self.layout.lines.last();
        last.map_or(self.row + 1, |line| {
            self.row_of_line(line).saturating_add(1)
        })
    }

    /// Draws the column headings and the row labels.
    pub(crate) fn draw_frame(&self, canvas: &mut Canvas) {
        let at = &self.layout.columns;
        canvas.text(at.small, self.row, SMALL, DIM);
        if at.attention_cells > 0 {
            let letters = if at.only_qkvo { QKVO } else { ATTENTION };
            canvas.text(at.attention, self.row, letters, DIM);
        }
        if let Some(shared) = at.shared {
            canvas.text(shared, self.row, SHARED, DIM);
        }
        // The numbers of the experts can be in the same columns.
        let is_free = at
            .blocks
            .first()
            .is_none_or(|block| block.column > at.experts);
        if is_free && at.feed_forward_cells > 0 {
            canvas.text(at.experts, self.row, FEED_FORWARD, DIM);
        }
        for block in &at.blocks {
            for (column, number) in expert_labels(block, at.experts_per_cell) {
                canvas.text(column, self.row, &number, DIM);
            }
        }
        for lines in self.layout.lines.chunk_by(|one, next| one.row == next.row) {
            // If two layers share a row, it shows the number of the upper one, unless the lower one
            // is selected.
            let selected = lines.iter().find(|line| self.selected == Some(line.index));
            let Some(line) = selected.or(lines.first()) else {
                continue;
            };
            let row = self.row_of_line(line);
            let name = match line.kind {
                LineKind::Layer(number) => number.to_string(),
                LineKind::NonLayer => "end".to_owned(),
                LineKind::Table => String::new(),
            };
            let mut style = PLAIN;
            if selected.is_some() {
                style = BOLD;
                canvas.text(0, row, SELECTION_MARK, style);
            }
            canvas.text_right(at.number_end, row, &name, style);
            if let Some(table) = line.table {
                let name = truncate(&table_name(self.model, table), TABLE_NAME_WIDTH - 2);
                canvas.text(at.table, row, &name, DIM);
            }
        }
    }

    /// Draws a symbol in each cell. `symbol` is called with the index of the line and the index of
    /// the cell in that line. If it returns `None`, the cell is left empty for text.
    pub(crate) fn draw_symbols(
        &self,
        canvas: &mut Canvas,
        sign: impl Fn(usize, usize) -> Option<(char, Style)>,
    ) {
        for (line_index, line) in self.layout.lines.iter().enumerate() {
            for (cell_index, cell) in line.cells.iter().enumerate() {
                if let Some((symbol, style)) = sign(line_index, cell_index) {
                    canvas.symbol(cell.column, self.row_of_line(line), symbol, style);
                }
            }
        }
    }

    /// Draws two layers per row. Half-height cells have a color, but no room for a symbol.
    pub(crate) fn draw_half_rows(
        &self,
        canvas: &mut Canvas,
        color: impl Fn(usize, usize) -> Option<Color>,
    ) {
        let mut above = None;
        for (line_index, line) in self.layout.lines.iter().enumerate() {
            let row = self.row_of_line(line);
            let lower = above == Some(line.row);
            above = Some(line.row);
            for (cell_index, Cell { column, .. }) in line.cells.iter().enumerate() {
                let Some(color) = color(line_index, cell_index) else {
                    continue;
                };
                match line.kind {
                    LineKind::Layer(_) if lower => canvas.lower_half(*column, row, color),
                    LineKind::Layer(_) => canvas.symbol(*column, row, '▀', Style::new().fg(color)),
                    LineKind::NonLayer | LineKind::Table => {
                        canvas.symbol(*column, row, '█', Style::new().fg(color));
                    }
                }
            }
        }
    }
}

/// Returns the display name of an embedding table.
pub(crate) fn table_name(model: &Model, id: TensorId) -> String {
    let Some(tensor) = model.tensor(id) else {
        return String::new();
    };
    escape(tensor.name.strip_suffix(".weight").unwrap_or(&tensor.name))
}

/// Returns the numbers above the cells of an expert set, with their columns. Every eighth cell has
/// the number of its first expert. The last number is that of the last expert, which shows how many
/// there are.
fn expert_labels(block: &Block, per_cell: u32) -> Vec<(u16, String)> {
    let last = block.experts.saturating_sub(1).to_string();
    let end = block.column.saturating_add(block.cells);
    let last_column = end.saturating_sub(display_width(&last));

    let mut next_column = block.column;
    let mut numbers = Vec::new();
    for cell in (0..block.cells).step_by(usize::from(LABEL_INTERVAL)) {
        let column = block.column.saturating_add(cell);
        let first = u32::from(cell).saturating_mul(per_cell).to_string();
        let text_end = column.saturating_add(display_width(&first) + 1);
        // The number of the last expert has priority over the others.
        if cell == 0 || text_end <= last_column {
            numbers.push((column, first));
            next_column = text_end;
        }
    }
    if last_column >= next_column {
        numbers.push((last_column, last));
    }
    numbers
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(experts: u32, per_cell: u32) -> String {
        let cells = u16::try_from(experts.div_ceil(per_cell)).unwrap();
        let block = Block {
            column: 0,
            cells,
            experts,
        };
        let mut canvas = Canvas::new(cells + 1, 1);
        for (column, number) in expert_labels(&block, per_cell) {
            canvas.text(column, 0, &number, PLAIN);
        }
        let cells = canvas.into_buffer();
        let text: String = cells.content.iter().map(|cell| cell.symbol()).collect();
        text.trim_end().to_owned()
    }

    #[test]
    fn expert_numbers_include_the_first_and_the_last() {
        assert_eq!(
            text(64, 1),
            "0       8       16      24      32      40      48      56    63"
        );
        assert_eq!(
            text(256, 4),
            "0       32      64      96      128     160     192     224  255"
        );
        assert_eq!(
            text(60, 1),
            "0       8       16      24      32      40      48        59"
        );
        assert_eq!(text(18, 1), "0       8       17");
        assert_eq!(text(8, 1), "0      7");
        assert_eq!(text(4, 1), "0  3");
        assert_eq!(text(2, 1), "0");
        assert_eq!(text(1, 1), "0");
        assert_eq!(text(16, 16), "0");
        assert_eq!(text(64, 32), "0");
    }
}
