//! Draws a layout: the column headings, the layer numbers, and a symbol or color in each cell.

use ratatui::style::{Color, Style};
use tt_model::{Model, TensorNo};

use crate::layout::{About, Block, Cell, Layout, Line};
use crate::paper::{FAINT, PLAIN, Paper, STRONG, columns, cut};
use crate::words::plain;

/// Number of cells from one expert number in the heading to the next.
const NUMBER_EVERY: u16 = 8;
/// Width of an embedding table's name, including the gap after it.
pub(crate) const TABLE_NAME: u16 = 13;

/// Marks the selected row at the left edge, on the map and in all lists.
pub(crate) const CHOSEN: &str = ">";

const SMALL: &str = "n";
/// Heading for query, key, value and output, if these are the only attention matrices.
const FOUR: &str = "qkvo";
const ATTENTION: &str = "attn";
const SHARED: &str = "s";
const FEED_FORWARD: &str = "ffn";

/// A map and its position in the picture.
pub(crate) struct Map<'a> {
    pub model: &'a Model,
    pub layout: &'a Layout,
    /// Row of the column headings. The first line of the layout is in the row below.
    pub row: u16,
    /// Index of the selected layer (see [`Line::place`]).
    pub chosen: Option<usize>,
}

impl Map<'_> {
    /// Returns the row of a line in the picture.
    pub(crate) fn row_of(&self, line: &Line) -> u16 {
        (self.row + 1).saturating_add(line.row)
    }

    /// Returns the first row below the map.
    pub(crate) fn end(&self) -> u16 {
        let last = self.layout.lines.last();
        last.map_or(self.row + 1, |line| self.row_of(line).saturating_add(1))
    }

    /// Draws the column headings and the row labels.
    pub(crate) fn frame(&self, paper: &mut Paper) {
        let at = &self.layout.columns;
        paper.text(at.small, self.row, SMALL, FAINT);
        if at.attention_cells > 0 {
            let letters = if at.four { FOUR } else { ATTENTION };
            paper.text(at.attention, self.row, letters, FAINT);
        }
        if let Some(shared) = at.shared {
            paper.text(shared, self.row, SHARED, FAINT);
        }
        if at.blocks.is_empty() && at.feed_forward_cells > 0 {
            paper.text(at.experts, self.row, FEED_FORWARD, FAINT);
        }
        for block in &at.blocks {
            for (column, number) in numbers(block, at.experts_per_cell) {
                paper.text(column, self.row, &number, FAINT);
            }
        }
        for lines in self.layout.lines.chunk_by(|one, next| one.row == next.row) {
            // If two layers share a row, it shows the number of the upper one, unless the lower one
            // is selected.
            let chosen = lines.iter().find(|line| self.chosen == Some(line.place));
            let Some(line) = chosen.or(lines.first()) else {
                continue;
            };
            let row = self.row_of(line);
            let name = match line.about {
                About::Layer(number) => number.to_string(),
                About::End => "end".to_owned(),
                About::Table => String::new(),
            };
            let mut style = PLAIN;
            if chosen.is_some() {
                style = STRONG;
                paper.text(0, row, CHOSEN, style);
            }
            paper.text_before(at.number_end, row, &name, style);
            if let Some(table) = line.table {
                let name = cut(&table_name(self.model, table), TABLE_NAME - 2);
                paper.text(at.table, row, &name, FAINT);
            }
        }
    }

    /// Draws a symbol in each cell. `sign` is called with the index of the line and the index of
    /// the cell in that line. If it returns `None`, the cell is left empty for text.
    pub(crate) fn signs(
        &self,
        paper: &mut Paper,
        sign: impl Fn(usize, usize) -> Option<(char, Style)>,
    ) {
        for (line_no, line) in self.layout.lines.iter().enumerate() {
            for (cell_no, cell) in line.cells.iter().enumerate() {
                if let Some((sign, style)) = sign(line_no, cell_no) {
                    paper.sign(cell.column, self.row_of(line), sign, style);
                }
            }
        }
    }

    /// Draws two layers per row. Half-height cells have a color, but no room for a symbol.
    pub(crate) fn halves(&self, paper: &mut Paper, colour: impl Fn(usize, usize) -> Option<Color>) {
        let mut above = None;
        for (line_no, line) in self.layout.lines.iter().enumerate() {
            let row = self.row_of(line);
            let lower = above == Some(line.row);
            above = Some(line.row);
            for (cell_no, Cell { column, .. }) in line.cells.iter().enumerate() {
                let Some(colour) = colour(line_no, cell_no) else {
                    continue;
                };
                match line.about {
                    About::Layer(_) if lower => paper.lower_half(*column, row, colour),
                    About::Layer(_) => paper.sign(*column, row, '▀', Style::new().fg(colour)),
                    About::End | About::Table => {
                        paper.sign(*column, row, '█', Style::new().fg(colour));
                    }
                }
            }
        }
    }
}

/// Returns the display name of an embedding table.
pub(crate) fn table_name(model: &Model, no: TensorNo) -> String {
    let Some(tensor) = model.tensor(no) else {
        return String::new();
    };
    plain(tensor.name.strip_suffix(".weight").unwrap_or(&tensor.name))
}

/// Returns the numbers above the cells of an expert set, with their columns. Every eighth cell has
/// the number of its first expert. The last number is that of the last expert, which shows how many
/// there are.
fn numbers(block: &Block, per_cell: u32) -> Vec<(u16, String)> {
    let last = block.experts.saturating_sub(1).to_string();
    let end = block.column.saturating_add(block.cells);
    let last_column = end.saturating_sub(columns(&last));

    let mut free = block.column;
    let mut numbers = Vec::new();
    for cell in (0..block.cells).step_by(usize::from(NUMBER_EVERY)) {
        let column = block.column.saturating_add(cell);
        let first = u32::from(cell).saturating_mul(per_cell).to_string();
        let behind = column.saturating_add(columns(&first) + 1);
        // The number of the last expert has priority over the others.
        if cell == 0 || behind <= last_column {
            numbers.push((column, first));
            free = behind;
        }
    }
    if last_column >= free {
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
        let mut paper = Paper::new(cells + 1, 1);
        for (column, number) in numbers(&block, per_cell) {
            paper.text(column, 0, &number, PLAIN);
        }
        let cells = paper.into_buffer();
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
