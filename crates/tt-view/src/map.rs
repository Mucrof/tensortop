//! Draws a layout: letters and numbers above the columns and beside the rows, and a sign or a
//! colour for every cell.

use ratatui::style::{Color, Style};
use tt_model::{Model, TensorNo};

use crate::layout::{About, Block, Cell, Layout, Line};
use crate::paper::{FAINT, PLAIN, Paper, STRONG, columns, cut};
use crate::words::plain;

/// Every so many cells of experts have a number above them.
const NUMBER_EVERY: u16 = 16;
/// The name of a table and the gap behind it.
pub(crate) const TABLE_NAME: u16 = 13;

/// Stands at the left edge of the row that the user has chosen, on the map and in every list.
pub(crate) const CHOSEN: &str = ">";

const SMALL: &str = "n";
/// Query, key, value and output, when a model has only these.
const FOUR: &str = "qkvo";
const ATTENTION: &str = "attn";
const SHARED: &str = "s";
const FEED_FORWARD: &str = "ffn";

/// A map at its place in the picture.
pub(crate) struct Map<'a> {
    pub model: &'a Model,
    pub layout: &'a Layout,
    /// The row of the letters above the columns. The first line of the layout is below it.
    pub row: u16,
    /// The place that the user has chosen.
    pub chosen: Option<usize>,
}

impl Map<'_> {
    /// The row of the picture in which a line stands.
    pub(crate) fn row_of(&self, line: &Line) -> u16 {
        (self.row + 1).saturating_add(line.row)
    }

    /// The first row below the map.
    pub(crate) fn end(&self) -> u16 {
        let last = self.layout.lines.last();
        last.map_or(self.row + 1, |line| self.row_of(line).saturating_add(1))
    }

    /// The letters above the columns and the numbers beside the rows.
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
        let mut above = None;
        for line in &self.layout.lines {
            let chosen = self.chosen == Some(line.place);
            // When two layers share a row, the number is that of the upper one, unless the lower
            // one is chosen. That number is never the shorter one, so it covers the other.
            if above != Some(line.row) || chosen {
                let name = match line.about {
                    About::Layer(number) => number.to_string(),
                    About::End => "end".to_owned(),
                    About::Table => String::new(),
                };
                let style = if chosen { STRONG } else { PLAIN };
                paper.text_before(at.number_end, self.row_of(line), &name, style);
            }
            if chosen {
                paper.text(0, self.row_of(line), CHOSEN, STRONG);
            }
            above = Some(line.row);
            if let Some(table) = line.table {
                let name = cut(&table_name(self.model, table), TABLE_NAME - 2);
                paper.text(at.table, self.row_of(line), &name, FAINT);
            }
        }
    }

    /// A sign in every cell. `sign` gets the place of the line and of the cell in it. Where it says
    /// None, the cell stays free for words.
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

    /// Two layers in every row. That leaves room for a colour and for no sign.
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

/// What a reader calls a table.
pub(crate) fn table_name(model: &Model, no: TensorNo) -> String {
    match model.tensor(no).map(|tensor| tensor.name.as_str()) {
        Some("token_embd.weight") => "token table".to_owned(),
        Some(name) => plain(name.strip_suffix(".weight").unwrap_or(name)),
        None => String::new(),
    }
}

/// The numbers above the cells of one set of experts, with their columns: those of the first expert
/// in some of the cells, and that of the last expert, which says how many there are.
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
        // The last one goes before the others.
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
    fn the_numbers_above_the_experts_begin_with_the_first_and_end_with_the_last() {
        assert_eq!(
            text(64, 1),
            "0               16              32              48            63"
        );
        assert_eq!(
            text(256, 4),
            "0               64              128             192          255"
        );
        assert_eq!(
            text(60, 1),
            "0               16              32              48        59"
        );
        assert_eq!(text(18, 1), "0               17");
        assert_eq!(text(8, 1), "0      7");
        assert_eq!(text(4, 1), "0  3");
        assert_eq!(text(2, 1), "0");
        assert_eq!(text(1, 1), "0");
        assert_eq!(text(16, 16), "0");
        assert_eq!(text(64, 32), "0");
    }
}
