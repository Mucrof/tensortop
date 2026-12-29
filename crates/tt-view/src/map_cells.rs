//! What the cells of a map show. All facts are queried once, before anything is drawn, because the
//! legend and the messages depend on them.

use std::collections::BTreeSet;

use ratatui::style::{Color, Style};
use tt_model::{Model, Piece, ReadPattern, TensorId};
use tt_session::{Reason, Stats, Usage, UseCount};

use crate::ColorSupport;
use crate::frame_data::{ShownModel, UsageSource};
use crate::layout::{Cell, CellKind, Layout, Line};
use crate::palette::{Brightness, DataLocation, cell_color, symbol_color};
use crate::symbols::{CellMark, Evidence, Symbol, bar, brightness, cell_mark, main_location};

pub(crate) struct MapCells {
    /// Indexed by line and cell. `None` for the rows of an embedding table if it's unknown which
    /// ones were read.
    cells: Vec<Vec<Option<CellState>>>,
    /// Why the use of some cells is unknown, without duplicates.
    pub unknown_reasons: Vec<Reason>,
    pub source: UsageSource,
}

/// What a single cell shows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum CellState {
    /// Its state after a single pass or, without a pass, its current state.
    Single(CellMark),
    /// The number of passes in the window that used it, and its location.
    Window(UseCount, DataLocation),
}

impl MapCells {
    /// With `window`, the cells show the last passes together instead of a single one.
    pub(crate) fn new(model: &ShownModel, layout: &Layout, window: bool) -> MapCells {
        let mut map = MapCells {
            cells: Vec::new(),
            unknown_reasons: Vec::new(),
            source: model.usage_source(),
        };
        for line in &layout.lines {
            let hidden = hidden_table(model.model, line);
            let mut cells = Vec::new();
            for cell in &line.cells {
                let state = (cell.kind != CellKind::Rows || hidden.is_none())
                    .then(|| map.cell_state(model, cell, window));
                cells.push(state);
            }
            map.cells.push(cells);
        }
        map
    }

    fn cell_state(&mut self, shown: &ShownModel, cell: &Cell, window: bool) -> CellState {
        let pieces = cell.pieces.iter();
        let stats: Vec<Stats> = pieces.map(|piece| (shown.stats)(&[*piece])).collect();
        for stats in &stats {
            match &stats.used {
                Usage::Unknown(reason) if !self.unknown_reasons.contains(reason) => {
                    self.unknown_reasons.push(reason.clone());
                }
                _ => {}
            }
        }
        if window {
            // Query all experts of the cell together. The number of passes that used any of them
            // can't be computed from the numbers for each one.
            CellState::Window((shown.use_count)(&cell.pieces), main_location(&stats))
        } else {
            let accessed = shown.accessed.as_ref().map(|accessed| {
                let pieces = cell.pieces.iter();
                pieces.map(|piece| accessed(&[*piece])).collect::<Vec<_>>()
            });
            let evidence = match (shown.pass, &accessed) {
                (Some(pass), _) => Evidence::Pass(pass.number),
                (None, Some(accessed)) => Evidence::Accessed(accessed),
                (None, None) => Evidence::None,
            };
            CellState::Single(cell_mark(&stats, evidence))
        }
    }

    fn get(&self, line: usize, cell: usize) -> Option<CellState> {
        *self.cells.get(line)?.get(cell)?
    }

    /// Returns `None` if there is text in place of the cell.
    pub(crate) fn symbol(
        &self,
        line: usize,
        cell: usize,
        colors: ColorSupport,
    ) -> Option<(char, Style)> {
        let (symbol, location, light) = match self.get(line, cell)? {
            CellState::Single(mark) => {
                let entry = mark.symbol.entry();
                // The darkest shade is only for filled cells. A dot would be hard to see in it.
                let light = match entry.brightness {
                    Some(Brightness::Bright) => Brightness::Bright,
                    Some(Brightness::Normal | Brightness::Dim) | None => Brightness::Normal,
                };
                (entry.character, mark.location, light)
            }
            CellState::Window(count, location) => (bar(count), location, Brightness::Bright),
        };
        Some((
            symbol,
            Style::new().fg(symbol_color(location, light, colors)),
        ))
    }

    /// Returns the color of a cell without room for a symbol. This is the color of its location,
    /// and the brightness shows its use. If the use is unknown, the cell is gray, like one with an
    /// unknown location. If there is no source for the use, the colors are those of the legend.
    pub(crate) fn color(&self, line: usize, cell: usize, colors: ColorSupport) -> Option<Color> {
        let (location, light) = match self.get(line, cell)? {
            CellState::Single(mark) if self.source == UsageSource::None => {
                (mark.location, Some(mark.location.default_brightness()))
            }
            CellState::Single(mark) => (mark.location, mark.symbol.entry().brightness),
            CellState::Window(count, location) => (location, brightness(count)),
        };
        Some(match light {
            Some(light) => cell_color(location, light, colors),
            None => cell_color(DataLocation::Unknown, Brightness::Normal, colors),
        })
    }

    fn states(&self) -> impl Iterator<Item = &CellState> {
        self.cells.iter().flatten().flatten()
    }

    pub(crate) fn symbols(&self) -> BTreeSet<Symbol> {
        let symbols = self.states().filter_map(|state| match state {
            CellState::Single(mark) => Some(mark.symbol),
            CellState::Window(..) => None,
        });
        symbols.collect()
    }

    /// Returns the locations whose colors are visible on the map. A blank cell has no color, but
    /// with two layers per row, every cell is filled.
    pub(crate) fn locations(&self, half_rows: bool) -> BTreeSet<DataLocation> {
        let locations = self.states().filter_map(|state| {
            let (is_blank, location) = match state {
                CellState::Single(mark) => (mark.symbol == Symbol::NotInRam, mark.location),
                CellState::Window(count, location) => (*count == UseCount::default(), *location),
            };
            (half_rows || !is_blank).then_some(location)
        });
        locations.collect()
    }

    /// Whether it's unknown for any cell if it was used, or how often.
    pub(crate) fn has_unknown_usage(&self) -> bool {
        let is_unknown = |symbol| matches!(symbol, Symbol::UsageUnknown | Symbol::AccessUnknown);
        self.has_unknown_counts()
            || self
                .states()
                .any(|state| matches!(state, CellState::Single(mark) if is_unknown(mark.symbol)))
    }

    /// Whether it's unknown for any cell how many passes used it.
    pub(crate) fn has_unknown_counts(&self) -> bool {
        self.any_count(|count| count.used == 0 && count.unknown > 0)
    }

    /// Whether the bar of any cell only shows a lower bound.
    pub(crate) fn has_lower_bounds(&self) -> bool {
        self.any_count(|count| count.used > 0 && count.unknown > 0)
    }

    fn any_count(&self, predicate: fn(&UseCount) -> bool) -> bool {
        self.states()
            .any(|state| matches!(state, CellState::Window(count, _) if predicate(count)))
    }
}

/// Whether it's unknown which rows of an embedding table were read. The row numbers would reveal
/// the text, so they are never recorded. The rows of a table that also serves as the output matrix
/// are still shown, because computing logits reads all of them.
pub(crate) fn rows_are_hidden(model: &Model, table: TensorId) -> bool {
    let read_pattern = model.tensor(table).map(|tensor| tensor.read_pattern);
    matches!(read_pattern, Some(ReadPattern::ByRow { .. }))
}

/// Returns the embedding table at the end of a line if its rows are hidden.
fn hidden_table(model: &Model, line: &Line) -> Option<TensorId> {
    line.table.filter(|id| rows_are_hidden(model, *id))
}

/// Returns all pieces in a line. An embedding table with hidden rows is included as a whole tensor,
/// because nothing is known about the use of single rows.
pub(crate) fn line_pieces(model: &Model, line: &Line) -> Vec<Piece> {
    let hidden = hidden_table(model, line);
    let cells = line.cells.iter();
    let cells = cells.filter(|cell| cell.kind != CellKind::Rows || hidden.is_none());
    let pieces = cells.flat_map(|cell| cell.pieces.iter().copied());
    pieces.chain(hidden.map(Piece::Tensor)).collect()
}
