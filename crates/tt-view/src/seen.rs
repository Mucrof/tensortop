//! What the cells of a map show. All facts are queried once, before anything is drawn, because the
//! legend and the messages depend on them.

use std::collections::BTreeSet;

use ratatui::style::{Color, Style};
use tt_model::{Model, Piece, Reading, TensorNo};
use tt_session::{Facts, Reason, Use, Uses};

use crate::Colours;
use crate::layout::{Cell, Layout, Line, Part};
use crate::moment::Loaded;
use crate::palette::{Light, Place, of_sign, shade};
use crate::signs::{Mark, Sign, bar, light_of, mark, place_of};

pub(crate) struct Seen {
    /// Indexed by line and cell. `None` for the rows of an embedding table if it's unknown which
    /// ones were read.
    cells: Vec<Vec<Option<Shown>>>,
    /// Why the use of some cells is unknown, without duplicates.
    pub unknown_use: Vec<Reason>,
}

/// What a single cell shows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Shown {
    /// Its state after a single pass.
    Pass(Mark),
    /// The number of passes in the window that used it, and its location.
    Window(Uses, Place),
}

impl Seen {
    /// With `window`, the cells show the last passes together instead of a single one.
    pub(crate) fn of(loaded: &Loaded, layout: &Layout, window: bool) -> Seen {
        let mut seen = Seen {
            cells: Vec::new(),
            unknown_use: Vec::new(),
        };
        for line in &layout.lines {
            let hidden = hidden_table(loaded.model, line);
            let mut cells = Vec::new();
            for cell in &line.cells {
                let shown = (cell.part != Part::Rows || hidden.is_none())
                    .then(|| seen.look_at(loaded, cell, window));
                cells.push(shown);
            }
            seen.cells.push(cells);
        }
        seen
    }

    fn look_at(&mut self, loaded: &Loaded, cell: &Cell, window: bool) -> Shown {
        let pieces = cell.pieces.iter();
        let facts: Vec<Facts> = pieces.map(|piece| (loaded.facts)(&[*piece])).collect();
        for facts in &facts {
            match &facts.used {
                Use::Unknown(why) if !self.unknown_use.contains(why) => {
                    self.unknown_use.push(why.clone());
                }
                _ => {}
            }
        }
        if window {
            // Query all experts of the cell together. The number of passes that used any of them
            // can't be computed from the numbers for each one.
            Shown::Window((loaded.uses)(&cell.pieces), place_of(&facts))
        } else {
            Shown::Pass(mark(&facts, loaded.pass.map(|pass| pass.no)))
        }
    }

    fn get(&self, line: usize, cell: usize) -> Option<Shown> {
        *self.cells.get(line)?.get(cell)?
    }

    /// Returns `None` if there is text in place of the cell.
    pub(crate) fn sign(&self, line: usize, cell: usize, colours: Colours) -> Option<(char, Style)> {
        let (sign, place, light) = match self.get(line, cell)? {
            Shown::Pass(mark) => {
                let entry = mark.sign.entry();
                // The darkest shade is only for filled cells. A dot would be hard to see in it.
                let light = match entry.light {
                    Some(Light::Bright) => Light::Bright,
                    Some(Light::Normal | Light::Dim) | None => Light::Normal,
                };
                (entry.character, mark.place, light)
            }
            Shown::Window(uses, place) => (bar(uses), place, Light::Bright),
        };
        Some((sign, Style::new().fg(of_sign(place, light, colours))))
    }

    /// Returns the color of a cell without room for a symbol. This is the color of its location,
    /// and the brightness shows its use. If the use is unknown, the cell is gray, like one with an
    /// unknown location.
    pub(crate) fn shade(&self, line: usize, cell: usize, colours: Colours) -> Option<Color> {
        let (place, light) = match self.get(line, cell)? {
            Shown::Pass(mark) => (mark.place, mark.sign.entry().light),
            Shown::Window(uses, place) => (place, light_of(uses)),
        };
        Some(match light {
            Some(light) => shade(place, light, colours),
            None => shade(Place::Unknown, Light::Normal, colours),
        })
    }

    fn shown(&self) -> impl Iterator<Item = &Shown> {
        self.cells.iter().flatten().flatten()
    }

    pub(crate) fn signs(&self) -> BTreeSet<Sign> {
        let signs = self.shown().filter_map(|shown| match shown {
            Shown::Pass(mark) => Some(mark.sign),
            Shown::Window(..) => None,
        });
        signs.collect()
    }

    /// Returns the locations whose colors are visible on the map. A blank cell has no color.
    pub(crate) fn places(&self) -> BTreeSet<Place> {
        let places = self.shown().filter_map(|shown| match shown {
            Shown::Pass(mark) if mark.sign == Sign::NotInRam => None,
            Shown::Pass(mark) => Some(mark.place),
            Shown::Window(uses, _) if *uses == Uses::default() => None,
            Shown::Window(_, place) => Some(*place),
        });
        places.collect()
    }

    /// Whether it's unknown for any cell if it was used, or how often.
    pub(crate) fn use_unknown(&self) -> bool {
        self.uses_unknown()
            || self
                .shown()
                .any(|shown| matches!(shown, Shown::Pass(mark) if mark.sign == Sign::UseUnknown))
    }

    /// Whether it's unknown for any cell how many passes used it.
    pub(crate) fn uses_unknown(&self) -> bool {
        self.any_uses(|uses| uses.used == 0 && uses.unknown > 0)
    }

    /// Whether the bar of any cell only shows a lower bound.
    pub(crate) fn uses_at_least(&self) -> bool {
        self.any_uses(|uses| uses.used > 0 && uses.unknown > 0)
    }

    fn any_uses(&self, are: fn(&Uses) -> bool) -> bool {
        self.shown()
            .any(|shown| matches!(shown, Shown::Window(uses, _) if are(uses)))
    }
}

/// Whether it's unknown which rows of an embedding table were read. The row numbers would reveal
/// the text, so they are never recorded. The rows of a table that also serves as the output matrix
/// are still shown, because computing logits reads all of them.
pub(crate) fn rows_are_hidden(model: &Model, table: TensorNo) -> bool {
    let reading = model.tensor(table).map(|tensor| tensor.reading);
    matches!(reading, Some(Reading::ByRow { .. }))
}

/// Returns the embedding table at the end of a line if its rows are hidden.
fn hidden_table(model: &Model, line: &Line) -> Option<TensorNo> {
    line.table.filter(|no| rows_are_hidden(model, *no))
}

/// Returns all pieces in a line. An embedding table with hidden rows is included as a whole tensor,
/// because nothing is known about the use of single rows.
pub(crate) fn pieces_of(model: &Model, line: &Line) -> Vec<Piece> {
    let hidden = hidden_table(model, line);
    let cells = line.cells.iter();
    let cells = cells.filter(|cell| cell.part != Part::Rows || hidden.is_none());
    let pieces = cells.flat_map(|cell| cell.pieces.iter().copied());
    pieces.chain(hidden.map(Piece::Tensor)).collect()
}
