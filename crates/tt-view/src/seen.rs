//! What the cells of a map show. Every fact is asked for once, before anything is drawn, because
//! the words above the map depend on what the cells show.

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
    /// By line and by cell. None for the rows of a table of which nobody can know which were read.
    cells: Vec<Vec<Option<Shown>>>,
    /// Why it is not known of some cells whether they were used, each reason once.
    pub unknown_use: Vec<Reason>,
}

/// What one cell shows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Shown {
    /// What one pass did.
    Pass(Mark),
    /// How many of the last passes used it, and where it is.
    Window(Uses, Place),
}

impl Seen {
    /// With `window`, the cells are about the last passes together and not about one.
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
            // How many passes used any of the experts in a cell does not follow from the numbers
            // for each of them.
            Shown::Window((loaded.uses)(&cell.pieces), place_of(&facts))
        } else {
            Shown::Pass(mark(&facts, loaded.pass.map(|pass| pass.no)))
        }
    }

    fn get(&self, line: usize, cell: usize) -> Option<Shown> {
        *self.cells.get(line)?.get(cell)?
    }

    /// None where words stand in the place of the cells.
    pub(crate) fn sign(&self, line: usize, cell: usize, colours: Colours) -> Option<(char, Style)> {
        let (sign, place, light) = match self.get(line, cell)? {
            Shown::Pass(mark) => {
                let entry = mark.sign.entry();
                // The darkest shade is for cells that are filled. Nobody would see a dot in it.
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

    /// The colour of a cell that has no room for a sign: that of its place, and the brighter the
    /// more it is used. When its use is not known it has the grey that stands for no place.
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

    /// The places that the colours of the map show. A blank has no colour.
    pub(crate) fn places(&self) -> BTreeSet<Place> {
        let places = self.shown().filter_map(|shown| match shown {
            Shown::Pass(mark) if mark.sign == Sign::NotInRam => None,
            Shown::Pass(mark) => Some(mark.place),
            Shown::Window(uses, _) if *uses == Uses::default() => None,
            Shown::Window(_, place) => Some(*place),
        });
        places.collect()
    }

    /// Of some cell nobody knows whether it was used, or how often.
    pub(crate) fn use_unknown(&self) -> bool {
        self.uses_unknown()
            || self
                .shown()
                .any(|shown| matches!(shown, Shown::Pass(mark) if mark.sign == Sign::UseUnknown))
    }

    /// Of some cell nobody knows how many passes used it.
    pub(crate) fn uses_unknown(&self) -> bool {
        self.any_uses(|uses| uses.used == 0 && uses.unknown > 0)
    }

    /// Some cell was used by more passes than its bar says, or nobody knows whether it was.
    pub(crate) fn uses_at_least(&self) -> bool {
        self.any_uses(|uses| uses.used > 0 && uses.unknown > 0)
    }

    fn any_uses(&self, are: fn(&Uses) -> bool) -> bool {
        self.shown()
            .any(|shown| matches!(shown, Shown::Window(uses, _) if are(uses)))
    }
}

/// Which rows of a table were read is the text itself, so nobody writes it down. A table that is
/// the output matrix as well is read whole, and then all of its rows are alike.
pub(crate) fn rows_are_hidden(model: &Model, table: TensorNo) -> bool {
    let reading = model.tensor(table).map(|tensor| tensor.reading);
    matches!(reading, Some(Reading::ByRow { .. }))
}

/// The table at the end of a line, when nobody knows which of its rows were read.
fn hidden_table(model: &Model, line: &Line) -> Option<TensorNo> {
    line.table.filter(|no| rows_are_hidden(model, *no))
}

/// Everything in a line. A table whose rows are hidden is asked for as a whole, because only then
/// is there an answer.
pub(crate) fn pieces_of(model: &Model, line: &Line) -> Vec<Piece> {
    let hidden = hidden_table(model, line);
    let cells = line.cells.iter();
    let cells = cells.filter(|cell| cell.part != Part::Rows || hidden.is_none());
    let pieces = cells.flat_map(|cell| cell.pieces.iter().copied());
    pieces.chain(hidden.map(Piece::Tensor)).collect()
}
