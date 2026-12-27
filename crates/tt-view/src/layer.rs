//! One layer of a model: its tensors below each other, and how often each of its experts was used.
//! What belongs to no layer has such a page as well.

use std::ops::Range;

use ratatui::text::Line;
use tt_model::{Model, Piece, Tensor, TensorNo};
use tt_session::{Amount, Uses};

use crate::below::{Below, always, tensors};
use crate::beside::{Unnamed, in_ram, names_of};
use crate::file;
use crate::layout::{Layout, Part};
use crate::live::{Look, SMALLEST, above_a_part, hints};
use crate::map::{CHOSEN, Map};
use crate::moment::{Loaded, Moment, everything};
use crate::paper::{FAINT, PLAIN, Paper, STRONG, columns, cut, first_row, in_window};
use crate::seen::Seen;
use crate::state::{Found, sentences};
use crate::words::{bytes, count, plain};
use crate::{Colours, legend};

/// Where a column begins, or behind which one it ends, so that numbers can be compared.
#[derive(Clone, Copy)]
enum Edge {
    Left(u16),
    Right(u16),
}

impl Edge {
    /// Writes a text so many columns further right.
    fn put(self, paper: &mut Paper, more: u16, row: u16, text: &Line) {
        let width = in_window(text.width());
        match self {
            Edge::Left(column) => {
                let room = paper.width().saturating_sub(column + more);
                if width > room {
                    paper.text(column + more, row, &cut(&text.to_string(), room), PLAIN);
                } else {
                    paper.line(column + more, row, text, room);
                }
            }
            Edge::Right(column) => {
                paper.line((column + more).saturating_sub(width), row, text, width);
            }
        }
    }
}

type Column = (Edge, &'static str);

/// The name of a tensor stands before these columns.
const LIVE: [Column; 6] = [
    (Edge::Left(21), "type"),
    (Edge::Right(37), "size"),
    (Edge::Right(47), "in RAM"),
    (Edge::Right(58), "passes"),
    (Edge::Right(69), "from disk"),
    (Edge::Left(71), "read from"),
];
const FILE: [Column; 3] = [
    (Edge::Left(21), "type"),
    (Edge::Right(37), "size"),
    (Edge::Right(56), "first byte"),
];
/// Only when the model has several files.
const OF_FILE: Column = (Edge::Left(58), "in file");

/// The columns for a name in the smallest window. In a wider one it can take more, and the other
/// columns move to the right.
const NAME: u16 = 19;
/// So many rows of the smallest window are left to the words below the list.
const WORDS: usize = 3;

pub(crate) fn page(
    paper: &mut Paper,
    moment: &Moment,
    loaded: &Loaded,
    look: &mut Look,
    colours: Colours,
) {
    let model = loaded.model;
    let (place, all) = look.open_layer(model);
    let layout = Layout::of_layer(model, paper.width(), place);
    let width = layout.columns.width_of_words(paper.width());
    let whole = (loaded.facts)(&everything(model));
    let top = above_a_part(paper, moment, loaded, &whole, colours, width);

    let cells = || layout.lines.iter().flat_map(|line| &line.cells);
    let has_experts = cells().any(|cell| cell.part == Part::Experts);
    let bars = has_experts.then(|| Seen::of(loaded, &layout, true));
    let mut as_window = look.clone();
    (as_window.window, as_window.halves) = (true, false);
    let passes = loaded.window.passes;
    let words = width.saturating_sub(1);
    let legend = bars.as_ref().map(|bars| {
        legend::lines(
            bars,
            &as_window,
            passes,
            &[],
            colours,
            words,
            moment.printed,
        )
    });
    let found = Found {
        whole: &whole,
        unknown_use: bars.as_ref().map_or(&[], |bars| &bars.unknown_use),
        counts: true,
    };
    let mut sentences = sentences(moment, Some(found));
    sentences.extend(layout.columns.several_in_a_cell().filter(|_| has_experts));
    let below = Below {
        text: Vec::new(),
        legend: legend.unwrap_or_default(),
        sentences,
        hints: hints(moment, look, tensors(look, all.len()), colours),
    };

    let rows_of_bars = if has_experts { 2 } else { 0 };
    let words = in_window(below.rows(width).min(WORDS));
    let end = paper.height().saturating_sub(1 + words + rows_of_bars);
    let list = List {
        model,
        place,
        tensors: &all,
        chosen: look.tensor,
        width,
    };
    let unnamed = Unnamed::of(loaded, &whole);
    let mut row = list.draw(paper, top..end, &LIVE, |no, tensor| {
        let piece = [Piece::Tensor(no)];
        let facts = (loaded.facts)(&piece);
        let disk = facts.disk.map(|disk| bytes(disk.read_bytes));
        vec![
            Line::from(tensor.ty.to_string()),
            Line::from(bytes(tensor.range.len_bytes())),
            Line::from(match in_ram(&facts.homes) {
                Some(Amount::Exactly(in_ram)) => bytes(in_ram),
                Some(Amount::AtLeast(in_ram)) => format!("≥ {}", bytes(in_ram)),
                None => "?".to_owned(),
            }),
            Line::from(used_by((loaded.uses)(&piece), passes)),
            Line::from(disk.unwrap_or_else(|| "?".to_owned())),
            match (facts.homes.unnamed_bytes, unnamed) {
                // The work list of a pass says it.
                (1.., Unnamed::NoPass) => Line::from("?"),
                _ => names_of(&facts.homes, unnamed, colours),
            },
        ]
    });
    if let Some(bars) = bars {
        let map = Map {
            model,
            layout: &layout,
            // A blank row keeps them apart, when there is one.
            row: end.min(row + 1),
            chosen: None,
        };
        map.frame(paper);
        map.signs(paper, |line, cell| bars.sign(line, cell, colours));
        row = map.end();
    }
    below.draw(paper, row, width);
}

/// `64 of 64`
fn used_by(uses: Uses, passes: u32) -> String {
    match uses {
        Uses {
            used: 0,
            unknown: 1..,
        } => "?".to_owned(),
        Uses { used, unknown: 0 } => format!("{used} of {passes}"),
        Uses { used, .. } => format!("≥ {used} of {passes}"),
    }
}

/// Without an engine only the file is known.
pub(crate) fn of_a_file(paper: &mut Paper, model: &Model, look: &mut Look) {
    let (place, all) = look.open_layer(model);
    file::title(paper, model, paper.width().min(SMALLEST.0));
    let files = model.files().len();
    let mut columns = FILE.to_vec();
    columns.extend((files > 1).then_some(OF_FILE));
    let list = List {
        model,
        place,
        tensors: &all,
        chosen: look.tensor,
        width: paper.width(),
    };
    let end = paper.height().saturating_sub(1);
    let row = list.draw(paper, 2..end, &columns, |_, tensor| {
        vec![
            Line::from(tensor.ty.to_string()),
            Line::from(bytes(tensor.range.len_bytes())),
            Line::from(count(tensor.range.start)),
            Line::from(format!("{} of {files}", tensor.range.file.0 + 1)),
        ]
    });
    let mut hints = tensors(look, all.len());
    hints.extend(always());
    let below = Below {
        text: Vec::new(),
        legend: Vec::new(),
        sentences: Vec::new(),
        hints,
    };
    below.draw(paper, row, paper.width());
}

/// A row for each tensor of a layer.
struct List<'a> {
    model: &'a Model,
    /// That of the layer.
    place: usize,
    tensors: &'a [TensorNo],
    /// The place of one of them.
    chosen: usize,
    width: u16,
}

impl List<'_> {
    /// Fills these rows, the first one with the names of the columns. Returns the first free one.
    fn draw(
        &self,
        paper: &mut Paper,
        rows: Range<u16>,
        after_name: &[Column],
        values: impl Fn(TensorNo, &Tensor) -> Vec<Line<'static>>,
    ) -> u16 {
        let names: Vec<String> = self.tensors.iter().map(|no| self.name(*no)).collect();
        let longest = names.iter().map(|name| columns(name)).max().unwrap_or(0);
        let more = self.width.saturating_sub(SMALLEST.0);
        let more = longest.saturating_sub(NAME).min(more);

        paper.text(1, rows.start, &heading(self.model, self.place), STRONG);
        for (edge, name) in after_name {
            edge.put(paper, more, rows.start, &Line::styled(*name, FAINT));
        }
        let mut row = rows.start + 1;
        let room = usize::from(rows.end.saturating_sub(row));
        let first = first_row(self.chosen, names.len(), room);
        let shown = self.tensors.iter().zip(&names).enumerate();
        for (place, (no, name)) in shown.skip(first).take(room) {
            let Some(tensor) = self.model.tensor(*no) else {
                continue;
            };
            let mut style = PLAIN;
            if place == self.chosen {
                style = STRONG;
                paper.text(0, row, CHOSEN, style);
            }
            paper.text(1, row, &cut(name, NAME + more), style);
            for ((edge, _), value) in after_name.iter().zip(values(*no, tensor)) {
                edge.put(paper, more, row, &value);
            }
            row += 1;
        }
        row
    }

    /// The name without what the heading of the list says already.
    fn name(&self, no: TensorNo) -> String {
        let name = self.model.tensor(no).map(short).unwrap_or_default();
        match self.model.layers().get(self.place) {
            Some(layer) => name.replacen(&format!("blk.{}.", layer.number), "", 1),
            None => name,
        }
    }
}

/// The name without the end that nearly all of them have.
pub(crate) fn short(tensor: &Tensor) -> String {
    let name = tensor.name.as_str();
    plain(name.strip_suffix(".weight").unwrap_or(name))
}

/// What the pages about a layer and about its tensors are called.
pub(crate) fn heading(model: &Model, place: usize) -> String {
    match model.layers().get(place) {
        Some(layer) => format!("layer {}", layer.number),
        None => "outside the layers".to_owned(),
    }
}
