//! The picture of a running model: the map of one pass, or of the last passes together.

use std::borrow::Cow;
use std::collections::BTreeSet;

use ratatui::buffer::Buffer;

use crate::Colours;
use crate::below::{Below, Hint, always, other_layers, wrap_all};
use crate::beside::Beside;
use crate::head::{Head, title};
use crate::layout::Layout;
use crate::map::Map;
use crate::moment::{Moment, everything};
use crate::paper::{PLAIN, Paper, in_window, wrap};
use crate::seen::Seen;
use crate::signs::Sign;
use crate::state::{Found, sentences};
use crate::{help, legend, passes, sources};

/// What the screen remembers from one picture to the next.
#[derive(Clone, Default, Debug)]
pub struct Look {
    pub page: Page,
    /// The map shows the last passes together, and not one of them.
    pub window: bool,
    /// Two layers share a row.
    pub halves: bool,
    /// The place of the first layer that is wanted. A picture sets it to that of the first one that
    /// it has drawn.
    pub top: usize,
    /// The signs that the map has shown so far. The legend names them all, so that it does not
    /// change with every pass.
    pub(crate) shown: BTreeSet<Sign>,
}

impl Look {
    /// How far the map moves with one key.
    pub(crate) fn layers_in_a_row(&self) -> usize {
        if self.halves { 2 } else { 1 }
    }

    /// Another model has other layers, and other signs on its map.
    pub(crate) fn forget_the_map(&mut self) {
        self.top = 0;
        self.shown.clear();
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub enum Page {
    #[default]
    Map,
    Passes,
    Sources,
    Help,
}

/// The width and the height of the smallest window that has room for a map.
pub(crate) const SMALLEST: (u16, u16) = (80, 24);

/// Draws one picture. The same moment and the same look always give the same one.
pub fn picture(
    moment: &Moment,
    look: &mut Look,
    colours: Colours,
    width: u16,
    height: u16,
) -> Buffer {
    let mut paper = Paper::new(width, height);
    if has_room(&mut paper) {
        match look.page {
            Page::Map => map_page(&mut paper, moment, look, colours),
            Page::Passes => passes::page(&mut paper, moment),
            Page::Sources => sources::page(&mut paper, moment),
            Page::Help => help::page(&mut paper, moment, colours),
        }
    }
    paper.into_buffer()
}

/// Whether the window is large enough. If not, it says so.
pub(crate) fn has_room(paper: &mut Paper) -> bool {
    let (width, height) = (paper.width(), paper.height());
    let (least_width, least_height) = SMALLEST;
    if width >= least_width && height >= least_height {
        return true;
    }
    let text = format!(
        "The map needs {least_width} by {least_height}. This window has {width} by {height}."
    );
    for (row, line) in (0..height).zip(wrap(&text, width)) {
        paper.text(0, row, &line, PLAIN);
    }
    false
}

fn map_page(paper: &mut Paper, moment: &Moment, look: &mut Look, colours: Colours) {
    let window = paper.width();
    let Some(loaded) = &moment.model else {
        title(paper, moment, window);
        let below = Below {
            legend: Vec::new(),
            sentences: sentences(moment, None),
            hints: hints(moment, look, None, colours),
        };
        return below.draw(paper, 1, window);
    };
    let whole = (loaded.facts)(&everything(loaded.model));
    let mut head = Head {
        loaded,
        machine: moment.start.and_then(|start| start.machine.as_ref()),
        whole: &whole,
        colours,
        width: window,
    };
    // Above the map stand the title and the letters, and the keys stand at the bottom.
    let room = paper.height().saturating_sub(head.rows() + 3);
    let words = in_window(wrap_all(&moment.notes, window).len());
    let rows = Layout::rows(loaded.model, window, room, words, look.halves);
    let layout = Layout::new(loaded.model, window, rows, look.top, look.halves);
    look.top = layout.seen.start;
    let seen = Seen::of(loaded, &layout, look.window);
    head.width = layout.columns.width_of_words(window);

    title(paper, moment, head.width);
    head.draw(paper, 1);
    let map = Map {
        model: loaded.model,
        layout: &layout,
        row: 1 + head.rows(),
    };
    map.frame(paper);
    if look.halves {
        map.halves(paper, |line, cell| seen.shade(line, cell, colours));
    } else {
        map.signs(paper, |line, cell| seen.sign(line, cell, colours));
        look.shown.extend(seen.signs());
    }
    let beside = Beside {
        loaded,
        map: &map,
        seen: &seen,
        window: look.window,
    };
    beside.tables(paper);
    let dense = layout.columns.blocks.is_empty();
    if dense {
        beside.layers(paper, colours);
    }
    let letters = match colours {
        Colours::None => beside.letters(paper),
        Colours::Full | Colours::Of256 | Colours::Of16 => Vec::new(),
    };

    let found = Found {
        whole: &whole,
        unknown_use: &seen.unknown_use,
        dense,
        window: look.window,
    };
    let mut sentences = sentences(moment, Some(found));
    sentences.extend(layout.columns.several_in_a_cell());
    let below = Below {
        legend: legend::lines(
            &seen,
            look,
            loaded.window.passes,
            &letters,
            colours,
            head.width.saturating_sub(1),
        ),
        sentences,
        hints: hints(moment, look, Some(&layout), colours),
    };
    below.draw(paper, map.end(), head.width);
}

/// The keys that do something now.
fn hints(moment: &Moment, look: &Look, layout: Option<&Layout>, colours: Colours) -> Vec<Hint> {
    let hint = |key, short: &'static str, rank| Hint {
        key,
        short: Cow::Borrowed(short),
        rank,
    };
    let mut hints: Vec<Hint> = layout.and_then(other_layers).into_iter().collect();
    let model = moment.model.as_ref();
    let has_passes = model.is_some_and(|loaded| loaded.pass.is_some());
    if has_passes {
        let pause = if moment.paused { "go on" } else { "pause" };
        hints.push(hint("space", pause, 1));
        hints.push(hint("←→", "pass", 1));
        let other = if look.window { "this pass" } else { "window" };
        hints.push(hint("w", other, 2));
    }
    if model.is_some_and(|loaded| loaded.place.1 > 1) {
        hints.push(hint("m", "other model", 1));
    }
    hints.push(hint("s", "sources", 3));
    if has_passes {
        hints.push(hint("p", "passes", 4));
    }
    if model.is_some() && matches!(colours, Colours::Full | Colours::Of256) {
        let other = if look.halves {
            "full height"
        } else {
            "half height"
        };
        hints.push(hint("h", other, 6));
    }
    hints.extend(always());
    hints
}
