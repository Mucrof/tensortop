//! Draws the pages about a running model. The main one is the map, which shows a single pass or the
//! last passes together.

use std::borrow::Cow;
use std::collections::BTreeSet;

use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use tt_model::{Model, TensorNo};
use tt_session::Facts;

use crate::below::{Below, Hint, always, layers, wrap_all};
use crate::beside::{Beside, Unnamed};
use crate::head::{Head, title};
use crate::layout::{Layout, places, tensors_at};
use crate::map::Map;
use crate::moment::{Loaded, Moment, everything};
use crate::paper::{PLAIN, Paper, in_window, wrap};
use crate::seen::Seen;
use crate::signs::Sign;
use crate::state::{Found, about_the_model, notes, sentences};
use crate::{Colours, Key, help, layer, legend, passes, sources, tensor, text};

/// View settings that are kept from one picture to the next.
#[derive(Clone, Default, Debug)]
pub struct Look {
    pub page: Page,
    /// Show the last passes together instead of a single one.
    pub window: bool,
    /// Draw two layers per row.
    pub halves: bool,
    /// Whether to show the text below the map. `None` until the user decides. The text is then
    /// shown if it's available.
    pub text: Option<bool>,
    /// Index of the layer at the top of the map. Updated when a picture is drawn, because the map
    /// may have to scroll.
    pub top: usize,
    /// Index of the selected layer. The entry after the last layer is for the tensors outside of
    /// the layers. `None` until the user selects something.
    pub chosen: Option<usize>,
    /// Index of the selected tensor in the list of its layer.
    pub tensor: usize,
    /// The page to return to when a page such as the help is closed.
    before: Page,
    /// The symbols that have been on the map so far. The legend lists all of them, so that it
    /// doesn't change with every pass.
    pub(crate) shown: BTreeSet<Sign>,
}

impl Look {
    /// Opens a page, or closes it if it's already open.
    pub(crate) fn turn_to(&mut self, page: Page) {
        if self.page == page {
            self.page = self.before;
            return;
        }
        if matches!(self.page, Page::Map | Page::Layer | Page::Tensor) {
            self.before = self.page;
        }
        self.page = page;
    }

    /// Handles the keys that select a layer or a tensor, open it, and go back. The number of layers
    /// and tensors isn't known here, so the selection can end up past the last one. Drawing the
    /// next picture corrects that.
    pub(crate) fn go(&mut self, key: Key) {
        let moved = |place: usize| match key {
            Key::Up => place.saturating_sub(1),
            _ => place.saturating_add(1),
        };
        match (self.page, key) {
            // The first press selects the top layer, further ones move the selection.
            (Page::Map, Key::Up | Key::Down) => {
                self.chosen = Some(self.chosen.map_or(self.top, moved));
            }
            (Page::Map, Key::Enter) => {
                self.chosen = self.chosen.or(Some(self.top));
                self.page = Page::Layer;
            }
            (Page::Map, Key::Escape) => self.chosen = None,
            (Page::Layer | Page::Tensor, Key::Up | Key::Down) => self.tensor = moved(self.tensor),
            (Page::Layer, Key::Enter) => self.page = Page::Tensor,
            (Page::Layer, Key::Escape) => self.page = Page::Map,
            (Page::Tensor, Key::Escape) => self.page = Page::Layer,
            (Page::Passes | Page::Sources | Page::Help, Key::Enter | Key::Escape) => {
                self.page = self.before;
            }
            _ => {}
        }
    }

    /// Lays out the map, and scrolls just far enough to show the selected layer.
    pub(crate) fn lay_out(&mut self, model: &Model, width: u16, rows: u16) -> Layout {
        self.chosen = self.chosen.map(|chosen| chosen.min(last(places(model))));
        let from = |top| Layout::new(model, width, rows, top, self.halves);
        let mut layout = from(self.top);
        // The tensors outside of the layers are always visible.
        let layer = self.chosen.filter(|chosen| *chosen < layout.layers);
        if let Some(chosen) = layer.filter(|chosen| !layout.seen.contains(chosen)) {
            let at_the_bottom = (chosen + 1).saturating_sub(layout.seen.len());
            let above = chosen < layout.seen.start;
            layout = from(if above { chosen } else { at_the_bottom });
        }
        self.top = layout.seen.start;
        layout
    }

    /// Returns the index of the open layer, and its tensors.
    pub(crate) fn open_layer(&mut self, model: &Model) -> (usize, Vec<TensorNo>) {
        let place = self.chosen.unwrap_or(self.top).min(last(places(model)));
        let tensors = tensors_at(model, place);
        self.tensor = self.tensor.min(last(tensors.len()));
        (place, tensors)
    }

    pub(crate) fn forget_the_map(&mut self) {
        self.top = 0;
        self.chosen = None;
        self.tensor = 0;
        self.shown.clear();
    }
}

/// Returns the last index of a list with this length.
fn last(places: usize) -> usize {
    places.saturating_sub(1)
}

#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub enum Page {
    #[default]
    Map,
    /// The tensors of the selected layer.
    Layer,
    /// Which pages of the selected tensor are in RAM.
    Tensor,
    Passes,
    Sources,
    Help,
}

/// Width and height of the smallest window that has room for a map.
pub(crate) const SMALLEST: (u16, u16) = (80, 24);

/// Draws one picture. The same arguments always produce the same picture.
pub fn picture(
    moment: &Moment,
    look: &mut Look,
    colours: Colours,
    width: u16,
    height: u16,
) -> Buffer {
    let mut paper = Paper::new(width, height);
    if has_room(&mut paper) {
        match (look.page, &moment.model) {
            (Page::Passes, _) => passes::page(&mut paper, moment, look),
            (Page::Sources, _) => sources::page(&mut paper, moment),
            (Page::Help, _) => help::page(&mut paper, moment, colours),
            (_, None) => no_model(&mut paper, moment, look, colours),
            (Page::Map, Some(loaded)) => map_page(&mut paper, moment, loaded, look, colours),
            (Page::Layer, Some(loaded)) => layer::page(&mut paper, moment, loaded, look, colours),
            (Page::Tensor, Some(loaded)) => tensor::page(&mut paper, moment, loaded, look, colours),
        }
    }
    paper.into_buffer()
}

/// Draws the map with all layers, for output that isn't a terminal. Empty rows at the end are
/// removed.
pub(crate) fn printed(moment: &Moment, look: &mut Look, colours: Colours, width: u16) -> Buffer {
    /// Enough rows for the text above and below the map.
    const WORDS: u16 = 50;
    let model = moment.model.as_ref().map(|loaded| loaded.model);
    let rows = model.map_or(0, |model| Layout::rows_needed(model, width, look.halves));
    let mut paper = Paper::new(width, in_window(rows).saturating_add(WORDS));
    match &moment.model {
        Some(loaded) => map_page(&mut paper, moment, loaded, look, colours),
        None => no_model(&mut paper, moment, look, colours),
    }
    let mut picture = paper.into_buffer();
    let is_empty = |row| (0..width).all(|column| picture[(column, row)].symbol() == " ");
    let last = (0..picture.area.height).rev().find(|row| !is_empty(*row));
    picture.resize(Rect::new(0, 0, width, last.map_or(0, |row| row + 1)));
    picture
}

/// Returns whether the window is large enough. If it isn't, this draws a message that says so.
pub(crate) fn has_room(paper: &mut Paper) -> bool {
    let (width, height) = (paper.width(), paper.height());
    let (least_width, least_height) = SMALLEST;
    if width >= least_width && height >= least_height {
        return true;
    }
    let text = format!(
        "The window is too small ({width}x{height}). The map needs {least_width}x{least_height}."
    );
    for (row, line) in (0..height).zip(wrap(&text, width)) {
        paper.text(0, row, &line, PLAIN);
    }
    false
}

fn no_model(paper: &mut Paper, moment: &Moment, look: &Look, colours: Colours) {
    let window = paper.width();
    title(paper, moment, window);
    let below = Below {
        text: Vec::new(),
        legend: Vec::new(),
        sentences: sentences(moment, None),
        hints: hints(moment, look, Vec::new(), colours),
    };
    below.draw(paper, 1, window);
}

/// The lines below the title.
fn head<'a>(
    moment: &'a Moment,
    loaded: &'a Loaded,
    whole: &'a Facts,
    colours: Colours,
    width: u16,
) -> Head<'a> {
    Head {
        loaded,
        machine: moment.start.and_then(|start| start.machine.as_ref()),
        whole,
        colours,
        width,
    }
}

/// Draws the title and the lines below it on the page of a layer or a tensor, at the same position
/// as above the map. Returns the first free row.
pub(crate) fn above_a_part(
    paper: &mut Paper,
    moment: &Moment,
    loaded: &Loaded,
    whole: &Facts,
    colours: Colours,
    width: u16,
) -> u16 {
    let head = head(moment, loaded, whole, colours, width);
    title(paper, moment, width);
    head.draw(paper, 1);
    1 + head.rows()
}

fn map_page(
    paper: &mut Paper,
    moment: &Moment,
    loaded: &Loaded,
    look: &mut Look,
    colours: Colours,
) {
    let window = paper.width();
    let whole = (loaded.facts)(&everything(loaded.model));
    let mut head = head(moment, loaded, &whole, colours, window);
    // The other three rows are the title, the column headings and the key hints.
    let room = paper.height().saturating_sub(head.rows() + 3);
    let mut words = in_window(wrap_all(&notes(moment), window).len());
    // There's no text before the first pass. Its row is used for the message about that.
    let shows_text = loaded.pass.is_some() && text::is_shown(look, moment.sources);
    if words > 0 && shows_text {
        words += 1;
    }
    let rows = Layout::rows(loaded.model, window, room, words, look.halves);
    let layout = look.lay_out(loaded.model, window, rows);
    let seen = Seen::of(loaded, &layout, look.window);
    head.width = layout.columns.width_of_words(window);

    title(paper, moment, head.width);
    head.draw(paper, 1);
    let map = Map {
        model: loaded.model,
        layout: &layout,
        row: 1 + head.rows(),
        chosen: look.chosen,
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
        window: look.window,
    };
    beside.tables(paper);
    let dense = layout.columns.blocks.is_empty();
    // With two layers per row, there's no room for text about each layer.
    if dense && !look.halves {
        beside.layers(paper, Unnamed::of(loaded, &whole), colours);
    }
    let letters = match colours {
        Colours::None => beside.letters(paper),
        Colours::Full | Colours::Of256 | Colours::Of16 => Vec::new(),
    };

    let found = Found {
        whole: &whole,
        unknown_use: &seen.unknown_use,
        counts: look.window,
    };
    let room = paper.height().saturating_sub(map.end() + 1);
    let text = shows_text.then(|| text::below_the_map(moment, loaded, head.width, room));
    let text = text.unwrap_or_default();
    let mut sentences = sentences(moment, Some(found));
    sentences.extend(text.sentence);
    sentences.extend(about_the_model(moment, loaded, &whole, dense));
    sentences.extend(layout.columns.several_in_a_cell());
    let below = Below {
        text: text.lines,
        legend: legend::lines(
            &seen,
            look,
            loaded.window.passes,
            &letters,
            colours,
            window.saturating_sub(1),
            moment.printed,
        ),
        sentences,
        hints: hints(moment, look, layers(&layout, look), colours),
    };
    below.draw(paper, map.end(), head.width);
}

/// Returns hints for the keys that currently do something, starting with the given ones.
pub(crate) fn hints(
    moment: &Moment,
    look: &Look,
    mut hints: Vec<Hint>,
    colours: Colours,
) -> Vec<Hint> {
    if moment.printed {
        return Vec::new();
    }
    let hint = |key, short: &'static str, rank| Hint {
        key,
        short: Cow::Borrowed(short),
        rank,
    };
    let on_map = look.page == Page::Map;
    let model = moment.model.as_ref();
    let has_passes = model.is_some_and(|loaded| loaded.pass.is_some());
    if has_passes {
        let pause = if moment.paused { "resume" } else { "pause" };
        hints.push(hint("space", pause, 1));
        hints.push(hint("←→", "pass", 1));
    }
    if has_passes && on_map {
        let other = if look.window { "this pass" } else { "window" };
        hints.push(hint("w", other, 2));
    }
    if on_map && model.is_some_and(Loaded::has_others) {
        hints.push(hint("m", "next model", 1));
    }
    hints.push(hint("s", "sources", 3));
    if has_passes {
        hints.push(hint("p", "passes", 4));
    }
    let shows_text = text::is_shown(look, moment.sources);
    if has_passes && on_map && (shows_text || text::is_known(moment.sources)) {
        let other = if shows_text { "hide text" } else { "text" };
        hints.push(hint("t", other, 5));
    }
    if on_map && model.is_some() && matches!(colours, Colours::Full | Colours::Of256) {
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
