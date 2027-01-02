//! Draws the pages about a running model. The main one is the map, which shows a single pass or the
//! last passes together.

use std::borrow::Cow;
use std::collections::BTreeSet;

use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use tt_model::{Model, TensorId};
use tt_session::Stats;

use crate::canvas::{Canvas, PLAIN, to_column, wrap};
use crate::footer::{Footer, Hint, common_hints, layer_hints, wrap_all};
use crate::frame_data::{FrameData, ShownModel, all_tensors};
use crate::header::{Header, draw_title};
use crate::layout::{Layout, line_count, tensors_at};
use crate::map::Map;
use crate::map_cells::MapCells;
use crate::map_text::{MapText, UnknownLocation};
use crate::state::{
    PageFindings, common_messages, model_messages, page_messages, passes_are_unavailable,
};
use crate::symbols::Symbol;
use crate::{ColorSupport, Key, help, layer, legend, passes, sources, tensor, text};

/// View settings that are kept from one picture to the next.
#[derive(Clone, Default, Debug)]
pub struct ViewSettings {
    pub page: Page,
    /// Show the last passes together instead of a single one.
    pub window: bool,
    /// Draw two layers per row.
    pub half_rows: bool,
    /// Whether to show the text below the map. `None` until the user decides. The text is then
    /// shown if it's available.
    pub show_text: Option<bool>,
    /// Index of the layer at the top of the map. Updated when a picture is drawn, because the map
    /// may have to scroll.
    pub first_layer: usize,
    /// Index of the selected layer. The entry after the last layer is for the tensors outside of
    /// the layers. `None` until the user selects something.
    pub selected_layer: Option<usize>,
    /// Index of the selected tensor in the list of its layer.
    pub selected_tensor: usize,
    /// The page to return to when a page such as the help is closed.
    previous_page: Page,
    /// The symbols that have been on the map so far. The legend lists all of them, so that it
    /// doesn't change with every pass.
    pub(crate) shown_symbols: BTreeSet<Symbol>,
}

impl ViewSettings {
    /// Opens a page, or closes it if it's already open.
    pub(crate) fn toggle_page(&mut self, page: Page) {
        if self.page == page {
            self.page = self.previous_page;
            return;
        }
        if matches!(self.page, Page::Map | Page::Layer | Page::Tensor) {
            self.previous_page = self.page;
        }
        self.page = page;
    }

    /// Handles the keys that select a layer or a tensor, open it, and go back. The number of layers
    /// and tensors isn't known here, so the selection can end up past the last one. Drawing the
    /// next picture corrects that.
    pub(crate) fn navigate(&mut self, key: Key) {
        let new_index = |index: usize| match key {
            Key::Up => index.saturating_sub(1),
            _ => index.saturating_add(1),
        };
        match (self.page, key) {
            // The first press selects the top layer, further ones move the selection.
            (Page::Map, Key::Up | Key::Down) => {
                self.selected_layer = Some(self.selected_layer.map_or(self.first_layer, new_index));
            }
            (Page::Map, Key::Enter) => {
                self.selected_layer = self.selected_layer.or(Some(self.first_layer));
                self.page = Page::Layer;
            }
            (Page::Map, Key::Escape) => self.selected_layer = None,
            (Page::Layer | Page::Tensor, Key::Up | Key::Down) => {
                self.selected_tensor = new_index(self.selected_tensor)
            }
            (Page::Layer, Key::Enter) => self.page = Page::Tensor,
            (Page::Layer, Key::Escape) => self.page = Page::Map,
            (Page::Tensor, Key::Escape) => self.page = Page::Layer,
            (Page::Passes | Page::Sources | Page::Help, Key::Enter | Key::Escape) => {
                self.page = self.previous_page;
            }
            _ => {}
        }
    }

    /// Lays out the map, and scrolls just far enough to show the selected layer.
    pub(crate) fn layout(&mut self, model: &Model, width: u16, rows: u16) -> Layout {
        self.selected_layer = self
            .selected_layer
            .map(|selected| selected.min(last_index(line_count(model))));
        let from = |top| Layout::new(model, width, rows, top, self.half_rows);
        let mut layout = from(self.first_layer);
        // The tensors outside of the layers are always visible.
        let layer = self
            .selected_layer
            .filter(|selected| *selected < layout.layer_count);
        if let Some(selected) = layer.filter(|selected| !layout.visible.contains(selected)) {
            let last_start = (selected + 1).saturating_sub(layout.visible.len());
            let above = selected < layout.visible.start;
            layout = from(if above { selected } else { last_start });
        }
        self.first_layer = layout.visible.start;
        layout
    }

    /// Returns the index of the open layer, and its tensors.
    pub(crate) fn open_layer(&mut self, model: &Model) -> (usize, Vec<TensorId>) {
        let index = self
            .selected_layer
            .unwrap_or(self.first_layer)
            .min(last_index(line_count(model)));
        let tensors = tensors_at(model, index);
        self.selected_tensor = self.selected_tensor.min(last_index(tensors.len()));
        (index, tensors)
    }

    pub(crate) fn reset_map(&mut self) {
        self.first_layer = 0;
        self.selected_layer = None;
        self.selected_tensor = 0;
        self.shown_symbols.clear();
    }
}

/// Returns the last index of a list with this length.
fn last_index(count: usize) -> usize {
    count.saturating_sub(1)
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
pub(crate) const MIN_SIZE: (u16, u16) = (80, 24);

/// Draws one picture. The same arguments always produce the same picture.
pub fn draw(
    frame: &FrameData,
    settings: &mut ViewSettings,
    colors: ColorSupport,
    width: u16,
    height: u16,
) -> Buffer {
    let mut canvas = Canvas::new(width, height);
    if is_large_enough(&mut canvas) {
        match (settings.page, &frame.model) {
            (Page::Passes, _) => passes::draw_page(&mut canvas, frame, settings),
            (Page::Sources, _) => sources::draw_page(&mut canvas, frame),
            (Page::Help, _) => help::draw(&mut canvas, frame, colors),
            (_, None) => draw_without_model(&mut canvas, frame, settings, colors),
            (Page::Map, Some(shown)) => draw_map_page(&mut canvas, frame, shown, settings, colors),
            (Page::Layer, Some(shown)) => {
                layer::draw_page(&mut canvas, frame, shown, settings, colors)
            }
            (Page::Tensor, Some(shown)) => {
                tensor::draw_page(&mut canvas, frame, shown, settings, colors)
            }
        }
    }
    canvas.into_buffer()
}

/// Draws the map with all layers, for output that isn't a terminal. Empty rows at the end are
/// removed.
pub(crate) fn draw_full(
    frame: &FrameData,
    settings: &mut ViewSettings,
    colors: ColorSupport,
    width: u16,
) -> Buffer {
    /// Enough rows for the text above and below the map.
    const TEXT_ROWS: u16 = 50;
    let model = frame.model.as_ref().map(|shown| shown.model);
    let rows = model.map_or(0, |model| {
        Layout::rows_needed(model, width, settings.half_rows)
    });
    let mut canvas = Canvas::new(width, to_column(rows).saturating_add(TEXT_ROWS));
    match &frame.model {
        Some(shown) => draw_map_page(&mut canvas, frame, shown, settings, colors),
        None => draw_without_model(&mut canvas, frame, settings, colors),
    }
    let mut picture = canvas.into_buffer();
    let is_empty = |row| (0..width).all(|column| picture[(column, row)].symbol() == " ");
    let last = (0..picture.area.height).rev().find(|row| !is_empty(*row));
    picture.resize(Rect::new(0, 0, width, last.map_or(0, |row| row + 1)));
    picture
}

/// Returns whether the window is large enough. If it isn't, this draws a message that says so.
pub(crate) fn is_large_enough(canvas: &mut Canvas) -> bool {
    let (width, height) = (canvas.width(), canvas.height());
    let (least_width, least_height) = MIN_SIZE;
    if width >= least_width && height >= least_height {
        return true;
    }
    let text = format!(
        "The window is too small ({width}x{height}). The map needs {least_width}x{least_height}."
    );
    for (row, line) in (0..height).zip(wrap(&text, width)) {
        canvas.text(0, row, &line, PLAIN);
    }
    false
}

fn draw_without_model(
    canvas: &mut Canvas,
    frame: &FrameData,
    settings: &ViewSettings,
    colors: ColorSupport,
) {
    let window = canvas.width();
    draw_title(canvas, frame, window);
    let footer = Footer {
        text: Vec::new(),
        legend: Vec::new(),
        messages: page_messages(frame, None),
        hints: hints(frame, settings, Vec::new(), colors),
    };
    footer.draw(canvas, 1, window);
}

/// The lines below the title.
fn header<'a>(
    frame: &'a FrameData,
    shown: &'a ShownModel,
    total: &'a Stats,
    colors: ColorSupport,
    width: u16,
) -> Header<'a> {
    Header {
        shown,
        machine: frame.start.and_then(|start| start.machine.as_ref()),
        passes_unavailable: passes_are_unavailable(frame),
        total,
        colors,
        width,
    }
}

/// Draws the title and the lines below it on the page of a layer or a tensor, at the same position
/// as above the map. Returns the first free row.
pub(crate) fn draw_detail_header(
    canvas: &mut Canvas,
    frame: &FrameData,
    shown: &ShownModel,
    total: &Stats,
    colors: ColorSupport,
    width: u16,
) -> u16 {
    let head = header(frame, shown, total, colors, width);
    draw_title(canvas, frame, width);
    head.draw(canvas, 1);
    1 + head.rows()
}

fn draw_map_page(
    canvas: &mut Canvas,
    frame: &FrameData,
    shown: &ShownModel,
    settings: &mut ViewSettings,
    colors: ColorSupport,
) {
    let window = canvas.width();
    let total = (shown.stats)(&all_tensors(shown.model));
    let mut head = header(frame, shown, &total, colors, window);
    // The other three rows are the title, the column headings and the key hints.
    let room = canvas.height().saturating_sub(head.rows() + 3);
    let mut text_rows = to_column(wrap_all(&common_messages(frame), window).len());
    // There's no text before the first pass. Its row is used for the message about that.
    let has_text = shown.pass.is_some() && shown.has_text();
    let shows_text = has_text && text::is_shown(settings, frame.sources);
    if text_rows > 0 && shows_text {
        text_rows += 1;
    }
    let rows = Layout::rows(shown.model, window, room, text_rows, settings.half_rows);
    let layout = settings.layout(shown.model, window, rows);
    let shows_window = settings.window && shown.pass.is_some();
    let cells = MapCells::new(shown, &layout, shows_window);
    head.width = layout.columns.text_width(window);

    draw_title(canvas, frame, head.width);
    head.draw(canvas, 1);
    let map = Map {
        model: shown.model,
        layout: &layout,
        row: 1 + head.rows(),
        selected: settings.selected_layer,
    };
    map.draw_frame(canvas);
    if settings.half_rows {
        map.draw_half_rows(canvas, |line, cell| cells.color(line, cell, colors));
    } else {
        map.draw_symbols(canvas, |line, cell| cells.symbol(line, cell, colors));
        settings.shown_symbols.extend(cells.symbols());
    }
    let map_text = MapText {
        shown,
        map: &map,
        window: shows_window,
    };
    map_text.draw_tables(canvas);
    // With two layers per row, there's no room for text about each layer.
    if let Some(column) = layout.columns.text.filter(|_| !settings.half_rows) {
        let unnamed = UnknownLocation::new(frame, shown, &total);
        map_text.draw_layers(canvas, column, unnamed, colors);
    }
    let letters = match colors {
        ColorSupport::None => map_text.draw_letters(canvas),
        ColorSupport::Full | ColorSupport::Ansi256 | ColorSupport::Ansi16 => Vec::new(),
    };

    let findings = PageFindings {
        total: &total,
        unknown_reasons: &cells.unknown_reasons,
        shows_use_counts: shows_window,
    };
    let room = canvas.height().saturating_sub(map.end() + 1);
    let text = shows_text.then(|| text::lay_out(frame, shown, head.width, room));
    let text = text.unwrap_or_default();
    let mut messages = page_messages(frame, Some(findings));
    messages.extend(text.message);
    let is_dense = layout.columns.blocks.is_empty();
    messages.extend(model_messages(frame, shown, &total, is_dense));
    messages.extend(layout.columns.experts_per_cell_note(shown.model));
    let footer = Footer {
        text: text.lines,
        legend: legend::lines(
            &cells,
            settings,
            shown.window.passes,
            &letters,
            colors,
            window.saturating_sub(1),
            frame.printed,
        ),
        messages,
        hints: hints(frame, settings, layer_hints(&layout, settings), colors),
    };
    footer.draw(canvas, map.end(), head.width);
}

/// Returns hints for the keys that currently do something, starting with the given ones.
pub(crate) fn hints(
    frame: &FrameData,
    settings: &ViewSettings,
    mut hints: Vec<Hint>,
    colors: ColorSupport,
) -> Vec<Hint> {
    if frame.printed {
        return Vec::new();
    }
    let hint = |key, short: &'static str, rank| Hint {
        key,
        short: Cow::Borrowed(short),
        rank,
    };
    let on_map = settings.page == Page::Map;
    let model = frame.model.as_ref();
    let has_passes = model.is_some_and(|shown| shown.pass.is_some());
    if has_passes {
        let pause = if frame.paused { "resume" } else { "pause" };
        hints.push(hint("space", pause, 1));
        hints.push(hint("←→", "pass", 1));
    }
    if has_passes && on_map {
        let other = if settings.window {
            "this pass"
        } else {
            "window"
        };
        hints.push(hint("w", other, 2));
    }
    if on_map && model.is_some_and(ShownModel::has_others) {
        hints.push(hint("m", "next model", 1));
    }
    hints.push(hint("s", "sources", 3));
    if has_passes {
        hints.push(hint("p", "passes", 4));
    }
    let shows_text = text::is_shown(settings, frame.sources);
    let has_text = has_passes && model.is_some_and(ShownModel::has_text);
    if has_text && on_map && (shows_text || text::is_known(frame.sources)) {
        let other = if shows_text { "hide text" } else { "text" };
        hints.push(hint("t", other, 5));
    }
    if on_map && model.is_some() && matches!(colors, ColorSupport::Full | ColorSupport::Ansi256) {
        let other = if settings.half_rows {
            "full height"
        } else {
            "half height"
        };
        hints.push(hint("h", other, 6));
    }
    hints.extend(common_hints());
    hints
}
