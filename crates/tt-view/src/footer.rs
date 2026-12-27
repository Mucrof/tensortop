//! The area below a map: the legend, messages and key hints.

use std::borrow::Cow;
use std::cmp::Reverse;
use std::iter;

use ratatui::text::{Line, Span};

use crate::canvas::{BOLD, Canvas, DIM, PLAIN, Segment, to_column, wrap};
use crate::layout::{Layout, LineKind};
use crate::live::{Page, ViewSettings};

/// A key that currently does something, and what it does.
pub(crate) struct Hint {
    pub key: &'static str,
    pub short: Cow<'static, str>,
    /// If there isn't room for all hints, the one with the highest rank is dropped first.
    pub rank: u8,
}

/// Returns the hints for the keys that work on every page.
pub(crate) fn common_hints() -> [Hint; 2] {
    let hint = |key, short| Hint {
        key,
        short: Cow::Borrowed(short),
        rank: 0,
    };
    [hint("?", "help"), hint("q", "quit")]
}

/// Returns the hints for selecting and opening a layer on the map. Unless all layers are visible,
/// they include the range that is.
pub(crate) fn layer_hints(layout: &Layout, settings: &ViewSettings) -> Vec<Hint> {
    let numbers = layout.lines.iter().filter_map(|line| match line.kind {
        LineKind::Layer(number) => Some(number),
        LineKind::NonLayer | LineKind::Table => None,
    });
    let short = match numbers.clone().min().zip(numbers.max()) {
        Some((first, last)) if layout.visible.len() < layout.layer_count => {
            Cow::Owned(format!("layer {first}-{last} of {}", layout.layer_count))
        }
        _ => Cow::Borrowed("layer"),
    };
    let mut hints = vec![Hint {
        key: "↑↓",
        short,
        rank: 2,
    }];
    if settings.selected_layer.is_some() {
        hints.push(open_hint());
    }
    hints
}

/// Returns the hints for selecting and opening a tensor of a layer.
pub(crate) fn tensor_hints(settings: &ViewSettings, tensors: usize) -> Vec<Hint> {
    let index = tensors.min(settings.selected_tensor + 1);
    let mut hints = vec![Hint {
        key: "↑↓",
        short: Cow::Owned(format!("tensor {index} of {tensors}")),
        rank: 1,
    }];
    if settings.page == Page::Layer {
        hints.push(open_hint());
    }
    hints.push(Hint {
        key: "esc",
        short: Cow::Borrowed("back"),
        rank: 0,
    });
    hints
}

/// Hint for opening the selected layer or tensor.
fn open_hint() -> Hint {
    Hint {
        key: "enter",
        short: Cow::Borrowed("open"),
        rank: 1,
    }
}

pub(crate) struct Footer {
    /// Text of the last passes, shown above everything else. It has the same height for every pass.
    pub text: Vec<Line<'static>>,
    /// Explains the symbols and colors, the most important line first.
    pub legend: Vec<Line<'static>>,
    /// Messages, the most important one first. Each is understandable on its own.
    pub messages: Vec<String>,
    pub hints: Vec<Hint>,
}

impl Footer {
    /// Fills the rows from `row` to the bottom of the window. The last one is for the key hints. If
    /// there is only one row above it, a message has priority over the legend. Otherwise the legend
    /// comes first, so that it doesn't move when messages appear or disappear.
    pub(crate) fn draw(&self, canvas: &mut Canvas, row: u16, width: u16) {
        let last = canvas.height().saturating_sub(1);
        draw_hints(canvas, last, width, &self.hints);
        let room = usize::from(last.saturating_sub(row)).saturating_sub(self.text.len());
        let (legend, messages) = self.lines(room, width);
        // If there is room, leave an empty row below the map, and another one below the text.
        let left = room - legend.len() - messages.len();
        let rows = row + u16::from(left > 0)..last;
        let blank_row = usize::from(left > 1 && !self.text.is_empty());
        let text = self.text.iter().cloned();
        let lines = text
            .chain(iter::repeat_n(Line::default(), blank_row))
            .chain(legend.into_iter().cloned())
            .chain(messages.into_iter().map(Line::from));
        // The messages are wrapped to `width`, but the legend can be wider than the map.
        for (row, line) in rows.zip(lines) {
            canvas.line(1, row, &line, canvas.width().saturating_sub(1));
        }
    }

    /// Returns the lines of the legend and of the messages that fit into `room` rows. A message is
    /// only cut off if it's the first one. Otherwise it's left out if it doesn't fit completely.
    fn lines(&self, room: usize, width: u16) -> (Vec<&Line<'static>>, Vec<String>) {
        let mut messages = self.messages.iter();
        let mut legend = self.legend.iter();
        let (mut legend_rows, mut message_rows): (Vec<_>, Vec<String>) = (Vec::new(), Vec::new());
        loop {
            let left = room - legend_rows.len() - message_rows.len();
            let message = messages.next();
            let line = legend.next();
            if left == 0 || (message.is_none() && line.is_none()) {
                return (legend_rows, message_rows);
            }
            let message = message.map(|message| wrap(message, width.saturating_sub(2)));
            let message = message.unwrap_or_default();
            if message_rows.is_empty() || message.len() <= left {
                message_rows.extend(message.into_iter().take(left));
            }
            if legend_rows.len() + message_rows.len() < room {
                legend_rows.extend(line);
            }
        }
    }

    /// Returns the number of rows needed for everything except the key hints.
    pub(crate) fn rows(&self, width: u16) -> usize {
        self.text.len() + self.legend.len() + wrap_all(&self.messages, width).len()
    }
}

/// Draws the bottom of a page without a map: the key hints, and above them the messages that belong
/// on every page. Returns the first row that is in use.
pub(crate) fn draw_footer(
    canvas: &mut Canvas,
    notes: &[String],
    width: u16,
    hints: &[Hint],
) -> u16 {
    let last = canvas.height().saturating_sub(1);
    draw_hints(canvas, last, width, hints);
    let lines = wrap_all(notes, width);
    let first = last.saturating_sub(to_column(lines.len()));
    for (row, line) in (first..last).zip(&lines) {
        canvas.text(1, row, line, PLAIN);
    }
    first
}

/// Wraps several messages. Each one starts on a new line.
pub(crate) fn wrap_all(messages: &[String], width: u16) -> Vec<String> {
    let messages = messages.iter();
    let lines = messages.flat_map(|message| wrap(message, width.saturating_sub(2)));
    lines.collect()
}

/// Draws as many key hints as fit into the row.
pub(crate) fn draw_hints(canvas: &mut Canvas, row: u16, width: u16, hints: &[Hint]) {
    let parts: Vec<Segment> = hints
        .iter()
        .map(|hint| {
            let text = Line::from(vec![
                Span::styled(hint.key, BOLD),
                Span::styled(" ", PLAIN),
                Span::styled(hint.short.clone().into_owned(), DIM),
            ]);
            Segment::next([text, Line::default()])
        })
        .collect();
    let mut order: Vec<usize> = (0..hints.len()).collect();
    order.sort_by_key(|index| Reverse(hints.get(*index).map(|hint| hint.rank)));
    canvas.segments(row, width, &parts, &order);
}
