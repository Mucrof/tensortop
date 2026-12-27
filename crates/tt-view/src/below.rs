//! The area below a map: the legend, messages and key hints.

use std::borrow::Cow;
use std::cmp::Reverse;
use std::iter;

use ratatui::text::{Line, Span};

use crate::layout::{About, Layout};
use crate::live::{Look, Page};
use crate::paper::{FAINT, PLAIN, Paper, Part, STRONG, in_window, wrap};

/// A key that currently does something, and what it does.
pub(crate) struct Hint {
    pub key: &'static str,
    pub short: Cow<'static, str>,
    /// If there isn't room for all hints, the one with the highest rank is dropped first.
    pub rank: u8,
}

/// Returns the hints for the keys that work on every page.
pub(crate) fn always() -> [Hint; 2] {
    let hint = |key, short| Hint {
        key,
        short: Cow::Borrowed(short),
        rank: 0,
    };
    [hint("?", "help"), hint("q", "quit")]
}

/// Returns the hints for selecting and opening a layer on the map. Unless all layers are visible,
/// they include the range that is.
pub(crate) fn layers(layout: &Layout, look: &Look) -> Vec<Hint> {
    let numbers = layout.lines.iter().filter_map(|line| match line.about {
        About::Layer(number) => Some(number),
        About::End | About::Table => None,
    });
    let short = match numbers.clone().min().zip(numbers.max()) {
        Some((first, last)) if layout.seen.len() < layout.layers => {
            Cow::Owned(format!("layer {first}-{last} of {}", layout.layers))
        }
        _ => Cow::Borrowed("layer"),
    };
    let mut hints = vec![Hint {
        key: "↑↓",
        short,
        rank: 2,
    }];
    if look.chosen.is_some() {
        hints.push(open());
    }
    hints
}

/// Returns the hints for selecting and opening a tensor of a layer.
pub(crate) fn tensors(look: &Look, tensors: usize) -> Vec<Hint> {
    let place = tensors.min(look.tensor + 1);
    let mut hints = vec![Hint {
        key: "↑↓",
        short: Cow::Owned(format!("tensor {place} of {tensors}")),
        rank: 1,
    }];
    if look.page == Page::Layer {
        hints.push(open());
    }
    hints.push(Hint {
        key: "esc",
        short: Cow::Borrowed("back"),
        rank: 0,
    });
    hints
}

/// Hint for opening the selected layer or tensor.
fn open() -> Hint {
    Hint {
        key: "enter",
        short: Cow::Borrowed("open"),
        rank: 1,
    }
}

pub(crate) struct Below {
    /// Text of the last passes, shown above everything else. It has the same height for every pass.
    pub text: Vec<Line<'static>>,
    /// Explains the symbols and colors, the most important line first.
    pub legend: Vec<Line<'static>>,
    /// Messages, the most important one first. Each is understandable on its own.
    pub sentences: Vec<String>,
    pub hints: Vec<Hint>,
}

impl Below {
    /// Fills the rows from `row` to the bottom of the window. The last one is for the key hints. If
    /// there is only one row above it, a message has priority over the legend. Otherwise the legend
    /// comes first, so that it doesn't move when messages appear or disappear.
    pub(crate) fn draw(&self, paper: &mut Paper, row: u16, width: u16) {
        let last = paper.height().saturating_sub(1);
        keys(paper, last, width, &self.hints);
        let room = usize::from(last.saturating_sub(row)).saturating_sub(self.text.len());
        let (legend, sentences) = self.lines(room, width);
        // If there is room, leave an empty row below the map, and another one below the text.
        let left = room - legend.len() - sentences.len();
        let rows = row + u16::from(left > 0)..last;
        let below_the_text = usize::from(left > 1 && !self.text.is_empty());
        let text = self.text.iter().cloned();
        let lines = text
            .chain(iter::repeat_n(Line::default(), below_the_text))
            .chain(legend.into_iter().cloned())
            .chain(sentences.into_iter().map(Line::from));
        // The messages are wrapped to `width`, but the legend can be wider than the map.
        for (row, line) in rows.zip(lines) {
            paper.line(1, row, &line, paper.width().saturating_sub(1));
        }
    }

    /// Returns the lines of the legend and of the messages that fit into `room` rows. A message is
    /// only cut off if it's the first one. Otherwise it's left out if it doesn't fit completely.
    fn lines(&self, room: usize, width: u16) -> (Vec<&Line<'static>>, Vec<String>) {
        let mut sentences = self.sentences.iter();
        let mut legend = self.legend.iter();
        let (mut signs, mut said): (Vec<_>, Vec<String>) = (Vec::new(), Vec::new());
        loop {
            let left = room - signs.len() - said.len();
            let sentence = sentences.next();
            let line = legend.next();
            if left == 0 || (sentence.is_none() && line.is_none()) {
                return (signs, said);
            }
            let sentence = sentence.map(|sentence| wrap(sentence, width.saturating_sub(2)));
            let sentence = sentence.unwrap_or_default();
            if said.is_empty() || sentence.len() <= left {
                said.extend(sentence.into_iter().take(left));
            }
            if signs.len() + said.len() < room {
                signs.extend(line);
            }
        }
    }

    /// Returns the number of rows needed for everything except the key hints.
    pub(crate) fn rows(&self, width: u16) -> usize {
        self.text.len() + self.legend.len() + wrap_all(&self.sentences, width).len()
    }
}

/// Draws the bottom of a page without a map: the key hints, and above them the messages that belong
/// on every page. Returns the first row that is in use.
pub(crate) fn end_of_page(paper: &mut Paper, notes: &[String], width: u16, hints: &[Hint]) -> u16 {
    let last = paper.height().saturating_sub(1);
    keys(paper, last, width, hints);
    let lines = wrap_all(notes, width);
    let first = last.saturating_sub(in_window(lines.len()));
    for (row, line) in (first..last).zip(&lines) {
        paper.text(1, row, line, PLAIN);
    }
    first
}

/// Wraps several messages. Each one starts on a new line.
pub(crate) fn wrap_all(sentences: &[String], width: u16) -> Vec<String> {
    let sentences = sentences.iter();
    let lines = sentences.flat_map(|sentence| wrap(sentence, width.saturating_sub(2)));
    lines.collect()
}

/// Draws as many key hints as fit into the row.
pub(crate) fn keys(paper: &mut Paper, row: u16, width: u16, hints: &[Hint]) {
    let parts: Vec<Part> = hints
        .iter()
        .map(|hint| {
            let text = Line::from(vec![
                Span::styled(hint.key, STRONG),
                Span::styled(" ", PLAIN),
                Span::styled(hint.short.clone().into_owned(), FAINT),
            ]);
            Part::next([text, Line::default()])
        })
        .collect();
    let mut order: Vec<usize> = (0..hints.len()).collect();
    order.sort_by_key(|no| Reverse(hints.get(*no).map(|hint| hint.rank)));
    paper.parts(row, width, &parts, &order);
}
