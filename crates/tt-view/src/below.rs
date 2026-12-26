//! What stands below a map: what the signs mean, sentences about what is shown, and the keys.

use std::borrow::Cow;
use std::cmp::Reverse;

use ratatui::text::{Line, Span};

use crate::layout::{About, Layout};
use crate::paper::{FAINT, PLAIN, Paper, Part, STRONG, in_window, wrap};

/// A key that does something now, and what it does.
pub(crate) struct Hint {
    pub key: &'static str,
    pub short: Cow<'static, str>,
    /// When there is no room for all, the hint with the highest number goes first.
    pub rank: u8,
}

/// The keys that do something in every view.
pub(crate) fn always() -> [Hint; 2] {
    let hint = |key, short| Hint {
        key,
        short: Cow::Borrowed(short),
        rank: 0,
    };
    [hint("?", "help"), hint("q", "quit")]
}

/// Says which layers are drawn, unless all of them are.
pub(crate) fn other_layers(layout: &Layout) -> Option<Hint> {
    let numbers = layout.lines.iter().filter_map(|line| match line.about {
        About::Layer(number) => Some(number),
        About::End | About::Table => None,
    });
    let (first, last) = (numbers.clone().min()?, numbers.max()?);
    (layout.seen.len() < layout.layers).then(|| Hint {
        key: "↑↓",
        short: Cow::Owned(format!("layer {first}-{last} of {}", layout.layers)),
        rank: 2,
    })
}

pub(crate) struct Below {
    /// What the signs and the colours mean, the most important line first.
    pub legend: Vec<Line<'static>>,
    /// The most important first. Each can stand alone.
    pub sentences: Vec<String>,
    pub hints: Vec<Hint>,
}

impl Below {
    /// Fills the rows from this one to the bottom. The keys stand in the last one. A map can leave
    /// room for one line above them, and then a sentence stands in the place of the legend. In a
    /// larger window the legend comes first, so that it keeps its place when sentences come and go.
    pub(crate) fn draw(&self, paper: &mut Paper, row: u16, width: u16) {
        let last = paper.height().saturating_sub(1);
        keys(paper, last, width, &self.hints);
        let room = usize::from(last.saturating_sub(row));
        let (legend, sentences) = self.lines(room, width);
        // When there is room, a blank row keeps the words apart from the map.
        let apart = legend.len() + sentences.len() < room;
        let rows = row + u16::from(apart)..last;
        let sentences = sentences.into_iter().map(Line::from);
        for (row, line) in rows.zip(legend.into_iter().cloned().chain(sentences)) {
            paper.line(1, row, &line, width.saturating_sub(1));
        }
    }

    /// The lines that find room. A sentence stands there as a whole or not at all, except for the
    /// first one.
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

    /// How many rows all of it takes, without the keys.
    pub(crate) fn rows(&self, width: u16) -> usize {
        self.legend.len() + wrap_all(&self.sentences, width).len()
    }
}

/// The end of a page without a map: the keys, and above them what the user has to know wherever they
/// look. Returns the first row that is taken.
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

/// The lines of several sentences. Each begins a new one.
pub(crate) fn wrap_all(sentences: &[String], width: u16) -> Vec<String> {
    let sentences = sentences.iter();
    let lines = sentences.flat_map(|sentence| wrap(sentence, width.saturating_sub(2)));
    lines.collect()
}

/// The names of the keys, as many as there is room for.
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
