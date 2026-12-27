//! A picture that is being drawn: characters with a style, at a column and a row.

use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};

/// What stands out, such as the state of the engine and the names of keys.
pub(crate) const STRONG: Style = Style::new().add_modifier(Modifier::BOLD);
/// What stands back, such as the words beside a number.
pub(crate) const FAINT: Style = Style::new().add_modifier(Modifier::DIM);
pub(crate) const PLAIN: Style = Style::new();

/// So many blank columns stand between two parts of a line when there is room, and at least.
const GAPS: [u16; 2] = [3, 2];
const LEAST_GAP: u16 = 2;

/// Stands where something would cover something else. A number that is covered in part reads like
/// another number, so neither of the two is shown. The tests look for this sign in every picture.
const COVERED: char = '#';

/// One of several texts that stand side by side in a row.
pub(crate) struct Part {
    stop: Stop,
    /// From the longest to the shortest. One without any characters leaves no gap either.
    forms: Vec<Line<'static>>,
}

/// Where a part stands when there is room.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Stop {
    /// Begins at this column, or further right when the part before it is too long. So a number
    /// keeps its place when the one before it gets a digit more.
    At(u16),
    /// Follows the part before it.
    Next,
    /// Ends one column before the right edge.
    End,
}

impl Part {
    pub(crate) fn at(column: u16, forms: impl IntoIterator<Item = Line<'static>>) -> Part {
        Part {
            stop: Stop::At(column),
            forms: forms.into_iter().collect(),
        }
    }

    pub(crate) fn next(forms: impl IntoIterator<Item = Line<'static>>) -> Part {
        Part {
            stop: Stop::Next,
            forms: forms.into_iter().collect(),
        }
    }

    pub(crate) fn at_end(forms: impl IntoIterator<Item = Line<'static>>) -> Part {
        Part {
            stop: Stop::End,
            forms: forms.into_iter().collect(),
        }
    }
}

/// What does not fit is cut off, so nobody who draws has to look at the edges.
pub(crate) struct Paper(Buffer);

impl Paper {
    pub(crate) fn new(width: u16, height: u16) -> Paper {
        Paper(Buffer::empty(Rect::new(0, 0, width, height)))
    }

    pub(crate) fn width(&self) -> u16 {
        self.0.area.width
    }

    pub(crate) fn height(&self) -> u16 {
        self.0.area.height
    }

    /// Returns the column behind the text.
    pub(crate) fn text(&mut self, column: u16, row: u16, text: &str, style: Style) -> u16 {
        self.line(column, row, &Line::styled(text, style), u16::MAX)
    }

    /// Writes a text so that it ends before this column.
    pub(crate) fn text_before(&mut self, end: u16, row: u16, text: &str, style: Style) {
        self.text(end.saturating_sub(columns(text)), row, text, style);
    }

    /// Writes no more than `width` columns. Returns the column behind the last one.
    pub(crate) fn line(&mut self, column: u16, row: u16, line: &Line, width: u16) -> u16 {
        if column >= self.width() || row >= self.height() {
            return column;
        }
        let width = in_window(line.width()).min(width);
        let columns = column..column.saturating_add(width);
        let taken: Vec<u16> = columns
            .filter(|column| self.is_taken(*column, row))
            .collect();
        let end = self.0.set_line(column, row, line, width).0;
        for column in taken {
            if let Some(cell) = self.0.cell_mut((column, row)) {
                cell.set_char(COVERED);
            }
        }
        end
    }

    pub(crate) fn sign(&mut self, column: u16, row: u16, sign: char, style: Style) {
        let sign = if self.is_taken(column, row) {
            COVERED
        } else {
            sign
        };
        if let Some(cell) = self.0.cell_mut((column, row)) {
            cell.set_char(sign).set_style(style);
        }
    }

    fn is_taken(&self, column: u16, row: u16) -> bool {
        let cell = self.0.cell((column, row));
        cell.is_some_and(|cell| cell.symbol() != " ")
    }

    /// Colours the lower half of a cell whose upper half can belong to something else.
    pub(crate) fn lower_half(&mut self, column: u16, row: u16, colour: Color) {
        if let Some(cell) = self.0.cell_mut((column, row)) {
            if cell.symbol() == "▀" {
                cell.set_bg(colour);
            } else {
                cell.set_char('▄').set_fg(colour);
            }
        }
    }

    /// Writes several parts into the first `width` columns of a row. While they do not fit, the
    /// parts whose places stand in `shorten` take their next shorter form, one after the other. A
    /// part can stand there more than once.
    pub(crate) fn parts(&mut self, row: u16, width: u16, parts: &[Part], shorten: &[usize]) {
        let width = width.min(self.width());
        let mut forms = vec![0; parts.len()];
        let mut shorten = shorten.iter();
        let places = loop {
            let places = GAPS.map(|gap| places(parts, &forms, width, gap));
            if let Some(fits) = places.iter().find(|places| places.fit) {
                break fits.clone();
            }
            let Some(part) = shorten.next() else {
                let [_, tight] = places;
                break tight;
            };
            if let Some(form) = forms.get_mut(*part) {
                *form += 1;
            }
        };
        for ((part, form), column) in parts.iter().zip(forms).zip(&places.columns) {
            // What still does not fit ends before the part at the right edge.
            let end = match part.stop {
                Stop::At(_) | Stop::Next => places.end,
                Stop::End => width,
            };
            self.line(*column, row, part.form(form), end.saturating_sub(*column));
        }
    }

    pub(crate) fn into_buffer(self) -> Buffer {
        self.0
    }
}

impl Part {
    fn form(&self, form: usize) -> &Line<'static> {
        const NOTHING: &Line<'static> = &Line {
            style: Style::new(),
            alignment: None,
            spans: Vec::new(),
        };
        self.forms
            .get(form)
            .or(self.forms.last())
            .unwrap_or(NOTHING)
    }
}

#[derive(Clone, Debug)]
struct Places {
    /// The column of every part.
    columns: Vec<u16>,
    /// Behind the last column that is free for the parts on the left.
    end: u16,
    fit: bool,
}

/// `gap` is that before a part that follows another one.
fn places(parts: &[Part], forms: &[usize], width: u16, gap: u16) -> Places {
    let mut columns = Vec::new();
    let (mut last, mut end) = (None, width);
    for (part, form) in parts.iter().zip(forms) {
        let length = in_window(part.form(*form).width());
        let behind = |gap: u16| last.map_or(1, |last: u16| last.saturating_add(gap));
        let column = match part.stop {
            Stop::At(stop) => stop.max(behind(LEAST_GAP)),
            Stop::Next => behind(gap),
            Stop::End => width.saturating_sub(1).saturating_sub(length),
        };
        columns.push(column);
        match part.stop {
            _ if length == 0 => {}
            Stop::At(_) | Stop::Next => last = Some(column.saturating_add(length)),
            Stop::End => end = column.saturating_sub(LEAST_GAP),
        }
    }
    Places {
        columns,
        end,
        fit: last.is_none_or(|last| last <= end),
    }
}

/// How many columns a text takes.
pub(crate) fn columns(text: &str) -> u16 {
    in_window(Span::raw(text).width())
}

/// A number of columns. What does not fit into any window becomes the widest one.
pub(crate) fn in_window(columns: usize) -> u16 {
    u16::try_from(columns).unwrap_or(u16::MAX)
}

/// The first row of a list that is longer than the room for it. The chosen row stays in the middle,
/// except near the ends of the list.
pub(crate) fn first_row(chosen: usize, rows: usize, room: usize) -> usize {
    let above = chosen.saturating_sub(room / 2);
    above.min(rows.saturating_sub(room))
}

/// The beginning of a text that is too long for its place, with a sign that something is missing.
pub(crate) fn cut(text: &str, width: u16) -> String {
    if columns(text) <= width {
        return text.to_owned();
    }
    let mut short = String::new();
    for character in text.chars() {
        let mut longer = short.clone();
        longer.push(character);
        if columns(&longer) >= width {
            break;
        }
        short = longer;
    }
    short.push('…');
    short
}

/// The lines of a text, none longer than this. A word that is longer has several, because the name of
/// a file can be one word.
pub(crate) fn wrap(text: &str, width: u16) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    for word in text.split(' ') {
        match lines.last_mut() {
            Some(line) if columns(line).saturating_add(1 + columns(word)) <= width => {
                line.push(' ');
                line.push_str(word);
            }
            _ => lines.extend(broken(word, width)),
        }
    }
    lines
}

/// A word in pieces of this width. A recording can hold a word without an end, so it gets only so
/// many lines.
fn broken(word: &str, width: u16) -> Vec<String> {
    const MOST_LINES: u16 = 8;
    let mut lines = vec![String::new()];
    for character in cut(word, width.saturating_mul(MOST_LINES)).chars() {
        if let Some(line) = lines.last_mut() {
            line.push(character);
            // Even in the narrowest place a line has one character, or it would never end.
            let is_too_long = columns(line) > width && line.chars().nth(1).is_some();
            if is_too_long && let Some(character) = line.pop() {
                lines.push(character.to_string());
            }
        }
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    fn drawn(width: u16, parts: &[Part], shorten: &[usize]) -> String {
        let mut paper = Paper::new(width, 1);
        paper.parts(0, width, parts, shorten);
        read(paper)
    }

    fn read(paper: Paper) -> String {
        let cells = paper.into_buffer();
        cells.content.iter().map(|cell| cell.symbol()).collect()
    }

    #[test]
    fn a_number_that_would_cover_another_one_does_not_look_like_a_number() {
        let mut paper = Paper::new(12, 1);
        paper.text(0, 0, "passes 1234", PLAIN);
        paper.text(9, 0, "567", PLAIN);
        paper.sign(0, 0, '1', PLAIN);
        assert_eq!(read(paper), "#asses 12##7");
    }

    #[test]
    fn parts_that_follow_each_other_move_together_when_there_is_no_room() {
        let parts = ["one", "two", "three"].map(|text| Part::next([Line::from(text)]));
        assert_eq!(drawn(18, &parts, &[]), " one   two   three");
        assert_eq!(drawn(17, &parts, &[]), " one  two  three ");
    }

    fn part(column: u16, forms: &[&'static str]) -> Part {
        Part::at(column, forms.iter().copied().map(Line::from))
    }

    #[test]
    fn a_part_that_is_too_long_takes_its_next_form_in_the_given_order() {
        let parts = [
            part(1, &["pass 122"]),
            part(12, &["0.40 s", ""]),
            Part::at_end(["in RAM 2.10 GiB 54 %", "in RAM 54 %"].map(Line::from)),
        ];
        let order = [2, 1];
        assert_eq!(
            drawn(42, &parts, &order),
            " pass 122   0.40 s   in RAM 2.10 GiB 54 % "
        );
        assert_eq!(
            drawn(40, &parts, &order),
            " pass 122   0.40 s          in RAM 54 % "
        );
        assert_eq!(drawn(24, &parts, &order), " pass 122   in RAM 54 % ");
    }

    #[test]
    fn a_long_part_moves_the_next_one_and_keeps_a_gap() {
        let parts = [part(1, &["pass 1234567"]), part(12, &["0.40 s"])];
        assert_eq!(drawn(24, &parts, &[]), " pass 1234567  0.40 s   ");
    }

    #[test]
    fn what_fits_in_no_form_is_cut_before_the_part_at_the_end() {
        let parts = [
            part(1, &["a very long name"]),
            Part::at_end([Line::from("LIVE")]),
        ];
        assert_eq!(drawn(17, &parts, &[]), " a very lo  LIVE ");
    }

    #[test]
    fn a_text_is_cut_and_wrapped_at_its_width() {
        assert_eq!(cut("OLMoE", 5), "OLMoE");
        assert_eq!(cut("OLMoE-1B", 5), "OLMo…");
        assert_eq!(cut("模型模型", 5), "模型…");
        assert_eq!(wrap("one two three", 7), ["one two", "three"]);
        assert_eq!(
            wrap("an extraordinary cat", 4),
            ["an", "extr", "aord", "inar", "y", "cat"]
        );
        assert_eq!(wrap("模型模型", 5), ["模型", "模型"]);
        // The narrowest places have no room for a letter, and a word can be without an end.
        assert_eq!(wrap("ab", 0), ["…"]);
        assert_eq!(wrap("模型", 1), ["模", "型"]);
        let lines = wrap(&"a".repeat(1 << 20), 60);
        assert_eq!((lines.len(), columns(&lines.concat())), (8, 480));
        assert!(lines[7].ends_with('…'));
    }
}
