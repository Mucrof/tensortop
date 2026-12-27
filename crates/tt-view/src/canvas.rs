//! The canvas that all pages draw on: styled text and symbols at a column and row.

use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};

/// For text that stands out, such as the state of the engine and the names of keys.
pub(crate) const BOLD: Style = Style::new().add_modifier(Modifier::BOLD);
/// For secondary text, such as the label of a number.
pub(crate) const DIM: Style = Style::new().add_modifier(Modifier::DIM);
pub(crate) const PLAIN: Style = Style::new();

/// Blank columns before a part that follows another one: the preferred number, and a smaller one if
/// space is short.
const GAPS: [u16; 2] = [3, 2];
/// Minimum number of blank columns before a part with a fixed column or at the right edge.
const MIN_GAP: u16 = 2;

/// Shown where two texts overlap. A partly covered number would look like a different number, so
/// neither of the two is shown. The tests check that no page contains this character.
const OVERLAP_MARK: char = '#';

/// One of several texts next to each other in a row.
pub(crate) struct Segment {
    position: Position,
    /// From longest to shortest. An empty form doesn't leave a gap.
    variants: Vec<Line<'static>>,
}

/// Position of a part.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Position {
    /// Starts at this column, or further right if the previous part is too long. Because of the
    /// fixed column, a number doesn't move when the one before it gets another digit.
    At(u16),
    /// Follows the previous part.
    Next,
    /// Ends one column before the right edge.
    End,
}

impl Segment {
    pub(crate) fn at(column: u16, variants: impl IntoIterator<Item = Line<'static>>) -> Segment {
        Segment {
            position: Position::At(column),
            variants: variants.into_iter().collect(),
        }
    }

    pub(crate) fn next(variants: impl IntoIterator<Item = Line<'static>>) -> Segment {
        Segment {
            position: Position::Next,
            variants: variants.into_iter().collect(),
        }
    }

    pub(crate) fn at_end(variants: impl IntoIterator<Item = Line<'static>>) -> Segment {
        Segment {
            position: Position::End,
            variants: variants.into_iter().collect(),
        }
    }
}

/// Text outside the canvas is clipped, so callers don't have to check the bounds.
pub(crate) struct Canvas(Buffer);

impl Canvas {
    pub(crate) fn new(width: u16, height: u16) -> Canvas {
        Canvas(Buffer::empty(Rect::new(0, 0, width, height)))
    }

    pub(crate) fn width(&self) -> u16 {
        self.0.area.width
    }

    pub(crate) fn height(&self) -> u16 {
        self.0.area.height
    }

    /// Returns the column after the text.
    pub(crate) fn text(&mut self, column: u16, row: u16, text: &str, style: Style) -> u16 {
        self.line(column, row, &Line::styled(text, style), u16::MAX)
    }

    /// Writes right-aligned text. `end` is the column after its last character.
    pub(crate) fn text_right(&mut self, end: u16, row: u16, text: &str, style: Style) {
        self.text(end.saturating_sub(display_width(text)), row, text, style);
    }

    /// Writes at most `width` columns and returns the column after the last one.
    pub(crate) fn line(&mut self, column: u16, row: u16, line: &Line, width: u16) -> u16 {
        if column >= self.width() || row >= self.height() {
            return column;
        }
        let width = to_column(line.width()).min(width);
        let columns = column..column.saturating_add(width);
        let occupied: Vec<u16> = columns
            .filter(|column| self.is_occupied(*column, row))
            .collect();
        let end = self.0.set_line(column, row, line, width).0;
        for column in occupied {
            if let Some(cell) = self.0.cell_mut((column, row)) {
                cell.set_char(OVERLAP_MARK);
            }
        }
        end
    }

    pub(crate) fn symbol(&mut self, column: u16, row: u16, symbol: char, style: Style) {
        let symbol = if self.is_occupied(column, row) {
            OVERLAP_MARK
        } else {
            symbol
        };
        if let Some(cell) = self.0.cell_mut((column, row)) {
            cell.set_char(symbol).set_style(style);
        }
    }

    fn is_occupied(&self, column: u16, row: u16) -> bool {
        let cell = self.0.cell((column, row));
        cell.is_some_and(|cell| cell.symbol() != " ")
    }

    /// Colors the lower half of a cell and keeps the color of the upper half.
    pub(crate) fn lower_half(&mut self, column: u16, row: u16, color: Color) {
        if let Some(cell) = self.0.cell_mut((column, row)) {
            if cell.symbol() == "▀" {
                cell.set_bg(color);
            } else {
                cell.set_char('▄').set_fg(color);
            }
        }
    }

    /// Writes several parts into the first `width` columns of a row. As long as they don't fit, the
    /// parts listed in `shorten` switch to their next shorter form, one after the other. `shorten`
    /// contains indices into `parts`, and an index can be listed more than once.
    pub(crate) fn segments(&mut self, row: u16, width: u16, parts: &[Segment], shorten: &[usize]) {
        let width = width.min(self.width());
        let mut variants = vec![0; parts.len()];
        let mut shorten = shorten.iter();
        let placements = loop {
            let placements = GAPS.map(|gap| place_segments(parts, &variants, width, gap));
            if let Some(placement) = placements.iter().find(|placements| placements.fit) {
                break placement.clone();
            }
            let Some(part) = shorten.next() else {
                let [_, tightest] = placements;
                break tightest;
            };
            if let Some(form) = variants.get_mut(*part) {
                *form += 1;
            }
        };
        for ((part, form), column) in parts.iter().zip(variants).zip(&placements.columns) {
            // Text that still doesn't fit is cut off before the part at the right edge.
            let end = match part.position {
                Position::At(_) | Position::Next => placements.end,
                Position::End => width,
            };
            self.line(
                *column,
                row,
                part.variant(form),
                end.saturating_sub(*column),
            );
        }
    }

    pub(crate) fn into_buffer(self) -> Buffer {
        self.0
    }
}

impl Segment {
    fn variant(&self, form: usize) -> &Line<'static> {
        const NOTHING: &Line<'static> = &Line {
            style: Style::new(),
            alignment: None,
            spans: Vec::new(),
        };
        self.variants
            .get(form)
            .or(self.variants.last())
            .unwrap_or(NOTHING)
    }
}

#[derive(Clone, Debug)]
struct Placement {
    /// The first column of each part.
    columns: Vec<u16>,
    /// The other parts have to end before this column, because of the part at the right edge.
    end: u16,
    fit: bool,
}

/// `gap` is the number of blank columns before a [`Position::Next`] part.
fn place_segments(parts: &[Segment], variants: &[usize], width: u16, gap: u16) -> Placement {
    let mut columns = Vec::new();
    let (mut last, mut end) = (None, width);
    for (part, form) in parts.iter().zip(variants) {
        let length = to_column(part.variant(*form).width());
        let next_column = |gap: u16| last.map_or(1, |last: u16| last.saturating_add(gap));
        let column = match part.position {
            Position::At(stop) => stop.max(next_column(MIN_GAP)),
            Position::Next => next_column(gap),
            Position::End => width.saturating_sub(1).saturating_sub(length),
        };
        columns.push(column);
        match part.position {
            _ if length == 0 => {}
            Position::At(_) | Position::Next => last = Some(column.saturating_add(length)),
            Position::End => end = column.saturating_sub(MIN_GAP),
        }
    }
    Placement {
        columns,
        end,
        fit: last.is_none_or(|last| last <= end),
    }
}

/// Returns the display width of a text in columns.
pub(crate) fn display_width(text: &str) -> u16 {
    to_column(Span::raw(text).width())
}

/// Converts a number of columns to `u16`. Numbers too large for any window become `u16::MAX`.
pub(crate) fn to_column(columns: usize) -> u16 {
    u16::try_from(columns).unwrap_or(u16::MAX)
}

/// Returns the first visible row of a list with `rows` rows if only `room` of them fit. The
/// selected row stays in the middle, except near the ends of the list.
pub(crate) fn scroll_offset(selected: usize, rows: usize, room: usize) -> usize {
    let above = selected.saturating_sub(room / 2);
    above.min(rows.saturating_sub(room))
}

/// Truncates text that is wider than `width` and adds an ellipsis.
pub(crate) fn truncate(text: &str, width: u16) -> String {
    if display_width(text) <= width {
        return text.to_owned();
    }
    let mut short = String::new();
    for character in text.chars() {
        let mut longer = short.clone();
        longer.push(character);
        if display_width(&longer) >= width {
            break;
        }
        short = longer;
    }
    short.push('…');
    short
}

/// Breaks text into lines of at most `width` columns. Longer words are split, because a file name
/// can be a single word.
pub(crate) fn wrap(text: &str, width: u16) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    for word in text.split(' ') {
        match lines.last_mut() {
            Some(line) if display_width(line).saturating_add(1 + display_width(word)) <= width => {
                line.push(' ');
                line.push_str(word);
            }
            _ => lines.extend(split_word(word, width)),
        }
    }
    lines
}

/// Splits a word into lines of at most `width` columns. The number of lines is limited, because a
/// recording can contain a word of any length.
fn split_word(word: &str, width: u16) -> Vec<String> {
    const MAX_LINES: u16 = 8;
    let mut lines = vec![String::new()];
    for character in truncate(word, width.saturating_mul(MAX_LINES)).chars() {
        if let Some(line) = lines.last_mut() {
            line.push(character);
            // A single character stays on its line even if it's wider than `width`.
            let is_too_long = display_width(line) > width && line.chars().nth(1).is_some();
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

    fn drawn(width: u16, parts: &[Segment], shorten: &[usize]) -> String {
        let mut canvas = Canvas::new(width, 1);
        canvas.segments(0, width, parts, shorten);
        read(canvas)
    }

    fn read(canvas: Canvas) -> String {
        let cells = canvas.into_buffer();
        cells.content.iter().map(|cell| cell.symbol()).collect()
    }

    #[test]
    fn overlapping_text_is_masked() {
        let mut canvas = Canvas::new(12, 1);
        canvas.text(0, 0, "passes 1234", PLAIN);
        canvas.text(9, 0, "567", PLAIN);
        canvas.symbol(0, 0, '1', PLAIN);
        assert_eq!(read(canvas), "#asses 12##7");
    }

    #[test]
    fn gaps_shrink_if_space_is_short() {
        let parts = ["one", "two", "three"].map(|text| Segment::next([Line::from(text)]));
        assert_eq!(drawn(18, &parts, &[]), " one   two   three");
        assert_eq!(drawn(17, &parts, &[]), " one  two  three ");
    }

    fn part(column: u16, variants: &[&'static str]) -> Segment {
        Segment::at(column, variants.iter().copied().map(Line::from))
    }

    #[test]
    fn parts_are_shortened_in_the_given_order() {
        let parts = [
            part(1, &["pass 122"]),
            part(12, &["0.40 s", ""]),
            Segment::at_end(["in RAM 2.10 GiB 54 %", "in RAM 54 %"].map(Line::from)),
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
    fn long_part_pushes_the_next_one_to_the_right() {
        let parts = [part(1, &["pass 1234567"]), part(12, &["0.40 s"])];
        assert_eq!(drawn(24, &parts, &[]), " pass 1234567  0.40 s   ");
    }

    #[test]
    fn text_without_a_shorter_form_is_cut_before_the_last_part() {
        let parts = [
            part(1, &["a very long name"]),
            Segment::at_end([Line::from("LIVE")]),
        ];
        assert_eq!(drawn(17, &parts, &[]), " a very lo  LIVE ");
    }

    #[test]
    fn text_is_cut_and_wrapped_at_the_given_width() {
        assert_eq!(truncate("OLMoE", 5), "OLMoE");
        assert_eq!(truncate("OLMoE-1B", 5), "OLMo…");
        assert_eq!(truncate("模型模型", 5), "模型…");
        assert_eq!(wrap("one two three", 7), ["one two", "three"]);
        assert_eq!(
            wrap("an extraordinary cat", 4),
            ["an", "extr", "aord", "inar", "y", "cat"]
        );
        assert_eq!(wrap("模型模型", 5), ["模型", "模型"]);
        // Not enough room for a single letter, and an extremely long word.
        assert_eq!(wrap("ab", 0), ["…"]);
        assert_eq!(wrap("模型", 1), ["模", "型"]);
        let lines = wrap(&"a".repeat(1 << 20), 60);
        assert_eq!((lines.len(), display_width(&lines.concat())), (8, 480));
        assert!(lines[7].ends_with('…'));
    }
}
