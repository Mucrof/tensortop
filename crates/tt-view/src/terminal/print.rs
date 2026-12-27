//! Prints a picture as text, for a file or a pipe.

use std::io::{self, Write};

use ratatui::backend::IntoCrossterm;
use ratatui::buffer::{Buffer, Cell, CellWidth};
use ratatui::crossterm::queue;
use ratatui::crossterm::style::{
    Attribute, Colors, Print, ResetColor, SetAttribute, SetColors, force_color_output,
};
use ratatui::style::{Color, Modifier};

use crate::Colours;

/// The text attributes that are kept in printed output.
const MODIFIERS: [(Modifier, Attribute); 4] = [
    (Modifier::BOLD, Attribute::Bold),
    (Modifier::DIM, Attribute::Dim),
    (Modifier::UNDERLINED, Attribute::Underlined),
    (Modifier::REVERSED, Attribute::Reverse),
];

type Look = (Color, Color, Modifier);
const PLAIN: Look = (Color::Reset, Color::Reset, Modifier::empty());

/// Prints a picture line by line, without trailing spaces and without empty lines at the end.
pub fn print(picture: &Buffer, colours: Colours, out: &mut impl Write) -> io::Result<()> {
    // The caller has already taken NO_COLOR into account. Without this, crossterm would check it
    // again.
    force_color_output(true);
    let width = usize::from(picture.area.width).max(1);
    let rows: Vec<&[Cell]> = picture.content().chunks(width).map(written).collect();
    let last = rows.iter().rposition(|row| !row.is_empty());
    for row in rows.iter().take(last.map_or(0, |last| last + 1)) {
        print_row(row, colours, out)?;
        writeln!(out)?;
    }
    Ok(())
}

/// Returns the row without its trailing spaces. Styled ones are kept.
fn written(row: &[Cell]) -> &[Cell] {
    let blank = |cell: &Cell| cell.symbol() == " " && look(cell) == PLAIN;
    let end = row.iter().rposition(|cell| !blank(cell));
    row.get(..end.map_or(0, |end| end + 1)).unwrap_or(row)
}

fn look(cell: &Cell) -> Look {
    (cell.fg, cell.bg, cell.modifier)
}

fn print_row(row: &[Cell], colours: Colours, out: &mut impl Write) -> io::Result<()> {
    let mut before = PLAIN;
    let mut covered = 0;
    for cell in row {
        // Skip the cells that a wide character covers.
        if covered > 0 {
            covered -= 1;
            continue;
        }
        covered = cell.cell_width().saturating_sub(1);
        let now = look(cell);
        if colours != Colours::None && now != before {
            let (front, back, modifier) = now;
            // Attributes can only be reset all at once, and that also resets the colors.
            queue!(out, SetAttribute(Attribute::Reset))?;
            for (flag, attribute) in MODIFIERS {
                if modifier.contains(flag) {
                    queue!(out, SetAttribute(attribute))?;
                }
            }
            let colours = Colors::new(front.into_crossterm(), back.into_crossterm());
            queue!(out, SetColors(colours))?;
            before = now;
        }
        queue!(out, Print(cell.symbol()))?;
    }
    if before != PLAIN {
        queue!(out, SetAttribute(Attribute::Reset), ResetColor)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use ratatui::layout::Rect;
    use ratatui::style::Style;

    use super::*;

    fn printed(picture: &Buffer, colours: Colours) -> String {
        let mut out = Vec::new();
        print(picture, colours, &mut out).unwrap();
        String::from_utf8(out).unwrap()
    }

    fn picture() -> Buffer {
        let mut picture = Buffer::empty(Rect::new(0, 0, 12, 5));
        let bright = Style::new().fg(Color::Rgb(1, 2, 3)).bold();
        picture.set_string(1, 0, "one", bright);
        picture.set_string(4, 0, " token", Style::new());
        picture.set_string(0, 2, "模型 x", Style::new());
        picture
    }

    #[test]
    fn picture_without_colors_is_plain_text() {
        assert_eq!(printed(&picture(), Colours::None), " one token\n\n模型 x\n");
    }

    #[test]
    fn style_is_reset_before_the_next_one() {
        let reset = "\u{1b}[0m";
        let bright = "\u{1b}[1m\u{1b}[38;2;1;2;3;49m";
        let plain = "\u{1b}[39;49m";
        assert_eq!(
            printed(&picture(), Colours::Full),
            format!(" {reset}{bright}one{reset}{plain} token\n\n模型 x\n")
        );
    }

    #[test]
    fn colors_are_reset_at_the_end_of_a_line() {
        let mut picture = Buffer::empty(Rect::new(0, 0, 2, 2));
        picture.set_string(0, 0, "ab", Style::new().fg(Color::Indexed(33)));
        picture.set_string(0, 1, "cd", Style::new());
        let printed = printed(&picture, Colours::Of256);
        assert!(printed.starts_with("\u{1b}[0m\u{1b}[38;5;33;49mab\u{1b}[0m"));
        assert!(printed.ends_with("m\ncd\n"));
    }

    #[test]
    fn trailing_spaces_with_a_background_are_kept() {
        let mut picture = Buffer::empty(Rect::new(0, 0, 3, 1));
        picture.set_string(1, 0, " ", Style::new().bg(Color::Indexed(33)));
        assert_eq!(printed(&picture, Colours::None), "  \n");
    }
}
