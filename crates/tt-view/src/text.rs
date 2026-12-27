//! The text below the map: the tokens of the last passes, up to the shown one.

use std::collections::BTreeMap;

use ratatui::style::Style;
use ratatui::text::{Line, Span, StyledGrapheme};
use tt_session::{Pass, PassKind, Source, SourceState};

use crate::Origin;
use crate::canvas::{BOLD, DIM, PLAIN, display_width, truncate};
use crate::frame_data::{FrameData, ShownModel};
use crate::live::ViewSettings;
use crate::state::reason_text;

/// Label in front of the first line. The other lines are indented to match.
const LABEL: &str = "text  ";
/// Maximum number of rows. More context wouldn't help to understand the shown pass.
const MAX_ROWS: u16 = 6;
/// Placeholder for unknown text.
const MISSING_TEXT: &str = "[?]";
/// Shown for a line break in the text, which can be the only character of a pass.
const LINE_BREAK_MARK: char = '¶';
/// Only the end of a long text is laid out. It starts at a prompt or at a pass whose number is a
/// multiple of this, so that the lines keep breaking at the same positions while the text grows.
const BEGINS_AT: u64 = 1024;

/// Shown if some of the passes may have worked on several answers.
const MIXED_TEXT_NOTE: &str =
    "If the engine processes several requests at once, their text is mixed.";

/// Number of passes to request before the shown one. This is enough to fill the rows and to reach a
/// starting point, unless the window is very wide and the tokens are very short.
pub(crate) const PREVIOUS_PASSES: u64 = 2 * BEGINS_AT;

/// Style for the text of the shown pass.
const HIGHLIGHT: Style = BOLD.underlined();

/// Whether to show the text below the map. By default it's shown if it's available, because then
/// the user has asked for it with `--text`.
pub(crate) fn is_shown(settings: &ViewSettings, sources: &BTreeMap<Source, SourceState>) -> bool {
    settings.show_text.unwrap_or_else(|| is_known(sources))
}

pub(crate) fn is_known(sources: &BTreeMap<Source, SourceState>) -> bool {
    sources.get(&Source::Text) == Some(&SourceState::Working)
}

/// The lines to show below the map, and a message if they need an explanation.
#[derive(Default)]
pub(crate) struct Text {
    pub lines: Vec<Line<'static>>,
    pub message: Option<String>,
}

/// Lays out the text in up to a third of the rows below the map. On a screen, the number of lines
/// is the same for every pass, so that nothing below them moves while the text grows.
pub(crate) fn lay_out(frame: &FrameData, shown: &ShownModel, width: u16, room: u16) -> Text {
    let width = width.saturating_sub(display_width(LABEL) + 2);
    let message_line = |message: String| vec![Line::styled(message, PLAIN)];
    let mut message = None;
    let mut lines = match (frame.sources.get(&Source::Text), frame.origin) {
        (Some(SourceState::Working), _) => {
            let rows = usize::from(room.div_ceil(3).min(MAX_ROWS));
            let passes = passes_to_show(shown, usize::from(width) * rows);
            message = mixed_text_note(passes.iter().copied());
            let mut lines = last_lines(&passes, width, rows);
            if !frame.printed {
                lines.resize(rows, Line::default());
            }
            lines
        }
        (Some(SourceState::Unavailable(reason)), _) => {
            message_line(format!("unavailable: {}", reason_text(reason)))
        }
        (Some(SourceState::Off) | None, Origin::Live) => {
            message_line("disabled. Start tensortop with --text to see it.".to_owned())
        }
        (Some(SourceState::Off) | None, Origin::Recording) => {
            message_line("not in this recording. Record with --text to include it.".to_owned())
        }
    };
    let names = std::iter::once(Span::styled(LABEL, DIM));
    let blanks = std::iter::repeat(Span::raw(" ".repeat(LABEL.len())));
    for (line, name) in lines.iter_mut().zip(names.chain(blanks)) {
        line.spans.insert(0, name);
    }
    Text { lines, message }
}

/// Returns a message if one of the passes may contain tokens of several answers, because they can't
/// be told apart. llama.cpp can also guess several tokens of a single answer without a draft model,
/// which looks the same.
// ENGINE(llama.cpp b13710): common/arg.cpp --spec-ngram-mod-n-max
pub(crate) fn mixed_text_note<'a>(mut passes: impl Iterator<Item = &'a Pass>) -> Option<String> {
    let may_be_mixed = |pass: &Pass| {
        let has_several_tokens = pass.tokens > 1 && pass.draft_passes == 0;
        has_several_tokens && pass.kind == PassKind::Generating && pass.text.is_some()
    };
    passes.any(may_be_mixed).then(|| MIXED_TEXT_NOTE.to_owned())
}

/// Returns the text of one pass, cut to this width.
pub(crate) fn pass_text(pass: &Pass, width: u16) -> String {
    let mut paragraph = Paragraph::default();
    let text = pass.text.as_deref().unwrap_or(MISSING_TEXT);
    let characters = text.chars();
    characters
        .filter_map(printable)
        .for_each(|c| paragraph.push(c));
    let letters = paragraph.graphemes().map(|letter| letter.symbol);
    truncate(&letters.collect::<String>(), width)
}

/// Returns the last `rows` lines of the text of these passes.
fn last_lines(passes: &[&Pass], width: u16, rows: usize) -> Vec<Line<'static>> {
    let paragraphs = paragraphs(passes);
    let paragraphs = paragraphs.iter().map(Paragraph::graphemes);
    if rows == 1 {
        // Show the end of the whole text, because the last line may have only just begun.
        return vec![line_tail(&paragraphs.flatten().collect::<Vec<_>>(), width)];
    }
    let lines: Vec<Line> = paragraphs
        .flat_map(|letters| wrap(letters, width))
        .collect();
    let first = lines.len().saturating_sub(rows);
    lines.into_iter().skip(first).collect()
}

/// Returns the passes whose text is laid out, oldest first. They contain at least this many
/// characters, unless there aren't enough passes.
fn passes_to_show<'a>(shown: &ShownModel<'a>, letters: usize) -> Vec<&'a Pass> {
    let mut shown_tokens = 0;
    let mut passes = Vec::new();
    for pass in shown.up_to_shown().rev() {
        passes.push(pass);
        let text = pass.text.as_ref();
        shown_tokens += text.map_or(1, |text| text.chars().count().max(1));
        let can_begin = pass.kind == PassKind::Prompt || pass.number.0 % BEGINS_AT == 0;
        if shown_tokens >= letters && can_begin {
            break;
        }
    }
    passes.reverse();
    passes
}

/// A part of the text without line breaks, except at its end.
#[derive(Default)]
struct Paragraph {
    text: Span<'static>,
    /// Byte offset at which the text of the shown pass starts. `None` if none of it is in this
    /// paragraph.
    highlight_start: Option<usize>,
}

impl Paragraph {
    fn push(&mut self, character: char) {
        self.text.content.to_mut().push(character);
    }

    /// Splits the text into graphemes, so that a letter and its combining marks stay together even
    /// if they come from different passes. Graphemes without a width are dropped, because they are
    /// either invisible or change the direction of the text.
    fn graphemes(&self) -> impl Iterator<Item = StyledGrapheme<'_>> {
        let mut end = 0;
        let letters = self.text.styled_graphemes(PLAIN).map(move |letter| {
            end += letter.symbol.len();
            let is_of_this_pass = self.highlight_start.is_some_and(|begins| end > begins);
            let style = if is_of_this_pass { HIGHLIGHT } else { PLAIN };
            StyledGrapheme { style, ..letter }
        });
        letters.filter(|letter| display_width(letter.symbol) > 0)
    }
}

/// Splits the text of these passes into paragraphs. A new one starts after a line break, and where
/// a prompt follows an answer.
fn paragraphs(passes: &[&Pass]) -> Vec<Paragraph> {
    let mut whole = Vec::new();
    let mut now = Paragraph::default();
    let (mut has_ended, mut unknown) = (false, false);
    let mut previous = None;
    for (index, pass) in (1..).zip(passes) {
        let is_shown = index == passes.len();
        let was_generating = previous == Some(PassKind::Generating);
        has_ended |= was_generating && pass.kind == PassKind::Prompt;
        previous = Some(pass.kind);
        let text = match &pass.text {
            // One placeholder is enough for several passes in a row.
            None if unknown && !is_shown => continue,
            None => MISSING_TEXT,
            Some(text) => text,
        };
        unknown = pass.text.is_none();
        if is_shown {
            now.highlight_start = Some(now.text.content.len());
        }
        for character in text.chars().filter_map(printable) {
            if has_ended && character != LINE_BREAK_MARK {
                whole.push(std::mem::take(&mut now));
                now.highlight_start = is_shown.then_some(0);
                has_ended = false;
            }
            has_ended |= character == LINE_BREAK_MARK;
            now.push(character);
        }
    }
    whole.push(now);
    whole
}

/// Converts a character for display. Returns `None` for control characters, which the terminal
/// would interpret, and for characters that join or modify emoji, because terminals disagree about
/// the width of the result.
fn printable(character: char) -> Option<char> {
    match character {
        '\n' => Some(LINE_BREAK_MARK),
        // Zero-width joiners and variation selectors.
        '\u{200c}' | '\u{200d}' | '\u{fe00}'..='\u{fe0f}' => None,
        '\t' => Some(' '),
        _ if character.is_control() => None,
        _ if character.is_whitespace() => Some(' '),
        _ => Some(character),
    }
}

/// Wraps a paragraph at spaces. A word is only split if it's longer than a line.
fn wrap<'a>(paragraph: impl Iterator<Item = StyledGrapheme<'a>>, width: u16) -> Vec<Line<'static>> {
    let is_blank = |letter: &StyledGrapheme| letter.symbol == " ";
    let mut lines = Vec::new();
    let (mut line, mut taken): (Vec<StyledGrapheme>, u16) = (Vec::new(), 0);
    for letter in paragraph {
        let columns_of = |letter: &StyledGrapheme| display_width(letter.symbol);
        if taken + columns_of(&letter) > width {
            // Move the unfinished word to the next line. A space at the line break is dropped.
            let begins = line.iter().rposition(is_blank).map(|blank| blank + 1);
            let begins = begins.filter(|_| !is_blank(&letter)).unwrap_or(line.len());
            let word = line.split_off(begins);
            lines.push(to_line(&std::mem::replace(&mut line, word)));
            taken = line.iter().map(columns_of).sum();
            if is_blank(&letter) {
                continue;
            }
        }
        taken += columns_of(&letter);
        line.push(letter);
    }
    lines.push(to_line(&line));
    lines
}

/// Returns as much of the end as fits into one line. It starts with an ellipsis if something was
/// cut off.
fn line_tail(letters: &[StyledGrapheme], width: u16) -> Line<'static> {
    let (mut first, mut taken) = (letters.len(), 1);
    for (index, letter) in letters.iter().enumerate().rev() {
        taken += display_width(letter.symbol);
        if taken > width {
            break;
        }
        first = index;
    }
    let mut line = to_line(letters.get(first..).unwrap_or_default());
    if first > 0 {
        line.spans.insert(0, Span::styled("…", DIM));
    }
    line
}

fn to_line(letters: &[StyledGrapheme]) -> Line<'static> {
    let mut spans: Vec<Span<'static>> = Vec::new();
    for letter in letters {
        match spans.last_mut() {
            Some(span) if span.style == letter.style => {
                span.content.to_mut().push_str(letter.symbol);
            }
            _ => spans.push(Span::styled(letter.symbol.to_owned(), letter.style)),
        }
    }
    Line::from(spans)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn paragraph(text: &str) -> Paragraph {
        let mut paragraph = Paragraph::default();
        text.chars()
            .filter_map(printable)
            .for_each(|c| paragraph.push(c));
        paragraph
    }

    fn shown(text: &str) -> String {
        let paragraph = paragraph(text);
        paragraph.graphemes().map(|letter| letter.symbol).collect()
    }

    fn lines(text: &str, width: u16) -> Vec<String> {
        let lines = wrap(paragraph(text).graphemes(), width);
        lines.iter().map(ToString::to_string).collect()
    }

    #[test]
    fn control_characters_are_removed() {
        let commands = "a\u{1b}[31m\u{9b}2Jb\u{7}\u{8}\u{7f}\0";
        assert_eq!(shown(commands), "a[31m2Jb");
        // All Unicode characters, each after a printable one.
        let all: Vec<char> = ('\0'..=char::MAX).collect();
        for some in all.chunks(4096) {
            let text: String = some.iter().flat_map(|c| ['=', *c]).collect();
            let shown = shown(&text);
            // The listed characters change the direction of the text after them.
            let command = |c: char| {
                c.is_control()
                    || matches!(c, '\u{61c}' | '\u{200e}' | '\u{200f}')
                    || matches!(c, '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}')
            };
            assert_eq!(shown.find(command), None, "{shown:?}");
            assert!(shown.matches('=').count() >= some.len(), "{shown:?}");
        }
    }

    #[test]
    fn printable_text_of_all_scripts_is_unchanged() {
        for text in [
            "\"It's 5 \\ 3\", µ ½ €",
            "Zażółć gęślą jaźń",
            "किताब पढ़ना",
            "ภาษาไทย",
            "日本語と中文",
            "עברית العربية",
            "e\u{301}a\u{308}",
            "👍🏽 🦙",
        ] {
            assert_eq!(shown(text), text);
        }
        // Spaces of various widths, a zero-width joiner, and a variation selector that requests a
        // color emoji.
        let blanks = "5\u{a0}km\u{3000}\t👩\u{200d}💻 ❤\u{fe0f}";
        assert_eq!(shown(blanks), "5 km  👩💻 ❤");
        assert_eq!(shown("one\r\ntwo"), "one¶two");
    }

    /// A token can consist of nothing but a combining mark for the letter before it.
    #[test]
    fn combining_mark_joins_the_letter_of_the_previous_pass() {
        let mut paragraph = paragraph("aनe");
        paragraph.highlight_start = Some(paragraph.text.content.len());
        "\u{301}f".chars().for_each(|c| paragraph.push(c));
        let letters: Vec<StyledGrapheme> = paragraph.graphemes().collect();
        let marked = |letter: &&StyledGrapheme| letter.style == HIGHLIGHT;
        let marked: String = letters.iter().filter(marked).map(|l| l.symbol).collect();
        assert_eq!((letters.len(), marked.as_str()), (4, "e\u{301}f"));
    }

    #[test]
    fn lines_break_at_spaces_if_possible() {
        assert_eq!(lines("one two three", 7), ["one two", "three"]);
        assert_eq!(lines("one two three", 8), ["one two ", "three"]);
        assert_eq!(lines("one twothree", 6), ["one ", "twothr", "ee"]);
        assert_eq!(lines("", 6), [""]);
        // Each of these characters is two columns wide.
        assert_eq!(lines("日本語と中文", 5), ["日本", "語と", "中文"]);
    }

    #[test]
    fn truncated_line_starts_with_an_ellipsis() {
        let end = |text: &str, width| {
            let paragraph = paragraph(text);
            let letters: Vec<StyledGrapheme> = paragraph.graphemes().collect();
            line_tail(&letters, width).to_string()
        };
        assert_eq!(end("one two", 8), "one two");
        assert_eq!(end("one two", 7), "…ne two");
        assert_eq!(end("日本語", 6), "…本語");
        assert_eq!(end("", 6), "");
    }
}
