//! The text below the map: the tokens of the last passes, up to the shown one.

use std::collections::BTreeMap;

use ratatui::style::Style;
use ratatui::text::{Line, Span, StyledGrapheme};
use tt_session::{Pass, PassKind, Source, SourceState};

use crate::Origin;
use crate::live::Look;
use crate::moment::{Loaded, Moment};
use crate::paper::{FAINT, PLAIN, STRONG, columns, cut};
use crate::state::why;

/// Label in front of the first line. The other lines are indented to match.
const NAME: &str = "text  ";
/// Maximum number of rows. More context wouldn't help to understand the shown pass.
const ROWS_MOST: u16 = 6;
/// Placeholder for unknown text.
const NOT_KNOWN: &str = "[?]";
/// Shown for a line break in the text, which can be the only character of a pass.
const LINE_END: char = '¶';
/// Only the end of a long text is laid out. It starts at a prompt or at a pass whose number is a
/// multiple of this, so that the lines keep breaking at the same positions while the text grows.
const BEGINS_AT: u64 = 1024;

/// Shown if some of the passes may have worked on several answers.
const MIXED: &str = "If the engine processes several requests at once, their text is mixed.";

/// Number of passes to request before the shown one. This is enough to fill the rows and to reach a
/// starting point, unless the window is very wide and the tokens are very short.
pub(crate) const PASSES_BEFORE: u64 = 2 * BEGINS_AT;

/// Style for the text of the shown pass.
const OF_THIS_PASS: Style = STRONG.underlined();

/// Whether to show the text below the map. By default it's shown if it's available, because then
/// the user has asked for it with `--text`.
pub(crate) fn is_shown(look: &Look, sources: &BTreeMap<Source, SourceState>) -> bool {
    look.text.unwrap_or_else(|| is_known(sources))
}

pub(crate) fn is_known(sources: &BTreeMap<Source, SourceState>) -> bool {
    sources.get(&Source::Text) == Some(&SourceState::Working)
}

/// The lines to show below the map, and a message if they need an explanation.
#[derive(Default)]
pub(crate) struct Text {
    pub lines: Vec<Line<'static>>,
    pub sentence: Option<String>,
}

/// Lays out the text in up to a third of the rows below the map. On a screen, the number of lines
/// is the same for every pass, so that nothing below them moves while the text grows.
pub(crate) fn below_the_map(moment: &Moment, loaded: &Loaded, width: u16, room: u16) -> Text {
    let width = width.saturating_sub(columns(NAME) + 2);
    let said = |sentence: String| vec![Line::styled(sentence, PLAIN)];
    let mut sentence = None;
    let mut lines = match (moment.sources.get(&Source::Text), moment.origin) {
        (Some(SourceState::Working), _) => {
            let rows = usize::from(room.div_ceil(3).min(ROWS_MOST));
            let passes = together(loaded, usize::from(width) * rows);
            sentence = mixed(passes.iter().copied());
            let mut lines = end_of_text(&passes, width, rows);
            if !moment.printed {
                lines.resize(rows, Line::default());
            }
            lines
        }
        (Some(SourceState::Missing(reason)), _) => said(format!("unavailable: {}", why(reason))),
        (Some(SourceState::Off) | None, Origin::Live) => {
            said("disabled. Start tensortop with --text to see it.".to_owned())
        }
        (Some(SourceState::Off) | None, Origin::Recording) => {
            said("not in this recording. Record with --text to include it.".to_owned())
        }
    };
    let names = std::iter::once(Span::styled(NAME, FAINT));
    let blanks = std::iter::repeat(Span::raw(" ".repeat(NAME.len())));
    for (line, name) in lines.iter_mut().zip(names.chain(blanks)) {
        line.spans.insert(0, name);
    }
    Text { lines, sentence }
}

/// Returns a message if one of the passes may contain tokens of several answers, because they can't
/// be told apart. llama.cpp can also guess several tokens of a single answer without a draft model,
/// which looks the same.
// ENGINE(llama.cpp b13710): common/arg.cpp --spec-ngram-mod-n-max
pub(crate) fn mixed<'a>(mut passes: impl Iterator<Item = &'a Pass>) -> Option<String> {
    let can_be = |pass: &Pass| {
        let several = pass.tokens > 1 && pass.helpers == 0;
        several && pass.kind == PassKind::Generating && pass.text.is_some()
    };
    passes.any(can_be).then(|| MIXED.to_owned())
}

/// Returns the text of one pass, cut to this width.
pub(crate) fn of_pass(pass: &Pass, width: u16) -> String {
    let mut words = Paragraph::default();
    let text = pass.text.as_deref().unwrap_or(NOT_KNOWN);
    let characters = text.chars();
    characters.filter_map(of_text).for_each(|c| words.push(c));
    let letters = words.letters().map(|letter| letter.symbol);
    cut(&letters.collect::<String>(), width)
}

/// Returns the last `rows` lines of the text of these passes.
fn end_of_text(passes: &[&Pass], width: u16, rows: usize) -> Vec<Line<'static>> {
    let paragraphs = paragraphs(passes);
    let paragraphs = paragraphs.iter().map(Paragraph::letters);
    if rows == 1 {
        // Show the end of the whole text, because the last line may have only just begun.
        return vec![end_of_line(
            &paragraphs.flatten().collect::<Vec<_>>(),
            width,
        )];
    }
    let lines: Vec<Line> = paragraphs
        .flat_map(|letters| broken(letters, width))
        .collect();
    let first = lines.len().saturating_sub(rows);
    lines.into_iter().skip(first).collect()
}

/// Returns the passes whose text is laid out, oldest first. They contain at least this many
/// characters, unless there aren't enough passes.
fn together<'a>(loaded: &Loaded<'a>, letters: usize) -> Vec<&'a Pass> {
    let mut got = 0;
    let mut passes = Vec::new();
    for pass in loaded.up_to_this().rev() {
        passes.push(pass);
        let text = pass.text.as_ref();
        got += text.map_or(1, |text| text.chars().count().max(1));
        let can_begin = pass.kind == PassKind::Prompt || pass.no.0 % BEGINS_AT == 0;
        if got >= letters && can_begin {
            break;
        }
    }
    passes.reverse();
    passes
}

/// A part of the text without line breaks, except at its end.
#[derive(Default)]
struct Paragraph {
    words: Span<'static>,
    /// Byte offset at which the text of the shown pass starts. `None` if none of it is in this
    /// paragraph.
    of_this_pass: Option<usize>,
}

impl Paragraph {
    fn push(&mut self, character: char) {
        self.words.content.to_mut().push(character);
    }

    /// Splits the text into graphemes, so that a letter and its combining marks stay together even
    /// if they come from different passes. Graphemes without a width are dropped, because they are
    /// either invisible or change the direction of the text.
    fn letters(&self) -> impl Iterator<Item = StyledGrapheme<'_>> {
        let mut end = 0;
        let letters = self.words.styled_graphemes(PLAIN).map(move |letter| {
            end += letter.symbol.len();
            let is_of_this_pass = self.of_this_pass.is_some_and(|begins| end > begins);
            let style = if is_of_this_pass { OF_THIS_PASS } else { PLAIN };
            StyledGrapheme { style, ..letter }
        });
        letters.filter(|letter| columns(letter.symbol) > 0)
    }
}

/// Splits the text of these passes into paragraphs. A new one starts after a line break, and where
/// a prompt follows an answer.
fn paragraphs(passes: &[&Pass]) -> Vec<Paragraph> {
    let mut whole = Vec::new();
    let mut now = Paragraph::default();
    let (mut has_ended, mut unknown) = (false, false);
    let mut before = None;
    for (no, pass) in (1..).zip(passes) {
        let is_shown = no == passes.len();
        let answered = before == Some(PassKind::Generating);
        has_ended |= answered && pass.kind == PassKind::Prompt;
        before = Some(pass.kind);
        let words = match &pass.text {
            // One placeholder is enough for several passes in a row.
            None if unknown && !is_shown => continue,
            None => NOT_KNOWN,
            Some(words) => words,
        };
        unknown = pass.text.is_none();
        if is_shown {
            now.of_this_pass = Some(now.words.content.len());
        }
        for character in words.chars().filter_map(of_text) {
            if has_ended && character != LINE_END {
                whole.push(std::mem::take(&mut now));
                now.of_this_pass = is_shown.then_some(0);
                has_ended = false;
            }
            has_ended |= character == LINE_END;
            now.push(character);
        }
    }
    whole.push(now);
    whole
}

/// Converts a character for display. Returns `None` for control characters, which the terminal
/// would interpret, and for characters that join or modify emoji, because terminals disagree about
/// the width of the result.
fn of_text(character: char) -> Option<char> {
    match character {
        '\n' => Some(LINE_END),
        // Zero-width joiners and variation selectors.
        '\u{200c}' | '\u{200d}' | '\u{fe00}'..='\u{fe0f}' => None,
        '\t' => Some(' '),
        _ if character.is_control() => None,
        _ if character.is_whitespace() => Some(' '),
        _ => Some(character),
    }
}

/// Wraps a paragraph at spaces. A word is only split if it's longer than a line.
fn broken<'a>(
    paragraph: impl Iterator<Item = StyledGrapheme<'a>>,
    width: u16,
) -> Vec<Line<'static>> {
    let is_blank = |letter: &StyledGrapheme| letter.symbol == " ";
    let mut lines = Vec::new();
    let (mut line, mut taken): (Vec<StyledGrapheme>, u16) = (Vec::new(), 0);
    for letter in paragraph {
        let columns_of = |letter: &StyledGrapheme| columns(letter.symbol);
        if taken + columns_of(&letter) > width {
            // Move the unfinished word to the next line. A space at the line break is dropped.
            let begins = line.iter().rposition(is_blank).map(|blank| blank + 1);
            let begins = begins.filter(|_| !is_blank(&letter)).unwrap_or(line.len());
            let word = line.split_off(begins);
            lines.push(joined(&std::mem::replace(&mut line, word)));
            taken = line.iter().map(columns_of).sum();
            if is_blank(&letter) {
                continue;
            }
        }
        taken += columns_of(&letter);
        line.push(letter);
    }
    lines.push(joined(&line));
    lines
}

/// Returns as much of the end as fits into one line. It starts with an ellipsis if something was
/// cut off.
fn end_of_line(letters: &[StyledGrapheme], width: u16) -> Line<'static> {
    let (mut first, mut taken) = (letters.len(), 1);
    for (place, letter) in letters.iter().enumerate().rev() {
        taken += columns(letter.symbol);
        if taken > width {
            break;
        }
        first = place;
    }
    let mut line = joined(letters.get(first..).unwrap_or_default());
    if first > 0 {
        line.spans.insert(0, Span::styled("…", FAINT));
    }
    line
}

fn joined(letters: &[StyledGrapheme]) -> Line<'static> {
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
            .filter_map(of_text)
            .for_each(|c| paragraph.push(c));
        paragraph
    }

    fn shown(text: &str) -> String {
        let paragraph = paragraph(text);
        paragraph.letters().map(|letter| letter.symbol).collect()
    }

    fn lines(text: &str, width: u16) -> Vec<String> {
        let lines = broken(paragraph(text).letters(), width);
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
        paragraph.of_this_pass = Some(paragraph.words.content.len());
        "\u{301}f".chars().for_each(|c| paragraph.push(c));
        let letters: Vec<StyledGrapheme> = paragraph.letters().collect();
        let marked = |letter: &&StyledGrapheme| letter.style == OF_THIS_PASS;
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
            let letters: Vec<StyledGrapheme> = paragraph.letters().collect();
            end_of_line(&letters, width).to_string()
        };
        assert_eq!(end("one two", 8), "one two");
        assert_eq!(end("one two", 7), "…ne two");
        assert_eq!(end("日本語", 6), "…本語");
        assert_eq!(end("", 6), "");
    }
}
