//! The text under the map: the words that the passes read, up to the pass that is shown.

use std::collections::BTreeMap;

use ratatui::style::Style;
use ratatui::text::{Line, Span, StyledGrapheme};
use tt_session::{Pass, PassKind, Source, SourceState};

use crate::Origin;
use crate::live::Look;
use crate::moment::{Loaded, Moment};
use crate::paper::{FAINT, PLAIN, STRONG, columns, cut};
use crate::state::why;

/// Stands before the first line of the text. The others begin below its words.
const NAME: &str = "text  ";
/// More rows than this say no more about the pass that is shown.
const ROWS_MOST: u16 = 6;
/// Stands for words that are not known.
const NOT_KNOWN: &str = "[?]";
/// Stands at the end of a line of the text itself. It can be the only word of a pass.
const LINE_END: char = '¶';
/// Of a long text only the end is put together. It begins at a prompt, or at a pass whose number
/// can be divided by this. So the lines break at the same places while the text grows.
const BEGINS_AT: u64 = 1024;

/// About passes in which several answers can go on.
const MIXED: &str = "When the engine answers several requests at once, their words are mixed.";

/// So many passes before the one that is shown can be needed.
pub(crate) const PASSES_BEFORE: u64 = 2 * BEGINS_AT;

/// The words of the pass that is shown.
const OF_THIS_PASS: Style = STRONG.underlined();

/// Whether the text stands under the map. Without a word from the user it does when it is known,
/// because somebody has asked for it then.
pub(crate) fn is_shown(look: &Look, sources: &BTreeMap<Source, SourceState>) -> bool {
    look.text.unwrap_or_else(|| is_known(sources))
}

pub(crate) fn is_known(sources: &BTreeMap<Source, SourceState>) -> bool {
    sources.get(&Source::Text) == Some(&SourceState::Working)
}

/// What is there to see of the text, and what has to be said about it.
#[derive(Default)]
pub(crate) struct Text {
    pub lines: Vec<Line<'static>>,
    pub sentence: Option<String>,
}

/// The lines for a part of the rows below the map. On a screen there are as many for every pass, so
/// that nothing below them moves while the text grows.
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
        (Some(SourceState::Missing(reason)), _) => said(format!("not known: {}", why(reason))),
        (Some(SourceState::Off) | None, Origin::Live) => {
            said("not asked for. Start tensortop with --text to see it.".to_owned())
        }
        (Some(SourceState::Off) | None, Origin::Recording) => {
            said("not in this recording. It takes --text to record it.".to_owned())
        }
    };
    let names = std::iter::once(Span::styled(NAME, FAINT));
    let blanks = std::iter::repeat(Span::raw(" ".repeat(NAME.len())));
    for (line, name) in lines.iter_mut().zip(names.chain(blanks)) {
        line.spans.insert(0, name);
    }
    Text { lines, sentence }
}

/// A pass can read the next word of several answers, and nobody knows whose word is whose. An engine
/// can also guess several words of one answer without a helper model, and that looks the same.
// ENGINE(llama.cpp b13710): common/arg.cpp --spec-ngram-mod-n-max
pub(crate) fn mixed<'a>(mut passes: impl Iterator<Item = &'a Pass>) -> Option<String> {
    let can_be = |pass: &Pass| {
        let several = pass.tokens > 1 && pass.helpers == 0;
        several && pass.kind == PassKind::Generating && pass.text.is_some()
    };
    passes.any(can_be).then(|| MIXED.to_owned())
}

/// The words of one pass, for a place of this width.
pub(crate) fn of_pass(pass: &Pass, width: u16) -> String {
    let mut words = Paragraph::default();
    let text = pass.text.as_deref().unwrap_or(NOT_KNOWN);
    let characters = text.chars();
    characters.filter_map(of_text).for_each(|c| words.push(c));
    let letters = words.letters().map(|letter| letter.symbol);
    cut(&letters.collect::<String>(), width)
}

/// At most so many lines, up to the words of the last one of these passes.
fn end_of_text(passes: &[&Pass], width: u16, rows: usize) -> Vec<Line<'static>> {
    let paragraphs = paragraphs(passes);
    let paragraphs = paragraphs.iter().map(Paragraph::letters);
    if rows == 1 {
        // A line that has just begun would be without the words before it.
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

/// The passes whose words are put together, oldest first. They have so many letters, unless the
/// first pass that is kept comes before.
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

/// A part of the text that begins a new line, and ends one.
#[derive(Default)]
struct Paragraph {
    words: Span<'static>,
    /// Where the words of the pass that is shown begin, when some of them are here.
    of_this_pass: Option<usize>,
}

impl Paragraph {
    fn push(&mut self, character: char) {
        self.words.content.to_mut().push(character);
    }

    /// A letter and the marks on it are one, also when they come from different words. What takes no
    /// column of its own is no letter: it would turn the direction of the others, or nothing.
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

/// The words of these passes. A new line begins where the text has one, and where a prompt follows
/// an answer.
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
            // One sign is enough for several passes in a row.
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

/// How a character of somebody's text is shown. A terminal obeys some of them instead of showing
/// them, and terminals do not agree how wide a picture is that is joined from several.
fn of_text(character: char) -> Option<char> {
    match character {
        '\n' => Some(LINE_END),
        // These join two pictures, or choose another one for the letter before them.
        '\u{200c}' | '\u{200d}' | '\u{fe00}'..='\u{fe0f}' => None,
        '\t' => Some(' '),
        _ if character.is_control() => None,
        _ if character.is_whitespace() => Some(' '),
        _ => Some(character),
    }
}

/// The lines of a paragraph. It is broken at blanks, and within a word only when that is longer than
/// a line.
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
            // A word that has begun goes to the next line, and the blank that breaks a line to none.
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

/// As much of the end as fits into a line, with a sign when that is not all of it.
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
    fn a_text_cannot_command_the_terminal() {
        let commands = "a\u{1b}[31m\u{9b}2Jb\u{7}\u{8}\u{7f}\0";
        assert_eq!(shown(commands), "a[31m2Jb");
        // Every character there is, each behind a letter.
        let all: Vec<char> = ('\0'..=char::MAX).collect();
        for some in all.chunks(4096) {
            let text: String = some.iter().flat_map(|c| ['=', *c]).collect();
            let shown = shown(&text);
            // The last ones turn the direction of what follows them.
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
    fn letters_of_every_script_stay_as_they_are() {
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
        // Blanks of every width, the sign that joins two pictures, and the one that asks for a
        // coloured picture.
        let blanks = "5\u{a0}km\u{3000}\t👩\u{200d}💻 ❤\u{fe0f}";
        assert_eq!(shown(blanks), "5 km  👩💻 ❤");
        assert_eq!(shown("one\r\ntwo"), "one¶two");
    }

    /// Many words of a model are a part of a letter, or only a mark on the one before.
    #[test]
    fn a_mark_belongs_to_the_letter_that_another_pass_has_read() {
        let mut paragraph = paragraph("aनe");
        paragraph.of_this_pass = Some(paragraph.words.content.len());
        "\u{301}f".chars().for_each(|c| paragraph.push(c));
        let letters: Vec<StyledGrapheme> = paragraph.letters().collect();
        let marked = |letter: &&StyledGrapheme| letter.style == OF_THIS_PASS;
        let marked: String = letters.iter().filter(marked).map(|l| l.symbol).collect();
        assert_eq!((letters.len(), marked.as_str()), (4, "e\u{301}f"));
    }

    #[test]
    fn a_line_breaks_at_a_blank_when_it_has_one() {
        assert_eq!(lines("one two three", 7), ["one two", "three"]);
        assert_eq!(lines("one two three", 8), ["one two ", "three"]);
        assert_eq!(lines("one twothree", 6), ["one ", "twothr", "ee"]);
        assert_eq!(lines("", 6), [""]);
        // Each of these letters has two columns.
        assert_eq!(lines("日本語と中文", 5), ["日本", "語と", "中文"]);
    }

    #[test]
    fn the_end_of_a_line_that_is_too_long_has_a_sign_before_it() {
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
