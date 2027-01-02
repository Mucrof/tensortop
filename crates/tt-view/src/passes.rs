//! The list of passes, latest first.

use std::borrow::Cow;

use ratatui::style::Style;
use tt_session::{Amount, Pass, PassEnd, PassKind, Usage};

use crate::canvas::{BOLD, Canvas, DIM, PLAIN, scroll_offset, wrap};
use crate::footer::{Hint, common_hints, draw_footer, wrap_all};
use crate::format::{bytes, bytes_in_unit_of, count, duration, percent, plural};
use crate::frame_data::{DiskReads, FrameData, Neighbors, ShownModel};
use crate::header::draw_title;
use crate::live::ViewSettings;
use crate::map::SELECTION_MARK;
use crate::state::{common_messages, losses_text, no_passes_message, passes_left_out_text};
use crate::text;

/// Columns at which the right-aligned numbers end. `WORK` is where the only left-aligned column
/// starts.
const PASS: u16 = 8;
const TIME: u16 = 18;
const WORK: u16 = 20;
const USED: u16 = 50;
const OF_MODEL: u16 = 59;
const DISK: u16 = 70;
const OF_USED: u16 = 79;
/// The text of a pass ends here, so that it never touches the longest number in the next column.
const WORDS_END: u16 = 38;

/// Row of the column headings, followed by the first row of the list.
const HEADING: u16 = 2;
const ROWS: u16 = HEADING + 1;

/// Shown if another process read the file at the same time, if there was a pass that we know nothing
/// about, or if the file is on ZFS.
const AT_MOST: &str = "≤ means that some may be for other passes or programs, or ZFS cache hits.";

/// Enough passes to fill the list, no matter where the selected one is in it.
pub(crate) fn neighbors(height: u16) -> Neighbors {
    Neighbors {
        before: u64::from(height),
        after: u64::from(height),
    }
}

pub(crate) fn draw_page(canvas: &mut Canvas, frame: &FrameData, settings: &ViewSettings) {
    let width = canvas.width().min(80);
    draw_title(canvas, frame, width);
    let hint = |key, short, rank| Hint {
        key,
        short: Cow::Borrowed(short),
        rank,
    };
    let mut hints = vec![hint("↑↓", "pass", 1), hint("enter", "show map", 1)];
    if frame.paused {
        hints.push(hint("End", "latest pass", 1));
    }
    hints.push(hint("s", "sources", 2));
    hints.extend(common_hints());
    let mut messages = common_messages(frame);
    messages.extend(losses_text(frame));
    let model = frame.model.as_ref();
    messages.extend(model.and_then(passes_left_out_text));
    let Some(model) = model.filter(|shown| !shown.nearby_passes.is_empty()) else {
        draw_footer(canvas, &messages, width, &hints);
        let lines = wrap(&no_passes_message(frame), width.saturating_sub(2));
        for (row, line) in (HEADING..).zip(lines) {
            canvas.text(1, row, &line, PLAIN);
        }
        return;
    };
    let shows_text = text::is_shown(settings, frame.sources) && text::is_known(frame.sources);
    let list = PassList {
        shown: model,
        model_bytes: model_bytes(model),
        show_text: shows_text && model.has_text(),
        rows: rows(model),
    };
    // Above the list are the title and the column headings, and below it are an empty row, the
    // messages and the key hints.
    let other_rows = usize::from(ROWS) + wrap_all(&messages, width).len() + 2;
    let room = usize::from(canvas.height()).saturating_sub(other_rows);
    let shown: Vec<&Row> = list.visible_rows(room).map(|(_, row)| row).collect();
    if shown.iter().any(|row| list.is_uncertain(row)) {
        messages.push(AT_MOST.to_owned());
    }
    if list.show_text {
        let passes = shown.iter().filter_map(|row| match row {
            Row::Pass(pass) => Some(*pass),
            Row::Between(_) => None,
        });
        messages.extend(text::mixed_text_note(passes));
    }
    let end = draw_footer(canvas, &messages, width, &hints);
    list.draw(canvas, end.saturating_sub(1));
}

/// A row of the list.
#[derive(Clone, Copy)]
enum Row<'a> {
    Pass(&'a Pass),
    /// What was read from disk after the pass below had ended and before the one above began.
    Between(DiskReads),
}

/// Returns the rows for the passes around the selected one, latest first.
fn rows<'a>(shown: &'a ShownModel) -> Vec<Row<'a>> {
    let mut rows = Vec::new();
    for pass in shown.nearby_passes.iter().rev() {
        let disk_after = (shown.disk_after)(pass.number);
        let reads = disk_after.filter(|read| read.model_bytes() > 0);
        rows.extend(reads.map(Row::Between));
        rows.push(Row::Pass(pass));
    }
    rows
}

/// Returns the total size of all tensors. The files are larger, but no pass uses the rest.
fn model_bytes(shown: &ShownModel) -> u64 {
    let tensors = shown.model.tensors().map(|(_, tensor)| tensor);
    tensors.map(|tensor| tensor.range.len_bytes()).sum()
}

struct PassList<'a> {
    shown: &'a ShownModel<'a>,
    /// Total size of all tensors.
    model_bytes: u64,
    /// Whether to show the text of each pass. Only set if the text source works.
    show_text: bool,
    rows: Vec<Row<'a>>,
}

impl PassList<'_> {
    /// Returns as many rows as fit, including the selected pass. The flag is set for that one.
    fn visible_rows(&self, room: usize) -> impl Iterator<Item = (bool, &Row<'_>)> {
        let selected = self.shown.pass.map(|pass| pass.number);
        let is_chosen =
            move |row: &Row| matches!(row, Row::Pass(pass) if Some(pass.number) == selected);
        let index = self.rows.iter().position(is_chosen);
        let above = scroll_offset(index.unwrap_or(0), self.rows.len(), room);
        let shown = self.rows.iter().skip(above).take(room);
        shown.map(move |row| (is_chosen(row), row))
    }

    /// Whether some of these disk reads may belong to something else, or be ZFS cache hits.
    fn is_uncertain(&self, row: &Row) -> bool {
        let read = match row {
            Row::Pass(pass) => (self.shown.disk)(pass.number),
            Row::Between(read) => Some(*read),
        };
        read.is_some_and(|read| read.model.uncertain)
    }

    /// `end` is the first row that isn't available.
    fn draw(&self, canvas: &mut Canvas, end: u16) {
        for (end, name) in [
            (PASS, "pass"),
            (TIME, "time"),
            (USED, "used"),
            (OF_MODEL, "of model"),
            (DISK, "from disk"),
            (OF_USED, "of used"),
        ] {
            canvas.text_right(end, HEADING, name, DIM);
        }
        canvas.text(WORK, HEADING, "tokens", DIM);

        let rows = ROWS..end;
        for (row, (is_chosen, entry)) in rows.clone().zip(self.visible_rows(rows.len())) {
            match entry {
                Row::Pass(pass) if is_chosen => {
                    canvas.text(0, row, SELECTION_MARK, BOLD);
                    self.line(canvas, row, pass, BOLD);
                }
                Row::Pass(pass) => self.line(canvas, row, pass, PLAIN),
                Row::Between(read) => {
                    canvas.text(WORK, row, "between passes", DIM);
                    canvas.text_right(DISK, row, &disk_text(read), PLAIN);
                }
            }
        }
    }

    fn line(&self, canvas: &mut Canvas, row: u16, pass: &Pass, style: Style) {
        let (shown, total) = (self.shown, self.model_bytes);
        let mut number = |end, text: &str| canvas.text_right(end, row, text, style);
        number(PASS, &pass.number.0.to_string());
        let time = match pass.end {
            PassEnd::Completed { ns: Some(ns) } => duration(ns),
            PassEnd::Completed { ns: None } => "unknown".to_owned(),
            PassEnd::Running => "running".to_owned(),
            PassEnd::Missing => "missing".to_owned(),
        };
        number(TIME, &time);

        let used = (shown.usage)(pass.number);
        let used_bytes = match &used {
            Usage::Yes(amount) => amount.bytes(),
            Usage::No | Usage::Unknown(_) => 0,
        };
        match &used {
            Usage::Unknown(_) => number(USED, "?"),
            Usage::Yes(Amount::AtLeast(least)) => {
                number(USED, &format!("≥ {}", bytes_in_unit_of(*least, total)));
                number(OF_MODEL, &format!("≥ {}", percent(*least, total)));
            }
            Usage::No | Usage::Yes(Amount::Exactly(_)) => {
                number(USED, &bytes_in_unit_of(used_bytes, total));
                number(OF_MODEL, &percent(used_bytes, total));
            }
        }

        // Passes that share an interval show their disk reads once, next to the latest of them.
        let latest = pass.disk_shared_with.iter().max();
        match (
            (shown.disk)(pass.number),
            latest.filter(|with| **with > pass.number),
        ) {
            (_, Some(with)) => number(DISK, &format!("with {}", with.0)),
            (None, None) => number(DISK, "?"),
            (Some(read), None) => {
                number(DISK, &disk_text(&read));
                match used {
                    // The number can still grow, so a percentage would be wrong.
                    _ if read.model.is_partial => number(OF_USED, "so far"),
                    Usage::Yes(used) if used.bytes() > 0 && pass.disk_shared_with.is_empty() => {
                        number(OF_USED, &disk_percent(read.model.used, used));
                    }
                    _ => {}
                }
            }
        }
        let text_column = canvas.text(WORK, row, &tokens_text(pass), style) + 2;
        let room = WORDS_END.saturating_sub(text_column);
        // A few characters wouldn't be of any use.
        if self.show_text && room > 5 {
            canvas.text(text_column, row, &text::pass_text(pass, room), PLAIN);
        }
    }
}

fn disk_text(read: &DiskReads) -> String {
    let bound = if read.model.uncertain { "≤ " } else { "" };
    format!("{bound}{}", bytes(read.model_bytes()))
}

/// Returns the percentage of the used bytes that was read from disk, or `?` if not even a bound is
/// known.
fn disk_percent(from_disk: Amount, used: Amount) -> String {
    let percent = percent(from_disk.bytes(), used.bytes());
    match (from_disk, used) {
        (Amount::Exactly(0), _) | (Amount::Exactly(_), Amount::Exactly(_)) => percent,
        (Amount::Exactly(_), Amount::AtLeast(_)) => format!("≤ {percent}"),
        (Amount::AtLeast(1..), Amount::Exactly(_)) => format!("≥ {percent}"),
        (Amount::AtLeast(_), _) => "?".to_owned(),
    }
}

/// `1`, `4 (3 draft passes)`, `512 (prompt)`, or `image` for a pass of an encoder
fn tokens_text(pass: &Pass) -> String {
    let tokens = count(pass.tokens.into());
    match (pass.kind, pass.draft_passes) {
        (PassKind::Image, _) => "image".to_owned(),
        (PassKind::Audio, _) => "audio".to_owned(),
        (PassKind::AudioOutput, _) => "audio output".to_owned(),
        (PassKind::Prompt, _) => format!("{tokens} (prompt)"),
        (PassKind::Generating, 0) => tokens,
        (PassKind::Generating, draft_passes) => {
            let draft_text = plural(draft_passes.into(), "draft pass", "draft passes");
            format!("{tokens} ({draft_text})")
        }
    }
}
