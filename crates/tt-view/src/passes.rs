//! The list of passes, the latest at the top.

use std::borrow::Cow;

use ratatui::style::Style;
use tt_session::{Amount, Pass, PassEnd, PassKind, Use};

use crate::below::{Hint, always, end_of_page};
use crate::head::title;
use crate::map::CHOSEN;
use crate::moment::{Around, Loaded, Moment};
use crate::paper::{FAINT, PLAIN, Paper, STRONG, first_row};
use crate::words::{bytes, count, duration, like, percent, percent_of, several};

/// The columns behind which the numbers end, so that they can be compared, and where the one text
/// between them begins.
const PASS: u16 = 8;
const TIME: u16 = 18;
const WORK: u16 = 20;
const USED: u16 = 50;
const OF_MODEL: u16 = 59;
const DISK: u16 = 70;
const OF_USED: u16 = 79;

/// The row of the names of the columns.
const HEADING: u16 = 2;

/// So many passes can be needed to fill the list, wherever the chosen one stands in it.
pub(crate) fn around(height: u16) -> Around {
    Around {
        before: u64::from(height),
        behind: u64::from(height),
    }
}

pub(crate) fn page(paper: &mut Paper, moment: &Moment) {
    let width = paper.width().min(80);
    title(paper, moment, width);
    let hint = |key, short, rank| Hint {
        key,
        short: Cow::Borrowed(short),
        rank,
    };
    let mut hints = vec![hint("↑↓", "pass", 1), hint("enter", "map of this pass", 1)];
    if moment.paused {
        hints.push(hint("End", "latest pass", 1));
    }
    hints.push(hint("s", "sources", 2));
    hints.extend(always());
    let end = end_of_page(paper, &moment.notes, width, &hints);
    match &moment.model {
        Some(loaded) if !loaded.around.is_empty() => list(paper, loaded, end.saturating_sub(1)),
        _ => _ = paper.text(1, HEADING, "No pass was seen yet.", PLAIN),
    }
}

/// What stands in a row of the list.
#[derive(Clone, Copy)]
enum Listed<'a> {
    Pass(&'a Pass),
    /// So much was read before the pass above it began, and after the one below it had ended.
    Between {
        read_bytes: u64,
    },
}

/// `end` is the first row that is not free.
fn list(paper: &mut Paper, loaded: &Loaded, end: u16) {
    // The files hold more than the tensors, and no pass uses the rest.
    let tensors = loaded.model.tensors().map(|(_, tensor)| tensor);
    let whole = tensors.map(|tensor| tensor.range.len_bytes()).sum();
    for (end, name) in [
        (PASS, "pass"),
        (TIME, "time"),
        (USED, "used"),
        (OF_MODEL, "of model"),
        (DISK, "from disk"),
        (OF_USED, "of used"),
    ] {
        paper.text_before(end, HEADING, name, FAINT);
    }
    paper.text(WORK, HEADING, "tokens", FAINT);

    let mut listed = Vec::new();
    let mut chosen = 0;
    for pass in loaded.around.iter().rev() {
        let afterwards = (loaded.afterwards)(pass.no).map_or(0, |disk| disk.read_bytes);
        if afterwards > 0 {
            listed.push(Listed::Between {
                read_bytes: afterwards,
            });
        }
        if Some(pass.no) == loaded.pass.map(|pass| pass.no) {
            chosen = listed.len();
        }
        listed.push(Listed::Pass(pass));
    }

    let rows = HEADING + 1..end;
    let room = rows.len();
    let above = first_row(chosen, listed.len(), room);
    for (row, (place, listed)) in rows.zip(listed.iter().enumerate().skip(above)) {
        match listed {
            Listed::Pass(pass) if place == chosen => {
                paper.text(0, row, CHOSEN, STRONG);
                line(paper, row, loaded, whole, pass, STRONG);
            }
            Listed::Pass(pass) => line(paper, row, loaded, whole, pass, PLAIN),
            Listed::Between { read_bytes } => {
                paper.text(WORK, row, "between passes", FAINT);
                paper.text_before(DISK, row, &bytes(*read_bytes), PLAIN);
            }
        }
    }
}

/// `whole` are the bytes of all tensors.
fn line(paper: &mut Paper, row: u16, loaded: &Loaded, whole: u64, pass: &Pass, style: Style) {
    let mut number = |end, text: &str| paper.text_before(end, row, text, style);
    number(PASS, &pass.no.0.to_string());
    let time = match pass.end {
        PassEnd::Took { ns } => duration(ns),
        PassEnd::Running => "runs".to_owned(),
        PassEnd::BrokenOff => "not seen".to_owned(),
    };
    number(TIME, &time);

    let used = (loaded.used)(pass.no);
    let used_bytes = match &used {
        Use::Yes(amount) => amount.bytes(),
        Use::No | Use::Unknown(_) => 0,
    };
    match &used {
        Use::Unknown(_) => number(USED, "?"),
        Use::Yes(Amount::AtLeast(least)) => {
            number(USED, &format!("≥ {}", like(*least, whole)));
            number(OF_MODEL, &format!("≥ {}", percent(*least, whole)));
        }
        Use::No | Use::Yes(Amount::Exactly(_)) => {
            number(USED, &like(used_bytes, whole));
            number(OF_MODEL, &percent(used_bytes, whole));
        }
    }

    // Passes that share a number show it once, beside the latest of them.
    let latest = pass.disk_shared_with.iter().max();
    match (
        (loaded.disk)(pass.no),
        latest.filter(|with| **with > pass.no),
    ) {
        (_, Some(with)) => number(DISK, &format!("with {}", with.0)),
        (None, None) => number(DISK, "?"),
        (Some(read), None) => {
            number(DISK, &bytes(read.of_model_bytes()));
            if read.of_tensors.so_far {
                // Nobody knows the share of a number that can still grow.
                number(OF_USED, "so far");
            } else if used_bytes > 0 && pass.disk_shared_with.is_empty() {
                number(OF_USED, &percent_of(read.of_model_bytes(), used_bytes));
            }
        }
    }
    paper.text(WORK, row, &work(pass), style);
}

/// `1`, `4, 3 helper passes`, `512 of a prompt`
fn work(pass: &Pass) -> String {
    let tokens = count(pass.tokens.into());
    match (pass.kind, pass.helpers) {
        (PassKind::Prompt, _) => format!("{tokens} of a prompt"),
        (PassKind::Generating, 0) => tokens,
        (PassKind::Generating, helpers) => {
            let helpers = several(helpers.into(), "helper pass", "helper passes");
            format!("{tokens}, {helpers}")
        }
    }
}
