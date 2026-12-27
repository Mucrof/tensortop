//! The list of passes, the latest at the top.

use std::borrow::Cow;

use ratatui::style::Style;
use tt_session::{Amount, Pass, PassEnd, PassKind, Use};

use crate::below::{Hint, always, end_of_page, wrap_all};
use crate::head::title;
use crate::live::Look;
use crate::map::CHOSEN;
use crate::moment::{Around, Loaded, Moment, ReadByPass};
use crate::paper::{FAINT, PLAIN, Paper, STRONG, first_row};
use crate::state::{losses, notes};
use crate::text;
use crate::words::{bytes, count, duration, like, percent, several};

/// The columns behind which the numbers end, so that they can be compared, and where the one text
/// between them begins.
const PASS: u16 = 8;
const TIME: u16 = 18;
const WORK: u16 = 20;
const USED: u16 = 50;
const OF_MODEL: u16 = 59;
const DISK: u16 = 70;
const OF_USED: u16 = 79;
/// The words of a pass end before the longest number of the next column begins.
const WORDS_END: u16 = 38;

/// The row of the names of the columns, and the first one of the list.
const HEADING: u16 = 2;
const ROWS: u16 = HEADING + 1;

/// Another program read the file at the same time, or a pass that nobody knows.
const AT_MOST: &str =
    "Where \"from disk\" says ≤, some of it may have been read for something else.";

/// So many passes can be needed to fill the list, wherever the chosen one stands in it.
pub(crate) fn around(height: u16) -> Around {
    Around {
        before: u64::from(height),
        behind: u64::from(height),
    }
}

pub(crate) fn page(paper: &mut Paper, moment: &Moment, look: &Look) {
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
    let mut sentences = notes(moment);
    sentences.extend(losses(moment));
    let model = moment.model.as_ref();
    let Some(loaded) = model.filter(|loaded| !loaded.around.is_empty()) else {
        end_of_page(paper, &sentences, width, &hints);
        paper.text(1, HEADING, "No pass was seen yet.", PLAIN);
        return;
    };
    let list = List {
        loaded,
        whole: whole(loaded),
        words: text::is_shown(look, moment.sources) && text::is_known(moment.sources),
        listed: listed(loaded),
    };
    // Above the list stand the title and the names of the columns, and below it a blank row, the
    // sentences and the keys.
    let taken = usize::from(ROWS) + wrap_all(&sentences, width).len() + 2;
    let room = usize::from(paper.height()).saturating_sub(taken);
    let shown: Vec<&Listed> = list.shown(room).map(|(_, listed)| listed).collect();
    if shown.iter().any(|listed| list.is_uncertain(listed)) {
        sentences.push(AT_MOST.to_owned());
    }
    if list.words {
        let passes = shown.iter().filter_map(|listed| match listed {
            Listed::Pass(pass) => Some(*pass),
            Listed::Between(_) => None,
        });
        sentences.extend(text::mixed(passes));
    }
    let end = end_of_page(paper, &sentences, width, &hints);
    list.draw(paper, end.saturating_sub(1));
}

/// What stands in a row of the list.
#[derive(Clone, Copy)]
enum Listed<'a> {
    Pass(&'a Pass),
    /// This was read before the pass above it began, and after the one below it had ended.
    Between(ReadByPass),
}

/// The passes around the chosen one, the latest first.
fn listed<'a>(loaded: &'a Loaded) -> Vec<Listed<'a>> {
    let mut listed = Vec::new();
    for pass in loaded.around.iter().rev() {
        let afterwards = (loaded.afterwards)(pass.no);
        let some = afterwards.filter(|read| read.of_model_bytes() > 0);
        listed.extend(some.map(Listed::Between));
        listed.push(Listed::Pass(pass));
    }
    listed
}

/// The bytes of all tensors. The files hold more than these, and no pass uses the rest.
fn whole(loaded: &Loaded) -> u64 {
    let tensors = loaded.model.tensors().map(|(_, tensor)| tensor);
    tensors.map(|tensor| tensor.range.len_bytes()).sum()
}

struct List<'a> {
    loaded: &'a Loaded<'a>,
    /// The bytes of all tensors.
    whole: u64,
    /// Whether the words of each pass stand beside their number. Nobody has them when they were not
    /// asked for.
    words: bool,
    listed: Vec<Listed<'a>>,
}

impl List<'_> {
    /// What finds room in so many rows, the chosen pass among them, each with whether it is that one.
    fn shown(&self, room: usize) -> impl Iterator<Item = (bool, &Listed<'_>)> {
        let chosen = self.loaded.pass.map(|pass| pass.no);
        let is_chosen =
            move |listed: &Listed| matches!(listed, Listed::Pass(pass) if Some(pass.no) == chosen);
        let place = self.listed.iter().position(is_chosen);
        let above = first_row(place.unwrap_or(0), self.listed.len(), room);
        let shown = self.listed.iter().skip(above).take(room);
        shown.map(move |listed| (is_chosen(listed), listed))
    }

    /// Not all that was read in this time has to have been read for it.
    fn is_uncertain(&self, listed: &Listed) -> bool {
        let read = match listed {
            Listed::Pass(pass) => (self.loaded.disk)(pass.no),
            Listed::Between(read) => Some(*read),
        };
        read.is_some_and(|read| read.of_tensors.uncertain)
    }

    /// `end` is the first row that is not free.
    fn draw(&self, paper: &mut Paper, end: u16) {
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

        let rows = ROWS..end;
        for (row, (is_chosen, listed)) in rows.clone().zip(self.shown(rows.len())) {
            match listed {
                Listed::Pass(pass) if is_chosen => {
                    paper.text(0, row, CHOSEN, STRONG);
                    self.line(paper, row, pass, STRONG);
                }
                Listed::Pass(pass) => self.line(paper, row, pass, PLAIN),
                Listed::Between(read) => {
                    paper.text(WORK, row, "between passes", FAINT);
                    paper.text_before(DISK, row, &from_disk(read), PLAIN);
                }
            }
        }
    }

    fn line(&self, paper: &mut Paper, row: u16, pass: &Pass, style: Style) {
        let (loaded, whole) = (self.loaded, self.whole);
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
                number(DISK, &from_disk(&read));
                match used {
                    // Nobody knows the share of a number that can still grow.
                    _ if read.of_tensors.so_far => number(OF_USED, "so far"),
                    Use::Yes(used) if used.bytes() > 0 && pass.disk_shared_with.is_empty() => {
                        number(OF_USED, &share(read.of_tensors.used, used));
                    }
                    _ => {}
                }
            }
        }
        let words = paper.text(WORK, row, &work(pass), style) + 2;
        let room = WORDS_END.saturating_sub(words);
        // The beginning of a word would say nothing.
        if self.words && room > 5 {
            paper.text(words, row, &text::of_pass(pass, room), PLAIN);
        }
    }
}

fn from_disk(read: &ReadByPass) -> String {
    let at_most = if read.of_tensors.uncertain {
        "≤ "
    } else {
        ""
    };
    format!("{at_most}{}", bytes(read.of_model_bytes()))
}

/// How much of what a pass used came from the disk. When both numbers can be larger, nobody knows
/// it.
fn share(from_disk: Amount, used: Amount) -> String {
    let percent = percent(from_disk.bytes(), used.bytes());
    match (from_disk, used) {
        (Amount::Exactly(0), _) | (Amount::Exactly(_), Amount::Exactly(_)) => percent,
        (Amount::Exactly(_), Amount::AtLeast(_)) => format!("≤ {percent}"),
        (Amount::AtLeast(1..), Amount::Exactly(_)) => format!("≥ {percent}"),
        (Amount::AtLeast(_), _) => "?".to_owned(),
    }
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
