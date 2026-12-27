//! What `tensortop show` prints: a line for every tensor that an engine has loaded, with its size,
//! how much of it is in RAM and where the engine reads it, and a line of sums. It is made for
//! scripts and for reading, so every value is one word, every amount is in bytes, and the columns
//! line up.

use tt_model::{Piece, TensorNo};
use tt_session::{
    After, Amount, EngineState, Facts, Home, Homes, Presence, Session, Source, SourceState,
};

use crate::beside::{home_word, in_ram};
use crate::state::{name, why};
use crate::words::{plain, several};

/// Stands for what nobody knows. It is no number, because nothing is a number too.
const UNKNOWN: &str = "unknown";
/// A name that is longer moves the rest of its own line to the right, and no other line.
const LONGEST_NAME: usize = 64;

type Row = [String; 5];

/// Every tensor of these models, in the order of their files. More than one model get their names
/// as titles.
pub fn table(models: &[After<'_>]) -> String {
    let tables = models.iter().map(|model| {
        let title = match models.len() {
            1 => String::new(),
            _ => format!("{}\n", name(model.model())),
        };
        title + &in_columns(&rows(model))
    });
    tables.collect::<Vec<String>>().join("\n")
}

fn rows(model: &After) -> Vec<Row> {
    let mut rows = vec![["name", "type", "bytes", "in RAM", "read from"].map(str::to_owned)];
    let mut at_homes: Vec<(&str, u64)> = Vec::new();
    let mut all = Vec::new();
    for (no, tensor) in model.model().tensors() {
        let facts = of(model, no);
        let homes = homes(&facts);
        for (home, bytes) in &homes {
            match at_homes.iter_mut().find(|(known, _)| known == home) {
                Some((_, sum)) => *sum += bytes,
                None => at_homes.push((home, *bytes)),
            }
        }
        let homes: Vec<&str> = homes.into_iter().map(|(home, _)| home).collect();
        rows.push([
            one_word(&plain(&tensor.name)),
            one_word(&tensor.ty.to_string()),
            facts.size_bytes.to_string(),
            bytes_in_ram(&facts),
            homes.join("+"),
        ]);
        all.push(Piece::Tensor(no));
    }
    let facts = model.facts(&all);
    let at_homes = at_homes
        .iter()
        .map(|(home, bytes)| format!("{home} {bytes}"));
    rows.push([
        format!("{} tensors", all.len()),
        String::new(),
        facts.size_bytes.to_string(),
        bytes_in_ram(&facts),
        at_homes.collect::<Vec<String>>().join(", "),
    ]);
    rows
}

fn of(model: &After, tensor: TensorNo) -> Facts {
    model.facts(&[Piece::Tensor(tensor)])
}

/// Where the engine reads a tensor, and how many bytes it has there. One that it reads in two places
/// has them twice.
fn homes(facts: &Facts) -> Vec<(&'static str, u64)> {
    // A tensor whose location is unknown is counted at the file.
    if facts.homes.unnamed_bytes > 0 {
        return vec![(UNKNOWN, facts.size_bytes)];
    }
    let homes = facts.homes.all().into_iter();
    let homes = homes.filter(|(_, at)| at.bytes() > 0);
    homes
        .map(|(home, at)| match home {
            Home::Unknown => (UNKNOWN, at.bytes()),
            home => (home_word(home), at.bytes()),
        })
        .collect()
}

fn bytes_in_ram(facts: &Facts) -> String {
    match in_ram(&facts.homes) {
        Some(Amount::Exactly(bytes)) => bytes.to_string(),
        Some(Amount::AtLeast(bytes)) => format!(">={bytes}"),
        None => UNKNOWN.to_owned(),
    }
}

fn one_word(text: &str) -> String {
    text.replace(' ', "_")
}

/// Numbers end below each other, and words begin there.
fn in_columns(rows: &[Row]) -> String {
    let mut widths = [0; 5];
    for row in rows {
        for (width, text) in widths.iter_mut().zip(row) {
            *width = (*width).max(text.chars().count());
        }
    }
    let [names, types, sizes, in_ram, _] = widths;
    let names = names.min(LONGEST_NAME);
    let lines = rows.iter().map(|[name, ty, size, ram, from]| {
        format!("{name:names$}  {ty:types$}  {size:>sizes$}  {ram:>in_ram$}  {from}\n")
    });
    lines.collect()
}

/// Whether the line of every tensor would be complete.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Known {
    /// The location of every loaded tensor is known, or can't be determined.
    pub homes: bool,
    /// The same for the number of bytes in RAM.
    pub in_ram: bool,
}

pub fn known(session: &Session) -> Known {
    let mut known = Known {
        homes: true,
        in_ram: true,
    };
    for model in models(session) {
        for (no, tensor) in model.model().tensors() {
            let facts = of(&model, no);
            known.homes &= facts.homes.unnamed_bytes == 0 || tensor.skipped;
            let Homes {
                file,
                converted,
                copied,
                ..
            } = facts.homes;
            let there = [file, converted, copied];
            known.in_ram &= there.iter().all(|at| at.unknown_bytes == 0);
        }
    }
    known.homes |= why_not(session, Source::Tensors).is_some();
    known.in_ram |= why_not(session, Source::Ram).is_some();
    known
}

/// All that are loaded or load, as they are now.
pub fn models(session: &Session) -> Vec<After<'_>> {
    let models = session.models().into_iter();
    let models = models.filter(|no| session.presence(*no) != Some(Presence::Gone));
    models.filter_map(|no| session.now(no)).collect()
}

fn why_not(session: &Session, source: Source) -> Option<String> {
    match session.sources().get(&source) {
        Some(SourceState::Missing(reason)) => Some(why(reason)),
        _ => None,
    }
}

/// Whether the location of every tensor is unknown.
fn no_location_known(model: &After) -> bool {
    let tensors = model.model().tensors();
    let all: Vec<Piece> = tensors.map(|(no, _)| Piece::Tensor(no)).collect();
    let facts = model.facts(&all);
    facts.homes.unnamed_bytes == facts.size_bytes
}

/// Why there is no table, because no model is loaded as far as anybody knows.
pub fn no_model(session: &Session) -> String {
    let what = match session.models().is_empty() {
        true => "No model was found in the engine. If it has one, name the file with --model.",
        false => "The engine has no model loaded.",
    };
    format!(
        "{what} An engine can give its model back while nobody asks it anything, and then it loads \
         it for the next request."
    )
}

/// Explains the unknown values in the table, one sentence for each reason.
pub fn left_open(session: &Session) -> Vec<String> {
    const OF_THE_FILE: &str = "\"in RAM\" counts the page cache of the file";
    let known = known(session);
    let models = models(session);
    let mut said = Vec::new();
    if let Some(why) = why_not(session, Source::Tensors) {
        said.push(format!("Tensor locations are unknown: {why}."));
    } else if !known.homes {
        said.push(match session.engine().state {
            _ if !models.iter().all(no_location_known) => format!(
                "Tensors with the location \"{UNKNOWN}\" were not used by any pass and not found in \
                 the engine's memory. For these, {OF_THE_FILE}."
            ),
            EngineState::NoPasses => format!(
                "The engine is busy, but no pass has started yet, so tensor locations are unknown \
                 and {OF_THE_FILE}. A long prompt can cause this. Try again later."
            ),
            EngineState::Loading => format!(
                "The model is still loading, so tensor locations are unknown and {OF_THE_FILE}. Try \
                 again in a moment."
            ),
            _ => format!(
                "The engine is idle and its tensors were not found in memory, so their locations \
                 are unknown and {OF_THE_FILE}. Send a request while \"tensortop show\" is running."
            ),
        });
    }
    let not_loaded = models.iter().flat_map(|model| {
        let skipped = model.model().tensors().filter(|(_, tensor)| tensor.skipped);
        skipped.filter(|(no, _)| of(model, *no).homes.unnamed_bytes > 0)
    });
    match not_loaded.count() {
        0 => {}
        count => said.push(format!(
            "{} not loaded by default, for example because of an MTP layer.",
            several(count as u64, "tensor is", "tensors are")
        )),
    }
    if let Some(why) = why_not(session, Source::Ram) {
        said.push(format!("RAM usage is unknown: {why}."));
    } else if !known.in_ram {
        said.push("RAM usage is incomplete because the query took too long.".to_owned());
    }
    said
}
