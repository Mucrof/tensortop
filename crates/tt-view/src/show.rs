//! The output of `tensortop show`: one line per tensor with its size, how much of it is in RAM and
//! where the engine reads it from, followed by a line with totals. It's meant for scripts as well
//! as for people, so the columns are aligned, all amounts are in bytes, and the values of a tensor
//! contain no spaces.

use tt_model::{Piece, TensorId};
use tt_session::{
    Amount, BytesByLocation, EngineState, LoadState, Location, ModelView, Reason, Session, Source,
    SourceState, Stats,
};

use crate::format::{escape, plural};
use crate::map_text::{in_ram, location_word};
use crate::state::{model_name, reason_text, unavailable_reason};

/// Printed for unknown values. It isn't a number, because 0 would be a valid value.
const UNKNOWN: &str = "unknown";
/// Maximum width of the name column. A longer name only shifts the rest of its own line.
const MAX_NAME_WIDTH: usize = 64;

type Row = [String; 5];

/// Lists all tensors of these models in file order. If there are several models, each table has the
/// name of its model as the title.
pub fn table(models: &[ModelView<'_>]) -> String {
    let tables = models.iter().map(|model| {
        let title = match models.len() {
            1 => String::new(),
            _ => format!("{}\n", model_name(model.model())),
        };
        title + &align_columns(&rows(model))
    });
    tables.collect::<Vec<String>>().join("\n")
}

fn rows(model: &ModelView) -> Vec<Row> {
    let mut rows = vec![["name", "type", "bytes", "in RAM", "read from"].map(str::to_owned)];
    let mut by_location: Vec<(&str, u64)> = Vec::new();
    let mut all = Vec::new();
    for (id, tensor) in model.model().tensors() {
        let stats = tensor_stats(model, id);
        let parts = locations(&stats);
        for (name, bytes) in &parts {
            match by_location.iter_mut().find(|(known, _)| known == name) {
                Some((_, sum)) => *sum += bytes,
                None => by_location.push((name, *bytes)),
            }
        }
        let parts: Vec<&str> = parts.into_iter().map(|(name, _)| name).collect();
        rows.push([
            one_word(&escape(&tensor.name)),
            one_word(&tensor.ty.to_string()),
            stats.size_bytes.to_string(),
            bytes_in_ram(&stats),
            parts.join("+"),
        ]);
        all.push(Piece::Tensor(id));
    }
    let stats = model.stats(&all);
    let by_location = by_location
        .iter()
        .map(|(name, bytes)| format!("{name} {bytes}"));
    rows.push([
        format!("{} tensors", all.len()),
        String::new(),
        stats.size_bytes.to_string(),
        bytes_in_ram(&stats),
        by_location.collect::<Vec<String>>().join(", "),
    ]);
    rows
}

fn tensor_stats(model: &ModelView, tensor: TensorId) -> Stats {
    model.stats(&[Piece::Tensor(tensor)])
}

/// Returns the locations from which the engine reads a tensor, each with the number of bytes there.
/// A tensor that it reads from two locations counts fully in both.
fn locations(stats: &Stats) -> Vec<(&'static str, u64)> {
    // A tensor whose location is unknown is counted at the file.
    if stats.locations.assumed_file_bytes > 0 {
        return vec![(UNKNOWN, stats.size_bytes)];
    }
    let locations = stats.locations.all().into_iter();
    let locations = locations.filter(|(_, at)| at.bytes() > 0);
    locations
        .map(|(location, at)| match location {
            Location::Unknown => (UNKNOWN, at.bytes()),
            location => (location_word(location), at.bytes()),
        })
        .collect()
}

fn bytes_in_ram(stats: &Stats) -> String {
    match in_ram(&stats.locations) {
        Some(Amount::Exactly(bytes)) => bytes.to_string(),
        Some(Amount::AtLeast(bytes)) => format!(">={bytes}"),
        None => UNKNOWN.to_owned(),
    }
}

fn one_word(text: &str) -> String {
    text.replace(' ', "_")
}

/// Numbers are right-aligned and text is left-aligned.
fn align_columns(rows: &[Row]) -> String {
    let mut widths = [0; 5];
    for row in rows {
        for (width, text) in widths.iter_mut().zip(row) {
            *width = (*width).max(text.chars().count());
        }
    }
    let [names, types, sizes, in_ram, _] = widths;
    let names = names.min(MAX_NAME_WIDTH);
    let lines = rows.iter().map(|[name, ty, size, ram, from]| {
        format!("{name:names$}  {ty:types$}  {size:>sizes$}  {ram:>in_ram$}  {from}\n")
    });
    lines.collect()
}

/// Which columns of the table are complete.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Completeness {
    /// The location of every loaded tensor is known, or can't be determined.
    pub locations: bool,
    /// The same for the number of bytes in RAM.
    pub in_ram: bool,
}

pub fn completeness(session: &Session) -> Completeness {
    let mut completeness = Completeness {
        locations: true,
        in_ram: true,
    };
    for model in models(session) {
        for (id, tensor) in model.model().tensors() {
            let stats = tensor_stats(&model, id);
            completeness.locations &= stats.locations.assumed_file_bytes == 0 || tensor.skipped;
            let BytesByLocation {
                file,
                repacked,
                copied,
                ..
            } = stats.locations;
            let residencies = [file, repacked, copied];
            completeness.in_ram &= residencies.iter().all(|at| at.unknown_bytes == 0);
        }
    }
    completeness.locations |= unavailable_reason(session, Source::Tensors).is_some();
    completeness.in_ram |= unavailable_reason(session, Source::Ram).is_some();
    completeness
}

/// Returns all models that are loaded or loading, in their current state.
pub fn models(session: &Session) -> Vec<ModelView<'_>> {
    let models = session.models().into_iter();
    let models = models.filter(|id| session.load_state(*id) != Some(LoadState::Unloaded));
    models.filter_map(|id| session.current(id)).collect()
}

/// Whether the location of every tensor is unknown.
fn no_location_known(model: &ModelView) -> bool {
    let tensors = model.model().tensors();
    let all: Vec<Piece> = tensors.map(|(id, _)| Piece::Tensor(id)).collect();
    let stats = model.stats(&all);
    stats.locations.assumed_file_bytes == stats.size_bytes
}

/// Explains why there is no table if no loaded model was found.
pub fn no_model_message(session: &Session) -> String {
    if let Some(SourceState::Unavailable(reason @ Reason::BadFile(_))) =
        session.sources().get(&Source::Tensors)
    {
        return format!("The engine has a model, but {}.", reason_text(reason));
    }
    let what = match session.models().is_empty() {
        true => "No model was found in the engine. If it has one, pass its path with --model.",
        false => "The engine has no model loaded.",
    };
    format!(
        "{what} Some servers unload the model when they are idle and load it again for the next \
         request."
    )
}

/// Explains the unknown values in the table, one sentence for each reason.
pub fn explain_unknown_values(session: &Session) -> Vec<String> {
    const OF_THE_FILE: &str = "\"in RAM\" counts the page cache of the file";
    let completeness = completeness(session);
    let models = models(session);
    let mut messages = Vec::new();
    if let Some(reason) = unavailable_reason(session, Source::Tensors) {
        messages.push(format!("Tensor locations are unknown: {reason}."));
        messages.push(format!("The column {OF_THE_FILE}."));
    } else if !completeness.locations {
        messages.push(match session.engine().state {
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
        skipped.filter(|(id, _)| tensor_stats(model, *id).locations.assumed_file_bytes > 0)
    });
    match not_loaded.count() {
        0 => {}
        count => messages.push(format!(
            "{} not used by default. Examples are MTP layers and image encoders.",
            plural(count as u64, "tensor is", "tensors are")
        )),
    }
    if let Some(reason) = unavailable_reason(session, Source::Ram) {
        messages.push(format!("RAM usage is unknown: {reason}."));
    } else if !completeness.in_ram {
        messages.push("RAM usage is incomplete because the query took too long.".to_owned());
    }
    messages
}
