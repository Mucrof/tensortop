//! Prints how much of its model an engine used while it was recorded.

use std::fs::File;
use std::path::Path;

use anyhow::{Context, anyhow, bail};
use tt_session::recording::Reader;
use tt_session::{Observation, Session};

use crate::message;
use crate::replay::{self, MAX_HISTORY_BYTES};

/// Returns one report for each engine and model that has generated text.
pub fn report(file: &Path) -> anyhow::Result<String> {
    let error_text = || format!("Cannot create a report from {}", message::file_name(file));
    let (reports, is_truncated) = read(file).with_context(error_text)?;
    if reports.is_empty() {
        return Err(anyhow!("it contains no generated text")).with_context(error_text);
    }
    if is_truncated {
        message::print_message(
            "The recording is truncated, for example because of a crash. \
             The report covers everything before the cut.",
        );
    }
    Ok(reports.join("\n"))
}

/// Returns the reports, and whether the recording is truncated.
fn read(file: &Path) -> anyhow::Result<(Vec<String>, bool)> {
    let recording = File::open(file).map_err(|error| anyhow!(message::file_error(&error)))?;
    let lines = Reader::new(recording).map_err(|error| anyhow!(message::file_error(&error)));
    let mut lines = lines?;
    let (mut session, mut reports) = (Session::new(MAX_HISTORY_BYTES), Vec::new());
    while let Some(line) = lines.next() {
        let observation = line.map_err(replay::read_error)?;
        // Each engine in a recording has its own session.
        if matches!(observation, Observation::Start(_)) {
            reports.extend(tt_view::report::reports(&session));
            session = Session::new(MAX_HISTORY_BYTES);
        }
        if let Err(error) = session.observe(observation) {
            bail!(replay::contradiction(lines.number(), &error));
        }
    }
    if session.start().is_none() {
        bail!("the recording is empty");
    }
    reports.extend(tt_view::report::reports(&session));
    Ok((reports, lines.is_truncated()))
}
