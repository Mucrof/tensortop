//! The `tensortop` command line program.

#![forbid(unsafe_code)]

mod attach;
mod doctor;
mod engines;
mod options;
mod record;
mod replay;
mod say;
mod show;

use std::io::{self, IsTerminal, Write};
use std::path::Path;
use std::process::ExitCode;

use anyhow::{Context, anyhow};
use clap::{CommandFactory, Parser};
use tt_view::terminal::{self, End};
use tt_view::{Colours, FileScreen};

use options::{Command, Options};

fn main() -> ExitCode {
    match Options::try_parse() {
        Ok(options) => finish(run(&options)),
        // clap also returns the output of `--help` and `--version` as an error.
        Err(answer) if !answer.use_stderr() => finish(print(&answer.render().to_string())),
        Err(error) => {
            say::say(&misunderstood(&error.render().to_string()));
            ExitCode::from(2)
        }
    }
}

fn run(options: &Options) -> anyhow::Result<End> {
    let on_terminal = io::stdout().is_terminal();
    match &options.command {
        None => print(&format!(
            "{}\n{}",
            engines::all(false),
            Options::command().render_help()
        )),
        Some(Command::Doctor) => print(&doctor::doctor()),
        Some(Command::Model { file }) => model(file, options.color.colours(on_terminal)),
        Some(Command::Attach { engine, record }) => {
            let colours = options.color.colours(on_terminal);
            attach::attach(engine, record.as_deref(), colours)
        }
        Some(Command::Show { engine }) => show::show(engine),
        Some(Command::Record {
            out,
            passes,
            engine,
        }) => record::record(out, engine, *passes),
        Some(Command::Replay { file, pass, print }) => {
            replay::replay(file, *pass, *print, options.color.colours(on_terminal))
        }
    }
}

/// Prints the error, if any, and returns the exit status.
fn finish(result: anyhow::Result<End>) -> ExitCode {
    match result {
        Ok(End::Quit) => ExitCode::SUCCESS,
        Ok(End::Signal(signal)) => signal.end_program(),
        // stdout was closed early, as in `tensortop model FILE | head`.
        Err(error) if is_closed_pipe(&error) => ExitCode::SUCCESS,
        Err(error) => {
            let sentence = say::without_numbers(&format!("{error:#}"));
            say::say(&format!("{}.", sentence.trim_end_matches('.')));
            ExitCode::FAILURE
        }
    }
}

fn is_closed_pipe(error: &anyhow::Error) -> bool {
    let error = error.downcast_ref::<io::Error>();
    error.is_some_and(|error| error.kind() == io::ErrorKind::BrokenPipe)
}

fn print(text: &str) -> anyhow::Result<End> {
    let mut out = io::stdout().lock();
    out.write_all(text.as_bytes())?;
    out.flush()?;
    Ok(End::Quit)
}

/// Condenses clap's error message to one line. The usage and the tip about values that look like
/// options are dropped, because no argument of tensortop starts with a dash.
fn misunderstood(message: &str) -> String {
    let left_out = ["Usage:", "For more information", "tip: to pass "];
    let what: Vec<String> = message
        .split("\n\n")
        .map(|part| part.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|part| !left_out.iter().any(|start| part.starts_with(start)))
        .collect();
    let what = what.join("; ");
    let what = what.strip_prefix("error: ").unwrap_or(&what);
    format!("Invalid command: {what}. Run \"tensortop --help\" for usage.")
}

fn model(file: &Path, colours: Colours) -> anyhow::Result<End> {
    let model =
        tt_model::open(file).map_err(|why| anyhow!("Cannot read {}: {why}", say::name(file)))?;
    let screen = FileScreen::new(colours);
    if io::stdout().is_terminal() {
        return terminal::browse(&model, screen).context("Cannot use the terminal");
    }
    let mut out = io::BufWriter::new(io::stdout().lock());
    terminal::print(&screen.printed(&model, 80), colours, &mut out)?;
    out.flush()?;
    Ok(End::Quit)
}
