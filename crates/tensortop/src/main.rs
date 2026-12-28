//! The `tensortop` command line program.

#![forbid(unsafe_code)]

mod attach;
mod doctor;
mod engines;
mod message;
mod options;
mod record;
mod replay;
mod report;
mod run;
mod show;
mod user_file;

use std::io::{self, IsTerminal, Write};
use std::path::Path;
use std::process::ExitCode;

use anyhow::{Context, anyhow};
use clap::{CommandFactory, Parser};
use tt_model::Model;
use tt_view::terminal::{self, ExitReason};
use tt_view::{ColorSupport, FileScreen};

use options::{Command, Options};

fn main() -> ExitCode {
    match Options::try_parse() {
        Ok(options) => finish(run(&options)),
        // clap also returns the output of `--help` and `--version` as an error.
        Err(answer) if !answer.use_stderr() => finish(print(&answer.render().to_string())),
        Err(error) => {
            message::print_message(&usage_error(&error.render().to_string()));
            ExitCode::from(2)
        }
    }
}

fn run(options: &Options) -> anyhow::Result<ExitReason> {
    let on_terminal = io::stdout().is_terminal();
    match &options.command {
        None => print(&format!(
            "{}\n{}",
            engines::all(false),
            Options::command().render_help()
        )),
        Some(Command::Doctor) => print(&doctor::doctor()),
        Some(Command::Model { file }) => model(file, options.color.resolve(on_terminal)),
        Some(Command::Attach { engine, record }) => {
            let colors = options.color.resolve(on_terminal);
            attach::attach(engine, record.as_deref(), colors)
        }
        Some(Command::Run(args)) => run::run(args, options.color.resolve(on_terminal)),
        Some(Command::Show { engine }) => show::show(engine),
        Some(Command::Record {
            out,
            passes,
            engine,
        }) => record::record(out, engine, *passes),
        Some(Command::Replay { file, pass, print }) => {
            replay::replay(file, *pass, *print, options.color.resolve(on_terminal))
        }
        Some(Command::Report { file }) => print(&report::report(file)?),
    }
}

/// Prints the error, if any, and returns the exit status.
fn finish(result: anyhow::Result<ExitReason>) -> ExitCode {
    match result {
        Ok(ExitReason::Quit) => ExitCode::SUCCESS,
        Ok(ExitReason::Signal(signal)) => signal.end_program(),
        // stdout was closed early, as in `tensortop model FILE | head`.
        Err(error) if is_closed_pipe(&error) => ExitCode::SUCCESS,
        Err(error) => {
            let message = message::without_error_number(&format!("{error:#}"));
            message::print_message(&format!("{}.", message.trim_end_matches('.')));
            ExitCode::FAILURE
        }
    }
}

fn is_closed_pipe(error: &anyhow::Error) -> bool {
    let error = error.downcast_ref::<io::Error>();
    error.is_some_and(|error| error.kind() == io::ErrorKind::BrokenPipe)
}

fn print(text: &str) -> anyhow::Result<ExitReason> {
    let mut out = io::stdout().lock();
    out.write_all(text.as_bytes())?;
    out.flush()?;
    Ok(ExitReason::Quit)
}

/// Condenses clap's error message to one line. The usage and the tip about values that look like
/// options are dropped, because no argument of tensortop starts with a dash.
fn usage_error(message: &str) -> String {
    let skipped_prefixes = ["Usage:", "For more information", "tip: to pass "];
    let is_skipped = |line: &&str| skipped_prefixes.iter().any(|start| line.starts_with(start));
    let paragraph = |text: &str| {
        let lines = text.lines().map(str::trim).filter(|line| !is_skipped(line));
        lines.collect::<Vec<_>>().join(" ").trim().to_owned()
    };
    let parts = message.split("\n\n").map(paragraph);
    let what: Vec<String> = parts.filter(|part| !part.is_empty()).collect();
    let what = what.join("; ");
    let what = what.strip_prefix("error: ").unwrap_or(&what);
    format!("Invalid command: {what}. Run \"tensortop --help\" for usage.")
}

fn open_model(file: &Path) -> anyhow::Result<Model> {
    let model = tt_model::open(file);
    model.map_err(|error| anyhow!("Cannot read {}: {error}", message::file_name(file)))
}

fn model(file: &Path, colors: ColorSupport) -> anyhow::Result<ExitReason> {
    let model = open_model(file)?;
    let screen = FileScreen::new(colors);
    if io::stdout().is_terminal() {
        return terminal::show_file(&model, screen).context("Cannot use the terminal");
    }
    let mut out = io::BufWriter::new(io::stdout().lock());
    terminal::print(&screen.draw_full(&model, 80), colors, &mut out)?;
    out.flush()?;
    Ok(ExitReason::Quit)
}
