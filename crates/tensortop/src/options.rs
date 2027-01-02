//! Command line options.

use std::ffi::{OsStr, OsString};
use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};
use tt_view::ColorSupport;

/// Shows which tensors a running llama.cpp engine uses and where they are stored.
#[derive(Parser, Debug)]
#[command(version, disable_help_subcommand = true)]
pub struct Options {
    #[command(subcommand)]
    pub command: Option<Command>,

    /// Color mode: auto, 24bit, 256, 16 or never.
    #[arg(long, global = true, value_enum, value_name = "MODE")]
    #[arg(
        default_value = "auto",
        hide_default_value = true,
        hide_possible_values = true
    )]
    pub color: ColorOption,
}

#[derive(Subcommand, Debug)]
pub enum Command {
    /// Show the map of a model file and what one token would use
    ///
    /// Fills the terminal until you press q. If the output is redirected, the map is
    /// printed as text.
    #[command(verbatim_doc_comment)]
    Model {
        /// A GGUF file. For a split model, any of its parts.
        file: PathBuf,
    },
    /// Trace a running engine and show a live map
    ///
    /// Needs root. The engine keeps running unmodified, and all probes are removed
    /// when you press q.
    ///
    /// Ollama and the llama.cpp router start one engine per model. Select the parent
    /// process, and the map always shows the engine that is working.
    #[command(verbatim_doc_comment)]
    Attach {
        #[command(flatten)]
        engine: TraceArgs,

        /// Also record to this file.
        #[arg(long, value_name = "FILE")]
        record: Option<PathBuf>,
    },
    /// Start an engine and show a live map from the beginning
    ///
    /// Needs root. Put the engine's command line after the options of tensortop:
    ///
    ///     sudo tensortop run --text llama-server -m FILE.gguf
    ///
    /// The engine runs as the user who ran sudo and gets no input. When you press q,
    /// it is stopped together with everything that the command has started.
    ///
    /// sudo removes most environment variables. Specify them after sudo:
    ///
    ///     sudo CUDA_VISIBLE_DEVICES=0 tensortop run llama-server -m FILE.gguf
    #[command(verbatim_doc_comment)]
    Run(RunArgs),
    /// Print the location of each tensor and how much of it is in RAM
    ///
    /// Needs root. Prints one line per tensor and a total, with all sizes in bytes.
    /// The engine may be idle. GPU memory counts as RAM.
    #[command(verbatim_doc_comment)]
    Show {
        #[command(flatten)]
        engine: EngineArgs,
    },
    /// Record an engine until it exits or you press Ctrl+C
    ///
    /// Needs root. The file will be owned by the user who ran sudo.
    ///
    /// Ollama and the llama.cpp router start one engine per model. Select the parent
    /// process to record whichever engine is working, until the parent exits.
    #[command(verbatim_doc_comment)]
    Record {
        /// The output file. It must not exist yet.
        #[arg(short, long, value_name = "FILE")]
        out: PathBuf,

        /// Stop after this number of passes
        ///
        /// Passes of encoders for images and audio don't count. The exit status
        /// is 1 if the engine exits earlier.
        #[arg(long, value_name = "N", value_parser = pass_number, verbatim_doc_comment)]
        passes: Option<u64>,

        #[command(flatten)]
        engine: TraceArgs,
    },
    /// Play a recording at its original speed.
    Replay {
        /// A file written by "tensortop record".
        file: PathBuf,

        /// Start paused at this pass
        ///
        /// Passes are numbered per model. If the recording has several models,
        /// this selects the first one with enough passes.
        #[arg(long, value_name = "N", value_parser = pass_number, verbatim_doc_comment)]
        pass: Option<u64>,

        /// Print the pass as text and exit. The default is the last pass.
        #[arg(long)]
        print: bool,
    },
    /// Print how much of the model was used and how much RAM it needs
    ///
    /// Shows the working set of several consecutive tokens, and how much would have
    /// to be read from disk for each token if the machine had less RAM.
    #[command(verbatim_doc_comment)]
    Report {
        /// A file written by "tensortop record".
        file: PathBuf,
    },
    /// Check what works on this machine
    ///
    /// Needs root for a complete result. No engine has to be running.
    Doctor,
}

/// Engine selection and tracing options.
#[derive(Args, Clone, Debug)]
pub struct TraceArgs {
    #[command(flatten)]
    pub engine: EngineArgs,

    #[command(flatten)]
    pub options: TraceOptions,
}

#[derive(Args, Debug)]
pub struct RunArgs {
    /// The command that starts the engine, with its options.
    #[arg(required = true, trailing_var_arg = true, value_name = "COMMAND")]
    pub command: Vec<OsString>,

    /// The model file, if tensortop doesn't detect it
    ///
    /// Can be repeated if the engine loads several models.
    #[arg(long, value_name = "FILE", verbatim_doc_comment)]
    pub model: Vec<PathBuf>,

    #[command(flatten)]
    pub options: TraceOptions,

    /// Also record to this file.
    #[arg(long, value_name = "FILE")]
    pub record: Option<PathBuf>,

    /// Write the engine's output to this file
    ///
    /// It must not exist yet. By default, only the last lines are kept, and
    /// they are printed at the end if the engine has exited by itself.
    #[arg(long, value_name = "FILE", verbatim_doc_comment)]
    pub engine_output: Option<PathBuf>,
}

/// What to trace.
#[derive(Args, Clone, Copy, Debug)]
pub struct TraceOptions {
    /// Don't trace the experts, to reduce the overhead
    ///
    /// Tracing the experts costs more than everything else together.
    #[arg(long, verbatim_doc_comment)]
    pub no_experts: bool,

    /// Also capture the text of each pass
    ///
    /// This is off by default because the text is private. If the engine
    /// processes several requests in parallel, their text is mixed.
    #[arg(long, conflicts_with = "no_experts", verbatim_doc_comment)]
    pub text: bool,

    /// Also check which tensors and experts are accessed
    ///
    /// Useful for engines whose passes can't be traced. Four times a second,
    /// tensortop checks one page of each tensor and expert and clears its
    /// accessed bit. This is off by default because it slows the engine down
    /// slightly and can influence which pages the kernel evicts.
    #[arg(long, verbatim_doc_comment)]
    pub accessed_bits: bool,
}

/// Selects one of the running engines.
#[derive(Args, Clone, Debug)]
pub struct EngineArgs {
    /// PID or name of the engine, or of the process that started it
    ///
    /// Can be omitted if only one engine is running.
    #[arg(value_name = "PID or NAME", verbatim_doc_comment)]
    pub process: Option<String>,

    /// The model file, if tensortop doesn't detect it
    ///
    /// Can be repeated if the engine has several models loaded.
    #[arg(long, value_name = "FILE", verbatim_doc_comment)]
    pub model: Vec<PathBuf>,
}

fn pass_number(text: &str) -> Result<u64, &'static str> {
    let number = text.parse().ok().filter(|number| *number > 0);
    number.ok_or("passes are numbered from 1")
}

#[derive(ValueEnum, Clone, Copy, PartialEq, Eq, Debug)]
pub enum ColorOption {
    Auto,
    #[value(name = "24bit")]
    Full,
    #[value(name = "256")]
    Ansi256,
    #[value(name = "16")]
    Ansi16,
    Never,
}

impl ColorOption {
    /// Resolves `auto`. Output to a file or a pipe only gets colors if they were requested
    /// explicitly.
    pub fn resolve(self, on_terminal: bool) -> ColorSupport {
        match self {
            ColorOption::Auto if on_terminal => {
                let env = std::env::var_os;
                detect(
                    env("NO_COLOR").as_deref(),
                    env("COLORTERM").as_deref(),
                    env("TERM").as_deref(),
                )
            }
            ColorOption::Auto | ColorOption::Never => ColorSupport::None,
            ColorOption::Full => ColorSupport::Full,
            ColorOption::Ansi256 => ColorSupport::Ansi256,
            ColorOption::Ansi16 => ColorSupport::Ansi16,
        }
    }
}

/// Detects the color support of the terminal from environment variables. An empty `NO_COLOR` is
/// ignored, as the convention requires.
fn detect(
    no_color: Option<&OsStr>,
    colorterm: Option<&OsStr>,
    term: Option<&OsStr>,
) -> ColorSupport {
    let text = |value: Option<&OsStr>| value.unwrap_or_default().to_string_lossy().into_owned();
    let term = text(term);
    if !text(no_color).is_empty() || term.is_empty() || term == "dumb" {
        ColorSupport::None
    } else if ["truecolor", "24bit"].contains(&text(colorterm).as_str()) {
        ColorSupport::Full
    } else if term.contains("256color") {
        ColorSupport::Ansi256
    } else {
        ColorSupport::Ansi16
    }
}

#[cfg(test)]
mod tests {
    use clap::CommandFactory;

    use super::*;

    #[test]
    fn clap_definition_is_valid() {
        Options::command().debug_assert();
    }

    #[test]
    fn help_fits_in_80_columns() {
        let mut help_texts = vec![Options::command().render_help().to_string()];
        for mut command in Options::command().get_subcommands().cloned() {
            help_texts.push(command.render_help().to_string());
            help_texts.push(command.render_long_help().to_string());
        }
        assert!(help_texts.len() > 1);
        for line in help_texts.iter().flat_map(|text| text.lines()) {
            assert!(line.chars().count() <= 80, "too long: {line}");
        }
    }

    #[test]
    fn color_detection_follows_the_environment() {
        // NO_COLOR, COLORTERM, TERM
        let table = [
            (None, None, None, ColorSupport::None),
            (None, None, Some("dumb"), ColorSupport::None),
            (None, Some("truecolor"), Some("dumb"), ColorSupport::None),
            (None, None, Some("linux"), ColorSupport::Ansi16),
            (None, None, Some("xterm"), ColorSupport::Ansi16),
            (None, None, Some("xterm-256color"), ColorSupport::Ansi256),
            (
                None,
                Some("yes"),
                Some("screen-256color"),
                ColorSupport::Ansi256,
            ),
            (
                None,
                Some("truecolor"),
                Some("xterm-256color"),
                ColorSupport::Full,
            ),
            (None, Some("24bit"), Some("xterm"), ColorSupport::Full),
            (
                Some("1"),
                Some("truecolor"),
                Some("xterm-256color"),
                ColorSupport::None,
            ),
            (Some("0"), None, Some("xterm"), ColorSupport::None),
            (
                Some(""),
                None,
                Some("xterm-256color"),
                ColorSupport::Ansi256,
            ),
        ];
        for (no_color, colorterm, term, expected) in table {
            let found = detect(
                no_color.map(OsStr::new),
                colorterm.map(OsStr::new),
                term.map(OsStr::new),
            );
            assert_eq!(found, expected, "{no_color:?} {colorterm:?} {term:?}");
        }
    }

    #[test]
    fn files_get_no_colors_unless_requested() {
        assert_eq!(ColorOption::Auto.resolve(false), ColorSupport::None);
        assert_eq!(ColorOption::Ansi256.resolve(false), ColorSupport::Ansi256);
        assert_eq!(ColorOption::Never.resolve(true), ColorSupport::None);
    }
}
