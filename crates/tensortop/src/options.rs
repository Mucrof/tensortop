//! What can be said on the command line.

use std::ffi::OsStr;
use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};
use tt_view::Colours;

/// Shows which tensors a running inference engine uses, and where their bytes are.
#[derive(Parser, Debug)]
#[command(version, disable_help_subcommand = true)]
pub struct Options {
    #[command(subcommand)]
    pub command: Option<Command>,

    /// How many colours to use: auto, 24bit, 256, 16 or never.
    #[arg(long, global = true, value_enum, value_name = "HOW_MANY")]
    #[arg(
        default_value = "auto",
        hide_default_value = true,
        hide_possible_values = true
    )]
    pub color: ColorOption,
}

#[derive(Subcommand, Debug)]
pub enum Command {
    /// Draw the map of a model file, and say what one token would use
    ///
    /// On a terminal the map fills the screen until you press q. Into a file or a pipe
    /// it is printed as text.
    #[command(verbatim_doc_comment)]
    Model {
        /// A GGUF file, or any part of a model that is split into several.
        file: PathBuf,
    },
    /// Follow a running engine, and show what every pass uses
    ///
    /// Needs root. The engine goes on as it is, and nothing is left behind in it when
    /// you press q.
    ///
    /// Some programs start an engine for every model, as Ollama and the router of
    /// llama.cpp do. Name that program, and the map goes from one engine to the next,
    /// always to the one that works.
    #[command(verbatim_doc_comment)]
    Attach {
        #[command(flatten)]
        engine: Wanted,

        /// Record what is shown in this file.
        #[arg(long, value_name = "FILE")]
        record: Option<PathBuf>,
    },
    /// Print where every tensor is and how much of it is in RAM, and end
    ///
    /// Needs root. One line for each tensor, for scripts and for reading, and below
    /// them their sums. All amounts are in bytes. A pass of the engine tells where it
    /// reads its tensors, so an idle one needs a request meanwhile. Without a pass, the
    /// bytes in RAM are those of the file. What the GPU holds counts as in RAM.
    #[command(verbatim_doc_comment)]
    Show {
        #[command(flatten)]
        engine: Which,
    },
    /// Record a running engine, until it ends or you press Ctrl+C
    ///
    /// Needs root. The file belongs to whoever has called sudo.
    ///
    /// Some programs start an engine for every model, as Ollama and the router of
    /// llama.cpp do. Name that program, and the recording holds one engine after the
    /// other, always the one that works, until the program ends.
    #[command(verbatim_doc_comment)]
    Record {
        /// The file, which must not exist yet.
        #[arg(short, long, value_name = "FILE")]
        out: PathBuf,

        /// End after so many passes
        ///
        /// When the engine ends before, the exit status is 1.
        #[arg(long, value_name = "N", value_parser = pass_number, verbatim_doc_comment)]
        passes: Option<u64>,

        #[command(flatten)]
        engine: Wanted,
    },
    /// Play a recording at the speed at which it was made.
    Replay {
        /// A file that tensortop has recorded.
        file: PathBuf,

        /// Stay at this pass. Press space to go on
        ///
        /// Every model counts its own passes. When a recording has several
        /// models, this is the pass of the first one that has so many.
        #[arg(long, value_name = "N", value_parser = pass_number, verbatim_doc_comment)]
        pass: Option<u64>,

        /// Print that pass, or the last one, as text, and end.
        #[arg(long)]
        print: bool,
    },
    /// Try what this machine lets tensortop see, and say what is missing.
    ///
    /// Needs root for a full answer. No engine has to run.
    Doctor,
}

/// The engine that is wanted, and what is wanted of it.
#[derive(Args, Clone, Debug)]
pub struct Wanted {
    #[command(flatten)]
    pub engine: Which,

    /// Leave out the experts, so that the engine waits less
    ///
    /// Seeing which experts are used takes more of the engine's time than
    /// everything else together.
    #[arg(long, verbatim_doc_comment)]
    pub no_experts: bool,

    /// Read the words that go into each pass as well
    ///
    /// They are somebody's text, so tensortop leaves them alone unless you
    /// ask for them. When the engine answers several people at once, their
    /// words are mixed.
    #[arg(long, conflicts_with = "no_experts", verbatim_doc_comment)]
    pub text: bool,
}

/// One of the engines that run.
#[derive(Args, Clone, Debug)]
pub struct Which {
    /// The process, by number or name. Without it: the only engine
    ///
    /// It can also be the process that has started the engine.
    #[arg(value_name = "PID or NAME", verbatim_doc_comment)]
    pub process: Option<String>,

    /// The model file, when the engine does not show it
    ///
    /// Can be given once for every model that the engine has loaded.
    #[arg(long, value_name = "FILE", verbatim_doc_comment)]
    pub model: Vec<PathBuf>,
}

fn pass_number(text: &str) -> Result<u64, &'static str> {
    let number = text.parse().ok().filter(|number| *number > 0);
    number.ok_or("the passes are counted 1, 2, 3 and so on")
}

#[derive(ValueEnum, Clone, Copy, PartialEq, Eq, Debug)]
pub enum ColorOption {
    Auto,
    #[value(name = "24bit")]
    Full,
    #[value(name = "256")]
    Of256,
    #[value(name = "16")]
    Of16,
    Never,
}

impl ColorOption {
    /// `on_terminal` says whether the picture goes to a terminal. A file gets colours only when they
    /// were asked for.
    pub fn colours(self, on_terminal: bool) -> Colours {
        match self {
            ColorOption::Auto if on_terminal => {
                let of = std::env::var_os;
                detect(
                    of("NO_COLOR").as_deref(),
                    of("COLORTERM").as_deref(),
                    of("TERM").as_deref(),
                )
            }
            ColorOption::Auto | ColorOption::Never => Colours::None,
            ColorOption::Full => Colours::Full,
            ColorOption::Of256 => Colours::Of256,
            ColorOption::Of16 => Colours::Of16,
        }
    }
}

/// How many colours the terminal has, as far as the environment says it. An empty NO_COLOR does not
/// count.
fn detect(no_color: Option<&OsStr>, colorterm: Option<&OsStr>, term: Option<&OsStr>) -> Colours {
    let text = |value: Option<&OsStr>| value.unwrap_or_default().to_string_lossy().into_owned();
    let term = text(term);
    if !text(no_color).is_empty() || term.is_empty() || term == "dumb" {
        Colours::None
    } else if ["truecolor", "24bit"].contains(&text(colorterm).as_str()) {
        Colours::Full
    } else if term.contains("256color") {
        Colours::Of256
    } else {
        Colours::Of16
    }
}

#[cfg(test)]
mod tests {
    use clap::CommandFactory;

    use super::*;

    #[test]
    fn the_options_do_not_contradict_each_other() {
        Options::command().debug_assert();
    }

    #[test]
    fn the_help_fits_the_smallest_window() {
        let mut help = vec![Options::command().render_help().to_string()];
        for mut command in Options::command().get_subcommands().cloned() {
            help.push(command.render_help().to_string());
            help.push(command.render_long_help().to_string());
        }
        assert!(help.len() > 1);
        for line in help.iter().flat_map(|help| help.lines()) {
            assert!(line.chars().count() <= 80, "too long: {line}");
        }
    }

    #[test]
    fn colours_follow_the_environment() {
        // NO_COLOR, COLORTERM, TERM
        let table = [
            (None, None, None, Colours::None),
            (None, None, Some("dumb"), Colours::None),
            (None, Some("truecolor"), Some("dumb"), Colours::None),
            (None, None, Some("linux"), Colours::Of16),
            (None, None, Some("xterm"), Colours::Of16),
            (None, None, Some("xterm-256color"), Colours::Of256),
            (None, Some("yes"), Some("screen-256color"), Colours::Of256),
            (
                None,
                Some("truecolor"),
                Some("xterm-256color"),
                Colours::Full,
            ),
            (None, Some("24bit"), Some("xterm"), Colours::Full),
            (
                Some("1"),
                Some("truecolor"),
                Some("xterm-256color"),
                Colours::None,
            ),
            (Some("0"), None, Some("xterm"), Colours::None),
            (Some(""), None, Some("xterm-256color"), Colours::Of256),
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
    fn a_file_gets_colours_only_when_they_were_asked_for() {
        assert_eq!(ColorOption::Auto.colours(false), Colours::None);
        assert_eq!(ColorOption::Of256.colours(false), Colours::Of256);
        assert_eq!(ColorOption::Never.colours(true), Colours::None);
    }
}
