//! Text output for the list of running engines.

use crate::canvas::{display_width, wrap};
use crate::format::{bytes, escape};

/// A running engine.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct RunningEngine {
    pub pid: u32,
    pub program: String,
    /// Names and sizes in bytes.
    pub models: Vec<(String, u64)>,
    /// Why tensortop can't attach to it, worded as the end of a sentence.
    pub problem: Option<String>,
    /// Why its passes can't be traced, if tensortop can attach to it anyway.
    pub limitation: Option<String>,
}

/// Which processes tensortop was able to inspect.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Visibility {
    All,
    /// Only those of the current user, because tensortop doesn't run as root.
    Own,
    /// Not all of them, although tensortop runs as root.
    Some,
}

/// Returns one line per model with the PID, the program, and the model's size and name. An engine
/// can have no model at the moment, or one whose file can't be found.
pub fn list(engines: &[RunningEngine]) -> Vec<String> {
    let models = engines.iter().flat_map(|engine| &engine.models);
    let pids = max_width(engines.iter().map(|engine| engine.pid.to_string()));
    let programs = max_width(engines.iter().map(|engine| escape(&engine.program)));
    let sizes = max_width(models.map(|(_, size)| bytes(*size)));
    let mut lines = Vec::new();
    for engine in engines {
        let program = escape(&engine.program);
        let mut first_part = format!("  {:>pids$}  {program:programs$}", engine.pid);
        if engine.models.is_empty() {
            lines.push(format!("{first_part}  no model found"));
        }
        for (name, size) in &engine.models {
            let size = bytes(*size);
            lines.push(format!("{first_part}  {size:>sizes$}  {}", escape(name)));
            // The process is only shown in front of its first model.
            first_part = " ".repeat(first_part.chars().count());
        }
        let problem = engine
            .problem
            .as_ref()
            .map(|reason| ("can't attach", reason));
        let limitation = engine.limitation.as_ref();
        let limitation = limitation.map(|reason| ("passes can't be traced", reason));
        if let Some((what, reason)) = problem.or(limitation) {
            let indent = " ".repeat(2 + pids + 2);
            let reason = format!("{what}: {}.", escape(reason));
            let wrapped = wrap(&reason, 80_u16.saturating_sub(display_width(&indent)));
            lines.extend(wrapped.iter().map(|line| format!("{indent}{line}")));
        }
    }
    lines
}

fn max_width(texts: impl Iterator<Item = String>) -> usize {
    texts.map(|text| text.chars().count()).max().unwrap_or(0)
}

/// Returns the list of engines, followed by what the user can do next.
pub fn page(engines: &[RunningEngine], visibility: Visibility) -> String {
    let mut lines = Vec::new();
    if engines.is_empty() {
        let nothing = match visibility {
            Visibility::All => "No supported engine is running.",
            Visibility::Own => "None of your processes is a supported engine.",
            Visibility::Some => "No engine was found.",
        };
        lines.push(nothing.to_owned());
        let known = [
            "tensortop supports llama.cpp and programs that use it.",
            "Ollama starts its engine with the first request. To wait for it, run",
            "\"sudo tensortop attach ollama\".",
        ];
        lines.extend(known.map(str::to_owned));
    } else {
        lines.push("Running engines:".to_owned());
        lines.push(String::new());
        lines.extend(list(engines));
        lines.push(String::new());
    }
    let mut traceable = engines.iter().filter(|engine| engine.problem.is_none());
    if let Some(engine) = traceable.next() {
        let others = traceable.next().is_some();
        let which = if others { "the first one" } else { "it" };
        lines.push(format!(
            "Run \"sudo tensortop attach {}\" to trace {which}.",
            engine.pid
        ));
    }
    let missing: &[&str] = match visibility {
        Visibility::All => &[],
        Visibility::Own => &["Run \"sudo tensortop\" to include the engines of other users."],
        Visibility::Some => &[
            "Some processes can't be inspected, even as root. This is normal",
            "in a container.",
        ],
    };
    lines.extend(missing.iter().map(|line| (*line).to_owned()));
    let page = lines.join("\n");
    format!("{}\n", page.trim_end())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn engine(pid: u32, program: &str, models: &[(&str, u64)]) -> RunningEngine {
        let models = models
            .iter()
            .map(|(name, size)| ((*name).to_owned(), *size));
        RunningEngine {
            pid,
            program: program.to_owned(),
            models: models.collect(),
            problem: None,
            limitation: None,
        }
    }

    fn with_problem(engine: RunningEngine, reason: &str) -> RunningEngine {
        RunningEngine {
            problem: Some(reason.to_owned()),
            ..engine
        }
    }

    #[test]
    fn list_shows_process_models_and_errors() {
        let large = ("OLMoE-1B-7B-0924-Q4_K_M.gguf", 4_213_000_000);
        let small = ("stories15M-q4_0.gguf", 19_080_000);
        let engines = [
            engine(9417, "llama-server", &[large, small]),
            engine(1_417_100, "koboldcpp", &[small]),
            with_problem(
                engine(1_417_200, "llama\u{1b}[2J", &[large]),
                "its ggml version is not supported: the compute graph has no \u{1b}[31mtensors",
            ),
            engine(1_417_300, "llama-server", &[]),
            RunningEngine {
                limitation: Some("it has no symbols of ggml, llama.cpp's library".to_owned()),
                ..engine(1_417_400, "other", &[small])
            },
        ];
        let expected = r#"
Running engines:

     9417  llama-server    3.92 GiB  OLMoE-1B-7B-0924-Q4_K_M.gguf
                             18 MiB  stories15M-q4_0.gguf
  1417100  koboldcpp         18 MiB  stories15M-q4_0.gguf
  1417200  llama\u{1b}[2J  3.92 GiB  OLMoE-1B-7B-0924-Q4_K_M.gguf
           can't attach: its ggml version is not supported: the compute graph
           has no \u{1b}[31mtensors.
  1417300  llama-server    no model found
  1417400  other             18 MiB  stories15M-q4_0.gguf
           passes can't be traced: it has no symbols of ggml, llama.cpp's
           library.

Run "sudo tensortop attach 9417" to trace the first one.
"#;
        assert_eq!(page(&engines, Visibility::All), expected.trim_start());
    }

    #[test]
    fn footer_shows_next_steps_and_missing_permissions() {
        let one = engine(9417, "llama-server", &[("a.gguf", 1 << 30)]);
        let with_two_ggml = with_problem(one.clone(), "it has loaded ggml 2 times");
        let hints = |engines: &[&RunningEngine], visibility| {
            let engines: Vec<RunningEngine> = engines.iter().copied().cloned().collect();
            let page = page(&engines, visibility);
            page.rsplit("\n\n").next().unwrap().to_owned()
        };
        let attach = "Run \"sudo tensortop attach 9417\" to trace it.\n";
        let own = "Run \"sudo tensortop\" to include the engines of other users.\n";
        let some =
            "Some processes can't be inspected, even as root. This is normal\nin a container.\n";
        let supported = "tensortop supports llama.cpp and programs that use it.\n\
                         Ollama starts its engine with the first request. To wait for it, run\n\
                         \"sudo tensortop attach ollama\".\n";
        assert_eq!(hints(&[&one, &with_two_ggml], Visibility::All), attach);
        assert_eq!(hints(&[&one], Visibility::Own), [attach, own].concat());
        assert_eq!(hints(&[&with_two_ggml], Visibility::Some), some);
        let nothing = "No supported engine is running.\n";
        assert_eq!(hints(&[], Visibility::All), [nothing, supported].concat());
        let nothing = "None of your processes is a supported engine.\n";
        assert_eq!(
            hints(&[], Visibility::Own),
            [nothing, supported, own].concat()
        );
        let nothing = "No engine was found.\n";
        assert_eq!(
            hints(&[], Visibility::Some),
            [nothing, supported, some].concat()
        );
        let page = page(&[with_two_ggml], Visibility::All);
        assert!(page.ends_with("can't attach: it has loaded ggml 2 times.\n"));
    }

    #[test]
    fn lines_fit_into_80_columns() {
        let reason = "its ggml version is not supported: the compute graph is empty ".repeat(3);
        let engine = with_problem(engine(4_194_304, "llama-server", &[]), reason.trim_end());
        for engines in [vec![], vec![engine]] {
            for visibility in [Visibility::All, Visibility::Own, Visibility::Some] {
                for line in page(&engines, visibility).lines() {
                    assert!(display_width(line) <= 80, "{line}");
                }
            }
        }
    }
}
