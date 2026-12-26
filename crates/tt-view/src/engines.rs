//! The list of the engines that run, as text.

use crate::paper::{columns, wrap};
use crate::words::{bytes, plain};

/// An engine that runs.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Running {
    /// The number of its process.
    pub pid: u32,
    pub program: String,
    /// The names of its models, and their sizes in bytes.
    pub models: Vec<(String, u64)>,
    /// The end of the sentence that says why it cannot be followed.
    pub why_not: Option<String>,
}

/// Into which processes tensortop could look.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Seen {
    All,
    /// Those of the user who has started it, because it does not run as root.
    Own,
    /// Some were closed to it, although it runs as root.
    Some,
}

/// The number of each process, the program, and the size and the name of each of its models.
pub fn list(engines: &[Running]) -> Vec<String> {
    let models = engines.iter().flat_map(|engine| &engine.models);
    let pids = widest(engines.iter().map(|engine| engine.pid.to_string()));
    let programs = widest(engines.iter().map(|engine| plain(&engine.program)));
    let sizes = widest(models.map(|(_, size)| bytes(*size)));
    let mut lines = Vec::new();
    for engine in engines {
        let program = plain(&engine.program);
        let mut front = format!("  {:>pids$}  {program:programs$}", engine.pid);
        if engine.models.is_empty() {
            lines.push(front.trim_end().to_owned());
        }
        for (name, size) in &engine.models {
            let size = bytes(*size);
            lines.push(format!("{front}  {size:>sizes$}  {}", plain(name)));
            // The process stands in front of its first model only.
            front = " ".repeat(front.chars().count());
        }
        if let Some(why) = &engine.why_not {
            let indent = " ".repeat(2 + pids + 2);
            let why = format!("tensortop cannot follow it: {}.", plain(why));
            let why = wrap(&why, 80_u16.saturating_sub(columns(&indent)));
            lines.extend(why.iter().map(|line| format!("{indent}{line}")));
        }
    }
    lines
}

fn widest(texts: impl Iterator<Item = String>) -> usize {
    texts.map(|text| text.chars().count()).max().unwrap_or(0)
}

/// The list, and what can be done with it.
pub fn page(engines: &[Running], seen: Seen) -> String {
    let mut lines = Vec::new();
    if engines.is_empty() {
        let nothing = match seen {
            Seen::All => "No engine runs here that tensortop knows.",
            Seen::Own => "No engine of yours runs here that tensortop knows.",
            Seen::Some => "tensortop has found no engine here.",
        };
        lines.push(nothing.to_owned());
        let known = "It knows llama.cpp and the programs that are built on it.";
        lines.push(known.to_owned());
    } else {
        lines.push("Engines that run here:".to_owned());
        lines.push(String::new());
        lines.extend(list(engines));
        lines.push(String::new());
    }
    let mut can_be_followed = engines.iter().filter(|engine| engine.why_not.is_none());
    if let Some(engine) = can_be_followed.next() {
        let others = can_be_followed.next().is_some();
        let which = if others { "the first of them" } else { "it" };
        lines.push(format!(
            "Run \"sudo tensortop attach {}\" to follow {which}.",
            engine.pid
        ));
    }
    let missing: &[&str] = match seen {
        Seen::All => &[],
        Seen::Own => &["Engines of other users are shown to root only: run \"sudo tensortop\"."],
        Seen::Some => &[
            "Some processes are closed to tensortop, although it runs as root. That is usual",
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

    fn engine(pid: u32, program: &str, models: &[(&str, u64)]) -> Running {
        let models = models
            .iter()
            .map(|(name, size)| ((*name).to_owned(), *size));
        Running {
            pid,
            program: program.to_owned(),
            models: models.collect(),
            why_not: None,
        }
    }

    fn cannot(engine: Running, why: &str) -> Running {
        Running {
            why_not: Some(why.to_owned()),
            ..engine
        }
    }

    #[test]
    fn every_engine_stands_in_the_list_with_all_that_is_known_of_it() {
        let large = ("OLMoE-1B-7B-0924-Q4_K_M.gguf", 4_213_000_000);
        let small = ("stories15M-q4_0.gguf", 19_080_000);
        let engines = [
            engine(9417, "llama-server", &[large, small]),
            engine(1_417_100, "koboldcpp", &[small]),
            cannot(
                engine(1_417_200, "llama\u{1b}[2J", &[large]),
                "its version of ggml is not one that tensortop knows, because the work list has \
                 no \u{1b}[31mtensors",
            ),
            cannot(
                engine(1_417_300, "llama-server", &[]),
                "no model file was found in it",
            ),
        ];
        let expected = r#"
Engines that run here:

     9417  llama-server    3.92 GiB  OLMoE-1B-7B-0924-Q4_K_M.gguf
                             18 MiB  stories15M-q4_0.gguf
  1417100  koboldcpp         18 MiB  stories15M-q4_0.gguf
  1417200  llama\u{1b}[2J  3.92 GiB  OLMoE-1B-7B-0924-Q4_K_M.gguf
           tensortop cannot follow it: its version of ggml is not one that
           tensortop knows, because the work list has no \u{1b}[31mtensors.
  1417300  llama-server
           tensortop cannot follow it: no model file was found in it.

Run "sudo tensortop attach 9417" to follow the first of them.
"#;
        assert_eq!(page(&engines, Seen::All), expected.trim_start());
    }

    #[test]
    fn below_the_list_stands_what_can_be_done_and_what_is_missing() {
        let one = engine(9417, "llama-server", &[("a.gguf", 1 << 30)]);
        let of_no_use = cannot(one.clone(), "it has loaded ggml 2 times");
        let below = |engines: &[&Running], seen| {
            let engines: Vec<Running> = engines.iter().copied().cloned().collect();
            let page = page(&engines, seen);
            page.rsplit("\n\n").next().unwrap().to_owned()
        };
        let follow = "Run \"sudo tensortop attach 9417\" to follow it.\n";
        let own = "Engines of other users are shown to root only: run \"sudo tensortop\".\n";
        let some = "Some processes are closed to tensortop, although it runs as root. \
                    That is usual\nin a container.\n";
        let knows = "It knows llama.cpp and the programs that are built on it.\n";
        assert_eq!(below(&[&one, &of_no_use], Seen::All), follow);
        assert_eq!(below(&[&one], Seen::Own), [follow, own].concat());
        assert_eq!(below(&[&of_no_use], Seen::Some), some);
        let nothing = "No engine runs here that tensortop knows.\n";
        assert_eq!(below(&[], Seen::All), [nothing, knows].concat());
        let nothing = "No engine of yours runs here that tensortop knows.\n";
        assert_eq!(below(&[], Seen::Own), [nothing, knows, own].concat());
        let nothing = "tensortop has found no engine here.\n";
        assert_eq!(below(&[], Seen::Some), [nothing, knows, some].concat());
        let page = page(&[of_no_use], Seen::All);
        assert!(page.ends_with("tensortop cannot follow it: it has loaded ggml 2 times.\n"));
    }

    #[test]
    fn no_line_is_wider_than_the_smallest_window() {
        let why = "its version of ggml is not one that tensortop knows, because ".repeat(3);
        let engine = cannot(engine(4_194_304, "llama-server", &[]), why.trim_end());
        for engines in [vec![], vec![engine]] {
            for seen in [Seen::All, Seen::Own, Seen::Some] {
                for line in page(&engines, seen).lines() {
                    assert!(columns(line) <= 80, "{line}");
                }
            }
        }
    }
}
