//! Text output of `tensortop doctor`: which data sources work on this machine.

use tt_session::Source;

use crate::paper::wrap;
use crate::sources::SOURCES;
use crate::words::{count, plain};

/// Result of testing a source.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Tried {
    Works,
    /// The kernel only allows root to use it.
    NeedsRoot,
    /// Something is missing or returned wrong results. Contains the reason, worded as the end of a
    /// sentence.
    Fails(String),
}

/// Maximum number of log lines to show. The last ones are the most useful.
const MOST_SAID: usize = 50;

/// `versions` are those of tensortop and the kernel. `said` is everything that was logged when the
/// kernel refused something, which can be many lines.
pub fn page(versions: (&str, &str), sources: &[(Source, Tried)], said: &str, root: bool) -> String {
    let (tensortop, kernel) = (plain(versions.0), plain(versions.1));
    let mut lines = vec![
        format!("tensortop {tensortop} on Linux {kernel}:"),
        String::new(),
    ];
    let mut before = None;
    for (source, name) in SOURCES {
        let tried = sources.iter().find(|(of, _)| *of == source);
        let tried = tried.map(|(_, tried)| tried);
        let state = match tried {
            Some(Tried::Works) => "works".to_owned(),
            Some(Tried::NeedsRoot) if !root => "not tested".to_owned(),
            Some(_) if tried == before => "unavailable for the same reason.".to_owned(),
            Some(Tried::NeedsRoot) => {
                "unavailable: root lacks the required capabilities.".to_owned()
            }
            Some(Tried::Fails(why)) => format!("unavailable: {}.", plain(why)),
            None => "not implemented yet.".to_owned(),
        };
        before = tried;
        let mut name = name;
        for line in wrap(&state, 80 - 16) {
            lines.push(format!("  {name:14}{line}"));
            // Only the first line starts with the name.
            name = "";
        }
    }
    let any = |wanted: fn(&Tried) -> bool| sources.iter().any(|(_, tried)| wanted(tried));
    if any(|tried| *tried == Tried::NeedsRoot) {
        let what_then = if root {
            "This is normal in a container. Run tensortop outside of it."
        } else {
            "Run \"sudo tensortop doctor\" to test the others."
        };
        lines.extend([String::new(), what_then.to_owned()]);
    }
    if any(|tried| matches!(tried, Tried::Fails(_))) {
        let usual = "The kernels of current distributions support everything that tensortop needs.";
        lines.extend([String::new(), usual.to_owned()]);
    }
    let said: Vec<&str> = said.lines().collect();
    if !said.is_empty() {
        lines.push("Output of the kernel, for a bug report:".to_owned());
        lines.push(String::new());
        let left_out = said.len().saturating_sub(MOST_SAID);
        if left_out > 0 {
            let left_out = count(u64::try_from(left_out).unwrap_or(u64::MAX));
            lines.push(format!("  ({left_out} lines omitted)"));
        }
        let shown = said.iter().skip(left_out);
        lines.extend(shown.map(|line| format!("  {}", plain(line))));
    }
    lines.join("\n") + "\n"
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [Source; 5] = [
        Source::Tensors,
        Source::Experts,
        Source::Ram,
        Source::Disk,
        Source::Text,
    ];

    fn shown(tried: [Tried; 5], said: &str, root: bool) -> String {
        let sources: Vec<_> = ALL.into_iter().zip(tried).collect();
        page(("0.1.0", "7.0.0-48-generic"), &sources, said, root)
    }

    #[test]
    fn repeated_reasons_are_shown_once() {
        let events = Tried::Fails(
            "the kernel rejected a probe on the page cache: failed to attach BPF program"
                .to_owned(),
        );
        let tried = [
            Tried::Works,
            Tried::Works,
            events.clone(),
            events,
            Tried::Works,
        ];
        let expected = "\
tensortop 0.1.0 on Linux 7.0.0-48-generic:

  used tensors  works
  used experts  works
  in RAM        unavailable: the kernel rejected a probe on the page cache:
                failed to attach BPF program.
  from disk     unavailable for the same reason.
  accessed      not implemented yet.
  text          works

The kernels of current distributions support everything that tensortop needs.
Output of the kernel, for a bug report:

  libbpf: no such\\u{1b}[2J
  libbpf: event
";
        let said = "libbpf: no such\u{1b}[2J\nlibbpf: event\n";
        assert_eq!(shown(tried, said, true), expected);
    }

    #[test]
    fn advice_depends_on_root() {
        let needs_root = || ALL.map(|_| Tried::NeedsRoot);
        let page = shown(needs_root(), "", false);
        assert_eq!(page.matches("  not tested\n").count(), 5);
        let sudo = "\n\nRun \"sudo tensortop doctor\" to test the others.\n";
        assert!(page.ends_with(sudo), "{page}");

        let page = shown(needs_root(), "", true);
        let first = "  used tensors  unavailable: root lacks the required capabilities.\n";
        assert!(page.contains(first), "{page}");
        assert_eq!(
            page.matches("  unavailable for the same reason.\n").count(),
            3
        );
        let container = "\n\nThis is normal in a container. Run tensortop outside of it.\n";
        assert!(page.ends_with(container), "{page}");

        let page = shown(ALL.map(|_| Tried::Works), "", true);
        assert!(page.ends_with("  text          works\n"));
    }

    #[test]
    fn long_log_is_truncated_at_the_start() {
        let said: String = (1..=2050).map(|line| format!("line {line}\n")).collect();
        let fails = || Tried::Fails("the kernel rejected the programs".to_owned());
        let page = shown(ALL.map(|_| fails()), &said, true);
        let end = "\n\n  (2,000 lines omitted)\n  line 2001\n  line 2002\n";
        assert!(page.contains(end), "{page}");
        assert!(page.ends_with("\n  line 2050\n"));
    }
}
