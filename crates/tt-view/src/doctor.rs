//! Text output of `tensortop doctor`: which data sources work on this machine.

use tt_session::Source;

use crate::canvas::wrap;
use crate::format::{count, escape};
use crate::sources::SOURCES;

/// Result of testing a source.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum TestResult {
    Works,
    /// The kernel only allows root to use it.
    NeedsRoot,
    /// Something is missing or returned wrong results. Contains the reason, worded as the end of a
    /// sentence.
    Failed(String),
}

/// Maximum number of log lines to show. The last ones are the most useful.
const MAX_LOG_LINES: usize = 50;

/// `versions` are those of tensortop and the kernel. `kernel_log` is everything that was logged
/// when the kernel refused something, which can be many lines.
pub fn page(
    versions: (&str, &str),
    sources: &[(Source, TestResult)],
    kernel_log: &str,
    root: bool,
) -> String {
    let (tensortop, kernel) = (escape(versions.0), escape(versions.1));
    let mut lines = vec![
        format!("tensortop {tensortop} on Linux {kernel}:"),
        String::new(),
    ];
    let mut before = None;
    for (source, tried) in sources {
        let state = match tried {
            TestResult::Works => "works".to_owned(),
            TestResult::NeedsRoot if !root => "not tested".to_owned(),
            _ if before == Some(tried) => "unavailable for the same reason.".to_owned(),
            TestResult::NeedsRoot => {
                "unavailable: root lacks the required capabilities.".to_owned()
            }
            TestResult::Failed(reason) => format!("unavailable: {}.", escape(reason)),
        };
        before = Some(tried);
        let name = SOURCES.iter().find(|(other, _)| other == source);
        let mut name = name.map_or("", |(_, name)| *name);
        for line in wrap(&state, 80 - 16) {
            lines.push(format!("  {name:14}{line}"));
            // Only the first line starts with the name.
            name = "";
        }
    }
    if sources
        .iter()
        .any(|(_, tried)| *tried == TestResult::NeedsRoot)
    {
        let advice = if root {
            "This is normal in a container. Run tensortop outside of it."
        } else {
            "Run \"sudo tensortop doctor\" to test the others."
        };
        lines.extend([String::new(), advice.to_owned()]);
    }
    let failed = sources
        .iter()
        .filter(|(_, tried)| matches!(tried, TestResult::Failed(_)));
    let failed: Vec<Source> = failed.map(|(source, _)| *source).collect();
    if !failed.is_empty() {
        let explanation = match failed == [Source::Accessed] {
            true => "Only the option --accessed-bits needs this source.",
            // Some distributions disable idle page tracking.
            false => {
                "The kernels of current distributions support all sources that are on by default."
            }
        };
        lines.extend([String::new(), explanation.to_owned()]);
    }
    let kernel_log: Vec<&str> = kernel_log.lines().collect();
    if !kernel_log.is_empty() {
        lines.push("Output of the kernel, for a bug report:".to_owned());
        lines.push(String::new());
        let omitted_lines = kernel_log.len().saturating_sub(MAX_LOG_LINES);
        if omitted_lines > 0 {
            let omitted_lines = count(u64::try_from(omitted_lines).unwrap_or(u64::MAX));
            lines.push(format!("  ({omitted_lines} lines omitted)"));
        }
        let shown = kernel_log.iter().skip(omitted_lines);
        lines.extend(shown.map(|line| format!("  {}", escape(line))));
    }
    lines.join("\n") + "\n"
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [Source; 6] = [
        Source::Tensors,
        Source::Experts,
        Source::Ram,
        Source::Disk,
        Source::Accessed,
        Source::Text,
    ];

    fn page_text(tried: [TestResult; 6], kernel_log: &str, root: bool) -> String {
        let sources: Vec<_> = ALL.into_iter().zip(tried).collect();
        page(("0.1.0", "7.0.0-48-generic"), &sources, kernel_log, root)
    }

    #[test]
    fn repeated_reasons_are_shown_once() {
        let events = TestResult::Failed(
            "the kernel rejected a probe on the page cache: failed to attach BPF program"
                .to_owned(),
        );
        let tried = [
            TestResult::Works,
            TestResult::Works,
            events.clone(),
            events,
            TestResult::Works,
            TestResult::Works,
        ];
        let expected = "\
tensortop 0.1.0 on Linux 7.0.0-48-generic:

  used tensors  works
  used experts  works
  in RAM        unavailable: the kernel rejected a probe on the page cache:
                failed to attach BPF program.
  from disk     unavailable for the same reason.
  accessed      works
  text          works

The kernels of current distributions support all sources that are on by default.
Output of the kernel, for a bug report:

  libbpf: no such\\u{1b}[2J
  libbpf: event
";
        let kernel_log = "libbpf: no such\u{1b}[2J\nlibbpf: event\n";
        assert_eq!(page_text(tried, kernel_log, true), expected);
    }

    #[test]
    fn advice_depends_on_root() {
        let needs_root = || ALL.map(|_| TestResult::NeedsRoot);
        let page = page_text(needs_root(), "", false);
        assert_eq!(page.matches("  not tested\n").count(), 6);
        let sudo = "\n\nRun \"sudo tensortop doctor\" to test the others.\n";
        assert!(page.ends_with(sudo), "{page}");

        let page = page_text(needs_root(), "", true);
        let first = "  used tensors  unavailable: root lacks the required capabilities.\n";
        assert!(page.contains(first), "{page}");
        assert_eq!(
            page.matches("  unavailable for the same reason.\n").count(),
            5
        );
        let container = "\n\nThis is normal in a container. Run tensortop outside of it.\n";
        assert!(page.ends_with(container), "{page}");

        let page = page_text(ALL.map(|_| TestResult::Works), "", true);
        assert!(page.ends_with("  text          works\n"));
    }

    /// Not every distribution enables what this source needs.
    #[test]
    fn missing_optional_source_is_not_called_unusual() {
        let missing = "this kernel has no idle page tracking (CONFIG_IDLE_PAGE_TRACKING)";
        let tried = ALL.map(|source| match source {
            Source::Accessed => TestResult::Failed(missing.to_owned()),
            _ => TestResult::Works,
        });
        let page = page_text(tried, "", true);
        let end = "
  accessed      unavailable: this kernel has no idle page tracking
                (CONFIG_IDLE_PAGE_TRACKING).
  text          works

Only the option --accessed-bits needs this source.
";
        assert!(page.ends_with(end), "{page}");
    }

    #[test]
    fn long_log_is_truncated_at_the_start() {
        let kernel_log: String = (1..=2050).map(|line| format!("line {line}\n")).collect();
        let fails = || TestResult::Failed("the kernel rejected the programs".to_owned());
        let page = page_text(ALL.map(|_| fails()), &kernel_log, true);
        let end = "\n\n  (2,000 lines omitted)\n  line 2001\n  line 2002\n";
        assert!(page.contains(end), "{page}");
        assert!(page.ends_with("\n  line 2050\n"));
    }
}
