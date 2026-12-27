//! What tensortop can see on this machine, as text.

use tt_session::Source;

use crate::paper::wrap;
use crate::sources::SOURCES;
use crate::words::{count, plain};

/// What came of trying a source.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Tried {
    Works,
    /// The kernel lets nobody else do it.
    NeedsRoot,
    /// Something is missing or answers wrongly: the end of a sentence.
    Fails(String),
}

/// So many lines of what was said are shown. The last ones say the most.
const MOST_SAID: usize = 50;

/// `versions` are those of tensortop and of the kernel. `said` is everything that was said when the
/// kernel refused something, and can have many lines.
pub fn page(versions: (&str, &str), sources: &[(Source, Tried)], said: &str, root: bool) -> String {
    let (tensortop, kernel) = (plain(versions.0), plain(versions.1));
    let mut lines = vec![
        format!("What tensortop {tensortop} can see with Linux {kernel}:"),
        String::new(),
    ];
    let mut before = None;
    for (source, name) in SOURCES {
        let tried = sources.iter().find(|(of, _)| *of == source);
        let tried = tried.map(|(_, tried)| tried);
        let state = match tried {
            Some(Tried::Works) => "works".to_owned(),
            Some(Tried::NeedsRoot) if !root => "not tried".to_owned(),
            Some(_) if tried == before => "missing for the same reason.".to_owned(),
            Some(Tried::NeedsRoot) => {
                "missing: root has fewer rights here than that takes.".to_owned()
            }
            Some(Tried::Fails(why)) => format!("missing: {}.", plain(why)),
            None => "missing: tensortop cannot look at this yet.".to_owned(),
        };
        before = tried;
        let mut name = name;
        for line in wrap(&state, 80 - 16) {
            lines.push(format!("  {name:14}{line}"));
            // It stands in front of the first line only.
            name = "";
        }
    }
    let any = |wanted: fn(&Tried) -> bool| sources.iter().any(|(_, tried)| wanted(tried));
    if any(|tried| *tried == Tried::NeedsRoot) {
        let what_then = if root {
            "That is usual in a container. Run tensortop outside of it."
        } else {
            "Only root can try the others: run \"sudo tensortop doctor\"."
        };
        lines.extend([String::new(), what_then.to_owned()]);
    }
    if any(|tried| matches!(tried, Tried::Fails(_))) {
        let usual = "The kernels that current distributions ship have all that tensortop needs.";
        lines.extend([String::new(), usual.to_owned()]);
    }
    let said: Vec<&str> = said.lines().collect();
    if !said.is_empty() {
        lines.push("For a report, this was said when the kernel refused something:".to_owned());
        lines.push(String::new());
        let left_out = said.len().saturating_sub(MOST_SAID);
        if left_out > 0 {
            let left_out = count(u64::try_from(left_out).unwrap_or(u64::MAX));
            lines.push(format!("  ({left_out} lines are left out here)"));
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
    fn every_source_has_a_line_and_the_same_reason_is_told_once() {
        let events = Tried::Fails(
            "the kernel refused a probe on the page cache: failed to attach BPF program".to_owned(),
        );
        let tried = [
            Tried::Works,
            Tried::Works,
            events.clone(),
            events,
            Tried::Works,
        ];
        let expected = "\
What tensortop 0.1.0 can see with Linux 7.0.0-48-generic:

  used tensors  works
  used experts  works
  in RAM        missing: the kernel refused a probe on the page cache: failed to
                attach BPF program.
  from disk     missing for the same reason.
  touched       missing: tensortop cannot look at this yet.
  text          works

The kernels that current distributions ship have all that tensortop needs.
For a report, this was said when the kernel refused something:

  libbpf: no such\\u{1b}[2J
  libbpf: event
";
        let said = "libbpf: no such\u{1b}[2J\nlibbpf: event\n";
        assert_eq!(shown(tried, said, true), expected);
    }

    #[test]
    fn what_can_be_done_depends_on_root() {
        let nobody = || ALL.map(|_| Tried::NeedsRoot);
        let page = shown(nobody(), "", false);
        assert_eq!(page.matches("  not tried\n").count(), 5);
        let sudo = "\n\nOnly root can try the others: run \"sudo tensortop doctor\".\n";
        assert!(page.ends_with(sudo), "{page}");

        let page = shown(nobody(), "", true);
        let first = "  used tensors  missing: root has fewer rights here than that takes.\n";
        assert!(page.contains(first), "{page}");
        assert_eq!(page.matches("  missing for the same reason.\n").count(), 3);
        let container = "\n\nThat is usual in a container. Run tensortop outside of it.\n";
        assert!(page.ends_with(container), "{page}");

        let page = shown(ALL.map(|_| Tried::Works), "", true);
        assert!(page.ends_with("  text          works\n"));
    }

    #[test]
    fn of_a_long_explanation_the_end_is_shown() {
        let said: String = (1..=2050).map(|line| format!("line {line}\n")).collect();
        let fails = || Tried::Fails("the kernel refused the programs".to_owned());
        let page = shown(ALL.map(|_| fails()), &said, true);
        let end = "\n\n  (2,000 lines are left out here)\n  line 2001\n  line 2002\n";
        assert!(page.contains(end), "{page}");
        assert!(page.ends_with("\n  line 2050\n"));
    }
}
