//! The recording that stands in the repository.

use tt_fixtures::{Answer, Ended, MadeState, Used};

use crate::recording;

/// Whoever tries a view with it sees everything that a view has to show.
#[test]
fn the_example_has_everything() {
    let example = recording("example");
    let kinds = [
        "tensortop",
        "model",
        "list",
        "begin",
        "pass",
        "ram",
        "disk",
        "alive",
        "lost",
        "source",
        "ended",
    ];
    for kind in kinds {
        let start = format!("\n{{\"{kind}\":");
        let is_there = format!("\n{}", example.text).contains(&start);
        assert!(is_there, "no line says {kind}");
    }
    let some = |what: &str, is_it: fn(&Answer) -> bool| {
        assert!(example.answers.iter().any(is_it), "no answer has {what}");
    };
    some("bytes at the file", |a| a.homes[0].in_ram_bytes > 0);
    some("bytes not in RAM", |a| a.homes[0].not_in_ram_bytes > 0);
    some("bytes that were converted", |a| a.homes[1].in_ram_bytes > 0);
    some("bytes that were copied", |a| a.homes[2].in_ram_bytes > 0);
    some("bytes on the GPU", |a| a.homes[3].in_ram_bytes > 0);
    some("bytes at an unknown place", |a| {
        a.homes[4].unknown_bytes > 0
    });
    some("bytes beside a copy", |a| a.beside_copy_bytes > 0);
    some("nothing used", |a| a.used == Used::No);
    some("an unknown use", |a| matches!(a.used, Used::Unknown(_)));
    some("a known use", |a| {
        matches!(
            a.used,
            Used::Yes {
                at_least: false,
                ..
            }
        )
    });
    some("a lower bound", |a| {
        matches!(a.used, Used::Yes { at_least: true, .. })
    });
    some("bytes from the disk that nobody used", |a| {
        a.traffic
            .is_some_and(|traffic| traffic.used_bytes < traffic.read_bytes)
    });
    some("uncertain traffic", |a| {
        a.window.traffic.is_some_and(|traffic| traffic.uncertain)
    });
    let passes = &example.passes;
    assert!(passes.iter().any(|pass| pass.ended == Ended::BrokenOff));
    assert!(passes.iter().any(|pass| pass.helpers > 0));
    assert!(passes.iter().any(|pass| pass.text.is_some()));
    assert!(passes.iter().any(|pass| pass.read_afterwards.is_some()));
    let states = example.sources.iter().map(|(_, state)| state);
    assert!(
        states
            .clone()
            .any(|state| matches!(state, MadeState::Missing(_)))
    );
}

/// It is played at the speed at which it was made.
#[test]
fn somebody_can_watch_the_example() {
    let example = recording("example");
    let last = example.passes.last().unwrap().began_ns;
    assert!((10_000_000_000..30_000_000_000).contains(&last));
    // Nobody made it on a machine.
    for key in ["date", "machine", "target", "engine"] {
        assert!(!example.text.contains(&format!("\"{key}\":")), "{key}");
    }
}
