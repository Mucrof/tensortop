//! The example recording that is part of the repository.

use tt_fixtures::{Answer, Ended, MadeState, Used};

use crate::recording;

/// The example is used to try out views, so it should contain everything that a view can show.
#[test]
fn example_covers_every_line_kind_and_state() {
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
        assert!(is_there, "no line of kind {kind}");
    }
    let some = |what: &str, is_it: fn(&Answer) -> bool| {
        assert!(example.answers.iter().any(is_it), "no answer with {what}");
    };
    some("bytes of the file in RAM", |a| a.homes[0].in_ram_bytes > 0);
    some("bytes of the file that aren't in RAM", |a| {
        a.homes[0].not_in_ram_bytes > 0
    });
    some("repacked bytes", |a| a.homes[1].in_ram_bytes > 0);
    some("bytes copied to anonymous memory", |a| {
        a.homes[2].in_ram_bytes > 0
    });
    some("bytes on the GPU", |a| a.homes[3].in_ram_bytes > 0);
    some("bytes at an unknown location", |a| {
        a.homes[4].unknown_bytes > 0
    });
    some("bytes of the file in RAM that aren't needed", |a| {
        a.beside_copy_bytes > 0
    });
    some("an unused part", |a| a.used == Used::No);
    some("a part whose use is unknown", |a| {
        matches!(a.used, Used::Unknown(_))
    });
    some("an exact number of used bytes", |a| {
        matches!(
            a.used,
            Used::Yes {
                at_least: false,
                ..
            }
        )
    });
    some("a minimum number of used bytes", |a| {
        matches!(a.used, Used::Yes { at_least: true, .. })
    });
    some("bytes that were read from disk but not used", |a| {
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

/// The example is replayed at its original speed, so its length matters.
#[test]
fn example_lasts_10_to_30_seconds_and_names_no_machine() {
    let example = recording("example");
    let last = example.passes.last().unwrap().began_ns;
    assert!((10_000_000_000..30_000_000_000).contains(&last));
    // It's synthetic, so the header has none of these.
    for key in ["date", "machine", "target", "engine"] {
        assert!(!example.text.contains(&format!("\"{key}\":")), "{key}");
    }
}
