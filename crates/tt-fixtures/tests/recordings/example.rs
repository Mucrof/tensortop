//! The example recording that is part of the repository.

use tt_fixtures::{ExpectedEnd, ExpectedSourceState, ExpectedStats, ExpectedUsage};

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
        let is_present = format!("\n{}", example.text).contains(&start);
        assert!(is_present, "no line of kind {kind}");
    }
    let some = |context: &str, is_it: fn(&ExpectedStats) -> bool| {
        assert!(
            example.answers.iter().any(is_it),
            "no answer with {context}"
        );
    };
    some("bytes of the file in RAM", |a| {
        a.locations[0].in_ram_bytes > 0
    });
    some("bytes of the file that aren't in RAM", |a| {
        a.locations[0].not_in_ram_bytes > 0
    });
    some("repacked bytes", |a| a.locations[1].in_ram_bytes > 0);
    some("bytes copied to anonymous memory", |a| {
        a.locations[2].in_ram_bytes > 0
    });
    some("bytes on the GPU", |a| a.locations[3].in_ram_bytes > 0);
    some("bytes at an unknown location", |a| {
        a.locations[4].unknown_bytes > 0
    });
    some("bytes of the file in RAM that aren't needed", |a| {
        a.unused_cache_bytes > 0
    });
    some("an unused part", |a| a.usage == ExpectedUsage::No);
    some("a part whose use is unknown", |a| {
        matches!(a.usage, ExpectedUsage::Unknown(_))
    });
    some("an exact number of used bytes", |a| {
        matches!(
            a.usage,
            ExpectedUsage::Yes {
                at_least: false,
                ..
            }
        )
    });
    some("a minimum number of used bytes", |a| {
        matches!(a.usage, ExpectedUsage::Yes { at_least: true, .. })
    });
    some("bytes that were read from disk but not used", |a| {
        a.traffic
            .is_some_and(|traffic| traffic.used_bytes < traffic.read_bytes)
    });
    some("uncertain traffic", |a| {
        a.window.traffic.is_some_and(|traffic| traffic.uncertain)
    });
    let passes = &example.passes;
    assert!(passes.iter().any(|pass| pass.ended == ExpectedEnd::Missing));
    assert!(passes.iter().any(|pass| pass.draft_passes > 0));
    assert!(passes.iter().any(|pass| pass.text.is_some()));
    assert!(passes.iter().any(|pass| pass.traffic_after_pass.is_some()));
    let states = example.sources.iter().map(|(_, state)| state);
    assert!(
        states
            .clone()
            .any(|state| matches!(state, ExpectedSourceState::Unavailable(_)))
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
