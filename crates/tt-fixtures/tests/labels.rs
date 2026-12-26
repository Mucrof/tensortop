//! The labels, which the tests of other crates use as names of files.

use std::collections::BTreeSet;

/// Two files with one name would be one file, and the test of the other one would test nothing.
#[test]
fn no_label_stands_twice() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("labels");
    std::fs::create_dir_all(&dir).unwrap();
    let models = tt_fixtures::models(&dir).unwrap();
    let models = models.into_iter().map(|made| made.label);
    let broken = tt_fixtures::broken().into_iter().map(|file| file.label);
    let recordings = tt_fixtures::recordings()
        .into_iter()
        .map(|recording| recording.label);
    let labels: Vec<String> = models.chain(broken).chain(recordings).collect();
    let different: BTreeSet<&String> = labels.iter().collect();
    assert_eq!(different.len(), labels.len());
}
