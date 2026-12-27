//! The tests of other crates use the labels as file names.

use std::collections::BTreeSet;

/// If two labels were the same, one file would replace the other, which would then never be tested.
#[test]
fn labels_are_unique() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("labels");
    std::fs::create_dir_all(&dir).unwrap();
    let models = tt_fixtures::models(&dir).unwrap();
    let models = models.into_iter().map(|generated| generated.label);
    let broken = tt_fixtures::malformed_files()
        .into_iter()
        .map(|file| file.label);
    let recordings = tt_fixtures::recordings()
        .into_iter()
        .map(|recording| recording.label);
    let labels: Vec<String> = models.chain(broken).chain(recordings).collect();
    let different: BTreeSet<&String> = labels.iter().collect();
    assert_eq!(different.len(), labels.len());
}
