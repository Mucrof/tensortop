//! Malformed files are rejected with a readable error message.

// The clippy option that allows unwrap in tests only covers functions marked `#[test]`, not their
// helper functions.
#![allow(clippy::unwrap_used)]

mod common;

use std::fs;

use common::consistent;

#[test]
fn malformed_files_are_rejected_with_a_reason() {
    let directory = common::directory("broken");
    let broken = tt_fixtures::malformed_files();
    assert!(!broken.is_empty());
    for file in broken {
        let path = directory.join(format!("{}.gguf", file.label));
        fs::write(&path, &file.bytes).unwrap();
        match tt_model::open(&path) {
            Ok(_) => panic!("{} opens, but {}", file.label, file.defect),
            Err(error) => consistent::check_message(&error),
        }
    }
}

/// Without this check, the test above would also pass if every file was rejected.
#[test]
fn unmodified_file_opens() {
    let path = common::directory("sound").join("model.gguf");
    fs::write(&path, tt_fixtures::valid_file()).unwrap();
    consistent::check(&tt_model::open(&path).unwrap());
}
