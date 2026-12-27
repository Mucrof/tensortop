//! Helpers for several test files.

// Every test file is a separate crate that includes this module, and none of them uses all of it.
#![allow(dead_code)]

pub mod bytes;
pub mod consistent;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use tt_fixtures::GeneratedModel;

/// Creates an empty directory with this name inside the target directory.
pub fn directory(name: &str) -> PathBuf {
    let directory = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(env!("CARGO_CRATE_NAME"))
        .join(name);
    // It still exists if the test has run before.
    let _ = fs::remove_dir_all(&directory);
    fs::create_dir_all(&directory).unwrap();
    directory
}

/// Returns all generated models. The tests share the files, so they must not be modified.
pub fn models() -> &'static [GeneratedModel] {
    static MODELS: OnceLock<Vec<GeneratedModel>> = OnceLock::new();
    MODELS.get_or_init(|| tt_fixtures::models(&directory("generated")).unwrap())
}
