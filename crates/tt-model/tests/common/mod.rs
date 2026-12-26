//! What several of these tests need.

// Every file of tests is a program of its own, and none of them uses all of this.
#![allow(dead_code)]

pub mod bytes;
pub mod consistent;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use tt_fixtures::Made;

/// An empty directory with this name, inside of the build directory.
pub fn directory(name: &str) -> PathBuf {
    let directory = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(env!("CARGO_CRATE_NAME"))
        .join(name);
    // It is there when the test ran before.
    let _ = fs::remove_dir_all(&directory);
    fs::create_dir_all(&directory).unwrap();
    directory
}

/// Every model file that the generator knows. They are written once and then only read.
pub fn models() -> &'static [Made] {
    static MODELS: OnceLock<Vec<Made>> = OnceLock::new();
    MODELS.get_or_init(|| tt_fixtures::models(&directory("generated")).unwrap())
}
