//! Fuzzes the model file parser. Every input must give a consistent model or an error message.
//!
//! The seed corpus consists of the valid files that the tests of this crate leave in the target
//! directory. Only the first 32 KiB of each are used. The sanitizer is turned off, because the
//! crate has no unsafe code and fuzzing is much faster without it. Run this in the root of the
//! repository:
//!
//! ```text
//! cargo install cargo-fuzz
//! cargo test -p tt-model
//! mkdir -p crates/tt-model/fuzz/corpus/open
//! cargo +nightly fuzz run --fuzz-dir crates/tt-model/fuzz --sanitizer none open \
//!     crates/tt-model/fuzz/corpus/open target/tmp/generated/generated \
//!     -- -max_len=32768 -timeout=10 -max_total_time=300
//! ```
//!
//! Inputs that make it fail are saved in `artifacts`. Add a regression test for each of them.

#![no_main]

#[allow(dead_code)]
#[path = "../../tests/common/bytes.rs"]
mod bytes;
#[path = "../../tests/common/consistent.rs"]
mod consistent;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use libfuzzer_sys::fuzz_target;

/// Number of zeros to append to the input as tensor data. This is more than the seed files need, so
/// they open even though they were cut off.
const ZEROS: u64 = 4 << 20;

fuzz_target!(|data: &[u8]| {
    // With this name, the input can also be the first part of a split model.
    let path = directory().join("model-00001-of-00002.gguf");
    for zeros in [0, ZEROS] {
        bytes::write_sparse(&path, data, zeros);
        check(&path);
    }
});

fn check(path: &Path) {
    match tt_model::open(path) {
        Ok(model) => consistent::check(&model),
        Err(why) => consistent::check_sentence(&why),
    }
    consistent::check_words(path);
}

/// Returns a directory that contains the second part of the split model. That part never changes.
fn directory() -> &'static PathBuf {
    static DIRECTORY: OnceLock<PathBuf> = OnceLock::new();
    DIRECTORY.get_or_init(|| {
        let name = format!("tt-model-fuzz-{}", std::process::id());
        let directory = std::env::temp_dir().join(name);
        fs::create_dir_all(&directory).unwrap();
        let settings = [
            bytes::number_setting("split.no", 1),
            bytes::number_setting("split.count", 2),
        ];
        let tensor = ("second.weight", [64].as_slice(), 0, 0);
        let header = bytes::header(&settings, &[tensor]);
        let path = directory.join("model-00002-of-00002.gguf");
        bytes::write_sparse(&path, &header, 256);
        directory
    })
}
