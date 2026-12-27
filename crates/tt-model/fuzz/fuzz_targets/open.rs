//! Looks for files that confuse the reader. Whatever the bytes are, it answers with a model that
//! does not contradict itself, or with a sentence that says why there is none.
//!
//! The tests of this crate leave good files behind, from which the search begins. Only their first
//! part counts. There is no unsafe code to watch, and without a sanitizer it is much faster. In the
//! root of the repository:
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
//! A file that it finds is kept under `artifacts`, and becomes a test beside the others.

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

/// More than the tensors of the good files take, so that these open although their end is missing.
const ZEROS: u64 = 4 << 20;

fuzz_target!(|data: &[u8]| {
    // The name of a first part, so that the bytes can also speak of a model with two.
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

/// Holds the second part, which never changes.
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
