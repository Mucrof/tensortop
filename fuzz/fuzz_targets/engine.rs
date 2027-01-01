//! Traces an engine that changes its memory in arbitrary ways and calls the traced functions in any
//! order. Nothing may panic, a session must accept everything that is reported, and what was read
//! from earlier graphs must not change the result.
//!
//! An input is a list of changes and calls with a few bytes each. Use `-max_len=1024 -len_control=0`,
//! because libFuzzer would otherwise only try very short ones for a long time.

#![no_main]

#[allow(dead_code)]
#[path = "../../crates/tt-model/tests/common/bytes.rs"]
mod bytes;

use std::{env, fs::File, path::PathBuf, process, sync::LazyLock};

use libfuzzer_sys::fuzz_target;
use tt_target::fuzzing;

/// Two copies of the engine's model file. The engine has only opened the first one, so the tensors in
/// its memory have to match the second one.
static MODELS: LazyLock<([PathBuf; 2], File)> = LazyLock::new(|| {
    let mut data_bytes = 0;
    let tensors = fuzzing::MODEL.iter().map(|(name, sizes)| {
        let offset = data_bytes;
        data_bytes += 4 * sizes.iter().product::<u64>();
        (*name, &sizes[..], 0, offset)
    });
    let tensors: Vec<bytes::TensorInfo> = tensors.collect();
    let header = bytes::header(
        &[
            bytes::string_entry("general.architecture", "llama"),
            bytes::u32_entry("llama.expert_used_count", 3),
        ],
        &tensors,
    );
    let paths = ["open", "closed"].map(|name| {
        let name = format!("tensortop-fuzz-{}-{name}.gguf", process::id());
        env::temp_dir().join(name)
    });
    for path in &paths {
        bytes::write_sparse(path, &header, data_bytes);
    }
    let file = File::open(&paths[0]).unwrap();
    (paths, file)
});

fuzz_target!(|data: &[u8]| fuzzing::trace_engine(data, &MODELS.0[data.len() % 2]));
