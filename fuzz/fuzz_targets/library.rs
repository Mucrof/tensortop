//! Looks for the functions of an engine in damaged libraries, and decodes their machine code. Any
//! user can run a process with such a library, and tensortop looks for engines in all processes. The
//! same bytes are also searched for paths of model files and for the blocks that glibc has allocated.
//!
//! The fuzzer starts with a small library that has 7 KiB, so use `-max_len=16384`.

#![no_main]

use libfuzzer_sys::{fuzz_mutator, fuzz_target, fuzzer_mutate};
use tt_target::fuzzing;

fuzz_mutator!(
    |data: &mut [u8], size: usize, max_size: usize, _seed: u32| {
        let library = fuzzing::library();
        if size >= library.len() || max_size < library.len() {
            return fuzzer_mutate(data, size, max_size);
        }
        data[..library.len()].copy_from_slice(&library);
        library.len()
    }
);

fuzz_target!(|data: &[u8]| fuzzing::read_library(data));
