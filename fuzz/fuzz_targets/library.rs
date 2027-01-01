//! Looks for the functions of an engine in damaged libraries and llamafiles, and decodes the machine
//! code in a library. Any user can run a process with such a file, and tensortop looks for engines in
//! all processes. The same bytes are also searched for paths of model files and for the blocks that
//! glibc has allocated.
//!
//! The fuzzer starts with a small library and a small llamafile. Both have 7 KiB, so use
//! `-max_len=16384`.

#![no_main]

use libfuzzer_sys::{fuzz_mutator, fuzz_target, fuzzer_mutate};
use tt_fixtures::{ArchivedFile, archive, symbol_table};
use tt_target::fuzzing;

fuzz_mutator!(|data: &mut [u8], size: usize, max_size: usize, seed: u32| {
    let library = fuzzing::library();
    if size >= library.len() || max_size < library.len() {
        return fuzzer_mutate(data, size, max_size);
    }
    let first = match seed.is_multiple_of(2) {
        true => library,
        false => llamafile(library.len()),
    };
    data[..first.len()].copy_from_slice(&first);
    first.len()
});

/// Returns a llamafile of this size that only contains a symbol table.
fn llamafile(size_bytes: usize) -> Vec<u8> {
    let symbols = [("ggml_first", 0), ("other", 16), ("ggml_second", 32)];
    let table = symbol_table(0x40_0000, &symbols);
    let length = u16::try_from(table.len()).unwrap();
    // In the format of DEFLATE, this block isn't compressed, so the fuzzer can change its content.
    let block = [
        &[1],
        &length.to_le_bytes()[..],
        &(!length).to_le_bytes(),
        &table,
    ]
    .concat();
    let table = ArchivedFile {
        method: 8,
        size_bytes: table.len(),
        ..ArchivedFile::stored(".symtab.amd64", &block)
    };
    let mut program = b"MZqFpD='".to_vec();
    let archive_bytes = archive(&program, &[table], true).0.len() - program.len();
    program.resize(size_bytes - archive_bytes, 0);
    archive(&program, &[table], true).0
}

fuzz_target!(|data: &[u8]| fuzzing::read_library(data));
