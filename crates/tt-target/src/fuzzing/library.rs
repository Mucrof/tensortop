//! Looks up the functions of an engine in a damaged library or llamafile. Any user can run a process
//! with such a file, and tensortop looks for engines in all processes.
//!
//! If the engine has copied its model, tensortop also searches the memory for paths of model files. So
//! the same bytes are searched as if they were the heap of the engine.

use std::{
    fs::{self, File},
    os::unix::{ffi::OsStrExt, fs::FileExt},
    path::Path,
    sync::OnceLock,
};

use super::{EngineMemory, as_u64, this_process};
use crate::{
    accessor::read_accessor,
    allocations::split,
    ggml::detect_layout,
    image::{functions, images},
    llamafile,
    memory::{Mapping, Mappings},
    model_search::{paths_in, texts},
    probe_location::{ends_with_call, first_push},
};

/// The upper half of a word in the input that is an address. The lower half is its offset in the
/// library. The input can't contain the address itself, because that differs between runs.
const ADDRESS: u64 = 0xadd2_e550;
/// The addresses at the end of the library lead to zeros, and not to other memory of the fuzzer.
const PADDING_BYTES: usize = 1 << 18;
/// The start of the names of all functions in the library.
const PREFIX: &str = "ggml_";
/// Every function in the library has this size.
const FUNCTION_BYTES: usize = 32;

/// The functions that the library of an engine has, with their machine code.
/// ENGINE(llama.cpp b13710): ggml/src/ggml.c, ggml/src/ggml-backend.cpp
const FUNCTIONS: [(&str, &[u8]); 19] = [
    ("ggml_graph_size", &[0x8b, 0x07, 0xc3]),
    ("ggml_graph_n_nodes", &[0x8b, 0x47, 4, 0xc3]),
    ("ggml_graph_nodes", &[0x48, 0x8b, 0x47, 16, 0xc3]),
    ("ggml_get_data", &[0x48, 0x8b, 0x87, 248, 0, 0, 0, 0xc3]),
    ("ggml_get_name", &[0x48, 0x8d, 0x87, 0, 1, 0, 0, 0xc3]),
    (
        "ggml_nelements",
        &[
            0x48, 0x8b, 0x47, 16, 0x48, 0x0f, 0xaf, 0x47, 24, 0x48, 0x0f, 0xaf, 0x47, 32, 0x48,
            0x0f, 0xaf, 0x47, 40, 0xc3,
        ],
    ),
    ("ggml_get_unary_op", &[0x83, 0x7f, 80, 82, 0xc3]),
    ("ggml_set_input", &[0x83, 0x8f, 148, 0, 0, 0, 1, 0xc3]),
    ("ggml_is_view", &[0x48, 0x83, 0xbf, 232, 0, 0, 0, 0, 0xc3]),
    (
        "ggml_backend_view_init",
        &[0x48, 0x8b, 0x87, 32, 1, 0, 0, 0xc3],
    ),
    ("ggml_tensor_overhead", &[0xb8, 0x70, 1, 0, 0, 0xc3]),
    (
        "ggml_backend_buffer_get_type",
        &[0x48, 0x8b, 0x47, 16, 0xc3],
    ),
    (
        "ggml_backend_buffer_get_size",
        &[0x48, 0x8b, 0x47, 32, 0xc3],
    ),
    ("ggml_backend_buffer_get_usage", &[0x8b, 0x47, 40, 0xc3]),
    ("ggml_backend_sched_get_n_backends", &[0x8b, 0x47, 4, 0xc3]),
    (
        "ggml_backend_sched_get_backend",
        &[0x48, 0x8b, 0x44, 0xf7, 8, 0xc3],
    ),
    // mov %edi,%edi; lea OPERATIONS(%rip),%rax; mov (%rax,%rdi,8),%rax; ret
    (
        "ggml_op_name",
        &[
            0x89, 0xff, 0x48, 0x8d, 0x05, 0xf7, 0x0f, 0, 0, 0x48, 0x8b, 0x04, 0xf8, 0xc3,
        ],
    ),
    // lea VERSION(%rip),%rax; ret
    ("ggml_version", &[0x48, 0x8d, 0x05, 0x59, 0x10, 0, 0, 0xc3]),
    ("ggml_commit", &[0x48, 0x8d, 0x05, 0x59, 0x10, 0, 0, 0xc3]),
];

/// The longest start of a traced function that [`first_push`] knows.
const TRACED_FUNCTION: [u8; 25] = [
    0xf3, 0x0f, 0x1e, 0xfa, // endbr64
    0x4c, 0x8d, 0x54, 0x24, 0x08, // lea 0x8(%rsp),%r10
    0x48, 0x83, 0xe4, 0xe0, // and $-32,%rsp
    0xc5, 0xf9, 0xef, 0xc0, // vpxor %xmm0,%xmm0,%xmm0
    0x45, 0x89, 0xc3, // mov %r8d,%r11d
    0x41, 0xff, 0x72, 0xf8, // push -0x8(%r10)
    0x55, // push %rbp
];
/// call *0x10(%rbx,%rax,8)
const CALL: [u8; 4] = [0xff, 0x54, 0xc3, 0x10];

/// Looks up the functions in a library that consists of these bytes, and decodes their machine code.
pub fn read_library(data: &[u8]) {
    let memory = EngineMemory::new([data, &vec![0; PADDING_BYTES]].concat());
    for (i, word) in data.as_chunks().0.iter().enumerate() {
        let word = u64::from_le_bytes(*word);
        if word >> 32 == ADDRESS {
            let offset = usize::try_from(word & 0xffff_ffff).unwrap();
            memory.write(8 * i, &memory.address(offset).0.to_le_bytes());
        }
    }
    let process = this_process();
    let end = data.len() + PADDING_BYTES;
    let maps = memory.mapping(0, end, "r-xp 00000000 00:01 7 /libggml.so");
    let maps = Mappings::parse(&maps);
    for image in images(process, &maps).0 {
        _ = detect_layout(process, &image);
        for (name, _) in FUNCTIONS {
            if let Ok(Some(at)) = image.function(process, name) {
                read_accessor(process, at);
            }
        }
    }

    let file = file_with(data);
    let mut found = functions(file, &[PREFIX]).unwrap_or_default();
    found.extend(llamafile::read_symbols(file, &[PREFIX]).unwrap_or_default());
    for (name, _) in found {
        assert!(name.starts_with(PREFIX) && name.len() <= 256, "{name:?}");
    }

    let is_push = |code: &[u8]| matches!(code, [0x50..=0x57, ..] | [0x41, 0x50..=0x57, ..]);
    for code in data.chunks(FUNCTION_BYTES) {
        assert!(first_push(code).is_none_or(|(at, _)| is_push(&code[at..])));
        ends_with_call(code);
    }

    // The ELF header never looks like a block of glibc, so the first one begins behind its magic
    // number.
    let heap = memory.mapping(16, end, "rw-p 00000000 00:00 0");
    Mappings::parse(&heap).iter().for_each(check_parts);
    for text in texts(data) {
        assert!(!text.iter().any(u8::is_ascii_control));
        let is_name = |path: &Path| path.as_os_str().as_bytes().ends_with(b".gguf");
        assert!(paths_in(&text).all(is_name));
    }
}

/// Splits a mapping into the blocks that glibc has allocated. They must cover the whole mapping.
fn check_parts(mapping: &Mapping) {
    // With small pages, the blocks can be small, too.
    const PAGE_BYTES: u64 = 16;
    let mut end = mapping.start;
    for part in split(this_process(), mapping, PAGE_BYTES) {
        assert!(part.start == end && part.bytes > 0, "{part:?}");
        end = end.plus(part.bytes);
    }
    assert_eq!(end, mapping.end);
}

/// Returns a deleted file with this content. It is the same one for all inputs.
fn file_with(data: &[u8]) -> &'static File {
    static FILE: OnceLock<File> = OnceLock::new();
    let file = FILE.get_or_init(|| {
        let name = format!("tt-target-fuzz-{}", std::process::id());
        let path = std::env::temp_dir().join(name);
        let mut options = File::options();
        let options = options.read(true).write(true).create_new(true);
        let file = options.open(&path).unwrap();
        fs::remove_file(path).unwrap();
        file
    });
    file.set_len(0).unwrap();
    file.write_all_at(data, 0).unwrap();
    file
}

/// Returns a small library with these functions, from which the fuzzer starts. The table of its
/// exported symbols is also the one of all symbols, which a program can have in its file.
pub fn library() -> Vec<u8> {
    const DYNAMIC: usize = 0x100;
    const SECTIONS: usize = 0x180;
    const HASH: usize = 0x200;
    const SYMBOLS: usize = 0x300;
    const NAMES: usize = 0x500;
    const CODE: usize = 0x800;
    /// The functions above contain the distances to the table of operations, the version and the
    /// commit.
    const OPERATIONS: usize = CODE + FUNCTION_BYTES * 16 + 0x1000;
    const VERSION: usize = CODE + FUNCTION_BYTES * 17 + 0x1060;
    const COMMIT: usize = CODE + FUNCTION_BYTES * 18 + 0x1060;
    const OPERATION_NAMES: usize = 0xb00;
    const PT_LOAD: u8 = 1;
    const PT_DYNAMIC: u8 = 2;
    const SHT_SYMTAB: u8 = 2;
    const SHT_STRTAB: u8 = 3;
    let mut library = vec![0; 0x1b00];
    let mut write = |at: usize, bytes: &[u8]| library[at..][..bytes.len()].copy_from_slice(bytes);

    write(0, b"\x7fELF\x02\x01");
    // The offsets of the program headers and of the section headers, and then the size and the
    // number of each.
    write(32, &64_u64.to_le_bytes());
    write(40, &as_u64(SECTIONS).to_le_bytes());
    write(54, &[56, 0, 2, 0, 64, 0, 2, 0]);
    write(64, &[PT_LOAD]);
    write(120, &[PT_DYNAMIC]);
    write(120 + 16, &as_u64(DYNAMIC).to_le_bytes());
    write(120 + 40, &64_u64.to_le_bytes());
    let tables = [(5_u64, NAMES), (6, SYMBOLS), (0x6fff_fef5, HASH)];
    for (i, (tag, at)) in tables.into_iter().enumerate() {
        write(DYNAMIC + 16 * i, &tag.to_le_bytes());
        write(DYNAMIC + 16 * i + 8, &as_u64(at).to_le_bytes());
    }
    let symbol_bytes = 24 * FUNCTIONS.len();
    let sections = [
        (SHT_SYMTAB, SYMBOLS, symbol_bytes),
        (SHT_STRTAB, NAMES, CODE - NAMES),
    ];
    for (i, (kind, at, bytes)) in sections.into_iter().enumerate() {
        let section = SECTIONS + 64 * i;
        write(section + 4, &[kind]);
        write(section + 24, &as_u64(at).to_le_bytes());
        write(section + 32, &as_u64(bytes).to_le_bytes());
        // The number of the section with the names.
        write(section + 40, &[1]);
    }

    // A GNU hash table with one bucket and without a Bloom filter. The first symbol has index 0.
    write(HASH, &1_u32.to_le_bytes());
    let mut name_at = NAMES;
    for (i, (name, code)) in FUNCTIONS.into_iter().enumerate() {
        let add = |hash: u32, byte: u8| hash.wrapping_mul(33).wrapping_add(byte.into());
        let hash = name.bytes().fold(5381, add);
        let is_last = u32::from(i + 1 == FUNCTIONS.len());
        write(HASH + 20 + 4 * i, &(hash & !1 | is_last).to_le_bytes());
        let (symbol, code_at) = (SYMBOLS + 24 * i, CODE + FUNCTION_BYTES * i);
        let name_offset = u32::try_from(name_at - NAMES).unwrap();
        write(symbol, &name_offset.to_le_bytes());
        // A function that is defined in this file.
        write(symbol + 4, &[2, 0, 1, 0]);
        write(symbol + 8, &as_u64(code_at).to_le_bytes());
        write(code_at, code);
        write(name_at, name.as_bytes());
        name_at += name.len() + 1;
    }
    // The next function calls another one at its end.
    let traced = CODE + FUNCTION_BYTES * FUNCTIONS.len();
    write(traced, &TRACED_FUNCTION);
    write(traced + FUNCTION_BYTES - CALL.len(), &CALL);

    let operations = [
        "NONE",
        "GET_ROWS",
        "MUL_MAT_ID",
        "ADD_ID",
        "RESHAPE",
        "VIEW",
        "PERMUTE",
        "TRANSPOSE",
        "CONT",
        "CPY",
        "SCALE",
    ];
    for (i, name) in operations.into_iter().enumerate() {
        let at = OPERATION_NAMES + 16 * i;
        write(at, name.as_bytes());
        let address = ADDRESS << 32 | as_u64(at);
        write(OPERATIONS + 8 * i, &address.to_le_bytes());
    }
    write(VERSION, b"0.9.4");
    write(COMMIT, b"abcdef0");
    library
}
