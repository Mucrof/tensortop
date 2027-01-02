//! Reads the symbols of a llamafile.
//!
//! A llamafile runs on several operating systems, so it isn't an ELF file. It begins with a shell
//! script that starts a loader, which maps the code. The names of the functions are in a file inside
//! it.

use std::{
    fs::File,
    io,
    os::unix::fs::{FileExt, MetadataExt},
    sync::{Mutex, PoisonError},
};

use miniz_oxide::inflate::decompress_to_vec_with_limit;
use tt_model::zip::{Compression, Member, members};

use crate::{
    files::FileVersion,
    image::{MAX_FUNCTIONS, MAX_SYMBOLS_BYTES, matching_name, number},
};

/// The symbol table for x86-64. There is another one for ARM.
/// COSMOPOLITAN(4.0.2): libc/runtime/getsymboltable.c GetSymbolTableFromZip
const SYMBOL_TABLE: &str = ".symtab.amd64";

/// Names and addresses.
type Symbols = Vec<(String, u64)>;

/// The prefixes, and the device, inode and version of the file.
type Key = (&'static [&'static str], u64, u64, FileVersion);

/// The symbols that were read last. While tensortop waits for an engine to load its model, it opens
/// the process several times per second, and decompressing the table takes most of that time.
static LAST: Mutex<Option<(Key, Symbols)>> = Mutex::new(None);

/// Returns the symbols whose names start with one of `prefixes`, with their addresses in memory.
/// The table doesn't say which of them are functions. The list is empty if this isn't a llamafile.
pub fn symbols(file: &File, prefixes: &'static [&'static str]) -> io::Result<Symbols> {
    let metadata = file.metadata()?;
    let version = FileVersion::new(&metadata);
    let key = (prefixes, metadata.dev(), metadata.ino(), version);
    let mut last = LAST.lock().unwrap_or_else(PoisonError::into_inner);
    match &*last {
        Some((known, symbols)) if *known == key => Ok(symbols.clone()),
        _ => {
            let symbols = read_symbols(file, prefixes)?;
            *last = Some((key, symbols.clone()));
            Ok(symbols)
        }
    }
}

pub fn read_symbols(file: &File, prefixes: &[&str]) -> io::Result<Symbols> {
    let members = members(file).map_err(invalid)?;
    let Some(table) = members.iter().find(|member| member.name == SYMBOL_TABLE) else {
        return Ok(Vec::new());
    };
    let table = content(file, table)?;
    parse(&table, prefixes).ok_or_else(|| invalid("the symbol table is damaged"))
}

fn invalid(reason: impl ToString) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason.to_string())
}

/// Returns the content of a file in the archive.
fn content(archive: &File, member: &Member) -> io::Result<Vec<u8>> {
    if member.size_bytes.max(member.stored_bytes) > MAX_SYMBOLS_BYTES {
        return Err(invalid("the symbol table is too large"));
    }
    let data = member.data(archive).map_err(invalid)?;
    let size = |bytes: u64| usize::try_from(bytes).unwrap_or(0);
    let mut stored = vec![0; size(member.stored_bytes)];
    archive.read_exact_at(&mut stored, data.start)?;
    match member.compression {
        Compression::None => Ok(stored),
        Compression::Deflate => decompress_to_vec_with_limit(&stored, size(member.size_bytes))
            .map_err(|_| invalid("the symbol table cannot be decompressed")),
        Compression::Unsupported => Err(invalid("the symbol table has an unknown compression")),
    }
}

/// Returns the symbols whose names start with one of `prefixes`, or `None` if the table is invalid.
/// COSMOPOLITAN(4.0.2): libc/runtime/symbols.internal.h struct SymbolTable
fn parse(table: &[u8], prefixes: &[&str]) -> Option<Symbols> {
    const HEADER_BYTES: usize = 72;
    let (header, symbols) = table.split_at_checked(HEADER_BYTES)?;
    // The second number is the version of the format.
    if !header.starts_with(b"SYMT\x01\0\0\0") {
        return None;
    }
    let offset = |at, bytes| usize::try_from(number(header, at, bytes)).ok();
    let (count, base) = (offset(8, 8)?, number(header, 32, 8));
    let (names, text) = (table.get(offset(64, 4)?..)?, table.get(offset(68, 4)?..)?);
    // For each symbol, its first and its last address, relative to the base.
    let symbols = symbols.as_chunks::<8>().0.get(..count)?;
    // The offset of its name in the text.
    let names = names.as_chunks::<4>().0.get(..count)?;
    let symbol = |(addresses, name): (&[u8; 8], &[u8; 4])| {
        let name = usize::try_from(u32::from_le_bytes(*name)).ok()?;
        let address = base.checked_add(number(addresses, 0, 4))?;
        Some((matching_name(text, name, prefixes)?, address))
    };
    let found = symbols.iter().zip(names).filter_map(symbol);
    Some(found.take(MAX_FUNCTIONS).collect())
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        path::Path,
        sync::atomic::{AtomicU32, Ordering},
        thread,
        time::Duration,
    };

    use miniz_oxide::deflate::compress_to_vec;
    use tt_fixtures::{ArchivedFile, archive, symbol_table};

    use super::*;
    use crate::{
        accessor::tests::code as machine_code,
        ggml::{LLAMA_CPP, detect_layout},
        image::{Image, add_llamafile},
        memory::{Address, Mappings, Process},
        system::map_code,
    };

    const PREFIXES: [&str; 2] = ["ggml_", "iqk_"];
    const FIRST_BYTES: &[u8] = b"MZqFpD='";

    /// Returns the mappings of this file in this process. The tests run in the same process, and some
    /// have mapped other files.
    fn mappings_of(path: &Path) -> Mappings {
        let maps = fs::read_to_string("/proc/self/maps").unwrap();
        let path = format!(" {}", path.to_str().unwrap());
        let lines = maps.lines().filter(|line| line.ends_with(&path));
        Mappings::parse(&lines.collect::<Vec<&str>>().join("\n"))
    }

    /// Writes a file like a llamafile, maps its code into this process and returns what
    /// [`add_llamafile`] finds. The code has one page, and `code` is called with its address.
    fn load(code: impl Fn(Address) -> Vec<u8>, symbols: &[(&str, u32)]) -> (Image, Address) {
        const CODE: usize = 0x10000;
        static COUNT: AtomicU32 = AtomicU32::new(0);
        let number = COUNT.fetch_add(1, Ordering::Relaxed);
        let name = format!("tensortop-llamafile-{number}-{}", std::process::id());
        let path = std::env::temp_dir().join(name);
        let mut program = FIRST_BYTES.to_vec();
        program.resize(CODE + 4096, 0);
        fs::write(&path, &program).unwrap();
        let page = map_code(&File::open(&path).unwrap(), 0x10000, None).unwrap();

        let code = code(page);
        program[CODE..CODE + code.len()].copy_from_slice(&code);
        let table = symbol_table(page.0, symbols);
        let compressed = compress_to_vec(&table, 6);
        let table = ArchivedFile {
            method: 8,
            size_bytes: table.len(),
            ..ArchivedFile::stored(SYMBOL_TABLE, &compressed)
        };
        let other = ArchivedFile::stored(".cosmo", b"");
        fs::write(&path, archive(&program, &[other, table], false).0).unwrap();

        let (maps, mut images) = (mappings_of(&path), Vec::new());
        let added = add_llamafile(Process::current(), &maps, &mut images, &PREFIXES);
        fs::remove_file(&path).unwrap();
        added.unwrap();
        let image = images.pop().unwrap();
        assert_eq!(
            (images.len(), image.path.as_str()),
            (0, path.to_str().unwrap())
        );
        (image, page)
    }

    #[test]
    fn functions_of_a_mapped_llamafile_are_found() {
        let symbols = [
            ("main", 0),
            ("ggml_first", 0x10),
            ("iqk_second", 0xff0),
            // Behind the code, so it's a variable.
            ("ggml_variable", 0x1000),
        ];
        let (image, page) = load(|_| Vec::new(), &symbols);
        let found = symbols.map(|(name, _)| image.function(Process::current(), name).unwrap());
        let expected = [None, Some(page.plus(0x10)), Some(page.plus(0xff0)), None];
        assert_eq!(found, expected);
    }

    /// The linker has removed the functions that the engine doesn't use. This includes some of the
    /// accessors with which the layout is checked in other builds.
    /// COSMOPOLITAN(4.0.2): tool/cosmocc/bin/cosmocc --gc-sections
    #[test]
    fn layout_is_detected_without_unused_functions() {
        const FUNCTIONS: [(&str, &str); 14] = [
            ("ggml_graph_n_nodes", "8b4704 c3"),
            ("ggml_graph_node", "488b4710 4863f6 488b04f0 c3"),
            ("ggml_get_data_f32", "488b87f8000000 c3"),
            ("ggml_get_name", "488d8700010000 c3"),
            (
                "ggml_nelements",
                "488b4710 480faf4718 480faf4720 480faf4728 c3",
            ),
            ("ggml_get_unary_op", "837f505c 8b4754 c3"),
            ("ggml_set_input", "838f9400000001 c3"),
            ("ggml_backend_view_init", "488b87e8000000 4885c0 c3"),
            ("ggml_tensor_overhead", "b870010000 c3"),
            ("ggml_backend_buffer_get_type", "488b4760 c3"),
            ("ggml_backend_buffer_get_size", "488b4770 c3"),
            ("ggml_backend_buffer_set_usage", "897778 c3"),
            // The displacement leads from the end of its first instruction to the table.
            ("ggml_op_name", "488d0577020000 488b04f8 c3"),
            // The same function as above, with an assertion.
            (
                "checked_get_data_f32",
                "53 4889fb 8b07 85c0 751c 488b83f8000000 5b c3",
            ),
        ];
        const FUNCTION_BYTES: usize = 32;
        const TABLE: usize = 0x400;
        let operations = "NONE RESHAPE VIEW PERMUTE TRANSPOSE CONT CPY SCALE GET_ROWS MUL_MAT_ID";
        let code = |page: Address| {
            let mut code = vec![0; 4096];
            for (function, (_, digits)) in code.chunks_mut(FUNCTION_BYTES).zip(FUNCTIONS) {
                // Every function begins with this NOP.
                let digits = machine_code(&format!("6690 {digits}"));
                function[..digits.len()].copy_from_slice(&digits);
            }
            let mut text = 0x800;
            for (i, name) in operations.split(' ').enumerate() {
                let address = page.0 + u64::try_from(text).unwrap();
                code[TABLE + 8 * i..][..8].copy_from_slice(&address.to_le_bytes());
                code[text..][..name.len()].copy_from_slice(name.as_bytes());
                text += name.len() + 1;
            }
            code
        };
        let starts = (0..).step_by(FUNCTION_BYTES);
        let symbols = FUNCTIONS
            .iter()
            .zip(starts)
            .map(|((name, _), at)| (*name, at));
        let symbols: Vec<(&str, u32)> = symbols.collect();

        let process = Process::current();
        let (image, _) = load(code, &symbols);
        let layout = detect_layout(process, &image).unwrap();
        assert_eq!(layout.variant, &LLAMA_CPP);
        assert_eq!((layout.tensor_bytes, layout.buffer_context), (336, 0x68));
        assert_eq!(layout.buffer_usage, 0x78);
        assert_eq!(layout.operations.mul_mat_id, 9);
        let mut checked = symbols.clone();
        checked.retain(|(name, _)| *name != "ggml_get_data_f32");
        for (name, _) in &mut checked {
            if *name == "checked_get_data_f32" {
                *name = "ggml_get_data_f32";
            }
        }
        let (image, _) = load(code, &checked);
        assert_eq!(detect_layout(process, &image).unwrap(), layout);
        // No field is assumed to have its usual offset.
        for removed in [
            "ggml_graph_n_nodes",
            "ggml_graph_node",
            "ggml_get_data_f32",
            "ggml_backend_buffer_set_usage",
        ] {
            let mut symbols = symbols.clone();
            symbols.retain(|(name, _)| *name != removed);
            let (image, _) = load(code, &symbols);
            assert!(detect_layout(process, &image).is_err(), "{removed}");
        }
    }

    #[test]
    fn file_that_is_mapped_from_its_start_is_not_opened() {
        let line = |offset: &str| format!("10000-11000 r-xp {offset} 00:01 7 /missing\n");
        for (maps, is_opened) in [
            (mappings_of(&std::env::current_exe().unwrap()), false),
            (Mappings::parse(&line("00000000")), false),
            // This fails, because the file doesn't exist.
            (Mappings::parse(&line("00001000")), true),
        ] {
            assert!(maps.iter().any(|mapping| mapping.executable));
            let mut images = Vec::new();
            let result = add_llamafile(Process::current(), &maps, &mut images, &PREFIXES);
            assert_eq!((images.len(), result.is_err()), (0, is_opened));
        }
    }

    #[test]
    fn damaged_symbol_table_is_rejected() {
        let symbols = [("ggml_first", 0), ("other", 16), ("ggml_second", 32)];
        let table = symbol_table(0x40_0000, &symbols);
        let expected = [("ggml_first", 0x40_0000), ("ggml_second", 0x40_0020)];
        let expected = expected.map(|(name, at)| (name.to_owned(), at)).to_vec();
        assert_eq!(parse(&table, &PREFIXES), Some(expected.clone()));
        // Without the end of the text, the last name is shorter.
        let text = table.len() - "\0ggml_first\0other\0ggml_second\0".len();
        for length in 0..text {
            assert_eq!(parse(&table[..length], &PREFIXES), None, "{length}");
        }
        let set = |at: usize, value: &[u8]| {
            let mut table = table.clone();
            table[at..at + value.len()].copy_from_slice(value);
            parse(&table, &PREFIXES)
        };
        // The magic number, the version, and then the number of symbols.
        assert_eq!(set(0, b"X"), None);
        assert_eq!(set(4, &[2]), None);
        assert_eq!(set(8, &[200]), None);
        assert_eq!(set(8, &[0xff; 8]), None);
        // The offsets of the names and of their text.
        assert_eq!(set(64, &[0xff; 4]), None);
        assert_eq!(set(68, &[0xff; 4]), None);
        // The name of the first symbol is outside of the table.
        let names = 72 + 8 * symbols.len();
        assert_eq!(set(names, &[0xff; 4]), Some(expected[1..].to_vec()));
        // Its address doesn't fit into 64 bits.
        assert_eq!(set(32, &[0xff; 8]).unwrap().len(), 1);
        // Any other value only changes which symbols are found.
        for at in 0..table.len() {
            for value in [0, 1, 0x7f, 0xff] {
                let found = set(at, &[value]).unwrap_or_default();
                assert!(found.len() <= symbols.len(), "{at} {value}: {found:?}");
            }
        }
    }

    #[test]
    fn symbols_are_read_again_if_the_file_has_changed() {
        let name = format!("tensortop-changed-{}", std::process::id());
        let path = std::env::temp_dir().join(name);
        fs::write(&path, b"").unwrap();
        let file = File::open(&path).unwrap();
        for name in ["ggml_one", "ggml_two"] {
            let table = symbol_table(0, &[(name, 16)]);
            let member = ArchivedFile::stored(SYMBOL_TABLE, &table);
            // The kernel updates the time of a file at most once per tick, which takes up to 10 ms.
            thread::sleep(Duration::from_millis(20));
            fs::write(&path, archive(FIRST_BYTES, &[member], false).0).unwrap();
            for _ in 0..2 {
                let found = symbols(&file, &PREFIXES).unwrap();
                assert_eq!(found, [(name.to_owned(), 16)]);
            }
        }
        fs::remove_file(path).unwrap();
    }

    /// Returns what is wrong with a file that contains this member.
    fn error_of(member: ArchivedFile<'_>) -> String {
        let name = format!("tensortop-damaged-{}", std::process::id());
        let path = std::env::temp_dir().join(name);
        fs::write(&path, archive(FIRST_BYTES, &[member], false).0).unwrap();
        let file = File::open(&path).unwrap();
        fs::remove_file(path).unwrap();
        symbols(&file, &PREFIXES).unwrap_err().to_string()
    }

    /// Any user can run a program with such a file, and we scan all processes.
    #[test]
    fn symbol_table_is_only_decompressed_up_to_its_size() {
        let zeros = compress_to_vec(&[0; 1 << 20], 6);
        let with_size = |size_bytes: usize| ArchivedFile {
            method: 8,
            size_bytes,
            ..ArchivedFile::stored(SYMBOL_TABLE, &zeros)
        };
        let limit = usize::try_from(MAX_SYMBOLS_BYTES).unwrap();
        for (member, error) in [
            (with_size(limit + 1), "the symbol table is too large"),
            (with_size(1000), "the symbol table cannot be decompressed"),
            (with_size(1 << 20), "the symbol table is damaged"),
            (
                ArchivedFile {
                    method: 12,
                    ..with_size(1000)
                },
                "the symbol table has an unknown compression",
            ),
        ] {
            assert_eq!(error_of(member), error);
        }
    }
}
