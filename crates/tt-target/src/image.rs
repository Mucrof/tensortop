//! Looks up functions by name in the program and the libraries that a process has loaded.
//!
//! Exported symbols are read from the memory of the process, because the file may have been deleted
//! or be inside a container. A statically linked engine doesn't export its functions. Their names
//! are only in `.symtab`, which isn't loaded into memory, so that table is read from the program's
//! file. A llamafile has its own symbol table in the file.

use std::{
    collections::HashSet,
    fs::{self, File},
    io,
    os::unix::fs::FileExt,
    path::PathBuf,
};

use crate::{
    files::mapping_link,
    llamafile,
    memory::{Address, Mapping, Mappings, Process},
    system::{open_file, open_path, reopen},
};

/// A loaded program or library.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Image {
    pub path: String,
    /// The link to its file in `/proc/PID/map_files`.
    link: PathBuf,
    /// Whether this is a program and not a library.
    is_program: bool,
    /// Load bias: add it to an address in the file to get the address in memory.
    bias: u64,
    /// `None` if there is no dynamic symbol table, as in a static executable.
    exported: Option<DynamicSymbols>,
    /// Functions from `.symtab`, which [`add_symtab_functions`] reads, or from the symbol table of a
    /// llamafile.
    symtab: Vec<(String, Address)>,
}

/// Addresses of the dynamic string table, the dynamic symbol table and the GNU hash table.
#[derive(Clone, PartialEq, Eq, Debug)]
struct DynamicSymbols {
    strings: Address,
    symbols: Address,
    hash: Address,
}

const PT_LOAD: u64 = 1;
const PT_DYNAMIC: u64 = 2;
const PT_INTERP: u64 = 3;

/// Limits for values that come from the process. Any user can run a process with crafted libraries,
/// and that must not hold up a scan of all processes. Real processes have a few hundred libraries
/// at most, and a library has about ten segments, fewer than a hundred dynamic entries, and hash
/// chains of up to twenty names.
///
/// These limits don't help if a library is on a FUSE or network file system that doesn't respond. A
/// page that isn't in RAM then blocks the read, and not even SIGKILL ends it. We can't skip these
/// file systems, because AppImages run from FUSE.
/// KERNEL(7.0, 7.4): fs/fuse/dev.c request_wait_answer
const MAX_IMAGES: usize = 2000;
const MAX_SEGMENTS: u64 = 64;
const MAX_ENTRIES: u64 = 512;
const MAX_CHAIN: usize = 256;
/// Maximum number of symbols with a matching hash to check. There can be more than one, for example
/// if a library has several versions of a function.
const MAX_HASH_MATCHES: usize = 8;
/// The symbol tables of an engine have a few MB, its names are shorter than 256 bytes, and a few
/// thousand of them match. Much larger values can only come from a broken or crafted file.
pub const MAX_SYMBOLS_BYTES: u64 = 1 << 26;
const MAX_NAME_BYTES: usize = 256;
pub const MAX_FUNCTIONS: usize = 1 << 16;

/// Returns the program and the libraries that a process has loaded. The second value says why
/// something that may be a library was skipped, as a sentence about the process.
pub fn images(process: Process, maps: &Mappings) -> (Vec<Image>, Option<String>) {
    let (mut found, mut limit_error) = (Vec::new(), None);
    let mut checked = 0;
    for (i, first) in maps.iter().enumerate() {
        if first.file.is_none() || first.offset_bytes != 0 {
            continue;
        }
        // The following mappings that belong to the same loaded library.
        let is_same = |mapping: &&Mapping| {
            mapping.file.is_none() || (mapping.file == first.file && mapping.offset_bytes != 0)
        };
        let mut rest = maps
            .from(i + 1)
            .iter()
            .take_while(is_same)
            .filter(|mapping| mapping.file.is_some());
        if !first.executable && !rest.any(|mapping| mapping.executable) {
            continue;
        }
        if checked == MAX_IMAGES {
            limit_error = Some(format!(
                "ggml was not found in its first {MAX_IMAGES} libraries"
            ));
            break;
        }
        checked += 1;
        match Image::read(process, first) {
            Ok(Some(image)) => found.push(image),
            Err(error) if error.kind() == io::ErrorKind::InvalidData => {
                limit_error = Some(error.to_string());
            }
            // Not an ELF file, or not readable, so it isn't a library in use.
            _ => {}
        }
    }
    (found, limit_error)
}

/// Adds the functions in the program's `.symtab` whose names start with one of `prefixes`.
pub fn add_symtab_functions(
    process: Process,
    images: &mut [Image],
    prefixes: &[&str],
) -> io::Result<()> {
    let link = process.file("exe");
    // If the file was deleted, this link and `maps` both have " (deleted)" at the end of the path,
    // so they still match.
    let path = fs::read_link(&link)?;
    // The loader has mapped the program like a library. The path on the command line can be a
    // symlink, and the file can have been moved or replaced, so it isn't compared.
    let has_loader = process.program_of_loader().is_some();
    let is_it = |image: &&mut Image| match has_loader {
        true => image.is_program,
        false => path.as_os_str() == image.path.as_str(),
    };
    // The program can be mapped twice, but its file only needs to be read once.
    if let Some(program) = images.iter_mut().find(is_it) {
        let bias = program.bias;
        let file = match has_loader {
            true => program.open_file(process)?,
            false => open_file(&link)?,
        };
        let found = functions(&file, prefixes)?;
        let in_memory = |(name, address)| (name, Address(address).plus(bias));
        program.symtab = found.into_iter().map(in_memory).collect();
    }
    Ok(())
}

/// Adds the program if it is a llamafile, with the functions whose names start with one of
/// `prefixes`. [`images`] skips it, because the start of such a file isn't mapped.
pub fn add_llamafile(
    process: Process,
    maps: &Mappings,
    images: &mut Vec<Image>,
    prefixes: &'static [&'static str],
) -> io::Result<()> {
    // Other programs and libraries are mapped from their start, so their files aren't opened.
    let from_start = maps.iter().filter(|mapping| mapping.offset_bytes == 0);
    let from_start: HashSet<_> = from_start.map(|mapping| &mapping.file).collect();
    let is_candidate = |mapping: &&Mapping| {
        mapping.executable && mapping.file.is_some() && !from_start.contains(&mapping.file)
    };
    // The address of the program is fixed, and below that of everything else.
    let Some(code) = maps.iter().find(is_candidate) else {
        return Ok(());
    };
    let mut image = Image {
        path: code.path.clone(),
        link: process.file(&mapping_link(code)),
        is_program: true,
        bias: 0,
        exported: None,
        symtab: Vec::new(),
    };
    let found = llamafile::symbols(&image.open_file(process)?, prefixes)?;
    let is_function = |(_, address): &(String, Address)| {
        let mapping = maps.at(*address);
        mapping.is_some_and(|mapping| mapping.executable && mapping.file == code.file)
    };
    let found = found.into_iter().map(|(name, at)| (name, Address(at)));
    image.symtab = found.filter(is_function).collect();
    if !image.symtab.is_empty() {
        images.push(image);
    }
    Ok(())
}

impl Image {
    fn read(process: Process, first: &Mapping) -> io::Result<Option<Image>> {
        let header: [u8; 64] = process.read(first.start)?;
        // Only 64-bit little-endian ELF files. Their program headers always have 56 bytes.
        // KERNEL(7.0, 7.4): fs/binfmt_elf.c load_elf_phdrs
        if !header.starts_with(b"\x7fELF\x02\x01") || number(&header, 54, 2) != 56 {
            return Ok(None);
        }
        let count = number(&header, 56, 2);
        if count > MAX_SEGMENTS {
            let library = &first.path;
            let reason = format!("invalid number of segments in {library}: {count}");
            return Err(io::Error::new(io::ErrorKind::InvalidData, reason));
        }
        let table = first.start.plus(number(&header, 32, 8));
        let bytes = usize::try_from(56 * count).unwrap_or(0);
        let mut segments = vec![0; bytes];
        process.read_pieces(&[(table, bytes)], &mut segments)?;
        let segments = segments.as_chunks::<56>().0;
        let segment_of = |kind| segments.iter().find(move |s| number(*s, 0, 4) == kind);
        let Some(lowest) = segment_of(PT_LOAD) else {
            return Ok(None);
        };
        let bias = first.start.0.wrapping_sub(number(lowest, 16, 8) & !0xfff);
        let entries = segment_of(PT_DYNAMIC).map_or(Ok(Vec::new()), |dynamic| {
            let bytes = number(dynamic, 40, 8).min(16 * MAX_ENTRIES);
            let at = Address(bias).plus(number(dynamic, 16, 8));
            process.read_up_to(at, usize::try_from(bytes).unwrap_or(0))
        })?;
        let entry = |tag: u64| {
            let mut entries = entries.as_chunks::<16>().0.iter();
            let found = entries.find(|e| [0, tag].contains(&number(*e, 0, 8)))?;
            let value = Address(number(found, 8, 8));
            // glibc relocates the addresses in this table when it loads a library. Other loaders
            // may not do that.
            let raw = value < first.start;
            let value = if raw { value.plus(bias) } else { value };
            // If DT_NULL came first, the table doesn't contain the tag.
            (number(found, 0, 8) == tag).then_some(value)
        };
        const NAMES: u64 = 5;
        const SYMBOLS: u64 = 6;
        const LIBRARY_NAME: u64 = 14;
        const GNU_HASH: u64 = 0x6fff_fef5;
        let exported = match (entry(NAMES), entry(SYMBOLS), entry(GNU_HASH)) {
            (Some(names), Some(symbols), Some(hash)) => Some(DynamicSymbols {
                strings: names,
                symbols,
                hash,
            }),
            _ => None,
        };
        Ok(Some(Image {
            path: first.path.clone(),
            link: process.file(&mapping_link(first)),
            // A program names the dynamic loader that it needs. So do a few libraries that can be
            // started, such as `libc.so.6`, but they also have a library name.
            is_program: segment_of(PT_INTERP).is_some() && entry(LIBRARY_NAME).is_none(),
            bias,
            exported,
            symtab: Vec::new(),
        }))
    }

    /// Opens the mapped file, because another one can be at its path by now.
    fn open_file(&self, process: Process) -> io::Result<File> {
        match open_path(&self.link) {
            // Only root can follow this link. Other users can't set a probe either, and only need
            // the symbols to see that the process is an engine.
            // KERNEL(7.0, 7.4): fs/proc/base.c proc_map_files_get_link
            Err(error) if error.kind() == io::ErrorKind::PermissionDenied => {
                let path = self.path.trim_start_matches('/');
                open_file(&process.file("root").join(path))
            }
            found => reopen(&found?),
        }
    }

    /// Returns the address of a function in memory.
    pub fn function(&self, process: Process, name: &str) -> io::Result<Option<Address>> {
        if let Some(exported) = &self.exported
            && let Some(found) = exported.function(process, name)?
        {
            return Ok(Some(found.plus(self.bias)));
        }
        let mut found = self.symtab.iter().filter(|(other, _)| other == name);
        // `.symtab` can contain several functions with the same name, which is ambiguous.
        let first = found.next().map(|(_, address)| *address);
        Ok(first.filter(|_| found.next().is_none()))
    }
}

/// Returns the functions in `.symtab` whose names start with one of `prefixes`, with their
/// addresses in the file. The list is empty if the file was stripped.
pub fn functions(file: &File, prefixes: &[&str]) -> io::Result<Vec<(String, u64)>> {
    let read = |at: u64, bytes: u64| {
        if bytes > MAX_SYMBOLS_BYTES {
            return Err(io::ErrorKind::InvalidData.into());
        }
        let mut read = vec![0; usize::try_from(bytes).unwrap_or(0)];
        file.read_exact_at(&mut read, at)?;
        io::Result::Ok(read)
    };
    let header = read(0, 64)?;
    let sections = read(number(&header, 40, 8), 64 * number(&header, 60, 2))?;
    let sections = sections.as_chunks::<64>().0;
    let read_segment = |section: &[u8; 64]| (number(section, 24, 8), number(section, 32, 8));
    const ALL_SYMBOLS: u64 = 2;
    let table = sections.iter().find(|s| number(*s, 4, 4) == ALL_SYMBOLS);
    let names = table.and_then(|t| sections.get(usize::try_from(number(t, 40, 4)).ok()?));
    let (Some(table), Some(names)) = (table, names) else {
        return Ok(Vec::new());
    };
    let (at, bytes) = read_segment(names);
    let names = read(at, bytes)?;
    let (at, bytes) = read_segment(table);
    let symbols = read(at, bytes)?;
    let function = |symbol: &[u8; 24]| {
        let start = usize::try_from(number(symbol, 0, 4)).ok()?;
        let name = matching_name(&names, start, prefixes).filter(|_| is_function(symbol))?;
        Some((name, number(symbol, 8, 8)))
    };
    Ok(symbols
        .as_chunks::<24>()
        .0
        .iter()
        .filter_map(function)
        .take(MAX_FUNCTIONS)
        .collect())
}

/// Returns the NUL-terminated name at this offset, if it starts with one of `prefixes`.
pub fn matching_name(names: &[u8], start: usize, prefixes: &[&str]) -> Option<String> {
    let name = names.get(start..)?;
    let has_prefix = |prefix: &&str| name.starts_with(prefix.as_bytes());
    if !prefixes.iter().any(has_prefix) {
        return None;
    }
    let name = &name[..name.len().min(MAX_NAME_BYTES)];
    let name = str::from_utf8(name.split(|byte| *byte == 0).next()?).ok()?;
    Some(name.to_owned())
}

/// Whether an entry of a symbol table is a function that is defined in this file.
fn is_function(symbol: &[u8]) -> bool {
    const FUNCTION: u64 = 2;
    number(symbol, 4, 1) & 15 == FUNCTION && number(symbol, 6, 2) != 0
}

/// Reads a little-endian integer of `count` bytes. Returns 0 if it's out of bounds.
pub fn number(bytes: &[u8], at: usize, count: usize) -> u64 {
    let bytes = bytes.get(at..at + count).unwrap_or_default();
    let push = |number: u64, byte: &u8| number << 8 | u64::from(*byte);
    bytes.iter().rev().fold(0, push)
}

impl DynamicSymbols {
    fn function(&self, process: Process, name: &str) -> io::Result<Option<Address>> {
        let hashed = |hash: u32, byte: u8| hash.wrapping_mul(33).wrapping_add(u32::from(byte));
        let wanted = u64::from(name.bytes().fold(5381, hashed));
        let head: [u8; 12] = process.read(self.hash)?;
        let [buckets, first, words] = [0, 4, 8].map(|at| number(&head, at, 4));
        if buckets == 0 {
            return Ok(None);
        }
        let bucket = self.hash.plus(16 + 8 * words);
        let chains = bucket.plus(4 * buckets);
        let start = u64::from(process.u32(bucket.plus(4 * (wanted % buckets)))?);
        // An empty bucket contains 0, which is below the index of the first hashed symbol.
        let Some(chain_start) = start.checked_sub(first) else {
            return Ok(None);
        };
        let chain = process.read_up_to(chains.plus(4 * chain_start), 4 * MAX_CHAIN)?;
        let chain = chain.as_chunks::<4>().0.iter().map(|h| number(h, 0, 4));
        let mut equal = 0;
        for (index, hash) in (start..).zip(chain) {
            // The lowest bit marks the end of the chain and isn't part of the hash.
            if hash | 1 == wanted | 1 {
                let symbol: [u8; 24] = process.read(self.symbols.plus(24 * index))?;
                let its_name = self.strings.plus(number(&symbol, 0, 4));
                if is_function(&symbol) && process.text(its_name).is_ok_and(|n| n == name) {
                    return Ok(Some(Address(number(&symbol, 8, 8))));
                }
                equal += 1;
            }
            if hash & 1 == 1 || equal == MAX_HASH_MATCHES {
                break;
            }
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use std::{
        io::{BufRead, BufReader, Write},
        os::unix::fs::symlink,
        path::Path,
        process::{Command, Stdio},
        time::Duration,
    };

    use super::*;
    use crate::files::tests::cpu_time;

    #[test]
    fn exported_functions_are_found_in_memory() {
        let process = Process::current();
        let (images, limit_error) = images(process, &process.mappings().unwrap());
        assert_eq!(limit_error, None);
        let found = |name: &str| {
            images
                .iter()
                .find_map(|image| image.function(process, name).ok().flatten())
        };
        let getpid = libc::getpid as *const () as u64;
        assert_eq!(found("getpid"), Some(Address(getpid)));
        assert_eq!(found("missing_function"), None);
    }

    #[test]
    fn unexported_function_is_found_in_the_program_file() {
        let process = Process::current();
        let (mut images, _) = images(process, &process.mappings().unwrap());
        let known = is_function as *const () as u64;
        let name_of_it = |image: &Image| {
            let found = image.symtab.iter().filter(|(_, at)| at.0 == known);
            found.map(|(name, _)| name.clone()).next()
        };
        assert_eq!(images.iter().find_map(name_of_it), None);
        // Only functions directly in a module, with Rust's current and older name mangling. Nearly
        // all functions of this program start with "_", and they are more than the limit.
        let prefixes = ["missing_", "_RNvNtCs", "_ZN9tt_target"];
        add_symtab_functions(process, &mut images, &prefixes).unwrap();
        let (program, name) = images
            .iter()
            .find_map(|image| Some((image, name_of_it(image)?)))
            .unwrap();
        assert!(name.contains("is_function"), "{name}");
        let found = program.function(process, &name).unwrap();
        assert_eq!(found, Some(Address(known)));

        // The same name twice is ambiguous.
        let mut program = program.clone();
        program.symtab.push((name.clone(), Address(1)));
        assert_eq!(program.function(process, &name).unwrap(), None);
    }

    /// Starts a program with the dynamic loader and a symlink, and then calls `change` with the path
    /// of its file. Returns the functions that are found, and the one that the program has.
    fn functions_of_loaded_program(
        name: &str,
        change: impl FnOnce(&Path),
    ) -> [Vec<(String, Address)>; 2] {
        const PROGRAM: &str = r#"
            #include <stdio.h>
            void unexported_function(void) { printf("%p\n", unexported_function); fflush(stdout); }
            int main(void) { unexported_function(); getchar(); }
        "#;
        let name = format!("tensortop-symbols-{name}-{}", std::process::id());
        let dir = std::env::temp_dir().join(name);
        fs::create_dir_all(&dir).unwrap();
        let program = dir.join("program");
        symlink(&program, dir.join("link")).unwrap();
        let mut compiler = Command::new("cc");
        let compiler = compiler.args(["-x", "c", "-", "-o"]).arg(&program);
        let mut compiler = compiler.stdin(Stdio::piped()).spawn().unwrap();
        let mut source = compiler.stdin.take().unwrap();
        source.write_all(PROGRAM.as_bytes()).unwrap();
        drop(source);
        assert!(compiler.wait().unwrap().success());

        let mut command = Command::new(Process::current().dynamic_loader());
        let command = command.arg("./link").current_dir(&dir);
        let command = command.stdin(Stdio::piped()).stdout(Stdio::piped());
        let mut started = command.spawn().unwrap();
        let mut output = BufReader::new(started.stdout.take().unwrap());
        let mut address = String::new();
        output.read_line(&mut address).unwrap();
        change(&program);
        let process = Process(started.id().cast_signed());
        let (mut images, _) = images(process, &process.mappings().unwrap());
        let added = add_symtab_functions(process, &mut images, &["unexported_"]);
        started.kill().unwrap();
        started.wait().unwrap();
        fs::remove_dir_all(&dir).unwrap();
        added.unwrap();
        let address = address.trim().trim_start_matches("0x");
        let address = Address(u64::from_str_radix(address, 16).unwrap());
        let found = images.into_iter().flat_map(|image| image.symtab);
        let expected = ("unexported_function".to_owned(), address);
        [found.collect(), vec![expected]]
    }

    #[test]
    fn unexported_function_is_found_if_the_dynamic_loader_has_started_the_program() {
        let [found, expected] = functions_of_loaded_program("loaded", |_| {});
        assert_eq!(found, expected);
    }

    /// The symbols of the new file would lead to wrong addresses.
    #[test]
    #[ignore = "needs root"]
    fn root_unexported_function_is_found_if_the_file_of_the_program_was_replaced() {
        let replace = |program: &Path| {
            fs::remove_file(program).unwrap();
            fs::copy("/proc/self/exe", program).unwrap();
        };
        let [found, expected] = functions_of_loaded_program("replaced", replace);
        assert_eq!(found, expected);
    }

    /// A crafted library with these values in its ELF header. All symbols that it exports have the
    /// same hash as `name`, and the end of the hash chain is never marked.
    fn crafted_library(segments: u16, segment_bytes: u16, name: &str) -> Vec<u8> {
        const NAMES: usize = 0x200;
        const HASH: usize = 0x1000;
        const SYMBOLS: usize = 0x10000;
        let mut bytes = vec![0; 1 << 19];
        let mut write = |at: usize, what: &[u8]| bytes[at..at + what.len()].copy_from_slice(what);
        write(0, b"\x7fELF\x02\x01");
        write(32, &64_u64.to_le_bytes());
        write(54, &segment_bytes.to_le_bytes());
        write(56, &segments.to_le_bytes());
        // A PT_LOAD and a PT_DYNAMIC segment.
        write(64, &PT_LOAD.to_le_bytes());
        write(120, &PT_DYNAMIC.to_le_bytes());
        write(136, &0x100_u64.to_le_bytes());
        write(160, &64_u64.to_le_bytes());
        for (i, (tag, at)) in [(5, NAMES), (6, SYMBOLS), (0x6fff_fef5, HASH)]
            .iter()
            .enumerate()
        {
            write(0x100 + 16 * i, &u64::to_le_bytes(*tag));
            write(0x108 + 16 * i, &at.to_le_bytes());
        }
        write(NAMES, &[b'x'; 127]);
        // A GNU hash table with one bucket. The first symbol has index 0, and there is no Bloom
        // filter.
        write(HASH, &1_u32.to_le_bytes());
        let hash = name.bytes().fold(5381, |hash: u32, byte| {
            hash.wrapping_mul(33).wrapping_add(byte.into())
        });
        for i in 0..10_000 {
            write(HASH + 20 + 4 * i, &(hash & !1).to_le_bytes());
            // A function that is defined in this file.
            write(SYMBOLS + 24 * i, &[0, 0, 0, 0, 2, 0, 1, 0]);
        }
        bytes
    }

    /// The mappings of a process that has mapped these bytes this many times.
    fn loaded(bytes: &[u8], times: usize) -> Mappings {
        let start = bytes.as_ptr().addr();
        let end = start + bytes.len();
        let line = format!("{start:x}-{end:x} r-xp 00000000 00:01 7 /crafted\n");
        Mappings::parse(&line.repeat(times))
    }

    /// Any user can run a process with such mappings, and we scan all processes.
    #[test]
    fn crafted_libraries_do_not_block_the_lookup() {
        const NAME: &str = "missing_function";
        let process = Process::current();
        let few = "ggml was not found in its first 2000 libraries";
        let many = "invalid number of segments in /crafted: 65535";
        for (segments, segment_bytes, times, count, reason) in [
            (2, 56, 5, 5, None),
            (2, 56, 100_000, 2000, Some(few)),
            (65535, 0, 100, 0, None),
            (65535, 56, 1, 0, Some(many)),
        ] {
            let bytes = crafted_library(segments, segment_bytes, NAME);
            let before = cpu_time();
            let (images, limit_error) = images(process, &loaded(&bytes, times));
            assert_eq!((images.len(), limit_error.as_deref()), (count, reason));
            for image in images {
                assert_eq!(image.function(process, NAME).unwrap(), None);
            }
            let duration = cpu_time() - before;
            assert!(
                duration < Duration::from_secs(5),
                "{segments} {times} {duration:?}"
            );
        }
    }

    #[test]
    fn files_without_symtab_or_with_broken_headers_have_no_functions() {
        let parse = |bytes: &[u8]| {
            let path =
                std::env::temp_dir().join(format!("tensortop-tables-{}", std::process::id()));
            fs::write(&path, bytes).unwrap();
            let file = File::open(&path).unwrap();
            fs::remove_file(path).unwrap();
            functions(&file, &[""])
        };
        assert!(parse(b"").is_err());
        // No section headers.
        assert_eq!(parse(&[0; 64]).unwrap(), []);
        // The section headers are past the end of the file.
        assert!(parse(&[0xff; 64]).is_err());
    }
}
