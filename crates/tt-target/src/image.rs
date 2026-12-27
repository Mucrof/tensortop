//! Looks up functions by name in the program and the libraries that a process has loaded.
//!
//! Exported symbols are read from the memory of the process, because the file may have been deleted
//! or be inside a container. A statically linked engine doesn't export its functions. Their names
//! are only in `.symtab`, which isn't loaded into memory, so that table is read from the program's
//! file.

use std::{fs, fs::File, io, os::unix::fs::FileExt};

use crate::{
    memory::{Address, Mapping, Mappings, Process},
    system::open_file,
};

/// A loaded program or library.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Image {
    pub path: String,
    /// Load bias: add it to an address in the file to get the address in memory.
    bias: u64,
    /// `None` if there is no dynamic symbol table, as in a static executable.
    exported: Option<Exported>,
    /// Functions from `.symtab`. Empty until [`look_into_program`] is called.
    others: Vec<(String, Address)>,
}

/// Addresses of the dynamic string table, the dynamic symbol table and the GNU hash table.
#[derive(Clone, PartialEq, Eq, Debug)]
struct Exported {
    names: Address,
    symbols: Address,
    hash: Address,
}

const LOAD: u64 = 1;
const DYNAMIC: u64 = 2;

/// Limits for values that come from the process. Any user can run a process with crafted libraries,
/// and that must not hold up a scan of all processes. Real processes have a few hundred libraries
/// at most, and a library has about ten segments, fewer than a hundred dynamic entries, and hash
/// chains of up to twenty names.
const MOST_IMAGES: usize = 2000;
const MOST_SEGMENTS: u64 = 64;
const MOST_ENTRIES: u64 = 512;
const LONGEST_CHAIN: usize = 256;
/// Maximum number of symbols with a matching hash to check. There can be more than one, for example
/// if a library has several versions of a function.
const MOST_EQUAL: usize = 8;

/// Returns the program and the libraries that a process has loaded. The second value says why
/// something that may be a library was skipped, as a sentence about the process.
pub fn images(process: Process, maps: &Mappings) -> (Vec<Image>, Option<String>) {
    let (mut found, mut left_out) = (Vec::new(), None);
    let mut looked_at = 0;
    for (i, first) in maps.iter().enumerate() {
        if first.file.is_none() || first.offset_bytes != 0 {
            continue;
        }
        // The following mappings that belong to the same loaded library.
        let same = |m: &&Mapping| m.file.is_none() || (m.file == first.file && m.offset_bytes != 0);
        let mut rest = maps
            .from(i + 1)
            .iter()
            .take_while(same)
            .filter(|m| m.file.is_some());
        if !first.executable && !rest.any(|m| m.executable) {
            continue;
        }
        if looked_at == MOST_IMAGES {
            left_out = Some(format!(
                "ggml was not found in its first {MOST_IMAGES} libraries"
            ));
            break;
        }
        looked_at += 1;
        match Image::at(process, first) {
            Ok(Some(image)) => found.push(image),
            Err(why) if why.kind() == io::ErrorKind::InvalidData => {
                left_out = Some(why.to_string());
            }
            // Not an ELF file, or not readable, so it isn't a library in use.
            _ => {}
        }
    }
    (found, left_out)
}

/// Adds the functions in the program's `.symtab` whose names start with `beginning`.
pub fn look_into_program(
    process: Process,
    images: &mut [Image],
    beginning: &str,
) -> io::Result<()> {
    let link = process.file("exe");
    // If the file was deleted, this link and `maps` both have " (deleted)" at the end of the path,
    // so they still match.
    let path = fs::read_link(&link)?;
    // The program can be mapped twice, but its file only needs to be read once.
    let is_it = |image: &&mut Image| path.as_os_str() == image.path.as_str();
    if let Some(program) = images.iter_mut().find(is_it) {
        let bias = program.bias;
        let found = functions(&open_file(&link)?, beginning)?;
        let in_memory = |(name, address)| (name, Address(address).plus(bias));
        program.others = found.into_iter().map(in_memory).collect();
    }
    Ok(())
}

impl Image {
    fn at(process: Process, first: &Mapping) -> io::Result<Option<Image>> {
        let header: [u8; 64] = process.read(first.start)?;
        // Only 64-bit little-endian ELF files. Their program headers always have 56 bytes.
        // KERNEL(7.0, 7.4): fs/binfmt_elf.c load_elf_phdrs
        if !header.starts_with(b"\x7fELF\x02\x01") || number(&header, 54, 2) != 56 {
            return Ok(None);
        }
        let count = number(&header, 56, 2);
        if count > MOST_SEGMENTS {
            let library = &first.path;
            let why = format!("invalid number of segments in {library}: {count}");
            return Err(io::Error::new(io::ErrorKind::InvalidData, why));
        }
        let table = first.start.plus(number(&header, 32, 8));
        let bytes = usize::try_from(56 * count).unwrap_or(0);
        let mut segments = vec![0; bytes];
        process.read_pieces(&[(table, bytes)], &mut segments)?;
        let segments = segments.as_chunks::<56>().0;
        let of_kind = |kind| segments.iter().find(move |s| number(*s, 0, 4) == kind);
        let Some(lowest) = of_kind(LOAD) else {
            return Ok(None);
        };
        let bias = first.start.0.wrapping_sub(number(lowest, 16, 8) & !0xfff);
        let entries = of_kind(DYNAMIC).map_or(Ok(Vec::new()), |dynamic| {
            let bytes = number(dynamic, 40, 8).min(16 * MOST_ENTRIES);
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
        const GNU_HASH: u64 = 0x6fff_fef5;
        let exported = match (entry(NAMES), entry(SYMBOLS), entry(GNU_HASH)) {
            (Some(names), Some(symbols), Some(hash)) => Some(Exported {
                names,
                symbols,
                hash,
            }),
            _ => None,
        };
        Ok(Some(Image {
            path: first.path.clone(),
            bias,
            exported,
            others: Vec::new(),
        }))
    }

    /// Returns the address of a function in memory.
    pub fn function(&self, process: Process, name: &str) -> io::Result<Option<Address>> {
        if let Some(exported) = &self.exported
            && let Some(found) = exported.function(process, name)?
        {
            return Ok(Some(found.plus(self.bias)));
        }
        let mut found = self.others.iter().filter(|(other, _)| other == name);
        // `.symtab` can contain several functions with the same name, which is ambiguous.
        let first = found.next().map(|(_, address)| *address);
        Ok(first.filter(|_| found.next().is_none()))
    }
}

/// Returns the functions in `.symtab` whose names start with `beginning`, with their addresses in
/// the file. The list is empty if the file was stripped.
fn functions(file: &File, beginning: &str) -> io::Result<Vec<(String, u64)>> {
    // An engine's symbol tables have a few MB, its names are shorter than 256 bytes, and a few
    // thousand of them match. Much larger values can only come from a broken or crafted file.
    const MOST_BYTES: u64 = 1 << 26;
    const LONGEST_NAME: usize = 256;
    const MOST_FUNCTIONS: usize = 1 << 16;
    let read = |at: u64, bytes: u64| {
        if bytes > MOST_BYTES {
            return Err(io::ErrorKind::InvalidData.into());
        }
        let mut read = vec![0; usize::try_from(bytes).unwrap_or(0)];
        file.read_exact_at(&mut read, at)?;
        io::Result::Ok(read)
    };
    let header = read(0, 64)?;
    let sections = read(number(&header, 40, 8), 64 * number(&header, 60, 2))?;
    let sections = sections.as_chunks::<64>().0;
    let place = |section: &[u8; 64]| (number(section, 24, 8), number(section, 32, 8));
    const ALL_SYMBOLS: u64 = 2;
    let table = sections.iter().find(|s| number(*s, 4, 4) == ALL_SYMBOLS);
    let names = table.and_then(|t| sections.get(usize::try_from(number(t, 40, 4)).ok()?));
    let (Some(table), Some(names)) = (table, names) else {
        return Ok(Vec::new());
    };
    let (at, bytes) = place(names);
    let names = read(at, bytes)?;
    let (at, bytes) = place(table);
    let symbols = read(at, bytes)?;
    let function = |symbol: &[u8; 24]| {
        let start = usize::try_from(number(symbol, 0, 4)).ok()?;
        let name = names.get(start..)?;
        if !is_function(symbol) || !name.starts_with(beginning.as_bytes()) {
            return None;
        }
        let name = &name[..name.len().min(LONGEST_NAME)];
        let name = str::from_utf8(name.split(|byte| *byte == 0).next()?).ok()?;
        Some((name.to_owned(), number(symbol, 8, 8)))
    };
    Ok(symbols
        .as_chunks::<24>()
        .0
        .iter()
        .filter_map(function)
        .take(MOST_FUNCTIONS)
        .collect())
}

/// Whether an entry of a symbol table is a function that is defined in this file.
fn is_function(symbol: &[u8]) -> bool {
    const FUNCTION: u64 = 2;
    number(symbol, 4, 1) & 15 == FUNCTION && number(symbol, 6, 2) != 0
}

/// Reads a little-endian integer of `count` bytes. Returns 0 if it's out of bounds.
fn number(bytes: &[u8], at: usize, count: usize) -> u64 {
    let bytes = bytes.get(at..at + count).unwrap_or_default();
    let push = |number: u64, byte: &u8| number << 8 | u64::from(*byte);
    bytes.iter().rev().fold(0, push)
}

impl Exported {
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
        let Some(place) = start.checked_sub(first) else {
            return Ok(None);
        };
        let chain = process.read_up_to(chains.plus(4 * place), 4 * LONGEST_CHAIN)?;
        let chain = chain.as_chunks::<4>().0.iter().map(|h| number(h, 0, 4));
        let mut equal = 0;
        for (index, hash) in (start..).zip(chain) {
            // The lowest bit marks the end of the chain and isn't part of the hash.
            if hash | 1 == wanted | 1 {
                let symbol: [u8; 24] = process.read(self.symbols.plus(24 * index))?;
                let its_name = self.names.plus(number(&symbol, 0, 4));
                if is_function(&symbol) && process.text(its_name).is_ok_and(|n| n == name) {
                    return Ok(Some(Address(number(&symbol, 8, 8))));
                }
                equal += 1;
            }
            if hash & 1 == 1 || equal == MOST_EQUAL {
                break;
            }
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;

    #[test]
    fn exported_functions_are_found_in_memory() {
        let process = Process::own();
        let (images, left_out) = images(process, &process.mappings().unwrap());
        assert_eq!(left_out, None);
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
        let process = Process::own();
        let (mut images, _) = images(process, &process.mappings().unwrap());
        let known = is_function as *const () as u64;
        let name_of_it = |image: &Image| {
            let found = image.others.iter().filter(|(_, at)| at.0 == known);
            found.map(|(name, _)| name.clone()).next()
        };
        assert_eq!(images.iter().find_map(name_of_it), None);
        // Mangled Rust names start with an underscore.
        look_into_program(process, &mut images, "_").unwrap();
        let (program, name) = images
            .iter()
            .find_map(|image| Some((image, name_of_it(image)?)))
            .unwrap();
        assert!(name.contains("is_function"), "{name}");
        let found = program.function(process, &name).unwrap();
        assert_eq!(found, Some(Address(known)));

        // The same name twice is ambiguous.
        let mut program = program.clone();
        program.others.push((name.clone(), Address(1)));
        assert_eq!(program.function(process, &name).unwrap(), None);
    }

    /// A crafted library with these values in its ELF header. All symbols that it exports have the
    /// same hash as `name`, and the end of the hash chain is never marked.
    fn crafted_library(segments: u16, segment_bytes: u16, name: &str) -> Vec<u8> {
        const NAMES: usize = 0x200;
        const HASH: usize = 0x1000;
        const SYMBOLS: usize = 0x10000;
        let mut bytes = vec![0; 1 << 19];
        let mut put = |at: usize, what: &[u8]| bytes[at..at + what.len()].copy_from_slice(what);
        put(0, b"\x7fELF\x02\x01");
        put(32, &64_u64.to_le_bytes());
        put(54, &segment_bytes.to_le_bytes());
        put(56, &segments.to_le_bytes());
        // A PT_LOAD and a PT_DYNAMIC segment.
        put(64, &LOAD.to_le_bytes());
        put(120, &DYNAMIC.to_le_bytes());
        put(136, &0x100_u64.to_le_bytes());
        put(160, &64_u64.to_le_bytes());
        for (i, (tag, at)) in [(5, NAMES), (6, SYMBOLS), (0x6fff_fef5, HASH)]
            .iter()
            .enumerate()
        {
            put(0x100 + 16 * i, &u64::to_le_bytes(*tag));
            put(0x108 + 16 * i, &at.to_le_bytes());
        }
        put(NAMES, &[b'x'; 127]);
        // A GNU hash table with one bucket. The first symbol has index 0, and there is no Bloom
        // filter.
        put(HASH, &1_u32.to_le_bytes());
        let hash = name.bytes().fold(5381, |hash: u32, byte| {
            hash.wrapping_mul(33).wrapping_add(byte.into())
        });
        for i in 0..10_000 {
            put(HASH + 20 + 4 * i, &(hash & !1).to_le_bytes());
            // A function that is defined in this file.
            put(SYMBOLS + 24 * i, &[0, 0, 0, 0, 2, 0, 1, 0]);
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
        let process = Process::own();
        let few = "ggml was not found in its first 2000 libraries";
        let many = "invalid number of segments in /crafted: 65535";
        for (segments, segment_bytes, times, count, why) in [
            (2, 56, 5, 5, None),
            (2, 56, 100_000, 2000, Some(few)),
            (65535, 0, 100, 0, None),
            (65535, 56, 1, 0, Some(many)),
        ] {
            let bytes = crafted_library(segments, segment_bytes, NAME);
            let begun = Instant::now();
            let (images, left_out) = images(process, &loaded(&bytes, times));
            assert_eq!((images.len(), left_out.as_deref()), (count, why));
            for image in images {
                assert_eq!(image.function(process, NAME).unwrap(), None);
            }
            let took = begun.elapsed();
            assert!(took < Duration::from_secs(5), "{segments} {times} {took:?}");
        }
    }

    #[test]
    fn files_without_symtab_or_with_broken_headers_have_no_functions() {
        let of = |bytes: &[u8]| {
            let path =
                std::env::temp_dir().join(format!("tensortop-tables-{}", std::process::id()));
            fs::write(&path, bytes).unwrap();
            let file = File::open(&path).unwrap();
            fs::remove_file(path).unwrap();
            functions(&file, "")
        };
        assert!(of(b"").is_err());
        // No section headers.
        assert_eq!(of(&[0; 64]).unwrap(), []);
        // The section headers are past the end of the file.
        assert!(of(&[0xff; 64]).is_err());
    }
}
