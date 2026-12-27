//! The libraries and programs in the engine's memory, and their functions by name. The names that
//! they export lie in the memory too and are read from there: the path of a file can be deleted, or
//! lie in a container.
//!
//! A program that holds the whole engine exports none of its functions. Their names stand in a table
//! that is not loaded, so this one is read from the program's file.

use std::{fs, fs::File, io, os::unix::fs::FileExt};

use crate::{
    memory::{Address, Mapping, Mappings, Process},
    system::open_file,
};

/// A library or program as it lies in memory.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Image {
    pub path: String,
    /// What has to be added to an address in the file to get the one in memory.
    bias: u64,
    /// None when it exports nothing, as a program that needs no library.
    exported: Option<Exported>,
    /// Functions that are not exported. Empty until they are read.
    others: Vec<(String, Address)>,
}

/// Where the tables with the exported names lie.
#[derive(Clone, PartialEq, Eq, Debug)]
struct Exported {
    names: Address,
    symbols: Address,
    hash: Address,
}

const LOAD: u32 = 1;
const DYNAMIC: u32 = 2;

/// The libraries in the memory of this process, and its program.
pub fn images(process: Process, maps: &Mappings) -> Vec<Image> {
    let mut found = Vec::new();
    for (i, first) in maps.iter().enumerate() {
        if first.file.is_none() || first.offset_bytes != 0 {
            continue;
        }
        // The mappings behind it that belong to the same loading of the file.
        let same = |m: &&Mapping| m.file.is_none() || (m.file == first.file && m.offset_bytes != 0);
        let mut rest = maps
            .from(i + 1)
            .iter()
            .take_while(same)
            .filter(|m| m.file.is_some());
        if !first.executable && !rest.any(|m| m.executable) {
            continue;
        }
        // One that cannot be read is no library that somebody uses.
        if let Ok(Some(image)) = Image::at(process, first) {
            found.push(image);
        }
    }
    found
}

impl Image {
    fn at(process: Process, first: &Mapping) -> io::Result<Option<Image>> {
        let header: [u8; 64] = process.read(first.start)?;
        // A 64-bit little-endian ELF file.
        if !header.starts_with(b"\x7fELF\x02\x01") {
            return Ok(None);
        }
        let table = number(&header, 32, 8);
        let (mut lowest, mut dynamic) = (None, None);
        for i in 0..number(&header, 56, 2) {
            let segment = first.start.plus(table).plus(i * number(&header, 54, 2));
            let (kind, address) = (process.u32(segment)?, process.u64(segment.plus(16))?);
            match kind {
                LOAD if lowest.is_none() => lowest = Some(address & !0xfff),
                DYNAMIC => dynamic = Some((address, process.u64(segment.plus(40))?)),
                _ => {}
            }
        }
        let Some(lowest) = lowest else {
            return Ok(None);
        };
        let bias = first.start.0.wrapping_sub(lowest);
        let (dynamic, bytes) = dynamic.unwrap_or_default();
        let entry = |tag: u64| -> io::Result<Option<Address>> {
            // No real table is longer. A broken one must not keep us here.
            for i in 0..(bytes / 16).min(512) {
                let at = Address(bias).plus(dynamic).plus(16 * i);
                match process.u64(at)? {
                    0 => break,
                    found if found == tag => {
                        let value = process.address(at.plus(8))?;
                        // glibc has replaced the addresses in this table by those in memory. Another
                        // loader may not have.
                        let raw = value < first.start;
                        return Ok(Some(if raw { value.plus(bias) } else { value }));
                    }
                    _ => {}
                }
            }
            Ok(None)
        };
        const NAMES: u64 = 5;
        const SYMBOLS: u64 = 6;
        const GNU_HASH: u64 = 0x6fff_fef5;
        let (names, symbols, hash) = (entry(NAMES)?, entry(SYMBOLS)?, entry(GNU_HASH)?);
        let exported = match (names, symbols, hash) {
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

    /// The address of a function.
    pub fn function(&self, process: Process, name: &str) -> io::Result<Option<Address>> {
        if let Some(exported) = &self.exported
            && let Some(found) = exported.function(process, name)?
        {
            return Ok(Some(found.plus(self.bias)));
        }
        let mut found = self.others.iter().filter(|(other, _)| other == name);
        // Two functions of one name can stand in this table. Nobody knows then which is meant.
        let first = found.next().map(|(_, address)| *address);
        Ok(first.filter(|_| found.next().is_none()))
    }

    /// Makes the functions known whose names begin like this and that are not exported. Does
    /// nothing when this is not the program of the process.
    pub fn look_into_program(&mut self, process: Process, beginning: &str) -> io::Result<()> {
        let program = process.file("exe");
        // The path of a program that was replaced says so in the same words here and there.
        if fs::read_link(&program)?.as_os_str() == self.path.as_str() {
            let bias = self.bias;
            let found = functions(&open_file(&program)?, |name| name.starts_with(beginning))?;
            let in_memory = |(name, address)| (name, Address(address).plus(bias));
            self.others = found.into_iter().map(in_memory).collect();
        }
        Ok(())
    }
}

/// The functions in the full symbol table of a program or a library, with their addresses in the file.
/// It has none when it was stripped.
fn functions(file: &File, wanted: impl Fn(&str) -> bool) -> io::Result<Vec<(String, u64)>> {
    // The names of a whole engine take a few MB, and each has fewer bytes than this. What is much
    // larger is something else, and must not keep us here.
    const MOST_BYTES: u64 = 1 << 26;
    const LONGEST_NAME: usize = 256;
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
        let name = &name[..name.len().min(LONGEST_NAME)];
        let name = str::from_utf8(name.split(|byte| *byte == 0).next()?).ok()?;
        (is_function(symbol) && wanted(name)).then(|| (name.to_owned(), number(symbol, 8, 8)))
    };
    Ok(symbols
        .as_chunks::<24>()
        .0
        .iter()
        .filter_map(function)
        .collect())
}

/// Whether an entry of a symbol table is a function that this file holds.
fn is_function(symbol: &[u8]) -> bool {
    const FUNCTION: u64 = 2;
    number(symbol, 4, 1) & 15 == FUNCTION && number(symbol, 6, 2) != 0
}

/// The number of so many bytes that begins there. Zero when it does not lie in them.
fn number(bytes: &[u8], at: usize, count: usize) -> u64 {
    let bytes = bytes.get(at..at + count).unwrap_or_default();
    let push = |number: u64, byte: &u8| number << 8 | u64::from(*byte);
    bytes.iter().rev().fold(0, push)
}

impl Exported {
    fn function(&self, process: Process, name: &str) -> io::Result<Option<Address>> {
        let hashed = |hash: u32, byte: u8| hash.wrapping_mul(33).wrapping_add(u32::from(byte));
        let wanted = name.bytes().fold(5381, hashed);
        let buckets = process.u32(self.hash)?;
        let first = process.u32(self.hash.plus(4))?;
        let words = process.u32(self.hash.plus(8))?;
        if buckets == 0 {
            return Ok(None);
        }
        let bucket = self.hash.plus(16 + 8 * u64::from(words));
        let chain = bucket.plus(4 * u64::from(buckets));
        let start = process.u32(bucket.plus(4 * u64::from(wanted % buckets)))?;
        // A chain has a few entries. The bound is for a table that is broken.
        for index in (start..).take(10_000) {
            if index < first {
                break;
            }
            let hash = process.u32(chain.plus(4 * u64::from(index - first)))?;
            if hash | 1 == wanted | 1 {
                let symbol: [u8; 24] = process.read(self.symbols.plus(24 * u64::from(index)))?;
                let its_name = self.names.plus(number(&symbol, 0, 4));
                if is_function(&symbol) && process.text(its_name).is_ok_and(|n| n == name) {
                    return Ok(Some(Address(number(&symbol, 8, 8))));
                }
            }
            if hash & 1 == 1 {
                break;
            }
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_functions_of_this_process_are_found() {
        let process = Process::own();
        let images = images(process, &process.mappings().unwrap());
        let found = |name: &str| {
            images
                .iter()
                .find_map(|image| image.function(process, name).ok().flatten())
        };
        let getpid = libc::getpid as *const () as u64;
        assert_eq!(found("getpid"), Some(Address(getpid)));
        assert_eq!(found("a_function_that_nobody_has"), None);
    }

    #[test]
    fn a_function_that_is_not_exported_is_found_in_the_file() {
        let process = Process::own();
        let mut images = images(process, &process.mappings().unwrap());
        let known = is_function as *const () as u64;
        let name_of_it = |image: &Image| {
            let found = image.others.iter().filter(|(_, at)| at.0 == known);
            found.map(|(name, _)| name.clone()).next()
        };
        assert_eq!(images.iter().find_map(name_of_it), None);
        for image in &mut images {
            // The names of Rust begin like this.
            image.look_into_program(process, "_").unwrap();
        }
        let (program, name) = images
            .iter()
            .find_map(|image| Some((image, name_of_it(image)?)))
            .unwrap();
        assert!(name.contains("is_function"), "{name}");
        let found = program.function(process, &name).unwrap();
        assert_eq!(found, Some(Address(known)));

        // Twice the same name, and nobody can say which is meant.
        let mut program = program.clone();
        program.others.push((name.clone(), Address(1)));
        assert_eq!(program.function(process, &name).unwrap(), None);
    }

    #[test]
    fn a_file_without_names_or_with_broken_tables_gives_none() {
        let of = |bytes: &[u8]| {
            let path =
                std::env::temp_dir().join(format!("tensortop-tables-{}", std::process::id()));
            fs::write(&path, bytes).unwrap();
            let file = File::open(&path).unwrap();
            fs::remove_file(path).unwrap();
            functions(&file, |_| true)
        };
        assert!(of(b"").is_err());
        // Without a table of its parts.
        assert_eq!(of(&[0; 64]).unwrap(), []);
        // With one that is said to begin behind the end of the file.
        assert!(of(&[0xff; 64]).is_err());
    }
}
