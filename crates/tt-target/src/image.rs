//! The libraries and programs in the engine's memory, and the functions that they export. The names
//! are read from there and never from a file: its path can be deleted, or lie in a container.

use std::io;

use crate::memory::{Address, Mapping, Mappings, Process};

/// A library or program as it lies in memory.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Image {
    pub path: String,
    /// What has to be added to an address in the file to get the one in memory.
    bias: u64,
    names: Address,
    symbols: Address,
    hash: Address,
}

const LOAD: u32 = 1;
const DYNAMIC: u32 = 2;

/// Everything in the memory of this process that exports names.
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

fn u32_in(bytes: &[u8; 24], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

impl Image {
    fn at(process: Process, first: &Mapping) -> io::Result<Option<Image>> {
        let header: [u8; 64] = process.read(first.start)?;
        // A 64-bit little-endian ELF file.
        if !header.starts_with(b"\x7fELF\x02\x01") {
            return Ok(None);
        }
        let u16_at = |at: usize| u64::from(u16::from_le_bytes([header[at], header[at + 1]]));
        let table = u64::from_le_bytes([32, 33, 34, 35, 36, 37, 38, 39].map(|i| header[i]));
        let (mut lowest, mut dynamic) = (None, None);
        for i in 0..u16_at(56) {
            let segment = first.start.plus(table).plus(i * u16_at(54));
            let (kind, address) = (process.u32(segment)?, process.u64(segment.plus(16))?);
            match kind {
                LOAD if lowest.is_none() => lowest = Some(address & !0xfff),
                DYNAMIC => dynamic = Some((address, process.u64(segment.plus(40))?)),
                _ => {}
            }
        }
        let (Some(lowest), Some((dynamic, bytes))) = (lowest, dynamic) else {
            return Ok(None);
        };
        let bias = first.start.0.wrapping_sub(lowest);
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
        let (Some(names), Some(symbols), Some(hash)) = (names, symbols, hash) else {
            return Ok(None);
        };
        Ok(Some(Image {
            path: first.path.clone(),
            bias,
            names,
            symbols,
            hash,
        }))
    }

    /// The address of an exported function.
    pub fn function(&self, process: Process, name: &str) -> io::Result<Option<Address>> {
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
                const FUNCTION: u8 = 2;
                let symbol: [u8; 24] = process.read(self.symbols.plus(24 * u64::from(index)))?;
                let (kind, defined) = (symbol[4] & 15, symbol[6] != 0 || symbol[7] != 0);
                let its_name = self.names.plus(u64::from(u32_in(&symbol, 0)));
                let is_it = kind == FUNCTION && defined;
                if is_it && process.text(its_name).is_ok_and(|n| n == name) {
                    let value =
                        u64::from(u32_in(&symbol, 8)) | u64::from(u32_in(&symbol, 12)) << 32;
                    return Ok(Some(Address(value).plus(self.bias)));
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
}
