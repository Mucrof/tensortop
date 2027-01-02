//! Finds the files inside a llamafile, which is a program with a ZIP archive at its end.
//!
//! The archive contains the symbols of the program, and often a model. The tool that adds the model
//! always uses the ZIP64 format, which has larger numbers for sizes and offsets.

use std::fs::File;
use std::ops::Range;
use std::os::unix::fs::FileExt;

use crate::Error;
use crate::input::read_error;

/// First bytes of a llamafile. They are also valid shell code. With `--assimilate`, a llamafile
/// replaces them with an ELF header. This one has the ABI number of FreeBSD, unlike the libraries on
/// Linux.
/// COSMOPOLITAN(4.0.2): ape/specification.md, tool/build/apelink.c
const FIRST_BYTES: [[u8; 8]; 2] = [*b"MZqFpD='", *b"\x7fELF\x02\x01\x01\x09"];
/// Maximum size of the directory. It usually has about 20 KB. This is enough for 10,000 files.
pub const MAX_DIRECTORY_BYTES: u64 = 1 << 20;
/// Size of the last record without the comment, which can follow it, and the size of the longest one.
const END_BYTES: usize = 22;
const MAX_COMMENT_BYTES: usize = 0xffff;
/// If the archive uses ZIP64, this record is in front of the last one. It contains the offset of a
/// third one, which replaces the last one.
const LOCATOR_BYTES: usize = 20;
const ZIP64_END_BYTES: u64 = 56;

/// A file inside a llamafile.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Member {
    pub name: String,
    pub compression: Compression,
    /// Size of the data in the archive.
    pub stored_bytes: u64,
    /// Size without compression.
    pub size_bytes: u64,
    /// Offset of the header in front of the data.
    header_start: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Compression {
    None,
    Deflate,
    Unsupported,
}

/// Returns whether a file begins like a llamafile.
pub fn is_llamafile(file: &File) -> Result<bool, Error> {
    let mut start = [0; 8];
    // The rest stays zero if the file is shorter.
    let result = file.read_at(&mut start, 0);
    result.map_err(|error| read_error(&error))?;
    Ok(FIRST_BYTES.contains(&start))
}

/// Returns the files inside a llamafile. The list is empty if this is another file.
pub fn members(archive: &File) -> Result<Vec<Member>, Error> {
    if !is_llamafile(archive)? {
        return Ok(Vec::new());
    }
    let Some((directory, count)) = find_directory(archive)? else {
        return Ok(Vec::new());
    };
    if directory.end - directory.start > MAX_DIRECTORY_BYTES {
        return Err(Error::new("the directory of the archive is too large"));
    }
    let directory = read(archive, directory)?;
    let (mut rest, mut members) = (directory.as_slice(), Vec::new());
    for _ in 0..count {
        let (member, behind) = Member::parse(rest).ok_or_else(damaged)?;
        members.push(member);
        rest = behind;
    }
    Ok(members)
}

/// Returns the offsets of the directory, and the number of files in it. `None` if there is no
/// archive.
fn find_directory(archive: &File) -> Result<Option<(Range<u64>, u64)>, Error> {
    const MIN_BYTES: u64 = (LOCATOR_BYTES + END_BYTES) as u64;
    const MAX_BYTES: u64 = MIN_BYTES + MAX_COMMENT_BYTES as u64;
    let archive_bytes = size_of(archive)?;
    let read_last = |bytes| read(archive, archive_bytes.saturating_sub(bytes)..archive_bytes);
    let is_end = |bytes: &[u8]| bytes.starts_with(b"PK\x05\x06");
    let mut tail = read_last(MIN_BYTES)?;
    // Usually there is no comment. Only look for one if necessary, because this can load the last
    // tensors of a model into RAM.
    if !is_end(&tail[tail.len().saturating_sub(END_BYTES)..]) {
        tail = read_last(MAX_BYTES)?;
    }
    let mut ends = (0..=tail.len().saturating_sub(END_BYTES)).rev();
    let Some(at) = ends.find(|at| is_end(&tail[*at..])) else {
        return Ok(None);
    };
    let (before, end) = tail.split_at(at);
    let (mut count, mut bytes) = (number(end, 10, 2), number(end, 12, 4));
    let mut start = number(end, 16, 4);

    let locator = before.last_chunk::<LOCATOR_BYTES>();
    if let Some(locator) = locator.filter(|locator| locator.starts_with(b"PK\x06\x07")) {
        let at = number(locator, 8, 8);
        let end = read(archive, at..at.saturating_add(ZIP64_END_BYTES))?;
        if !end.starts_with(b"PK\x06\x06") {
            return Err(damaged());
        }
        (count, bytes) = (number(&end, 32, 8), number(&end, 40, 8));
        start = number(&end, 48, 8);
    }
    Ok(Some((start..start.saturating_add(bytes), count)))
}

impl Member {
    /// Parses the first entry of a directory. Also returns the rest of the directory.
    fn parse(directory: &[u8]) -> Option<(Member, &[u8])> {
        const HEADER_BYTES: usize = 46;
        let (header, rest) = directory.split_at_checked(HEADER_BYTES)?;
        if !header.starts_with(b"PK\x01\x02") {
            return None;
        }
        let length = |at| usize::try_from(number(header, at, 2)).ok();
        let (name, rest) = rest.split_at_checked(length(28)?)?;
        let (extra, rest) = rest.split_at_checked(length(30)?)?;
        let (_comment, rest) = rest.split_at_checked(length(32)?)?;
        let numbers = [24, 20, 42].map(|at| number(header, at, 4));
        let [size_bytes, stored_bytes, header_start] = with_zip64(numbers, extra)?;
        let member = Member {
            name: String::from_utf8_lossy(name).into_owned(),
            compression: match number(header, 10, 2) {
                0 => Compression::None,
                8 => Compression::Deflate,
                _ => Compression::Unsupported,
            },
            stored_bytes,
            size_bytes,
            header_start,
        };
        Some((member, rest))
    }

    /// Returns the offsets in the archive where the data is, which can be compressed.
    pub fn data(&self, archive: &File) -> Result<Range<u64>, Error> {
        const HEADER_BYTES: u64 = 30;
        let header_end = self.header_start.saturating_add(HEADER_BYTES);
        let header = read(archive, self.header_start..header_end)?;
        if !header.starts_with(b"PK\x03\x04") {
            return Err(damaged());
        }
        // The name and the extra fields can have other lengths than in the directory.
        let start = header_end + number(&header, 26, 2) + number(&header, 28, 2);
        let end = start.checked_add(self.stored_bytes);
        let end = end.filter(|end| size_of(archive).is_ok_and(|size| *end <= size));
        Ok(start..end.ok_or_else(damaged)?)
    }
}

/// Replaces the numbers that don't fit into 32 bits. An extra field contains them, in this order:
/// the size without compression, the size in the archive, and the offset.
fn with_zip64(mut numbers: [u64; 3], mut extra: &[u8]) -> Option<[u64; 3]> {
    const TOO_LARGE: u64 = 0xffff_ffff;
    const ZIP64: u64 = 1;
    if !numbers.contains(&TOO_LARGE) {
        return Some(numbers);
    }
    loop {
        let (header, rest) = extra.split_at_checked(4)?;
        let length = usize::try_from(number(header, 2, 2)).ok()?;
        let (content, rest) = rest.split_at_checked(length)?;
        if number(header, 0, 2) == ZIP64 {
            let mut large = content.as_chunks::<8>().0.iter();
            for number in numbers.iter_mut().filter(|number| **number == TOO_LARGE) {
                *number = u64::from_le_bytes(*large.next()?);
            }
            return Some(numbers);
        }
        extra = rest;
    }
}

fn damaged() -> Error {
    Error::new("the directory of the archive is damaged")
}

fn size_of(archive: &File) -> Result<u64, Error> {
    let metadata = archive.metadata().map_err(|error| read_error(&error))?;
    Ok(metadata.len())
}

/// Reads a part of the archive. The caller limits its size.
fn read(archive: &File, part: Range<u64>) -> Result<Vec<u8>, Error> {
    // Check this first, so that an invalid size doesn't allocate any memory.
    if part.end > size_of(archive)? {
        return Err(damaged());
    }
    let size_bytes = usize::try_from(part.end.saturating_sub(part.start)).map_err(|_| damaged())?;
    let mut bytes = vec![0; size_bytes];
    let result = archive.read_exact_at(&mut bytes, part.start);
    result.map_err(|error| read_error(&error))?;
    Ok(bytes)
}

/// Reads a little-endian integer of `count` bytes. Returns 0 if it's out of bounds.
fn number(bytes: &[u8], at: usize, count: usize) -> u64 {
    let bytes = bytes.get(at..at + count).unwrap_or_default();
    let push = |number: u64, byte: &u8| number << 8 | u64::from(*byte);
    bytes.iter().rev().fold(0, push)
}

#[cfg(test)]
mod tests {
    use std::fs;

    use tt_fixtures::{ArchivedFile, archive};

    use super::*;

    /// Returns a deleted file with this content.
    fn file_with(name: &str, content: &[u8]) -> File {
        let name = format!("tensortop-zip-{name}-{}", std::process::id());
        let path = std::env::temp_dir().join(name);
        let mut options = File::options();
        let options = options.read(true).write(true).create_new(true);
        let file = options.open(&path).unwrap();
        fs::remove_file(path).unwrap();
        file.write_all_at(content, 0).unwrap();
        file
    }

    /// A program with three files: one is compressed, one is empty, and one isn't compressed.
    fn example(is_zip64: bool) -> (Vec<u8>, Vec<usize>) {
        let compressed = ArchivedFile {
            method: 8,
            size_bytes: 1234,
            ..ArchivedFile::stored("directory/compressed", b"smaller")
        };
        let files = [
            compressed,
            ArchivedFile::stored("empty", b""),
            ArchivedFile::stored("model.gguf", b"not a model"),
        ];
        archive(&FIRST_BYTES[0], &files, is_zip64)
    }

    #[test]
    fn files_inside_a_llamafile_are_found() {
        for is_zip64 in [false, true] {
            let (bytes, starts) = example(is_zip64);
            let archive = file_with("found", &bytes);
            let members = members(&archive).unwrap();
            let found = members.iter().map(|member| {
                let data = member.data(&archive).unwrap();
                let name = member.name.as_str();
                (name, member.compression, member.size_bytes, data)
            });
            let at = |index: usize, bytes: u64| {
                let start = u64::try_from(starts[index]).unwrap();
                start..start + bytes
            };
            let expected = [
                ("directory/compressed", Compression::Deflate, 1234, at(0, 7)),
                ("empty", Compression::None, 0, at(1, 0)),
                ("model.gguf", Compression::None, 11, at(2, 11)),
            ];
            assert!(found.eq(expected), "{members:?}");
        }
    }

    /// Any other program can have an archive at its end as well, for example an installer.
    #[test]
    fn archive_in_another_file_is_ignored() {
        let (mut bytes, _) = example(false);
        for first_bytes in FIRST_BYTES {
            bytes[..8].copy_from_slice(&first_bytes);
            assert_eq!(members(&file_with("first", &bytes)).unwrap().len(), 3);
        }
        for other in [*b"\x7fELF\x02\x01\x01\0", *b"#!/bin/s", [0; 8]] {
            bytes[..8].copy_from_slice(&other);
            assert_eq!(members(&file_with("other", &bytes)).unwrap(), []);
        }
    }

    /// Other tools can add one.
    #[test]
    fn archive_with_a_comment_is_read() {
        for (is_zip64, length) in [(false, u16::MAX), (true, u16::MAX), (true, 1)] {
            let (mut bytes, _) = example(is_zip64);
            bytes.truncate(bytes.len() - 2);
            bytes.extend(length.to_le_bytes());
            bytes.extend("x".repeat(length.into()).as_bytes());
            let members = members(&file_with("comment", &bytes)).unwrap();
            assert_eq!(members.len(), 3);
        }
    }

    /// The last record is at the end, so a shorter file has no archive.
    #[test]
    fn truncated_archive_is_not_found() {
        for is_zip64 in [false, true] {
            let (bytes, _) = example(is_zip64);
            let archive = file_with("truncated", &bytes);
            let lengths = (0..100).chain(bytes.len() - 400..bytes.len());
            for length in lengths.rev() {
                archive.set_len(u64::try_from(length).unwrap()).unwrap();
                assert_eq!(members(&archive).unwrap(), [], "{length}");
            }
        }
    }

    /// Whatever is in the directory, the data of a file has to be inside of the archive.
    #[test]
    fn damaged_archives_do_not_lead_outside_of_the_file() {
        for is_zip64 in [false, true] {
            let (bytes, starts) = example(is_zip64);
            let archive = file_with("damaged", &bytes);
            let archive_bytes = u64::try_from(bytes.len()).unwrap();
            let mut rejected = 0;
            for (at, byte) in (0..).zip(&bytes).skip(starts[2] + 11) {
                for value in [0, 1, 0x7f, 0xff] {
                    archive.write_all_at(&[value], at).unwrap();
                    match members(&archive) {
                        Ok(members) => {
                            for data in members.iter().filter_map(|m| m.data(&archive).ok()) {
                                assert!(data.start <= data.end && data.end <= archive_bytes);
                            }
                        }
                        Err(_) => rejected += 1,
                    }
                }
                archive.write_all_at(&[*byte], at).unwrap();
            }
            assert!(rejected > 50, "{rejected}");
        }
    }

    /// The directory is in a part of the file that was never written and takes no space.
    #[test]
    fn very_large_directory_is_rejected_without_reading_it() {
        let end = |bytes: u32| {
            let count = u16::MAX.to_le_bytes();
            let record = [&b"PK\x05\x06\0\0\0\0"[..], &count, &count];
            [&record.concat()[..], &bytes.to_le_bytes(), &[0; 6]].concat()
        };
        let archive = file_with("large", &FIRST_BYTES[0]);
        let end_start = MAX_DIRECTORY_BYTES + 1;
        for (bytes, expected) in [
            (end_start, "the directory of the archive is too large"),
            // It is read, but contains no entries.
            (end_start - 1, "the directory of the archive is damaged"),
        ] {
            let end = end(u32::try_from(bytes).unwrap());
            archive.write_all_at(&end, end_start).unwrap();
            let error = members(&archive).unwrap_err().to_string();
            assert_eq!(error, expected);
        }
    }
}
