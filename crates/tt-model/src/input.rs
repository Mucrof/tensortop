//! Reads numbers and strings from the header of an untrusted file.

use std::io::{self, BufReader, Read, Seek};

use crate::Error;

/// Maximum header size. Real headers are much smaller: a vocabulary of 250,000 tokens takes about
/// 10 MB. Without a limit, a malicious file could keep the parser busy for hours.
const LONGEST_HEADER_BYTES: u64 = 256 << 20;

/// Sequential reader for a file header. Every length in the file is checked against the remaining
/// file size before it is used.
pub(crate) struct Input<R> {
    from: BufReader<R>,
    position: u64,
    size_bytes: u64,
}

impl<R: Read + Seek> Input<R> {
    pub(crate) fn new(from: R, size_bytes: u64) -> Input<R> {
        Input {
            from: BufReader::with_capacity(1 << 16, from),
            position: 0,
            size_bytes,
        }
    }

    /// Current offset from the start of the file.
    pub(crate) fn position(&self) -> u64 {
        self.position
    }

    pub(crate) fn u32(&mut self) -> Result<u32, Error> {
        let mut bytes = [0; 4];
        self.fill(&mut bytes)?;
        Ok(u32::from_le_bytes(bytes))
    }

    pub(crate) fn u64(&mut self) -> Result<u64, Error> {
        let mut bytes = [0; 8];
        self.fill(&mut bytes)?;
        Ok(u64::from_le_bytes(bytes))
    }

    /// Reads the number of `things` that follow. Fails if the rest of the file is too short for
    /// them, given the minimum size of each.
    pub(crate) fn count(&mut self, things: &str, least_bytes_of_each: u64) -> Result<u64, Error> {
        let count = self.u64()?;
        let left_bytes = self.size_bytes.saturating_sub(self.position);
        if count > left_bytes / least_bytes_of_each {
            return Err(Error::new(format!(
                "it claims to contain {count} {things}, but the file is too short for that"
            )));
        }
        Ok(count)
    }

    /// Reads a string. Returns `None` and skips it if it is longer than `longest_bytes`.
    pub(crate) fn text(&mut self, longest_bytes: usize) -> Result<Option<String>, Error> {
        let length = self.u64()?;
        match usize::try_from(length) {
            Ok(short) if short <= longest_bytes => {
                let mut bytes = vec![0; short];
                self.fill(&mut bytes)?;
                Ok(Some(String::from_utf8_lossy(&bytes).into_owned()))
            }
            _ => self.skip(length).map(|()| None),
        }
    }

    pub(crate) fn fill(&mut self, bytes: &mut [u8]) -> Result<(), Error> {
        self.advance(u64::try_from(bytes.len()).unwrap_or(u64::MAX))?;
        self.from.read_exact(bytes).map_err(|why| unreadable(&why))
    }

    pub(crate) fn skip(&mut self, bytes: u64) -> Result<(), Error> {
        self.advance(bytes)?;
        // Never saturates, because `advance` enforces the maximum header size.
        let distance = i64::try_from(bytes).unwrap_or(i64::MAX);
        self.from
            .seek_relative(distance)
            .map_err(|why| unreadable(&why))
    }

    fn advance(&mut self, bytes: u64) -> Result<(), Error> {
        let next = self.position.checked_add(bytes);
        let next = next
            .filter(|next| *next <= self.size_bytes)
            .ok_or_else(|| Error::new("the header is truncated"))?;
        if next > LONGEST_HEADER_BYTES {
            return Err(Error::new("the header is too long"));
        }
        self.position = next;
        Ok(())
    }
}

pub(crate) fn unreadable(why: &io::Error) -> Error {
    match why.kind() {
        io::ErrorKind::NotFound => Error::new("no such file"),
        io::ErrorKind::PermissionDenied => Error::new("permission denied"),
        io::ErrorKind::UnexpectedEof => Error::new("the file was truncated while reading it"),
        _ => Error::new(why.to_string()),
    }
}
