//! Reads recordings. They are untrusted input, because they can come from other people.

use std::io::{self, BufRead, BufReader, Chain, Cursor, Read};

use zstd::stream::read::Decoder;

use super::json::{Json, MAX_LIST_BYTES};
use super::{LineError, from_line};
use crate::{Observation, PageRun};

/// Maximum length of a line. The longest lines in practice list all pages of a model that are in
/// RAM, with about 20 bytes per page run. This is enough for three million runs, or 50 GiB of
/// scattered 16 KiB folios. A longer line can only be an attempt to use up memory.
const MAX_LINE_BYTES: usize = 64 << 20;
const _: () = assert!(
    MAX_LIST_BYTES / size_of::<PageRun>() > MAX_LINE_BYTES / "[0,0,1,0],".len(),
    "a line can contain more page runs than a list"
);

/// Maximum amount of uncompressed text in a recording. An engine with 25 passes per second takes
/// days to reach it. A compressed file of 1 MB can expand to 30 GB, so without a limit, a malicious
/// file could keep the program busy indefinitely.
const MAX_TEXT_BYTES: usize = 16 << 30;

/// Magic number at the start of zstd data.
const COMPRESSED: [u8; 4] = [0x28, 0xb5, 0x2f, 0xfd];

/// Why a recording could not be read to its end.
#[derive(Debug)]
pub enum ReadError {
    Io(io::Error),
    Line {
        /// Counted from 1.
        number: u64,
        error: LineError,
    },
}

impl std::fmt::Display for ReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReadError::Io(error) => error.fmt(f),
            ReadError::Line { number, error } => write!(f, "line {number}: {error}"),
        }
    }
}

impl std::error::Error for ReadError {}

/// Iterator over the observations in a recording, which can be compressed or plain text. It stops
/// after the first error. A truncated file, for example after a crash, isn't an error, but
/// [`Reader::is_truncated`] returns true.
pub struct Reader<R: Read> {
    text: Text<R>,
    /// The current line and its number.
    line: Vec<u8>,
    number: u64,
    read_bytes: usize,
    ended: bool,
    truncated: bool,
}

/// The input with its first bytes put back, which were read to check for compression.
type Input<R> = BufReader<Chain<Cursor<Vec<u8>>, R>>;

enum Text<R: Read> {
    Compressed(BufReader<Decoder<'static, Input<R>>>),
    Plain(Input<R>),
}

impl<R: Read> Reader<R> {
    pub fn new(mut input: R) -> io::Result<Reader<R>> {
        let mut first = Vec::new();
        input.by_ref().take(4).read_to_end(&mut first)?;
        let compressed = first == COMPRESSED;
        let full_input = BufReader::new(Cursor::new(first).chain(input));
        let text = if compressed {
            Text::Compressed(BufReader::new(Decoder::with_buffer(full_input)?))
        } else {
            Text::Plain(full_input)
        };
        Ok(Reader {
            text,
            line: Vec::new(),
            number: 0,
            read_bytes: 0,
            ended: false,
            truncated: false,
        })
    }

    /// Number of the current line, counted from 1.
    pub fn number(&self) -> u64 {
        self.number
    }

    /// Whether the file ended in the middle of a line or before the end of the zstd data. Only
    /// valid after everything has been read.
    pub fn is_truncated(&self) -> bool {
        self.truncated
    }

    /// Reads the next line, including the line break if there is one. Returns its length, which is
    /// 0 at the end of the file.
    fn read_line(&mut self) -> io::Result<usize> {
        // Read one byte more than allowed, to detect lines that are too long.
        let limit = u64::try_from(MAX_LINE_BYTES + 1).unwrap_or(u64::MAX);
        self.line.clear();
        match &mut self.text {
            Text::Compressed(text) => text.take(limit).read_until(b'\n', &mut self.line),
            Text::Plain(text) => text.take(limit).read_until(b'\n', &mut self.line),
        }
    }

    /// Parses the current line. `None` if its kind is unknown.
    fn observation(&self) -> Result<Option<Observation>, LineError> {
        if self.line.len() > MAX_LINE_BYTES {
            let limit = MAX_LINE_BYTES >> 20;
            return Err(LineError(format!("longer than {limit} MiB")));
        }
        if self.read_bytes > MAX_TEXT_BYTES {
            let limit = MAX_TEXT_BYTES >> 30;
            return Err(LineError(format!(
                "the recording is larger than {limit} GiB uncompressed"
            )));
        }
        let text = std::str::from_utf8(&self.line);
        let text = text.map_err(|_| LineError("invalid UTF-8".to_owned()));
        if self.number > 1 {
            return from_line(text?);
        }
        // The first line has to identify the file as a recording. Unknown kinds are only skipped in
        // later lines.
        let first_key = text.and_then(|text| Ok((text, Json::new(text).first_key()?)));
        match first_key {
            Ok((text, key)) if key == "tensortop" => from_line(text),
            _ => Err(LineError("this is not a tensortop recording".to_owned())),
        }
    }

    /// Whether the current line may be the start of a longer one that was cut off.
    fn may_be_truncated(&self) -> bool {
        let first = b"{\"tensortop\"";
        let begins_well = self.line.starts_with(first) || first.starts_with(&self.line);
        let is_complete = self.line.ends_with(b"\n") || self.line.len() > MAX_LINE_BYTES;
        !is_complete && (self.number > 1 || begins_well)
    }
}

impl<R: Read> Iterator for Reader<R> {
    type Item = Result<Observation, ReadError>;

    fn next(&mut self) -> Option<Self::Item> {
        while !self.ended {
            match self.read_line() {
                Ok(0) => {
                    self.ended = true;
                    self.truncated = self.number == 0;
                    break;
                }
                Ok(bytes) => {
                    self.number += 1;
                    self.read_bytes = self.read_bytes.saturating_add(bytes);
                }
                // The zstd data ends too early.
                Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => {
                    self.ended = true;
                    self.truncated = true;
                    break;
                }
                Err(error) => {
                    self.ended = true;
                    return Some(Err(ReadError::Io(error)));
                }
            }
            match self.observation() {
                Ok(Some(observation)) => return Some(Ok(observation)),
                Ok(None) => {}
                Err(_) if self.may_be_truncated() => {
                    self.ended = true;
                    self.truncated = true;
                }
                Err(error) => {
                    self.ended = true;
                    let number = self.number;
                    return Some(Err(ReadError::Line { number, error }));
                }
            }
        }
        None
    }
}
