//! Reads a recording, which somebody else may have written.

use std::io::{self, BufRead, BufReader, Chain, Cursor, Read};

use zstd::stream::read::Decoder;

use super::json::Json;
use super::{LineError, from_line};
use crate::Observation;

/// The longest line that is read. The longest that a session needs lists the pages of a model that
/// are in RAM, with about 20 bytes for a run of pages. Three million runs have room here, which are
/// 50 GiB when the kernel keeps four pages together. A file can claim more only to use up memory.
const LONGEST_LINE_BYTES: usize = 64 << 20;

/// So much text is unpacked from one recording. An engine with 25 passes a second fills it in some
/// days. A compressed file of a megabyte can unpack to 30 gigabytes, so without a limit a file from
/// somebody else could keep this program busy for as long as it likes.
const MOST_TEXT_BYTES: usize = 16 << 30;

/// The first bytes of everything that zstd compresses.
const COMPRESSED: [u8; 4] = [0x28, 0xb5, 0x2f, 0xfd];

/// Why reading a recording ended early.
#[derive(Debug)]
pub enum ReadError {
    Io(io::Error),
    Line {
        /// Counted from 1.
        number: u64,
        why: LineError,
    },
}

impl std::fmt::Display for ReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReadError::Io(error) => error.fmt(f),
            ReadError::Line { number, why } => write!(f, "line {number}: {why}"),
        }
    }
}

impl std::error::Error for ReadError {}

/// Reads a recording, compressed or not. It hands out one observation after another and stops after
/// the first error. A file that was cut off, as after a crash, ends without an error, and
/// [`Reader::cut_off`] says so.
pub struct Reader<R: Read> {
    text: Text<R>,
    /// The line that was read last, and its number.
    line: Vec<u8>,
    number: u64,
    read_bytes: usize,
    ended: bool,
    cut_off: bool,
}

/// The first bytes were read already, to see what follows. They are read once more.
type Whole<R> = BufReader<Chain<Cursor<Vec<u8>>, R>>;

enum Text<R: Read> {
    Compressed(BufReader<Decoder<'static, Whole<R>>>),
    Plain(Whole<R>),
}

impl<R: Read> Reader<R> {
    pub fn new(mut input: R) -> io::Result<Reader<R>> {
        let mut first = Vec::new();
        input.by_ref().take(4).read_to_end(&mut first)?;
        let compressed = first == COMPRESSED;
        let whole = BufReader::new(Cursor::new(first).chain(input));
        let text = if compressed {
            Text::Compressed(BufReader::new(Decoder::with_buffer(whole)?))
        } else {
            Text::Plain(whole)
        };
        Ok(Reader {
            text,
            line: Vec::new(),
            number: 0,
            read_bytes: 0,
            ended: false,
            cut_off: false,
        })
    }

    /// The number of the line that was read last, counted from 1.
    pub fn number(&self) -> u64 {
        self.number
    }

    /// Whether the file ended in the middle of a line, or before zstd had closed it. Known once
    /// everything was read.
    pub fn cut_off(&self) -> bool {
        self.cut_off
    }

    /// Reads the next line, with the line break when there is one. The number of its bytes, 0 at the
    /// end of the file.
    fn read_line(&mut self) -> io::Result<usize> {
        // One byte more shows that a line is too long.
        let limit = u64::try_from(LONGEST_LINE_BYTES + 1).unwrap_or(u64::MAX);
        self.line.clear();
        match &mut self.text {
            Text::Compressed(text) => text.take(limit).read_until(b'\n', &mut self.line),
            Text::Plain(text) => text.take(limit).read_until(b'\n', &mut self.line),
        }
    }

    /// What the line says that was read last.
    fn observation(&self) -> Result<Option<Observation>, LineError> {
        if self.line.len() > LONGEST_LINE_BYTES {
            let limit = LONGEST_LINE_BYTES >> 20;
            return Err(LineError(format!("it is longer than {limit} MiB")));
        }
        if self.read_bytes > MOST_TEXT_BYTES {
            let limit = MOST_TEXT_BYTES >> 30;
            return Err(LineError(format!(
                "the recording has more than {limit} GiB of text"
            )));
        }
        let text = std::str::from_utf8(&self.line);
        let text = text.map_err(|_| LineError("it is no text".to_owned()));
        if self.number > 1 {
            return from_line(text?);
        }
        // A file of another kind is told from a recording by its first line. All later lines of an
        // unknown kind are passed over.
        let first_key = text.and_then(|text| Ok((text, Json::new(text).first_key()?)));
        match first_key {
            Ok((text, key)) if key == "tensortop" => from_line(text),
            _ => Err(LineError("no recording begins like this".to_owned())),
        }
    }

    /// Whether the last line can be the beginning of one that was longer.
    fn is_cut_off(&self) -> bool {
        let first = b"{\"tensortop\"";
        let begins_well = self.line.starts_with(first) || first.starts_with(&self.line);
        let whole = self.line.ends_with(b"\n") || self.line.len() > LONGEST_LINE_BYTES;
        !whole && (self.number > 1 || begins_well)
    }
}

impl<R: Read> Iterator for Reader<R> {
    type Item = Result<Observation, ReadError>;

    fn next(&mut self) -> Option<Self::Item> {
        while !self.ended {
            match self.read_line() {
                Ok(0) => {
                    self.ended = true;
                    self.cut_off = self.number == 0;
                    break;
                }
                Ok(bytes) => {
                    self.number += 1;
                    self.read_bytes = self.read_bytes.saturating_add(bytes);
                }
                // zstd misses the rest of what it was unpacking.
                Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => {
                    self.ended = true;
                    self.cut_off = true;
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
                Err(_) if self.is_cut_off() => {
                    self.ended = true;
                    self.cut_off = true;
                }
                Err(why) => {
                    self.ended = true;
                    let number = self.number;
                    return Some(Err(ReadError::Line { number, why }));
                }
            }
        }
        None
    }
}
