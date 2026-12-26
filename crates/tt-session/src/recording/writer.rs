//! Writes a recording.

use std::io::{self, Write};

use zstd::stream::write::Encoder;

use super::to_line;
use crate::Observation;

/// Writes a recording, compressed.
pub struct Writer<W: Write> {
    out: Encoder<'static, W>,
}

impl<W: Write> Writer<W> {
    pub fn new(out: W) -> io::Result<Writer<W>> {
        // Level 0 stands for the default of zstd. The text is small beside the work of the engine
        // that is recorded.
        let out = Encoder::new(out, 0)?;
        Ok(Writer { out })
    }

    pub fn write(&mut self, observation: &Observation) -> io::Result<()> {
        let mut line = to_line(observation);
        line.push('\n');
        self.out.write_all(line.as_bytes())
    }

    /// Hands on everything that was written so far, so that a file that is cut off here can be read
    /// up to this point. Call it once a second: a compressed file is only written out in large
    /// blocks otherwise.
    pub fn flush(&mut self) -> io::Result<()> {
        self.out.flush()
    }

    pub fn finish(self) -> io::Result<W> {
        self.out.finish()
    }
}
