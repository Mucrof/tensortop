//! Writes recordings.

use std::io::{self, Write};

use zstd::stream::write::Encoder;

use super::to_line;
use crate::Observation;

/// Writes a recording, compressed with zstd.
pub struct Writer<W: Write> {
    out: Encoder<'static, W>,
}

impl<W: Write> Writer<W> {
    pub fn new(out: W) -> io::Result<Writer<W>> {
        // Level 0 is zstd's default. The cost of compressing the text is negligible compared to the
        // work of the engine.
        let out = Encoder::new(out, 0)?;
        Ok(Writer { out })
    }

    pub fn write(&mut self, observation: &Observation) -> io::Result<()> {
        let mut line = to_line(observation);
        line.push('\n');
        self.out.write_all(line.as_bytes())
    }

    /// Writes out all buffered data. If the file is cut off later, it's still readable up to this
    /// point. Call this about once a second, because zstd otherwise only writes large blocks.
    pub fn flush(&mut self) -> io::Result<()> {
        self.out.flush()
    }

    pub fn finish(self) -> io::Result<W> {
        self.out.finish()
    }
}
