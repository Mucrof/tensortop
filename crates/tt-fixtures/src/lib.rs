//! Model files whose contents are known beforehand.
//!
//! The tests of the other crates compare what they find with the tables here. This crate uses none
//! of them, so that a mistake in the reader cannot hide in the files that test it.

#![forbid(unsafe_code)]

use std::path::PathBuf;

mod broken;
mod gguf;
mod models;
mod numbers;

pub use broken::{broken, sound};
pub use models::{model, models};

/// The row of the map that a tensor belongs to.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Row {
    Layer(u32),
    /// What no layer holds: the token table, the last norm, the output matrix, and the rest.
    End,
}

/// The place in that row.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Place {
    /// The one place for everything small: norms, the router, and names that nobody knows.
    Small,
    /// The attention matrix with this number, counted from the left.
    Attention(u32),
    /// The experts that every token uses.
    Shared,
    /// The feed-forward matrix with this number, in a layer without experts.
    FeedForward(u32),
    /// A stack with one matrix per expert.
    Experts,
    /// The token table, drawn by rows.
    Table,
    /// The output matrix.
    Output,
}

/// Which part of its bytes a pass over one token reads.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Read {
    Whole,
    ByExpert { experts: u32, used: u32 },
    ByRow { rows: u64 },
    ByRowAndWhole { rows: u64 },
}

/// One tensor as it was written.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct MadeTensor {
    pub name: String,
    pub type_number: u32,
    pub shape: Vec<u64>,
    /// The number of the file, counted from 0.
    pub file: u32,
    /// Counted from the start of that file.
    pub offset_bytes: u64,
    pub size_bytes: u64,
    pub row: Row,
    pub place: Place,
    pub read: Read,
    /// Whether the engine loads it when nobody asks for more than usual. It skips the layers that
    /// only guess further tokens, so no token reads anything of them.
    pub loaded: bool,
}

/// A model that was written to the disk, and what it holds.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Made {
    /// What is special about it, in a word that can stand in the name of a file.
    pub label: String,
    pub files: Vec<PathBuf>,
    pub architecture: String,
    /// Whether an engine loads it. The others are files that a reader has to open all the same.
    pub engine_loads: bool,
    pub tensors: Vec<MadeTensor>,
    /// The bytes that a pass over one token reads. A token table counts with one row.
    pub one_token_bytes: u64,
}

/// A file that a reader has to refuse.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Broken {
    /// What is special about it, in a word that can stand in the name of a file.
    pub label: String,
    pub bytes: Vec<u8>,
    /// What is wrong with it: the end of a sentence that begins with "The file is broken: ".
    pub wrong: String,
}
