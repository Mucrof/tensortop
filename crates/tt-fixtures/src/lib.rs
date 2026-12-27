//! Model files and recordings whose contents are known beforehand.
//!
//! The tests of the other crates compare what they find with the tables here. This crate uses none
//! of them, so that a mistake in the reader or in the session cannot hide in the files that test it.

#![forbid(unsafe_code)]

use std::path::PathBuf;

mod answers;
mod broken;
mod gguf;
mod models;
mod numbers;
mod recordings;
mod routed;
mod server;
mod story;

pub use broken::{broken, sound};
pub use models::{model, models};
pub use recordings::recordings;
pub use routed::{Routed, routed};
pub use server::Server;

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

/// A recording that no engine made, and what has to be known from it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct MadeRecording {
    /// What is special about it, in a word that can stand in the name of a file.
    pub label: String,
    /// One line for each observation, not compressed.
    pub text: String,
    /// The passes of all models, in the order in which they began.
    pub passes: Vec<MadePass>,
    /// What has to be known about parts of a model as it was after these passes. A long recording has
    /// answers about some of them only.
    pub answers: Vec<Answer>,
    /// The same after the last line, for the latest pass of each of these models.
    pub now: Vec<Answer>,
    /// The models that are loaded at the end, a helper behind the model that it helps. When there is
    /// none, those that went away last.
    pub models: Vec<u32>,
    /// The state of every source at the end. A source has the word that the recording has for it.
    pub sources: Vec<(String, MadeState)>,
    /// How many observations of a source are missing.
    pub lost: Vec<(String, u64)>,
    /// What the engine does after some of the lines.
    pub engine: Vec<MadeEngine>,
    /// How much of the engine is swapped out, by the last line that says it.
    pub swap_bytes: Option<u64>,
}

/// What has to be known about the engine itself when a recording has come so far.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MadeEngine {
    /// The last line that is played, the first line of the recording being 1.
    pub line: u64,
    pub does: Doing,
    pub since_ns: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Doing {
    /// It has no model.
    NoModel,
    /// It has one, and no pass has begun since that was loaded.
    Waiting,
    /// Passes follow each other without a long pause.
    Live,
    /// A long pass runs.
    Working,
    /// The last pass is over, and it does nothing.
    Idle,
    /// It computes, and that is no pass.
    NoPasses,
    /// It reads a model in.
    Loading,
    Ended,
}

/// What has to be known about a pass itself, once the whole recording was played.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct MadePass {
    /// The number of its model in the recording. The passes of a model that went away stand here as
    /// well.
    pub model: u32,
    /// Counted from 1 for every model. Where several schedulers work with one model, only the passes
    /// of one of them count, the main one at the end of the recording.
    pub pass: u64,
    /// The number that its lines have. It counts the calls of all schedulers.
    pub call: u64,
    /// The last line about this pass, the first line of the recording being 1. When it shares a
    /// period with other passes, the end of these is about it too: it says what they used of what was
    /// read. When the scheduler of the pass becomes the main one after that, it is the line that says
    /// so. The answers about the pass hold from there on, as long as the model is loaded.
    pub last_line: u64,
    pub began_ns: u64,
    pub ended: Ended,
    pub tokens: u32,
    pub outputs: u32,
    /// Whether every token asks for an output. Otherwise the pass reads a prompt.
    pub generates: bool,
    /// Passes of helpers since the pass before this one.
    pub helpers: u32,
    /// The other passes of this model that share a period with it.
    pub disk_shared_with: Vec<u64>,
    /// What was read in its periods that belongs to no part of the model. None when it has none.
    pub read_of_no_piece: Option<OfNoPiece>,
    /// What was read of the whole model between this pass and the next one, also while a helper ran.
    /// None where no line is about this time.
    pub read_afterwards: Option<Traffic>,
    /// What was read in the same time that belongs to no part of the model.
    pub of_no_piece_afterwards: Option<OfNoPiece>,
    /// The size of the engine's memory of the text.
    pub cache_bytes: Option<u64>,
    /// How much is read at once where a page of the model's files is missing.
    pub read_ahead_bytes: Option<u64>,
    pub text: Option<String>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Ended {
    Running,
    Took {
        ns: u64,
    },
    /// The next pass began, and no line has told the end of this one.
    BrokenOff,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum MadeState {
    Working,
    Off,
    Missing(Why),
}

/// Why something is not known.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Why {
    NeedsRoot,
    KernelLacks(String),
    KernelRefused(String),
    EngineLacks(String),
    UnknownLayout(String),
    OtherFile(String),
    NoFile,
    BadFile(String),
    OnGpu,
    LongPass { followed: u32 },
    Lost { records: u64 },
    NotEnded,
    RowsAreText,
    NotAsked,
}

/// What has to be known about one part of a model as it was after one pass.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Answer {
    pub model: u32,
    /// Counted from 1, as in [`MadePass`]. 0 when there was no pass yet.
    pub pass: u64,
    pub part: Part,
    pub size_bytes: u64,
    /// At the file, converted, copied, in a buffer of the GPU, and at an unknown place.
    pub homes: [InMemory; 5],
    /// So many of the bytes at the file belong to tensors of which nobody knows yet where they are.
    pub unnamed_bytes: u64,
    /// So many bytes belong to tensors that somebody has seen in the engine's memory, and that no work
    /// list has named yet.
    pub only_placed_bytes: u64,
    /// Bytes of the file that are in RAM although the engine reads a copy instead.
    pub beside_copy_bytes: u64,
    /// There can be more of them: nobody knows whether some pages are in RAM, or whether the engine
    /// reads a copy instead of some that are.
    pub beside_at_least: bool,
    pub used: Used,
    /// What the pass read from the disk. None when that is not known.
    pub traffic: Option<Traffic>,
    /// The latest pass, up to this one, that is known to have used it.
    pub last_use: Option<u64>,
    /// The last 64 generating passes up to this one.
    pub window: PassRun,
    /// The passes that read the same prompt, up to this one. None of them when this pass generates.
    pub prompt: PassRun,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Part {
    Everything,
    /// The tensor of this name.
    Tensor(String),
    /// One expert with its slice of each of these tensors.
    Expert {
        tensors: Vec<String>,
        expert: u32,
    },
    /// Some rows of a table.
    Rows {
        tensor: String,
        first: u64,
        rows: u64,
    },
    /// Some bytes of a tensor, counted from its start.
    Bytes {
        tensor: String,
        start: u64,
        end: u64,
    },
    /// All of these taken together. A byte that belongs to two of them counts once.
    Several(Vec<Part>),
}

#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct InMemory {
    pub in_ram_bytes: u64,
    pub not_in_ram_bytes: u64,
    pub unknown_bytes: u64,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Used {
    No,
    Yes {
        bytes: u64,
        /// More may have been used.
        at_least: bool,
    },
    Unknown(Why),
}

/// Bytes of the model file that came from the disk or left RAM.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct Traffic {
    pub read_bytes: u64,
    /// How many of these are known to have been used from the file, by a pass that ran while they
    /// were read. A row that a pass looked up counts once, also when it had several periods.
    pub used_bytes: u64,
    /// More of them may have been used.
    pub at_least: bool,
    pub dropped_bytes: u64,
    /// Some of it may have been read for something else than these passes. Never so when nothing came
    /// or went.
    pub uncertain: bool,
    /// A pass that is asked about still runs, or no line tells of the time in which it ended.
    pub so_far: bool,
}

/// Bytes that came from the disk and belong to no part of the model.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct OfNoPiece {
    /// Pages of the model that came more than once in a period, every time after the first one.
    pub again_bytes: u64,
    /// What the engine itself read elsewhere.
    pub other_bytes: u64,
    /// The same as in [`Traffic`].
    pub so_far: bool,
}

/// Some passes of one model, taken together.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct PassRun {
    pub passes: u32,
    /// In how many of them it was used, and in how many further ones nobody knows.
    pub used_in: u32,
    pub unknown_in: u32,
    /// The bytes used in at least one of them.
    pub used_bytes: u64,
    /// More may have been used.
    pub at_least: bool,
    /// So much RAM it takes to keep them: the kernel's units in which those of the file lie, and the
    /// used bytes themselves where they lie elsewhere or where nobody knows the units. None when no
    /// line told the size of a unit.
    pub need_bytes: Option<u64>,
    /// What these passes read from the disk. A period that two of them share counts once. None when
    /// that is not known of one of them.
    pub traffic: Option<Traffic>,
}
