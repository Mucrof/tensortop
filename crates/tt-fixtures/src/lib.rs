//! Test data with known contents: GGUF model files, and synthetic recordings together with the
//! answers that a session has to give for them. [`Server`] starts a real llama-server for tests.
//!
//! This crate doesn't depend on the crates it tests. Otherwise the same bug could be in the code
//! and in the test data, and no test would notice it.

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

/// Row of the map in which a tensor is shown.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Row {
    Layer(u32),
    /// Everything outside the layers, such as the embedding table, the final norm and the output
    /// matrix.
    End,
}

/// Position of a tensor within its row.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Place {
    /// Shared by all small tensors: norms, the MoE router and tensors with unknown names.
    Small,
    /// Attention matrix with this number, counted from the left.
    Attention(u32),
    /// Shared experts, which are used for every token.
    Shared,
    /// Feed-forward matrix with this number, in a layer without experts.
    FeedForward(u32),
    /// Stacked expert tensor, with one matrix per expert.
    Experts,
    /// Embedding table, shown as ranges of rows.
    Table,
    /// Output matrix.
    Output,
}

/// The part of a tensor that a pass over one token reads.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Read {
    Whole,
    ByExpert { experts: u32, used: u32 },
    ByRow { rows: u64 },
    ByRowAndWhole { rows: u64 },
}

/// A tensor as it was written to the file.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct MadeTensor {
    pub name: String,
    pub type_number: u32,
    pub shape: Vec<u64>,
    /// Index of the file that contains it, starting at 0.
    pub file: u32,
    /// Relative to the start of that file.
    pub offset_bytes: u64,
    pub size_bytes: u64,
    pub row: Row,
    pub place: Place,
    pub read: Read,
    /// Whether llama.cpp loads it by default. It skips NextN/MTP layers, which only predict
    /// additional tokens, so a pass reads nothing from them.
    pub loaded: bool,
}

/// A generated model and its contents.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Made {
    /// Names what is special about this model. Can be part of a file name.
    pub label: String,
    pub files: Vec<PathBuf>,
    pub architecture: String,
    /// Whether llama.cpp can load the model. A reader has to open the others too.
    pub engine_loads: bool,
    pub tensors: Vec<MadeTensor>,
    /// Bytes that a pass over one token reads, including one row of the embedding table.
    pub one_token_bytes: u64,
}

/// A malformed file that a reader has to reject.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Broken {
    /// Names what is special about this file. Can be part of a file name.
    pub label: String,
    pub bytes: Vec<u8>,
    /// What is wrong with it. Test failures print this as "{label} opens, but {wrong}".
    pub wrong: String,
}

/// A synthetic recording, and what a session has to report after reading it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct MadeRecording {
    /// Names what is special about this recording. Can be part of a file name.
    pub label: String,
    /// One line per observation, uncompressed.
    pub text: String,
    /// Passes of all models, in the order in which they began.
    pub passes: Vec<MadePass>,
    /// Expected answers as of each of these passes. Long recordings only have them for some passes.
    pub answers: Vec<Answer>,
    /// Expected answers after the last line, as of the latest pass of each model in `models`.
    pub now: Vec<Answer>,
    /// Models that are loaded at the end. A draft model comes after the model it drafts for. If
    /// none is loaded, the one that was unloaded last.
    pub models: Vec<u32>,
    /// State of every source at the end, by the name that the source has in the recording.
    pub sources: Vec<(String, MadeState)>,
    /// Number of lost observations per source.
    pub lost: Vec<(String, u64)>,
    /// Expected engine state after some of the lines.
    pub engine: Vec<MadeEngine>,
    /// How much of the engine is swapped out, according to the last line that reports it.
    pub swap_bytes: Option<u64>,
}

/// Expected engine state at one point of a recording.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MadeEngine {
    /// Last line that was read, counted from 1.
    pub line: u64,
    pub does: Doing,
    pub since_ns: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Doing {
    /// No model is loaded.
    NoModel,
    /// A model is loaded, but no pass has begun since.
    Waiting,
    /// Passes follow each other without a long pause.
    Live,
    /// A long pass is running.
    Working,
    /// The last pass is over, and the process is inactive.
    Idle,
    /// The process uses the CPU, but not for a pass.
    NoPasses,
    /// A model is being loaded.
    Loading,
    Ended,
}

/// Expected facts about a pass once the whole recording was read.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct MadePass {
    /// Model number in the recording. Passes of unloaded models are included.
    pub model: u32,
    /// Counted from 1 for each model. If several schedulers run the same model, only the passes of
    /// the main one count, meaning the scheduler that is the main one at the end of the recording.
    pub pass: u64,
    /// Compute call number, as in its lines. All schedulers share this counter.
    pub call: u64,
    /// Last line that affects the answers about this pass, counted from 1. From there on they stay
    /// the same while the model is loaded.
    ///
    /// If the pass shares an interval with others, their end lines matter too, because they show
    /// how much of the data read from disk was used. If its scheduler only becomes the main one
    /// later, this is the line where that happens.
    pub last_line: u64,
    pub began_ns: u64,
    pub ended: Ended,
    pub tokens: u32,
    pub outputs: u32,
    /// Whether every token requests logits. Otherwise the pass processes a prompt.
    pub generates: bool,
    /// Number of helper passes (draft model or MTP head) since the previous pass.
    pub helpers: u32,
    /// Other passes of this model that share an interval with it.
    pub disk_shared_with: Vec<u64>,
    /// Disk reads in its intervals that can't be assigned to a part of the model. None if it has no
    /// interval.
    pub read_of_no_piece: Option<OfNoPiece>,
    /// Disk traffic of the whole model between this pass and the next one, including the time in
    /// which helper passes ran. None if no line covers this time.
    pub read_afterwards: Option<Traffic>,
    /// Disk reads in the same time that can't be assigned to a part of the model.
    pub of_no_piece_afterwards: Option<OfNoPiece>,
    /// Size of the KV cache.
    pub cache_bytes: Option<u64>,
    /// How much the kernel reads at once if a page of the model files is missing.
    pub read_ahead_bytes: Option<u64>,
    pub text: Option<String>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Ended {
    Running,
    Took {
        ns: u64,
    },
    /// Over, because the next pass has begun, but its end was never reported.
    BrokenOff,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum MadeState {
    Working,
    Off,
    Missing(Why),
}

/// Why something is unknown.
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

/// Expected answer about one part of a model as of one pass.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Answer {
    pub model: u32,
    /// Counted from 1, as in [`MadePass`]. 0 if there hasn't been a pass yet.
    pub pass: u64,
    pub part: Part,
    pub size_bytes: u64,
    /// Bytes per location: model file, repacked, copied to anonymous memory, GPU buffer, unknown.
    pub homes: [InMemory; 5],
    /// Bytes that are only assumed to be read from the file, because the location of their tensors
    /// is still unknown.
    pub unnamed_bytes: u64,
    /// Bytes of tensors that were found in the engine's memory, but that no graph has contained
    /// yet.
    pub only_placed_bytes: u64,
    /// Bytes of the file that are in RAM although the engine reads a copy instead.
    pub beside_copy_bytes: u64,
    /// There may be more of them, because it's unknown whether some pages are in RAM or whether the
    /// engine reads a copy of them.
    pub beside_at_least: bool,
    pub used: Used,
    /// What the pass read from disk. None if unknown.
    pub traffic: Option<Traffic>,
    /// Latest pass, up to and including this one, that is known to have used the part.
    pub last_use: Option<u64>,
    /// The last 64 generating passes, up to and including this one.
    pub window: PassRun,
    /// The passes that processed the same prompt, up to and including this one. Empty if this pass
    /// generates text.
    pub prompt: PassRun,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Part {
    Everything,
    /// Tensor with this name.
    Tensor(String),
    /// One expert: its slice of each of these tensors.
    Expert {
        tensors: Vec<String>,
        expert: u32,
    },
    /// Range of rows of an embedding table.
    Rows {
        tensor: String,
        first: u64,
        rows: u64,
    },
    /// Byte range within a tensor.
    Bytes {
        tensor: String,
        start: u64,
        end: u64,
    },
    /// Union of several parts. Overlapping bytes count once.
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
        /// `bytes` is a lower bound.
        at_least: bool,
    },
    Unknown(Why),
}

/// Bytes of the model file that were read from disk or evicted.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct Traffic {
    pub read_bytes: u64,
    /// How many of the bytes read are known to have been used from the file, by a pass that ran in
    /// the same interval. A row that a pass looked up counts once, even if the pass spans several
    /// intervals.
    pub used_bytes: u64,
    /// `used_bytes` is a lower bound.
    pub at_least: bool,
    pub dropped_bytes: u64,
    /// Some of the data may have been read for something other than these passes. Never set if
    /// nothing was read or evicted.
    pub uncertain: bool,
    /// The numbers can still grow, because a pass is running or the interval in which it ended
    /// hasn't been reported yet.
    pub so_far: bool,
}

/// Bytes read from disk that can't be assigned to a part of the model.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct OfNoPiece {
    /// Pages of the model that were read more than once within an interval, not counting the first
    /// read.
    pub again_bytes: u64,
    /// What the engine itself read from elsewhere, such as another file.
    pub other_bytes: u64,
    /// As in [`Traffic`].
    pub so_far: bool,
}

/// Totals over several passes of one model.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct PassRun {
    pub passes: u32,
    /// Number of these passes that used the part, and number of further ones that may have used it.
    pub used_in: u32,
    pub unknown_in: u32,
    /// Bytes used by at least one of them.
    pub used_bytes: u64,
    /// `used_bytes` is a lower bound.
    pub at_least: bool,
    /// RAM needed to keep the used bytes resident: whole folios for bytes in the file, or just the
    /// bytes if they are elsewhere or if their folios are unknown. None if no line has reported a
    /// folio size.
    pub need_bytes: Option<u64>,
    /// What these passes read from disk. An interval shared by two of them counts once. None if
    /// this is unknown for one of them.
    pub traffic: Option<Traffic>,
}
