//! Test data with known contents: GGUF model files, and synthetic recordings together with the
//! answers that a session has to give for them. [`Server`] starts a real llama-server for tests, and
//! [`Mapper`] a program without ggml that maps a model file. [`archive`] builds a file like a
//! llamafile, which contains a program and a ZIP archive.
//!
//! This crate doesn't depend on the crates it tests. Otherwise the same bug could be in the code
//! and in the test data, and no test would notice it.

#![forbid(unsafe_code)]

use std::{fs::File, io, path::PathBuf};

mod answers;
mod archive;
mod encoders;
mod event;
mod gguf;
mod malformed;
mod mapper;
mod models;
mod numbers;
mod recordings;
mod routed;
mod server;

pub use archive::{ArchivedFile, archive, symbol_table};
pub use encoders::{Encoders, Media, encoders};
pub use malformed::{malformed_files, valid_file};
pub use mapper::Mapper;
pub use models::{model, models};
pub use recordings::recordings;
pub use routed::{
    MASK_TOKEN, Routed, dflash_draft, eagle3_draft, routed, routed_with_biases, routed_with_head,
};
pub use server::{Client, Server, engine_directory, is_ik_llama_cpp, server_command};

/// Waits until no other test uses the kernel's idle page tracking, because tensortop needs exclusive
/// access to it. The lock is released when the file is dropped. Some kernels, such as Debian's,
/// don't have it.
pub fn lock_idle_page_tracking() -> io::Result<File> {
    // tensortop itself locks a file in this directory.
    let directory = File::open("/sys/kernel/mm/page_idle")
        .map_err(|error| io::Error::new(error.kind(), "this kernel has no idle page tracking"))?;
    directory.lock()?;
    Ok(directory)
}

/// Waits until no test checks the page cache of a model file. A test needs this lock while
/// tensortop searches the whole machine for engines, because that reads the header of every model
/// file. The kernel's read-ahead then loads other pages as well, or all of a small file. The lock
/// is released when the file is dropped.
pub fn lock_engine_search() -> io::Result<File> {
    let directory = File::open("/proc")?;
    directory.lock()?;
    Ok(directory)
}

/// Waits until no test searches the whole machine for engines, and delays such searches until the
/// file is dropped. Several tests can do this at the same time.
pub fn delay_engine_searches() -> io::Result<File> {
    let directory = File::open("/proc")?;
    directory.lock_shared()?;
    Ok(directory)
}

/// Row of the map in which a tensor is shown.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Row {
    Layer(u32),
    /// Everything outside the layers, such as the embedding table, the final norm and the output
    /// matrix.
    NonLayer,
}

/// Position of a tensor within its row.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum MapPosition {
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
    /// Stacked LoRA adapters, with one matrix per adapter slot.
    Adapters,
    /// Embedding table, shown as ranges of rows.
    Table,
    /// Output matrix.
    Output,
}

/// The part of a tensor that a pass over one token reads.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ExpectedRead {
    Whole,
    ByExpert { experts: u32, used: u32 },
    ByRow { rows: u64 },
    ByRowAndWhole { rows: u64 },
}

/// A tensor as it was written to the file.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct GeneratedTensor {
    pub name: String,
    pub type_number: u32,
    pub shape: Vec<u64>,
    /// Index of the file that contains it, starting at 0.
    pub file: u32,
    /// Relative to the start of that file.
    pub offset_bytes: u64,
    pub size_bytes: u64,
    pub row: Row,
    pub position: MapPosition,
    pub read_pattern: ExpectedRead,
    /// Whether llama.cpp loads it by default. It skips NextN/MTP layers, which only predict
    /// additional tokens, so a pass reads nothing from them.
    pub is_loaded: bool,
}

/// A generated model and its contents.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct GeneratedModel {
    /// Names what is special about this model. Can be part of a file name.
    pub label: String,
    pub files: Vec<PathBuf>,
    pub architecture: String,
    /// Whether llama.cpp can load the model. A reader has to open the others too.
    pub is_loadable: bool,
    pub tensors: Vec<GeneratedTensor>,
    /// Bytes that a pass over one token reads, including one row of the embedding table.
    pub one_token_bytes: u64,
}

/// A malformed file that a reader has to reject.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct MalformedFile {
    /// Names what is special about this file. Can be part of a file name.
    pub label: String,
    pub bytes: Vec<u8>,
    /// What is wrong with it. Test failures print this as "{label} opens, but {wrong}".
    pub defect: String,
}

/// A synthetic recording, and what a session has to report after reading it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct SyntheticRecording {
    /// Names what is special about this recording. Can be part of a file name.
    pub label: String,
    /// One line per observation, uncompressed.
    pub text: String,
    /// Passes of all models, in the order in which they began.
    pub passes: Vec<ExpectedPass>,
    /// Expected answers as of each of these passes. Long recordings only have them for some passes.
    pub answers: Vec<ExpectedStats>,
    /// Expected answers after the last line, as of the latest pass of each model in `models`.
    pub answers_at_end: Vec<ExpectedStats>,
    /// Models that are loaded at the end. A draft model comes after the model it drafts for. If
    /// none is loaded, the one that was unloaded last.
    pub models: Vec<u32>,
    /// State of every source at the end, by the name that the source has in the recording.
    pub sources: Vec<(String, ExpectedSourceState)>,
    /// Number of lost observations per source.
    pub lost: Vec<(String, u64)>,
    /// Expected engine state after some of the lines.
    pub engine_states: Vec<ExpectedEngineState>,
    /// How much of the engine is swapped out, according to the last line that reports it.
    pub swap_bytes: Option<u64>,
}

/// Expected engine state at one point of a recording.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ExpectedEngineState {
    /// Last line that was read, counted from 1.
    pub line: u64,
    pub activity: EngineActivity,
    pub since_ns: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum EngineActivity {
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
pub struct ExpectedPass {
    /// Model number in the recording. Passes of unloaded models are included.
    pub model: u32,
    /// Counted from 1 for each model. If several contexts run the same model, only the passes of
    /// the main one count, meaning the context that is the main one at the end of the recording.
    pub pass: u64,
    /// Compute call number, as in its lines. All contexts share this counter.
    pub call: u64,
    /// Last line that affects the answers about this pass, counted from 1. From there on they stay
    /// the same while the model is loaded.
    ///
    /// If the pass shares an interval with others, their end lines matter too, because they show
    /// how much of the data read from disk was used. If its context only becomes the main one
    /// later, this is the line where that happens.
    pub last_line: u64,
    pub began_ns: u64,
    pub ended: ExpectedEnd,
    pub tokens: u32,
    pub outputs: u32,
    /// Whether every token requests logits, or a draft model processes generated tokens again.
    /// Otherwise the pass processes a prompt.
    pub generates: bool,
    /// Number of draft passes (of a draft model or an MTP head) since the previous pass.
    pub draft_passes: u32,
    /// Other passes of this model that share an interval with it.
    pub disk_shared_with: Vec<u64>,
    /// Disk reads in its intervals that can't be assigned to a part of the model. None if it has no
    /// interval.
    pub unattributed_reads: Option<UnattributedTraffic>,
    /// Disk traffic of the whole model between this pass and the next one, without that of draft
    /// passes that are a part of the next one. None if no line covers this time.
    pub traffic_after_pass: Option<DiskTraffic>,
    /// Disk reads in the same time that can't be assigned to a part of the model.
    pub unattributed_reads_after_pass: Option<UnattributedTraffic>,
    /// Size of the KV cache.
    pub cache_bytes: Option<u64>,
    /// How much the kernel reads at once if a page of the model files is missing.
    pub read_ahead_bytes: Option<u64>,
    pub text: Option<String>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ExpectedEnd {
    Running,
    Completed {
        ns: u64,
    },
    /// Over, because the next pass has begun, but its end was never reported.
    Missing,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum ExpectedSourceState {
    Working,
    Off,
    Unavailable(UnknownReason),
}

/// Why something is unknown.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum UnknownReason {
    NeedsRoot,
    KernelLacks(String),
    KernelRejected(String),
    EngineLacks(String),
    UnknownLayout(String),
    UnsupportedEngine(String),
    OtherFile(String),
    NoFile,
    BadFile(String),
    OnGpu,
    LongPass { traced: u32 },
    Lost { events: u64 },
    NotEnded,
    RowsRevealText,
    Disabled,
}

/// Expected answer about one part of a model as of one pass.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ExpectedStats {
    pub model: u32,
    /// Counted from 1, as in [`ExpectedPass`]. 0 if there hasn't been a pass yet.
    pub pass: u64,
    pub part: Part,
    pub size_bytes: u64,
    /// Bytes per location: model file, repacked, copied to anonymous memory, GPU buffer, unknown.
    pub locations: [RamBytes; 5],
    /// Bytes that are only assumed to be read from the file, because the location of their tensors
    /// is still unknown.
    pub assumed_file_bytes: u64,
    /// Bytes of tensors that were found in the engine's memory, but that no graph has contained
    /// yet.
    pub scan_only_bytes: u64,
    /// Bytes of the file that are in RAM although the engine reads a copy instead.
    pub unused_cache_bytes: u64,
    /// There may be more of them, because it's unknown whether some pages are in RAM or whether the
    /// engine reads a copy of them.
    pub unused_cache_at_least: bool,
    pub usage: ExpectedUsage,
    /// What the pass read from disk. None if unknown.
    pub traffic: Option<DiskTraffic>,
    /// Latest pass, up to and including this one, that is known to have used the part.
    pub last_use: Option<u64>,
    /// The last 64 generating passes, up to and including this one.
    pub window: ExpectedRange,
    /// The passes that processed the same prompt, up to and including this one. Empty if this pass
    /// generates text.
    pub prompt: ExpectedRange,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Part {
    WholeModel,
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
    Union(Vec<Part>),
}

#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct RamBytes {
    pub in_ram_bytes: u64,
    pub not_in_ram_bytes: u64,
    pub unknown_bytes: u64,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum ExpectedUsage {
    No,
    Yes {
        bytes: u64,
        /// `bytes` is a lower bound.
        at_least: bool,
    },
    Unknown(UnknownReason),
}

/// Bytes of the model file that were read from disk or evicted.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct DiskTraffic {
    pub read_bytes: u64,
    /// How many of the bytes read are known to have been used from the file, by a pass that ran in
    /// the same interval. A row that a pass looked up counts once, even if the pass spans several
    /// intervals.
    pub used_bytes: u64,
    /// `used_bytes` is a lower bound.
    pub at_least: bool,
    pub evicted_bytes: u64,
    /// Some of the data may have been read for something other than these passes. Never set if
    /// nothing was read or evicted.
    pub uncertain: bool,
    /// The numbers can still grow, because a pass is running or the interval in which it ended
    /// hasn't been reported yet. If its end was missed, the first interval without it shows that
    /// it's over.
    pub is_partial: bool,
}

/// Bytes read from disk that can't be assigned to a part of the model.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct UnattributedTraffic {
    /// Pages of the model that were read more than once within an interval, not counting the first
    /// read.
    pub reread_bytes: u64,
    /// What the engine itself read from elsewhere, such as another file.
    pub other_bytes: u64,
    /// As in [`DiskTraffic`].
    pub is_partial: bool,
}

/// Totals over several passes of one model.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct ExpectedRange {
    pub passes: u32,
    /// Number of these passes that used the part, and number of further ones that may have used it.
    pub used_in: u32,
    pub unknown_in: u32,
    /// Bytes used by at least one of them.
    pub used_bytes: u64,
    /// `used_bytes` is a lower bound.
    pub at_least: bool,
    /// RAM needed to keep the used bytes resident: whole folios for bytes in the file, or just the
    /// bytes if they are elsewhere or if their folios are unknown. GPU memory doesn't count. None if
    /// no line has reported a folio size.
    pub need_bytes: Option<u64>,
    /// What these passes read from disk. An interval shared by two of them counts once. None if
    /// this is unknown for one of them.
    pub traffic: Option<DiskTraffic>,
}
