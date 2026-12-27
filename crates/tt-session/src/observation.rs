//! The events that sources emit. A live engine, a recording and a test all feed the same type into
//! the session.

use tt_model::{FileNo, PageRange, PageSize, Table, TensorNo};

/// Nanoseconds since the start of the session, from a monotonic clock.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Debug)]
pub struct Time(pub u64);

/// Identifies a model within a session. A model that is loaded again keeps its number if it is one
/// of the last [`MOST_GONE`](crate::MOST_GONE) that were unloaded.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct ModelNo(pub u32);

/// Identifies a ggml scheduler. Every llama.cpp context has its own, including the context of a
/// draft model.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct SchedulerNo(pub u32);

/// Identifies a compute graph within a session.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct ListNo(pub u32);

/// Sequence number of a compute call, shared by all schedulers. A gap means that a call was missed
/// or wasn't a pass.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct CallNo(pub u64);

/// An event reported by a source.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Observation {
    /// Always the first observation.
    Start(Start),
    /// The engine has a model that wasn't reported before. It counts as loaded unless
    /// `ModelLoading` follows.
    ModelFound {
        model: ModelNo,
        at: Time,
        table: Table,
        /// How many bytes the kernel reads at once if a page of the model files is missing (the
        /// disk's read-ahead setting). If the files are on different disks, this is the largest
        /// value. `None` if unknown.
        read_ahead_bytes: Option<u64>,
    },
    /// The engine started to load the model, for the first time or again.
    ModelLoading {
        model: ModelNo,
        at: Time,
    },
    /// Loading has finished. Redundant if a pass of the model has already begun.
    ModelLoaded {
        model: ModelNo,
        at: Time,
    },
    /// The engine unloaded the model and freed its memory.
    ModelGone {
        model: ModelNo,
        at: Time,
    },
    List(WorkList),
    Placed(Placed),
    InRam(InRam),
    PassBegan(PassBegan),
    PassEnded(PassEnded),
    Disk(DiskPeriod),
    Alive(Alive),
    /// Number of observations of a source that were lost since the last such report.
    Lost {
        source: Source,
        count: u64,
        at: Time,
    },
    SourceChanged {
        source: Source,
        state: SourceState,
        at: Time,
    },
    TargetGone {
        at: Time,
    },
}

/// What is known before anything is observed.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Start {
    /// The version of tensortop that made the observations.
    pub version: String,
    /// In ISO 8601 format. Published recordings leave it out.
    pub date: Option<String>,
    /// Synthetic data, computed or invented for tests and UI work. Not a measurement.
    pub made_up: bool,
    pub page: PageSize,
    pub machine: Option<Machine>,
    pub target: Option<Target>,
    pub engine: Option<About>,
    /// Sources that aren't listed are off.
    pub sources: Vec<(Source, SourceState)>,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Machine {
    pub kernel: String,
    pub processor: String,
    /// Installed RAM.
    pub memory_bytes: u64,
    /// The part of it that is reserved for the GPU and unusable by Linux.
    pub gpu_bytes: u64,
}

/// The traced process.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Target {
    pub program: String,
    pub pid: u32,
}

/// The engine running in that process, and its command-line options.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct About {
    pub name: String,
    pub version: String,
    /// Values are only included for options that can't contain private data.
    pub options: Vec<(String, Option<String>)>,
}

/// Each kind of data comes from its own source, which can be unavailable or turned off.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Source {
    /// Passes and their compute graphs, which show the tensors that are used.
    Tensors,
    /// Which experts are used.
    Experts,
    /// Which pages are in RAM.
    Ram,
    /// Which pages are read from disk and evicted.
    Disk,
    /// Which memory the CPU accessed.
    Touched,
    /// The text of the tokens in each pass. Off by default because it can be private.
    Text,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum SourceState {
    Working,
    /// Not enabled.
    Off,
    Missing(Reason),
}

/// Why something is unknown.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Reason {
    NeedsRoot,
    /// The kernel doesn't have this feature.
    KernelLacks(String),
    /// The kernel has this feature but didn't let us use it.
    KernelRefused(String),
    /// The engine doesn't have this function.
    EngineLacks(String),
    /// The engine's structs don't have the expected layout. Names the check that failed.
    UnknownLayout(String),
    /// The engine loaded the model from this file, which isn't one of the files that we found.
    OtherFile(String),
    /// The engine runs a model that isn't in any of the files that we found.
    NoFile,
    /// The model file can't be read. Contains the error.
    BadFile(String),
    ComputedOnGpu,
    /// Only the first `followed` tokens of a pass are traced.
    LongPass {
        followed: u32,
    },
    /// Events were dropped because the buffer was full.
    Lost {
        records: u64,
    },
    /// The pass is still running or its end was missed, so it's unknown how far it got.
    NotEnded,
    /// The row numbers of an embedding table reveal the text, so they are never recorded.
    RowsAreText,
    /// Disabled by the user.
    NotAsked,
}

/// The location from which the engine reads a tensor.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Home {
    /// The model file, through the page cache.
    File,
    /// Anonymous memory, repacked into a layout that is faster to compute with.
    Converted,
    /// Anonymous memory, in the same layout as in the file.
    Copied,
    Gpu,
    Unknown,
}

/// The part of a pass's compute graph that reads the model.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct WorkList {
    /// Different graphs never share a number. A graph that is used again keeps its number.
    pub list: ListNo,
    pub model: ModelNo,
    pub scheduler: SchedulerNo,
    /// One entry per tensor, kind of access and location. An embedding table that is also used as
    /// the output matrix has two entries. Tensors without an entry aren't read.
    pub reads: Vec<Read>,
    /// The expert sets that a pass chooses from, in the order in which the engine computes them.
    pub experts: Vec<ExpertProduct>,
    /// Number of distinct tensors in `reads` that the model file contains with the same name, type
    /// and size. A tensor that is read in two ways counts once.
    pub matched: u32,
    /// Size of the KV cache.
    pub cache_bytes: Option<u64>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Read {
    pub tensor: TensorNo,
    pub how: How,
    pub home: Home,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum How {
    Whole,
    Rows,
    Experts,
}

/// Tensor locations of a loaded model that were found by searching the engine's memory, without a
/// compute graph. How the engine reads these tensors, or whether it reads them at all, is still
/// unknown. For a tensor in a graph that was seen since the model was loaded, the graph's location
/// takes precedence, no matter which came first.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Placed {
    pub model: ModelNo,
    pub at: Time,
    /// One entry per location, so a tensor can be listed twice. Replaces what was reported earlier
    /// for the same tensors.
    pub tensors: Vec<(TensorNo, Home)>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ExpertProduct {
    /// Any tensor of the set.
    pub tensor: TensorNo,
    /// 0 if unknown.
    pub used_per_token: u32,
}

/// A run of consecutive pages that are cached in folios of the same size.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PageRun {
    pub file: FileNo,
    pub pages: PageRange,
    /// Folio order: a folio has `2^unit` pages and starts at a multiple of its size.
    pub unit: u8,
}

/// Snapshot of everything of a model that is in RAM. Whatever isn't listed is not in RAM. For a
/// copy in anonymous memory, that only holds if a graph or [`Placed`] named it before.
///
/// The pages of an embedding table would show which rows were read, and that reveals the text.
/// Pages that are entirely inside one are therefore not listed, here and in [`DiskPeriod`], and
/// only their total size is reported. The same goes for a tensor that could be an embedding table
/// because no graph has named it yet. Pages shared with a neighbouring tensor are listed.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct InRam {
    pub model: ModelNo,
    pub at: Time,
    pub pages: Vec<PageRun>,
    pub copies: Vec<Copied>,
    pub tables: Vec<TableBytes>,
}

/// Bytes of a copy in anonymous memory that are in RAM, relative to the start of the tensor. A copy
/// keeps the order of the experts, and each slice has the same size as in the file. For a copy of
/// an embedding table only the total is reported, as a range that starts at 0.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Copied {
    pub tensor: TensorNo,
    pub start: u64,
    pub end: u64,
}

/// Total size of an embedding table's pages that are in RAM but not listed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TableBytes {
    pub tensor: TensorNo,
    pub bytes: u64,
}

/// The engine started a compute call that is a pass through the model.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PassBegan {
    pub call: CallNo,
    pub at: Time,
    pub list: ListNo,
    pub tokens: u32,
    /// Number of tokens that request logits. Equal to `tokens` in a pass that generates text.
    pub outputs: u32,
}

/// The compute call returned. Never reported for a pass that failed, and the event can get lost.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PassEnded {
    pub call: CallNo,
    pub took_ns: u64,
    /// One entry for each set in [`WorkList::experts`], in the same order.
    pub experts: Vec<ChosenExperts>,
    /// One entry per embedding table that the graph reads by row.
    pub rows: Vec<TableRows>,
    /// The text of the tokens in the pass. `None` if unknown, which can happen even if the text
    /// source works.
    pub text: Option<String>,
}

/// Number of rows that a pass looked up in an embedding table.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TableRows {
    pub tensor: TensorNo,
    pub rows: u64,
}

/// The experts of one set that a pass used.
#[derive(Clone, PartialEq, Eq, Default, Debug)]
pub struct ChosenExperts {
    /// Ascending, without duplicates. Empty if the engine had nothing to compute for this set.
    pub seen: Vec<u32>,
    /// Why other experts may have been used as well. `None` if `seen` is complete.
    pub missing: Option<Reason>,
}

/// Page cache activity for the model's files during one interval. Every interval of a pass is
/// reported, even if nothing happened, because a missing report means that the pass's disk reads
/// are unknown.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DiskPeriod {
    pub model: ModelNo,
    /// All passes that ran during the interval. Empty between passes.
    pub calls: Vec<CallNo>,
    /// End of the interval.
    pub at: Time,
    /// Pages that were added to the page cache.
    pub read: Vec<PageRun>,
    /// Pages whose last event was an eviction. A page can be in both lists.
    pub gone: Vec<PageRun>,
    pub tables: Vec<TableTraffic>,
    /// Bytes of the model that were read in addition to `read` and `tables`. A page that was read,
    /// evicted and read again within the interval is only listed once, so it's unknown which pages
    /// these were.
    pub again_bytes: u64,
    /// Bytes that the engine itself read from other places during the interval, such as swap or
    /// another file.
    pub other_bytes: u64,
    /// Some of the data may have been read for something other than these passes: by another
    /// process, or by a pass that is unknown because its events were lost or its graph doesn't
    /// match any model.
    pub uncertain: bool,
}

/// Page cache activity for an embedding table, whose own pages aren't listed. The bytes in RAM
/// before the interval, plus `read_bytes`, minus `gone_bytes`, are the bytes in RAM after it. A
/// page that was evicted and read again counts in both.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TableTraffic {
    pub tensor: TensorNo,
    pub read_bytes: u64,
    pub gone_bytes: u64,
}

/// Counters of the process since it started, sampled once a second.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Alive {
    pub at: Time,
    pub cpu_ns: u64,
    /// Bytes that the process itself caused to be read from any disk.
    pub read_bytes: u64,
    pub swap_bytes: u64,
}
