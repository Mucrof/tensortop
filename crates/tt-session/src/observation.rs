//! The events that sources emit. A live engine, a recording and a test all feed the same type into
//! the session.

use tt_model::{FileIndex, PageRange, PageSize, TensorId, TensorTable};

use crate::numbers::{count, index};

/// Nanoseconds since the start of the session, from a monotonic clock.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Debug)]
pub struct Time(pub u64);

/// Identifies a model within a session. A model that is loaded again keeps its number if it is one
/// of the last [`MAX_UNLOADED_MODELS`](crate::MAX_UNLOADED_MODELS) that were unloaded.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct ModelId(pub u32);

/// Identifies a llama.cpp context, which has the KV cache and the compute graphs of a model. A
/// draft model or a multi-token prediction head has a separate context. An encoder for images or audio
/// has no llama.cpp context. Its number then stands for the scheduler that computes its graphs.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct ContextId(pub u32);

/// Identifies a compute graph within a session.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct GraphId(pub u32);

/// Sequence number of a compute call, shared by all contexts. A gap means that a call was missed
/// or wasn't a pass.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct CallId(pub u64);

/// An event reported by a source.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Observation {
    /// Always the first observation.
    Start(Start),
    /// The engine has a model that wasn't reported before. It counts as loaded unless
    /// `ModelLoading` follows.
    ModelFound {
        model: ModelId,
        at: Time,
        table: TensorTable,
        /// How many bytes the kernel reads at once if a page of the model files is missing (the
        /// disk's read-ahead setting). If the files are on different disks, this is the largest
        /// value. `None` if unknown.
        read_ahead_bytes: Option<u64>,
    },
    /// The engine started to load the model, for the first time or again.
    ModelLoading {
        model: ModelId,
        at: Time,
    },
    /// Loading has finished. Redundant if a pass of the model has already begun. A model that counts
    /// as loaded can be reported again, because it's uncertain when an unknown engine has finished
    /// loading it.
    ModelLoaded {
        model: ModelId,
        at: Time,
    },
    /// The engine unloaded the model and freed its memory.
    ModelUnloaded {
        model: ModelId,
        at: Time,
    },
    Graph(ComputeGraph),
    LocationsFound(FoundLocations),
    Ram(RamSnapshot),
    PassBegan(PassBegan),
    PassEnded(PassEnded),
    Disk(DiskInterval),
    Accessed(AccessedWindow),
    Counters(ProcessCounters),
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
    TargetExited {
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
    pub is_synthetic: bool,
    pub page: PageSize,
    pub machine: Option<Machine>,
    pub target: Option<Target>,
    pub engine: Option<EngineInfo>,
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
pub struct EngineInfo {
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
    /// Passes of encoders for images and audio, whose model is in a separate file.
    Encoders,
    /// Which pages are in RAM.
    Ram,
    /// Which pages are read from disk and evicted.
    Disk,
    /// Which tensors and experts the CPU accessed in each time window, according to the accessed
    /// bits in the engine's page tables. Off by default because the bits have to be cleared, which
    /// slows the engine down slightly.
    Accessed,
    /// The text of the tokens in each pass. Off by default because it can be private.
    Text,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum SourceState {
    Working,
    /// Not enabled.
    Off,
    Unavailable(Reason),
}

/// Why something is unknown.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Reason {
    NeedsRoot,
    /// The kernel doesn't have this feature.
    KernelLacks(String),
    /// The kernel has this feature but didn't let us use it.
    KernelRejected(String),
    /// The engine doesn't have this function, or doesn't use it.
    EngineLacks(String),
    /// The engine's structs don't have the expected layout. Names the check that failed.
    UnknownLayout(String),
    /// No pass of this engine can be traced. Contains the reason, as a sentence about the process.
    UnsupportedEngine(String),
    /// The engine loaded the model from this file, which isn't one of the files that we found.
    OtherFile(String),
    /// The engine runs a model that isn't in any of the files that we found.
    NoFile,
    /// The model file can't be read, or its tensors differ from those in the engine. Contains the
    /// error.
    BadFile(String),
    ComputedOnGpu,
    /// Only the first `traced` tokens of a pass are traced.
    LongPass {
        traced: u32,
    },
    /// Events were dropped because the buffer was full, or it's unknown to which pass they belong.
    Lost {
        events: u64,
    },
    /// The pass is still running or its end was missed, so it's unknown how far it got.
    NotEnded,
    /// The row numbers of an embedding table reveal the text, so they are never recorded.
    RowsRevealText,
    /// Disabled by the user.
    Disabled,
}

/// The location from which the engine reads a tensor.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Location {
    /// The model file, through the page cache.
    File,
    /// Anonymous memory, repacked into a layout that is faster to compute with.
    Repacked,
    /// Anonymous memory, in the same layout as in the file.
    Copied,
    Gpu,
    Unknown,
}

/// The part of a pass's compute graph that reads the model.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ComputeGraph {
    /// Different graphs never share a number. A graph that is used again keeps its number.
    pub graph: GraphId,
    pub model: ModelId,
    pub context: ContextId,
    /// One entry per tensor, kind of access and location. An embedding table that is also used as
    /// the output matrix has two entries. Tensors without an entry aren't read.
    pub reads: Vec<Read>,
    /// The expert sets that a pass chooses from, in the order in which the engine computes them.
    pub selections: Vec<ExpertSelection>,
    /// Number of distinct tensors in `reads` that the model file contains with the same name, type
    /// and size. A tensor that is read in two ways counts once.
    pub matched: u32,
    /// Size of the KV cache.
    pub cache_bytes: Option<u64>,
    /// Whether the engine computes with copies of the experts in its expert cache, for example on a
    /// GPU. `reads` contains the tensors from which it fills this cache.
    pub uses_expert_cache: bool,
    /// Whether a GPU computes the last operation, or another device that isn't the CPU. The engine
    /// can then wait for that device without using the CPU. The locations of the tensors don't always
    /// show this: an integrated GPU can compute with tensors in anonymous memory.
    pub ends_on_gpu: bool,
    /// Whether the graph computes logits. If not, for example because the engine needs an embedding,
    /// its passes don't generate text. Always set if the recording doesn't contain this information.
    pub computes_logits: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Read {
    pub tensor: TensorId,
    pub access: Access,
    pub location: Location,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Access {
    Whole,
    Rows,
    Experts,
}

/// Tensor locations of a loaded model that were found by searching the engine's memory, without a
/// compute graph. How the engine reads these tensors, or whether it reads them at all, is still
/// unknown. For a tensor in a graph that was seen since the model was loaded, the graph's location
/// takes precedence, no matter which came first.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct FoundLocations {
    pub model: ModelId,
    pub at: Time,
    /// One entry per location, so a tensor can be listed twice. Replaces what was reported earlier
    /// for the same tensors.
    pub tensors: Vec<(TensorId, Location)>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ExpertSelection {
    /// Any tensor of the set.
    pub tensor: TensorId,
    /// 0 if unknown.
    pub used_per_token: u32,
}

/// A run of consecutive pages that are cached in folios of the same size.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PageRun {
    pub file: FileIndex,
    pub pages: PageRange,
    /// Folio order: a folio has `2^unit` pages and starts at a multiple of its size.
    pub folio_order: u8,
}

/// Snapshot of everything of a model that is in RAM. Whatever isn't listed is not in RAM. For a
/// copy in anonymous memory, that only holds if a graph or [`FoundLocations`] named it before.
///
/// The pages of an embedding table would show which rows were read, and that reveals the text.
/// Pages that are entirely inside one are therefore not listed, here and in [`DiskInterval`], and
/// only their total size is reported. The same goes for a tensor that could be an embedding table
/// because no graph has named it yet. Pages shared with a neighboring tensor are listed.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct RamSnapshot {
    pub model: ModelId,
    pub at: Time,
    pub pages: Vec<PageRun>,
    pub copies: Vec<CopyRange>,
    pub tables: Vec<TableBytes>,
}

/// Bytes of a copy in anonymous memory that are in RAM, relative to the start of the tensor. A copy
/// keeps the order of the experts, and each slice has the same size as in the file. For a copy of
/// an embedding table only the total is reported, as a range that starts at 0.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CopyRange {
    pub tensor: TensorId,
    pub start: u64,
    pub end: u64,
}

/// Total size of some pages of an embedding table that aren't listed: of those that are in RAM, or
/// of those that were read with direct I/O.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TableBytes {
    pub tensor: TensorId,
    pub bytes: u64,
}

/// The engine started a compute call that reads weights of the model.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PassBegan {
    pub call: CallId,
    pub at: Time,
    pub graph: GraphId,
    /// Number of input tokens. An encoder for images or audio usually has none. In any other model, a
    /// call without tokens only prepares the next pass, as the encoder of a draft model does, and its
    /// graph has a separate context number.
    pub tokens: u32,
    /// Number of tokens that request logits. Equal to `tokens` in a pass that generates text. At most
    /// 1 if the number is unknown, or if the engine computes something else, such as an embedding.
    pub outputs: u32,
}

/// The pass is over. Never reported for a pass that failed, and the event can get lost.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PassEnded {
    pub call: CallId,
    /// Time from the start of the compute call until the result was complete. `None` if unknown: a
    /// GPU can still be computing when the call returns, and the engine doesn't always wait for it
    /// before it starts the next pass. The end of the first pass after attaching can also be
    /// missed. A known time can be up to 5 % too long, because the GPU may have finished shortly
    /// before the engine began to wait.
    pub duration_ns: Option<u64>,
    /// One entry for each set in [`ComputeGraph::selections`], in the same order.
    pub experts: Vec<UsedExperts>,
    /// One entry per embedding table that the graph reads by row.
    pub rows: Vec<TableRows>,
    /// The text of the tokens in the pass. `None` if unknown, which can happen even if the text
    /// source works.
    pub text: Option<String>,
}

/// Number of rows that a pass looked up in an embedding table.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TableRows {
    pub tensor: TensorId,
    pub rows: u64,
}

/// The experts of one set that a pass used.
#[derive(Clone, PartialEq, Eq, Default, Debug)]
pub struct UsedExperts {
    /// Ascending, without duplicates. Empty if the engine had nothing to compute for this set.
    pub experts: Vec<u32>,
    /// Why other experts may have been used as well. `None` if `experts` is complete.
    pub incomplete: Option<Reason>,
    /// The experts of this set that were in the engine's expert cache when it looked up those that the
    /// pass uses. It uploads the missing ones, or computes them on the CPU. The cache contains all
    /// tensors of an expert except for its biases. `None` if the engine doesn't use the cache for this
    /// set. If the content of the cache is unknown for any set, it's `None` for all of them.
    pub cached: Option<ExpertMask>,
}

/// Some of the experts of a set, stored as one bit per expert. The cache can contain thousands of
/// experts of a large model, and with lists of their numbers, a replay would take up to twice as long.
#[derive(Clone, PartialEq, Eq, Default, Debug)]
pub struct ExpertMask(Vec<u64>);

impl ExpertMask {
    /// Bit N % 64 of word N / 64 stands for expert N.
    pub fn from_words(mut words: Vec<u64>) -> ExpertMask {
        // Masks with the same experts have to be equal.
        while words.last() == Some(&0) {
            words.pop();
        }
        ExpertMask(words)
    }

    /// The last word contains the highest expert, so it isn't 0.
    pub fn words(&self) -> &[u64] {
        &self.0
    }

    /// Returns the number after the highest expert. 0 if there are no experts.
    pub(crate) fn end(&self) -> u64 {
        let last = self.0.last();
        last.map_or(0, |last| {
            64 * count(self.0.len()) - u64::from(last.leading_zeros())
        })
    }
}

impl FromIterator<u32> for ExpertMask {
    fn from_iter<I: IntoIterator<Item = u32>>(experts: I) -> ExpertMask {
        let mut words = Vec::new();
        for expert in experts {
            let word = index(expert / 64);
            if words.len() <= word {
                words.resize(word + 1, 0);
            }
            words[word] |= 1 << (expert % 64);
        }
        ExpertMask(words)
    }
}

/// Page cache activity and direct I/O for the model's files during one interval. Every interval of a
/// pass is reported, even if nothing happened, because a missing report means that the pass's disk
/// reads are unknown.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DiskInterval {
    pub model: ModelId,
    /// All passes that ran during the interval. Empty between passes.
    pub calls: Vec<CallId>,
    /// End of the interval.
    pub end: Time,
    /// Pages that were added to the page cache.
    pub read: Vec<PageRun>,
    /// Pages whose last event was an eviction. A page can be in both lists.
    pub evicted: Vec<PageRun>,
    pub tables: Vec<TableTraffic>,
    /// Pages that were read with direct I/O. That bypasses the page cache, so it doesn't change
    /// what is in RAM. Doesn't contain the pages in `read`. The folio order is always 0.
    pub direct: Vec<PageRun>,
    /// The same for embedding tables, whose own pages aren't listed.
    pub direct_tables: Vec<TableBytes>,
    /// Bytes of the model that were read in addition to the pages and tables above. A page that was
    /// read twice within the interval is only listed once, so it's unknown which pages these were.
    pub reread_bytes: u64,
    /// Bytes that the engine itself read from other places during the interval, such as swap or
    /// another file.
    pub other_bytes: u64,
    /// Some of the data may have been read for something other than these passes: by another
    /// process, or by a pass that is unknown because its events were lost or its graph doesn't
    /// match any model. Or it may not have been read from disk, but copied from a cache of the file
    /// system, which only ZFS has.
    pub uncertain: bool,
}

/// Page cache activity for an embedding table, whose own pages aren't listed. The bytes in RAM
/// before the interval, plus `read_bytes`, minus `evicted_bytes`, are the bytes in RAM after it. A
/// page that was evicted and read again counts in both.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TableTraffic {
    pub tensor: TensorId,
    pub read_bytes: u64,
    pub evicted_bytes: u64,
}

/// Which tensors and experts of a loaded model the CPU accessed in a time window, according to the
/// accessed bits in the engine's page tables. Each of them was checked with a single page of the
/// file.
///
/// No access was seen to whatever isn't listed. That doesn't prove that it wasn't used: the engine
/// may read a copy, and the CPU doesn't set the bit of a page while it still has the page table
/// entry in its TLB. The session ignores a window that began before the model was loaded.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct AccessedWindow {
    pub model: ModelId,
    pub start: Time,
    pub end: Time,
    pub accessed: PieceList,
    /// The pieces for which it's unknown whether they were accessed.
    pub unchecked: Vec<(UncheckedReason, PieceList)>,
}

/// Some of the tensors and experts of a model.
#[derive(Clone, PartialEq, Eq, Default, Debug)]
pub struct PieceList {
    pub tensors: Vec<TensorId>,
    /// The numbers of experts, together with any tensor of their set.
    pub experts: Vec<(TensorId, Vec<u32>)>,
}

/// Why the accessed bits don't show whether a tensor or expert was accessed.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum UncheckedReason {
    /// Its accessed pages would reveal the text, so an embedding table is never checked.
    RowsRevealText,
    /// The kernel unmapped the page during the window, to evict it, to move it or to split its
    /// folio. No access was seen, but the accessed bit may have been lost with the old entry.
    RemovedEntry,
    /// The page table entry was accessed, but it also covers other tensors or experts.
    SharedEntry,
    /// The accessed bit is set, but maybe not because of an access to this tensor or expert in the
    /// window. The page table entry can be a new one that an access to a neighbor has created, or
    /// the bit was already set before.
    Changed,
    /// The engine hasn't mapped this part of the file, so it may use a copy.
    NotMapped,
}

/// Counters of the process since it started, sampled once a second.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ProcessCounters {
    pub at: Time,
    pub cpu_ns: u64,
    /// Bytes that the process itself caused to be read from any disk.
    pub read_bytes: u64,
    pub swap_bytes: u64,
}
