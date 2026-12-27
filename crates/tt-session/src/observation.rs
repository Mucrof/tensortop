//! What sources report. A running engine, a recording and a test hand the same type to the session.

use tt_model::{FileNo, PageRange, PageSize, Table, TensorNo};

/// Nanoseconds since the session began, on one clock that never goes back.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Debug)]
pub struct Time(pub u64);

/// A model in this session. One that is loaded again keeps its number, as long as it is one of the
/// last [`MOST_GONE`](crate::MOST_GONE) that went away.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct ModelNo(pub u32);

/// A scheduler of the engine. Every context has one, and a helper model has a context of its own.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct SchedulerNo(pub u32);

/// A work list in this session.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct ListNo(pub u32);

/// The number of a compute call: one count for all schedulers, so a missing number is a call that
/// nobody saw.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct CallNo(pub u64);

/// One fact from a source.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Observation {
    /// Always the first one.
    Start(Start),
    /// The engine has this model, and nothing before has named it. It is loaded, unless
    /// `ModelLoading` follows.
    ModelFound {
        model: ModelNo,
        at: Time,
        table: Table,
        /// So many bytes the kernel reads at once where a page of its files is missing, as the disk
        /// is set. The largest number counts when the files lie on different disks. None when nobody
        /// knows it.
        read_ahead_bytes: Option<u64>,
    },
    /// The engine reads the model in, for the first time or again.
    ModelLoading {
        model: ModelNo,
        at: Time,
    },
    /// It has read it in. A pass that begins says so as well, and then this is no news.
    ModelLoaded {
        model: ModelNo,
        at: Time,
    },
    /// The engine has given back the memory of the model.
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
    /// This many observations of the source are missing since the last such report.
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
    /// The version of tensortop that observed this.
    pub version: String,
    /// As the ISO 8601 form writes it. A recording that is published leaves it out.
    pub date: Option<String>,
    /// Nobody measured this: it was computed or invented, for a test or to try a new look.
    pub made_up: bool,
    pub page: PageSize,
    pub machine: Option<Machine>,
    pub target: Option<Target>,
    pub engine: Option<About>,
    /// A source that is not listed is off.
    pub sources: Vec<(Source, SourceState)>,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Machine {
    pub kernel: String,
    pub processor: String,
    /// All memory that is installed.
    pub memory_bytes: u64,
    /// The part of it that is set aside for the GPU and that Linux cannot use.
    pub gpu_bytes: u64,
}

/// The process that is observed.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Target {
    pub program: String,
    pub pid: u32,
}

/// The engine in it, and how it was started.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct About {
    pub name: String,
    pub version: String,
    /// The value stands only beside options that cannot hold anything private.
    pub options: Vec<(String, Option<String>)>,
}

/// A way of observing something.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Source {
    /// Passes and the work list: which tensors are used.
    Tensors,
    /// Which experts are used.
    Experts,
    /// What is in RAM.
    Ram,
    /// What is read from the disk and dropped again.
    Disk,
    /// Which memory the processor touched.
    Touched,
    /// The words that go into each pass. Off unless somebody asks for it, because it is somebody's
    /// text.
    Text,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum SourceState {
    Working,
    /// It could work and was not asked for.
    Off,
    Missing(Reason),
}

/// Why something is not known.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Reason {
    NeedsRoot,
    /// The kernel has no such interface.
    KernelLacks(String),
    /// The kernel has this and refused it.
    KernelRefused(String),
    /// The engine has no such function.
    EngineLacks(String),
    /// The engine's structures are not the known ones, as this check found.
    UnknownLayout(String),
    /// The engine reads the model from this file, and the file is none of those that the model was
    /// found in.
    OtherFile(String),
    /// The engine computes a model that is in none of the files that were found.
    NoFile,
    /// The file of the model cannot be read, for this reason.
    BadFile(String),
    ComputedOnGpu,
    /// Only the first so many tokens of a pass are followed.
    LongPass {
        followed: u32,
    },
    /// Records found no room and were dropped.
    Lost {
        records: u64,
    },
    /// The pass still runs, or nobody saw its end. So nobody knows how far it came.
    NotEnded,
    /// Which rows of a table were read is the text itself, so nobody writes it down.
    RowsAreText,
    /// The user has left it out.
    NotAsked,
}

/// Where the bytes that the engine reads for a tensor live.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Home {
    /// The model file, through the page cache.
    File,
    /// Ordinary memory, rearranged for faster computing.
    Converted,
    /// Ordinary memory, as in the file.
    Copied,
    Gpu,
    Unknown,
}

/// The engine's list of operations for a pass, as far as it reads the model.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct WorkList {
    /// Two different lists never have the same number. One that comes again keeps its number.
    pub list: ListNo,
    pub model: ModelNo,
    pub scheduler: SchedulerNo,
    /// One entry for each tensor and each way and place in which a pass reads it. A token table can
    /// stand here twice. What is not listed is not read.
    pub reads: Vec<Read>,
    /// The sets of experts that a pass chooses from, in the order in which the engine computes
    /// them.
    pub experts: Vec<ExpertProduct>,
    /// How many of the different tensors in `reads` have a record of the same name, type and size
    /// in the model file. One that is read in two ways counts once.
    pub matched: u32,
    /// The size of the engine's memory of the text so far.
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

/// Where the engine keeps tensors of a model that is loaded. Somebody has seen that in its memory,
/// without a pass, so nobody knows yet how it reads them, or whether it ever does. For a tensor that a
/// work list names after the model was loaded, only the list counts, whichever came first.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Placed {
    pub model: ModelNo,
    pub at: Time,
    /// One entry for each place, so a tensor can stand here twice. This replaces what was told of the
    /// same tensors before.
    pub tensors: Vec<(TensorNo, Home)>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ExpertProduct {
    /// Any tensor of the set.
    pub tensor: TensorNo,
    /// 0 when nobody knows it.
    pub used_per_token: u32,
}

/// Pages that lie side by side, and the size of the units in which the kernel keeps them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PageRun {
    pub file: FileNo,
    pub pages: PageRange,
    /// A unit has two to the power of this many pages, and starts at a multiple of its size.
    pub unit: u8,
}

/// The answer of a query: everything of this model that is in RAM at this moment. What is not
/// listed is not in RAM. For a copy this holds only when a work list or [`Placed`] had named it before.
///
/// Which rows of a table were read is the text itself. So the pages that lie wholly in a table, or in a
/// tensor that no list has named yet and that could be one, are not listed, here and in [`DiskPeriod`].
/// Only their bytes are counted. A page that holds bytes of a neighbour as well is listed.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct InRam {
    pub model: ModelNo,
    pub at: Time,
    pub pages: Vec<PageRun>,
    pub copies: Vec<Copied>,
    pub tables: Vec<TableBytes>,
}

/// Bytes of a copy in ordinary memory that are in RAM, counted from the start of the tensor. A copy
/// keeps the order of its experts, and the slice of each has the same size as in the file. Of a copy
/// of a table only the number of bytes is told, as if they lay at its start.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Copied {
    pub tensor: TensorNo,
    pub start: u64,
    pub end: u64,
}

/// How many bytes lie in the pages of a table that are in RAM and are not listed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TableBytes {
    pub tensor: TensorNo,
    pub bytes: u64,
}

/// A compute call that is a pass through the model.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PassBegan {
    pub call: CallNo,
    pub at: Time,
    pub list: ListNo,
    pub tokens: u32,
    /// How many of them ask for a score. In a pass that generates an answer it is all of them.
    pub outputs: u32,
}

/// The same call returned. A pass that an error ended never reports this, and a report can be lost.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PassEnded {
    pub call: CallNo,
    pub took_ns: u64,
    /// One entry for each entry of the work list's `experts`.
    pub experts: Vec<ChosenExperts>,
    /// One entry for each table that the work list reads by row.
    pub rows: Vec<TableRows>,
    /// The words that went into the pass. None when they are not known, also while the source of the
    /// text works.
    pub text: Option<String>,
}

/// How many rows of a table were looked up.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TableRows {
    pub tensor: TensorNo,
    pub rows: u64,
}

/// The experts of one set that a pass used.
#[derive(Clone, PartialEq, Eq, Default, Debug)]
pub struct ChosenExperts {
    /// In ascending order, each once. Empty when the product had nothing to do.
    pub seen: Vec<u32>,
    /// Why others may have been used as well. None when `seen` is all of them.
    pub missing: Option<Reason>,
}

/// What the page cache did with the model's files for some time. Every period of a pass is reported,
/// also when nothing happened in it: without a report, nobody knows what the pass read.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DiskPeriod {
    pub model: ModelNo,
    /// All passes that ran in this time. Empty between two passes.
    pub calls: Vec<CallNo>,
    /// When the period ended.
    pub at: Time,
    /// Pages that were added.
    pub read: Vec<PageRun>,
    /// Pages whose removal was the last thing that happened to them. A page can stand in both
    /// lists.
    pub gone: Vec<PageRun>,
    pub tables: Vec<TableTraffic>,
    /// What was read of the model on top of `read` and `tables`. A page that came, was dropped and
    /// came again within the period stands in them once, so nobody knows which ones these are.
    pub again_bytes: u64,
    /// What the engine itself read meanwhile that was not from the files of a model: from swap, or
    /// from another file.
    pub other_bytes: u64,
    /// Some of it may have been read for something else than these passes: for another program, or for
    /// a pass that nobody knows, because its records were lost or its list fits no model.
    pub uncertain: bool,
}

/// The same for the pages of a table that are not listed. What was in RAM before, plus the bytes
/// read, less the bytes gone, is in RAM afterwards. So a page that was dropped and read again counts
/// in both numbers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TableTraffic {
    pub tensor: TensorNo,
    pub read_bytes: u64,
    pub gone_bytes: u64,
}

/// The counters of the target, since it started. Once a second.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Alive {
    pub at: Time,
    pub cpu_ns: u64,
    /// What the target itself caused to be read from any disk.
    pub read_bytes: u64,
    pub swap_bytes: u64,
}
