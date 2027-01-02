//! Types returned by the queries of a [`Session`](crate::Session).

use crate::{CallId, Location, ModelId, Reason, Time};

/// Number of a pass, counted from 1 for each context of a model.
///
/// Only the passes of a model's main context count. All other contexts are assumed to propose
/// tokens for it, as a multi-token prediction head does. Their draft passes are a part of the next
/// pass that counts: queries about what a pass used or read from disk include them.
///
/// An encoder for images or audio has no draft passes, so all of its passes count.
///
/// If the engine creates a new context for the same model and abandons the old one, the new one
/// becomes the main context. From then on, all of its passes count and those of the old one don't.
/// This happens
///
/// - with its first pass since the main context's last one if it reads more of the model,
/// - with its second one if it reads the same amount, because two contexts can also take turns,
/// - with its 65th one if it reads less, because there are never that many draft passes in a row.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct PassNumber(pub u64);

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum PassKind {
    /// Every token requests logits, as in text generation. Or a draft model processes the tokens that
    /// the main model has just generated or checked, for which it requests a single output.
    Generating,
    /// Processes a prompt. This includes a pass with only the last token of a longer prompt.
    Prompt,
    /// An encoder computes the embeddings of one or more images. The text model then processes them
    /// in separate passes, as a part of the prompt.
    Image,
    /// The same for audio.
    Audio,
    /// A model in the same file as the encoders generates audio, for example speech. Its input is the
    /// output of the text model.
    AudioOutput,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum PassEnd {
    /// Still running, as far as we know.
    Running,
    Completed {
        /// `None` if unknown, see [`PassEnded::duration_ns`](crate::PassEnded::duration_ns).
        ns: Option<u64>,
    },
    /// Over, but its end was never reported: either the pass failed or the event was lost. A pass
    /// is known to be over once the next one begins, its model is unloaded or loaded again, or the
    /// engine exits or is inactive for a few seconds.
    Missing,
}

/// General information about a pass. The times, the tokens and the text don't include its draft
/// passes.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Pass {
    pub number: PassNumber,
    pub call: CallId,
    pub model: ModelId,
    pub kind: PassKind,
    pub began: Time,
    pub end: PassEnd,
    pub tokens: u32,
    pub outputs: u32,
    /// Number of draft passes that began since the previous pass, which is the last one on the same
    /// context or on the main context at that time. Also counts the passes of a draft model,
    /// although they aren't a part of this pass. 0 for a pass of a draft model or an encoder.
    pub draft_passes: u32,
    /// Other passes that share an interval with this one, so their disk reads can't be told apart.
    pub disk_shared_with: Vec<PassNumber>,
    pub text: Option<String>,
}

/// An amount that is either exact or a lower bound.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Amount {
    Exactly(u64),
    AtLeast(u64),
}

impl Amount {
    /// Returns a lower bound if `may_be_more` is set, and an exact amount otherwise.
    pub(crate) fn new(bytes: u64, may_be_more: bool) -> Amount {
        match may_be_more {
            true => Amount::AtLeast(bytes),
            false => Amount::Exactly(bytes),
        }
    }

    pub fn bytes(self) -> u64 {
        match self {
            Amount::Exactly(bytes) | Amount::AtLeast(bytes) => bytes,
        }
    }
}

impl Default for Amount {
    fn default() -> Amount {
        Amount::Exactly(0)
    }
}

/// Bytes that the engine reads from one location, by whether they are in RAM. GPU buffers count as
/// in RAM. If the location is unknown, so is the answer.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct Residency {
    pub in_ram_bytes: u64,
    pub not_in_ram_bytes: u64,
    pub unknown_bytes: u64,
}

impl Residency {
    pub fn bytes(&self) -> u64 {
        self.in_ram_bytes + self.not_in_ram_bytes + self.unknown_bytes
    }
}

/// Bytes per location. A tensor that the engine reads from two locations counts in both.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct BytesByLocation {
    pub file: Residency,
    pub repacked: Residency,
    pub copied: Residency,
    pub gpu: Residency,
    pub unknown: Residency,
    /// Bytes that only count under `file` because the location of their tensors is still unknown.
    pub assumed_file_bytes: u64,
    /// Bytes of tensors whose location is only known from a memory search. No graph has named them
    /// yet, so it's unknown whether the engine reads them at all.
    pub scan_only_bytes: u64,
}

impl BytesByLocation {
    pub fn all(&self) -> [(Location, Residency); 5] {
        [
            (Location::File, self.file),
            (Location::Repacked, self.repacked),
            (Location::Copied, self.copied),
            (Location::Gpu, self.gpu),
            (Location::Unknown, self.unknown),
        ]
    }
}

/// What a pass found in the engine's expert cache when it looked up its experts. An expert that the
/// pass looked up twice counts once, with the result of the first lookup.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct CacheLookups {
    /// Number of queried experts in the layers that look them up.
    pub experts: u64,
    /// How many of them the pass used.
    pub used: u64,
    /// How many of the used ones were in the cache.
    pub hits: u64,
    /// Number and size of all that were in the cache, used or not.
    pub cached: u64,
    pub cached_bytes: u64,
}

/// Whether a pass used something, that is, whether the engine ran an operation that reads it. This
/// follows from the compute graph and the end event of the pass, and from those of its draft
/// passes. Without an end event, a pass may have used anything in its graph.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Usage {
    No,
    /// Contains the number of bytes read, each counted once. Rows of an embedding table are
    /// included, although it isn't reported which rows they were. The size can be known even if the
    /// expert numbers aren't: a pass over a single token uses a fixed number of experts, and all of
    /// them have the same size.
    Yes(Amount),
    Unknown(Reason),
}

/// Bytes of the model file that were read from disk or evicted.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct DiskActivity {
    /// Bytes that were read in two intervals count twice, but bytes that were read twice within one
    /// interval count once. The total that a pass read of the model is therefore the sum over all
    /// pieces, plus the `reread_bytes` of [`UnattributedReads`].
    pub read_bytes: u64,
    /// How many of these bytes were used from the file by the pass, by one of its draft passes, or by
    /// another pass that ran in one of its intervals. Doesn't include experts that the engine found in
    /// its expert cache. For an embedding table, this is at most the size of the rows that were looked
    /// up. It's a lower bound if one of the passes has no end event, or if the experts or rows that it
    /// used aren't all known.
    pub used: Amount,
    pub evicted_bytes: u64,
    /// Some of the data may have been read for something else, or come from ZFS's own cache. See
    /// [`DiskInterval::uncertain`](crate::DiskInterval::uncertain).
    pub uncertain: bool,
    /// The numbers can still grow, because a pass or one of its draft passes is running, or because
    /// its last interval hasn't been reported yet. A long pass spans several intervals, and the last
    /// one is reported after the pass has ended. If it's unknown when the pass ended, this is set
    /// until an interval without this pass is reported. Also set if only a part of the pass has an
    /// interval, and never for the time between two passes.
    pub is_partial: bool,
}

/// Disk reads that can't be assigned to a piece of the model. They belong to a pass and those that
/// share its intervals, or to the time between two passes.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct UnattributedReads {
    /// Size of the model's pages that were evicted and read again within one interval. Every read
    /// after the first one counts here. It's unknown which pages these were.
    pub reread_bytes: u64,
    /// Bytes that the engine itself read from other places, such as swap or another file.
    pub other_bytes: u64,
    /// The numbers can still grow, as in [`DiskActivity`].
    pub is_partial: bool,
}

/// Bytes that were read from disk within some time.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct BytesRead {
    /// Bytes of the model. A page that was read twice counts twice.
    pub model: u64,
    /// Bytes that the engine itself read from other places, such as swap or another file.
    pub other: u64,
}

/// What the CPU accessed in the latest time window, according to the accessed bits. A tensor or
/// expert is checked with a single page, so all of its bytes count the same.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct Accessed {
    pub start: Time,
    pub end: Time,
    pub accessed_bytes: u64,
    /// Bytes to which no access was seen. They may have been used anyway, see
    /// [`AccessedWindow`](crate::AccessedWindow).
    pub not_seen_bytes: u64,
    /// The part of them to which no window since the load has shown an access, not even a possible
    /// one. The engine may read a copy of these. The experts of a set count together, because an
    /// engine that never reads some experts is normal. An eviction doesn't count as a possible
    /// access.
    pub never_seen_bytes: u64,
    /// Bytes of embedding tables, which are never checked. The following fields also contain bytes
    /// for which it's unknown whether they were accessed, see
    /// [`UncheckedReason`](crate::UncheckedReason).
    pub table_bytes: u64,
    pub shared_bytes: u64,
    /// Contains those with [`RemovedEntry`](crate::UncheckedReason::RemovedEntry).
    pub changed_bytes: u64,
    pub not_mapped_bytes: u64,
}

/// Everything about a set of pieces of the model, as of one pass.
///
/// For an embedding table, it's never reported which rows were used, are in RAM or were read from
/// disk. A query for some of its rows returns "unknown", unless the answer is the same for all
/// rows.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Stats {
    pub size_bytes: u64,
    pub locations: BytesByLocation,
    /// The same, but experts that were in the engine's expert cache when this pass looked up its
    /// experts count as in GPU memory. Equal to `locations` if there is no such cache, or if its
    /// content is unknown.
    pub locations_with_cache: BytesByLocation,
    /// Bytes of the file that are in RAM although the engine reads a copy instead. A lower bound if
    /// it's unknown for some of them whether they are in RAM or where the engine reads them.
    pub unused_cache: Amount,
    /// Whether this pass used any of the pieces. `No` if there hasn't been a pass yet.
    pub used: Usage,
    /// What this pass read from disk, summed over all of its reported intervals. `None` if no
    /// interval was reported, because then the disk reads are unknown.
    pub disk: Option<DiskActivity>,
    /// The latest pass, up to and including this one, that is known to have used any of the pieces.
    /// Passes that are no longer kept don't count.
    pub last_use: Option<PassNumber>,
}

/// How well the compute graph of a pass matches the model file.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct GraphMatch {
    /// Number of distinct tensors that the pass reads.
    pub tensors: u32,
    /// How many of them the model file contains with the same name, type and size.
    pub matched: u32,
}

/// How many passes of a run used any of the queried pieces.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct UseCount {
    pub used: u32,
    /// Number of further passes that may have used them.
    pub unknown: u32,
}

/// The bytes used by at least one pass of a run.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct WorkingSet {
    /// Rows of an embedding table are counted as if no row was looked up twice.
    pub used: Amount,
    /// The same without what the passes read from GPU memory.
    pub used_without_gpu: Amount,
    /// RAM needed to keep these bytes resident, not counting GPU memory: the total size of the
    /// folios that contain used bytes of the file, plus the used bytes at other locations. A page
    /// counts with the folio size that was last seen for it, and never twice. For embedding tables,
    /// and for tensors whose pages aren't listed yet, the folio sizes are unknown, so only the used
    /// bytes count. `None` if no folio size is known at all. A lower bound if `used_without_gpu` is
    /// one.
    pub need_bytes: Option<u64>,
}

/// Size of the working set for one window length.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct WindowSize {
    /// Number of consecutive passes in the window.
    pub passes: u32,
    /// Median over all positions of the window in a run of passes.
    pub median_bytes: u64,
    /// Maximum over the same positions.
    pub max_bytes: u64,
}

/// How much a run of passes would read from disk with a page cache of a certain size.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PredictedReads {
    pub cache_bytes: u64,
    /// Number of passes that began with a full cache. Only these count, because it's unknown what
    /// was in the cache before the run. 0 if the run uses less than fits into the cache.
    pub passes: u32,
    /// What these passes read together.
    pub read_bytes: u64,
}

/// Whether a model is loaded.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum LoadState {
    /// The engine is loading the model.
    Loading,
    Loaded,
    /// The engine has unloaded the model. What was observed about it can still be queried.
    Unloaded,
}

/// What the engine is doing.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum EngineState {
    /// A model is loaded, but no pass has begun since.
    Waiting,
    /// A pass began within the last few seconds.
    Live,
    /// A pass has been running for more than a few seconds, and the process uses the CPU, the disk
    /// or a GPU.
    Working,
    /// The same for a pass that encodes an image or audio.
    Encoding,
    /// The last pass is over, and no new one has begun for a few seconds. If its end was missed,
    /// the pass counts as over once the process has been inactive for a few seconds.
    Idle,
    /// The process has been using the CPU for a few seconds without starting a pass.
    NoPasses,
    /// No model is loaded as far as we know, and the process is inactive.
    NoModel,
    /// A model is being loaded, and no pass of another model is running.
    Loading,
    Ended,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Engine {
    pub state: EngineState,
    /// When this state began. It takes a few seconds to detect that an engine is idle, but this is
    /// the end of its last pass.
    pub since: Time,
    /// Time of the latest observation.
    pub now: Time,
    /// How much of the process is swapped out according to its latest counters. `None` before the
    /// first sample.
    pub swap_bytes: Option<u64>,
}
