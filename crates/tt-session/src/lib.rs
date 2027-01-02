//! State of a tracing session: what each pass of a running model used, where the bytes are, and
//! what was read from disk.
//!
//! Sources emit [`Observation`]s such as "a pass began" or "these pages were read". A [`Session`]
//! consumes them, whether they come from a live engine, a recording or a test, and answers queries
//! about any part of the model for any pass that it still keeps. Answers are plain data: byte
//! counts, pass numbers, times and reasons. Formatting and wording are up to the caller.

#![forbid(unsafe_code)]

mod accessed;
mod disk;
mod engine;
mod graph;
mod history;
mod intervals;
mod layout;
mod locations;
mod model_state;
mod numbers;
mod observation;
mod passes;
mod ram;
pub mod recording;
mod run_usage;
mod session;
mod stats;
mod usage;

pub use observation::{
    Access, AccessedWindow, CallId, ComputeGraph, ContextId, CopyRange, DiskInterval, EngineInfo,
    ExpertMask, ExpertSelection, FoundLocations, GraphId, Location, Machine, ModelId, Observation,
    PageRun, PassBegan, PassEnded, PieceList, ProcessCounters, RamSnapshot, Read, Reason, Source,
    SourceState, Start, TableBytes, TableRows, TableTraffic, Target, Time, UncheckedReason,
    UsedExperts,
};
pub use run_usage::RunUsage;
pub use session::{
    InvalidObservation, MAX_GRAPH_ENTRIES, MAX_UNLOADED_MODELS, ModelView, PassRange, Session,
    graph_entries,
};
pub use stats::{
    Accessed, Amount, BytesByLocation, BytesRead, CacheLookups, DiskActivity, Engine, EngineState,
    GraphMatch, LoadState, Pass, PassEnd, PassKind, PassNumber, PredictedReads, Residency, Stats,
    UnattributedReads, Usage, UseCount, WindowSize, WorkingSet,
};
