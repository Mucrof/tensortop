//! State of a tracing session: what each pass of a running model used, where the bytes are, and
//! what was read from disk.
//!
//! Sources emit [`Observation`]s such as "a pass began" or "these pages were read". A [`Session`]
//! consumes them, whether they come from a live engine, a recording or a test, and answers queries
//! about any part of the model for any pass that it still keeps. Answers are plain data: byte
//! counts, pass numbers, times and reasons. Formatting and wording are up to the caller.

#![forbid(unsafe_code)]

mod disk;
mod engine;
mod facts;
mod homes;
mod list;
mod loaded;
mod numbers;
mod observation;
mod passes;
mod past;
mod periods;
mod places;
mod ram;
pub mod recording;
mod session;
mod used;

pub use facts::{
    Amount, AtHome, Engine, EngineState, Facts, FromDisk, Homes, Matched, OfNoPiece, Pass, PassEnd,
    PassKind, PassNo, Presence, Use, Uses, WorkingSet,
};
pub use observation::{
    About, Alive, CallNo, ChosenExperts, Copied, DiskPeriod, ExpertProduct, Home, How, InRam,
    ListNo, Machine, ModelNo, Observation, PageRun, PassBegan, PassEnded, Placed, Read, Reason,
    SchedulerNo, Source, SourceState, Start, TableBytes, TableRows, TableTraffic, Target, Time,
    WorkList,
};
pub use session::{After, Contradiction, MOST_GONE, Run, Session};
