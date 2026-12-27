//! What is known about a running model, pass by pass.
//!
//! Sources report observations: a pass began, these pages were read. The [`Session`] takes them in,
//! whether they come from a running engine, a recording or a test, and answers questions about any
//! part of the model and any pass that it still keeps. An answer is an amount, a count, a pass, a
//! time or a reason. How it looks and which words describe it is decided elsewhere.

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
