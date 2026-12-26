//! What is observed about a running model, pass by pass, and recordings of it.
//!
//! Sources report observations: a pass began, these pages were read. They come from a running
//! engine, from a recording or from a test, and look the same.

#![forbid(unsafe_code)]

mod observation;
pub mod recording;

pub use observation::{
    About, Alive, CallNo, ChosenExperts, Copied, DiskPeriod, ExpertProduct, Home, How, InRam,
    ListNo, Machine, ModelNo, Observation, PageRun, PassBegan, PassEnded, Read, Reason,
    SchedulerNo, Source, SourceState, Start, TableBytes, TableRows, TableTraffic, Target, Time,
    WorkList,
};
