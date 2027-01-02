//! Attaches to a running llama.cpp process and reports its passes, the tensors and experts they
//! use, and where those tensors are located.
//!
//! This is the only crate that interprets the engine's memory. Results are emitted as
//! [`Observation`](tt_session::Observation)s.

mod access_tracker;
mod accessed;
mod accessor;
mod allocations;
mod buffer;
mod calls;
mod counters;
mod doctor;
mod engine;
mod engine_search;
mod error;
mod expert_cache;
mod expert_probe;
mod files;
mod find;
#[cfg(fuzzing)]
pub mod fuzzing;
mod ggml;
mod graph;
mod image;
mod info;
mod launch;
mod llamafile;
mod load_state;
mod memory;
mod merged;
mod model_search;
mod page_cache;
mod probe_location;
mod query;
mod ram;
mod raw_struct;
mod reporter;
mod search;
mod speech_part;
mod system;
mod trace;

pub use doctor::{RunningEngine, SourceTests, engines, is_root, test_sources};
pub use engine::Engine;
pub use engine_search::{EngineSearch, IdleReason};
pub use error::Error;
pub use find::{FoundProcess, find_engines};
pub use launch::{EngineExit, LaunchedEngine, adopt_orphans};
pub use trace::StopSignal;
