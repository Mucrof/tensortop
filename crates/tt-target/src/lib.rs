//! Attaches to a running llama.cpp process and reports its passes, the tensors and experts they
//! use, and where those tensors are located.
//!
//! This is the only crate that interprets the engine's memory. Results are emitted as
//! [`Observation`](tt_session::Observation)s.

mod about;
mod ask;
mod cache;
mod calls;
mod counters;
mod doctor;
mod engine;
mod error;
mod files;
mod find;
mod follow;
mod ggml;
mod image;
mod list;
mod memory;
mod next;
mod place;
mod presence;
mod ram;
mod record;
mod rows;
mod search;
mod story;
mod system;

pub use doctor::{Running, Trials, engines, is_root, trials};
pub use engine::Engine;
pub use error::Error;
pub use find::{Found, find};
pub use follow::Stop;
pub use next::{Next, Rest};
