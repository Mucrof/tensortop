//! Everything that is learned from a running engine: which passes it computes, which tensors and
//! experts they use, and where these are.
//!
//! This is the only crate that interprets the memory of an engine. It hands over observations.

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
