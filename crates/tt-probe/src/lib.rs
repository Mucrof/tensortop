//! The programs in the kernel that see when an engine computes, which experts it uses, and what the
//! kernel reads of its files.
//!
//! They are written in C and stand in `src/bpf`. This crate loads them, puts them where it is told
//! to, and hands over what they send. It knows neither what the numbers mean nor where the
//! functions of an engine lie.

mod event;
mod load;
mod pages;
mod shared;

pub use event::{Event, Numbers, What};
pub use load::{
    Attached, Counts, Error, Events, Fields, Loaded, Program, Reader, Resets, Text, take_out, with,
};
pub use pages::{InFile, MappedFile, Pages, Table, Taken, Word};

/// The Rust side of the programs, written by the build.
#[allow(
    unsafe_code,
    unused_imports,
    dead_code,
    clippy::all,
    clippy::undocumented_unsafe_blocks,
    clippy::multiple_unsafe_ops_per_block,
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a generator writes it"
)]
mod programs {
    include!(concat!(env!("OUT_DIR"), "/engine.skel.rs"));
}
