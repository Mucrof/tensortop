//! Entry points for the fuzz targets, which can't use the private modules of this crate. `cargo fuzz`
//! compiles everything with `--cfg fuzzing`. Other builds don't contain this module.
//!
//! The fuzzer plays the role of the engine: the readers get its own process ID and addresses in a
//! buffer.

// This is test code, but `clippy.toml` only allows `unwrap` with `cfg(test)`.
#![allow(clippy::unwrap_used)]

mod engine;
mod library;

use std::cell::RefCell;

pub use engine::{MODEL, trace_engine};
pub use library::{library, read_library};

use crate::memory::{Address, Process};

/// Memory of the fuzzer that plays the role of the engine's memory. The readers access it through
/// system calls, so it can change in the meantime.
struct EngineMemory(RefCell<Vec<u8>>);

impl EngineMemory {
    fn new(bytes: Vec<u8>) -> EngineMemory {
        EngineMemory(RefCell::new(bytes))
    }

    fn address(&self, at: usize) -> Address {
        Address((self.0.borrow().as_ptr().addr() + at) as u64)
    }

    /// Overwrites a part of the memory. Bytes that don't fit are ignored.
    fn write(&self, at: usize, bytes: &[u8]) {
        let mut memory = self.0.borrow_mut();
        let target = memory.get_mut(at..).unwrap_or_default();
        target
            .iter_mut()
            .zip(bytes)
            .for_each(|(old, new)| *old = *new);
    }

    /// Returns a line of `/proc/PID/maps` for a part of this memory. `rest` is the end of the line,
    /// from the permissions on.
    fn mapping(&self, from: usize, to: usize, rest: &str) -> String {
        format!(
            "{:x}-{:x} {rest}\n",
            self.address(from).0,
            self.address(to).0
        )
    }
}

fn this_process() -> Process {
    Process(i32::try_from(std::process::id()).unwrap())
}

/// Converts an index or an offset to the type that the engine's memory uses.
fn as_u64(number: usize) -> u64 {
    u64::try_from(number).unwrap_or(u64::MAX)
}
