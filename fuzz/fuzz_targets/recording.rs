//! Fuzzes the reader of recordings and the session. Each line of a damaged recording is passed to a
//! session, and then all queries are run. Nothing may panic, every observation must stay the same
//! when it's written and read again, and a short recording must not need much memory.
//!
//! Use `-max_len=32768`. Most fixture recordings are shorter, and the others are cut off.

#![no_main]

#[path = "../../crates/tt-session/tests/queries/mod.rs"]
mod queries;

mod memory;
mod mutator;
mod size;

use libfuzzer_sys::{fuzz_mutator, fuzz_target};
use tt_session::recording::{Reader, from_line, to_line};
use tt_session::{Observation, Session};

/// The zstd library isn't the subject of this test.
const ZSTD_MAGIC: [u8; 4] = [0x28, 0xb5, 0x2f, 0xfd];

/// Memory limits for the history. With the second one, old passes are dropped.
const HISTORY_BYTES: [usize; 2] = [usize::MAX, 20_000];

/// Memory that a recording may need: a fixed amount, which is mostly used for the answers, a multiple
/// of its length, and the state of the pages of every model. The last one is for files of the
/// maximum size.
const MAX_BYTES: usize = 8 << 20;
const MAX_BYTES_PER_BYTE: usize = 64;
const MAX_BYTES_PER_MODEL: usize = 5 << 20;

fuzz_mutator!(|data: &mut [u8], size: usize, max_size: usize, seed: u32| {
    mutator::mutate(data, size, max_size, seed)
});

fuzz_target!(|data: &[u8]| {
    if data.starts_with(&ZSTD_MAGIC) {
        return;
    }
    let before = memory::start_measurement();
    _ = Reader::new(data).unwrap().last();
    let history_bytes = HISTORY_BYTES[data.len() % 2];
    let (mut session, mut models) = (Session::new(history_bytes), 0);
    // Continue after a line with an error, although the reader stops there.
    for line in data.split(|byte| *byte == b'\n') {
        let line = std::str::from_utf8(line);
        let Some(observation) = line.ok().and_then(|line| from_line(line).ok().flatten()) else {
            continue;
        };
        let written = to_line(&observation);
        assert_eq!(
            from_line(&written).as_ref(),
            Ok(&Some(observation.clone())),
            "{written}"
        );
        match observation {
            Observation::Start(_) => session = Session::new(history_bytes),
            Observation::ModelFound { .. } => models += 1,
            _ => {}
        }
        _ = session.observe(observation);
    }
    if size::is_small(&session) {
        queries::run_queries(&session);
    }
    let needed = memory::peak_since(before);
    let allowed = MAX_BYTES + data.len() * MAX_BYTES_PER_BYTE + models * MAX_BYTES_PER_MODEL;
    assert!(
        needed <= allowed,
        "{} bytes needed {needed} bytes of memory",
        data.len()
    );
});
