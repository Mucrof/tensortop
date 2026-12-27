//! Random changes to valid files and tables. The correct result for each of them is unknown, so the
//! tests only check that nothing panics and that every resulting model is consistent.

// The clippy option that allows unwrap in tests only covers functions marked `#[test]`, not their
// helper functions.
#![allow(clippy::unwrap_used)]

mod common;

use std::fs;
use std::path::{Path, PathBuf};

use common::{bytes, consistent};
use tt_fixtures::Made;
use tt_model::{Error, FileNo, Model, Table, TensorType};

/// Number of random changes per model file, and per table.
const CHANGES: u32 = 100;

#[test]
fn randomly_changed_files_never_panic_or_give_inconsistent_models() {
    let directory = common::directory("changed");
    let mut random = Random(0x9e37_79b9_7f4a_7c15);
    let mut seen = Seen::default();
    for made in common::models() {
        let directory = directory.join(&made.label);
        fs::create_dir(&directory).unwrap();
        let parts = parts(made, &directory);
        for part in &parts {
            part.write(&part.header);
        }
        for part in &parts {
            for _ in 0..CHANGES {
                part.write(&random.change(&part.header));
                seen.check(tt_model::open(&part.path));
                consistent::check_words(&part.path);
            }
            part.write(&part.header);
        }
    }
    seen.assert_both_outcomes_are_common();
}

/// A table from a recording hasn't been checked by the file parser.
#[test]
fn randomly_changed_tables_never_panic_or_give_inconsistent_models() {
    let mut random = Random(0xd1b5_4a32_d192_ed03);
    let mut seen = Seen::default();
    for made in common::models() {
        let model = tt_model::open(&made.files[0]).unwrap();
        for _ in 0..CHANGES {
            let mut table = model.table().clone();
            random.change_table(&mut table);
            seen.check(Model::new(table));
        }
    }
    seen.assert_both_outcomes_are_common();
}

/// Counts how many inputs were accepted as a model and how many were rejected with a reason.
#[derive(Default)]
struct Seen {
    models: u32,
    reasons: u32,
}

impl Seen {
    fn check(&mut self, answer: Result<Model, Error>) {
        match answer {
            Ok(model) => {
                consistent::check(&model);
                self.models += 1;
            }
            Err(why) => {
                consistent::check_sentence(&why);
                self.reasons += 1;
            }
        }
    }

    /// If almost all inputs had the same outcome, the changes would be too small or too large to
    /// be a useful test.
    fn assert_both_outcomes_are_common(&self) {
        assert!(self.models > 300, "only {} accepted", self.models);
        assert!(self.reasons > 300, "only {} rejected", self.reasons);
    }
}

/// A model file, whose header gets changed.
struct Part {
    path: PathBuf,
    /// Everything before the data of the first tensor.
    header: Vec<u8>,
    data_bytes: u64,
}

impl Part {
    fn write(&self, header: &[u8]) {
        bytes::write_sparse(&self.path, header, self.data_bytes);
    }
}

fn parts(made: &Made, directory: &Path) -> Vec<Part> {
    let read = |(no, file): (u32, &PathBuf)| {
        let mut header = fs::read(file).unwrap();
        let tensors = made.tensors.iter().filter(|tensor| tensor.file == no);
        let end = tensors.map(|tensor| tensor.offset_bytes).min();
        let end = end.map_or(header.len(), |end| usize::try_from(end).unwrap());
        let data_bytes = u64::try_from(header.len() - end).unwrap();
        header.truncate(end);
        Part {
            path: directory.join(file.file_name().unwrap()),
            header,
            data_bytes,
        }
    };
    (0..).zip(&made.files).map(read).collect()
}

/// Pseudorandom number generator (xorshift) that returns the same numbers in every run.
struct Random(u64);

impl Random {
    fn number(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, end: usize) -> usize {
        usize::try_from(self.number() % u64::try_from(end).unwrap()).unwrap()
    }

    /// Returns a number that is likely to be an edge case: a power of two, one less than that, a
    /// negative power of two, or a small number.
    fn border(&mut self) -> u64 {
        let power = 1u64 << self.below(64);
        match self.below(4) {
            0 => power,
            1 => power - 1,
            2 => power.wrapping_neg(),
            _ => self.number() % 16,
        }
    }

    fn short_border(&mut self) -> u32 {
        u32::try_from(self.border() & u64::from(u32::MAX)).unwrap()
    }

    fn change(&mut self, header: &[u8]) -> Vec<u8> {
        let mut bytes = header.to_vec();
        let at = self.below(bytes.len());
        let length = 1 + self.below(40);
        let end = (at + length).min(bytes.len());
        match self.below(6) {
            0 => bytes[at] ^= 1 << self.below(8),
            1 => {
                let border = self.border().to_le_bytes();
                let width = [1, 2, 4, 8][self.below(4)].min(bytes.len() - at);
                bytes[at..at + width].copy_from_slice(&border[..width]);
            }
            2 => bytes.truncate(at),
            3 => drop(bytes.drain(at..end)),
            4 => {
                let twice = bytes[at..end].to_vec();
                bytes.splice(at..at, twice);
            }
            _ => {
                let other = self.below(bytes.len() - length);
                bytes.copy_within(other..other + (end - at), at);
            }
        }
        bytes
    }

    fn change_table(&mut self, table: &mut Table) {
        let one = self.below(table.entries.len());
        let other = self.below(table.entries.len());
        let change = self.below(10);
        let other_name = table.entries[other].name.clone();
        let entry = &mut table.entries[one];
        match change {
            0 => {
                let place = self.below(entry.shape.len());
                entry.shape[place] = self.border();
            }
            1 => entry.shape.push(self.border()),
            2 => entry.shape.clear(),
            3 => entry.size_bytes = self.border(),
            4 => entry.offset_bytes = self.border(),
            5 => entry.ty = TensorType(self.short_border()),
            6 => entry.file = FileNo(self.short_border()),
            7 => entry.name = other_name,
            8 => table.entries.swap(one, other),
            _ => table.experts_used = vec![self.short_border(); self.below(4)],
        }
    }
}
