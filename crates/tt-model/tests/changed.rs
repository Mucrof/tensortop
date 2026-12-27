//! Random changes to valid files and tables. The correct result for each of them is unknown, so the
//! tests only check that nothing panics and that every resulting model is consistent.

// The clippy option that allows unwrap in tests only covers functions marked `#[test]`, not their
// helper functions.
#![allow(clippy::unwrap_used)]

mod common;

use std::fs;
use std::path::{Path, PathBuf};

use common::{bytes, consistent};
use tt_fixtures::GeneratedModel;
use tt_model::{Error, FileIndex, Model, TensorTable, TensorType};

/// Number of random changes per model file, and per table.
const CHANGES: u32 = 100;

#[test]
fn randomly_changed_files_never_panic_or_give_inconsistent_models() {
    let directory = common::directory("changed");
    let mut random = Random(0x9e37_79b9_7f4a_7c15);
    let mut outcomes = Outcomes::default();
    for generated in common::models() {
        let directory = directory.join(&generated.label);
        fs::create_dir(&directory).unwrap();
        let parts = parts(generated, &directory);
        for part in &parts {
            part.write(&part.header);
        }
        for part in &parts {
            for _ in 0..CHANGES {
                part.write(&random.change(&part.header));
                outcomes.check(tt_model::open(&part.path));
                consistent::check_vocabulary(&part.path);
            }
            part.write(&part.header);
        }
    }
    outcomes.assert_both_outcomes_are_common();
}

/// A table from a recording hasn't been checked by the file parser.
#[test]
fn randomly_changed_tables_never_panic_or_give_inconsistent_models() {
    let mut random = Random(0xd1b5_4a32_d192_ed03);
    let mut outcomes = Outcomes::default();
    for generated in common::models() {
        let model = tt_model::open(&generated.files[0]).unwrap();
        for _ in 0..CHANGES {
            let mut table = model.table().clone();
            random.change_table(&mut table);
            outcomes.check(Model::new(table));
        }
    }
    outcomes.assert_both_outcomes_are_common();
}

/// Counts how many inputs were accepted as a model and how many were rejected with a reason.
#[derive(Default)]
struct Outcomes {
    models: u32,
    errors: u32,
}

impl Outcomes {
    fn check(&mut self, answer: Result<Model, Error>) {
        match answer {
            Ok(model) => {
                consistent::check(&model);
                self.models += 1;
            }
            Err(error) => {
                consistent::check_message(&error);
                self.errors += 1;
            }
        }
    }

    /// If almost all inputs had the same outcome, the changes would be too small or too large to
    /// be a useful test.
    fn assert_both_outcomes_are_common(&self) {
        assert!(self.models > 300, "only {} accepted", self.models);
        assert!(self.errors > 300, "only {} rejected", self.errors);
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

fn parts(generated: &GeneratedModel, directory: &Path) -> Vec<Part> {
    let read = |(number, file): (u32, &PathBuf)| {
        let mut header = fs::read(file).unwrap();
        let tensors = generated
            .tensors
            .iter()
            .filter(|tensor| tensor.file == number);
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
    (0..).zip(&generated.files).map(read).collect()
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
    fn edge_case(&mut self) -> u64 {
        let power = 1u64 << self.below(64);
        match self.below(4) {
            0 => power,
            1 => power - 1,
            2 => power.wrapping_neg(),
            _ => self.number() % 16,
        }
    }

    fn edge_case_u32(&mut self) -> u32 {
        u32::try_from(self.edge_case() & u64::from(u32::MAX)).unwrap()
    }

    fn change(&mut self, header: &[u8]) -> Vec<u8> {
        let mut bytes = header.to_vec();
        let at = self.below(bytes.len());
        let length = 1 + self.below(40);
        let end = (at + length).min(bytes.len());
        match self.below(6) {
            0 => bytes[at] ^= 1 << self.below(8),
            1 => {
                let border = self.edge_case().to_le_bytes();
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

    fn change_table(&mut self, table: &mut TensorTable) {
        let one = self.below(table.entries.len());
        let other = self.below(table.entries.len());
        let change = self.below(10);
        let other_name = table.entries[other].name.clone();
        let entry = &mut table.entries[one];
        match change {
            0 => {
                let index = self.below(entry.shape.len());
                entry.shape[index] = self.edge_case();
            }
            1 => entry.shape.push(self.edge_case()),
            2 => entry.shape.clear(),
            3 => entry.size_bytes = self.edge_case(),
            4 => entry.offset_bytes = self.edge_case(),
            5 => entry.ty = TensorType(self.edge_case_u32()),
            6 => entry.file = FileIndex(self.edge_case_u32()),
            7 => entry.name = other_name,
            8 => table.entries.swap(one, other),
            _ => table.experts_used = vec![self.edge_case_u32(); self.below(4)],
        }
    }
}
