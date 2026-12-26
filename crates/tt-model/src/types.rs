//! Numbers with a meaning. Each has a type of its own, because the number of a file, a tensor and a
//! set of experts are easily taken for each other.

/// One file of a model. A model in a single file has only number 0.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct FileNo(pub u32);

/// One tensor of a model: its place in `Model::tensors`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct TensorNo(pub u32);

/// One set of experts of a model: its place in `Model::expert_sets`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct SetNo(pub u32);

/// Bytes of one file, from `start` up to, but not including, `end`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ByteRange {
    pub file: FileNo,
    pub start: u64,
    pub end: u64,
}

impl ByteRange {
    pub fn len_bytes(&self) -> u64 {
        self.end.saturating_sub(self.start)
    }

    pub fn is_empty(&self) -> bool {
        self.end <= self.start
    }
}
