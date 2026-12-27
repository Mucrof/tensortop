//! Byte ranges, and the numbers of files, tensors and expert sets. Each kind of number has its own
//! type, so that they can't be mixed up.

/// Number of a file in a model. Always 0 if the model isn't split.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct FileIndex(pub u32);

/// Number of a tensor: its index in `Model::tensors`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct TensorId(pub u32);

/// Number of an expert set: its index in `Model::expert_sets`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct SetId(pub u32);

/// Range of bytes in a file. `end` is exclusive.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ByteRange {
    pub file: FileIndex,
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
