//! The tensor table of a model. It comes from the model files or from a recording.

use crate::error::shown;
use crate::{ByteRange, Error, FileNo, TensorType};

/// A file of a model.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ModelFile {
    /// File name without the directory. A full path can contain private information, such as the
    /// user name.
    pub name: String,
    pub size_bytes: u64,
}

/// Name, type, shape and location of a tensor.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct TableEntry {
    pub name: String,
    pub ty: TensorType,
    /// Dimensions in ggml's order: the length of a row is first. In a stacked expert tensor, the
    /// number of experts is last.
    pub shape: Vec<u64>,
    pub file: FileNo,
    /// Relative to the start of the file, unlike the offsets in the file itself.
    pub offset_bytes: u64,
    pub size_bytes: u64,
}

/// Everything that is needed to build a [`Model`](crate::Model). Recordings contain it too, so that
/// the model can be rebuilt without its files.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Table {
    pub name: String,
    pub architecture: String,
    pub files: Vec<ModelFile>,
    /// Tensors in file order. A [`TensorNo`](crate::TensorNo) is an index into this list.
    pub entries: Vec<TableEntry>,
    /// Number of experts selected per token: either one number for all layers or one per layer.
    /// Empty if the file doesn't specify it.
    pub experts_used: Vec<u32>,
    /// The same for the value experts that a few models have in the attention.
    pub value_experts_used: Vec<u32>,
}

impl Table {
    /// Returns the byte range of every tensor.
    ///
    /// Fails if a tensor is outside its file, if tensors overlap, or if they are not in file order.
    /// It also checks that the total file size doesn't overflow, so sums of tensor sizes can't
    /// either.
    pub(crate) fn places(&self) -> Result<Vec<ByteRange>, Error> {
        if self
            .files
            .iter()
            .try_fold(0u64, |sum, file| sum.checked_add(file.size_bytes))
            .is_none()
        {
            return Err(Error::new("the files are too large"));
        }
        let mut places: Vec<ByteRange> = Vec::with_capacity(self.entries.len());
        let mut before: Option<(&TableEntry, ByteRange)> = None;
        for entry in &self.entries {
            let place = self.place(entry)?;
            if let Some((other, earlier)) = before {
                if (place.file, place.start) < (earlier.file, earlier.start) {
                    return Err(Error::new(format!(
                        "tensor {} comes after {} in the tensor list, but not in the files",
                        shown(&entry.name),
                        shown(&other.name)
                    )));
                }
                if place.file == earlier.file && place.start < earlier.end {
                    return Err(Error::new(format!(
                        "tensors {} and {} overlap",
                        shown(&other.name),
                        shown(&entry.name)
                    )));
                }
            }
            places.push(place);
            before = Some((entry, place));
        }
        Ok(places)
    }

    fn place(&self, entry: &TableEntry) -> Result<ByteRange, Error> {
        let wrong = |what: &str| Error::new(format!("tensor {} {what}", shown(&entry.name)));
        let file = usize::try_from(entry.file.0)
            .ok()
            .and_then(|file| self.files.get(file))
            .ok_or_else(|| wrong("is in an unknown file"))?;
        let end = entry
            .offset_bytes
            .checked_add(entry.size_bytes)
            .filter(|end| *end <= file.size_bytes)
            .ok_or_else(|| match self.files.len() {
                1 => wrong("extends past the end of the file"),
                _ => {
                    let part = shown(&file.name);
                    wrong(&format!("extends past the end of part {part}"))
                }
            })?;
        Ok(ByteRange {
            file: entry.file,
            start: entry.offset_bytes,
            end,
        })
    }
}
