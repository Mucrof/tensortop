//! What a model file states about itself. A recording keeps the same.

use crate::error::shown;
use crate::{ByteRange, Error, FileNo, TensorType};

/// One of the files that make up a model.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ModelFile {
    /// Without its directory, which can say something about its owner.
    pub name: String,
    pub size_bytes: u64,
}

/// One line of the tensor table, as a model file or a recording states it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct TableEntry {
    pub name: String,
    pub ty: TensorType,
    /// As stored: the length of a row comes first, and the number of experts, where there are any,
    /// last.
    pub shape: Vec<u64>,
    pub file: FileNo,
    /// Counted from the start of the file, not from the start of its data.
    pub offset_bytes: u64,
    pub size_bytes: u64,
}

/// Everything from which a [`Model`](crate::Model) is made. A model file and a recording give the
/// same table, and so the same model.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Table {
    pub name: String,
    pub architecture: String,
    pub files: Vec<ModelFile>,
    /// In the order of their place in the files. The number of a tensor is its place in this list.
    pub entries: Vec<TableEntry>,
    /// How many experts one token uses. One number holds for every layer, several stand for layer
    /// 0, 1, 2 and so on. Empty when the file does not say it.
    pub experts_used: Vec<u32>,
    /// The same for the second family of experts that a few models have inside the attention.
    pub value_experts_used: Vec<u32>,
}

impl Table {
    /// The bytes of every tensor, in the order of the entries. Fails when the table contradicts
    /// itself: a tensor outside of its file, two tensors that share a byte, tensors that are not in
    /// the order of the files. After this, no sum over tensors can overflow.
    pub(crate) fn places(&self) -> Result<Vec<ByteRange>, Error> {
        if u32::try_from(self.entries.len()).is_err() {
            return Err(Error::new("it lists too many tensors"));
        }
        if self
            .files
            .iter()
            .try_fold(0u64, |sum, file| sum.checked_add(file.size_bytes))
            .is_none()
        {
            return Err(Error::new("its files are larger than any disk"));
        }
        let mut places: Vec<ByteRange> = Vec::with_capacity(self.entries.len());
        let mut before: Option<(&TableEntry, ByteRange)> = None;
        for entry in &self.entries {
            let place = self.place(entry)?;
            if let Some((other, earlier)) = before {
                if (place.file, place.start) < (earlier.file, earlier.start) {
                    return Err(Error::new(format!(
                        "the tensor {} stands behind {} in the list, but not in the files",
                        shown(&entry.name),
                        shown(&other.name)
                    )));
                }
                if place.file == earlier.file && place.start < earlier.end {
                    return Err(Error::new(format!(
                        "the tensors {} and {} overlap",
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
        let wrong = |what: &str| Error::new(format!("the tensor {} {what}", shown(&entry.name)));
        let file = usize::try_from(entry.file.0)
            .ok()
            .and_then(|file| self.files.get(file))
            .ok_or_else(|| wrong("lies in a file that is not listed"))?;
        let end = entry
            .offset_bytes
            .checked_add(entry.size_bytes)
            .filter(|end| *end <= file.size_bytes)
            .ok_or_else(|| match self.files.len() {
                1 => wrong("reaches beyond the end of the file"),
                _ => {
                    let part = shown(&file.name);
                    wrong(&format!("reaches beyond the end of the part {part}"))
                }
            })?;
        Ok(ByteRange {
            file: entry.file,
            start: entry.offset_bytes,
            end,
        })
    }
}
