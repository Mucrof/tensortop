//! The header of one GGUF file: its settings, and what it says of its tensors.
//!
//! What an engine refuses is accepted here as long as nobody can misunderstand it: gaps between
//! tensors, tensors in another order than the list, bytes behind the last one.

use std::io::{Read, Seek};

use crate::error::shown;
use crate::input::Input;
use crate::settings::{LEAST_SETTING_BYTES, LONGEST_NAME_BYTES, Settings};
use crate::tensor_type::rows;
use crate::{Error, FileNo, TableEntry, TensorType};

pub(crate) struct Header {
    pub settings: Settings,
    /// In the order of their place in the file, which has number 0 here.
    pub tensors: Vec<TableEntry>,
}

/// The length of the name, the number of dimensions, the type and the place.
const LEAST_TENSOR_BYTES: u64 = 8 + 4 + 4 + 8;

/// How many tensors a file lists, and how many settings stand before them.
pub(crate) struct Counts {
    pub tensors: u64,
    pub settings: u64,
}

/// Reads the beginning of a file. The settings follow.
pub(crate) fn begin<R: Read + Seek>(input: &mut Input<R>) -> Result<Counts, Error> {
    check_version(input)?;
    let tensors = input.count("tensors", LEAST_TENSOR_BYTES)?;
    check_count(tensors)?;
    let settings = input.count("settings", LEAST_SETTING_BYTES)?;
    Ok(Counts { tensors, settings })
}

/// Reads the header of a file of this size.
// ENGINE(llama.cpp b13710): ggml/src/gguf.cpp gguf_init_from_reader
pub(crate) fn read<R: Read + Seek>(from: R, size_bytes: u64) -> Result<Header, Error> {
    let mut input = Input::new(from, size_bytes);
    let Counts { tensors, settings } = begin(&mut input)?;
    let settings = Settings::read(&mut input, settings)?;
    let mut listed = Vec::new();
    for _ in 0..tensors {
        listed.push(Listed::read(&mut input)?);
    }
    let tensors = place(listed, data_start(&settings, input.position())?, size_bytes)?;
    Ok(Header { settings, tensors })
}

/// Bounds the memory that a file made for it could take. An engine allows 512 layers, and this is
/// more than a hundred tensors in each of them.
pub(crate) fn check_count(tensors: u64) -> Result<(), Error> {
    if tensors > 1 << 16 {
        return Err(Error::new(format!(
            "it lists {tensors} tensors, which is more than any engine can load"
        )));
    }
    Ok(())
}

fn check_version<R: Read + Seek>(input: &mut Input<R>) -> Result<(), Error> {
    let mut magic = [0; 4];
    if input.fill(&mut magic).is_err() || magic != *b"GGUF" {
        return Err(Error::new("it is no GGUF file"));
    }
    match input.u32()? {
        2 | 3 => Ok(()),
        // The numbers of such a file begin with their highest byte, so a small one looks huge here.
        swapped if swapped != 0 && swapped.trailing_zeros() >= 16 => Err(Error::new(
            "it was written for computers with the other order of bytes (big-endian)",
        )),
        old @ (0 | 1) => Err(Error::new(format!(
            "it has version {old} of the GGUF format, which is too old"
        ))),
        new => Err(Error::new(format!(
            "it has version {new} of the GGUF format, which is not known here"
        ))),
    }
}

/// Where the bytes of the tensors begin. Their offsets count from there.
fn data_start(settings: &Settings, header_end: u64) -> Result<u64, Error> {
    let alignment = settings.number("general.alignment")?.unwrap_or(32);
    Some(alignment)
        .filter(|alignment| alignment.is_power_of_two())
        .and_then(|alignment| header_end.checked_next_multiple_of(alignment))
        .ok_or_else(|| {
            Error::new(format!(
                "its general.alignment is {alignment}, and it has to be a power of two"
            ))
        })
}

/// What the list says of one tensor.
struct Listed {
    name: String,
    ty: TensorType,
    shape: Vec<u64>,
    /// Counted from the start of the data.
    offset_bytes: u64,
    /// None for a type that is not known.
    size_bytes: Option<u64>,
}

impl Listed {
    fn read<R: Read + Seek>(input: &mut Input<R>) -> Result<Listed, Error> {
        let name = input
            .text(LONGEST_NAME_BYTES)?
            .ok_or_else(|| Error::new("the name of a tensor is far too long"))?;
        let wrong = |what: String| Error::new(format!("the tensor {} {what}", shown(&name)));
        let dimensions = input.u32()?;
        if dimensions > 4 {
            return Err(wrong(format!(
                "has {dimensions} dimensions, and the format ends at 4"
            )));
        }
        let mut shape = Vec::new();
        for _ in 0..dimensions {
            let length = input.u64()?;
            if i64::try_from(length).is_err() {
                return Err(wrong("has a dimension with a negative length".to_owned()));
            }
            shape.push(length);
        }
        let ty = TensorType(input.u32()?);
        let offset_bytes = input.u64()?;
        let row = shape.first().copied().unwrap_or(1);
        let size_bytes = match ty.block() {
            _ if shape.contains(&0) => Some(0),
            None => None,
            Some(block) if !row.is_multiple_of(block.numbers) => {
                return Err(wrong(format!(
                    "has rows of {row} numbers, and {ty} stores them in blocks of {}",
                    block.numbers
                )));
            }
            Some(_) => Some(
                ty.size_bytes(&shape)
                    .ok_or_else(|| wrong("is larger than any file".to_owned()))?,
            ),
        };
        Ok(Listed {
            name,
            ty,
            shape,
            offset_bytes,
            size_bytes,
        })
    }
}

/// Finds the place of every tensor in the file, and sorts them by it.
fn place(listed: Vec<Listed>, data_start: u64, file_bytes: u64) -> Result<Vec<TableEntry>, Error> {
    let mut starts = Vec::new();
    for tensor in &listed {
        let start = data_start.checked_add(tensor.offset_bytes);
        starts.push(start.ok_or_else(|| {
            let name = shown(&tensor.name);
            Error::new(format!(
                "the tensor {name} begins beyond the end of any file"
            ))
        })?);
    }
    let mut sorted = starts.clone();
    sorted.sort_unstable();
    let mut tensors = Vec::new();
    for (tensor, start) in listed.into_iter().zip(starts) {
        let size_bytes = match tensor.size_bytes {
            Some(size_bytes) => size_bytes,
            None => {
                let next = sorted.partition_point(|other| *other <= start);
                let end = sorted.get(next).copied().unwrap_or(file_bytes);
                size_in(end.saturating_sub(start), &tensor.shape).ok_or_else(|| {
                    let name = shown(&tensor.name);
                    Error::new(format!("the file has no room for the tensor {name}"))
                })?
            }
        };
        tensors.push(TableEntry {
            name: tensor.name,
            ty: tensor.ty,
            shape: tensor.shape,
            file: FileNo(0),
            offset_bytes: start,
            size_bytes,
        });
    }
    // A tensor without bytes stands at the same place as the one behind it.
    tensors.sort_by_key(|tensor| (tensor.offset_bytes, tensor.size_bytes));
    Ok(tensors)
}

/// The size of a tensor whose type is not known. It fills the room up to the next one, except for
/// the few bytes that let the next one begin at a round number. All rows have the same size, so
/// these bytes are what is left over, unless the tensor has very few rows. None when there is not
/// even one byte for each row.
fn size_in(room_bytes: u64, shape: &[u64]) -> Option<u64> {
    let left_over = room_bytes.checked_rem(rows(shape)?)?;
    Some(room_bytes - left_over).filter(|size_bytes| *size_bytes > 0)
}
