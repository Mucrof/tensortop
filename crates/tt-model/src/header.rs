//! Parses the header of a GGUF file: its metadata and tensor infos.
//!
//! Gaps between tensors are accepted, and so are tensors that are stored in a different order than
//! listed. llama.cpp rejects both, but the location of every tensor is still unambiguous.

use std::io::{Read, Seek};

use crate::error::escape_name;
use crate::input::Input;
use crate::metadata::{MAX_STRING_BYTES, MIN_ENTRY_BYTES, Metadata, TRELLIS_KEY};
use crate::tensor_type::rows;
use crate::{Error, FileIndex, TableEntry, TensorType};

pub(crate) struct Header {
    pub metadata: Metadata,
    /// Sorted by offset. The file number is always 0, and `read::join` replaces it.
    pub tensors: Vec<TableEntry>,
}

/// Minimum size of a tensor info: name length, number of dimensions, type and offset.
const MIN_TENSOR_INFO_BYTES: u64 = 8 + 4 + 4 + 8;

/// Number of tensor infos and metadata entries in a file.
pub(crate) struct Counts {
    pub tensors: u64,
    pub metadata: u64,
}

/// Reads the fixed part of the header: magic, version and counts. The metadata follows it.
pub(crate) fn begin<R: Read + Seek>(input: &mut Input<R>) -> Result<Counts, Error> {
    check_version(input)?;
    let tensors = input.count("tensors", MIN_TENSOR_INFO_BYTES)?;
    check_count(tensors)?;
    let metadata = input.count("metadata keys", MIN_ENTRY_BYTES)?;
    Ok(Counts { tensors, metadata })
}

/// Reads the complete header. `size_bytes` is the size of the file.
// ENGINE(llama.cpp b13710): ggml/src/gguf.cpp gguf_init_from_reader
pub(crate) fn read<R: Read + Seek>(from: R, size_bytes: u64) -> Result<Header, Error> {
    let mut input = Input::new(from, size_bytes);
    let Counts { tensors, metadata } = begin(&mut input)?;
    let metadata = Metadata::read(&mut input, metadata)?;
    let is_from_agention = metadata.number(TRELLIS_KEY)?.is_some();
    let mut infos = Vec::new();
    for _ in 0..tensors {
        let mut info = TensorInfo::read(&mut input)?;
        if is_from_agention {
            info.ty = TensorType::from_agention(info.ty.0);
        }
        infos.push(info);
    }
    let tensors = locate_tensors(infos, data_start(&metadata, input.position())?, size_bytes)?;
    Ok(Header { metadata, tensors })
}

/// Limits the number of tensors, so that a malicious file can't make us allocate huge amounts of
/// memory. llama.cpp allows 512 layers, and the limit leaves 128 tensors for each of them.
pub(crate) fn check_count(tensors: u64) -> Result<(), Error> {
    if tensors > 1 << 16 {
        return Err(Error::new(format!(
            "it has {tensors} tensors, more than any engine can load"
        )));
    }
    Ok(())
}

fn check_version<R: Read + Seek>(input: &mut Input<R>) -> Result<(), Error> {
    let mut magic = [0; 4];
    if input.fill(&mut magic).is_err() || magic != *b"GGUF" {
        return Err(Error::new("not a GGUF file"));
    }
    match input.u32()? {
        2 | 3 => Ok(()),
        // A small version number has its low 16 bits clear when read in the wrong byte order.
        swapped if swapped != 0 && swapped.trailing_zeros() >= 16 => {
            Err(Error::new("big-endian GGUF files are not supported"))
        }
        old @ (0 | 1) => Err(Error::new(format!("GGUF version {old} is too old"))),
        new => Err(Error::new(format!("unknown GGUF version {new}"))),
    }
}

/// Returns the start of the tensor data. The offsets in the tensor infos are relative to it.
fn data_start(metadata: &Metadata, header_end: u64) -> Result<u64, Error> {
    let alignment = metadata.number("general.alignment")?.unwrap_or(32);
    Some(alignment)
        .filter(|alignment| alignment.is_power_of_two())
        .and_then(|alignment| header_end.checked_next_multiple_of(alignment))
        .ok_or_else(|| {
            Error::new(format!(
                "general.alignment is {alignment}, but it must be a power of two"
            ))
        })
}

/// A tensor info as stored in the file.
struct TensorInfo {
    name: String,
    ty: TensorType,
    shape: Vec<u64>,
    /// Relative to the start of the tensor data.
    offset_bytes: u64,
    /// `None` if the type is unknown.
    size_bytes: Option<u64>,
}

impl TensorInfo {
    fn read<R: Read + Seek>(input: &mut Input<R>) -> Result<TensorInfo, Error> {
        let name = input
            .string(MAX_STRING_BYTES)?
            .ok_or_else(|| Error::new("a tensor name is too long"))?;
        let wrong = |what: String| Error::new(format!("tensor {} {what}", escape_name(&name)));
        let dimensions = input.u32()?;
        if dimensions > 4 {
            return Err(wrong(format!(
                "has {dimensions} dimensions, but the maximum is 4"
            )));
        }
        let mut shape = Vec::new();
        for _ in 0..dimensions {
            let length = input.u64()?;
            if i64::try_from(length).is_err() {
                return Err(wrong("has a negative dimension".to_owned()));
            }
            shape.push(length);
        }
        let ty = TensorType(input.u32()?);
        let offset_bytes = input.u64()?;
        let row = shape.first().copied().unwrap_or(1);
        let size_bytes = match ty.block() {
            _ if shape.contains(&0) => Some(0),
            None => None,
            Some(block) if !row.is_multiple_of(block.elements) => {
                return Err(wrong(format!(
                    "has rows of {row} values, but {ty} uses blocks of {}",
                    block.elements
                )));
            }
            Some(_) => Some(
                ty.size_bytes(&shape)
                    .ok_or_else(|| wrong("is too large".to_owned()))?,
            ),
        };
        Ok(TensorInfo {
            name,
            ty,
            shape,
            offset_bytes,
            size_bytes,
        })
    }
}

/// Computes the file offset of every tensor, and sorts the tensors by it. Fails if a tensor extends
/// past the end of the file, for example because the file is still being downloaded.
fn locate_tensors(
    infos: Vec<TensorInfo>,
    data_start: u64,
    file_bytes: u64,
) -> Result<Vec<TableEntry>, Error> {
    let mut starts = Vec::new();
    for tensor in &infos {
        let start = data_start.checked_add(tensor.offset_bytes);
        starts.push(start.ok_or_else(|| {
            let name = escape_name(&tensor.name);
            Error::new(format!("tensor {name} has an invalid offset"))
        })?);
    }
    let mut sorted = starts.clone();
    sorted.sort_unstable();
    let mut tensors = Vec::new();
    for (tensor, start) in infos.into_iter().zip(starts) {
        let size_bytes = tensor.size_bytes.or_else(|| {
            let next = sorted.partition_point(|other| *other <= start);
            let end = sorted.get(next).copied().unwrap_or(file_bytes);
            estimate_size(end.saturating_sub(start), &tensor.shape)
        });
        let is_inside = |size: &u64| {
            start
                .checked_add(*size)
                .is_some_and(|end| end <= file_bytes)
        };
        let size_bytes = size_bytes.filter(is_inside).ok_or_else(|| {
            let name = escape_name(&tensor.name);
            Error::new(format!("tensor {name} extends past the end of the file"))
        })?;
        tensors.push(TableEntry {
            name: tensor.name,
            ty: tensor.ty,
            shape: tensor.shape,
            file: FileIndex(0),
            offset_bytes: start,
            size_bytes,
        });
    }
    // An empty tensor has the same offset as the next one and has to come first.
    tensors.sort_by_key(|tensor| (tensor.offset_bytes, tensor.size_bytes));
    Ok(tensors)
}

/// Estimates the size of a tensor of unknown type from the space before the next tensor.
///
/// That space can end with alignment padding. All rows have the same size, so whatever doesn't
/// divide evenly among them must be padding. The result is exact if the tensor has more rows than
/// there are padding bytes. `None` if there is less than one byte per row.
fn estimate_size(room_bytes: u64, shape: &[u64]) -> Option<u64> {
    let left_over = room_bytes.checked_rem(rows(shape)?)?;
    Some(room_bytes - left_over).filter(|size_bytes| *size_bytes > 0)
}
