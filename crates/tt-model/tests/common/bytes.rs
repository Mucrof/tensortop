//! Writes GGUF files byte by byte, without checking whether the contents make sense.

use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

/// Writes a header followed by `data_bytes` zeros. The file is sparse, so the zeros take no space
/// on disk.
pub fn write_sparse(path: &Path, header: &[u8], data_bytes: u64) {
    // Some file systems immediately write a file to disk if it was truncated before. Deleting the
    // old file avoids that.
    let _ = fs::remove_file(path);
    let mut file = File::create(path).unwrap();
    file.write_all(header).unwrap();
    let header_bytes = u64::try_from(header.len()).unwrap();
    file.set_len(header_bytes + data_bytes).unwrap();
}

/// A tensor info: name, shape, type number and offset.
pub type TensorInfo<'a> = (&'a str, &'a [u64], u32, u64);

/// Returns a GGUF header, including the padding before the tensor data.
pub fn header(metadata: &[Vec<u8>], tensors: &[TensorInfo]) -> Vec<u8> {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend(count(tensors.len()));
    bytes.extend(count(metadata.len()));
    bytes.extend(metadata.concat());
    for (name, shape, ty, offset) in tensors {
        bytes.extend(string(name));
        bytes.extend(u32::try_from(shape.len()).unwrap().to_le_bytes());
        bytes.extend(shape.iter().flat_map(|length| length.to_le_bytes()));
        bytes.extend(ty.to_le_bytes());
        bytes.extend(offset.to_le_bytes());
    }
    bytes.resize(bytes.len().next_multiple_of(32), 0);
    bytes
}

/// Returns a key-value pair with a string.
pub fn string_entry(key: &str, value: &str) -> Vec<u8> {
    entry(key, 8, &string(value))
}

/// Returns a key-value pair with an unsigned 32-bit integer.
pub fn u32_entry(key: &str, value: u32) -> Vec<u8> {
    entry(key, 4, &value.to_le_bytes())
}

/// Returns a key-value pair. `kind` is the number of the GGUF value type.
pub fn entry(key: &str, kind: u32, value: &[u8]) -> Vec<u8> {
    [string(key).as_slice(), &kind.to_le_bytes(), value].concat()
}

/// Returns an array value: element type, number of elements and the elements.
pub fn array(kind: u32, count: u64, values: &[u8]) -> Vec<u8> {
    [kind.to_le_bytes().as_slice(), &count.to_le_bytes(), values].concat()
}

fn string(text: &str) -> Vec<u8> {
    [count(text.len()).as_slice(), text.as_bytes()].concat()
}

fn count(number: usize) -> [u8; 8] {
    u64::try_from(number).unwrap().to_le_bytes()
}
