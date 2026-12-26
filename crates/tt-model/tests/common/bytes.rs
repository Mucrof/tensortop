//! Writes GGUF files as the format describes them, byte by byte and without asking whether they make
//! sense.

use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

/// Writes the header of a file, followed by so many zeros, which take no room on the disk.
pub fn write_sparse(path: &Path, header: &[u8], data_bytes: u64) {
    // Some file systems wait for the disk when a file is emptied and written anew, but not when it
    // is another file.
    let _ = fs::remove_file(path);
    let mut file = File::create(path).unwrap();
    file.write_all(header).unwrap();
    let header_bytes = u64::try_from(header.len()).unwrap();
    file.set_len(header_bytes + data_bytes).unwrap();
}

/// One line of the list of tensors: its name, its shape, the number of its type, and its offset.
pub type Listed<'a> = (&'a str, &'a [u64], u32, u64);

/// The header of a GGUF file, written as the format describes it, with the padding behind it.
pub fn header(settings: &[Vec<u8>], tensors: &[Listed]) -> Vec<u8> {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend(count(tensors.len()));
    bytes.extend(count(settings.len()));
    bytes.extend(settings.concat());
    for (name, shape, ty, offset) in tensors {
        bytes.extend(text(name));
        bytes.extend(u32::try_from(shape.len()).unwrap().to_le_bytes());
        bytes.extend(shape.iter().flat_map(|length| length.to_le_bytes()));
        bytes.extend(ty.to_le_bytes());
        bytes.extend(offset.to_le_bytes());
    }
    bytes.resize(bytes.len().next_multiple_of(32), 0);
    bytes
}

/// A setting whose value is a text.
pub fn text_setting(key: &str, value: &str) -> Vec<u8> {
    setting(key, 8, &text(value))
}

/// A setting whose value is a number of 32 bits.
pub fn number_setting(key: &str, value: u32) -> Vec<u8> {
    setting(key, 4, &value.to_le_bytes())
}

/// A setting whose value is of the kind with this number.
pub fn setting(key: &str, kind: u32, value: &[u8]) -> Vec<u8> {
    [text(key).as_slice(), &kind.to_le_bytes(), value].concat()
}

/// The value of a setting that is a list: the kind of its values, how many there are, and these.
pub fn list(kind: u32, count: u64, values: &[u8]) -> Vec<u8> {
    [kind.to_le_bytes().as_slice(), &count.to_le_bytes(), values].concat()
}

fn text(text: &str) -> Vec<u8> {
    [count(text.len()).as_slice(), text.as_bytes()].concat()
}

fn count(number: usize) -> [u8; 8] {
    u64::try_from(number).unwrap().to_le_bytes()
}
