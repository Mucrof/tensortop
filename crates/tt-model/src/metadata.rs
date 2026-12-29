//! GGUF metadata: key-value pairs whose values are numbers, strings or arrays.

use std::collections::HashMap;
use std::io::{Read, Seek};

use crate::Error;
use crate::error::escape_name;
use crate::input::Input;

/// A key-value pair whose value hasn't been read yet.
pub(crate) struct KeyValue {
    pub key: String,
    value_type: ValueType,
    /// Number of values: the length of an array, otherwise 1.
    count: u64,
}

/// The metadata that this crate needs (see `is_needed`). Everything else, such as the vocabulary,
/// is skipped.
pub(crate) struct Metadata(HashMap<String, Value>);

enum Value {
    /// An integer or an array of integers, none of them negative.
    Numbers(Vec<u64>),
    Text(String),
    /// Any other value, such as a float, with the reason why it can't be used as a number.
    Other(&'static str),
}

/// Storage type of a value, or of the elements of an array.
#[derive(Clone, Copy)]
enum ValueType {
    Integer {
        bytes: u8,
        signed: bool,
    },
    /// A float or a bool.
    Other {
        bytes: u8,
    },
    Text,
}

/// Maximum length of a string to keep. llama.cpp allows 63 bytes for a tensor name.
pub(crate) const MAX_STRING_BYTES: usize = 1024;
/// Maximum length of an array of numbers. The arrays that we need have one number per layer, and
/// llama.cpp allows 512 layers.
// ENGINE(llama.cpp b13710): src/llama-hparams.h LLAMA_MAX_LAYERS
const MAX_ARRAY_LENGTH: u64 = 1024;
/// Maximum number of key-value pairs. Real files have a few dozen, but a malicious one could keep
/// the parser busy with millions of them.
const MAX_ENTRIES: u64 = 1 << 16;
/// Maximum number of key-value pairs to keep, far more than one model has. Without this limit, a
/// malicious file could contain thousands of arrays, and those take up to eight times more space in
/// memory than in the file.
const MAX_KEPT_ENTRIES: usize = 64;
/// Minimum size of a key-value pair: length of the key, type of the value and a one-byte value.
pub(crate) const MIN_ENTRY_BYTES: u64 = 8 + 4 + 1;

/// Only in files with the trellis types of Agention, see `TensorType::from_agention`.
pub(crate) const TRELLIS_KEY: &str = "agention.trellis.state_bits";

/// Returns whether a key is kept. Every key that is looked up in [`Metadata`] must be listed here.
fn is_needed(key: &str) -> bool {
    const KEYS: [&str; 9] = [
        "general.alignment",
        "general.architecture",
        "general.file_type",
        "general.name",
        "general.type",
        "split.no",
        "split.count",
        "split.tensors.count",
        TRELLIS_KEY,
    ];
    // The prefix of these keys is the architecture. It may still be unknown, because
    // `general.architecture` can be anywhere in the metadata.
    const ENDINGS: [&str; 2] = [".expert_used_count", ".attention.value_expert_used_count"];
    KEYS.contains(&key) || ENDINGS.iter().any(|ending| key.ends_with(ending))
}

/// Calls `handle_entry` for each of the `count` key-value pairs. `handle_entry` has to read or skip
/// the value.
pub(crate) fn for_each<R: Read + Seek>(
    input: &mut Input<R>,
    count: u64,
    mut handle_entry: impl FnMut(&mut Input<R>, KeyValue) -> Result<(), Error>,
) -> Result<(), Error> {
    if count > MAX_ENTRIES {
        return Err(Error::new(format!(
            "it has {count} metadata keys, more than any model needs"
        )));
    }
    (0..count).try_for_each(|_| {
        let key = input.string(MAX_STRING_BYTES)?.unwrap_or_default();
        let (value_type, count) = read_value_type(input, &key)?;
        let entry = KeyValue {
            key,
            value_type,
            count,
        };
        handle_entry(input, entry)
    })
}

impl KeyValue {
    pub(crate) fn skip<R: Read + Seek>(&self, input: &mut Input<R>) -> Result<(), Error> {
        skip(input, self.value_type, self.count)
    }

    /// Reads a string or an array of up to `max` strings. A string that is longer than
    /// `MAX_STRING_BYTES` is replaced with an empty one.
    pub(crate) fn strings<R: Read + Seek>(
        &self,
        input: &mut Input<R>,
        max: u64,
    ) -> Result<Vec<String>, Error> {
        match self.value_type {
            ValueType::Text if self.count <= max => (0..self.count)
                .map(|_| Ok(input.string(MAX_STRING_BYTES)?.unwrap_or_default()))
                .collect(),
            _ => Err(invalid_value(&self.key, "is not an array of strings")),
        }
    }

    /// Reads an array of up to `max` 32-bit integers. Signed ones are reinterpreted as unsigned.
    pub(crate) fn numbers<R: Read + Seek>(
        &self,
        input: &mut Input<R>,
        max: u64,
    ) -> Result<Vec<u32>, Error> {
        match self.value_type {
            ValueType::Integer { bytes: 4, .. } if self.count <= max => {
                (0..self.count).map(|_| input.u32()).collect()
            }
            _ => Err(invalid_value(&self.key, "is not an array of numbers")),
        }
    }

    fn value<R: Read + Seek>(&self, input: &mut Input<R>) -> Result<Value, Error> {
        match self.value_type {
            ValueType::Integer { bytes, signed } => read_numbers(input, self.count, bytes, signed),
            ValueType::Text if self.count == 1 => Ok(Value::Text(
                input.string(MAX_STRING_BYTES)?.unwrap_or_default(),
            )),
            _ => {
                self.skip(input)?;
                Ok(Value::Other("is not an integer"))
            }
        }
    }
}

impl Metadata {
    pub(crate) fn read<R: Read + Seek>(input: &mut Input<R>, count: u64) -> Result<Self, Error> {
        let mut kept = HashMap::new();
        for_each(input, count, |input, entry| {
            if !is_needed(&entry.key) {
                return entry.skip(input);
            }
            let value = entry.value(input)?;
            if kept.insert(entry.key.clone(), value).is_some() {
                let key = escape_name(&entry.key);
                return Err(Error::new(format!("duplicate key {key}")));
            }
            if kept.len() > MAX_KEPT_ENTRIES {
                return Err(Error::new("it has metadata for too many architectures"));
            }
            Ok(())
        })?;
        Ok(Metadata(kept))
    }

    /// Returns the number or the array for a key. Empty if the file doesn't have the key.
    pub(crate) fn numbers(&self, key: &str) -> Result<&[u64], Error> {
        match self.get(key) {
            None => Ok(&[]),
            Some(Value::Numbers(numbers)) => Ok(numbers),
            Some(Value::Text(_)) => Err(invalid_value(key, "is not an integer")),
            Some(Value::Other(reason)) => Err(invalid_value(key, reason)),
        }
    }

    /// Returns the number for a key, or `None` if the file doesn't have the key.
    pub(crate) fn number(&self, key: &str) -> Result<Option<u64>, Error> {
        match self.numbers(key)? {
            [] => Ok(None),
            [number] => Ok(Some(*number)),
            _ => Err(invalid_value(key, "is an array")),
        }
    }

    /// Returns the string for a key, without surrounding whitespace. `None` if the file doesn't
    /// have the key, or if the string is empty or too long.
    pub(crate) fn text(&self, key: &str) -> Result<Option<&str>, Error> {
        match self.get(key) {
            None => Ok(None),
            Some(Value::Text(text)) => Ok(Some(text.trim()).filter(|text| !text.is_empty())),
            Some(_) => Err(invalid_value(key, "is not a string")),
        }
    }

    fn get(&self, key: &str) -> Option<&Value> {
        debug_assert!(is_needed(key), "{key} isn't stored");
        self.0.get(key)
    }
}

fn invalid_value(key: &str, reason: &str) -> Error {
    Error::new(format!("metadata key {} {reason}", escape_name(key)))
}

/// Reads the type of a value and the number of values. An unknown type is an error, because its
/// size is unknown, and so is the start of the next key.
// ENGINE(llama.cpp b13710): ggml/include/gguf.h enum gguf_type
fn read_value_type<R: Read + Seek>(
    input: &mut Input<R>,
    key: &str,
) -> Result<(ValueType, u64), Error> {
    const ARRAY: u32 = 9;
    let mut number = input.u32()?;
    let is_array = number == ARRAY;
    if is_array {
        number = input.u32()?;
    }
    let integer = |bytes, signed| ValueType::Integer { bytes, signed };
    let (value_type, min_bytes) = match number {
        0 => (integer(1, false), 1),
        1 => (integer(1, true), 1),
        2 => (integer(2, false), 2),
        3 => (integer(2, true), 2),
        4 => (integer(4, false), 4),
        5 => (integer(4, true), 4),
        6 => (ValueType::Other { bytes: 4 }, 4),
        7 => (ValueType::Other { bytes: 1 }, 1),
        // An empty string consists of only its length.
        8 => (ValueType::Text, 8),
        // The GGUF specification allows nested arrays, but llama.cpp rejects them.
        ARRAY => return Err(invalid_value(key, "is a nested array")),
        10 => (integer(8, false), 8),
        11 => (integer(8, true), 8),
        12 => (ValueType::Other { bytes: 8 }, 8),
        _ => {
            return Err(invalid_value(
                key,
                &format!("has the unknown type {number}"),
            ));
        }
    };
    let count = if is_array {
        input.count(&format!("values of {}", escape_name(key)), min_bytes)?
    } else {
        1
    };
    Ok((value_type, count))
}

/// Reads integers. Unusable ones are returned as `Value::Other` instead of an error, because they
/// don't matter unless the key is looked up.
fn read_numbers<R: Read + Seek>(
    input: &mut Input<R>,
    count: u64,
    bytes: u8,
    signed: bool,
) -> Result<Value, Error> {
    if count > MAX_ARRAY_LENGTH {
        input.skip(count * u64::from(bytes))?;
        return Ok(Value::Other("has more values than a model has layers"));
    }
    let mut numbers = Vec::new();
    for _ in 0..count {
        let mut number = [0; 8];
        input.fill(&mut number[..usize::from(bytes)])?;
        numbers.push(u64::from_le_bytes(number));
    }
    let highest_bit = u32::from(bytes) * 8 - 1;
    if signed && numbers.iter().any(|number| number >> highest_bit == 1) {
        return Ok(Value::Other("is negative"));
    }
    Ok(Value::Numbers(numbers))
}

fn skip<R: Read + Seek>(
    input: &mut Input<R>,
    value_type: ValueType,
    count: u64,
) -> Result<(), Error> {
    match value_type {
        // This can't overflow, because `read_value_type` checked the count against the file size.
        ValueType::Integer { bytes, .. } | ValueType::Other { bytes } => {
            input.skip(count * u64::from(bytes))
        }
        ValueType::Text => (0..count).try_for_each(|_| {
            let bytes = input.u64()?;
            input.skip(bytes)
        }),
    }
}
