//! Building blocks of a GGUF file.
//!
//! Nothing is validated here, so malformed files can be built from the same functions as valid
//! ones.

// ENGINE(llama.cpp b13710): ggml/include/gguf.h
// ENGINE(llama.cpp b13710): ggml/src/gguf.cpp gguf_init_from_reader

use crate::numbers::Numbers;

pub(crate) const MAGIC: [u8; 4] = *b"GGUF";
pub(crate) const VERSION: u32 = 3;
/// Default if the file has no `general.alignment` key.
pub(crate) const DEFAULT_ALIGNMENT: u32 = 32;

/// Data type of a tensor.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Type {
    F32,
    F16,
    Q4_0,
    Q8_0,
    Q4K,
    Q6K,
    Mxfp4,
    /// Not a real type, so a reader can't know its block size.
    Unknown,
}

impl Type {
    // ENGINE(llama.cpp b13710): ggml/include/ggml.h enum ggml_type
    pub(crate) const fn number(self) -> u32 {
        match self {
            Type::F32 => 0,
            Type::F16 => 1,
            Type::Q4_0 => 2,
            Type::Q8_0 => 8,
            Type::Q4K => 12,
            Type::Q6K => 14,
            Type::Mxfp4 => 39,
            Type::Unknown => 9999,
        }
    }

    /// Numbers per block, and size of a block in bytes.
    // ENGINE(llama.cpp b13710): ggml/src/ggml.c type_traits
    fn block(self) -> (u64, u64) {
        match self {
            Type::F32 => (1, 4),
            Type::F16 => (1, 2),
            Type::Q4_0 => (32, 18),
            Type::Q8_0 => (32, 34),
            Type::Q4K => (256, 144),
            Type::Q6K => (256, 210),
            Type::Mxfp4 => (32, 17),
            Type::Unknown => (32, 20),
        }
    }

    pub(crate) fn blocks(self, shape: &[u64]) -> u64 {
        shape.iter().product::<u64>() / self.block().0
    }

    pub(crate) fn size_bytes(self, shape: &[u64]) -> u64 {
        self.blocks(shape) * self.block().1
    }

    /// One block of small, finite numbers that an engine can compute with. The scales are at the
    /// same offsets as in llama.cpp's block structs.
    // ENGINE(llama.cpp b13710): ggml/src/ggml-common.h block_q4_0, block_q8_0, block_q4_K,
    // block_q6_K, block_mxfp4
    pub(crate) fn random_block(self, random: &mut Numbers) -> Vec<u8> {
        // Powers of two as 16-bit floats.
        const TWO_TO_THE_MINUS_6: [u8; 2] = 0x2400_u16.to_le_bytes();
        const TWO_TO_THE_MINUS_10: [u8; 2] = 0x1400_u16.to_le_bytes();
        const TWO_TO_THE_MINUS_13: [u8; 2] = 0x0800_u16.to_le_bytes();
        const TWO_TO_THE_MINUS_14: [u8; 2] = 0x0400_u16.to_le_bytes();
        match self {
            Type::F32 => random.weight().to_le_bytes().to_vec(),
            Type::F16 => {
                // Random sign and mantissa, with an absolute value between 2^-7 and 2^-6.
                let [low, high, ..] = random.bytes();
                vec![low, 0x20 | (high & 0x83)]
            }
            Type::Q4_0 => [&TWO_TO_THE_MINUS_6[..], &random.many_bytes(16)].concat(),
            Type::Q8_0 => [&TWO_TO_THE_MINUS_10[..], &random.many_bytes(32)].concat(),
            Type::Q4K => [
                &TWO_TO_THE_MINUS_13[..],
                &TWO_TO_THE_MINUS_10[..],
                &random.many_bytes(12 + 128),
            ]
            .concat(),
            Type::Q6K => [&random.many_bytes(16 + 128 + 64)[..], &TWO_TO_THE_MINUS_14].concat(),
            Type::Mxfp4 => [&[120][..], &random.many_bytes(16)].concat(),
            Type::Unknown => random.many_bytes(20),
        }
    }
}

/// A metadata value: type number and encoded bytes.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct Value {
    pub(crate) type_number: u32,
    pub(crate) bytes: Vec<u8>,
}

impl Value {
    pub(crate) const TEXT: u32 = 8;
    pub(crate) const ARRAY: u32 = 9;

    pub(crate) fn u16(value: u16) -> Value {
        Value {
            type_number: 2,
            bytes: value.to_le_bytes().to_vec(),
        }
    }

    pub(crate) fn u32(value: u32) -> Value {
        Value {
            type_number: 4,
            bytes: value.to_le_bytes().to_vec(),
        }
    }

    pub(crate) fn i32(value: i32) -> Value {
        Value {
            type_number: 5,
            bytes: value.to_le_bytes().to_vec(),
        }
    }

    pub(crate) fn f32(value: f32) -> Value {
        Value {
            type_number: 6,
            bytes: value.to_le_bytes().to_vec(),
        }
    }

    pub(crate) fn bool(value: bool) -> Value {
        Value {
            type_number: 7,
            bytes: vec![value.into()],
        }
    }

    pub(crate) fn string(value: &str) -> Value {
        Value {
            type_number: Value::TEXT,
            bytes: encode_string(value.as_bytes()),
        }
    }

    /// An array. All of its values must have the same type.
    pub(crate) fn array(items: &[Value]) -> Value {
        let type_number = items.first().map_or(Value::TEXT, |item| item.type_number);
        let mut bytes = type_number.to_le_bytes().to_vec();
        bytes.extend(encode_length(items.len()));
        bytes.extend(items.iter().flat_map(|item| &item.bytes));
        Value {
            type_number: Value::ARRAY,
            bytes,
        }
    }
}

/// Encodes a length as a 64-bit integer.
fn encode_length(count: usize) -> [u8; 8] {
    let mut bytes = [0; 8];
    for (to, from) in bytes.iter_mut().zip(count.to_le_bytes()) {
        *to = from;
    }
    bytes
}

/// A string: its length, followed by its bytes.
pub(crate) fn encode_string(bytes: &[u8]) -> Vec<u8> {
    [&encode_length(bytes.len())[..], bytes].concat()
}

/// A metadata key with its value.
pub(crate) fn key(name: &str, value: &Value) -> Vec<u8> {
    [
        &encode_string(name.as_bytes())[..],
        &value.type_number.to_le_bytes(),
        &value.bytes,
    ]
    .concat()
}

/// The tensor info entry of one tensor. The offset is relative to the data section.
pub(crate) fn tensor_info(
    name: &str,
    shape: &[u64],
    type_number: u32,
    offset_bytes: u64,
) -> Vec<u8> {
    let mut bytes = encode_string(name.as_bytes());
    bytes.extend(shape.iter().map(|_| 1).sum::<u32>().to_le_bytes());
    bytes.extend(shape.iter().flat_map(|length| length.to_le_bytes()));
    bytes.extend(type_number.to_le_bytes());
    bytes.extend(offset_bytes.to_le_bytes());
    bytes
}

/// The file header. The counts are parameters, because a malformed file can contain wrong ones.
pub(crate) fn header(version: u32, tensors: u64, keys: u64) -> Vec<u8> {
    let mut bytes = MAGIC.to_vec();
    bytes.extend(version.to_le_bytes());
    bytes.extend(tensors.to_le_bytes());
    bytes.extend(keys.to_le_bytes());
    bytes
}

/// Pads with zeros to a multiple of the alignment.
pub(crate) fn pad(bytes: &mut Vec<u8>, alignment: u32) {
    while !u64::try_from(bytes.len()).is_ok_and(|size| size.is_multiple_of(alignment.into())) {
        bytes.push(0);
    }
}
