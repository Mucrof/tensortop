//! Malformed files that a reader has to reject.
//!
//! Each of them differs in one detail from a small valid file. A reader that accepts the valid file
//! must therefore reject the others because of that detail.

use crate::MalformedFile;
use crate::gguf::{self, Type, Value};

/// The valid file that the malformed ones are derived from.
pub fn valid_file() -> Vec<u8> {
    Parts::valid().bytes()
}

/// Files with one defect each.
pub fn malformed_files() -> Vec<MalformedFile> {
    let mut files = vec![
        file(
            "another-kind",
            "it is a text file",
            b"A text, not a model.".into(),
        ),
        file("big-endian", "it is big-endian", big_endian()),
    ];
    // The valid file ends with the last byte of a tensor, so every shorter prefix is truncated.
    let sound = valid_file();
    for length in 0..sound.len() {
        let label = format!("cut-off-{length}");
        let wrong = format!("it is truncated to {length} of {} bytes", sound.len());
        files.push(file(&label, &wrong, sound[..length].to_vec()));
    }
    for (label, wrong, change) in CHANGES {
        let mut parts = Parts::valid();
        change(&mut parts);
        files.push(file(label, wrong, parts.bytes()));
    }
    files
}

fn file(label: &str, wrong: &str, bytes: Vec<u8>) -> MalformedFile {
    MalformedFile {
        label: label.to_owned(),
        bytes,
        defect: wrong.to_owned(),
    }
}

/// A complete file without metadata and tensors, as written on a big-endian machine.
fn big_endian() -> Vec<u8> {
    let nothing = 0_u64.to_be_bytes();
    [
        &gguf::MAGIC[..],
        &gguf::VERSION.to_be_bytes(),
        &nothing,
        &nothing,
    ]
    .concat()
}

/// The parts of a file, so that a change can replace a single one. The counts go into the header as
/// they are, even if they don't match the contents.
struct Parts {
    version: u32,
    tensor_count: u64,
    key_count: u64,
    keys: Vec<Vec<u8>>,
    records: Vec<Vec<u8>>,
    data: Vec<u8>,
}

const F32: u32 = Type::F32.number();
const Q8_0: u32 = Type::Q8_0.number();

impl Parts {
    fn valid() -> Parts {
        Parts {
            version: gguf::VERSION,
            tensor_count: 3,
            key_count: 3,
            keys: vec![
                gguf::key("general.architecture", &Value::string("llama")),
                gguf::key("general.alignment", &Value::u32(32)),
                gguf::key("some.list", &Value::array(&[Value::u32(1), Value::u32(2)])),
            ],
            records: vec![
                // 136 bytes, followed by 24 bytes of padding.
                gguf::tensor_info("token_embd.weight", &[32, 4], Q8_0, 0),
                // 32 bytes.
                gguf::tensor_info("blk.0.attn_norm.weight", &[8], F32, 160),
                // 20 bytes, up to the end of the file.
                gguf::tensor_info("output_norm.weight", &[5], F32, 192),
            ],
            data: vec![0xff; 212],
        }
    }

    fn bytes(&self) -> Vec<u8> {
        let mut bytes = gguf::header(self.version, self.tensor_count, self.key_count);
        bytes.extend(self.keys.concat());
        bytes.extend(self.records.concat());
        gguf::pad(&mut bytes, gguf::DEFAULT_ALIGNMENT);
        bytes.extend(&self.data);
        bytes
    }
}

/// Replaces the entry of the second tensor.
fn replace_second_tensor(parts: &mut Parts, shape: &[u64], type_number: u32, offset_bytes: u64) {
    parts.records[1] =
        gguf::tensor_info("blk.0.attn_norm.weight", shape, type_number, offset_bytes);
}

/// Replaces the value of `some.array`.
fn replace_array(parts: &mut Parts, type_number: u32, bytes: Vec<u8>) {
    parts.keys[2] = gguf::key("some.list", &Value { type_number, bytes });
}

/// Start of an array value: the element type and the number of elements.
fn array_header(type_number: u32, count: u64) -> Vec<u8> {
    [&type_number.to_le_bytes()[..], &count.to_le_bytes()].concat()
}

/// Label, description of the defect, and the change that causes it.
type Change = (&'static str, &'static str, fn(&mut Parts));

const CHANGES: &[Change] = &[
    ("version-0", "version 0 does not exist", |parts| {
        parts.version = 0
    }),
    ("version-1", "version 1 has 32-bit lengths", |parts| {
        parts.version = 1
    }),
    ("version-4", "version 4 does not exist", |parts| {
        parts.version = 4
    }),
    (
        "tensors-one-more",
        "its header claims 4 tensors instead of 3",
        |parts| parts.tensor_count = 4,
    ),
    (
        "tensors-2-to-the-40",
        "its header claims 2^40 tensors",
        |parts| parts.tensor_count = 1 << 40,
    ),
    (
        "tensors-2-to-the-63",
        "its header claims 2^63 tensors",
        |parts| parts.tensor_count = 1 << 63,
    ),
    (
        "tensors-most",
        "its header claims 2^64 - 1 tensors",
        |parts| parts.tensor_count = u64::MAX,
    ),
    (
        "keys-one-more",
        "its header claims 4 keys instead of 3",
        |parts| parts.key_count = 4,
    ),
    ("keys-2-to-the-40", "its header claims 2^40 keys", |parts| {
        parts.key_count = 1 << 40
    }),
    ("keys-2-to-the-63", "its header claims 2^63 keys", |parts| {
        parts.key_count = 1 << 63
    }),
    ("keys-most", "its header claims 2^64 - 1 keys", |parts| {
        parts.key_count = u64::MAX
    }),
    (
        "key-name-too-long",
        "a key name is longer than the file",
        |parts| {
            parts.keys[2] = 100_000_u64.to_le_bytes().to_vec();
        },
    ),
    (
        "key-name-longest",
        "a key name has 2^64 - 1 bytes",
        |parts| {
            parts.keys[2] = u64::MAX.to_le_bytes().to_vec();
        },
    ),
    (
        "text-too-long",
        "a string is longer than the file",
        |parts| {
            replace_array(parts, Value::TEXT, 100_000_u64.to_le_bytes().to_vec());
        },
    ),
    ("text-longest", "a string has 2^64 - 1 bytes", |parts| {
        replace_array(parts, Value::TEXT, u64::MAX.to_le_bytes().to_vec());
    }),
    (
        "value-of-unknown-type",
        "value type 13 does not exist",
        |parts| replace_array(parts, 13, vec![0; 8]),
    ),
    (
        "list-of-unknown-type",
        "value type 13 does not exist",
        |parts| {
            replace_array(
                parts,
                Value::ARRAY,
                [array_header(13, 1), vec![0; 8]].concat(),
            );
        },
    ),
    (
        "list-too-long",
        "an array has more values than fit into the file",
        |parts| {
            replace_array(parts, Value::ARRAY, array_header(0, 100_000));
        },
    ),
    // 2^61 * 8 overflows to 0 in 64 bits, so without an overflow check the array looks empty.
    (
        "list-2-to-the-61",
        "an array has 2^61 values of 8 bytes",
        |parts| {
            replace_array(parts, Value::ARRAY, array_header(10, 1 << 61));
        },
    ),
    (
        "list-of-texts-longest",
        "an array has 2^64 - 1 strings",
        |parts| {
            replace_array(parts, Value::ARRAY, array_header(Value::TEXT, u64::MAX));
        },
    ),
    // A reader that recurses into each of them overflows its stack.
    (
        "lists-in-lists",
        "it contains 100,000 nested arrays, and the innermost has an unknown element type",
        |parts| {
            let lists = array_header(Value::ARRAY, 1).repeat(100_000);
            replace_array(
                parts,
                Value::ARRAY,
                [lists, array_header(13, 1), vec![0; 8]].concat(),
            );
        },
    ),
    ("alignment-0", "an alignment of 0 is invalid", |parts| {
        parts.keys[1] = gguf::key("general.alignment", &Value::u32(0));
    }),
    ("alignment-24", "24 is not a power of two", |parts| {
        parts.keys[1] = gguf::key("general.alignment", &Value::u32(24));
    }),
    (
        "alignment-2-gib",
        "the aligned start of the data section is past the end of the file",
        |parts| {
            parts.keys[1] = gguf::key("general.alignment", &Value::u32(1 << 31));
        },
    ),
    (
        "alignment-twice",
        "it contains two different alignments",
        |parts| {
            parts.keys[2] = gguf::key("general.alignment", &Value::u32(64));
        },
    ),
    (
        "tensor-name-too-long",
        "a tensor name is longer than the file",
        |parts| {
            parts.records[1] = 100_000_u64.to_le_bytes().to_vec();
        },
    ),
    (
        "tensor-name-longest",
        "a tensor name has 2^64 - 1 bytes",
        |parts| {
            parts.records[1] = u64::MAX.to_le_bytes().to_vec();
        },
    ),
    (
        "tensor-name-twice",
        "two tensors have the same name",
        |parts| {
            parts.records[1] = gguf::tensor_info("token_embd.weight", &[8], F32, 160);
        },
    ),
    ("five-lengths", "a tensor has five dimensions", |parts| {
        replace_second_tensor(parts, &[2, 2, 2, 1, 1], F32, 160);
    }),
    (
        "most-lengths",
        "a tensor has 2^32 - 1 dimensions",
        |parts| {
            let name = gguf::encode_string(b"blk.0.attn_norm.weight");
            parts.records[1] = [&name[..], &u32::MAX.to_le_bytes()].concat();
        },
    ),
    (
        "shape-overflows",
        "2^32 rows of 2^32 numbers overflow 64 bits",
        |parts| {
            replace_second_tensor(parts, &[1 << 32, 1 << 32], F32, 160);
        },
    ),
    (
        "size-overflows",
        "2^62 numbers of 4 bytes overflow 64 bits",
        |parts| {
            replace_second_tensor(parts, &[1 << 62], F32, 160);
        },
    ),
    (
        "no-whole-blocks",
        "a row has 33 numbers, but blocks have 32",
        |parts| {
            replace_second_tensor(parts, &[33], Q8_0, 160);
        },
    ),
    (
        "offset-behind-the-end",
        "a tensor starts past the end of the file",
        |parts| {
            replace_second_tensor(parts, &[8], F32, 1 << 20);
        },
    ),
    // Added to the start of the data section, this wraps around to an offset inside the file.
    (
        "offset-overflows",
        "a tensor has the offset 2^64 - 32",
        |parts| {
            replace_second_tensor(parts, &[8], F32, u64::MAX - 31);
        },
    ),
    (
        "beyond-the-end",
        "the last tensor has 24 bytes, but only 20 are left",
        |parts| {
            parts.records[2] = gguf::tensor_info("output_norm.weight", &[6], F32, 192);
        },
    ),
    (
        "overlap",
        "the second tensor starts inside the first",
        |parts| {
            replace_second_tensor(parts, &[8], F32, 128);
        },
    ),
    (
        "overlap-at-the-start",
        "two tensors start at the same offset",
        |parts| {
            replace_second_tensor(parts, &[8], F32, 0);
        },
    ),
    (
        "overlap-of-the-last",
        "the third tensor is inside the first",
        |parts| {
            parts.records[2] = gguf::tensor_info("output_norm.weight", &[5], F32, 32);
        },
    ),
];
