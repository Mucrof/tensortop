//! Files that a reader has to refuse.
//!
//! Each of them differs in one thing from a small sound file. So a reader that opens the sound one
//! refuses the others for the reason that stands beside them.

use crate::Broken;
use crate::gguf::{self, Type, Value};

/// The file that the broken ones are made from. A reader opens it.
pub fn sound() -> Vec<u8> {
    Parts::sound().bytes()
}

/// Files with a fault that leaves open what they hold.
pub fn broken() -> Vec<Broken> {
    let mut files = vec![
        file(
            "another-kind",
            "it is a text",
            b"A text, not a model.".into(),
        ),
        file(
            "big-endian",
            "its numbers have the high byte first",
            big_endian(),
        ),
    ];
    // The last byte of the sound file belongs to a tensor, so no part of the file is whole.
    let sound = sound();
    for length in 0..sound.len() {
        let label = format!("cut-off-{length}");
        let wrong = format!("it ends after {length} of {} bytes", sound.len());
        files.push(file(&label, &wrong, sound[..length].to_vec()));
    }
    for (label, wrong, change) in CHANGES {
        let mut parts = Parts::sound();
        change(&mut parts);
        files.push(file(label, wrong, parts.bytes()));
    }
    files
}

fn file(label: &str, wrong: &str, bytes: Vec<u8>) -> Broken {
    Broken {
        label: label.to_owned(),
        bytes,
        wrong: wrong.to_owned(),
    }
}

/// A whole file without keys and tensors, as a machine with another order of bytes writes it.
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

/// A file in parts that can be changed one by one. The counts are what the file says, whatever it
/// really holds.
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
    fn sound() -> Parts {
        Parts {
            version: gguf::VERSION,
            tensor_count: 3,
            key_count: 3,
            keys: vec![
                gguf::key("general.architecture", &Value::text("llama")),
                gguf::key("general.alignment", &Value::u32(32)),
                gguf::key("some.list", &Value::list(&[Value::u32(1), Value::u32(2)])),
            ],
            records: vec![
                // 136 bytes, and 24 of padding.
                gguf::record("token_embd.weight", &[32, 4], Q8_0, 0),
                // 32 bytes.
                gguf::record("blk.0.attn_norm.weight", &[8], F32, 160),
                // 20 bytes up to the end of the file.
                gguf::record("output_norm.weight", &[5], F32, 192),
            ],
            data: vec![0xff; 212],
        }
    }

    fn bytes(&self) -> Vec<u8> {
        let mut bytes = gguf::head(self.version, self.tensor_count, self.key_count);
        bytes.extend(self.keys.concat());
        bytes.extend(self.records.concat());
        gguf::pad(&mut bytes, gguf::USUAL_ALIGNMENT);
        bytes.extend(&self.data);
        bytes
    }
}

/// Puts another record in the place of the second tensor.
fn second(parts: &mut Parts, shape: &[u64], type_number: u32, offset_bytes: u64) {
    parts.records[1] = gguf::record("blk.0.attn_norm.weight", shape, type_number, offset_bytes);
}

/// Puts another value in the place of the list.
fn value(parts: &mut Parts, type_number: u32, bytes: Vec<u8>) {
    parts.keys[2] = gguf::key("some.list", &Value { type_number, bytes });
}

/// The start of a list: the type of its values, and how many there are.
fn list_of(type_number: u32, count: u64) -> Vec<u8> {
    [&type_number.to_le_bytes()[..], &count.to_le_bytes()].concat()
}

/// A label, what is wrong, and the change that makes it so.
type Change = (&'static str, &'static str, fn(&mut Parts));

const CHANGES: &[Change] = &[
    ("version-0", "there is no version 0", |parts| {
        parts.version = 0
    }),
    ("version-1", "version 1 has shorter lengths", |parts| {
        parts.version = 1
    }),
    ("version-4", "nobody knows version 4", |parts| {
        parts.version = 4
    }),
    (
        "tensors-one-more",
        "it says 4 tensors and holds 3",
        |parts| parts.tensor_count = 4,
    ),
    ("tensors-2-to-the-40", "it says 2^40 tensors", |parts| {
        parts.tensor_count = 1 << 40
    }),
    ("tensors-2-to-the-63", "it says 2^63 tensors", |parts| {
        parts.tensor_count = 1 << 63
    }),
    ("tensors-most", "it says 2^64 - 1 tensors", |parts| {
        parts.tensor_count = u64::MAX
    }),
    ("keys-one-more", "it says 4 keys and holds 3", |parts| {
        parts.key_count = 4
    }),
    ("keys-2-to-the-40", "it says 2^40 keys", |parts| {
        parts.key_count = 1 << 40
    }),
    ("keys-2-to-the-63", "it says 2^63 keys", |parts| {
        parts.key_count = 1 << 63
    }),
    ("keys-most", "it says 2^64 - 1 keys", |parts| {
        parts.key_count = u64::MAX
    }),
    (
        "key-name-too-long",
        "the name of a key is longer than the file",
        |parts| {
            parts.keys[2] = 100_000_u64.to_le_bytes().to_vec();
        },
    ),
    (
        "key-name-longest",
        "the name of a key has 2^64 - 1 bytes",
        |parts| {
            parts.keys[2] = u64::MAX.to_le_bytes().to_vec();
        },
    ),
    ("text-too-long", "a text is longer than the file", |parts| {
        value(parts, Value::TEXT, 100_000_u64.to_le_bytes().to_vec());
    }),
    ("text-longest", "a text has 2^64 - 1 bytes", |parts| {
        value(parts, Value::TEXT, u64::MAX.to_le_bytes().to_vec());
    }),
    ("value-of-unknown-type", "no value has type 13", |parts| {
        value(parts, 13, vec![0; 8])
    }),
    ("list-of-unknown-type", "no value has type 13", |parts| {
        value(parts, Value::LIST, [list_of(13, 1), vec![0; 8]].concat());
    }),
    (
        "list-too-long",
        "a list has more values than fit into the file",
        |parts| {
            value(parts, Value::LIST, list_of(0, 100_000));
        },
    ),
    // A computer that multiplies these with 8 bytes and forgets the carry gets 0.
    (
        "list-2-to-the-61",
        "a list has 2^61 values of 8 bytes",
        |parts| {
            value(parts, Value::LIST, list_of(10, 1 << 61));
        },
    ),
    (
        "list-of-texts-longest",
        "a list has 2^64 - 1 texts",
        |parts| {
            value(parts, Value::LIST, list_of(Value::TEXT, u64::MAX));
        },
    ),
    // A reader that calls itself for each of them runs out of stack.
    (
        "lists-in-lists",
        "100,000 lists lie in each other, and no value has the type of the innermost",
        |parts| {
            let lists = list_of(Value::LIST, 1).repeat(100_000);
            value(
                parts,
                Value::LIST,
                [lists, list_of(13, 1), vec![0; 8]].concat(),
            );
        },
    ),
    ("alignment-0", "no place is a multiple of 0", |parts| {
        parts.keys[1] = gguf::key("general.alignment", &Value::u32(0));
    }),
    ("alignment-24", "24 is no power of two", |parts| {
        parts.keys[1] = gguf::key("general.alignment", &Value::u32(24));
    }),
    (
        "alignment-2-gib",
        "the first multiple of the alignment lies behind the end",
        |parts| {
            parts.keys[1] = gguf::key("general.alignment", &Value::u32(1 << 31));
        },
    ),
    (
        "alignment-twice",
        "it says two different alignments",
        |parts| {
            parts.keys[2] = gguf::key("general.alignment", &Value::u32(64));
        },
    ),
    (
        "tensor-name-too-long",
        "the name of a tensor is longer than the file",
        |parts| {
            parts.records[1] = 100_000_u64.to_le_bytes().to_vec();
        },
    ),
    (
        "tensor-name-longest",
        "the name of a tensor has 2^64 - 1 bytes",
        |parts| {
            parts.records[1] = u64::MAX.to_le_bytes().to_vec();
        },
    ),
    ("tensor-name-twice", "two tensors have one name", |parts| {
        parts.records[1] = gguf::record("token_embd.weight", &[8], F32, 160);
    }),
    ("five-lengths", "a shape has five lengths", |parts| {
        second(parts, &[2, 2, 2, 1, 1], F32, 160);
    }),
    ("most-lengths", "a shape has 2^32 - 1 lengths", |parts| {
        let name = gguf::text(b"blk.0.attn_norm.weight");
        parts.records[1] = [&name[..], &u32::MAX.to_le_bytes()].concat();
    }),
    (
        "shape-overflows",
        "2^32 rows of 2^32 numbers do not fit into 64 bits",
        |parts| {
            second(parts, &[1 << 32, 1 << 32], F32, 160);
        },
    ),
    (
        "size-overflows",
        "2^62 numbers of 4 bytes do not fit into 64 bits",
        |parts| {
            second(parts, &[1 << 62], F32, 160);
        },
    ),
    (
        "no-whole-blocks",
        "a row has 33 numbers, in blocks of 32",
        |parts| {
            second(parts, &[33], Q8_0, 160);
        },
    ),
    (
        "offset-behind-the-end",
        "a tensor begins behind the end of the file",
        |parts| {
            second(parts, &[8], F32, 1 << 20);
        },
    ),
    // Added to the place where the data begins, this leads back into the file.
    (
        "offset-overflows",
        "a tensor begins 32 bytes before the end of 64 bits",
        |parts| {
            second(parts, &[8], F32, u64::MAX - 31);
        },
    ),
    (
        "beyond-the-end",
        "the last tensor has 24 bytes, and 20 are left",
        |parts| {
            parts.records[2] = gguf::record("output_norm.weight", &[6], F32, 192);
        },
    ),
    (
        "overlap",
        "the second tensor begins inside the first",
        |parts| {
            second(parts, &[8], F32, 128);
        },
    ),
    (
        "overlap-at-the-start",
        "two tensors begin at the same place",
        |parts| {
            second(parts, &[8], F32, 0);
        },
    ),
    (
        "overlap-of-the-last",
        "the third tensor lies inside the first",
        |parts| {
            parts.records[2] = gguf::record("output_norm.weight", &[5], F32, 32);
        },
    ),
];
