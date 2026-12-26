//! What is known about ggml's structures, and the comparison with ggml's own small functions.
//!
//! These functions do nothing but read one field, so their machine code holds its place. Only a few
//! forms of instructions are known here. Any other form means an engine that is not known, and then
//! nothing of it is believed.

use crate::{
    image::Image,
    memory::{Address, Process},
};

/// ENGINE(llama.cpp b13710): ggml/include/ggml.h struct ggml_tensor
/// The fields up to the name lie at the same places in eight builds of different programs. What lies
/// behind the name is found through the size of the record.
pub mod tensor {
    pub const TYPE: usize = 0;
    pub const BUFFER: usize = 8;
    /// Four sizes, and the four distances from one element of a dimension to the next.
    pub const SIZES: usize = 16;
    pub const STRIDES: usize = 48;
    pub const OPERATION: usize = 80;
    pub const FLAGS: usize = 148;
    pub const SOURCES: usize = 152;
    pub const MOST_SOURCES: usize = 10;
    pub const VIEW_OF: usize = 232;
    pub const DATA: usize = 248;
    pub const NAME: usize = 256;
    /// From the end of the record: `extra`, then eight bytes that mean nothing.
    pub const EXTRA_FROM_END: usize = 16;
    pub const BYTES: usize = 336;
}

/// ENGINE(llama.cpp b13710): ggml/include/ggml.h enum ggml_tensor_flag, GGML_TENSOR_FLAG_COMPUTE
/// The operation is switched on. Older engines never set it and compute every operation.
pub const SWITCHED_ON: u32 = 16;

/// ENGINE(llama.cpp b13710): ggml/include/ggml-backend.h enum ggml_backend_buffer_usage
pub const HOLDS_WEIGHTS: u32 = 1;

/// ENGINE(llama.cpp b13710): ggml/src/ggml-impl.h struct ggml_cgraph
pub mod graph {
    pub const ROOM: usize = 0;
    pub const N_NODES: usize = 4;
    pub const N_LEAFS: usize = 8;
    pub const NODES: usize = 16;
    pub const LEAFS: usize = 40;
    /// As far as it is read.
    pub const BYTES: usize = 48;
}

/// The structures of one engine.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Layout {
    pub tensor_bytes: usize,
    /// In the record of a buffer: what it is used for, and how many bytes it has.
    pub buffer_usage: usize,
    pub buffer_size: usize,
    pub operations: Operations,
    /// As the library names itself.
    pub version: Option<String>,
}

/// The numbers of the operations that matter here. They change from version to version.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Operations {
    pub count: u32,
    /// Not the result of an operation: a weight, an input or a part of the cache.
    pub none: u32,
    pub look_up_rows: u32,
    pub multiply_experts: u32,
    /// Adds a row for each expert. Older engines do not have it.
    pub add_experts: Option<u32>,
    /// These only look at memory in another way and read nothing.
    pub views: Vec<u32>,
}

/// What one small function does with its argument.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Does {
    /// Returns the field at this place, or the address of it.
    Field(u32),
    Constant(u32),
    /// Returns the address of something that never changes, such as a text.
    Fixed(Address),
    /// Returns an entry of the table at this address.
    Table(Address),
}

/// Reads the machine code of one of ggml's small functions, which lies at this address.
fn decode(code: &[u8], address: Address) -> Option<Does> {
    let u32_at = |at: usize| {
        code.get(at..at + 4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    // An address is written as a distance from the end of its instruction.
    let place = |at: usize| {
        let distance = i64::from(u32_at(at + 3)?.cast_signed());
        let behind = address.0.checked_add(u64::try_from(at + 7).ok()?)?;
        behind.checked_add_signed(distance).map(Address)
    };
    let mut at = 0;
    let mut found = None;
    while at < code.len() {
        at += match &code[at..] {
            // endbr64
            [0xf3, 0x0f, 0x1e, 0xfa, ..] => 4,
            // sub $8,%rsp and add $8,%rsp
            [0x48, 0x83, 0xec | 0xc4, 0x08, ..] => 4,
            // test %rdi,%rdi and the jump to the complaint about a null pointer
            [0x48, 0x85, 0xff, ..] => 3,
            [0x74, ..] => 2,
            [0x0f, 0x84, ..] => 6,
            // mov %edi,%edi and movslq %edi,%rdi: the number of an operation
            [0x89, 0xff, ..] => 2,
            [0x48, 0x63, 0xff, ..] => 3,
            // ret
            [0xc3, ..] => return found,
            // One field and nothing after it: whatever goes on after the read is no small function.
            _ if found.is_some() => return None,
            // mov N(%rdi),%eax with a distance of one byte, of four, and without one
            [0x8b, 0x47, near, ..] => {
                found = Some(Does::Field(u32::from(*near)));
                3
            }
            [0x8b, 0x87, ..] => {
                found = Some(Does::Field(u32_at(at + 2)?));
                6
            }
            [0x8b, 0x07, ..] => {
                found = Some(Does::Field(0));
                2
            }
            // mov N(%rdi),%rax and lea N(%rdi),%rax
            [0x48, 0x8b | 0x8d, 0x47, near, ..] => {
                found = Some(Does::Field(u32::from(*near)));
                4
            }
            [0x48, 0x8b | 0x8d, 0x87, ..] => {
                found = Some(Does::Field(u32_at(at + 3)?));
                7
            }
            // mov $N,%eax
            [0xb8, ..] => {
                found = Some(Does::Constant(u32_at(at + 1)?));
                5
            }
            // lea TABLE(%rip),%rax; mov (%rax,%rdi,8),%rax
            [0x48, 0x8d, 0x05, _, _, _, _, 0x48, 0x8b, 0x04, 0xf8, ..] => {
                found = Some(Does::Table(place(at)?));
                11
            }
            // lea TEXT(%rip),%rax
            [0x48, 0x8d, 0x05, ..] => {
                found = Some(Does::Fixed(place(at)?));
                7
            }
            _ => return None,
        };
    }
    None
}

/// Compares the description above with the engine that has this library. The answer is a layout, or
/// the first thing that does not fit.
pub fn compare(process: Process, library: &Image) -> Result<Layout, String> {
    let code = |name: &str| {
        let address = library.function(process, name).ok()??;
        // The functions start at a multiple of 16, and what lies behind them in the same page or the
        // next one belongs to the same library.
        Some((process.read::<32>(address).ok()?, address))
    };
    let does = |name: &str| code(name).and_then(|(code, address)| decode(&code, address));
    let field = |name: &str| match does(name) {
        // A distance of one byte counts as negative from 128 on. No field lies before its record.
        Some(Does::Field(place)) if place < 1 << 16 => usize::try_from(place).ok(),
        _ => None,
    };
    let fits = |name: &str, expected: usize, found: Option<usize>| match found {
        Some(found) if found == expected => Ok(()),
        Some(found) => Err(format!("{name} reads at {found}, not at {expected}")),
        None => Err(format!("{name} is missing or has an unknown form")),
    };
    for (name, expected) in [
        ("ggml_graph_size", graph::ROOM),
        ("ggml_graph_n_nodes", graph::N_NODES),
        ("ggml_graph_nodes", graph::NODES),
        ("ggml_get_data", tensor::DATA),
        ("ggml_get_name", tensor::NAME),
    ] {
        fits(name, expected, field(name))?;
    }
    // These functions are longer, or do more than read. For each, one instruction shows the place:
    // its fixed bytes, where the place stands in it, and how many bytes the place has.
    for (name, instruction, at, bytes, expected) in [
        // mov 0x10(%rdi),%rax: begins with the first of the four sizes.
        (
            "ggml_nelements",
            &[0x48, 0x8b, 0x47][..],
            3,
            1,
            tensor::SIZES,
        ),
        // cmpl $NUMBER,0x50(%rdi): asks whether the record is the result of one certain operation.
        (
            "ggml_get_unary_op",
            &[0x83, 0x7f][..],
            2,
            1,
            tensor::OPERATION,
        ),
        // orl $1,0x94(%rdi): sets a bit in the flags.
        ("ggml_set_input", &[0x83, 0x8f][..], 2, 4, tensor::FLAGS),
        // cmpq $0,0xe8(%rdi): asks whether the record looks at another one.
        (
            "ggml_is_view",
            &[0x48, 0x83, 0xbf][..],
            3,
            4,
            tensor::VIEW_OF,
        ),
    ] {
        let found = code(name).and_then(|(code, _)| {
            let start = code
                .windows(instruction.len())
                .position(|w| w == instruction)?;
            let place = code.get(start + at..start + at + bytes)?;
            Some(
                place
                    .iter()
                    .rev()
                    .fold(0, |sum, byte| sum << 8 | usize::from(*byte)),
            )
        });
        fits(name, expected, found)?;
    }

    // The size of a record and of the object in front of it. A longer name makes a larger record.
    // ENGINE(llama.cpp b13710): ggml/src/ggml.c GGML_OBJECT_SIZE
    const OBJECT: usize = 32;
    let tensor_bytes = match does("ggml_tensor_overhead") {
        Some(Does::Constant(bytes)) => usize::try_from(bytes)
            .ok()
            .and_then(|b| b.checked_sub(OBJECT)),
        _ => None,
    };
    let sound = |b: &usize| (tensor::BYTES..=1024).contains(b) && b.is_multiple_of(8);
    let tensor_bytes = tensor_bytes
        .filter(sound)
        .ok_or("ggml_tensor_overhead has an unknown form")?;

    // The record of a buffer has several forms, so these two places are taken as they are found.
    let buffer = |name: &str| field(name).ok_or_else(|| format!("{name} has an unknown form"));
    let table = match does("ggml_op_name") {
        Some(Does::Table(table)) => table,
        _ => return Err("ggml_op_name has an unknown form".into()),
    };
    let version = |name: &str| match does(name) {
        Some(Does::Fixed(text)) => process.text(text).ok(),
        _ => None,
    };
    let commit = version("ggml_commit")
        .map(|c| format!(", {c}"))
        .unwrap_or_default();
    Ok(Layout {
        tensor_bytes,
        buffer_usage: buffer("ggml_backend_buffer_get_usage")?,
        buffer_size: buffer("ggml_backend_buffer_get_size")?,
        operations: operations(process, table)?,
        version: version("ggml_version").map(|v| format!("ggml {v}{commit}")),
    })
}

/// The table of names, in which the place of a name is the number of the operation.
fn operations(process: Process, table: Address) -> Result<Operations, String> {
    let mut names = Vec::new();
    // It ends where the next entry is no name of this kind. No version has more than two hundred.
    for i in 0..1024 {
        let name = process
            .address(table.plus(8 * i))
            .and_then(|at| process.text(at));
        let is_name = |n: &String| {
            !n.is_empty()
                && n.bytes()
                    .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
        };
        match name.ok().filter(is_name) {
            Some(name) => names.push(name),
            None => break,
        }
    }
    let number = |name: &str| {
        let place = names
            .iter()
            .position(|n| n == name)
            .and_then(|n| u32::try_from(n).ok());
        place.ok_or_else(|| format!("the table of operations does not name {name}"))
    };
    let views = ["VIEW", "RESHAPE", "PERMUTE", "TRANSPOSE"];
    Ok(Operations {
        count: u32::try_from(names.len()).unwrap_or(0),
        none: number("NONE")?,
        look_up_rows: number("GET_ROWS")?,
        multiply_experts: number("MUL_MAT_ID")?,
        add_experts: number("ADD_ID").ok(),
        views: views.into_iter().map(number).collect::<Result<_, _>>()?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_small_functions_show_their_fields() {
        // Machine code of the pinned build and of an official release.
        let at = Address(0x1000);
        for (code, does) in [
            (
                &[0xf3, 0x0f, 0x1e, 0xfa, 0x8b, 0x47, 0x04, 0xc3][..],
                Some(Does::Field(4)),
            ),
            (
                &[0x48, 0x8b, 0x87, 0xf8, 0, 0, 0, 0xc3],
                Some(Does::Field(248)),
            ),
            (
                &[0x48, 0x8d, 0x87, 0, 1, 0, 0, 0xc3],
                Some(Does::Field(256)),
            ),
            (&[0xb8, 0x70, 1, 0, 0, 0xc3], Some(Does::Constant(368))),
            (
                &[0x48, 0x8d, 0x05, 0x10, 0, 0, 0, 0xc3],
                Some(Does::Fixed(Address(0x1017))),
            ),
            (
                &[
                    0x89, 0xff, 0x48, 0x8d, 0x05, 0xf0, 0xff, 0xff, 0xff, 0x48, 0x8b, 0x04, 0xf8,
                    0xc3,
                ],
                Some(Does::Table(Address(0xff9))),
            ),
            // It does something else with the field: no answer.
            (&[0x8b, 0x47, 0x04, 0x83, 0xc0, 0x01, 0xc3], None),
            (&[0x55, 0x48, 0x89, 0xe5, 0xc3], None),
        ] {
            assert_eq!(decode(code, at), does, "{code:02x?}");
        }
    }
}
