//! Layout of the ggml structs, and a check of it against ggml's own accessor functions.
//!
//! An accessor such as `ggml_graph_n_nodes` only reads one field, so its machine code contains the
//! offset of the field. The decoder knows the few instruction sequences that compilers generate for
//! such functions. If it finds anything else, the engine is rejected, because wrong offsets would
//! silently give wrong results.

use crate::{
    image::Image,
    memory::{Address, Process},
};

/// ENGINE(llama.cpp b13710): ggml/include/ggml.h struct ggml_tensor
/// The offsets up to `name` were the same in eight builds of different programs. The length of
/// `name` varies, so the fields after it are located from the end of the struct.
pub mod tensor {
    pub const TYPE: usize = 0;
    pub const BUFFER: usize = 8;
    /// `ne` and `nb`: number of elements and stride in bytes, for each of the four dimensions.
    pub const SIZES: usize = 16;
    pub const STRIDES: usize = 48;
    pub const OPERATION: usize = 80;
    pub const FLAGS: usize = 148;
    pub const SOURCES: usize = 152;
    pub const MAX_SOURCES: usize = 10;
    pub const VIEW_OF: usize = 232;
    pub const DATA: usize = 248;
    pub const NAME: usize = 256;
    /// Offset of `extra` from the end of the struct. It's followed by eight bytes of padding.
    pub const EXTRA_FROM_END: usize = 16;
    pub const BYTES: usize = 336;
}

/// ENGINE(llama.cpp b13710): ggml/include/ggml.h enum ggml_tensor_flag, GGML_TENSOR_FLAG_COMPUTE
/// The operation has to be computed. Older versions never set this flag and compute everything.
pub const FLAG_COMPUTE: u32 = 16;

/// ENGINE(llama.cpp b13710): ggml/include/ggml-backend.h enum ggml_backend_buffer_usage
pub const USAGE_WEIGHTS: u32 = 1;

/// ENGINE(llama.cpp b13710): ggml/src/ggml-impl.h struct ggml_cgraph
pub mod graph {
    pub const SIZE: usize = 0;
    pub const N_NODES: usize = 4;
    pub const N_LEAFS: usize = 8;
    pub const NODES: usize = 16;
    pub const LEAFS: usize = 40;
    /// Size of the part that we read.
    pub const BYTES: usize = 48;
}

/// Struct layout and operation numbers of an engine.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Layout {
    pub tensor_bytes: usize,
    /// Offsets of the usage flag and of the size in `ggml_backend_buffer`.
    pub buffer_usage: usize,
    pub buffer_size: usize,
    pub operations: Operations,
    /// Version reported by the library.
    pub version: Option<String>,
}

/// The `ggml_op` numbers that we need. They differ between versions.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Operations {
    pub count: u32,
    /// `GGML_OP_NONE`: the tensor isn't the result of an operation, but a weight, an input or part
    /// of the KV cache.
    pub none: u32,
    pub get_rows: u32,
    pub mul_mat_id: u32,
    /// `ADD_ID` adds a different row for each expert. Older versions don't have it.
    pub add_id: Option<u32>,
    /// Operations that only create a view and don't read any data.
    pub views: Vec<u32>,
}

/// What an accessor function returns.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Accessor {
    /// The field at this offset, or its address.
    Field(u32),
    Constant(u32),
    /// The address of static data, such as a string.
    Fixed(Address),
    /// An entry of the table at this address.
    Table(Address),
}

/// Decodes the machine code of an accessor function that is loaded at `address`. Returns `None` if
/// it contains anything unexpected.
fn decode(code: &[u8], address: Address) -> Option<Accessor> {
    let u32_at = |at: usize| {
        code.get(at..at + 4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    // RIP-relative addresses count from the end of the instruction.
    let operation_index = |at: usize| {
        let distance = i64::from(u32_at(at + 3)?.cast_signed());
        let next_instruction = address.0.checked_add(u64::try_from(at + 7).ok()?)?;
        next_instruction.checked_add_signed(distance).map(Address)
    };
    let mut at = 0;
    let mut found = None;
    while at < code.len() {
        at += match &code[at..] {
            // endbr64
            [0xf3, 0x0f, 0x1e, 0xfa, ..] => 4,
            // sub $8,%rsp and add $8,%rsp
            [0x48, 0x83, 0xec | 0xc4, 0x08, ..] => 4,
            // test %rdi,%rdi and the jump to the null pointer assertion
            [0x48, 0x85, 0xff, ..] => 3,
            [0x74, ..] => 2,
            [0x0f, 0x84, ..] => 6,
            // mov %edi,%edi and movslq %edi,%rdi: widens the operation number
            [0x89, 0xff, ..] => 2,
            [0x48, 0x63, 0xff, ..] => 3,
            // ret
            [0xc3, ..] => return found,
            // An accessor returns right after the read, so this is something else.
            _ if found.is_some() => return None,
            // mov N(%rdi),%eax with an 8-bit, a 32-bit and no displacement
            [0x8b, 0x47, offset, ..] => {
                found = Some(Accessor::Field(u32::from(*offset)));
                3
            }
            [0x8b, 0x87, ..] => {
                found = Some(Accessor::Field(u32_at(at + 2)?));
                6
            }
            [0x8b, 0x07, ..] => {
                found = Some(Accessor::Field(0));
                2
            }
            // mov N(%rdi),%rax and lea N(%rdi),%rax
            [0x48, 0x8b | 0x8d, 0x47, offset, ..] => {
                found = Some(Accessor::Field(u32::from(*offset)));
                4
            }
            [0x48, 0x8b | 0x8d, 0x87, ..] => {
                found = Some(Accessor::Field(u32_at(at + 3)?));
                7
            }
            // mov $N,%eax
            [0xb8, ..] => {
                found = Some(Accessor::Constant(u32_at(at + 1)?));
                5
            }
            // lea TABLE(%rip),%rax; mov (%rax,%rdi,8),%rax
            [0x48, 0x8d, 0x05, _, _, _, _, 0x48, 0x8b, 0x04, 0xf8, ..] => {
                found = Some(Accessor::Table(operation_index(at)?));
                11
            }
            // lea TEXT(%rip),%rax
            [0x48, 0x8d, 0x05, ..] => {
                found = Some(Accessor::Fixed(operation_index(at)?));
                7
            }
            _ => return None,
        };
    }
    None
}

/// Checks the offsets above against the accessor functions in `library`. Returns the layout, or a
/// description of the first mismatch.
pub fn compare(process: Process, library: &Image) -> Result<Layout, String> {
    let code = |name: &str| {
        let address = library.function(process, name).ok()??;
        // Many of these functions are shorter than 32 bytes. Reading past their end is fine,
        // because more of the library's code follows.
        Some((process.read::<32>(address).ok()?, address))
    };
    let decode_accessor =
        |name: &str| code(name).and_then(|(code, address)| decode(&code, address));
    let field = |name: &str| match decode_accessor(name) {
        // No field has a larger offset. A negative displacement also ends up here, because it's
        // decoded as a huge number.
        Some(Accessor::Field(index)) if index < 1 << 16 => usize::try_from(index).ok(),
        _ => None,
    };
    let check = |name: &str, expected: usize, found: Option<usize>| match found {
        Some(found) if found == expected => Ok(()),
        Some(found) => Err(format!("{name} reads offset {found} instead of {expected}")),
        None => Err(format!("{name} is missing or has unexpected code")),
    };
    for (name, expected) in [
        ("ggml_graph_size", graph::SIZE),
        ("ggml_graph_n_nodes", graph::N_NODES),
        ("ggml_graph_nodes", graph::NODES),
        ("ggml_get_data", tensor::DATA),
        ("ggml_get_name", tensor::NAME),
    ] {
        check(name, expected, field(name))?;
    }
    // These functions do more than read a field, so search them for one instruction that contains
    // the offset. Listed are its fixed bytes, the position of the offset in it, and the size of the
    // offset in bytes.
    for (name, instruction, at, bytes, expected) in [
        // mov 0x10(%rdi),%rax: reads ne[0].
        (
            "ggml_nelements",
            &[0x48, 0x8b, 0x47][..],
            3,
            1,
            tensor::SIZES,
        ),
        // cmpl $GGML_OP_UNARY,0x50(%rdi): asserts that this is a unary operation.
        (
            "ggml_get_unary_op",
            &[0x83, 0x7f][..],
            2,
            1,
            tensor::OPERATION,
        ),
        // orl $GGML_TENSOR_FLAG_INPUT,0x94(%rdi): sets a flag.
        ("ggml_set_input", &[0x83, 0x8f][..], 2, 4, tensor::FLAGS),
        // cmpq $0,0xe8(%rdi): checks whether view_src is null.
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
            let displacement = code.get(start + at..start + at + bytes)?;
            Some(
                displacement
                    .iter()
                    .rev()
                    .fold(0, |sum, byte| sum << 8 | usize::from(*byte)),
            )
        });
        check(name, expected, found)?;
    }

    // This is the size of the struct plus that of the `ggml_object` in front of it. The struct is
    // larger in builds with a longer `GGML_MAX_NAME`.
    // ENGINE(llama.cpp b13710): ggml/src/ggml.c GGML_OBJECT_SIZE
    const OBJECT: usize = 32;
    let tensor_bytes = match decode_accessor("ggml_tensor_overhead") {
        Some(Accessor::Constant(bytes)) => usize::try_from(bytes)
            .ok()
            .and_then(|b| b.checked_sub(OBJECT)),
        _ => None,
    };
    let is_plausible = |b: &usize| (tensor::BYTES..=1024).contains(b) && b.is_multiple_of(8);
    let tensor_bytes = tensor_bytes
        .filter(is_plausible)
        .ok_or("unexpected code in ggml_tensor_overhead")?;

    // The layout of `ggml_backend_buffer` varies between versions, so these two offsets are taken
    // from the accessors instead of being compared.
    let buffer = |name: &str| field(name).ok_or_else(|| format!("unexpected code in {name}"));
    let table = match decode_accessor("ggml_op_name") {
        Some(Accessor::Table(table)) => table,
        _ => return Err("unexpected code in ggml_op_name".into()),
    };
    let version = |name: &str| match decode_accessor(name) {
        Some(Accessor::Fixed(text)) => process.text(text).ok(),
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

/// Reads the table of operation names. The index of a name is the number of the operation.
fn operations(process: Process, table: Address) -> Result<Operations, String> {
    let mut names = Vec::new();
    // The table has no length, so stop at the first entry that doesn't look like a name. No version
    // has more than 200 operations.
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
        let index = names
            .iter()
            .position(|n| n == name)
            .and_then(|n| u32::try_from(n).ok());
        index.ok_or_else(|| format!("operation {name} not found"))
    };
    let views = ["VIEW", "RESHAPE", "PERMUTE", "TRANSPOSE"];
    Ok(Operations {
        count: u32::try_from(names.len()).unwrap_or(0),
        none: number("NONE")?,
        get_rows: number("GET_ROWS")?,
        mul_mat_id: number("MUL_MAT_ID")?,
        add_id: number("ADD_ID").ok(),
        views: views.into_iter().map(number).collect::<Result<_, _>>()?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accessors_are_decoded_and_other_functions_are_rejected() {
        // Machine code from a build of b13710 and from an official release.
        let at = Address(0x1000);
        for (code, expected) in [
            (
                &[0xf3, 0x0f, 0x1e, 0xfa, 0x8b, 0x47, 0x04, 0xc3][..],
                Some(Accessor::Field(4)),
            ),
            (
                &[0x48, 0x8b, 0x87, 0xf8, 0, 0, 0, 0xc3],
                Some(Accessor::Field(248)),
            ),
            (
                &[0x48, 0x8d, 0x87, 0, 1, 0, 0, 0xc3],
                Some(Accessor::Field(256)),
            ),
            (&[0xb8, 0x70, 1, 0, 0, 0xc3], Some(Accessor::Constant(368))),
            (
                &[0x48, 0x8d, 0x05, 0x10, 0, 0, 0, 0xc3],
                Some(Accessor::Fixed(Address(0x1017))),
            ),
            (
                &[
                    0x89, 0xff, 0x48, 0x8d, 0x05, 0xf0, 0xff, 0xff, 0xff, 0x48, 0x8b, 0x04, 0xf8,
                    0xc3,
                ],
                Some(Accessor::Table(Address(0xff9))),
            ),
            // Modifies the value after reading it, so it isn't an accessor.
            (&[0x8b, 0x47, 0x04, 0x83, 0xc0, 0x01, 0xc3], None),
            (&[0x55, 0x48, 0x89, 0xe5, 0xc3], None),
        ] {
            assert_eq!(decode(code, at), expected, "{code:02x?}");
        }
    }
}
