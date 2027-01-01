//! Decodes the machine code of ggml's accessor functions.
//!
//! An accessor such as `ggml_graph_n_nodes` only reads one field, so its machine code contains the
//! offset of the field. The decoder knows the few instruction sequences that compilers generate for
//! such functions. If it finds anything else, the engine is rejected, because wrong offsets would
//! silently give wrong results.

use crate::memory::{Address, Process};

/// What an accessor function returns.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Accessor {
    /// The field at this offset, or its address.
    Field(u32),
    /// The field at the second offset of another struct. The field at the first offset points to it.
    Indirect(u32, u32),
    Constant(u64),
    /// The address of static data, such as a string.
    Fixed(Address),
    /// An entry of the table at this address.
    Table(Address),
}

/// Number of bytes to read of an accessor function. Many are shorter, but reading past their end is
/// fine, because more of the library's code follows.
pub const ACCESSOR_BYTES: usize = 32;

/// Returns what the function at this address returns, or `None` if it isn't a simple accessor.
pub fn read_accessor(process: Process, address: Address) -> Option<Accessor> {
    decode(&process.read::<ACCESSOR_BYTES>(address).ok()?, address)
}

/// Decodes the machine code of an accessor function that is loaded at `address`. Returns `None` if
/// it contains anything unexpected.
pub fn decode(code: &[u8], address: Address) -> Option<Accessor> {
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
    let follow = |found: Option<Accessor>, offset| match found {
        Some(Accessor::Field(pointer)) => Some(Accessor::Indirect(pointer, offset)),
        _ => None,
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
            // mov N(%rax),%rax with an 8-bit, a 32-bit and no displacement, after a field was read
            [0x48, 0x8b, 0x40, offset, ..] => {
                found = Some(follow(found, u32::from(*offset))?);
                4
            }
            [0x48, 0x8b, 0x80, ..] => {
                found = Some(follow(found, u32_at(at + 3)?)?);
                7
            }
            [0x48, 0x8b, 0x00, ..] => {
                found = Some(follow(found, 0)?);
                3
            }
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
            // mov $N,%eax and movabs $N,%rax
            [0xb8, ..] => {
                found = Some(Accessor::Constant(u32_at(at + 1)?.into()));
                5
            }
            [0x48, 0xb8, ..] => {
                let (low, high) = (u32_at(at + 2)?, u32_at(at + 6)?);
                found = Some(Accessor::Constant(u64::from(high) << 32 | u64::from(low)));
                10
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

/// Returns the offset of the array that a function reads an element of, or `None` if the code
/// doesn't contain the usual instruction. The array is in the struct that the first argument points
/// to, and has elements of 8 bytes.
pub fn array_offset(code: &[u8]) -> Option<usize> {
    let offset = code.windows(5).find_map(|instruction| match instruction {
        // mov N(%rdi,INDEX,8),%rax with any index register
        [0x48, 0x8b, 0x44, operand, offset] if operand & 0xc7 == 0xc7 => Some(*offset),
        _ => None,
    });
    // A higher number would be a negative displacement.
    let offset = offset.filter(|offset| *offset < 0x80 && offset.is_multiple_of(8));
    offset.map(usize::from)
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
            // The start of a buffer: CUDA, Vulkan, several GPUs, and a CPU buffer, which rounds the
            // address up.
            (
                &[0x48, 0x8b, 0x47, 0x78, 0x48, 0x8b, 0x40, 0x08, 0xc3],
                Some(Accessor::Indirect(0x78, 8)),
            ),
            (
                &[0xb8, 0, 0x10, 0, 0, 0xc3],
                Some(Accessor::Constant(0x1000)),
            ),
            (
                &[0x48, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0x10, 0xc3],
                Some(Accessor::Constant(0x1000_0000_0000_0000)),
            ),
            (
                &[
                    0x48, 0x8b, 0x47, 0x78, 0x48, 0x8d, 0x50, 0x1f, 0x48, 0x83, 0xe2, 0xe0, 0xa8,
                    0x1f, 0x48, 0x0f, 0x45, 0xc2, 0xc3,
                ],
                None,
            ),
            // Reads a field of a constant address.
            (&[0xb8, 0, 0x10, 0, 0, 0x48, 0x8b, 0x40, 0x08, 0xc3], None),
            // Modifies the value after reading it, so it isn't an accessor.
            (&[0x8b, 0x47, 0x04, 0x83, 0xc0, 0x01, 0xc3], None),
            (&[0x55, 0x48, 0x89, 0xe5, 0xc3], None),
        ] {
            assert_eq!(decode(code, at), expected, "{code:02x?}");
        }
    }

    #[test]
    fn array_offset_is_read_from_the_accessor() {
        // `ggml_backend_sched_get_backend` in Ubuntu's package with llama.cpp b8681 and in
        // ik_llama.cpp 34eb4f67.
        let ubuntu = [
            0xf3, 0x0f, 0x1e, 0xfa, 0x55, 0x48, 0x89, 0xe5, 0x48, 0x85, 0xff, 0x74, 0x34, 0x85,
            0xf6, 0x78, 0x0f, 0x39, 0x77, 0x04, 0x7e, 0x0a, 0x48, 0x63, 0xf6, 0x5d, 0x48, 0x8b,
            0x44, 0xf7, 0x08, 0xc3,
        ];
        let ik_llama = [
            0xf3, 0x0f, 0x1e, 0xfa, 0x85, 0xf6, 0x78, 0x0e, 0x39, 0x77, 0x04, 0x7e, 0x09, 0x48,
            0x63, 0xf6, 0x48, 0x8b, 0x44, 0xf7, 0x08, 0xc3, 0x50, 0x48, 0x8d, 0x0d, 0x42, 0x80,
            0xf6, 0x01, 0x48, 0x8d,
        ];
        assert_eq!(array_offset(&ubuntu), Some(8));
        assert_eq!(array_offset(&ik_llama), Some(8));
        // mov 0x10(%rdi,%rax,8),%rax
        assert_eq!(
            array_offset(&[0x48, 0x8b, 0x44, 0xc7, 0x10, 0xc3]),
            Some(16)
        );
        for other in [
            // mov 0x8(%rsi,%rax,8),%rax reads from the second argument.
            &[0x48, 0x8b, 0x44, 0xc6, 0x08, 0xc3][..],
            // mov 0x8(%rdi,%rsi,4),%rax has elements of 4 bytes.
            &[0x48, 0x8b, 0x44, 0xb7, 0x08, 0xc3],
            // mov -0x8(%rdi,%rsi,8),%rax
            &[0x48, 0x8b, 0x44, 0xf7, 0xf8, 0xc3],
            &[0xc3],
        ] {
            assert_eq!(array_offset(other), None, "{other:02x?}");
        }
    }
}
