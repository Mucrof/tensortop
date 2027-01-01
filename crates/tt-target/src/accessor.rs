//! Decodes the machine code of ggml's accessor functions.
//!
//! An accessor such as `ggml_graph_n_nodes` only reads one field, so its machine code contains the
//! offset of the field. The order of its few instructions and the registers depend on the compiler
//! and its options, so the decoder keeps track of what each register contains. If it finds an
//! instruction that it doesn't know, the engine is rejected, because wrong offsets would silently
//! give wrong results.

use crate::memory::{Address, Process};

/// What an accessor function returns.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Accessor {
    /// The address of the field at this offset.
    FieldAddress(u32),
    /// The field at this offset.
    Field(u32),
    /// The field at the second offset of another struct. The field at the first offset points to it.
    Indirect(u32, u32),
    /// A number, or the address of static data such as a string.
    Constant(u64),
    /// An entry of the table at this address. Its index is the argument.
    Table(Address),
}

/// Number of bytes to read of an accessor function. Most are shorter, but reading past their end is
/// fine, because more of the library's code follows. With `-Os`, GCC puts the assertions first.
const ACCESSOR_BYTES: usize = 96;

pub fn read_code(process: Process, address: Address) -> Option<[u8; ACCESSOR_BYTES]> {
    process.read(address).ok()
}

/// Returns what the function at this address returns, or `None` if it isn't a simple accessor.
pub fn read_accessor(process: Process, address: Address) -> Option<Accessor> {
    decode(&read_code(process, address)?, address)
}

/// What each register contains, or `None` if that is unknown. The index is the register's number in
/// the machine code.
type Registers = [Option<Accessor>; 16];
const RAX: usize = 0;
const RCX: usize = 1;
const RDI: usize = 7;

/// The first argument, which is a pointer to a struct or an index.
const ARGUMENT: Option<Accessor> = Some(Accessor::FieldAddress(0));

/// Decodes the machine code of an accessor function that is loaded at `address`. Returns `None` if
/// it contains anything unexpected.
fn decode(code: &[u8], address: Address) -> Option<Accessor> {
    let mut registers = [None; 16];
    registers[RDI] = ARGUMENT;
    let mut at = 0;
    loop {
        at += match code.get(at..)? {
            // endbr64
            [0xf3, 0x0f, 0x1e, 0xfa, ..] => 4,
            // xchg %ax,%ax, a NOP that -fpatchable-function-entry adds
            [0x66, 0x90, ..] => 2,
            // push %rbp and pop %rbp
            [0x55 | 0x5d, ..] => 1,
            // push %rax and pop %rcx, which clang uses to align the stack
            [0x50, ..] => 1,
            [0x59, ..] => {
                registers[RCX] = None;
                1
            }
            // sub $8,%rsp and add $8,%rsp
            [0x48, 0x83, 0xec | 0xc4, 0x08, ..] => 4,
            // test %rdi,%rdi, and je to the null pointer assertion or jne over it
            [0x48, 0x85, 0xff, ..] => 3,
            [0x74, _, ..] => 2,
            [0x0f, 0x84, ..] => 6,
            [0x75, distance @ ..0x80, ..] => 2 + usize::from(*distance),
            // mov $N,%eax and movabs $N,%rax
            [0xb8, number @ ..] => {
                let number = u32::from_le_bytes(*number.first_chunk()?);
                registers[RAX] = Some(Accessor::Constant(number.into()));
                5
            }
            [0x48, 0xb8, number @ ..] => {
                let number = u64::from_le_bytes(*number.first_chunk()?);
                registers[RAX] = Some(Accessor::Constant(number));
                10
            }
            // ret
            [0xc3, ..] => return registers[RAX],
            rest => {
                let here = address.0.checked_add(u64::try_from(at).ok()?)?;
                interpret(rest, here, &mut registers)?
            }
        };
    }
}

/// Updates `registers` for an instruction that writes a register, and returns the length of the
/// instruction. Returns `None` if it's a different one. `here` is its address.
fn interpret(code: &[u8], here: u64, registers: &mut Registers) -> Option<usize> {
    let (rex, rest) = match code {
        [rex @ 0x40..0x50, rest @ ..] => (*rex, rest),
        _ => (0, code),
    };
    let [opcode, modrm, rest @ ..] = rest else {
        return None;
    };
    // The highest bit of a register's number is in the REX prefix.
    let number = |low: u8, rex_bit: u8| usize::from(low & 7 | (rex >> rex_bit & 1) << 3);
    let (mode, register) = (modrm >> 6, number(modrm >> 3, 2));
    if mode == 3 {
        let other = number(*modrm, 0);
        match opcode {
            // mov %REGISTER,%OTHER
            0x89 => registers[other] = registers[register],
            // mov %OTHER,%REGISTER and movslq %OTHER,%REGISTER
            0x8b | 0x63 => registers[register] = registers[other],
            // xor %REGISTER,%REGISTER. With -fzero-call-used-regs, a function clears the registers
            // that it has used.
            0x31 if register == other => registers[register] = Some(Accessor::Constant(0)),
            _ => return None,
        }
        return Some(code.len() - rest.len());
    }

    // The other operand is in memory: DISPLACEMENT(BASE,INDEX,SCALE). If it has an index, the next
    // byte (SIB) contains the registers.
    let (sib, rest) = match rest {
        [sib, rest @ ..] if modrm & 7 == 4 => (Some(*sib), rest),
        _ => (None, rest),
    };
    let base = sib.unwrap_or(*modrm);
    let has_base = mode != 0 || base & 7 != 5;
    let (displacement, rest) = match mode {
        1 => {
            let (byte, rest) = rest.split_first()?;
            (i64::from(byte.cast_signed()), rest)
        }
        0 if has_base => (0, rest),
        _ => {
            let (bytes, rest) = rest.split_first_chunk()?;
            (i64::from(i32::from_le_bytes(*bytes)), rest)
        }
    };
    let length = code.len() - rest.len();
    let base = if has_base {
        registers[number(base, 0)]
    } else if sib.is_some() {
        Some(Accessor::Constant(0))
    } else {
        // The displacement counts from the next instruction.
        let next = here.checked_add(u64::try_from(length).ok()?)?;
        Some(Accessor::Constant(next))
    };
    // The number of %rsp means that there is no index. The scale is a power of two.
    let index = sib.map(|sib| (number(sib >> 3, 1), sib >> 6));
    let index = index.filter(|(register, _)| *register != 4);

    let (address, content) = match (base, index) {
        (Some(Accessor::FieldAddress(start)), None) => {
            let offset = start.checked_add_signed(i32::try_from(displacement).ok()?)?;
            let content = Accessor::Field(offset);
            (Some(Accessor::FieldAddress(offset)), Some(content))
        }
        (Some(Accessor::Field(pointer)), None) => {
            let offset = u32::try_from(displacement).ok()?;
            (None, Some(Accessor::Indirect(pointer, offset)))
        }
        (Some(Accessor::Constant(start)), None) => {
            let address = start.checked_add_signed(displacement)?;
            (Some(Accessor::Constant(address)), None)
        }
        (Some(Accessor::Constant(start)), Some((index, 3))) if registers[index] == ARGUMENT => {
            let table = Address(start.checked_add_signed(displacement)?);
            (None, Some(Accessor::Table(table)))
        }
        _ => (None, None),
    };
    registers[register] = match opcode {
        // mov
        0x8b => content,
        // lea
        0x8d => address,
        _ => return None,
    };
    Some(length)
}

/// Returns the offset of the first of four consecutive fields of 8 bytes that a function multiplies,
/// or `None` if it multiplies other fields. GCC reads the first field first, and clang the second.
pub fn multiplied_fields(code: &[u8]) -> Option<usize> {
    let code = code.split(|byte| *byte == 0xc3).next()?;
    let instructions = (0..code.len()).map(|at| &code[at..]);
    let mut offsets: Vec<usize> = instructions
        .filter_map(|instruction| match instruction {
            // mov N(%rdi),%rax and imul N(%rdi),%rax
            [0x48, 0x8b, 0x47, offset, ..] | [0x48, 0x0f, 0xaf, 0x47, offset, ..] => {
                Some(usize::from(*offset))
            }
            _ => None,
        })
        .collect();
    offsets.sort_unstable();
    let first = *offsets.first()?;
    (offsets == [first, first + 8, first + 16, first + 24]).then_some(first)
}

/// Returns the offset in the first of these instructions that a function contains, or `None` if it
/// contains none of them. This is for functions that do more than return a field, which [`decode`]
/// rejects. `instructions` lists the bytes before the offset, which has a size of `offset_bytes`.
pub fn accessed_field(code: &[u8], instructions: &[&[u8]], offset_bytes: usize) -> Option<usize> {
    let mut rest = (0..code.len()).map(|at| &code[at..]);
    let offset = rest.find_map(|code| {
        let mut known = instructions.iter();
        known.find_map(|instruction| code.strip_prefix(*instruction))
    });
    let offset = offset?.get(..offset_bytes)?.iter().rev();
    Some(offset.fold(0, |sum, byte| sum << 8 | usize::from(*byte)))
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
pub mod tests {
    use super::*;

    /// Returns machine code from its hexadecimal digits. Each group is an instruction.
    pub fn code(digits: &str) -> Vec<u8> {
        let digits = digits.replace(' ', "");
        let bytes = (0..digits.len()).step_by(2);
        let byte = |at| u8::from_str_radix(&digits[at..at + 2], 16).unwrap();
        bytes.map(byte).collect()
    }

    #[test]
    fn accessors_are_decoded() {
        for (digits, expected) in [
            // endbr64; mov 0x4(%rdi),%eax; ret
            ("f30f1efa 8b4704 c3", Accessor::Field(4)),
            // mov (%rdi),%eax; ret
            ("8b07 c3", Accessor::Field(0)),
            // mov 0xf8(%rdi),%rax; ret
            ("488b87f8000000 c3", Accessor::Field(248)),
            // lea 0x100(%rdi),%rax; ret
            ("488d8700010000 c3", Accessor::FieldAddress(256)),
            // mov $0x170,%eax; ret
            ("b870010000 c3", Accessor::Constant(368)),
            // lea 0x10(%rip),%rax; ret
            ("488d0510000000 c3", Accessor::Constant(0x1017)),
            // The start of a CUDA buffer: mov 0x78(%rdi),%rax; mov 0x8(%rax),%rax; ret
            ("488b4778 488b4008 c3", Accessor::Indirect(0x78, 8)),
            // The start of a buffer on several GPUs: movabs $0x1000000000000000,%rax; ret
            (
                "48b80000000000000010 c3",
                Accessor::Constant(0x1000_0000_0000_0000),
            ),
        ] {
            let found = decode(&code(digits), Address(0x1000));
            assert_eq!(found, Some(expected), "{digits}");
        }
    }

    /// The functions are `ggml_op_name`, which returns an entry of a table, and
    /// `ggml_backend_buffer_get_size`, which first checks that its argument isn't null.
    #[test]
    fn accessors_of_various_compilers_are_decoded() {
        for (build, digits, expected) in [
            (
                "GCC 15",
                "f30f1efa 89ff 488d05f0ffffff 488b04f8 c3",
                Accessor::Table(Address(0xffd)),
            ),
            (
                "GCC 13 in Homebrew's package",
                "f30f1efa 488d05659b0800 89ff 488b04f8 c3",
                Accessor::Table(Address(0x8_ab70)),
            ),
            (
                "GCC 16 in the package of NixOS",
                "89ff 488d05a78c0c00 488b04f8 31ff c3",
                Accessor::Table(Address(0xc_9cb0)),
            ),
            (
                "GCC without position-independent code",
                "f30f1efa 89ff 488b04fd00304000 c3",
                Accessor::Table(Address(0x40_3000)),
            ),
            (
                "GCC in a llamafile",
                "6690 89ff 488b04fd20ff4b01 c3",
                Accessor::Table(Address(0x14b_ff20)),
            ),
            (
                "clang",
                "89f8 488d0df0ffffff 488b04c1 c3",
                Accessor::Table(Address(0xff9)),
            ),
            (
                "clang with -march=znver5",
                "488d0df0ffffff 89f8 488b04c1 c3",
                Accessor::Table(Address(0xff7)),
            ),
            (
                "clang with frame pointers",
                "55 4889e5 89f8 488d0df0ffffff 488b04c1 5d c3",
                Accessor::Table(Address(0xffd)),
            ),
            (
                "GCC",
                "f30f1efa 4885ff 7408 488b8780000000 c3",
                Accessor::Field(128),
            ),
            (
                "GCC in a llamafile",
                "6690 4885ff 7405 488b4770 c3",
                Accessor::Field(112),
            ),
            (
                "GCC 16 in the package of NixOS",
                "4885ff 7410 488b8780000000 31d2 31c9 31f6 31ff c3",
                Accessor::Field(128),
            ),
            (
                "GCC with -Os",
                "f30f1efa 4885ff 7522 50 488d0d00000000 31c0 488d1500000000 be0d010000 \
                 488d3d00000000 e800000000 488b8780000000 c3",
                Accessor::Field(128),
            ),
        ] {
            let found = decode(&code(digits), Address(0x1000));
            assert_eq!(found, Some(expected), "{build}: {digits}");
        }
    }

    #[test]
    fn other_functions_are_rejected() {
        for (reason, digits) in [
            ("returns nothing", "55 4889e5 5d c3"),
            ("modifies the field", "8b4704 83c001 c3"),
            ("reads the second argument", "488b4608 c3"),
            ("reads before the struct", "488b47f8 c3"),
            ("reads a constant address", "b800100000 488b4008 c3"),
            ("reads from a cleared register", "31ff 488b4708 c3"),
            ("reads from an unknown table", "89f8 488b04c1 c3"),
            (
                "reads a table with entries of 4 bytes",
                "89ff 488d05f0ffffff 488b04b8 c3",
            ),
            ("writes to memory", "48897df8 488b4708 c3"),
            ("jumps backwards", "4885ff 75fb 488b4708 c3"),
            ("ends in the middle of an instruction", "488b87f800"),
            (
                "rounds the start of a CPU buffer up (GCC)",
                "488b4778 488d501f 4883e2e0 a81f 480f45c2 c3",
            ),
            (
                "rounds the start of a CPU buffer up (clang)",
                "4885ff 7414 488b4f78 488d411f 4883e0e0 f6c11f 480f44c1 c3",
            ),
        ] {
            let found = decode(&code(digits), Address(0x1000));
            assert_eq!(found, None, "{reason}: {digits}");
        }
    }

    #[test]
    fn multiplied_fields_are_found() {
        let gcc = "f30f1efa 488b4710 480faf4718 480faf4720 480faf4728 c3";
        let clang = "488b4718 480faf4710 480faf4720 480faf4728 c3";
        assert_eq!(multiplied_fields(&code(gcc)), Some(16));
        assert_eq!(multiplied_fields(&code(clang)), Some(16));
        let next_function = format!("{clang} 488b4720 c3");
        assert_eq!(multiplied_fields(&code(&next_function)), Some(16));
        let three_fields = "488b4710 480faf4718 480faf4720 c3";
        assert_eq!(multiplied_fields(&code(three_fields)), None);
        let not_consecutive = "488b4710 480faf4718 480faf4720 480faf4730 c3";
        assert_eq!(multiplied_fields(&code(not_consecutive)), None);
    }

    #[test]
    fn offset_is_read_from_the_instruction() {
        // ggml_set_input
        let gcc = code("f30f1efa 8b5750 85d2 7508 838f9400000001 c3");
        let clang = code("837f5000 7508 808f9400000001 c3");
        let set_flag: &[&[u8]] = &[&[0x83, 0x8f], &[0x80, 0x8f]];
        assert_eq!(accessed_field(&gcc, set_flag, 4), Some(148));
        assert_eq!(accessed_field(&clang, set_flag, 4), Some(148));
        assert_eq!(accessed_field(&clang, &[&[0x83, 0x7f]], 1), Some(80));
        // The offset continues after the bytes that were read.
        assert_eq!(accessed_field(&clang[..10], set_flag, 4), None);
        assert_eq!(accessed_field(&[0xc3], set_flag, 4), None);
    }

    #[test]
    fn array_offset_is_read_from_the_accessor() {
        for (build, digits) in [
            (
                "Ubuntu's package, b8681",
                "f30f1efa 55 4889e5 4885ff 7434 85f6 780f 397704 7e0a 4863f6 5d 488b44f708 c3",
            ),
            (
                "ik_llama.cpp 34eb4f67",
                "f30f1efa 85f6 780e 397704 7e09 4863f6 488b44f708 c3 50 488d0d4280f601",
            ),
            (
                "clang",
                "50 4885ff 7433 85f6 780e 3b7704 7d09 89f0 488b44c708 59 c3",
            ),
        ] {
            assert_eq!(array_offset(&code(digits)), Some(8), "{build}");
        }
        for (reason, digits) in [
            ("reads from the second argument", "488b44c608 c3"),
            ("has elements of 4 bytes", "488b44b708 c3"),
            ("reads before the struct", "488b44f7f8 c3"),
            ("has no array", "c3"),
        ] {
            assert_eq!(array_offset(&code(digits)), None, "{reason}");
        }
    }
}
