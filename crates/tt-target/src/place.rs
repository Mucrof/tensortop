//! Where a probe may go. The kernel takes the instruction under a probe from the library's file, and
//! a wrong place would change what the engine computes. So every place is checked: the file and the
//! memory hold the same code there, and an instruction begins there.

use std::{fs::File, os::unix::fs::FileExt, path::PathBuf};

use crate::{
    memory::{Address, Mapping, Mappings, Process},
    system::open_file,
};

/// A checked place for a probe.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Place {
    /// The name under which the kernel is given the file.
    pub file: PathBuf,
    pub offset: usize,
}

/// Several tools can have a probe on one instruction, and then this stands in the memory in the
/// place of its first byte.
const BREAKPOINT: u8 = 0xcc;

/// The file behind an address of the engine. The link in `map_files` leads to it also when it is
/// deleted or lies in a container.
fn library(
    process: Process,
    maps: &Mappings,
    address: Address,
) -> Result<(&Mapping, PathBuf, File), String> {
    let mapping = maps
        .at(address)
        .filter(|m| m.file.is_some() && m.executable);
    let mapping =
        mapping.ok_or_else(|| format!("{address} does not lie in the code of a library"))?;
    let link = process.file(&format!(
        "map_files/{:x}-{:x}",
        mapping.start.0, mapping.end.0
    ));
    let file = open_file(&link).map_err(|why| format!("{}: {why}", link.display()))?;
    Ok((mapping, link, file))
}

/// The start of a function, or the push of a register right behind its first instruction. The
/// kernel carries out a push by itself, and any other instruction costs a second exception.
/// Neither has moved the stack pointer or touched the arguments when the probe is hit.
/// KERNEL(7.0, 7.4): arch/x86/kernel/uprobes.c push_setup_xol_ops
pub fn of_function(process: Process, maps: &Mappings, address: Address) -> Result<Place, String> {
    const ENDBR64: [u8; 4] = [0xf3, 0x0f, 0x1e, 0xfa];
    let (mapping, link, file) = library(process, maps, address)?;
    let offset = mapping.in_file(address);
    let mut code = [0; 16];
    file.read_exact_at(&mut code, offset)
        .map_err(|why| format!("{}: {why}", mapping.path))?;
    let memory: [u8; 16] = process
        .read(address)
        .map_err(|why| format!("the code at {address}: {why}"))?;
    let second = ENDBR64.len();
    let same =
        |i: usize| code[i] == memory[i] || (memory[i] == BREAKPOINT && (i == 0 || i == second));
    if !(0..code.len()).all(same) {
        return Err(format!(
            "the code at {address} is not the one in {}",
            mapping.path
        ));
    }
    let skip = if code.starts_with(&ENDBR64) && is_push(&code[second..]) {
        second
    } else {
        0
    };
    let offset = usize::try_from(offset).map_err(|_| "the file is too long".to_string())?;
    Ok(Place {
        file: link,
        offset: offset + skip,
    })
}

/// Whether the code begins with the push of one register.
fn is_push(code: &[u8]) -> bool {
    matches!(code, [0x50..=0x57, ..] | [0x41, 0x50..=0x57, ..])
}

/// The instruction that a call returns to. A call has to end right in front of it. What follows it
/// differs from build to build.
pub fn of_return(process: Process, maps: &Mappings, address: Address) -> Result<Place, String> {
    const FRONT: usize = 8;
    let (mapping, link, file) = library(process, maps, address)?;
    let offset = usize::try_from(mapping.in_file(address))
        .ok()
        .filter(|at| *at >= FRONT);
    let offset = offset.ok_or("the address lies at the start of the file")?;
    let mut code = [0; FRONT + 8];
    let from = u64::try_from(offset - FRONT).map_err(|why| why.to_string())?;
    file.read_exact_at(&mut code, from)
        .map_err(|why| format!("{}: {why}", mapping.path))?;
    let front = Address(address.0.wrapping_sub(8));
    let memory: [u8; FRONT + 8] = process
        .read(front)
        .map_err(|why| format!("{address}: {why}"))?;
    let same = |i: usize| code[i] == memory[i] || (memory[i] == BREAKPOINT && i == FRONT);
    if !(0..code.len()).all(same) {
        return Err(format!(
            "the code around {address} is not the one in {}",
            mapping.path
        ));
    }
    if !ends_with_call(&code[..FRONT]) {
        return Err(format!("no call ends in front of {address}"));
    }
    Ok(Place { file: link, offset })
}

/// Whether a call instruction ends where these bytes end.
fn ends_with_call(code: &[u8]) -> bool {
    let ends = |bytes: usize| code.len().checked_sub(bytes).map(|at| &code[at..]);
    if let Some([0xe8, ..]) = ends(5) {
        return true;
    }
    // A call through a register or through memory is ff, then a byte whose middle bits are 010. The
    // other bits say what follows.
    let length = |form: u8| {
        let address_byte = usize::from(form & 0xc0 != 0xc0 && form & 7 == 4);
        let distance = match form & 0xc0 {
            0x00 if form & 7 == 5 => 4,
            0x40 => 1,
            0x80 => 4,
            _ => 0,
        };
        2 + address_byte + distance
    };
    (2..=7).any(|bytes| {
        matches!(ends(bytes), Some([0xff, form, ..]) if form & 0x38 == 0x10 && length(*form) == bytes)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_call_is_recognised_by_the_bytes_in_front_of_its_return_address() {
        // From an assembler: call rel32; call *%rax; call *%r12; call *0x10(%rax);
        // call *disp32(%rip); call *0x8(%rsp); call *0x100(%rbx); call *(%rax,%rcx,8).
        for code in [
            [0x90, 0x90, 0x90, 0xe8, 1, 2, 3, 4],
            [0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0xff, 0xd0],
            [0x90, 0x90, 0x90, 0x90, 0x90, 0x41, 0xff, 0xd4],
            [0x90, 0x90, 0x90, 0x90, 0x90, 0xff, 0x50, 0x10],
            [0x90, 0x90, 0xff, 0x15, 0x34, 0x12, 0x00, 0x00],
            [0x90, 0x90, 0x90, 0x90, 0xff, 0x54, 0x24, 0x08],
            [0x90, 0x90, 0xff, 0x93, 0x00, 0x01, 0x00, 0x00],
            [0x90, 0x90, 0x90, 0x90, 0x90, 0xff, 0x14, 0xc8],
        ] {
            assert!(ends_with_call(&code), "{code:02x?}");
        }
        // A jump through a register, a push, and plain instructions are no calls.
        for code in [
            [0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0xff, 0xe0],
            [0x90, 0x90, 0x90, 0x90, 0x90, 0x41, 0x57, 0x41],
            [0x48, 0x89, 0xc7, 0x48, 0x89, 0xc7, 0x31, 0xc0],
        ] {
            assert!(!ends_with_call(&code), "{code:02x?}");
        }
    }
}
