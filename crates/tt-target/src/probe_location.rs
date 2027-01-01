//! Finds safe locations for probes. The kernel reads the instruction under a probe from the
//! library's file, and a breakpoint at a wrong address would corrupt what the engine computes. So
//! every location is checked: the file and the memory must contain the same code, and an
//! instruction must start there.

use std::{fs::File, io, os::unix::fs::FileExt};

use tt_probe::{AttachedProbe, EntryStack, Probe, Programs};

use crate::{
    memory::{Address, Mappings, Process},
    system::{fd_path, open_path, reopen},
};

/// A verified probe location.
#[derive(Debug)]
pub struct ProbeLocation {
    /// The file that was checked, opened with `O_PATH`. By now, the engine can have mapped another
    /// library in its place.
    file: File,
    offset: usize,
    stack: EntryStack,
}

impl ProbeLocation {
    /// Attaches a program to this location, for one process and all of its threads.
    pub fn attach(
        &self,
        programs: &Programs<'_>,
        program: Probe,
        process: Process,
    ) -> Result<AttachedProbe, tt_probe::Error> {
        let file = fd_path(&self.file);
        programs.attach(program, process.0, &file, self.offset, self.stack)
    }
}

/// `int3`. It replaces the first byte of an instruction in memory if another tool has already set a
/// probe there.
const BREAKPOINT: u8 = 0xcc;
/// Number of bytes to compare. This is enough for the longest start of a function that
/// [`first_push`] knows.
const CODE_BYTES: usize = 25;

/// Reads the code at this address, and checks that it's the same in the library's file and in
/// memory. Other tools can have set a probe at the offsets that `probed` returns for this code. Also
/// returns the location of the first byte.
fn read_code(
    process: Process,
    maps: &Mappings,
    address: Address,
    probed: impl FnOnce(&[u8]) -> [usize; 2],
) -> Result<(ProbeLocation, [u8; CODE_BYTES]), String> {
    let mapping = maps
        .at(address)
        .filter(|mapping| mapping.file.is_some() && mapping.executable);
    let mapping = mapping.ok_or_else(|| format!("{address} is not in the code of a library"))?;
    // This link works even if the file was deleted or is inside a container.
    let link = process.file(&format!(
        "map_files/{:x}-{:x}",
        mapping.start.0, mapping.end.0
    ));
    let file = open_path(&link).map_err(|error| format!("{}: {error}", link.display()))?;
    let offset = mapping.file_offset(address);
    let memory: [u8; CODE_BYTES] = process
        .read(address)
        .map_err(|error| format!("cannot read the code at {address}: {error}"))?;
    let mut code = [0; CODE_BYTES];
    let is_read = reopen(&file).and_then(|file| file.read_exact_at(&mut code, offset));
    match is_read {
        // In an AppImage, even root can't read the file. A probe can still be attached, because the
        // kernel only resolves the path for that. The memory has the same content as the file, as
        // long as the library is still mapped there.
        // KERNEL(7.0, 7.4): kernel/trace/trace_uprobe.c create_local_trace_uprobe
        Err(error) if error.kind() == io::ErrorKind::PermissionDenied => {
            check_still_mapped(process, maps, address)?;
            code = memory;
        }
        is_read => is_read.map_err(|error| format!("{}: {error}", mapping.path))?,
    }
    let probed = probed(&code);
    let is_same =
        |i: usize| code[i] == memory[i] || (memory[i] == BREAKPOINT && probed.contains(&i));
    if !(0..code.len()).all(is_same) {
        return Err(format!(
            "the code at {address} differs from {}",
            mapping.path
        ));
    }
    let offset = usize::try_from(offset).map_err(|_| "the file is too large".to_string())?;
    let location = ProbeLocation {
        file,
        offset,
        stack: EntryStack::Rsp,
    };
    Ok((location, code))
}

/// Returns an error if the mapping at this address has changed since `maps` was read. At startup, an
/// engine loads several libraries one after the other, often at the same address.
fn check_still_mapped(process: Process, maps: &Mappings, address: Address) -> Result<(), String> {
    let now = process.mappings().unwrap_or_default();
    if now.at(address) != maps.at(address) {
        return Err(format!("the library at {address} was unloaded"));
    }
    Ok(())
}

/// Returns the probe location for a function that was found with these mappings. That's its first
/// instruction, or the first `push` if only known instructions come before it. The kernel can
/// emulate a `push`, while it has to single-step other instructions, which costs a second
/// exception. In both cases, all arguments are still in place when the probe fires.
/// KERNEL(7.0, 7.4): arch/x86/kernel/uprobes.c push_setup_xol_ops
pub fn function_entry(
    process: Process,
    maps: &Mappings,
    address: Address,
) -> Result<ProbeLocation, String> {
    let find = |code: &[u8]| first_push(code).unwrap_or((0, EntryStack::Rsp));
    let (mut location, code) = read_code(process, maps, address, |code| [0, find(code).0])?;
    // Otherwise the code belongs to the next library, and the address can be in the middle of an
    // instruction.
    check_still_mapped(process, maps, address)?;
    let (offset, stack) = find(&code);
    location.offset += offset;
    location.stack = stack;
    Ok(location)
}

/// Returns the offset of the first `push` of a register at the start of a function, and where the
/// original stack pointer is at this point. Returns `None` if there is an unknown instruction before
/// it, because the start of the next one can't be determined then.
pub fn first_push(code: &[u8]) -> Option<(usize, EntryStack)> {
    let offset_of = |rest: &[u8]| code.len() - rest.len();
    // endbr64, or xchg %ax,%ax, a NOP that -fpatchable-function-entry adds
    let nops: [&[u8]; 2] = [&[0xf3, 0x0f, 0x1e, 0xfa], &[0x66, 0x90]];
    let start = nops.iter().find_map(|nop| code.strip_prefix(*nop));
    let start = start.unwrap_or(code);
    if let [0x50..=0x57, ..] | [0x41, 0x50..=0x57, ..] = start {
        return Some((offset_of(start), EntryStack::Rsp));
    }
    // GCC starts a function like this if a local variable needs more alignment than the stack has,
    // which is common in code for AVX.
    // lea 0x8(%rsp),%r10
    let rest = start.strip_prefix(&[0x4c, 0x8d, 0x54, 0x24, 0x08])?;
    // and $-32,%rsp, or another power of two
    let [0x48, 0x83, 0xe4, 0x80 | 0xc0 | 0xe0 | 0xf0, rest @ ..] = rest else {
        return None;
    };
    // GCC moves these two instructions of `iqk_mul_mat_moe` between the others. They don't change any
    // argument. Only versions before 0488a1f9 have the second one.
    // vpxor %xmm0,%xmm0,%xmm0
    let rest = rest.strip_prefix(&[0xc5, 0xf9, 0xef, 0xc0]).unwrap_or(rest);
    // mov %r8d,%r11d
    let rest = rest.strip_prefix(&[0x45, 0x89, 0xc3]).unwrap_or(rest);
    // push -0x8(%r10), a copy of the return address
    let rest = rest.strip_prefix(&[0x41, 0xff, 0x72, 0xf8])?;
    // push %rbp
    rest.starts_with(&[0x55])
        .then(|| (offset_of(rest), EntryStack::R10))
}

/// Returns the probe location for the return address of a call. A call instruction must end right
/// before it. The instruction at the address can be anything, because it differs between builds.
pub fn return_address(
    process: Process,
    maps: &Mappings,
    address: Address,
) -> Result<ProbeLocation, String> {
    const MAX_CALL_BYTES: usize = 8;
    let start = Address(address.0.wrapping_sub(8));
    let (mut location, code) = read_code(process, maps, start, |_| [MAX_CALL_BYTES; 2])?;
    if !ends_with_call(&code[..MAX_CALL_BYTES]) {
        return Err(format!("there is no call instruction before {address}"));
    }
    location.offset += MAX_CALL_BYTES;
    Ok(location)
}

/// Whether these bytes end with a call instruction.
pub fn ends_with_call(code: &[u8]) -> bool {
    let last_bytes = |bytes: usize| code.len().checked_sub(bytes).map(|at| &code[at..]);
    if let Some([0xe8, ..]) = last_bytes(5) {
        return true;
    }
    // An indirect call is `ff /2`: the middle bits of the ModRM byte are 010. The other bits
    // determine the length.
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
        matches!(last_bytes(bytes), Some([0xff, form, ..]) if form & 0x38 == 0x10 && length(*form) == bytes)
    })
}

#[cfg(test)]
mod tests {
    use std::{env, fs, os::unix::fs::PermissionsExt, thread};

    use super::*;
    use crate::system::{map_code, respect_file_permissions};

    /// Both libraries contain valid code at this address, but not of the same function.
    #[test]
    #[ignore = "needs root"]
    fn root_library_that_replaces_the_checked_one_is_not_probed() {
        let dir = env::temp_dir().join(format!("tensortop-replaced-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let [first, second] = [0x90, 0x50].map(|instruction: u8| {
            let path = dir.join(instruction.to_string());
            fs::write(&path, [instruction; 4096]).unwrap();
            File::open(path).unwrap()
        });
        let process = Process::current();
        let address = map_code(&first, 0, None).unwrap();
        let maps = process.mappings().unwrap();
        let location = function_entry(process, &maps, address).unwrap();
        map_code(&second, 0, Some(address)).unwrap();
        let later = function_entry(process, &maps, address);
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(fs::read(fd_path(&location.file)).unwrap(), [0x90; 4096]);
        let expected = format!("the library at {address} was unloaded");
        assert_eq!(later.unwrap_err(), expected);
        let maps = process.mappings().unwrap();
        assert!(function_entry(process, &maps, address).is_ok());
    }

    /// As in an AppImage, where even root can't open the libraries of the engine.
    #[test]
    #[ignore = "needs root"]
    fn root_code_of_an_unreadable_library_is_checked_in_memory() {
        // endbr64; push %rbp; 6 nops; call rel32; nops
        let mut code = [0x90; 4096];
        code[..5].copy_from_slice(&[0xf3, 0x0f, 0x1e, 0xfa, 0x55]);
        code[11..16].copy_from_slice(&[0xe8, 0, 0, 0, 0]);
        let dir = env::temp_dir().join(format!("tensortop-unreadable-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let [first, second] = ["first", "second"].map(|name| {
            let path = dir.join(name);
            fs::write(&path, code).unwrap();
            let file = File::open(&path).unwrap();
            fs::set_permissions(path, fs::Permissions::from_mode(0o000)).unwrap();
            file
        });
        let process = Process::current();
        let address = map_code(&first, 0, None).unwrap();
        let maps = process.mappings().unwrap();
        let check = || {
            respect_file_permissions().unwrap();
            let entry = function_entry(process, &maps, address).unwrap();
            let refused = File::open(fd_path(&entry.file)).unwrap_err().kind();
            assert_eq!(
                (entry.offset, refused),
                (4, io::ErrorKind::PermissionDenied)
            );
            let after_call = address.plus(16);
            let after = return_address(process, &maps, after_call).unwrap();
            assert_eq!(after.offset, 16);
            map_code(&second, 0, Some(address)).unwrap();
            let error = return_address(process, &maps, after_call).unwrap_err();
            let expected = format!("the library at {} was unloaded", address.plus(8));
            assert_eq!(error, expected);
        };
        // The permissions of the other tests stay the same.
        thread::scope(|scope| scope.spawn(check).join().unwrap());
        fs::remove_dir_all(&dir).unwrap();
    }

    /// The code is from different builds of llama.cpp and ik_llama.cpp.
    #[test]
    fn first_push_is_only_found_after_known_instructions() {
        const ENDBR64: &[u8] = &[0xf3, 0x0f, 0x1e, 0xfa];
        const PATCHABLE: &[u8] = &[0x66, 0x90];
        const SAVE_STACK: &[u8] = &[0x4c, 0x8d, 0x54, 0x24, 0x08];
        const ALIGN_TO_32: &[u8] = &[0x48, 0x83, 0xe4, 0xe0];
        const ALIGN_TO_128: &[u8] = &[0x48, 0x83, 0xe4, 0x80];
        const CLEAR_XMM0: &[u8] = &[0xc5, 0xf9, 0xef, 0xc0];
        const COPY_R8_TO_R11: &[u8] = &[0x45, 0x89, 0xc3];
        const COPY_RETURN_ADDRESS: &[u8] = &[0x41, 0xff, 0x72, 0xf8];
        // push %rbp; mov %rsp,%rbp
        const FRAME: &[u8] = &[0x55, 0x48, 0x89, 0xe5];
        // push %r15; push %r14
        const PUSH_R15: &[u8] = &[0x41, 0x57, 0x41, 0x56];
        // sub $0x18,%rsp
        const RESERVE: &[u8] = &[0x48, 0x83, 0xec, 0x18];
        let (rsp, r10) = (EntryStack::Rsp, EntryStack::R10);
        let realigned = [SAVE_STACK, ALIGN_TO_32, COPY_RETURN_ADDRESS, FRAME].concat();
        for (code, expected) in [
            ([ENDBR64, FRAME].concat(), Some((4, rsp))),
            ([ENDBR64, PUSH_R15].concat(), Some((4, rsp))),
            (FRAME.to_vec(), Some((0, rsp))),
            // A llamafile
            ([PATCHABLE, FRAME].concat(), Some((2, rsp))),
            ([ENDBR64, RESERVE, FRAME].concat(), None),
            ([ENDBR64, &realigned].concat(), Some((17, r10))),
            (realigned.clone(), Some((13, r10))),
            (
                [
                    ENDBR64,
                    SAVE_STACK,
                    ALIGN_TO_128,
                    CLEAR_XMM0,
                    &realigned[9..],
                ]
                .concat(),
                Some((21, r10)),
            ),
            (
                [
                    ENDBR64,
                    SAVE_STACK,
                    ALIGN_TO_32,
                    CLEAR_XMM0,
                    COPY_R8_TO_R11,
                    &realigned[9..],
                ]
                .concat(),
                Some((CODE_BYTES - 1, r10)),
            ),
            // The function can still use the arguments after it has aligned the stack, but an
            // unknown instruction could have changed them.
            (
                [SAVE_STACK, ALIGN_TO_32, RESERVE, &realigned[9..]].concat(),
                None,
            ),
            ([SAVE_STACK, &realigned[9..]].concat(), None),
            ([SAVE_STACK, ALIGN_TO_32, FRAME].concat(), None),
            (realigned[..12].to_vec(), None),
        ] {
            assert_eq!(first_push(&code), expected, "{code:02x?}");
        }
    }

    #[test]
    fn calls_are_recognized_by_the_bytes_before_the_return_address() {
        // Assembler output for: call rel32; call *%rax; call *%r12; call *0x10(%rax);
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
        // Not calls: an indirect jump, a push, and mov and xor instructions.
        for code in [
            [0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0xff, 0xe0],
            [0x90, 0x90, 0x90, 0x90, 0x90, 0x41, 0x57, 0x41],
            [0x48, 0x89, 0xc7, 0x48, 0x89, 0xc7, 0x31, 0xc0],
        ] {
            assert!(!ends_with_call(&code), "{code:02x?}");
        }
    }
}
