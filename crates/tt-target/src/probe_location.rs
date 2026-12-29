//! Finds safe locations for probes. The kernel reads the instruction under a probe from the
//! library's file, and a breakpoint at a wrong address would corrupt what the engine computes. So
//! every location is checked: the file and the memory must contain the same code, and an
//! instruction must start there.

use std::{fs::File, io, os::unix::fs::FileExt};

use tt_probe::{AttachedProbe, Probe, Programs};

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
}

impl ProbeLocation {
    /// Attaches a program to this location, for one process and all of its threads.
    pub fn attach(
        &self,
        programs: &Programs<'_>,
        program: Probe,
        process: Process,
    ) -> Result<AttachedProbe, tt_probe::Error> {
        programs.attach(program, process.0, &fd_path(&self.file), self.offset)
    }
}

/// `int3`. It replaces the first byte of an instruction in memory if another tool has already set a
/// probe there.
const BREAKPOINT: u8 = 0xcc;
/// Number of bytes to compare.
const CODE_BYTES: usize = 16;

/// Reads the code at this address, and checks that it's the same in the library's file and in
/// memory. Other tools can have set a probe at the offsets in `probed`. Also returns the location of
/// the first byte.
fn read_code(
    process: Process,
    maps: &Mappings,
    address: Address,
    probed: &[usize],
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
    let is_same =
        |i: usize| code[i] == memory[i] || (memory[i] == BREAKPOINT && probed.contains(&i));
    if !(0..code.len()).all(is_same) {
        return Err(format!(
            "the code at {address} differs from {}",
            mapping.path
        ));
    }
    let offset = usize::try_from(offset).map_err(|_| "the file is too large".to_string())?;
    Ok((ProbeLocation { file, offset }, code))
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
/// instruction, or the second one if the function starts with `endbr64` and a `push`. The kernel
/// can emulate a `push`, while it has to single-step other instructions, which costs a second
/// exception. In both cases the stack pointer and the arguments are unchanged when the probe fires.
/// KERNEL(7.0, 7.4): arch/x86/kernel/uprobes.c push_setup_xol_ops
pub fn function_entry(
    process: Process,
    maps: &Mappings,
    address: Address,
) -> Result<ProbeLocation, String> {
    const ENDBR64: [u8; 4] = [0xf3, 0x0f, 0x1e, 0xfa];
    let second = ENDBR64.len();
    let (mut location, code) = read_code(process, maps, address, &[0, second])?;
    // Otherwise the code belongs to the next library, and the address can be in the middle of an
    // instruction.
    check_still_mapped(process, maps, address)?;
    if code.starts_with(&ENDBR64) && is_push(&code[second..]) {
        location.offset += second;
    }
    Ok(location)
}

/// Whether the code starts with the `push` of a register.
fn is_push(code: &[u8]) -> bool {
    matches!(code, [0x50..=0x57, ..] | [0x41, 0x50..=0x57, ..])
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
    let (mut location, code) = read_code(process, maps, start, &[MAX_CALL_BYTES])?;
    if !ends_with_call(&code[..MAX_CALL_BYTES]) {
        return Err(format!("there is no call instruction before {address}"));
    }
    location.offset += MAX_CALL_BYTES;
    Ok(location)
}

/// Whether these bytes end with a call instruction.
fn ends_with_call(code: &[u8]) -> bool {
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
        let address = map_code(&first, None).unwrap();
        let maps = process.mappings().unwrap();
        let location = function_entry(process, &maps, address).unwrap();
        map_code(&second, Some(address)).unwrap();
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
        let address = map_code(&first, None).unwrap();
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
            map_code(&second, Some(address)).unwrap();
            let error = return_address(process, &maps, after_call).unwrap_err();
            let expected = format!("the library at {} was unloaded", address.plus(8));
            assert_eq!(error, expected);
        };
        // The permissions of the other tests stay the same.
        thread::scope(|scope| scope.spawn(check).join().unwrap());
        fs::remove_dir_all(&dir).unwrap();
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
