//! Attaches the eBPF programs to functions of this process.

use std::{fs, path::PathBuf, process};

use tt_probe::{Attached, Loaded, Program};

/// Returns the file that contains the code at this address, and the offset in it.
fn place(address: u64) -> (PathBuf, usize) {
    let maps = fs::read_to_string("/proc/self/maps").unwrap();
    let hex = |text: &str| u64::from_str_radix(text, 16).unwrap();
    let line = maps
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>())
        .find(|l| {
            let (start, end) = l[0].split_once('-').unwrap();
            (hex(start)..hex(end)).contains(&address)
        });
    let line = line.unwrap();
    let offset = address - hex(line[0].split_once('-').unwrap().0) + hex(line[2]);
    (PathBuf::from(line[5]), usize::try_from(offset).unwrap())
}

pub fn attach(programs: &Loaded<'_>, program: Program, address: u64) -> Attached {
    let (file, offset) = place(address);
    let pid = i32::try_from(process::id()).unwrap();
    programs.attach(program, pid, &file, offset).unwrap()
}
