//! The memory of the engine: what is mapped where, and reading it.

use std::{
    fs, io,
    path::{Path, PathBuf},
    time::Duration,
};

use crate::system;

/// An address in the engine.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Address(pub u64);

impl Address {
    pub const NONE: Address = Address(0);

    /// Such an address may come from memory that is being written, so it can be anything.
    pub fn plus(self, bytes: u64) -> Address {
        Address(self.0.wrapping_add(bytes))
    }

    pub fn is_none(self) -> bool {
        self == Address::NONE
    }
}

impl std::fmt::Debug for Address {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:#x}", self.0)
    }
}

impl std::fmt::Display for Address {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:#x}", self.0)
    }
}

/// A file as the list of mappings names it: the device and the number of the file on it. `stat`
/// can name another device for the same file.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct FileId {
    pub device: String,
    pub inode: u64,
}

/// One line of `/proc/PID/maps`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Mapping {
    pub start: Address,
    pub end: Address,
    pub writable: bool,
    pub executable: bool,
    /// Where in the file it begins.
    pub offset_bytes: u64,
    /// None for ordinary memory.
    pub file: Option<FileId>,
    pub path: String,
}

impl Mapping {
    pub fn holds(&self, address: Address) -> bool {
        (self.start..self.end).contains(&address)
    }

    /// The place in the file that lies at this address.
    pub fn in_file(&self, address: Address) -> u64 {
        address
            .0
            .wrapping_sub(self.start.0)
            .wrapping_add(self.offset_bytes)
    }
}

/// All mappings of a process, in ascending order.
#[derive(Clone, PartialEq, Eq, Default, Debug)]
pub struct Mappings(Vec<Mapping>);

impl Mappings {
    /// Reads such a list. The path of a file is a row of bytes, so what is no text in it is replaced.
    pub fn read(list: &Path) -> io::Result<Mappings> {
        fs::read(list).map(|bytes| Mappings::parse(&String::from_utf8_lossy(&bytes)))
    }

    pub fn parse(text: &str) -> Mappings {
        let hex = |text: &str| u64::from_str_radix(text, 16).ok();
        let line = |line: &str| {
            // The path is the rest of the line and can hold spaces.
            let mut parts = line.splitn(6, ' ');
            let (start, end) = parts.next()?.split_once('-')?;
            let (rights, offset) = (parts.next()?, parts.next()?);
            let (device, inode) = (parts.next()?.to_string(), parts.next()?.parse().ok()?);
            Some(Mapping {
                start: Address(hex(start)?),
                end: Address(hex(end)?),
                writable: rights.contains('w'),
                executable: rights.contains('x'),
                offset_bytes: hex(offset)?,
                file: (inode != 0).then_some(FileId { device, inode }),
                path: parts.next().unwrap_or("").trim_start().to_string(),
            })
        };
        Mappings(text.lines().filter_map(line).collect())
    }

    pub fn iter(&self) -> impl Iterator<Item = &Mapping> {
        self.0.iter()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn at(&self, address: Address) -> Option<&Mapping> {
        let after = self.0.partition_point(|m| m.start <= address);
        self.0[..after].last().filter(|m| m.holds(address))
    }

    /// The mappings that begin at this one, up to the end.
    pub fn from(&self, index: usize) -> &[Mapping] {
        self.0.get(index..).unwrap_or_default()
    }
}

/// A process, by its number.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Process(pub i32);

/// A piece of its memory: where it begins, and how many bytes it has.
pub type Piece = (Address, usize);

/// What the kernel's list of processes says about one of them. Times are in ticks.
pub struct Stat {
    /// The name of the program, cut after 15 bytes.
    pub program: String,
    pub parent: u32,
    /// Only its number is left, until its parent has asked how it ended.
    pub is_over: bool,
    /// The processor time of all its threads.
    pub used_ticks: u64,
    /// Since the machine was started.
    pub started_ticks: u64,
}

impl Stat {
    /// How long ago the process was started.
    pub fn age(&self) -> Duration {
        let now = Duration::from_nanos(system::boot_ns());
        now.saturating_sub(system::time_of(self.started_ticks))
    }

    /// Whether that was just now. Somebody wants to use it then.
    pub fn is_new(&self) -> bool {
        self.age() < Duration::from_secs(2)
    }
}

impl Process {
    /// None when the process is gone.
    /// KERNEL(7.0, 7.4): fs/proc/array.c do_task_stat
    pub fn stat(self) -> Option<Stat> {
        let line = fs::read(self.file("stat")).ok()?;
        let line = String::from_utf8_lossy(&line);
        // The name of the program stands in brackets and can hold anything, brackets too.
        let (front, behind) = line.rsplit_once(')')?;
        let fields: Vec<&str> = behind.split_whitespace().collect();
        let number = |no: usize| fields.get(no)?.parse::<u64>().ok();
        Some(Stat {
            program: front.split_once('(')?.1.to_owned(),
            parent: fields.get(1)?.parse().ok()?,
            is_over: matches!(*fields.first()?, "Z" | "X"),
            // In user mode, and in the kernel.
            used_ticks: number(11)?.checked_add(number(12)?)?,
            started_ticks: number(19)?,
        })
    }

    /// This one.
    #[cfg(test)]
    pub fn own() -> Process {
        Process(i32::try_from(std::process::id()).unwrap())
    }

    /// What it was started with, the name of the program first.
    pub fn arguments(self) -> Vec<String> {
        let line = fs::read(self.file("cmdline")).unwrap_or_default();
        let argument = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
        let line = line.strip_suffix(b"\0").unwrap_or(&line);
        line.split(|byte| *byte == 0).map(argument).collect()
    }

    /// Something under `/proc/PID`.
    pub fn file(self, name: &str) -> PathBuf {
        PathBuf::from(format!("/proc/{}/{name}", self.0))
    }

    pub fn mappings(self) -> io::Result<Mappings> {
        Mappings::read(&self.file("maps"))
    }

    pub fn read_pieces(self, pieces: &[Piece], into: &mut [u8]) -> io::Result<()> {
        let pieces: Vec<(u64, usize)> = pieces.iter().map(|(at, bytes)| (at.0, *bytes)).collect();
        system::read_memory(self.0, &pieces, into)
    }

    pub fn read<const N: usize>(self, at: Address) -> io::Result<[u8; N]> {
        let mut bytes = [0; N];
        self.read_pieces(&[(at, N)], &mut bytes)?;
        Ok(bytes)
    }

    pub fn u64(self, at: Address) -> io::Result<u64> {
        self.read(at).map(u64::from_le_bytes)
    }

    pub fn u32(self, at: Address) -> io::Result<u32> {
        self.read(at).map(u32::from_le_bytes)
    }

    pub fn address(self, at: Address) -> io::Result<Address> {
        self.u64(at).map(Address)
    }

    /// The bytes that lie there, up to so many. There are fewer when the memory ends before.
    pub fn read_up_to(self, at: Address, most: usize) -> io::Result<Vec<u8>> {
        let mut bytes = vec![0; most];
        let count = system::read_up_to(self.0, at.0, &mut bytes)?;
        bytes.truncate(count);
        Ok(bytes)
    }

    /// A text that ends with a zero, of at most 128 bytes.
    pub fn text(self, at: Address) -> io::Result<String> {
        let mut text = self.read_up_to(at, 128)?;
        let end = text.iter().position(|byte| *byte == 0);
        text.truncate(end.ok_or(io::ErrorKind::InvalidData)?);
        String::from_utf8(text).map_err(|_| io::ErrorKind::InvalidData.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::files::tests::Shell;

    /// A program can give itself any name, and even one that is no text.
    #[test]
    fn a_strange_name_does_not_hide_what_stands_behind_it() {
        let mut shell = Shell::new(&[]);
        // It computes until the kernel has counted something.
        let name = "printf ') Z 1 \\377(' > /proc/$$/comm\n";
        shell.run(format!(
            "{name}i=0; while [ $i -lt 100000 ]; do i=$((i+1)); done\n"
        ));
        let stat = shell.process().stat().unwrap();
        assert_eq!(stat.program, ") Z 1 \u{fffd}(");
        assert_eq!(stat.parent, std::process::id());
        assert!(stat.used_ticks > 0 && !stat.is_over);
        let own = Process::own().stat().unwrap();
        assert!(own.started_ticks > 0 && own.started_ticks <= stat.started_ticks);
    }

    #[test]
    fn a_line_keeps_a_path_with_spaces() {
        let maps = Mappings::parse(
            "7f0000000000-7f0000001000 r-xp 00002000 08:01 1234                       /a b/lib x.so\n\
             7f0000002000-7f0000003000 rw-p 00000000 00:00 0 \n\
             7f0000004000-7f0000005000 rw-p 00000000 00:00 0                          [heap]\n",
        );
        let lines: Vec<&Mapping> = maps.iter().collect();
        assert_eq!((lines.len(), lines[0].path.as_str()), (3, "/a b/lib x.so"));
        assert!(lines[0].executable && lines[1].path.is_empty() && lines[2].path == "[heap]");
        assert_eq!(
            lines.iter().map(|m| m.writable).collect::<Vec<_>>(),
            [false, true, true]
        );
        assert_eq!(lines[1].file, None);
        let (last, behind) = (Address(0x7f00_0000_0fff), Address(0x7f00_0000_1000));
        assert_eq!(
            maps.at(last).and_then(|m| m.file.as_ref()).map(|f| f.inode),
            Some(1234)
        );
        assert_eq!(lines[0].in_file(last), 0x2fff);
        assert_eq!(maps.at(behind), None);
    }
}
