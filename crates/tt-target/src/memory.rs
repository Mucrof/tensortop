//! Access to the engine process: its mappings, its memory, and its other files under `/proc/PID`.

use std::{
    fs::{self, File},
    io::{self, Read},
    ops::Range,
    path::{Path, PathBuf},
    time::Duration,
};

use crate::system;

/// An address in the engine process.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Address(pub u64);

impl Address {
    pub const NONE: Address = Address(0);

    /// Wraps on overflow, because an address read while the engine changes it can be garbage.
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

/// Identifies a file by device and inode, as listed in `/proc/PID/maps`. `stat` can report another
/// device for the same file.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct FileId {
    pub device: String,
    pub inode: u64,
}

/// Device files of GPU drivers.
const GPU_DEVICES: [&str; 3] = ["/dev/dri/", "/dev/kfd", "/dev/nvidia"];
/// Names of memory that the kernel implements with an internal file, so that it has an inode:
/// `memfd_create`, `MAP_SHARED | MAP_ANONYMOUS` and `MAP_ANONYMOUS | MAP_HUGETLB`. GPU drivers use
/// the first two for host memory, ik_llama.cpp uses the third with `-thp`.
/// KERNEL(7.0, 7.4): mm/memfd.c MFD_NAME_PREFIX, mm/shmem.c __shmem_zero_setup,
/// mm/mmap.c ksys_mmap_pgoff
const INTERNAL_FILES: [&str; 3] = ["/memfd:", "/dev/zero", "/anon_hugepage"];

/// One line of `/proc/PID/maps`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Mapping {
    pub start: Address,
    pub end: Address,
    pub writable: bool,
    pub executable: bool,
    /// File offset at which the mapping starts.
    pub offset_bytes: u64,
    /// `None` for anonymous memory.
    pub file: Option<FileId>,
    pub path: String,
}

impl Mapping {
    pub fn contains(&self, address: Address) -> bool {
        (self.start..self.end).contains(&address)
    }

    /// Whether a GPU driver has allocated this memory. It can be on the GPU or in RAM.
    pub fn is_from_gpu_driver(&self) -> bool {
        GPU_DEVICES.iter().any(|name| self.path.starts_with(name))
    }

    /// Whether this is memory, as opposed to a mapped file.
    pub fn is_memory(&self) -> bool {
        let is_internal = |name: &&str| self.path.starts_with(name);
        self.file.is_none() || self.is_from_gpu_driver() || INTERNAL_FILES.iter().any(is_internal)
    }

    /// Converts an address in this mapping to a file offset.
    pub fn file_offset(&self, address: Address) -> u64 {
        address
            .0
            .wrapping_sub(self.start.0)
            .wrapping_add(self.offset_bytes)
    }
}

/// Maximum size of a `maps` file. An engine's has less than 1 MiB, but any user can start a process
/// with a million mappings, whose paths have up to 4 KiB each.
const MAX_MAPS_BYTES: u64 = 64 << 20;

/// All mappings of a process, sorted by address.
#[derive(Clone, PartialEq, Eq, Default, Debug)]
pub struct Mappings(Vec<Mapping>);

impl Mappings {
    /// Reads a `maps` file. Paths can contain arbitrary bytes, so invalid UTF-8 is replaced.
    pub fn read(path: &Path) -> io::Result<Mappings> {
        Mappings::read_with_limit(path, MAX_MAPS_BYTES)
    }

    /// Fails if the file has more than `max_bytes`.
    fn read_with_limit(path: &Path, max_bytes: u64) -> io::Result<Mappings> {
        let (mut file, mut bytes) = (File::open(path)?.take(max_bytes), Vec::new());
        file.read_to_end(&mut bytes)?;
        if file.into_inner().read(&mut [0])? > 0 {
            let message = "the process has too many mappings";
            return Err(io::Error::new(io::ErrorKind::InvalidData, message));
        }
        Ok(Mappings::parse(&String::from_utf8_lossy(&bytes)))
    }

    pub fn parse(text: &str) -> Mappings {
        let hex = |text: &str| u64::from_str_radix(text, 16).ok();
        let line = |line: &str| {
            // The path is the rest of the line and can contain spaces.
            let mut parts = line.splitn(6, ' ');
            let (start, end) = parts.next()?.split_once('-')?;
            let (mode, offset) = (parts.next()?, parts.next()?);
            let (device, inode) = (parts.next()?.to_string(), parts.next()?.parse().ok()?);
            Some(Mapping {
                start: Address(hex(start)?),
                end: Address(hex(end)?),
                writable: mode.contains('w'),
                executable: mode.contains('x'),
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
        let after = self.0.partition_point(|mapping| mapping.start <= address);
        self.0[..after]
            .last()
            .filter(|mapping| mapping.contains(address))
    }

    /// Returns the mappings that contain this address range, or `None` if a part of it isn't mapped.
    pub fn containing(&self, range: &Range<u64>) -> Option<&[Mapping]> {
        let first = self
            .0
            .partition_point(|mapping| mapping.end.0 <= range.start);
        let end = self
            .0
            .partition_point(|mapping| mapping.start.0 < range.end);
        let found = self.0.get(first..end)?;
        let is_complete = found.first()?.start.0 <= range.start
            && found.last()?.end.0 >= range.end
            && found.windows(2).all(|pair| pair[0].end == pair[1].start);
        is_complete.then_some(found)
    }

    /// The mappings that contain the code of the program and its libraries.
    pub fn code(&self) -> Vec<Mapping> {
        let is_code = |mapping: &&Mapping| mapping.executable && mapping.file.is_some();
        self.iter().filter(is_code).cloned().collect()
    }

    /// Returns the mappings from this index on.
    pub fn from(&self, index: usize) -> &[Mapping] {
        self.0.get(index..).unwrap_or_default()
    }
}

/// How much of a command line is read. An engine's has a few KB, but any process can declare all of
/// its memory to be its command line.
/// KERNEL(7.0, 7.4): kernel/sys.c prctl_set_mm_map, fs/proc/base.c get_mm_cmdline
const MAX_COMMAND_LINE_BYTES: u64 = 1 << 20;

/// Options of the dynamic loader that are followed by a value. `ld.so --help` lists them.
const LOADER_OPTIONS: [&str; 7] = [
    "--argv0",
    "--audit",
    "--glibc-hwcaps-mask",
    "--glibc-hwcaps-prepend",
    "--inhibit-rpath",
    "--library-path",
    "--preload",
];

/// Whether a program with this name is the dynamic loader. The name can be truncated.
///
/// Until glibc 2.33, the name that programs use, such as `ld-linux-x86-64.so.2`, is a symlink to a
/// file like `ld-2.31.so`. `/proc/PID/exe` leads to that file.
/// GLIBC(2.31, 2.33): Makeconfig rtld-version-installed-name
///
/// A llamafile isn't an ELF file, so it has another loader, which is started in the same way. It's
/// either installed as `ape`, or the llamafile unpacks it as `.ape-1.10`, for example.
fn is_dynamic_loader(name: &str) -> bool {
    let mut others = ["ld-linux", "ld-musl", "ld-2.", ".ape-"].iter();
    ["ld.so", "ape"].contains(&name) || others.any(|start| name.starts_with(start))
}

/// Some programs bring their own C library and start with its loader, as in
/// `ld.so --library-path DIR PROGRAM`. Removes everything before the program.
fn without_loader(mut arguments: Vec<String>) -> Vec<String> {
    let is_loader = |program: &String| is_dynamic_loader(file_name(program));
    if !arguments.first().is_some_and(is_loader) {
        return arguments;
    }
    let mut start = 1;
    while let Some(option) = arguments.get(start).filter(|one| one.starts_with("--")) {
        start += 1 + usize::from(LOADER_OPTIONS.contains(&option.as_str()));
    }
    // Without a program, the loader only prints some information.
    if start < arguments.len() {
        arguments.drain(..start);
    }
    arguments
}

pub fn file_name(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

/// Whether the kernel can show `short` as the name of a process that runs a program with this name.
/// The kernel truncates it, even in the middle of a character. If the dynamic loader was started
/// with the program as an argument, it shows the name of the loader.
pub fn may_be_short_for(short: &str, name: &str) -> bool {
    let start = short.trim_end_matches(char::REPLACEMENT_CHARACTER);
    name.starts_with(start) || is_dynamic_loader(short)
}

/// A process, identified by its PID.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Process(pub i32);

/// A range of the process's memory: start address and length in bytes.
pub type MemoryRange = (Address, usize);

/// Fields of `/proc/PID/stat`. Times are in clock ticks.
pub struct Stat {
    /// Program name, truncated to 15 bytes.
    pub program: String,
    pub parent: u32,
    /// ID of its session.
    pub session: u32,
    /// The process has exited and is a zombie until its parent waits for it.
    pub has_exited: bool,
    /// The main thread is in an uninterruptible sleep, usually because it waits for the disk.
    pub waits_for_disk: bool,
    /// CPU time of all threads.
    pub used_ticks: u64,
    /// Start time, relative to system boot.
    pub started_ticks: u64,
}

impl Stat {
    /// KERNEL(7.0, 7.4): fs/proc/array.c do_task_stat, task_state_array
    fn parse(line: &str) -> Option<Stat> {
        // The program name is in parentheses, and can contain parentheses itself.
        let (first_part, rest) = line.rsplit_once(')')?;
        let fields: Vec<&str> = rest.split_whitespace().collect();
        let number = |index: usize| fields.get(index)?.parse::<u64>().ok();
        let state = *fields.first()?;
        Some(Stat {
            program: first_part.split_once('(')?.1.to_owned(),
            parent: fields.get(1)?.parse().ok()?,
            session: fields.get(3)?.parse().ok()?,
            has_exited: matches!(state, "Z" | "X"),
            waits_for_disk: state == "D",
            // utime and stime
            used_ticks: number(11)?.checked_add(number(12)?)?,
            started_ticks: number(19)?,
        })
    }

    /// Time since the process was started.
    pub fn age(&self) -> Duration {
        let now = Duration::from_nanos(system::boot_ns());
        now.saturating_sub(system::ticks_to_duration(self.started_ticks))
    }
}

impl Process {
    /// Returns `None` if the process doesn't exist.
    pub fn stat(self) -> Option<Stat> {
        Stat::parse(&self.read_text("stat").ok()?)
    }

    /// Whether any of its threads waits for the disk, for example in a page fault. A thread also has
    /// a `stat` file under its own ID.
    pub fn waits_for_disk(self) -> bool {
        let threads = fs::read_dir(self.file("task")).into_iter().flatten();
        let ids = threads.filter_map(|thread| thread.ok()?.file_name().to_str()?.parse().ok());
        let mut stats = ids.filter_map(|id| Process(id).stat());
        stats.any(|stat| stat.waits_for_disk)
    }

    /// The test process itself.
    #[cfg(test)]
    pub fn current() -> Process {
        Process(i32::try_from(std::process::id()).unwrap())
    }

    /// Path of the dynamic loader of this process.
    #[cfg(test)]
    pub fn dynamic_loader(self) -> String {
        let maps = self.mappings().unwrap();
        let mut paths = maps.iter().map(|mapping| &mapping.path);
        let loader = paths.find(|path| is_dynamic_loader(file_name(path)));
        loader.unwrap().clone()
    }

    /// Command line, starting with the program name. If the program was started with the dynamic
    /// loader, as in `ld.so PROGRAM`, this doesn't include the loader and its options.
    pub fn arguments(self) -> Vec<String> {
        let mut line = Vec::new();
        // If this fails, the process has exited and has no command line anymore.
        let _ = File::open(self.file("cmdline"))
            .and_then(|file| file.take(MAX_COMMAND_LINE_BYTES).read_to_end(&mut line));
        let argument = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
        let line = line.strip_suffix(b"\0").unwrap_or(&line);
        without_loader(line.split(|byte| *byte == 0).map(argument).collect())
    }

    /// Returns the full program name. `short` is the name in the kernel, which truncates it, so the
    /// rest comes from the command line.
    pub fn program_name(self, short: &str) -> String {
        let arguments = self.arguments();
        let name = arguments.first().map(|program| file_name(program));
        let name = name.filter(|name| may_be_short_for(short, name));
        name.unwrap_or(short).to_owned()
    }

    /// Returns the program on the command line if the process was started with the dynamic loader.
    /// `/proc/PID/exe` is then the loader, which has mapped the program like a library.
    pub fn program_of_loader(self) -> Option<String> {
        let program = self.file("exe").read_link().ok()?;
        let is_loader = is_dynamic_loader(file_name(&program.to_string_lossy()));
        is_loader.then(|| self.arguments().swap_remove(0))
    }

    /// Path of a file in `/proc/PID`.
    pub fn file(self, name: &str) -> PathBuf {
        PathBuf::from(format!("/proc/{}/{name}", self.0))
    }

    /// Reads a file in `/proc/PID`. Invalid UTF-8 is replaced: `stat`, `status` and `comm` contain
    /// the program name, which can be any sequence of bytes. The kernel also cuts it off after 15
    /// bytes, which can be in the middle of a character.
    pub fn read_text(self, name: &str) -> io::Result<String> {
        let bytes = fs::read(self.file(name))?;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    pub fn mappings(self) -> io::Result<Mappings> {
        Mappings::read(&self.file("maps"))
    }

    pub fn read_pieces(self, pieces: &[MemoryRange], buffer: &mut [u8]) -> io::Result<()> {
        let pieces: Vec<(u64, usize)> = pieces.iter().map(|(at, bytes)| (at.0, *bytes)).collect();
        system::read_memory(self.0, &pieces, buffer)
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

    /// Reads up to `max` bytes. Returns fewer if the mapped memory ends before that.
    pub fn read_up_to(self, at: Address, max: usize) -> io::Result<Vec<u8>> {
        let mut bytes = vec![0; max];
        let count = system::read_up_to(self.0, at.0, &mut bytes)?;
        bytes.truncate(count);
        Ok(bytes)
    }

    /// Reads a NUL-terminated string. Fails if there is no NUL within 128 bytes.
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

    /// A process can change its name to anything, even to bytes that aren't valid UTF-8.
    #[test]
    fn stat_is_parsed_if_the_program_name_contains_parentheses() {
        let mut shell = Shell::new(&[]);
        // The loop runs long enough for `used_ticks` to be above zero.
        let name = "printf ') Z 1 \\377(' > /proc/$$/comm\n";
        shell.run(format!(
            "{name}i=0; while [ $i -lt 100000 ]; do i=$((i+1)); done\n"
        ));
        let stat = shell.process().stat().unwrap();
        assert_eq!(stat.program, ") Z 1 \u{fffd}(");
        assert_eq!(stat.parent, std::process::id());
        assert!(stat.used_ticks > 0 && !stat.has_exited);
        let own = Process::current().stat().unwrap();
        assert!(own.started_ticks > 0 && own.started_ticks <= stat.started_ticks);
    }

    #[test]
    fn maps_file_above_the_size_limit_is_rejected() {
        let path = std::env::temp_dir().join(format!("tensortop-maps-{}", std::process::id()));
        let line = "7f0000000000-7f0000001000 rw-p 00000000 00:00 0 \n";
        fs::write(&path, line.repeat(3)).unwrap();
        let bytes = u64::try_from(3 * line.len()).unwrap();
        let [all, too_many] = [bytes, bytes - 1].map(|max| Mappings::read_with_limit(&path, max));
        fs::remove_file(&path).unwrap();
        assert_eq!(all.unwrap().iter().count(), 3);
        assert_eq!(too_many.unwrap_err().kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn very_long_command_line_is_cut_off() {
        // The kernel accepts 128 KiB per argument, and by default 2 MiB for all of them.
        let argument = "x".repeat(100_000);
        let shell = Shell::new(&[argument.as_str(); 15]);
        let found = shell.process().arguments();
        assert_eq!(found[..4], ["sh", "-s", "--", &argument]);
        let bytes = u64::try_from(found.join("\0").len()).unwrap();
        assert_eq!(bytes, MAX_COMMAND_LINE_BYTES);
    }

    #[test]
    fn stat_shows_if_a_process_has_exited_or_waits_for_the_disk() {
        for (state, has_exited, waits_for_disk) in [
            ("R", false, false),
            ("S", false, false),
            ("D", false, true),
            ("Z", true, false),
            ("X", true, false),
        ] {
            let line = format!(
                "42 (llama D) {state} 1 42 42 0 -1 0 1 2 3 4 50 6 7 8 20 0 9 0 500 1000 100"
            );
            let stat = Stat::parse(&line).unwrap();
            let found = (stat.has_exited, stat.waits_for_disk);
            assert_eq!(found, (has_exited, waits_for_disk), "{state}");
            assert_eq!((stat.used_ticks, stat.started_ticks), (56, 500));
        }
    }

    #[test]
    fn range_with_a_gap_is_not_mapped() {
        let maps = Mappings::parse(
            "1000-3000 r--p 00000000 00:00 0 \n\
             3000-4000 rw-p 00000000 00:00 0 \n\
             5000-6000 rw-p 00000000 00:00 0 \n",
        );
        let count = |range| maps.containing(&range).map(<[Mapping]>::len);
        assert_eq!(count(0x1000..0x3000), Some(1));
        assert_eq!(count(0x2fff..0x4000), Some(2));
        assert_eq!(count(0x5000..0x5001), Some(1));
        for range in [
            0xfff..0x2000,
            0x3000..0x4001,
            0x3000..0x6000,
            0x4000..0x5000,
        ] {
            assert_eq!(maps.containing(&range), None, "{range:x?}");
        }
    }

    #[test]
    fn maps_are_parsed_if_a_path_contains_spaces() {
        let maps = Mappings::parse(
            "7f0000000000-7f0000001000 r-xp 00002000 08:01 1234                       /a b/lib x.so\n\
             7f0000002000-7f0000003000 rw-p 00000000 00:00 0 \n\
             7f0000004000-7f0000005000 rw-p 00000000 00:00 0                          [heap]\n",
        );
        let lines: Vec<&Mapping> = maps.iter().collect();
        assert_eq!((lines.len(), lines[0].path.as_str()), (3, "/a b/lib x.so"));
        assert!(lines[0].executable && lines[1].path.is_empty() && lines[2].path == "[heap]");
        assert_eq!(
            lines
                .iter()
                .map(|mapping| mapping.writable)
                .collect::<Vec<_>>(),
            [false, true, true]
        );
        assert_eq!(lines[1].file, None);
        let (last, after_end) = (Address(0x7f00_0000_0fff), Address(0x7f00_0000_1000));
        assert_eq!(
            maps.at(last)
                .and_then(|mapping| mapping.file.as_ref())
                .map(|f| f.inode),
            Some(1234)
        );
        assert_eq!(lines[0].file_offset(last), 0x2fff);
        assert_eq!(maps.at(after_end), None);
    }
}
