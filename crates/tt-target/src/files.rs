//! Finds the model files of an engine: first what it has mapped or open, then what its command line
//! names. A path is looked up as the engine sees it, because it can live in a container.
//!
//! The parts of a split model belong together by what each of them says about itself. Their names can
//! be anything. They only lead to parts that the engine has neither mapped nor open.

use std::{
    collections::{BTreeMap, HashSet},
    fs::{self, File},
    io, mem,
    os::unix::fs::FileExt,
    path::{Path, PathBuf},
};

use tt_model::Model;
use tt_probe::MappedFile;

use crate::{
    memory::{FileId, Mapping, Mappings, Process},
    system::{self, Mapped},
};

/// A model on the disk.
pub struct OnDisk {
    /// As the engine sees it. A split model has the path of its first part.
    pub path: PathBuf,
    pub model: Model,
    parts: Vec<Part>,
}

/// One file of a model.
struct Part {
    id: FileId,
    /// The kernel answers questions about the pages of a file only to those who have mapped it.
    mapped: Mapped,
    size_bytes: u64,
    /// It lies on no disk, so nothing is ever read of it.
    in_memory: bool,
}

impl Part {
    fn new(file: &File, size_bytes: u64) -> io::Result<Part> {
        let bytes = usize::try_from(size_bytes).map_err(|_| io::ErrorKind::OutOfMemory)?;
        let mapped = Mapped::new(file, bytes)?;
        Ok(Part {
            id: id_at(&mapped)?,
            mapped,
            size_bytes,
            in_memory: system::lies_in_memory(file),
        })
    }
}

/// A file whose header was read, before it belongs to a model.
struct Loose {
    /// As the engine sees it, or as the user has named it.
    path: PathBuf,
    /// The user has named it.
    named: bool,
    header: tt_model::Part,
    part: Part,
}

impl Loose {
    fn read(path: &Path, file: &File, named: bool) -> Result<Loose, String> {
        let name = path.file_name().unwrap_or_default();
        let header = tt_model::Part::read(name, file).map_err(|why| why.to_string())?;
        Ok(Loose {
            path: path.to_owned(),
            named,
            part: Part::new(file, header.size_bytes()).map_err(|why| why.to_string())?,
            header,
        })
    }

    /// Parts with the same answer are taken for parts of one model. None when this one lacks the sign.
    fn family(&self, sign: Sign) -> Option<Family> {
        let place = match sign {
            Sign::Names => self.path.with_file_name(self.header.name_of(0)?),
            Sign::Named if !self.named => return None,
            Sign::Directory => self.path.parent()?.to_owned(),
            Sign::Named | Sign::Numbers => PathBuf::new(),
        };
        // The engine asks only the first part how many tensors there are, and finds the others by their
        // names. ENGINE(llama.cpp b13710): src/llama-model-loader.cpp llama_model_loader
        let tensors = match sign {
            Sign::Names => None,
            _ => self.header.total_tensors(),
        };
        Some((self.header.count(), tensors, place))
    }

    /// What the part of its model with this number is called. People count from 1.
    fn nth(&self, no: u64) -> String {
        format!("part {} of {}", no.saturating_add(1), self.header.count())
    }
}

/// What parts of one model have in common, from the surest sign to the weakest. All of them say how
/// many parts there are. Two models that are split alike say the same, so a weak sign is asked only
/// about what the stronger ones have left over.
#[derive(Clone, Copy)]
enum Sign {
    /// The usual names, in one directory.
    Names,
    /// The user has named them.
    Named,
    Directory,
    /// Nothing else. The engine takes parts from several directories as well.
    Numbers,
}

/// How many parts the model has, how many tensors, and where it lies.
type Family = (u64, Option<u64>, PathBuf);

impl OnDisk {
    /// Makes a model of all its files.
    fn new(mut files: Vec<Loose>) -> Result<OnDisk, String> {
        files.sort_by_key(|file| file.header.no());
        let first = files.first().map(|first| first.path.clone());
        let path = first.unwrap_or_default();
        let files = files.into_iter().map(|file| (file.header, file.part));
        let (headers, parts) = files.unzip();
        let model = tt_model::join(headers).map_err(|why| format!("{}: {why}", path.display()))?;
        Ok(OnDisk { path, model, parts })
    }

    /// Which of its files lies here, by its place among the files of the model.
    pub fn file_at(&self, mapping: &Mapping) -> Option<usize> {
        let id = mapping.file.as_ref()?;
        self.parts.iter().position(|part| part.id == *id)
    }

    /// Its files as this process has mapped them, for as long as this lives.
    pub fn mapped(&self, page_bytes: u64) -> impl Iterator<Item = MappedFile> {
        self.parts.iter().map(move |part| MappedFile {
            address: part.mapped.address().0,
            pages: part.size_bytes.div_ceil(page_bytes),
        })
    }

    /// Whether all of it lies in memory and on no disk.
    pub fn lies_in_memory(&self) -> bool {
        self.parts.iter().all(|part| part.in_memory)
    }
}

/// The name of a file as the kernel writes it into the lists of mappings. `stat` can name another
/// device for the same file, so the file is mapped here and looked up in our own list.
fn id_of(file: &File) -> io::Result<FileId> {
    id_at(&Mapped::new(file, 1)?)
}

fn id_at(mapped: &Mapped) -> io::Result<FileId> {
    let maps = fs::read_to_string("/proc/self/maps").map(|text| Mappings::parse(&text))?;
    let mapping = maps.at(mapped.address()).and_then(|m| m.file.clone());
    mapping.ok_or_else(|| io::ErrorKind::NotFound.into())
}

/// Opens an ordinary file, and nothing else: a pipe would hold us up for ever, and a device can do
/// something when it is opened.
fn open(path: &Path) -> io::Result<File> {
    if fs::metadata(path)?.is_file() {
        File::open(path)
    } else {
        Err(io::Error::other("it is no ordinary file"))
    }
}

/// Why a file could not be opened, in words that go on after its name.
fn reason(why: &io::Error) -> String {
    match why.kind() {
        io::ErrorKind::NotFound => "there is no such file".to_owned(),
        io::ErrorKind::PermissionDenied => "you are not allowed to read it".to_owned(),
        _ => format!("it cannot be read: {why}"),
    }
}

fn begins_like_a_model(file: &File) -> bool {
    let mut start = [0; 4];
    file.read_exact_at(&mut start, 0).is_ok() && start == *b"GGUF"
}

/// The model files of one engine.
pub struct Files {
    process: Process,
    /// What was looked at, model or not.
    seen: HashSet<PathBuf>,
    /// The parts of split models that still lack others.
    loose: Vec<Loose>,
    /// Why files that look like models are none, with true for those that the user has named.
    broken: Vec<(bool, String)>,
    pub found: Vec<OnDisk>,
}

impl Files {
    /// `named` are files that the user names. They come first.
    pub fn new(process: Process, named: &[PathBuf]) -> Result<Files, String> {
        let mut files = Files {
            process,
            seen: HashSet::new(),
            loose: Vec::new(),
            broken: Vec::new(),
            found: Vec::new(),
        };
        for path in named {
            let file = open(path).map_err(|why| reason(&why));
            let loose = file.and_then(|file| Loose::read(path, &file, true));
            files.add(loose.map_err(|why| format!("{}: {why}", path.display()))?);
        }
        files.join();
        Ok(files)
    }

    /// Looks for files that are new since the last time.
    pub fn look(&mut self, maps: &Mappings) {
        for mapping in maps.iter().filter(|m| m.file.is_some()) {
            let link = format!("map_files/{:x}-{:x}", mapping.start.0, mapping.end.0);
            self.consider(Path::new(&mapping.path), Some(self.process.file(&link)));
        }
        for entry in fs::read_dir(self.process.file("fd"))
            .into_iter()
            .flatten()
            .flatten()
        {
            if let Ok(path) = fs::read_link(entry.path()) {
                self.consider(&path, Some(entry.path()));
            }
        }
        // An engine that has copied its model keeps it neither mapped nor open.
        for argument in self.process.arguments() {
            let value = argument.split_once('=').map(|(_, value)| value);
            for path in [Some(argument.as_str()), value].into_iter().flatten() {
                if !path.is_empty() && !path.starts_with('-') {
                    self.consider(Path::new(path), None);
                }
            }
        }
        self.join();
    }

    /// Where a file of the engine lies for us.
    fn path_here(&self, path: &Path) -> PathBuf {
        match path.strip_prefix("/") {
            Ok(path) => self.process.file("root").join(path),
            Err(_) => self.process.file("cwd").join(path),
        }
    }

    /// Takes this file when it is a model. `link` leads to it also when its path does not, but only
    /// root can follow the link of a mapping.
    fn consider(&mut self, path: &Path, link: Option<PathBuf>) {
        if !self.seen.insert(path.to_path_buf()) {
            return;
        }
        let by_link = link.and_then(|link| open(&link).ok());
        let file = by_link.or_else(|| open(&self.path_here(path)).ok());
        let Some(file) = file.filter(begins_like_a_model) else {
            return;
        };
        if id_of(&file).is_ok_and(|id| self.has(&id)) {
            return;
        }
        match Loose::read(path, &file, false) {
            Ok(one) => self.add(one),
            Err(why) => self
                .broken
                .push((false, format!("{}: {why}", path.display()))),
        }
    }

    /// Whether this file belongs to a model that was found.
    fn has(&self, id: &FileId) -> bool {
        let mut parts = self.found.iter().flat_map(|on_disk| &on_disk.parts);
        parts.any(|part| part.id == *id)
    }

    /// A model in one file is found with it. A part of a split one waits for the others.
    fn add(&mut self, one: Loose) {
        if one.header.count() == 1 {
            return self.make(vec![one]);
        }
        let mut loose = self.loose.iter_mut();
        match loose.find(|known| known.part.id == one.part.id) {
            // One file with two names. The usual one leads to the other parts.
            Some(known) if known.header.name_of(0).is_none() => {
                known.path = one.path;
                known.header = one.header;
            }
            Some(_) => {}
            None => self.loose.push(one),
        }
    }

    fn make(&mut self, files: Vec<Loose>) {
        let named = files.iter().any(|file| file.named);
        match OnDisk::new(files) {
            Ok(on_disk) => self.found.push(on_disk),
            Err(why) => self.broken.push((named, why)),
        }
    }

    /// Makes the models whose parts are all here, or lie beside those that are.
    fn join(&mut self) {
        self.join_by(Sign::Names);
        self.look_beside();
        for sign in [Sign::Names, Sign::Named, Sign::Directory, Sign::Numbers] {
            self.join_by(sign);
        }
    }

    fn join_by(&mut self, sign: Sign) {
        let mut families: BTreeMap<Family, Vec<Loose>> = BTreeMap::new();
        for one in mem::take(&mut self.loose) {
            match one.family(sign) {
                Some(family) => families.entry(family).or_default().push(one),
                None => self.loose.push(one),
            }
        }
        for ((count, ..), parts) in families {
            let mut numbers: Vec<u64> = parts.iter().map(|one| one.header.no()).collect();
            numbers.sort_unstable();
            // Two parts with one number are of two models, and nobody knows what else is of which.
            if (0..count).eq(numbers) {
                self.make(parts);
            } else {
                self.loose.extend(parts);
            }
        }
    }

    /// Looks for the parts that the engine has neither mapped nor open. Only the usual names lead to
    /// them.
    fn look_beside(&mut self) {
        let mut families: BTreeMap<Family, Vec<&Loose>> = BTreeMap::new();
        for one in &self.loose {
            if let Some(family) = one.family(Sign::Names) {
                families.entry(family).or_default().push(one);
            }
        }
        let mut found = Vec::new();
        for ((count, ..), parts) in &families {
            let numbers: HashSet<u64> = parts.iter().map(|one| one.header.no()).collect();
            let missing = (0..*count).filter(|no| !numbers.contains(no));
            // Where one is not to be found, the others are of no use.
            let others: Result<Vec<Loose>, String> =
                missing.map(|no| self.beside(parts[0], no)).collect();
            found.extend(others.into_iter().flatten());
        }
        for one in found {
            self.add(one);
        }
    }

    /// The part with this number, which lies beside another one, or why it cannot be used.
    fn beside(&self, one: &Loose, no: u64) -> Result<Loose, String> {
        let Some(name) = one.header.name_of(no) else {
            return Err(format!("{} was not found", one.nth(no)));
        };
        let path = one.path.with_file_name(name);
        let path_here = if one.named {
            path.clone()
        } else {
            self.path_here(&path)
        };
        let file = open(&path_here).map_err(|why| reason(&why));
        let other = file.and_then(|file| Loose::read(&path, &file, one.named));
        let why = match other {
            Ok(other) if other.header.no() == no && other.header.count() == one.header.count() => {
                return Ok(other);
            }
            Ok(_) => "it says that it is another part, or belongs to another model".to_owned(),
            Err(why) => why,
        };
        let path = path.display();
        Err(format!("{} cannot be used: {path}: {why}", one.nth(no)))
    }

    /// Why a model that the user has named cannot be followed, or the ones that the engine has when
    /// none of them can. None when there is nothing to say.
    pub fn why_not(&self) -> Option<String> {
        let counts = |named: bool| named || self.found.is_empty();
        if let Some((_, why)) = self.broken.iter().find(|(named, _)| counts(*named)) {
            return Some(why.clone());
        }
        let one = self.loose.iter().find(|one| counts(one.named))?;
        // Its names say best where the others should be.
        let sign = match one.header.name_of(0) {
            Some(_) => Sign::Names,
            None => Sign::Numbers,
        };
        let family = one.family(sign);
        let why = |no| {
            let same = |other: &&Loose| other.header.no() == no && other.family(sign) == family;
            let mut same = self.loose.iter().filter(same);
            match (same.next(), same.next()) {
                (Some(_), None) => None,
                (Some(first), Some(second)) => Some(format!(
                    "{} and {} both say that they are {}. Name each part of the right model with \
                     --model",
                    first.path.display(),
                    second.path.display(),
                    one.nth(no)
                )),
                (None, _) => {
                    let why = self.beside(one, no).err()?;
                    let (path, own) = (one.path.display(), one.nth(one.header.no()));
                    Some(format!(
                        "{path} is {own}, and {why}. Name each part with --model"
                    ))
                }
            }
        };
        (0..one.header.count()).find_map(why)
    }
}

#[cfg(test)]
mod tests {
    use std::{
        io::{BufRead, BufReader, Write},
        process::{Child, ChildStdout, Command, Stdio},
    };

    use tt_model::TableEntry;

    use super::*;

    /// A shell in the place of an engine. It has the files open that it is told to open.
    struct Shell {
        program: Child,
        answers: BufReader<ChildStdout>,
    }

    impl Shell {
        /// These arguments stand on its command line.
        fn new(arguments: &[&str]) -> Shell {
            let mut program = Command::new("sh")
                .args(["-s", "--"])
                .args(arguments)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .unwrap();
            let answers = BufReader::new(program.stdout.take().unwrap());
            Shell { program, answers }
        }

        /// Opens these files and closes the ones from before. There is room for seven.
        fn open(&mut self, files: &[&Path]) {
            let open = |(no, file): (u8, &&Path)| format!("exec {no}<'{}'\n", file.display());
            let close = |no| format!("exec {no}<&-\n");
            let lines: String = (3..10)
                .map(close)
                .chain((3..).zip(files).map(open))
                .collect();
            let mut input = self.program.stdin.as_ref().unwrap();
            writeln!(input, "{lines}echo done").unwrap();
            let mut answer = String::new();
            self.answers.read_line(&mut answer).unwrap();
            assert_eq!(answer, "done\n");
        }

        fn process(&self) -> Process {
            Process(i32::try_from(self.program.id()).unwrap())
        }

        /// The files that are found in it, besides those that the user names.
        fn files(&self, named: &[&Path]) -> Files {
            let named: Vec<PathBuf> = named.iter().map(|path| path.to_path_buf()).collect();
            let mut files = Files::new(self.process(), &named).unwrap();
            files.look(&Mappings::default());
            files
        }
    }

    impl Drop for Shell {
        fn drop(&mut self) {
            let _ = self.program.kill();
            let _ = self.program.wait();
        }
    }

    /// An empty directory that goes away with this.
    struct Directory(PathBuf);

    impl Directory {
        fn new(name: &str) -> Directory {
            let name = format!("tensortop-files-{}-{name}", std::process::id());
            let path = std::env::temp_dir().join(name);
            fs::create_dir(&path).unwrap();
            Directory(path)
        }

        /// The three parts of a model, under these names in a directory of their own. Its tensors come
        /// from the reader that goes by the usual names.
        fn split(&self, inside: &str, names: [&str; 3]) -> ([PathBuf; 3], Vec<TableEntry>) {
            let dir = self.0.join(inside);
            fs::create_dir_all(&dir).unwrap();
            let made = tt_fixtures::model(&dir, "split").unwrap();
            let entries = tt_model::open(&made.files[0])
                .unwrap()
                .table()
                .entries
                .clone();
            let paths = names.map(|name| dir.join(name));
            for (from, to) in made.files.iter().zip(&paths) {
                fs::rename(from, to).unwrap();
            }
            (paths, entries)
        }
    }

    impl Drop for Directory {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    const USUAL: [&str; 3] = [
        "tiny-00001-of-00003.gguf",
        "tiny-00002-of-00003.gguf",
        "tiny-00003-of-00003.gguf",
    ];

    /// The path of each model that was found, in ascending order.
    fn paths(files: &Files) -> Vec<&Path> {
        let mut paths: Vec<&Path> = files.found.iter().map(|f| f.path.as_path()).collect();
        paths.sort_unstable();
        paths
    }

    #[test]
    fn a_file_has_the_name_that_the_mappings_give_it() {
        let own = std::env::current_exe().unwrap();
        let maps = Process::own().mappings().unwrap();
        let mapped = maps.iter().find(|m| Path::new(&m.path) == own).unwrap();
        assert_eq!(id_of(&File::open(&own).unwrap()).ok(), mapped.file);
        assert!(!begins_like_a_model(&open(&own).unwrap()));
        assert!(open(Path::new("/dev/zero")).is_err());
    }

    /// An engine that has downloaded a model has its files under names that are made of numbers.
    #[test]
    fn open_parts_are_joined_whatever_their_names() {
        let dir = Directory::new("blobs");
        // The order of the names is not that of the parts.
        let (parts, entries) = dir.split("blobs", ["c", "a", "b"]);
        let mut shell = Shell::new(&[]);
        shell.open(&[&parts[1], &parts[2], &parts[0]]);
        let files = shell.files(&[]);
        assert_eq!(paths(&files), [&parts[0]]);
        assert_eq!(files.found[0].model.table().entries, entries);
    }

    #[test]
    fn every_part_can_be_named_by_the_user() {
        let dir = Directory::new("named");
        let (parts, entries) = dir.split("blobs", ["c", "a", "b"]);
        let shell = Shell::new(&[]);
        let files = shell.files(&[&parts[1], &parts[0], &parts[2]]);
        assert_eq!(paths(&files), [&parts[0]]);
        assert_eq!(files.found[0].model.table().entries, entries);
    }

    /// The names of the files of each model that was found, in the order of these names.
    fn names(files: &Files) -> Vec<Vec<&str>> {
        fn of_one(on_disk: &OnDisk) -> Vec<&str> {
            let files = on_disk.model.files().iter();
            files.map(|file| file.name.as_str()).collect()
        }
        let mut names: Vec<Vec<&str>> = files.found.iter().map(of_one).collect();
        names.sort_unstable();
        names
    }

    #[test]
    fn two_models_that_are_split_alike_get_their_own_parts() {
        let dir = Directory::new("alike");
        let small = USUAL.map(|name| name.replace("tiny", "small"));
        let small = [&small[0][..], &small[1], &small[2]];
        let cases = [
            ("one", ["1", "2", "3"], "two", ["4", "5", "6"]),
            ("usual", USUAL, "usual", small),
        ];
        for (dir_one, names_one, dir_two, names_two) in cases {
            let (one, _) = dir.split(dir_one, names_one);
            let (two, _) = dir.split(dir_two, names_two);
            let mut shell = Shell::new(&[]);
            shell.open(&[&one[2], &two[0], &two[1], &one[0], &one[1], &two[2]]);
            let files = shell.files(&[]);
            let mut expected = [names_one.to_vec(), names_two.to_vec()];
            expected.sort_unstable();
            assert_eq!(names(&files), expected);
        }
    }

    /// What is open of the two looks like one model until the files beside it are read.
    #[test]
    fn a_missing_part_is_looked_for_before_that_of_another_model_is_taken() {
        let dir = Directory::new("before");
        let small = USUAL.map(|name| name.replace("tiny", "small"));
        let small = [&small[0][..], &small[1], &small[2]];
        let (one, _) = dir.split("usual", USUAL);
        let (two, _) = dir.split("usual", small);
        let mut shell = Shell::new(&[]);
        shell.open(&[&one[0], &one[1], &two[2]]);
        assert_eq!(names(&shell.files(&[])), [small, USUAL]);
    }

    /// A download can keep its files under numbers, and a directory with links that have the usual
    /// names.
    #[test]
    fn a_link_with_the_usual_name_leads_to_the_other_parts() {
        let dir = Directory::new("links");
        let (parts, entries) = dir.split("blobs", ["c", "a", "b"]);
        let links = USUAL.map(|name| dir.0.join(name));
        for (part, link) in parts.iter().zip(&links) {
            std::os::unix::fs::symlink(part, link).unwrap();
        }
        let mut shell = Shell::new(&["-m", links[0].to_str().unwrap()]);
        shell.open(&[&parts[0], &parts[1]]);
        let files = shell.files(&[]);
        assert_eq!(paths(&files), [&links[0]]);
        assert_eq!(files.found[0].model.table().entries, entries);

        // The user can name such a link as well, and any of them.
        let mut shell = Shell::new(&[]);
        shell.open(&[&parts[0], &parts[1]]);
        assert_eq!(paths(&shell.files(&[&links[2]])), [&links[0]]);
    }

    #[test]
    fn nobody_guesses_which_of_two_parts_is_meant() {
        let dir = Directory::new("which");
        let (one, _) = dir.split("blobs", ["1", "2", "3"]);
        let (two, _) = dir.split("blobs", ["4", "5", "6"]);
        let mut shell = Shell::new(&[]);
        let open = [&one[0], &one[1], &one[2], &two[0], &two[1], &two[2]];
        shell.open(&open.map(|path| path.as_path()));
        let files = shell.files(&[]);
        assert_eq!(names(&files), [[""; 0]; 0]);
        let why = format!(
            "{} and {} both say that they are part 1 of 3. Name each part of the right model with \
             --model",
            one[0].display(),
            two[0].display()
        );
        assert_eq!(files.why_not(), Some(why));

        // Then the user says it, and what is left belongs together.
        let files = shell.files(&[&two[2], &two[0], &two[1]]);
        assert_eq!(names(&files), [["1", "2", "3"], ["4", "5", "6"]]);
        assert_eq!(
            files.found[0].path, two[0],
            "what the user names comes first"
        );
        assert_eq!(files.why_not(), None);
    }

    #[test]
    fn a_part_that_the_user_names_finds_the_others_in_the_engine() {
        let dir = Directory::new("one-named");
        let (parts, _) = dir.split("blobs", ["1", "2", "3"]);
        let mut shell = Shell::new(&[]);
        let files = shell.files(&[&parts[1]]);
        let part = parts[1].display();
        let why = format!(
            "{part} is part 2 of 3, and part 1 of 3 was not found. Name each part with --model"
        );
        assert_eq!((files.found.len(), files.why_not()), (0, Some(why)));
        shell.open(&[&parts[0], &parts[2]]);
        let files = shell.files(&[&parts[1]]);
        assert_eq!(names(&files), [["1", "2", "3"]]);
        assert_eq!(files.why_not(), None);
    }

    /// An engine that has copied all tensors of a part has it neither mapped nor open.
    #[test]
    fn the_usual_names_lead_to_the_parts_that_are_not_open() {
        let dir = Directory::new("beside");
        let (parts, entries) = dir.split("usual", USUAL);
        let mut shell = Shell::new(&[]);
        shell.open(&[&parts[1]]);
        let files = shell.files(&[]);
        assert_eq!(paths(&files), [&parts[0]]);
        assert_eq!(files.found[0].model.table().entries, entries);

        fs::remove_file(&parts[2]).unwrap();
        let files = shell.files(&[]);
        let (open, gone) = (parts[1].display(), parts[2].display());
        let why = format!(
            "{open} is part 2 of 3, and part 3 of 3 cannot be used: {gone}: there is no such file. \
             Name each part with --model"
        );
        assert_eq!((files.found.len(), files.why_not()), (0, Some(why)));
    }
}
