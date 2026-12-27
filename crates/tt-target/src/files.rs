//! Finds the model files of an engine: first what it has mapped or open, then what its command line
//! names. A path is looked up as the engine sees it, because it can live in a container.
//!
//! The parts of a split model belong together by what each of them says about itself. Their names can
//! be anything. They only lead to parts that the engine has neither mapped nor open.

use std::{
    cell::Cell,
    collections::{BTreeMap, HashSet},
    ffi::OsStr,
    fs::{self, File, Metadata},
    io::{self, BufRead, BufReader, Seek},
    iter, mem,
    os::unix::{
        ffi::OsStrExt,
        fs::{FileExt, MetadataExt},
    },
    path::{Path, PathBuf},
};

use tt_model::{FileNo, Model, TableEntry, Words};
use tt_probe::MappedFile;

use crate::{
    memory::{FileId, Mapping, Mappings, Process},
    system::{self, Mapped, link_to, open_file, open_in_root},
};

/// A model on the disk.
pub struct OnDisk {
    /// As the engine sees it. A split model has the path of its first part.
    pub path: PathBuf,
    pub model: Model,
    parts: Vec<Part>,
    /// Its first file, which has the words. None when too many files were kept open before.
    first: Option<File>,
    /// So many bytes the kernel reads at once where a page is missing. None as long as nobody has
    /// asked the kernel.
    pub read_ahead_bytes: Option<u64>,
    /// Since when every page is noted that comes or leaves, on the clock of the events. None when
    /// nobody does that.
    pub followed_ns: Option<u64>,
    /// None when they cannot be read, and as long as nobody has asked for them.
    pub words: Option<Words>,
}

/// One file of a model.
struct Part {
    /// As the lists of mappings name it, and as `stat` does.
    id: FileId,
    stat: FileId,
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
            stat: by_stat(&file.metadata()?),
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
    /// The path is that of the user, who does not see the files as the engine does.
    path_is_ours: bool,
    /// The user has named it.
    named: bool,
    /// It was deleted, or replaced by another file, since the engine has loaded it. So its path and the
    /// names of the other parts lead nowhere, or to newer files.
    deleted: bool,
    header: tt_model::Part,
    part: Part,
    /// Kept open when it is the first part of its model.
    file: Option<File>,
}

impl Loose {
    fn read(path: &Path, file: &File, named: bool) -> Result<Loose, String> {
        let name = path.file_name().unwrap_or_default();
        let header = tt_model::Part::read(name, file).map_err(|why| why.to_string())?;
        Ok(Loose {
            path: path.to_owned(),
            path_is_ours: named,
            named,
            deleted: false,
            part: Part::new(file, header.size_bytes()).map_err(|why| why.to_string())?,
            file: None,
            header,
        })
    }

    /// Parts with the same answer are taken for parts of one model. None when this one lacks the sign.
    fn family(&self, sign: Sign) -> Option<Family> {
        let place = match sign {
            Sign::Version | Sign::Names => {
                let mut name = self.header.name_of(0)?;
                if self.deleted && matches!(sign, Sign::Version) {
                    name.push(OsStr::from_bytes(DELETED));
                }
                self.path.with_file_name(name)
            }
            Sign::Named if !self.named => return None,
            Sign::Directory => self.path.parent()?.to_owned(),
            Sign::Named | Sign::Numbers => PathBuf::new(),
        };
        // The engine asks only the first part how many tensors there are, and finds the others by their
        // names. ENGINE(llama.cpp b13710): src/llama-model-loader.cpp llama_model_loader
        let tensors = match sign {
            Sign::Version | Sign::Names => None,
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
    /// The usual names, in one directory, and all of them were replaced since or none was. An engine
    /// can have an older and a newer model of the same names.
    Version,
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
        let first = files.first_mut();
        let first = first.map(|first| (first.path.clone(), first.file.take()));
        let (path, first) = first.unwrap_or_default();
        let files = files.into_iter().map(|file| (file.header, file.part));
        let (headers, parts) = files.unzip();
        let model = tt_model::join(headers).map_err(|why| format!("{}: {why}", path.display()))?;
        Ok(OnDisk {
            path,
            model,
            parts,
            first,
            read_ahead_bytes: None,
            followed_ns: None,
            words: None,
        })
    }

    /// Reads the words from the file that was found, whatever lies under its path by now.
    fn read_words(&mut self) -> Result<(), String> {
        let words = match &self.first {
            Some(file) => Words::of_file(file).map_err(|why| why.to_string()),
            None => Err("too many other files are open".to_owned()),
        };
        let words = words.map_err(|why| format!("{}: {why}", self.path.display()))?;
        self.words = Some(words);
        Ok(())
    }

    /// Adds the tensors of a further file to the model. Gives the file back when they do not fit.
    fn add(&mut self, further: OnDisk) -> Result<(), Box<OnDisk>> {
        let mut table = self.model.table().clone();
        let more = further.model.table();
        // Alone in its file, this table replaces the one that the model has.
        // ENGINE(llama.cpp b13710): src/llama-model-loader.cpp llama_model_loader
        if let [only] = more.entries.as_slice()
            && only.name == PER_LAYER
        {
            table.entries.retain(|entry| entry.name != PER_LAYER);
        }
        let first = u32::try_from(table.files.len()).unwrap_or(u32::MAX);
        let entries = more.entries.iter().cloned().map(|entry| TableEntry {
            file: FileNo(first.saturating_add(entry.file.0)),
            ..entry
        });
        table.entries.extend(entries);
        table.files.extend(more.files.iter().cloned());
        let Ok(model) = Model::new(table) else {
            return Err(Box::new(further));
        };
        self.model = model;
        self.parts.extend(further.parts);
        Ok(())
    }

    /// Which of its files lies here, by its place among the files of the model.
    pub fn file_at(&self, mapping: &Mapping) -> Option<usize> {
        let id = mapping.file.as_ref()?;
        self.parts.iter().position(|part| part.id == *id)
    }

    /// An engine that has copied it has at least so much memory of its own. A quarter less than the
    /// tensors have, because some models have tensors that an engine leaves out.
    /// ENGINE(llama.cpp b13710): src/llama-model-loader.h TENSOR_SKIP
    pub fn least_copied_bytes(&self) -> u64 {
        let tensors = self.model.tensors();
        let bytes = tensors.fold(0_u64, |sum, (_, of)| {
            sum.saturating_add(of.range.len_bytes())
        });
        bytes / 4 * 3
    }

    /// Whether the engine has one of its files mapped.
    pub fn is_mapped(&self, maps: &Mappings) -> bool {
        maps.iter().any(|mapping| self.file_at(mapping).is_some())
    }

    /// Whether one of its files is among these, as `stat` names them.
    pub fn is_among(&self, files: &HashSet<FileId>) -> bool {
        self.parts.iter().any(|part| files.contains(&part.stat))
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

/// So many paths on a command line are looked at. An engine has far fewer, but anybody can start a
/// program that looks like one.
const MOST_PATHS: usize = 1000;

/// So many bytes are read of the headers of an engine's files, where each header counts for at least
/// the second number, and each file that is opened for the third. The largest vocabulary among the
/// examples of llama.cpp takes 16 MB, and beside it there is room for a model in four hundred parts.
/// But anybody can start a program that looks like an engine and has thousands of files or endless
/// headers, and nobody should have to wait for that.
const MOST_HEADER_BYTES: u64 = 128 << 20;
const LEAST_HEADER_BYTES: u64 = 256 << 10;
const FILE_BYTES: u64 = 16 << 10;
const TOO_MANY: &str = "the engine has too many files to look at them all";

/// So many files are kept open for one engine. It has a few models, and a process may open only a
/// limited number of files.
const MOST_KEPT: usize = 32;

/// A table that models for small devices have. It is the largest part of them.
const PER_LAYER: &str = "per_layer_token_embd.weight";

/// The kernel puts this behind the path of a file that was deleted, or replaced by another one.
/// KERNEL(7.0, 7.4): fs/d_path.c d_path
const DELETED: &[u8] = b" (deleted)";

/// The path that a file had, and whether it was deleted since. `path` comes from the kernel.
fn own_path(path: &Path) -> (PathBuf, bool) {
    let bytes = path.as_os_str().as_bytes();
    let own = bytes.strip_suffix(DELETED);
    let path = OsStr::from_bytes(own.unwrap_or(bytes));
    (path.into(), own.is_some())
}

/// A path as the lists of mappings have it. The kernel writes a line break in it as a number.
/// KERNEL(7.0, 7.4): fs/proc/task_mmu.c show_map_vma
fn as_listed(path: &Path) -> String {
    path.to_string_lossy().replace('\n', "\\012")
}

/// The path that an open file had, in the words that the kernel has for those of the engine.
fn path_of(file: &File) -> io::Result<PathBuf> {
    Ok(own_path(&fs::read_link(link_to(file))?).0)
}

/// Where a process has the link that leads to a mapped file, also when its path does not any more. Only
/// root can follow it.
fn link_at(mapping: &Mapping) -> String {
    format!("map_files/{:x}-{:x}", mapping.start.0, mapping.end.0)
}

/// What `stat` says about a file, in the form of the mappings. There, the device can be another one.
fn by_stat(about: &Metadata) -> FileId {
    let device = about.dev();
    FileId {
        device: format!("{:02x}:{:02x}", libc::major(device), libc::minor(device)),
        inode: about.ino(),
    }
}

/// The name of a file as the kernel writes it into the lists of mappings. `stat` can name another
/// device for the same file, so the file is mapped here and looked up in our own list.
fn id_of(file: &File) -> io::Result<FileId> {
    id_at(&Mapped::new(file, 1)?)
}

fn id_at(mapped: &Mapped) -> io::Result<FileId> {
    // The kernel puts a new mapping below the older ones, so it stands near the front of a list that
    // can be long. KERNEL(7.0, 7.4): mm/vma.c unmapped_area_topdown
    for line in BufReader::new(File::open("/proc/self/maps")?).split(b'\n') {
        let line = Mappings::parse(&String::from_utf8_lossy(&line?));
        if let Some(mapping) = line.at(mapped.address()) {
            return (mapping.file.clone()).ok_or_else(|| io::ErrorKind::NotFound.into());
        }
    }
    Err(io::ErrorKind::NotFound.into())
}

/// Why a file could not be opened, in words that go on after its name.
fn reason(why: &io::Error) -> String {
    match why.kind() {
        io::ErrorKind::NotFound => "there is no such file".to_owned(),
        io::ErrorKind::PermissionDenied => "you are not allowed to read it".to_owned(),
        _ => format!("it cannot be read: {why}"),
    }
}

/// The ordinary files that a process has open now, as `stat` names them, and the links that lead to
/// them. Most of what it has open can be connections.
fn open_files(process: Process) -> impl Iterator<Item = (FileId, PathBuf)> {
    let links = fs::read_dir(process.file("fd"));
    let links = links.into_iter().flatten().flatten();
    links.filter_map(|entry| {
        let link = entry.path();
        let about = fs::metadata(&link).ok()?;
        about.is_file().then(|| (by_stat(&about), link))
    })
}

fn begins_like_a_model(file: &File) -> bool {
    let mut start = [0; 4];
    file.read_exact_at(&mut start, 0).is_ok() && start == *b"GGUF"
}

/// The model files of one engine.
pub struct Files {
    process: Process,
    /// What was looked at, model or not. A newer file can come to lie under a known path.
    seen: HashSet<(PathBuf, FileId)>,
    /// The paths of all files that the engine has mapped or open. When one was replaced since, the file
    /// that lies there now is not the one that the engine has.
    held: HashSet<String>,
    /// The files that it had open at the last look, as `stat` names them.
    pub open: HashSet<FileId>,
    /// The parts of split models that still lack others.
    loose: Vec<Loose>,
    /// Why files that look like models are none, with true for those that the user has named.
    broken: Vec<(bool, String)>,
    /// How many files were kept open.
    kept: usize,
    /// How many more bytes of headers are read during this look.
    left_bytes: Cell<u64>,
    /// Whether somebody has asked for the words of the models.
    pub reads_words: bool,
    pub found: Vec<OnDisk>,
}

impl Files {
    /// `named` are files that the user names. They come first.
    pub fn new(process: Process, named: &[PathBuf]) -> Result<Files, String> {
        let mut files = Files {
            process,
            seen: HashSet::new(),
            held: HashSet::new(),
            open: HashSet::new(),
            loose: Vec::new(),
            broken: Vec::new(),
            kept: 0,
            left_bytes: Cell::new(MOST_HEADER_BYTES),
            reads_words: false,
            found: Vec::new(),
        };
        for path in named {
            let file = open_file(path).map_err(|why| reason(&why));
            let loose = file.and_then(|file| files.read(path, file, true));
            let is_model = |loose: Loose| match loose.header.is_adapter() {
                true => Err("it is an adapter, and no model".to_owned()),
                false => Ok(loose),
            };
            let loose = loose.and_then(is_model);
            let loose = loose.map_err(|why| format!("{}: {why}", path.display()))?;
            // Somebody can name a file twice, also under two names.
            if !files.has(&loose.part.id) {
                files.add(loose);
            }
        }
        files.join();
        Ok(files)
    }

    /// Reads the words of all models, and from now on also of each one that is found. When models are
    /// there and none has words, this says why. One with words is enough: that for the pictures has
    /// none.
    pub fn read_words(&mut self) -> Result<(), String> {
        self.reads_words = true;
        let mut why_not = None;
        for on_disk in &mut self.found {
            why_not = why_not.or(on_disk.read_words().err());
        }
        match why_not {
            Some(why) if self.found.iter().all(|on_disk| on_disk.words.is_none()) => Err(why),
            _ => Ok(()),
        }
    }

    /// Looks for files that are new since the last time. New models stand behind the others.
    pub fn look(&mut self, maps: &Mappings) {
        self.look_within(MOST_HEADER_BYTES, maps);
    }

    /// Whether the engine has opened or closed a file since the last look.
    pub fn have_changed(&self) -> bool {
        let now: HashSet<FileId> = open_files(self.process).map(|(id, _)| id).collect();
        now != self.open
    }

    /// The same with another bound. What is left out is looked at the next time.
    fn look_within(&mut self, most_bytes: u64, maps: &Mappings) {
        // Those that the user has named are as new as the others at the first look.
        let known = match self.seen.is_empty() {
            true => 0,
            false => self.found.len(),
        };
        self.held.clear();
        self.left_bytes.set(most_bytes);
        for mapping in maps.iter() {
            if let Some(id) = &mapping.file {
                let link = self.process.file(&link_at(mapping));
                self.consider(Path::new(&mapping.path), id, &link);
            }
        }
        let mut open = HashSet::new();
        for (id, link) in open_files(self.process) {
            if let Ok(path) = fs::read_link(&link) {
                self.consider(&path, &id, &link);
            }
            open.insert(id);
        }
        self.open = open;
        let arguments = self.process.arguments();
        let paths = arguments.iter().flat_map(|argument| {
            let value = argument.split_once('=').map(|(_, value)| value);
            // One argument can name several files.
            let several = argument
                .split(',')
                .filter(|path| path.len() < argument.len());
            iter::once(argument.as_str()).chain(value).chain(several)
        });
        let paths = paths.filter(|path| !path.is_empty() && !path.starts_with('-'));
        for path in paths.take(MOST_PATHS) {
            self.consider_argument(Path::new(path));
        }
        self.join();
        if self.found.len() > known {
            self.add_further_files(&arguments, known);
        }
        let too_many = (false, TOO_MANY.to_owned());
        if self.left_bytes.get() == 0 && !self.broken.contains(&too_many) {
            self.broken.push(too_many);
        }
    }

    fn count(&self, read_bytes: u64) {
        let left_bytes = self.left_bytes.get().saturating_sub(read_bytes);
        self.left_bytes.set(left_bytes);
    }

    /// The engine can be told to take the tensors of further files for its model. They are no parts of
    /// it by what they say about themselves. The first models are `known` already, and those stay as
    /// they are.
    /// ENGINE(llama.cpp b13710): common/arg.cpp common_params_parser_init
    fn add_further_files(&mut self, arguments: &[String], known: usize) {
        let behind = |options: [&'static str; 2]| {
            let pairs = arguments.iter().zip(arguments.iter().skip(1));
            let pairs = pairs.filter(move |(option, _)| options.contains(&option.as_str()));
            pairs.map(|(_, value)| value)
        };
        let id = |files: &Files, path: &str| id_of(&files.open_there(Path::new(path)).ok()?).ok();
        let main = behind(["-m", "--model"]).next_back();
        let main = main.and_then(|path| id(self, path));
        let paths = behind(["--ple", "--shard"]).flat_map(|paths| paths.split(','));
        let ids = paths.take(MOST_PATHS).filter_map(|path| id(self, path));
        let ids: Vec<FileId> = ids.filter(|id| Some(id) != main.as_ref()).collect();
        let (mut new, mut further) = (self.found.split_off(known), Vec::new());
        for id in ids {
            let is_it = |m: &OnDisk| m.parts.len() == 1 && m.parts[0].id == id;
            if let Some(place) = new.iter().position(is_it) {
                further.push(new.remove(place));
            }
        }
        let is_main = |m: &&mut OnDisk| m.parts.iter().any(|part| Some(&part.id) == main.as_ref());
        for one in further {
            let model = match new.as_mut_slice() {
                // An engine that downloads its model has no path of it on the command line.
                [only] if main.is_none() => Some(only),
                several => several.iter_mut().find(is_main),
            };
            let left = match model {
                Some(model) => model.add(one).err().map(|one| *one),
                // Its model was not found, and alone it is none.
                None if main.is_some() => None,
                None => Some(one),
            };
            new.extend(left);
        }
        self.found.extend(new);
    }

    /// Opens the file that has this path for the engine.
    fn open_by_path(&self, path: &Path) -> io::Result<File> {
        let root = self.process.file("root");
        if let Ok(path) = path.strip_prefix("/") {
            return open_in_root(&root, path);
        }
        // The path begins at the engine's directory, and a link in it at the root. The kernel takes only
        // one of them, so the directory becomes a part of the path.
        let directory = fs::read_link(self.process.file("cwd"))?;
        let inside = directory.strip_prefix(fs::read_link(&root)?);
        let inside = inside.map_err(|_| io::ErrorKind::NotFound)?;
        open_in_root(&root, &inside.join(path))
    }

    /// Takes a file that the engine has mapped or open when it is a model. `path` is what the kernel
    /// calls it, and `link` leads to it also when the path does not.
    fn consider(&mut self, path: &Path, id: &FileId, link: &Path) {
        let (path, deleted) = own_path(path);
        self.held.insert(as_listed(&path));
        if self.left_bytes.get() == 0 || !self.seen.insert((path.clone(), id.clone())) {
            return;
        }
        self.count(FILE_BYTES);
        // Only root can follow the link of a mapping. The path can lead to another file by now.
        let by_path = || {
            let file = self.open_by_path(&path).ok();
            let file = file.filter(begins_like_a_model)?;
            (id_of(&file).ok()? == *id).then_some(file)
        };
        if let Some(file) = open_file(link).ok().or_else(by_path) {
            self.take(&path, deleted, file);
        }
    }

    /// Takes a file that the command line names when it is a model. An engine that has copied its model
    /// has it neither mapped nor open.
    fn consider_argument(&mut self, path: &Path) {
        let file = self.open_there(path);
        if let Ok(file) = file
            && let Ok(about) = file.metadata()
            && self.seen.insert((path.to_owned(), by_stat(&about)))
        {
            self.take(path, false, file);
        }
    }

    /// Opens what lies at this path of the engine now, unless the engine has an older file from there.
    fn open_there(&self, path: &Path) -> Result<File, String> {
        let file = self.open_by_path(path).map_err(|why| reason(&why))?;
        let is_held = path_of(&file).is_ok_and(|path| self.held.contains(&as_listed(&path)));
        if is_held && !id_of(&file).is_ok_and(|id| self.knows(&id)) {
            return Err("the engine has loaded the file that was there before".to_owned());
        }
        Ok(file)
    }

    /// Reads the header of a file, unless those before it were too long.
    fn read(&self, path: &Path, file: File, named: bool) -> Result<Loose, String> {
        if self.left_bytes.get() == 0 && !named {
            return Err(TOO_MANY.to_owned());
        }
        let one = Loose::read(path, &file, named);
        // This says how far it was read, also when it is broken.
        let read_bytes = (&file).stream_position().unwrap_or(u64::MAX);
        self.count(read_bytes.max(LEAST_HEADER_BYTES));
        let one = one?;
        let file = (one.header.no() == 0).then_some(file);
        Ok(Loose { file, ..one })
    }

    fn take(&mut self, path: &Path, deleted: bool, file: File) {
        if !begins_like_a_model(&file) || id_of(&file).is_ok_and(|id| self.has(&id)) {
            return;
        }
        match self.read(path, file, false) {
            Ok(one) if one.header.is_adapter() => {}
            Ok(one) => self.add(Loose { deleted, ..one }),
            Err(why) => self
                .broken
                .push((false, format!("{}: {why}", path.display()))),
        }
    }

    /// The model to which the file belongs that is mapped here, by its place among those that were
    /// found. When a file is mapped here and there is None, no model was found for it. Then nobody
    /// knows what of it is in RAM, nor what is read of it.
    pub fn model_at(&self, mapping: &Mapping) -> Option<usize> {
        let mut found = self.found.iter();
        found.position(|on_disk| on_disk.file_at(mapping).is_some())
    }

    /// The name of the file on a disk that is mapped here. None for other memory that the kernel
    /// describes like a file: that of a GPU, and what several programs share.
    pub fn name_at(&self, mapping: &Mapping) -> Option<String> {
        match open_file(&self.process.file(&link_at(mapping))) {
            Ok(file) if system::lies_in_memory(&file) => return None,
            // Some file systems let nobody in but the user who has mounted them, and not even root.
            Err(why) if why.kind() != io::ErrorKind::PermissionDenied => return None,
            _ => {}
        }
        let (path, _) = own_path(Path::new(&mapping.path));
        Some(path.file_name()?.to_string_lossy().into_owned())
    }

    /// Whether this file belongs to a model that was found.
    fn has(&self, id: &FileId) -> bool {
        let mut parts = self.found.iter().flat_map(|on_disk| &on_disk.parts);
        parts.any(|part| part.id == *id)
    }

    /// Whether this file was read, also when its model was not found.
    fn knows(&self, id: &FileId) -> bool {
        self.has(id) || self.loose.iter().any(|one| one.part.id == *id)
    }

    /// A model in one file is found with it. A part of a split one waits for the others.
    fn add(&mut self, mut one: Loose) {
        one.file = one.file.filter(|_| self.kept < MOST_KEPT);
        self.kept += usize::from(one.file.is_some());
        if one.header.count() == 1 {
            return self.make(vec![one]);
        }
        let mut loose = self.loose.iter_mut();
        match loose.find(|known| known.part.id == one.part.id) {
            // One file with two names. The usual one leads to the other parts.
            Some(known) if known.header.name_of(0).is_none() => {
                known.path = one.path;
                known.path_is_ours = one.path_is_ours;
                known.deleted = one.deleted;
                known.header = one.header;
            }
            Some(_) => {}
            None => self.loose.push(one),
        }
    }

    fn make(&mut self, files: Vec<Loose>) {
        let named = files.iter().any(|file| file.named);
        match OnDisk::new(files) {
            Ok(mut on_disk) => {
                if self.reads_words {
                    // Without them its text is told as unknown.
                    let _ = on_disk.read_words();
                }
                self.found.push(on_disk);
            }
            Err(why) => self.broken.push((named, why)),
        }
    }

    /// Makes the models whose parts are all here, or lie beside those that are.
    fn join(&mut self) {
        self.join_by(Sign::Version);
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
        let was_replaced =
            |other: &Loose| other.deleted && other.family(Sign::Names) == one.family(Sign::Names);
        let file = if self.loose.iter().any(was_replaced) {
            Err(
                "other parts were replaced after the engine had loaded them, and this one can be \
                 newer as well"
                    .to_owned(),
            )
        } else if one.path_is_ours {
            open_file(&path).map_err(|why| reason(&why))
        } else {
            self.open_there(&path)
        };
        let other = file.and_then(|file| self.read(&path, file, one.named));
        let why = match other {
            Ok(other) if other.header.no() == no && other.header.count() == one.header.count() => {
                let path_is_ours = one.path_is_ours;
                return Ok(Loose {
                    path_is_ours,
                    ..other
                });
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
pub mod tests {
    use std::{
        io::Write,
        process::{Child, ChildStdout, Command, Stdio},
    };

    use super::*;

    /// A shell in the place of an engine. It has the files open that it is told to open.
    pub struct Shell {
        program: Child,
        answers: BufReader<ChildStdout>,
    }

    impl Shell {
        /// These arguments stand on its command line.
        pub fn new(arguments: &[&str]) -> Shell {
            Shell::new_in(Path::new("/"), arguments)
        }

        fn new_in(dir: &Path, arguments: &[&str]) -> Shell {
            let mut program = Command::new("sh")
                .args(["-s", "--"])
                .args(arguments)
                .current_dir(dir)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .unwrap();
            let answers = BufReader::new(program.stdout.take().unwrap());
            let mut shell = Shell { program, answers };
            // The kernel does not know its arguments before it runs.
            shell.run(String::new());
            shell
        }

        /// Opens these files and closes the ones from before. There is room for seven.
        pub fn open(&mut self, files: &[&Path]) {
            let close = |no| format!("exec {no}<&-\n");
            self.run((3..10).map(close).collect());
            self.open_more(3, files);
        }

        /// Opens these files as well, under this number and the ones behind it.
        fn open_more(&mut self, first: u8, files: &[&Path]) {
            let open = |(no, file): (u8, &&Path)| format!("exec {no}<'{}'\n", file.display());
            self.run((first..).zip(files).map(open).collect());
        }

        /// Runs these lines, each with its end.
        pub fn run(&mut self, lines: String) {
            let mut input = self.program.stdin.as_ref().unwrap();
            writeln!(input, "{lines}echo done").unwrap();
            let mut answer = String::new();
            self.answers.read_line(&mut answer).unwrap();
            assert_eq!(answer, "done\n");
        }

        /// Nothing is left of it but its number.
        pub fn end(&mut self) {
            self.program.kill().unwrap();
            self.program.wait().unwrap();
        }

        pub fn process(&self) -> Process {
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
    pub struct Directory(pub PathBuf);

    impl Directory {
        pub fn new(name: &str) -> Directory {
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
        assert!(!begins_like_a_model(&open_file(&own).unwrap()));
        assert!(open_file(Path::new("/dev/zero")).is_err());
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

    /// Writes a model file with these tensors. Each has eight numbers.
    fn write_model(path: &Path, tensors: &[&str]) {
        let count = |count: usize| u64::try_from(count).unwrap().to_le_bytes();
        let text = |text: &str| [&count(text.len())[..], text.as_bytes()].concat();
        let mut file = [&b"GGUF\x03\0\0\0"[..], &count(tensors.len()), &count(1)].concat();
        file.extend(text("general.architecture"));
        file.extend([&8_u32.to_le_bytes()[..], &text("llama")].concat());
        for (i, name) in tensors.iter().enumerate() {
            file.extend(text(name));
            file.extend([1_u32.to_le_bytes(), 8_u32.to_le_bytes(), [0; 4], [0; 4]].concat());
            file.extend(count(32 * i));
        }
        file.resize(file.len().next_multiple_of(32) + 32 * tensors.len(), 0);
        fs::write(path, file).unwrap();
    }

    /// The engine takes further files with tensors for its model, wherever they lie.
    #[test]
    fn files_that_are_added_to_a_model_belong_to_it() {
        let dir = Directory::new("added");
        let path = |name: &str| dir.0.join(name);
        write_model(&path("model"), &["output.weight", PER_LAYER]);
        write_model(
            &path("layer"),
            &["blk.0.attn_q.weight", "blk.0.attn_k.weight"],
        );
        write_model(&path("table"), &[PER_LAYER]);
        write_model(&path("draft"), &["output.weight"]);
        let shell = Shell::new_in(
            &dir.0,
            &[
                "-m",
                "model",
                "--shard",
                "layer,none",
                "--ple",
                "table",
                "-md",
                "draft",
            ],
        );
        let files = shell.files(&[]);
        assert_eq!(
            names(&files),
            [vec!["draft"], vec!["model", "layer", "table"]]
        );
        let model = files.found.iter().find(|m| m.path == Path::new("model"));
        let entries = model.unwrap().model.table().entries.iter();
        let places: Vec<(&str, u32)> = entries.map(|e| (e.name.as_str(), e.file.0)).collect();
        // The engine does not read the table that lies in the model then.
        let expected = [
            ("output.weight", 0),
            ("blk.0.attn_q.weight", 1),
            ("blk.0.attn_k.weight", 1),
            (PER_LAYER, 2),
        ];
        assert_eq!(places, expected);
    }

    /// The engine needs no part that holds only a table which is given on its own. We do, but that file
    /// alone is no model.
    #[test]
    fn a_file_that_is_added_is_no_model_when_that_one_is_not_found() {
        let dir = Directory::new("added-to-none");
        let (parts, _) = dir.split("model", USUAL);
        fs::remove_file(&parts[1]).unwrap();
        write_model(&dir.0.join("table"), &[PER_LAYER]);
        let first = parts[0].to_str().unwrap();
        let shell = Shell::new_in(&dir.0, &["-m", first, "--ple", "table"]);
        let files = shell.files(&[]);
        assert!(files.found.is_empty());
        let why = files.why_not().unwrap();
        assert!(
            why.starts_with(&format!("{first} is part 1 of 3, and part 2 of 3")),
            "{why}"
        );
    }

    /// Only little is read of it.
    #[test]
    fn a_large_file_that_is_broken_hides_no_model() {
        let dir = Directory::new("large");
        let broken = dir.0.join("broken");
        fs::write(&broken, "GGUF of some other kind").unwrap();
        let file = File::options().write(true).open(&broken).unwrap();
        file.set_len(1 << 30).unwrap();
        let good = tt_fixtures::model(&dir.0, "dense").unwrap().files[0].clone();
        let shell = Shell::new(&[&broken, &good].map(|path| path.to_str().unwrap()));
        assert_eq!(names(&shell.files(&[])), [["dense.gguf"]]);
    }

    /// Anybody can start a program that looks like an engine with thousands of such files.
    #[test]
    fn files_with_endless_headers_are_not_all_read() {
        let dir = Directory::new("endless");
        let paths = ["1", "2", "3", "4"].map(|name| dir.0.join(name));
        for path in &paths {
            // No tensors, and one setting without a name, which is a text of 64 MiB.
            let numbers = [3, 0, 0, 1, 0, 0, 0, 8, 1 << 26, 0_u32].map(u32::to_le_bytes);
            fs::write(path, [&b"GGUF"[..], numbers.as_flattened()].concat()).unwrap();
            let file = File::options().write(true).open(path).unwrap();
            file.set_len((1 << 26) + 64).unwrap();
        }
        let shell = Shell::new(&paths.each_ref().map(|path| path.to_str().unwrap()));
        assert_eq!(names(&shell.files(&[])), [["1"], ["2"]]);
        // The user can name them all the same.
        assert_eq!(shell.files(&[&paths[3], &paths[2]]).found.len(), 4);
    }

    /// To open each of a million files takes minutes.
    #[test]
    fn a_process_with_endless_files_is_not_looked_at_for_ever() {
        let dir = Directory::new("files");
        let model = tt_fixtures::model(&dir.0, "dense").unwrap().files[0].clone();
        let others = ["1", "2", "3", "4"].map(|name| dir.0.join(name));
        for path in &others {
            fs::write(path, "no model").unwrap();
        }
        let mut shell = Shell::new(&[]);
        shell.open(&others.each_ref().map(PathBuf::as_path));
        shell.open_more(7, &[&model]);
        let mut files = Files::new(shell.process(), &[]).unwrap();
        files.look_within(4 * FILE_BYTES, &Mappings::default());
        assert!(files.found.is_empty());
        assert_eq!(files.why_not().as_deref(), Some(TOO_MANY));
        // The next look begins where this one had to end.
        files.look_within(4 * FILE_BYTES, &Mappings::default());
        assert_eq!(names(&files), [["dense.gguf"]]);
    }

    /// For the kernel a name is a row of bytes, and need not be text.
    #[test]
    fn a_name_that_is_no_text_hides_no_model() {
        let dir = Directory::new("bytes");
        let file = tt_fixtures::model(&dir.0, "dense").unwrap().files[0].clone();
        let strange = dir.0.join(OsStr::from_bytes(b"\xff.gguf"));
        fs::copy(&file, &strange).unwrap();
        let shell = Shell::new(&["-m", file.to_str().unwrap()]);
        assert_eq!(paths(&shell.files(&[&strange])), [&file, &strange]);
    }

    /// The list of mappings writes some names in another way than the command line. The older file under
    /// such a name is still the one that the engine has.
    #[test]
    fn a_newer_file_with_a_strange_name_is_not_the_one_that_is_loaded() {
        let dir = Directory::new("strange");
        let file = tt_fixtures::model(&dir.0, "dense").unwrap().files[0].clone();
        let strange = dir.0.join("two\nlines.gguf");
        fs::rename(&file, &strange).unwrap();
        let shell = Shell::new(&["-m", strange.to_str().unwrap()]);
        let mut files = Files::new(shell.process(), &[]).unwrap();
        files.look(&Mappings::parse(&format!(
            "7f0000000000-7f0000001000 r--s 00000000 08:01 1 {}/two\\012lines.gguf (deleted)\n",
            dir.0.display()
        )));
        assert!(files.found.is_empty());
        let mut files = Files::new(shell.process(), &[]).unwrap();
        files.look(&Mappings::default());
        assert_eq!(paths(&files), [&strange]);
    }

    #[test]
    fn the_words_come_from_the_file_that_was_found() {
        let dir = Directory::new("words");
        let whole = tt_fixtures::model(&dir.0, "dense").unwrap().files[0].clone();
        let (parts, _) = dir.split("split", ["c", "a", "b"]);
        let mut shell = Shell::new(&[]);
        shell.open(&[&whole, &parts[1], &parts[0], &parts[2]]);
        let mut files = shell.files(&[]);
        assert_eq!(files.found.len(), 2);
        // Now one of them has no path any more, and that of the other one leads to a file without words.
        fs::remove_file(&whole).unwrap();
        write_model(&dir.0.join("newer"), &["output.weight"]);
        fs::rename(dir.0.join("newer"), &parts[0]).unwrap();
        // They can be read more than once.
        for _ in 0..2 {
            files.read_words().unwrap();
            for on_disk in &mut files.found {
                let words = on_disk.words.take().unwrap();
                assert_eq!(words.get(20), Some(&b"token 20"[..]));
            }
        }
    }

    #[test]
    fn one_model_with_words_is_enough() {
        let dir = Directory::new("some-words");
        let whole = tt_fixtures::model(&dir.0, "dense").unwrap().files[0].clone();
        let without = dir.0.join("without.gguf");
        write_model(&without, &["output.weight"]);
        let has_words = |files: &Files| -> Vec<bool> {
            let of_model = |on_disk: &OnDisk| on_disk.words.is_some();
            files.found.iter().map(of_model).collect()
        };
        let mut shell = Shell::new(&[]);
        // Nobody knows yet which model comes.
        let mut files = shell.files(&[]);
        assert_eq!(files.read_words(), Ok(()));
        shell.open(&[&without]);
        files.look(&Mappings::default());
        assert_eq!(has_words(&files), [false]);
        let why = files.read_words().unwrap_err();
        assert!(why.starts_with(without.to_str().unwrap()), "{why}");
        shell.open_more(4, &[&whole]);
        files.look(&Mappings::default());
        assert_eq!(has_words(&files), [false, true]);
        assert_eq!(files.read_words(), Ok(()));
    }

    /// Then only one of them lies where its name says, and the engine is told about the others.
    #[test]
    fn the_parts_of_a_model_can_lie_in_several_directories() {
        let dir = Directory::new("several");
        let (parts, _) = dir.split("first", USUAL);
        let elsewhere = |part: &PathBuf| {
            let place = dir.0.join(part.file_name().unwrap());
            fs::rename(part, &place).unwrap();
            place.to_str().unwrap().to_owned()
        };
        let others = [&parts[1], &parts[2]].map(elsewhere).join(",");
        let shell = Shell::new(&["-m", parts[0].to_str().unwrap(), "--shard", &others]);
        assert_eq!(names(&shell.files(&[])), [USUAL]);
    }

    #[test]
    fn an_adapter_is_no_model_of_its_own() {
        let dir = Directory::new("adapter");
        let [model, adapter] = ["dense", "adapter"]
            .map(|label| tt_fixtures::model(&dir.0, label).unwrap().files[0].clone());
        let [first, second] = [&model, &adapter].map(|path| path.to_str().unwrap());
        let shell = Shell::new(&["-m", first, "--lora", second]);
        assert_eq!(names(&shell.files(&[])), [["dense.gguf"]]);
        let refused = Files::new(shell.process(), std::slice::from_ref(&adapter)).err();
        assert_eq!(
            refused.unwrap(),
            format!("{second}: it is an adapter, and no model")
        );
    }

    #[test]
    fn a_model_that_is_named_twice_is_found_once() {
        let dir = Directory::new("twice");
        let file = tt_fixtures::model(&dir.0, "dense").unwrap().files[0].clone();
        let (link, other) = (dir.0.join("link"), dir.0.join("other-name"));
        std::os::unix::fs::symlink(&file, &link).unwrap();
        fs::hard_link(&file, &other).unwrap();
        let (parts, _) = dir.split("split", USUAL);
        let shell = Shell::new(&[]);
        let files = shell.files(&[&file, &parts[0], &file, &link, &parts[0], &other, &parts[1]]);
        assert_eq!(names(&files), [vec!["dense.gguf"], USUAL.to_vec()]);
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

    /// The user and the engine have different names for one file, and the engine has its own directory.
    #[test]
    fn a_name_is_looked_up_where_it_comes_from() {
        let dir = Directory::new("where");
        let (parts, _) = dir.split("blobs", ["c", "a", "b"]);
        for (part, link) in parts.iter().zip(USUAL) {
            std::os::unix::fs::symlink(part, dir.0.join(link)).unwrap();
        }
        let shell = Shell::new_in(&dir.0, &["-m", USUAL[0]]);
        let files = shell.files(&[&parts[0]]);
        assert_eq!(names(&files), [USUAL]);
        assert_eq!(files.found[0].path, Path::new(USUAL[0]));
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

    #[test]
    fn a_mapped_file_belongs_to_a_model_that_was_found_or_to_none() {
        let dir = Directory::new("mapped");
        let made = |label| tt_fixtures::model(&dir.0, label).unwrap().files[0].clone();
        let (first, second, unknown) = (made("dense"), made("padded"), made("tied"));
        let files = Files::new(Process::own(), &[first, second.clone()]).unwrap();
        let mapped =
            [&second, &unknown].map(|path| Mapped::new(&File::open(path).unwrap(), 1).unwrap());
        let maps = Process::own().mappings().unwrap();
        let model = |mapped: &Mapped| files.model_at(maps.at(mapped.address()).unwrap());
        assert_eq!(mapped.each_ref().map(model), [Some(1), None]);
        let memory = maps.iter().find(|m| m.path == "[stack]").unwrap();
        assert_eq!(files.model_at(memory), None);
    }

    /// Puts another model under this path, as somebody does who brings a model up to date.
    fn replace(path: &Path, dir: &Directory, label: &str) {
        let newer = tt_fixtures::model(&dir.0, label).unwrap();
        fs::rename(&newer.files[0], path).unwrap();
    }

    /// The name of each model that was found, in the order in which they were.
    fn models(files: &Files) -> Vec<&str> {
        files.found.iter().map(|found| found.model.name()).collect()
    }

    /// An engine can let its model go while nobody asks it anything, and load the file again later.
    #[test]
    fn a_newer_file_under_a_known_path_is_a_model_of_its_own() {
        let dir = Directory::new("newer");
        let path = dir.0.join("served.gguf");
        replace(&path, &dir, "dense");
        let mut shell = Shell::new(&["-m", path.to_str().unwrap()]);
        shell.open(&[&path]);
        let mut files = shell.files(&[]);
        assert_eq!(models(&files), ["dense"]);
        replace(&path, &dir, "padded");
        shell.open(&[&path]);
        for _ in 0..2 {
            files.look(&Mappings::default());
            assert_eq!(models(&files), ["dense", "padded"]);
        }
    }

    #[test]
    fn a_file_that_was_replaced_keeps_its_name_and_the_newer_one_is_not_loaded() {
        let dir = Directory::new("replaced");
        let path = dir.0.join("served.gguf");
        // This model has no name but that of its file.
        fs::rename(tt_fixtures::routed(&dir.0, 1).unwrap().file, &path).unwrap();
        // The command line leads there in more than one way.
        let link = dir.0.join("link.gguf");
        std::os::unix::fs::symlink("served.gguf", &link).unwrap();
        let by_link = format!("--model={}", link.display());
        let mut shell = Shell::new(&["-m", path.to_str().unwrap(), &by_link]);
        shell.open(&[&path]);
        replace(&path, &dir, "dense");
        let files = shell.files(&[]);
        assert_eq!(
            (models(&files), paths(&files)),
            (vec!["served.gguf"], vec![&*path])
        );

        // When an engine has copied its model, nothing but the path leads to it.
        shell.open(&[]);
        assert_eq!(models(&shell.files(&[])), ["dense"]);
    }

    #[test]
    fn parts_that_were_replaced_are_not_mixed_with_newer_ones() {
        let dir = Directory::new("parts-replaced");
        let (parts, entries) = dir.split("served", USUAL);
        let all = [&*parts[0], &*parts[1], &*parts[2]];
        let mut shell = Shell::new(&["-m", parts[0].to_str().unwrap()]);
        shell.open(&all);
        let newer = |part: &Path| {
            let mut bytes = fs::read(part).unwrap();
            // The model gets another name. Only the first part has it, behind its length.
            if let Some(at) = bytes.windows(9).position(|w| w == b"\x05\0\0\0\0\0\0\0s") {
                bytes[at + 8..at + 13].copy_from_slice(b"newer");
            }
            let new = dir.0.join("new");
            fs::write(&new, bytes).unwrap();
            fs::rename(new, part).unwrap();
        };
        newer(all[0]);
        let files = shell.files(&[]);
        assert_eq!(
            (models(&files), names(&files)),
            (vec!["split"], vec![USUAL.to_vec()])
        );
        assert_eq!(files.found[0].model.table().entries, entries);

        newer(all[1]);
        newer(all[2]);
        assert_eq!(models(&shell.files(&[])), ["split"]);

        // An engine can have both.
        shell.open_more(6, &all);
        let files = shell.files(&[]);
        let mut models = models(&files);
        models.sort_unstable();
        assert_eq!(models, ["newer", "split"]);
    }

    /// Nobody knows which file lay there when the engine has loaded the model.
    #[test]
    fn the_name_of_a_part_that_was_replaced_leads_to_no_other_one() {
        let dir = Directory::new("part-gone");
        let (parts, _) = dir.split("served", USUAL);
        let mut shell = Shell::new(&["-m", parts[0].to_str().unwrap()]);
        shell.open(&[&parts[0], &parts[1]]);
        assert_eq!(names(&shell.files(&[])), [USUAL]);
        fs::copy(&parts[0], dir.0.join("new")).unwrap();
        fs::rename(dir.0.join("new"), &parts[0]).unwrap();
        let files = shell.files(&[]);
        let why = format!(
            "part 3 of 3 cannot be used: {}: other parts were replaced after the engine had loaded \
             them, and this one can be newer as well. Name each part with --model",
            parts[2].display()
        );
        let said = files.why_not().unwrap();
        assert!(files.found.is_empty() && said.ends_with(&why), "{said}");
        // The user can know it.
        assert_eq!(names(&shell.files(&[&parts[2]])), [USUAL]);
    }
}
