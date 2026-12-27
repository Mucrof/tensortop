//! Finds the engine's model files: first those that it has mapped or open, then those named on its
//! command line. Paths are resolved the way the engine sees them, because it may run in a
//! container.
//!
//! The parts of a split model are recognized by their metadata, so they can have any name. Standard
//! names are only needed to find parts that the engine has neither mapped nor open.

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

/// A model and its files on disk.
pub struct OnDisk {
    /// Path as the engine sees it. For a split model, this is the path of the first part.
    pub path: PathBuf,
    pub model: Model,
    parts: Vec<Part>,
    /// The first file, which contains the vocabulary. `None` if too many files were already kept
    /// open.
    first: Option<File>,
    /// How many bytes the kernel reads at once if a page is missing (the disk's read-ahead
    /// setting). `None` until the kernel was asked.
    pub read_ahead_bytes: Option<u64>,
    /// When we started to record page events for this model, on the clock of the events. `None` if
    /// we don't.
    pub followed_ns: Option<u64>,
    /// The vocabulary. `None` if it wasn't requested or can't be read.
    pub words: Option<Words>,
}

/// One file of a model.
struct Part {
    /// The file's ID in `/proc/PID/maps`, and its ID according to `stat`. They can differ.
    id: FileId,
    stat: FileId,
    /// Our own mapping of the file, which we need to query its resident pages.
    mapped: Mapped,
    size_bytes: u64,
    /// The file is on a RAM-based file system, so it's never read from disk.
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

/// A file whose header was read, but which isn't assigned to a model yet.
struct Loose {
    /// Path as the engine sees it, or as given by the user.
    path: PathBuf,
    /// The path was given by the user, so it's valid for us but not necessarily for the engine.
    path_is_ours: bool,
    /// The file was named by the user.
    named: bool,
    /// The file was deleted or replaced after the engine opened it. Its path and the names of the
    /// other parts may lead to newer files, or to nothing.
    deleted: bool,
    header: tt_model::Part,
    part: Part,
    /// The open file, if this is the first part of its model.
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

    /// Returns the key of this file for a grouping criterion. Files with the same key are assumed
    /// to be parts of the same model. `None` if the criterion doesn't apply to this file.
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
        // llama.cpp finds the other parts by name, and only reads the number of tensors from the
        // first one. So it isn't compared if the files have standard names.
        // ENGINE(llama.cpp b13710): src/llama-model-loader.cpp llama_model_loader
        let tensors = match sign {
            Sign::Version | Sign::Names => None,
            _ => self.header.total_tensors(),
        };
        Some((self.header.count(), tensors, place))
    }

    /// Describes a part of this model in messages, where parts are counted from 1.
    fn nth(&self, no: u64) -> String {
        format!("part {} of {}", no.saturating_add(1), self.header.count())
    }
}

/// Criteria for grouping parts into models, from the most to the least reliable. The number of
/// parts always has to match. Two models that are split in the same way can look alike, so a weaker
/// criterion is only applied to files that the stronger ones didn't group.
#[derive(Clone, Copy)]
enum Sign {
    /// Standard names in the same directory, and either all of the files were replaced after the
    /// engine opened them, or none. An engine can have an old and a new model with the same names.
    Version,
    /// Standard names in the same directory.
    Names,
    /// Named by the user.
    Named,
    Directory,
    /// Only the metadata, because llama.cpp also accepts parts from different directories.
    Numbers,
}

/// The key for grouping: number of parts, number of tensors of the whole model, and a path.
type Family = (u64, Option<u64>, PathBuf);

impl OnDisk {
    /// Builds a model from all of its files.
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

    /// Reads the vocabulary. This uses the file that is already open, because its path may lead to
    /// another file by now.
    fn read_words(&mut self) -> Result<(), String> {
        let words = match &self.first {
            Some(file) => Words::of_file(file).map_err(|why| why.to_string()),
            None => Err("too many files are open".to_owned()),
        };
        let words = words.map_err(|why| format!("{}: {why}", self.path.display()))?;
        self.words = Some(words);
        Ok(())
    }

    /// Adds the tensors of an extra file to the model. Returns the file if they conflict.
    fn add(&mut self, further: OnDisk) -> Result<(), Box<OnDisk>> {
        let mut table = self.model.table().clone();
        let more = further.model.table();
        // A file that only contains the per-layer embedding table replaces the model's own table.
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

    /// Returns the index of the model's file that is mapped here.
    pub fn file_at(&self, mapping: &Mapping) -> Option<usize> {
        let id = mapping.file.as_ref()?;
        self.parts.iter().position(|part| part.id == *id)
    }

    /// Minimum amount of anonymous memory that a copy of this model takes: three quarters of the
    /// size of its tensors, because llama.cpp doesn't load all tensors of some models.
    /// ENGINE(llama.cpp b13710): src/llama-model-loader.h TENSOR_SKIP
    pub fn least_copied_bytes(&self) -> u64 {
        let tensors = self.model.tensors();
        let bytes = tensors.fold(0_u64, |sum, (_, of)| {
            sum.saturating_add(of.range.len_bytes())
        });
        bytes / 4 * 3
    }

    /// Whether the engine has mapped one of the model's files.
    pub fn is_mapped(&self, maps: &Mappings) -> bool {
        maps.iter().any(|mapping| self.file_at(mapping).is_some())
    }

    /// Whether one of the model's files is in this set of `stat` IDs.
    pub fn is_among(&self, files: &HashSet<FileId>) -> bool {
        self.parts.iter().any(|part| files.contains(&part.stat))
    }

    /// Returns our own mappings of the files, which exist as long as `self` does.
    pub fn mapped(&self, page_bytes: u64) -> impl Iterator<Item = MappedFile> {
        self.parts.iter().map(move |part| MappedFile {
            address: part.mapped.address().0,
            pages: part.size_bytes.div_ceil(page_bytes),
        })
    }

    /// Whether all files are on a RAM-based file system.
    pub fn lies_in_memory(&self) -> bool {
        self.parts.iter().all(|part| part.in_memory)
    }
}

/// Maximum number of paths to check from a command line. An engine has far fewer, but any process
/// can look like one.
const MOST_PATHS: usize = 1000;

/// Maximum amount of header data to read per scan. Each header counts as at least
/// `LEAST_HEADER_BYTES`, and each file that is opened as `FILE_BYTES`. The largest vocabulary among
/// llama.cpp's examples takes 16 MB, which leaves room for a model with 400 parts. The limit is
/// needed because any user can run a process that looks like an engine and has thousands of files
/// or endless headers.
const MOST_HEADER_BYTES: u64 = 128 << 20;
const LEAST_HEADER_BYTES: u64 = 256 << 10;
const FILE_BYTES: u64 = 16 << 10;
const TOO_MANY: &str = "the engine has too many open files";

/// Maximum number of files to keep open per engine. An engine only has a few models, and the number
/// of open files per process is limited.
const MOST_KEPT: usize = 32;

/// Per-layer embedding table. It's the largest part of some models for small devices.
const PER_LAYER: &str = "per_layer_token_embd.weight";

/// The kernel appends this to the path of a file that was deleted or replaced.
/// KERNEL(7.0, 7.4): fs/d_path.c d_path
const DELETED: &[u8] = b" (deleted)";

/// Splits a path from the kernel into the file's original path and whether it was deleted.
fn own_path(path: &Path) -> (PathBuf, bool) {
    let bytes = path.as_os_str().as_bytes();
    let own = bytes.strip_suffix(DELETED);
    let path = OsStr::from_bytes(own.unwrap_or(bytes));
    (path.into(), own.is_some())
}

/// Converts a path to its form in `/proc/PID/maps`, where the kernel escapes line breaks.
/// KERNEL(7.0, 7.4): fs/proc/task_mmu.c show_map_vma
fn as_listed(path: &Path) -> String {
    path.to_string_lossy().replace('\n', "\\012")
}

/// Returns the path of an open file as reported by the kernel, so that it can be compared with the
/// paths of the engine's files.
fn path_of(file: &File) -> io::Result<PathBuf> {
    Ok(own_path(&fs::read_link(link_to(file))?).0)
}

/// Returns the link in `/proc/PID` that leads to a mapped file, even if the file was deleted. Only
/// root can follow it.
fn link_at(mapping: &Mapping) -> String {
    format!("map_files/{:x}-{:x}", mapping.start.0, mapping.end.0)
}

/// Returns the file's ID according to `stat`. In `maps`, the same file can have another device.
fn by_stat(about: &Metadata) -> FileId {
    let device = about.dev();
    FileId {
        device: format!("{:02x}:{:02x}", libc::major(device), libc::minor(device)),
        inode: about.ino(),
    }
}

/// Returns the file's ID as it appears in `maps`. `stat` can report another device for the same
/// file, so this maps the file and looks it up in our own `maps`.
fn id_of(file: &File) -> io::Result<FileId> {
    id_at(&Mapped::new(file, 1)?)
}

fn id_at(mapped: &Mapped) -> io::Result<FileId> {
    // The list can be long, but the kernel places new mappings below older ones, so ours is near
    // the start. KERNEL(7.0, 7.4): mm/vma.c unmapped_area_topdown
    for line in BufReader::new(File::open("/proc/self/maps")?).split(b'\n') {
        let line = Mappings::parse(&String::from_utf8_lossy(&line?));
        if let Some(mapping) = line.at(mapped.address()) {
            return (mapping.file.clone()).ok_or_else(|| io::ErrorKind::NotFound.into());
        }
    }
    Err(io::ErrorKind::NotFound.into())
}

/// Describes why a file couldn't be opened. The text follows the file's name in messages.
fn reason(why: &io::Error) -> String {
    match why.kind() {
        io::ErrorKind::NotFound => "no such file".to_owned(),
        io::ErrorKind::PermissionDenied => "permission denied".to_owned(),
        _ => why.to_string(),
    }
}

/// Returns the regular files that a process has open: their `stat` IDs, and the links that lead to
/// them. Sockets and other descriptors are skipped.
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

/// The model files of an engine.
pub struct Files {
    process: Process,
    /// Files that were already checked, whether they are models or not. The ID is needed because a
    /// new file can appear under a known path.
    seen: HashSet<(PathBuf, FileId)>,
    /// Paths of all files that the engine has mapped or open. If one of them was replaced, the file
    /// that is there now isn't the one that the engine uses.
    held: HashSet<String>,
    /// `stat` IDs of the files that the engine had open at the last scan.
    pub open: HashSet<FileId>,
    /// Parts of split models whose other parts haven't been found yet.
    loose: Vec<Loose>,
    /// Why some files that look like models can't be used. The flag is true if the file was named
    /// by the user.
    broken: Vec<(bool, String)>,
    /// Number of files that are kept open.
    kept: usize,
    /// How much header data may still be read during this scan.
    left_bytes: Cell<u64>,
    /// Whether the vocabularies were requested.
    pub reads_words: bool,
    pub found: Vec<OnDisk>,
}

impl Files {
    /// `named` are files named by the user. Their models come first.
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
                true => Err("it is a LoRA adapter, not a model".to_owned()),
                false => Ok(loose),
            };
            let loose = loose.and_then(is_model);
            let loose = loose.map_err(|why| format!("{}: {why}", path.display()))?;
            // The user may name the same file twice, even under different names.
            if !files.has(&loose.part.id) {
                files.add(loose);
            }
        }
        files.join();
        Ok(files)
    }

    /// Reads the vocabularies of all models, and from now on of every new one. Fails if there are
    /// models but none of them has a vocabulary. One is enough, because a multimodal projector has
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

    /// Scans for new files. New models are added at the end of `found`.
    pub fn look(&mut self, maps: &Mappings) {
        self.look_within(MOST_HEADER_BYTES, maps);
    }

    /// Whether the engine has opened or closed a file since the last scan.
    pub fn have_changed(&self) -> bool {
        let now: HashSet<FileId> = open_files(self.process).map(|(id, _)| id).collect();
        now != self.open
    }

    /// Like [`Files::look`], but with another limit. Files that are skipped are checked next time.
    fn look_within(&mut self, most_bytes: u64, maps: &Mappings) {
        // At the first scan, the models named by the user are new as well.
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
            // One argument can contain several paths.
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

    /// Adds the files from `--shard` and `--ple` to the main model. Nothing in their metadata says
    /// that they belong to it. The first `known` models are from earlier scans and stay as they
    /// are.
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
                // If the engine downloads its model, the command line doesn't contain a path.
                [only] if main.is_none() => Some(only),
                several => several.iter_mut().find(is_main),
            };
            let left = match model {
                Some(model) => model.add(one).err().map(|one| *one),
                // The main model wasn't found, and an extra file isn't a model by itself.
                None if main.is_some() => None,
                None => Some(one),
            };
            new.extend(left);
        }
        self.found.extend(new);
    }

    /// Opens the file that is at this path from the engine's point of view.
    fn open_by_path(&self, path: &Path) -> io::Result<File> {
        let root = self.process.file("root");
        if let Ok(path) = path.strip_prefix("/") {
            return open_in_root(&root, path);
        }
        // The path is relative to the engine's working directory, but absolute symlinks start at
        // its root. openat2 only takes one directory, so prepend the working directory to the path.
        let directory = fs::read_link(self.process.file("cwd"))?;
        let inside = directory.strip_prefix(fs::read_link(&root)?);
        let inside = inside.map_err(|_| io::ErrorKind::NotFound)?;
        open_in_root(&root, &inside.join(path))
    }

    /// Adds a file that the engine has mapped or open, if it's a model. `path` is what the kernel
    /// reports, and `link` leads to the file even if the path doesn't.
    fn consider(&mut self, path: &Path, id: &FileId, link: &Path) {
        let (path, deleted) = own_path(path);
        self.held.insert(as_listed(&path));
        if self.left_bytes.get() == 0 || !self.seen.insert((path.clone(), id.clone())) {
            return;
        }
        self.count(FILE_BYTES);
        // Without root we can't follow the link of a mapping, so open the path instead. It may lead
        // to another file by now, so compare the IDs.
        let by_path = || {
            let file = self.open_by_path(&path).ok();
            let file = file.filter(begins_like_a_model)?;
            (id_of(&file).ok()? == *id).then_some(file)
        };
        if let Some(file) = open_file(link).ok().or_else(by_path) {
            self.take(&path, deleted, file);
        }
    }

    /// Adds a file named on the command line, if it's a model. An engine that has copied its model
    /// has the file neither mapped nor open.
    fn consider_argument(&mut self, path: &Path) {
        let file = self.open_there(path);
        if let Ok(file) = file
            && let Ok(about) = file.metadata()
            && self.seen.insert((path.to_owned(), by_stat(&about)))
        {
            self.take(path, false, file);
        }
    }

    /// Opens the file that is at this path of the engine now. Fails if the engine uses an older
    /// file from the same path.
    fn open_there(&self, path: &Path) -> Result<File, String> {
        let file = self.open_by_path(path).map_err(|why| reason(&why))?;
        let is_held = path_of(&file).is_ok_and(|path| self.held.contains(&as_listed(&path)));
        if is_held && !id_of(&file).is_ok_and(|id| self.knows(&id)) {
            return Err("the file was replaced after the engine loaded it".to_owned());
        }
        Ok(file)
    }

    /// Reads the header of a file, unless the limit for this scan has been reached.
    fn read(&self, path: &Path, file: File, named: bool) -> Result<Loose, String> {
        if self.left_bytes.get() == 0 && !named {
            return Err(TOO_MANY.to_owned());
        }
        let one = Loose::read(path, &file, named);
        // The position shows how much was read, even if the header is broken.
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

    /// Returns the index in `found` of the model whose file is mapped here. If a file is mapped and
    /// this returns `None`, no model was found for it, and we can't report its resident pages or
    /// disk reads.
    pub fn model_at(&self, mapping: &Mapping) -> Option<usize> {
        let mut found = self.found.iter();
        found.position(|on_disk| on_disk.file_at(mapping).is_some())
    }

    /// Returns the name of the file that is mapped here. `None` if it isn't on a disk: the kernel
    /// also lists GPU memory and shared memory as files.
    pub fn name_at(&self, mapping: &Mapping) -> Option<String> {
        match open_file(&self.process.file(&link_at(mapping))) {
            Ok(file) if system::lies_in_memory(&file) => return None,
            // Some file systems, such as FUSE, only let the user who mounted them access the files,
            // and not even root.
            Err(why) if why.kind() != io::ErrorKind::PermissionDenied => return None,
            _ => {}
        }
        let (path, _) = own_path(Path::new(&mapping.path));
        Some(path.file_name()?.to_string_lossy().into_owned())
    }

    /// Whether this file belongs to one of the models in `found`.
    fn has(&self, id: &FileId) -> bool {
        let mut parts = self.found.iter().flat_map(|on_disk| &on_disk.parts);
        parts.any(|part| part.id == *id)
    }

    /// Whether this file is part of a model, even if the model is still incomplete.
    fn knows(&self, id: &FileId) -> bool {
        self.has(id) || self.loose.iter().any(|one| one.part.id == *id)
    }

    /// Adds a file. If it's a complete model, the model is added to `found`. A part of a split
    /// model has to wait for the other parts.
    fn add(&mut self, mut one: Loose) {
        one.file = one.file.filter(|_| self.kept < MOST_KEPT);
        self.kept += usize::from(one.file.is_some());
        if one.header.count() == 1 {
            return self.make(vec![one]);
        }
        let mut loose = self.loose.iter_mut();
        match loose.find(|known| known.part.id == one.part.id) {
            // The same file under two names. Keep the standard one, which leads to the other parts.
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
                    // If this fails, the text of its passes is reported as unknown.
                    let _ = on_disk.read_words();
                }
                self.found.push(on_disk);
            }
            Err(why) => self.broken.push((named, why)),
        }
    }

    /// Builds the models whose parts are all known, or can be found next to the known ones.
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
            // If a part number occurs twice, there are files of two models, and we can't tell which
            // ones belong together.
            if (0..count).eq(numbers) {
                self.make(parts);
            } else {
                self.loose.extend(parts);
            }
        }
    }

    /// Looks for missing parts that the engine has neither mapped nor open. They can only be found
    /// by their standard names.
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
            // If one part can't be found, the others are of no use.
            let others: Result<Vec<Loose>, String> =
                missing.map(|no| self.beside(parts[0], no)).collect();
            found.extend(others.into_iter().flatten());
        }
        for one in found {
            self.add(one);
        }
    }

    /// Reads another part of the same model from the same directory. The error says why it can't be
    /// used.
    fn beside(&self, one: &Loose, no: u64) -> Result<Loose, String> {
        let Some(name) = one.header.name_of(no) else {
            return Err(format!("{} was not found", one.nth(no)));
        };
        let path = one.path.with_file_name(name);
        let was_replaced =
            |other: &Loose| other.deleted && other.family(Sign::Names) == one.family(Sign::Names);
        let file = if self.loose.iter().any(was_replaced) {
            Err(
                "other parts were replaced after the engine loaded them, so this one may be newer too"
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
            Ok(_) => "it is a different part or belongs to another model".to_owned(),
            Err(why) => why,
        };
        let path = path.display();
        Err(format!("{} can't be used: {path}: {why}", one.nth(no)))
    }

    /// Returns why a model named by the user can't be used, or, if there is no usable model at all,
    /// why the engine's own ones can't. `None` if there is no problem.
    pub fn why_not(&self) -> Option<String> {
        let counts = |named: bool| named || self.found.is_empty();
        if let Some((_, why)) = self.broken.iter().find(|(named, _)| counts(*named)) {
            return Some(why.clone());
        }
        let one = self.loose.iter().find(|one| counts(one.named))?;
        // With standard names, the message can say which file is missing.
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
                    "{} and {} are both {}. Pass every part of the model with --model",
                    first.path.display(),
                    second.path.display(),
                    one.nth(no)
                )),
                (None, _) => {
                    let why = self.beside(one, no).err()?;
                    let (path, own) = (one.path.display(), one.nth(one.header.no()));
                    Some(format!(
                        "{path} is {own}, but {why}. Pass every part with --model"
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

    /// A shell that stands in for an engine. It can be told to open files.
    pub struct Shell {
        program: Child,
        answers: BufReader<ChildStdout>,
    }

    impl Shell {
        /// Starts a shell with these arguments.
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
            // Wait until it runs. Before that, `/proc/PID/cmdline` doesn't show its arguments.
            shell.run(String::new());
            shell
        }

        /// Opens these files, seven at most, and closes the previous ones.
        pub fn open(&mut self, files: &[&Path]) {
            let close = |no| format!("exec {no}<&-\n");
            self.run((3..10).map(close).collect());
            self.open_more(3, files);
        }

        /// Opens more files, with file descriptors from `first` on.
        fn open_more(&mut self, first: u8, files: &[&Path]) {
            let open = |(no, file): (u8, &&Path)| format!("exec {no}<'{}'\n", file.display());
            self.run((first..).zip(files).map(open).collect());
        }

        /// Runs these lines. Each must end with a newline.
        pub fn run(&mut self, lines: String) {
            let mut input = self.program.stdin.as_ref().unwrap();
            writeln!(input, "{lines}echo done").unwrap();
            let mut answer = String::new();
            self.answers.read_line(&mut answer).unwrap();
            assert_eq!(answer, "done\n");
        }

        /// Kills the shell, so that only its PID is left.
        pub fn end(&mut self) {
            self.program.kill().unwrap();
            self.program.wait().unwrap();
        }

        pub fn process(&self) -> Process {
            Process(i32::try_from(self.program.id()).unwrap())
        }

        /// Returns the files that are found in this process. `named` are files named by the user.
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

    /// An empty directory that is deleted on drop.
    pub struct Directory(pub PathBuf);

    impl Directory {
        pub fn new(name: &str) -> Directory {
            let name = format!("tensortop-files-{}-{name}", std::process::id());
            let path = std::env::temp_dir().join(name);
            fs::create_dir(&path).unwrap();
            Directory(path)
        }

        /// Creates a model in three parts, with these names in a subdirectory. Also returns its
        /// tensors, which are read while the files still have their standard names.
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

    /// Returns the paths of the models that were found, sorted.
    fn paths(files: &Files) -> Vec<&Path> {
        let mut paths: Vec<&Path> = files.found.iter().map(|f| f.path.as_path()).collect();
        paths.sort_unstable();
        paths
    }

    #[test]
    fn file_id_matches_the_one_in_proc_maps() {
        let own = std::env::current_exe().unwrap();
        let maps = Process::own().mappings().unwrap();
        let mapped = maps.iter().find(|m| Path::new(&m.path) == own).unwrap();
        assert_eq!(id_of(&File::open(&own).unwrap()).ok(), mapped.file);
        assert!(!begins_like_a_model(&open_file(&own).unwrap()));
        assert!(open_file(Path::new("/dev/zero")).is_err());
    }

    /// Downloaded models can have hashes as file names.
    #[test]
    fn open_parts_are_joined_regardless_of_their_names() {
        let dir = Directory::new("blobs");
        // The names are not in the order of the parts.
        let (parts, entries) = dir.split("blobs", ["c", "a", "b"]);
        let mut shell = Shell::new(&[]);
        shell.open(&[&parts[1], &parts[2], &parts[0]]);
        let files = shell.files(&[]);
        assert_eq!(paths(&files), [&parts[0]]);
        assert_eq!(files.found[0].model.table().entries, entries);
    }

    #[test]
    fn user_can_name_every_part() {
        let dir = Directory::new("named");
        let (parts, entries) = dir.split("blobs", ["c", "a", "b"]);
        let shell = Shell::new(&[]);
        let files = shell.files(&[&parts[1], &parts[0], &parts[2]]);
        assert_eq!(paths(&files), [&parts[0]]);
        assert_eq!(files.found[0].model.table().entries, entries);
    }

    /// Writes a model file with these tensors. Each has eight elements.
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

    /// `--shard` and `--ple` add tensors from other files to the engine's model.
    #[test]
    fn extra_shards_are_added_to_the_model() {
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
        // The table in the extra file replaces the one in the model.
        let expected = [
            ("output.weight", 0),
            ("blk.0.attn_q.weight", 1),
            ("blk.0.attn_k.weight", 1),
            (PER_LAYER, 2),
        ];
        assert_eq!(places, expected);
    }

    /// llama.cpp can do without a part that only contains the per-layer embedding table, if that
    /// table is given as an extra file. We need all parts, but the extra file must not count as the
    /// model.
    #[test]
    fn extra_shard_is_not_a_model_if_the_main_model_is_incomplete() {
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
            why.starts_with(&format!("{first} is part 1 of 3, but part 2 of 3")),
            "{why}"
        );
    }

    /// Only the first bytes of the broken file are read.
    #[test]
    fn large_broken_file_does_not_hide_other_models() {
        let dir = Directory::new("large");
        let broken = dir.0.join("broken");
        fs::write(&broken, "GGUF of some other kind").unwrap();
        let file = File::options().write(true).open(&broken).unwrap();
        file.set_len(1 << 30).unwrap();
        let good = tt_fixtures::model(&dir.0, "dense").unwrap().files[0].clone();
        let shell = Shell::new(&[&broken, &good].map(|path| path.to_str().unwrap()));
        assert_eq!(names(&shell.files(&[])), [["dense.gguf"]]);
    }

    /// Any user can run a process that looks like an engine and has thousands of such files.
    #[test]
    fn amount_of_header_data_per_scan_is_limited() {
        let dir = Directory::new("endless");
        let paths = ["1", "2", "3", "4"].map(|name| dir.0.join(name));
        for path in &paths {
            // No tensors, and one metadata entry with an empty key and a string of 64 MiB.
            let numbers = [3, 0, 0, 1, 0, 0, 0, 8, 1 << 26, 0_u32].map(u32::to_le_bytes);
            fs::write(path, [&b"GGUF"[..], numbers.as_flattened()].concat()).unwrap();
            let file = File::options().write(true).open(path).unwrap();
            file.set_len((1 << 26) + 64).unwrap();
        }
        let shell = Shell::new(&paths.each_ref().map(|path| path.to_str().unwrap()));
        assert_eq!(names(&shell.files(&[])), [["1"], ["2"]]);
        // The limit doesn't apply to files named by the user.
        assert_eq!(shell.files(&[&paths[3], &paths[2]]).found.len(), 4);
    }

    /// Opening a million files would take minutes, so there is a limit per scan.
    #[test]
    fn number_of_files_per_scan_is_limited() {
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
        // The next scan continues where this one stopped.
        files.look_within(4 * FILE_BYTES, &Mappings::default());
        assert_eq!(names(&files), [["dense.gguf"]]);
    }

    /// File names can contain any bytes and don't have to be valid UTF-8.
    #[test]
    fn model_with_a_non_utf8_file_name_is_found() {
        let dir = Directory::new("bytes");
        let file = tt_fixtures::model(&dir.0, "dense").unwrap().files[0].clone();
        let strange = dir.0.join(OsStr::from_bytes(b"\xff.gguf"));
        fs::copy(&file, &strange).unwrap();
        let shell = Shell::new(&["-m", file.to_str().unwrap()]);
        assert_eq!(paths(&shell.files(&[&strange])), [&file, &strange]);
    }

    /// `maps` escapes a line break in a path, but the command line doesn't. The paths still have to
    /// match, because the engine uses the deleted file and not the new one at its path.
    #[test]
    fn replaced_file_is_recognized_if_its_path_has_a_line_break() {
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
    fn vocabulary_is_read_from_the_file_that_was_found() {
        let dir = Directory::new("words");
        let whole = tt_fixtures::model(&dir.0, "dense").unwrap().files[0].clone();
        let (parts, _) = dir.split("split", ["c", "a", "b"]);
        let mut shell = Shell::new(&[]);
        shell.open(&[&whole, &parts[1], &parts[0], &parts[2]]);
        let mut files = shell.files(&[]);
        assert_eq!(files.found.len(), 2);
        // Delete one model, and replace the first part of the other with a file without a
        // vocabulary.
        fs::remove_file(&whole).unwrap();
        write_model(&dir.0.join("newer"), &["output.weight"]);
        fs::rename(dir.0.join("newer"), &parts[0]).unwrap();
        // Reading them twice must work, too.
        for _ in 0..2 {
            files.read_words().unwrap();
            for on_disk in &mut files.found {
                let words = on_disk.words.take().unwrap();
                assert_eq!(words.get(20), Some(&b"token 20"[..]));
            }
        }
    }

    #[test]
    fn one_model_with_a_vocabulary_is_enough() {
        let dir = Directory::new("some-words");
        let whole = tt_fixtures::model(&dir.0, "dense").unwrap().files[0].clone();
        let without = dir.0.join("without.gguf");
        write_model(&without, &["output.weight"]);
        let has_words = |files: &Files| -> Vec<bool> {
            let of_model = |on_disk: &OnDisk| on_disk.words.is_some();
            files.found.iter().map(of_model).collect()
        };
        let mut shell = Shell::new(&[]);
        // No model has been loaded yet, so this isn't an error.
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

    /// In this case the command line contains the paths of the other parts.
    #[test]
    fn parts_in_different_directories_are_joined() {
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
    fn adapter_is_not_a_model() {
        let dir = Directory::new("adapter");
        let [model, adapter] = ["dense", "adapter"]
            .map(|label| tt_fixtures::model(&dir.0, label).unwrap().files[0].clone());
        let [first, second] = [&model, &adapter].map(|path| path.to_str().unwrap());
        let shell = Shell::new(&["-m", first, "--lora", second]);
        assert_eq!(names(&shell.files(&[])), [["dense.gguf"]]);
        let refused = Files::new(shell.process(), std::slice::from_ref(&adapter)).err();
        assert_eq!(
            refused.unwrap(),
            format!("{second}: it is a LoRA adapter, not a model")
        );
    }

    #[test]
    fn model_named_twice_is_found_once() {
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

    /// Returns the file names of each model that was found, sorted.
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
    fn parts_of_two_similar_models_are_not_mixed() {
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

    /// The three open files look like a complete model, but they are parts of two.
    #[test]
    fn missing_part_is_searched_before_using_one_of_another_model() {
        let dir = Directory::new("before");
        let small = USUAL.map(|name| name.replace("tiny", "small"));
        let small = [&small[0][..], &small[1], &small[2]];
        let (one, _) = dir.split("usual", USUAL);
        let (two, _) = dir.split("usual", small);
        let mut shell = Shell::new(&[]);
        shell.open(&[&one[0], &one[1], &two[2]]);
        assert_eq!(names(&shell.files(&[])), [small, USUAL]);
    }

    /// A download cache can store files under their hashes, with standard names as symlinks to
    /// them.
    #[test]
    fn symlink_with_a_standard_name_leads_to_the_other_parts() {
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

        // The user can also name one of the symlinks, no matter which.
        let mut shell = Shell::new(&[]);
        shell.open(&[&parts[0], &parts[1]]);
        assert_eq!(paths(&shell.files(&[&links[2]])), [&links[0]]);
    }

    /// The user and the engine use different paths for the same file. The engine's is relative to
    /// its own working directory.
    #[test]
    fn paths_are_resolved_relative_to_their_origin() {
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
    fn ambiguous_split_file_is_rejected() {
        let dir = Directory::new("which");
        let (one, _) = dir.split("blobs", ["1", "2", "3"]);
        let (two, _) = dir.split("blobs", ["4", "5", "6"]);
        let mut shell = Shell::new(&[]);
        let open = [&one[0], &one[1], &one[2], &two[0], &two[1], &two[2]];
        shell.open(&open.map(|path| path.as_path()));
        let files = shell.files(&[]);
        assert_eq!(names(&files), [[""; 0]; 0]);
        let why = format!(
            "{} and {} are both part 1 of 3. Pass every part of the model with --model",
            one[0].display(),
            two[0].display()
        );
        assert_eq!(files.why_not(), Some(why));

        // If the user names the parts of one model, the remaining ones belong to the other.
        let files = shell.files(&[&two[2], &two[0], &two[1]]);
        assert_eq!(names(&files), [["1", "2", "3"], ["4", "5", "6"]]);
        assert_eq!(
            files.found[0].path, two[0],
            "models named by the user come first"
        );
        assert_eq!(files.why_not(), None);
    }

    #[test]
    fn part_named_by_the_user_is_joined_with_open_parts() {
        let dir = Directory::new("one-named");
        let (parts, _) = dir.split("blobs", ["1", "2", "3"]);
        let mut shell = Shell::new(&[]);
        let files = shell.files(&[&parts[1]]);
        let part = parts[1].display();
        let why = format!(
            "{part} is part 2 of 3, but part 1 of 3 was not found. Pass every part with --model"
        );
        assert_eq!((files.found.len(), files.why_not()), (0, Some(why)));
        shell.open(&[&parts[0], &parts[2]]);
        let files = shell.files(&[&parts[1]]);
        assert_eq!(names(&files), [["1", "2", "3"]]);
        assert_eq!(files.why_not(), None);
    }

    /// An engine that has copied all tensors of a part has the file neither mapped nor open.
    #[test]
    fn parts_that_are_not_open_are_found_by_their_standard_names() {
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
            "{open} is part 2 of 3, but part 3 of 3 can't be used: {gone}: no such file. Pass every \
             part with --model"
        );
        assert_eq!((files.found.len(), files.why_not()), (0, Some(why)));
    }

    #[test]
    fn model_at_returns_none_for_unknown_files_and_anonymous_memory() {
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

    /// Replaces the file at this path with another model, like an update does.
    fn replace(path: &Path, dir: &Directory, label: &str) {
        let newer = tt_fixtures::model(&dir.0, label).unwrap();
        fs::rename(&newer.files[0], path).unwrap();
    }

    /// Returns the names of the models, in the order in which they were found.
    fn models(files: &Files) -> Vec<&str> {
        files.found.iter().map(|found| found.model.name()).collect()
    }

    /// A server can unload its model when idle, and load the file again later.
    #[test]
    fn new_file_at_a_known_path_is_a_separate_model() {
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
    fn replaced_file_keeps_its_path_and_the_new_one_is_ignored() {
        let dir = Directory::new("replaced");
        let path = dir.0.join("served.gguf");
        // This model has no name in its metadata, so it's named after its file.
        fs::rename(tt_fixtures::routed(&dir.0, 1).unwrap().file, &path).unwrap();
        // The command line contains two paths to the file.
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

        // If the engine has copied its model, only the path is left to find it.
        shell.open(&[]);
        assert_eq!(models(&shell.files(&[])), ["dense"]);
    }

    #[test]
    fn old_and_new_parts_are_not_mixed() {
        let dir = Directory::new("parts-replaced");
        let (parts, entries) = dir.split("served", USUAL);
        let all = [&*parts[0], &*parts[1], &*parts[2]];
        let mut shell = Shell::new(&["-m", parts[0].to_str().unwrap()]);
        shell.open(&all);
        let newer = |part: &Path| {
            let mut bytes = fs::read(part).unwrap();
            // Change the name of the model. It's only in the first part, after its length.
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

        // An engine can have both open.
        shell.open_more(6, &all);
        let files = shell.files(&[]);
        let mut models = models(&files);
        models.sort_unstable();
        assert_eq!(models, ["newer", "split"]);
    }

    /// We can't tell whether the file that is there now is the one that the engine loaded.
    #[test]
    fn replaced_part_does_not_lead_to_the_other_parts() {
        let dir = Directory::new("part-gone");
        let (parts, _) = dir.split("served", USUAL);
        let mut shell = Shell::new(&["-m", parts[0].to_str().unwrap()]);
        shell.open(&[&parts[0], &parts[1]]);
        assert_eq!(names(&shell.files(&[])), [USUAL]);
        fs::copy(&parts[0], dir.0.join("new")).unwrap();
        fs::rename(dir.0.join("new"), &parts[0]).unwrap();
        let files = shell.files(&[]);
        let why = format!(
            "part 3 of 3 can't be used: {}: other parts were replaced after the engine loaded them, \
             so this one may be newer too. Pass every part with --model",
            parts[2].display()
        );
        let said = files.why_not().unwrap();
        assert!(files.found.is_empty() && said.ends_with(&why), "{said}");
        // The user may know, so naming the part is accepted.
        assert_eq!(names(&shell.files(&[&parts[2]])), [USUAL]);
    }
}
