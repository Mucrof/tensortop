//! Finds the engine's model files: first those that it has mapped or open, then those named on its
//! command line. Paths are resolved the way the engine sees them, because it may run in a
//! container. A model can also be inside a llamafile, which is the program itself in most cases.
//!
//! The parts of a split model are recognized by their metadata, so they can have any name. Standard
//! names are only needed to find parts that the engine has neither mapped nor open.

use std::{
    cell::Cell,
    collections::{BTreeMap, HashMap, HashSet},
    ffi::OsStr,
    fs::{self, File, Metadata},
    io::{self, BufRead, BufReader, Seek},
    iter, mem,
    ops::Range,
    os::unix::{
        ffi::OsStrExt,
        fs::{FileExt, MetadataExt},
    },
    path::{Path, PathBuf},
};

use tt_model::{FileIndex, GgufData, Model, TableEntry, TensorId, Vocabulary, zip};
use tt_probe::MappedFile;

use crate::{
    memory::{FileId, Mapping, Mappings, Process},
    model_search::LoadedModel,
    system::{self, FileMapping, fd_path, open_file, open_in_root},
};

/// A model and its files on disk.
pub struct ModelOnDisk {
    /// Path as the engine sees it. For a split model, this is the path of the first part.
    pub path: PathBuf,
    pub model: Model,
    parts: Vec<FilePart>,
    /// The files can no longer be loaded, because one of them was overwritten or deleted. If the
    /// engine has a copy of the model, it can still use that.
    is_outdated: bool,
    /// The numbers of its files in [`tt_probe::PageProbes`]. Empty if their page events aren't
    /// traced.
    pub traced_files: Range<usize>,
    /// How many bytes the kernel reads at once if a page is missing (the disk's read-ahead
    /// setting). `None` until the kernel was asked.
    pub read_ahead_bytes: Option<u64>,
    /// Whether some of the files are on ZFS. If ZFS has a page in its own cache, it copies it into
    /// the page cache without reading from disk, and the events don't show the difference. False
    /// until the kernel was asked.
    pub is_on_zfs: bool,
    /// When we started to record page events for this model, on the clock of the events. `None` if
    /// we don't.
    pub traced_since_ns: Option<u64>,
    /// The vocabulary. `None` if it wasn't requested or can't be read.
    pub vocabulary: Option<Vocabulary>,
}

/// Identifies the content of a file. It changes with every write.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FileVersion {
    size_bytes: u64,
    /// Seconds and nanoseconds. Unlike the modification time, programs can't set this one.
    changed: (i64, i64),
}

impl FileVersion {
    pub fn new(metadata: &Metadata) -> FileVersion {
        FileVersion {
            size_bytes: metadata.len(),
            changed: (metadata.ctime(), metadata.ctime_nsec()),
        }
    }
}

/// One file of a model.
struct FilePart {
    /// The file's ID in `/proc/PID/maps`, and its ID according to `stat_id`. They can differ.
    id: FileId,
    stat_id: FileId,
    /// Device number according to `stat`.
    device: u64,
    /// The version whose header was read.
    version: FileVersion,
    /// `None` if too many files were already kept open. We don't notice then if this one changes.
    file: Option<File>,
    /// Our own mapping of the file, which we need to query its resident pages. `None` after
    /// [`ModelOnDisk::release`].
    mapping: Option<FileMapping>,
    size_bytes: u64,
    /// Where the model is in the file.
    data: GgufData,
    /// The file is on a RAM-based file system, so it's never read from disk.
    is_in_memory: bool,
}

/// A mapping can begin this far ahead of the data that the program has asked for. llamafile rounds
/// the offset down to the allocation granularity of Windows.
/// ENGINE(llamafile 0.10.7): llamafile/llamafile.c llamafile_open_zip
const MAPPING_ALIGNMENT: u64 = 64 << 10;

impl FilePart {
    fn new(file: File, version: FileVersion, data: &GgufData) -> io::Result<FilePart> {
        let size_bytes = version.size_bytes;
        let bytes = usize::try_from(size_bytes).map_err(|_| io::ErrorKind::OutOfMemory)?;
        let mapped = FileMapping::new(&file, bytes)?;
        let metadata = file.metadata()?;
        Ok(FilePart {
            id: mapping_id(&mapped)?,
            stat_id: stat_id(&metadata),
            device: metadata.dev(),
            version,
            mapping: Some(mapped),
            size_bytes,
            data: data.clone(),
            is_in_memory: system::is_in_memory(&file),
            file: Some(file),
        })
    }

    /// Whether the engine has mapped the model here. As long as a llamafile runs, it has also mapped
    /// the whole archive inside it. That mapping begins at the first file of the archive, and says
    /// nothing about which models are loaded.
    fn is_mapped_at(&self, mapping: &Mapping) -> bool {
        let (start, model) = (mapping.offset_bytes, &self.data.bytes);
        mapping.file.as_ref() == Some(&self.id)
            && start < model.end
            && start.saturating_add(MAPPING_ALIGNMENT) > model.start
    }

    /// Returns the current version of the file, and whether it was deleted.
    fn state(&self) -> Option<(FileVersion, bool)> {
        let metadata = self.file.as_ref()?.metadata().ok()?;
        Some((FileVersion::new(&metadata), metadata.nlink() == 0))
    }
}

/// A file whose header was read, but which isn't assigned to a model yet.
struct UnassignedFile {
    /// Path as the engine sees it, or as given by the user.
    path: PathBuf,
    /// The path was given by the user, so it's valid for us but not necessarily for the engine.
    is_our_path: bool,
    /// The file was named by the user.
    by_user: bool,
    /// The file was deleted or replaced after the engine opened it. Its path and the names of the
    /// other parts may lead to newer files, or to nothing.
    deleted: bool,
    header: tt_model::Part,
    part: FilePart,
}

impl UnassignedFile {
    fn new(path: &Path, header: tt_model::Part, part: FilePart, by_user: bool) -> UnassignedFile {
        UnassignedFile {
            path: path.to_owned(),
            is_our_path: by_user,
            by_user,
            deleted: false,
            header,
            part,
        }
    }

    /// Returns the key of this file for a grouping criterion. Files with the same key are assumed
    /// to be parts of the same model. `None` if the criterion doesn't apply to this file.
    fn group_key(&self, group_by: GroupBy) -> Option<GroupKey> {
        let dir = match group_by {
            GroupBy::Version | GroupBy::Names => {
                let mut name = self.header.name_of(0)?;
                if self.deleted && matches!(group_by, GroupBy::Version) {
                    name.push(OsStr::from_bytes(DELETED_SUFFIX));
                }
                self.path.with_file_name(name)
            }
            GroupBy::Named if !self.by_user => return None,
            GroupBy::Directory => self.path.parent()?.to_owned(),
            GroupBy::Named | GroupBy::Numbers => PathBuf::new(),
        };
        // llama.cpp finds the other parts by name, and only reads the number of tensors from the
        // first one. So it isn't compared if the files have standard names.
        // ENGINE(llama.cpp b13710): src/llama-model-loader.cpp llama_model_loader
        let tensors = match group_by {
            GroupBy::Version | GroupBy::Names => None,
            _ => self.header.total_tensors(),
        };
        Some((self.header.count(), tensors, dir))
    }

    /// Describes a part of this model in messages, where parts are counted from 1.
    fn part_name(&self, number: u64) -> String {
        format!(
            "part {} of {}",
            number.saturating_add(1),
            self.header.count()
        )
    }
}

/// Criteria for grouping parts into models, from the most to the least reliable. The number of
/// parts always has to match. Two models that are split in the same way can look alike, so a weaker
/// criterion is only applied to files that the stronger ones didn't group.
#[derive(Clone, Copy)]
enum GroupBy {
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
type GroupKey = (u64, Option<u64>, PathBuf);

impl ModelOnDisk {
    /// Builds a model from all of its files.
    fn new(mut files: Vec<UnassignedFile>) -> Result<ModelOnDisk, String> {
        files.sort_by_key(|file| file.header.index());
        let path = files.first().map(|first| first.path.clone());
        let path = path.unwrap_or_default();
        let files = files.into_iter().map(|file| (file.header, file.part));
        let (headers, parts) = files.unzip();
        let model = tt_model::join_parts(headers)
            .map_err(|error| format!("{}: {error}", path.display()))?;
        Ok(ModelOnDisk {
            path,
            model,
            parts,
            is_outdated: false,
            traced_files: 0..0,
            read_ahead_bytes: None,
            is_on_zfs: false,
            traced_since_ns: None,
            vocabulary: None,
        })
    }

    /// Reads the vocabulary. This uses the file that is already open, because its path may lead to
    /// another file by now.
    fn read_vocabulary(&mut self) -> Result<(), String> {
        // The first file contains the vocabulary.
        let first = self.parts.first();
        let parsed = match first.and_then(|part| Some((part.file.as_ref()?, &part.data))) {
            Some((file, data)) => {
                Vocabulary::from_data(data, file).map_err(|error| error.to_string())
            }
            None => Err("too many files are open".to_owned()),
        };
        let vocabulary = parsed.map_err(|reason| format!("{}: {reason}", self.path.display()))?;
        self.vocabulary = Some(vocabulary);
        Ok(())
    }

    /// Reads a part of a tensor from the file. The offset is relative to the start of the tensor.
    pub fn read_tensor(
        &self,
        tensor: TensorId,
        offset_bytes: u64,
        buffer: &mut [u8],
    ) -> io::Result<()> {
        let range = self.model.tensor(tensor).map(|tensor| &tensor.range);
        let range = range.ok_or(io::ErrorKind::NotFound)?;
        let part = usize::try_from(range.file.0).ok();
        let part = part.and_then(|index| self.parts.get(index));
        let file = part.and_then(|part| part.file.as_ref());
        let file = file.ok_or(io::ErrorKind::NotFound)?;
        file.read_exact_at(buffer, range.start.saturating_add(offset_bytes))
    }

    /// Adds the tensors of an extra file to the model. Returns the file if they conflict.
    fn add_extra_file(&mut self, extra: ModelOnDisk) -> Result<(), Box<ModelOnDisk>> {
        let mut table = self.model.table().clone();
        let more = extra.model.table();
        // A file that only contains the per-layer embedding table replaces the model's own table.
        // ENGINE(llama.cpp b13710): src/llama-model-loader.cpp llama_model_loader
        if let [only] = more.entries.as_slice()
            && only.name == PER_LAYER
        {
            table.entries.retain(|entry| entry.name != PER_LAYER);
        }
        let first = u32::try_from(table.files.len()).unwrap_or(u32::MAX);
        let entries = more.entries.iter().cloned().map(|entry| TableEntry {
            file: FileIndex(first.saturating_add(entry.file.0)),
            ..entry
        });
        table.entries.extend(entries);
        table.files.extend(more.files.iter().cloned());
        let Ok(model) = Model::new(table) else {
            return Err(Box::new(extra));
        };
        self.model = model;
        self.parts.extend(extra.parts);
        Ok(())
    }

    /// Returns the files of the model. There are none if they are outdated, because the engine
    /// then has another model in a file with the same ID.
    fn current_parts(&self) -> &[FilePart] {
        match self.is_outdated {
            true => &[],
            false => &self.parts,
        }
    }

    /// Returns the index of the model's file that is mapped here.
    pub fn file_at(&self, mapping: &Mapping) -> Option<usize> {
        let mut parts = self.current_parts().iter();
        parts.position(|part| part.is_mapped_at(mapping))
    }

    /// Whether both models are in the same llamafile.
    pub fn shares_file_with(&self, other: &ModelOnDisk) -> bool {
        let mut parts = self.parts.iter();
        parts.any(|part| other.parts.iter().any(|other| other.id == part.id))
    }

    /// Returns the IDs of the files in `maps`. They are `None` if the files are outdated.
    pub fn file_ids(&self) -> impl Iterator<Item = Option<FileId>> {
        let id = |part: &FilePart| (!self.is_outdated).then(|| part.id.clone());
        self.parts.iter().map(id)
    }

    /// Minimum amount of anonymous memory that a copy of this model takes: three quarters of the
    /// size of its tensors, because llama.cpp doesn't load all tensors of some models.
    /// ENGINE(llama.cpp b13710): src/llama-model-loader.h TENSOR_SKIP
    pub fn min_copied_bytes(&self) -> u64 {
        let tensors = self.model.tensors();
        let bytes = tensors.fold(0_u64, |sum, (_, tensor)| {
            sum.saturating_add(tensor.range.len_bytes())
        });
        bytes / 4 * 3
    }

    /// Whether the engine has mapped one of the model's files.
    pub fn is_mapped(&self, maps: &Mappings) -> bool {
        maps.iter().any(|mapping| self.file_at(mapping).is_some())
    }

    /// Whether one of the model's files is in this set of `stat_id` IDs.
    pub fn is_open_in(&self, files: &HashSet<FileId>) -> bool {
        let mut parts = self.current_parts().iter();
        parts.any(|part| files.contains(&part.stat_id))
    }

    /// Returns the IDs of the files according to `stat`. `maps` can show another device.
    pub fn stat_ids(&self) -> impl Iterator<Item = &FileId> {
        self.parts.iter().map(|part| &part.stat_id)
    }

    /// Returns our own mappings of the files, which exist until [`ModelOnDisk::release`].
    pub fn mappings(&self, page_bytes: u64) -> impl Iterator<Item = MappedFile> {
        self.parts.iter().filter_map(move |part| {
            let model = &part.data.bytes;
            Some(MappedFile {
                address: part.mapping.as_ref()?.address().0,
                pages: part.size_bytes.div_ceil(page_bytes),
                traced: (model.start / page_bytes, model.end.div_ceil(page_bytes)),
                device: part.device,
            })
        })
    }

    /// Whether the files are outdated, but still mapped by us.
    pub fn must_be_released(&self) -> bool {
        self.is_outdated && self.parts.iter().any(|part| part.mapping.is_some())
    }

    /// Unmaps and closes the files. Otherwise deleted ones would keep their disk space. Their page
    /// events must not be traced anymore.
    pub fn release(&mut self) {
        for part in &mut self.parts {
            (part.mapping, part.file) = (None, None);
        }
    }

    /// Whether all files are on a RAM-based file system.
    pub fn is_in_memory(&self) -> bool {
        self.parts.iter().all(|part| part.is_in_memory)
    }
}

/// Maximum number of paths to check from a command line. An engine has far fewer, but any process
/// can look like one.
const MAX_PATHS: usize = 1000;

/// Maximum amount of header data to read per scan. Each header counts as at least
/// `MIN_HEADER_BYTES`, and each file that is opened as `FILE_BYTES`. The largest vocabulary among
/// llama.cpp's examples takes 16 MB, which leaves room for a model with 400 parts. The limit is
/// needed because any user can run a process that looks like an engine and has thousands of files
/// or endless headers.
const MAX_HEADER_BYTES: u64 = 128 << 20;
const MIN_HEADER_BYTES: u64 = 256 << 10;
const FILE_BYTES: u64 = 16 << 10;
const TOO_MANY: &str = "the engine has too many open files";

/// Maximum number of files to keep open per engine. The usual limit per process is 1,024, and page
/// cache tracing needs up to 576 of them.
const MAX_OPEN_FILES: usize = 256;

/// Per-layer embedding table. It's the largest part of some models for small devices.
const PER_LAYER: &str = "per_layer_token_embd.weight";

/// The kernel appends this to the path of a file that was deleted or replaced.
/// KERNEL(7.0, 7.4): fs/d_path.c d_path
const DELETED_SUFFIX: &[u8] = b" (deleted)";

/// Splits a path from the kernel into the file's original path and whether it was deleted.
fn original_path(path: &Path) -> (PathBuf, bool) {
    let bytes = path.as_os_str().as_bytes();
    let own = bytes.strip_suffix(DELETED_SUFFIX);
    let path = OsStr::from_bytes(own.unwrap_or(bytes));
    (path.into(), own.is_some())
}

/// Converts a path to its form in `/proc/PID/maps`, where the kernel escapes line breaks.
/// KERNEL(7.0, 7.4): fs/proc/task_mmu.c show_map_vma
fn escape_path(path: &Path) -> String {
    path.to_string_lossy().replace('\n', "\\012")
}

/// Returns the path of an open file as reported by the kernel, so that it can be compared with the
/// paths of the engine's files.
fn open_file_path(file: &File) -> io::Result<PathBuf> {
    Ok(original_path(&fs::read_link(fd_path(file))?).0)
}

/// Returns the link in `/proc/PID` that leads to a mapped file, even if the file was deleted. Only
/// root can follow it.
pub fn mapping_link(mapping: &Mapping) -> String {
    format!("map_files/{:x}-{:x}", mapping.start.0, mapping.end.0)
}

/// Returns the file's ID according to `stat_id`. In `maps`, the same file can have another device.
fn stat_id(metadata: &Metadata) -> FileId {
    let device = metadata.dev();
    FileId {
        device: format!("{:02x}:{:02x}", libc::major(device), libc::minor(device)),
        inode: metadata.ino(),
    }
}

/// Returns the file's ID as it appears in `maps`. `stat_id` can report another device for the same
/// file, so this maps the file and looks it up in our own `maps`.
fn maps_id(file: &File) -> io::Result<FileId> {
    mapping_id(&FileMapping::new(file, 1)?)
}

fn mapping_id(mapped: &FileMapping) -> io::Result<FileId> {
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
fn open_error(error: &io::Error) -> String {
    match error.kind() {
        io::ErrorKind::NotFound => "no such file".to_owned(),
        io::ErrorKind::PermissionDenied => "permission denied".to_owned(),
        _ => error.to_string(),
    }
}

/// Returns the regular files that a process has open: their `stat_id` IDs, and the links that lead
/// to them. Sockets and other descriptors are skipped.
fn open_files(process: Process) -> impl Iterator<Item = (FileId, PathBuf)> {
    let links = fs::read_dir(process.file("fd"));
    let links = links.into_iter().flatten().flatten();
    links.filter_map(|entry| {
        let link = entry.path();
        let metadata = fs::metadata(&link).ok()?;
        metadata.is_file().then(|| (stat_id(&metadata), link))
    })
}

/// Whether this is a model file, or a llamafile, which can contain one.
fn has_model_magic(file: &File) -> bool {
    let mut start = [0; 4];
    let is_gguf = file.read_exact_at(&mut start, 0).is_ok() && start == *b"GGUF";
    is_gguf || zip::is_llamafile(file) == Ok(true)
}

/// Whether this can contain a model, now or later. Some download programs create the file with its
/// final size before they write to it, so it begins with zeros.
fn may_be_model(file: &File) -> bool {
    let mut start = [0; 4];
    // The rest stays zero if the file is shorter.
    file.read_at(&mut start, 0).is_ok() && start == [0; 4] || has_model_magic(file)
}

struct FileError {
    /// `None` if the error isn't about a specific file.
    path: Option<PathBuf>,
    /// The file was named by the user.
    by_user: bool,
    reason: String,
}

/// The model files of an engine.
pub struct Files {
    process: Process,
    /// Files that were already checked, and their version at that time. A file that is still being
    /// downloaded is checked again after it has changed. `None` if the file can't be opened or
    /// isn't a model, which won't change. The ID is needed because a new file can appear under a
    /// known path.
    checked: HashMap<(PathBuf, FileId), Option<FileVersion>>,
    /// Paths of all files that the engine has mapped or open. If one of them was replaced, the file
    /// that is there now isn't the one that the engine uses.
    engine_paths: HashSet<String>,
    /// `stat_id` IDs of the files that the engine had open at the last scan.
    pub open_files: HashSet<FileId>,
    /// Like `open_files`, without those that the engine keeps open while the model is loaded.
    pub loading_files: HashSet<FileId>,
    /// Whether a mapped file counts as loaded even if it is still open. llama.cpp closes a file when
    /// it has loaded the model, but other programs can keep it open as long as they use it.
    pub may_stay_open: bool,
    /// Parts of split models whose other parts haven't been found yet.
    unassigned: Vec<UnassignedFile>,
    /// Why some files that look like models can't be used.
    errors: Vec<FileError>,
    /// How much header data may still be read during this scan.
    header_budget: Cell<u64>,
    /// Whether the vocabularies were requested.
    pub needs_vocabulary: bool,
    /// Paths of models that were found in the engine's memory. They are handled like those on its
    /// command line.
    paths_in_memory: Vec<PathBuf>,
    pub models: Vec<ModelOnDisk>,
}

impl Files {
    /// `named` are files named by the user. Their models come first.
    pub fn new(process: Process, named: &[PathBuf]) -> Result<Files, String> {
        let mut files = Files {
            process,
            checked: HashMap::new(),
            engine_paths: HashSet::new(),
            open_files: HashSet::new(),
            loading_files: HashSet::new(),
            may_stay_open: false,
            unassigned: Vec::new(),
            errors: Vec::new(),
            header_budget: Cell::new(MAX_HEADER_BYTES),
            needs_vocabulary: false,
            paths_in_memory: Vec::new(),
            models: Vec::new(),
        };
        for path in named {
            let file = open_file(path).map_err(|error| open_error(&error));
            let found = file.and_then(|file| files.read_headers(path, &file, true));
            let with_models = |found: Vec<UnassignedFile>| {
                if found.is_empty() {
                    return Err("this llamafile contains no model".to_owned());
                }
                let models = found.into_iter().filter(|file| !file.header.is_adapter());
                let models: Vec<UnassignedFile> = models.collect();
                match models.is_empty() {
                    true => Err("it is a LoRA adapter, not a model".to_owned()),
                    false => Ok(models),
                }
            };
            let models = found.and_then(with_models);
            let models = models.map_err(|reason| format!("{}: {reason}", path.display()))?;
            // The user may name the same file twice, even under different names.
            if !models.iter().any(|file| files.contains(&file.part.id)) {
                models.into_iter().for_each(|file| files.add_part(file));
            }
        }
        files.build_models();
        Ok(files)
    }

    /// Returns the models at these paths, as the engine sees them. Files that are known or that are
    /// not models are ignored. `known` contains IDs as in [`ModelOnDisk::stat_ids`].
    pub fn read_models<'a>(
        process: Process,
        paths: impl Iterator<Item = &'a Path>,
        known: &HashSet<FileId>,
    ) -> Vec<ModelOnDisk> {
        let Ok(mut files) = Files::new(process, &[]) else {
            return Vec::new();
        };
        for path in paths {
            let metadata = files.open_by_path(path).and_then(|file| file.metadata());
            if metadata.is_ok_and(|metadata| !known.contains(&stat_id(&metadata))) {
                files.check_argument(path);
            }
        }
        files.build_models();
        files.models
    }

    /// Reads the vocabularies of all models, and from now on of every new one. Fails if there are
    /// models but none of them has a vocabulary. One is enough, because a multimodal projector has
    /// none.
    pub fn read_vocabularies(&mut self) -> Result<(), String> {
        self.needs_vocabulary = true;
        let mut error = None;
        for on_disk in &mut self.models {
            error = error.or(on_disk.read_vocabulary().err());
        }
        match error {
            Some(reason)
                if self
                    .models
                    .iter()
                    .all(|on_disk| on_disk.vocabulary.is_none()) =>
            {
                Err(reason)
            }
            _ => Ok(()),
        }
    }

    /// Scans for new files. New models are added at the end of `models`.
    pub fn scan(&mut self, maps: &Mappings) {
        self.scan_with_limit(MAX_HEADER_BYTES, maps);
    }

    /// Remembers the paths of models that were found in the engine's memory, unless the models are
    /// known. The next scan adds them.
    pub fn add_found(&mut self, found: &[LoadedModel]) {
        for model in found {
            let path = &model.path;
            if self.position_of(model).is_none() && !self.paths_in_memory.contains(path) {
                self.paths_in_memory.push(path.clone());
            }
        }
    }

    /// Returns the index in `models` of a model that was found in the engine's memory. Its path can
    /// differ, for example because of a symlink.
    pub fn position_of(&self, found: &LoadedModel) -> Option<usize> {
        let is_it = |known: &ModelOnDisk| {
            // A llamafile can contain several models.
            !known.is_outdated
                && known.stat_ids().eq(&found.files)
                && known.model.table().entries == found.table.entries
        };
        self.models.iter().position(is_it)
    }

    /// Whether the engine has opened or closed a file since the last scan.
    pub fn has_changed(&self) -> bool {
        let now: HashSet<FileId> = open_files(self.process).map(|(id, _)| id).collect();
        now != self.open_files
    }

    /// Returns the open files without those of loaded models. llama.cpp's expert cache opens the
    /// files of a loaded model for direct I/O and keeps them open. While a model is being loaded,
    /// its files are never both mapped and open for direct I/O.
    /// ENGINE(llama.cpp b13710): src/llama-moe-cache.cpp moe_cache_reader,
    /// src/llama-model-loader.cpp llama_model_loader
    fn find_loading_files(&self, open: &[(FileId, PathBuf)], maps: &Mappings) -> HashSet<FileId> {
        let mapped = self.models.iter().filter(|model| model.is_mapped(maps));
        let mapped = mapped.flat_map(ModelOnDisk::current_parts);
        let mapped: HashSet<&FileId> = mapped.map(|part| &part.stat_id).collect();
        let is_loaded = |(id, link): &(FileId, PathBuf)| {
            mapped.contains(id) && (self.may_stay_open || self.is_direct(link))
        };
        let loading = open.iter().filter(|file| !is_loaded(file));
        loading.map(|(id, _)| id.clone()).collect()
    }

    /// Whether the engine has opened this descriptor for direct I/O. `link` is its link in
    /// `/proc/PID/fd`.
    /// KERNEL(7.0, 7.4): fs/proc/fd.c seq_show
    fn is_direct(&self, link: &Path) -> bool {
        let number = link.file_name().unwrap_or_default();
        let info = fs::read_to_string(self.process.file("fdinfo").join(number));
        let info = info.unwrap_or_default();
        let flags = info.lines().find_map(|line| line.strip_prefix("flags:"));
        let flags = flags.and_then(|flags| i32::from_str_radix(flags.trim(), 8).ok());
        flags.is_some_and(|flags| flags & libc::O_DIRECT != 0)
    }

    /// Like [`Files::scan`], but with another limit. Files that are skipped are checked next time.
    fn scan_with_limit(&mut self, most_bytes: u64, maps: &Mappings) {
        // At the first scan, the models named by the user are new as well.
        let known = match self.checked.is_empty() {
            true => 0,
            false => self.models.len(),
        };
        self.engine_paths.clear();
        self.header_budget.set(most_bytes);
        let open: Vec<(FileId, PathBuf)> = open_files(self.process).collect();
        self.open_files = open.iter().map(|(id, _)| id.clone()).collect();
        self.find_outdated_files(maps);
        for mapping in maps.iter() {
            if let Some(id) = &mapping.file {
                let link = self.process.file(&mapping_link(mapping));
                self.check_file(Path::new(&mapping.path), id, &link);
            }
        }
        for (id, link) in &open {
            if let Ok(path) = fs::read_link(link) {
                self.check_file(&path, id, link);
            }
        }
        let arguments = self.process.arguments();
        let paths = arguments.iter().flat_map(|argument| {
            let value = argument.split_once('=').map(|(_, value)| value);
            // One argument can contain several paths.
            let parts = argument
                .split(',')
                .filter(|path| path.len() < argument.len());
            iter::once(argument.as_str()).chain(value).chain(parts)
        });
        let paths = paths.filter(|path| !path.is_empty() && !path.starts_with('-'));
        for path in paths.take(MAX_PATHS) {
            self.check_argument(Path::new(path));
        }
        let paths = mem::take(&mut self.paths_in_memory);
        for path in &paths {
            self.check_argument(path);
        }
        self.paths_in_memory = paths;
        self.build_models();
        if self.models.len() > known {
            self.add_extra_files(&arguments, known);
        }
        self.loading_files = self.find_loading_files(&open, maps);
        let is_reported = |error: &FileError| error.reason == TOO_MANY;
        if self.header_budget.get() == 0 && !self.errors.iter().any(is_reported) {
            self.errors.push(FileError {
                path: None,
                by_user: false,
                reason: TOO_MANY.to_owned(),
            });
        }
    }

    fn charge(&self, read_bytes: u64) {
        let remaining_bytes = self.header_budget.get().saturating_sub(read_bytes);
        self.header_budget.set(remaining_bytes);
    }

    /// Finds the known files that were overwritten, or that were deleted while the engine doesn't
    /// use them. The next file at the same path is a new model, even if it has the same inode.
    fn find_outdated_files(&mut self, maps: &Mappings) {
        for index in 0..self.models.len() {
            let model = &self.models[index];
            let is_used = model.is_mapped(maps) || model.is_open_in(&self.open_files);
            let mut is_outdated = model.is_outdated;
            for part in 0..model.current_parts().len() {
                let Some((version, is_deleted)) = self.models[index].parts[part].state() else {
                    continue;
                };
                is_outdated |= is_deleted && !is_used;
                if version == self.models[index].parts[part].version {
                    continue;
                }
                match self.has_new_content(&self.models[index], part) {
                    // The limit for this scan has been reached.
                    None => {}
                    // For example, the file was renamed.
                    Some(false) => self.models[index].parts[part].version = version,
                    Some(true) => is_outdated = true,
                }
            }
            self.models[index].is_outdated = is_outdated;
        }
        let open_files = &self.open_files;
        self.unassigned.retain(|file| {
            let is_mapped = || maps.iter().any(|m| m.file.as_ref() == Some(&file.part.id));
            let is_used = || open_files.contains(&file.part.stat_id) || is_mapped();
            file.part.state().is_none_or(|(version, is_deleted)| {
                version == file.part.version && !(is_deleted && !is_used())
            })
        });
    }

    /// Returns whether a changed file has other tensors than before, or `None` if the limit for
    /// this scan has been reached.
    fn has_new_content(&self, model: &ModelOnDisk, part: usize) -> Option<bool> {
        let (file, known) = (model.parts[part].file.as_ref()?, &model.parts[part].data);
        let index = FileIndex(u32::try_from(part).ok()?);
        let found = self.find_models(&known.name, file).unwrap_or_default();
        let Some(data) = found.iter().find(|data| *data == known) else {
            return Some(true);
        };
        let header = self.read_with_limit(data, file, false).ok()?;
        Some(!header.is_ok_and(|header| header.matches(model.model.table(), index)))
    }

    /// Adds the files from `--shard` and `--ple` to the main model. Nothing in their metadata says
    /// that they belong to it. The first `known` models are from earlier scans and stay as they
    /// are.
    /// ENGINE(llama.cpp b13710): common/arg.cpp common_params_parser_init
    fn add_extra_files(&mut self, arguments: &[String], known: usize) {
        let paths_after = |options: [&'static str; 2]| {
            let pairs = arguments.iter().zip(arguments.iter().skip(1));
            let pairs = pairs.filter(move |(option, _)| options.contains(&option.as_str()));
            pairs.map(|(_, value)| value)
        };
        let id = |files: &Files, path: &str| {
            maps_id(&files.open_in_engine_root(Path::new(path)).ok()?).ok()
        };
        let main = paths_after(["-m", "--model"]).next_back();
        let main = main.and_then(|path| id(self, path));
        let paths = paths_after(["--ple", "--shard"]).flat_map(|paths| paths.split(','));
        let ids = paths.take(MAX_PATHS).filter_map(|path| id(self, path));
        let ids: Vec<FileId> = ids.filter(|id| Some(id) != main.as_ref()).collect();
        let (mut new, mut extra) = (self.models.split_off(known), Vec::new());
        for id in ids {
            let is_it = |model: &ModelOnDisk| model.parts.len() == 1 && model.parts[0].id == id;
            if let Some(index) = new.iter().position(is_it) {
                extra.push(new.remove(index));
            }
        }
        let is_main = |model: &&mut ModelOnDisk| {
            model
                .parts
                .iter()
                .any(|part| Some(&part.id) == main.as_ref())
        };
        for one in extra {
            let model = match new.as_mut_slice() {
                // If the engine downloads its model, the command line doesn't contain a path.
                [only] if main.is_none() => Some(only),
                several => several.iter_mut().find(is_main),
            };
            let not_added = match model {
                Some(model) => model.add_extra_file(one).err().map(|one| *one),
                // The main model wasn't found, and an extra file isn't a model by itself.
                None if main.is_some() => None,
                None => Some(one),
            };
            new.extend(not_added);
        }
        self.models.extend(new);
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
    fn check_file(&mut self, path: &Path, id: &FileId, link: &Path) {
        let (path, deleted) = original_path(path);
        self.engine_paths.insert(escape_path(&path));
        let key = (path.clone(), id.clone());
        if self.header_budget.get() == 0
            || self.contains(id)
            || self.checked.get(&key) == Some(&None)
        {
            return;
        }
        self.charge(FILE_BYTES);
        // Without root we can't follow the link of a mapping, so open the path instead. It may lead
        // to another file by now, so compare the IDs.
        let by_path = || {
            let file = self.open_by_path(&path).ok();
            let file = file.filter(has_model_magic)?;
            (maps_id(&file).ok()? == *id).then_some(file)
        };
        match open_file(link).ok().or_else(by_path) {
            Some(file) => self.check_version(key, deleted, file),
            None => _ = self.checked.insert(key, None),
        }
    }

    /// Adds a file named on the command line, if it's a model. An engine that has copied its model
    /// has the file neither mapped nor open.
    fn check_argument(&mut self, path: &Path) {
        // A file that was changed right before its header was read is newer than its version in
        // `checked`.
        if self.header_budget.get() > 0
            && let Ok(file) = self.open_in_engine_root(path)
            && !self.was_used(&file)
            && let Ok(metadata) = file.metadata()
        {
            self.check_version((path.to_owned(), stat_id(&metadata)), false, file);
        }
    }

    /// Adds a file if it's a model, unless this version of it was checked before.
    fn check_version(&mut self, key: (PathBuf, FileId), deleted: bool, file: File) {
        let Ok(metadata) = file.metadata() else {
            return;
        };
        let version = FileVersion::new(&metadata);
        // Don't read a known version again. If the kernel has evicted its first page, that would
        // load it back into RAM.
        let known = self.checked.get(&key);
        if known.is_some_and(|known| known.is_none_or(|known| known == version)) {
            return;
        }
        let path = key.0.clone();
        let is_model = may_be_model(&file);
        self.checked.insert(key, is_model.then_some(version));
        if is_model {
            // An earlier error was about another version.
            self.errors
                .retain(|error| error.path.as_ref() != Some(&path));
            self.add_file(&path, deleted, &file);
        }
    }

    /// Opens the file that is at this path of the engine now. Fails if the engine uses an older
    /// file from the same path.
    fn open_in_engine_root(&self, path: &Path) -> Result<File, String> {
        let file = self
            .open_by_path(path)
            .map_err(|error| open_error(&error))?;
        let is_held =
            open_file_path(&file).is_ok_and(|path| self.engine_paths.contains(&escape_path(&path)));
        if is_held && !maps_id(&file).is_ok_and(|id| self.is_known(&id)) {
            return Err("the file was replaced after the engine loaded it".to_owned());
        }
        Ok(file)
    }

    /// Returns where the models are in a file: the whole file, or those inside a llamafile.
    fn find_models(&self, name: &OsStr, file: &File) -> Result<Vec<GgufData>, String> {
        let found = GgufData::find(name, file).map_err(|error| error.to_string())?;
        if found.first().is_none_or(|data| data.bytes.start > 0) {
            self.charge(zip::MAX_DIRECTORY_BYTES);
        }
        Ok(found)
    }

    /// Reads the header of a model. The outer error is returned if the limit for this scan has been
    /// reached.
    fn read_with_limit(
        &self,
        data: &GgufData,
        file: &File,
        named: bool,
    ) -> Result<Result<tt_model::Part, tt_model::Error>, String> {
        if self.header_budget.get() == 0 && !named {
            return Err(TOO_MANY.to_owned());
        }
        let header = tt_model::Part::read(data, file);
        // The position shows how much was read, even if the header is broken.
        let position = { file }.stream_position().unwrap_or(u64::MAX);
        let read_bytes = position.saturating_sub(data.bytes.start);
        self.charge(read_bytes.max(MIN_HEADER_BYTES));
        Ok(header)
    }

    /// Reads the headers of the models in a file. There is one, unless it's a llamafile.
    fn read_headers(
        &self,
        path: &Path,
        file: &File,
        named: bool,
    ) -> Result<Vec<UnassignedFile>, String> {
        let text = |error: io::Error| error.to_string();
        // If the file changes while its header is being read, the version differs in the next scan.
        let version = FileVersion::new(&file.metadata().map_err(text)?);
        let found = self.find_models(path.file_name().unwrap_or_default(), file)?;
        let read = |data: &GgufData| {
            let header = self.read_with_limit(data, file, named)?;
            let header = header.map_err(|error| error.to_string())?;
            let part = FilePart::new(file.try_clone().map_err(text)?, version, data);
            let part = part.map_err(text)?;
            Ok(UnassignedFile::new(path, header, part, named))
        };
        found.iter().map(read).collect()
    }

    fn add_file(&mut self, path: &Path, deleted: bool, file: &File) {
        if !has_model_magic(file) || maps_id(file).is_ok_and(|id| self.contains(&id)) {
            return;
        }
        match self.read_headers(path, file, false) {
            Ok(files) => {
                for file in files.into_iter().filter(|file| !file.header.is_adapter()) {
                    self.add_part(UnassignedFile { deleted, ..file });
                }
            }
            Err(reason) => self.errors.push(FileError {
                path: Some(path.to_owned()),
                by_user: false,
                reason: format!("{}: {reason}", path.display()),
            }),
        }
    }

    /// Returns the index in `models` of the model whose file is mapped here. If a file is mapped
    /// and this returns `None`, no model was found for it, and we can't report its resident pages
    /// or disk reads.
    pub fn model_at(&self, mapping: &Mapping) -> Option<usize> {
        let mut found = self.models.iter();
        found.position(|on_disk| on_disk.file_at(mapping).is_some())
    }

    /// Returns the name of the file that is mapped here. `None` if it isn't on a disk: the kernel
    /// also lists GPU memory and shared memory as files.
    pub fn name_at(&self, mapping: &Mapping) -> Option<String> {
        match open_file(&self.process.file(&mapping_link(mapping))) {
            Ok(file) if system::is_in_memory(&file) => return None,
            // Some file systems, such as FUSE, only let the user who mounted them access the files,
            // and not even root.
            Err(error) if error.kind() != io::ErrorKind::PermissionDenied => return None,
            _ => {}
        }
        let (path, _) = original_path(Path::new(&mapping.path));
        Some(path.file_name()?.to_string_lossy().into_owned())
    }

    /// Whether this file belongs to one of the models in `models`. `id` can be from either source,
    /// see `FilePart::id`.
    fn contains(&self, id: &FileId) -> bool {
        let mut parts = self.models.iter().flat_map(ModelOnDisk::current_parts);
        parts.any(|part| part.id == *id || part.stat_id == *id)
    }

    /// Whether this file was used for one of the models in `models`, including outdated ones, and
    /// hasn't changed since.
    fn was_used(&self, file: &File) -> bool {
        let Ok(metadata) = file.metadata() else {
            return false;
        };
        let (id, version) = (stat_id(&metadata), FileVersion::new(&metadata));
        let mut parts = self.models.iter().flat_map(|on_disk| &on_disk.parts);
        parts.any(|part| part.stat_id == id && part.version == version)
    }

    /// Whether this file is part of a model, even if the model is still incomplete.
    fn is_known(&self, id: &FileId) -> bool {
        self.contains(id) || self.unassigned.iter().any(|file| file.part.id == *id)
    }

    /// Adds a file. If it's a complete model, the model is added to `models`. A part of a split
    /// model has to wait for the other parts.
    fn add_part(&mut self, mut file: UnassignedFile) {
        let assigned = self.models.iter().flat_map(|on_disk| &on_disk.parts);
        let unassigned = self.unassigned.iter().map(|file| &file.part);
        let open = assigned
            .chain(unassigned)
            .filter(|part| part.file.is_some());
        if open.count() >= MAX_OPEN_FILES {
            file.part.file = None;
        }
        if file.header.count() == 1 {
            return self.build_model(vec![file]);
        }
        let mut unassigned = self.unassigned.iter_mut();
        match unassigned.find(|known| known.part.id == file.part.id) {
            // The same file under two names. Keep the standard one, which leads to the other parts.
            Some(known) if known.header.name_of(0).is_none() => {
                known.path = file.path;
                known.is_our_path = file.is_our_path;
                known.deleted = file.deleted;
                known.header = file.header;
            }
            Some(_) => {}
            None => self.unassigned.push(file),
        }
    }

    fn build_model(&mut self, files: Vec<UnassignedFile>) {
        let named = files.iter().any(|file| file.by_user);
        let path = files.first().map(|file| file.path.clone());
        match ModelOnDisk::new(files) {
            Ok(mut on_disk) => {
                if self.needs_vocabulary {
                    // If this fails, the text of its passes is reported as unknown.
                    let _ = on_disk.read_vocabulary();
                }
                self.models.push(on_disk);
            }
            Err(reason) => self.errors.push(FileError {
                path,
                by_user: named,
                reason,
            }),
        }
    }

    /// Builds the models whose parts are all known, or can be found next to the known ones.
    fn build_models(&mut self) {
        self.build_models_by(GroupBy::Version);
        self.build_models_by(GroupBy::Names);
        self.find_missing_parts();
        for group_by in [
            GroupBy::Names,
            GroupBy::Named,
            GroupBy::Directory,
            GroupBy::Numbers,
        ] {
            self.build_models_by(group_by);
        }
    }

    fn build_models_by(&mut self, group_by: GroupBy) {
        let mut families: BTreeMap<GroupKey, Vec<UnassignedFile>> = BTreeMap::new();
        for file in mem::take(&mut self.unassigned) {
            match file.group_key(group_by) {
                Some(family) => families.entry(family).or_default().push(file),
                None => self.unassigned.push(file),
            }
        }
        for ((count, ..), parts) in families {
            let mut numbers: Vec<u64> = parts.iter().map(|file| file.header.index()).collect();
            numbers.sort_unstable();
            // If a part number occurs twice, there are files of two models, and we can't tell which
            // ones belong together.
            if (0..count).eq(numbers) {
                self.build_model(parts);
            } else {
                self.unassigned.extend(parts);
            }
        }
    }

    /// Looks for missing parts that the engine has neither mapped nor open. They can only be found
    /// by their standard names.
    fn find_missing_parts(&mut self) {
        let mut families: BTreeMap<GroupKey, Vec<&UnassignedFile>> = BTreeMap::new();
        for file in &self.unassigned {
            if let Some(family) = file.group_key(GroupBy::Names) {
                families.entry(family).or_default().push(file);
            }
        }
        let mut found = Vec::new();
        for ((count, ..), parts) in &families {
            let numbers: HashSet<u64> = parts.iter().map(|file| file.header.index()).collect();
            let unavailable = (0..*count).filter(|number| !numbers.contains(number));
            // If one part can't be found, the others are of no use.
            let others: Result<Vec<UnassignedFile>, String> = unavailable
                .map(|number| self.read_sibling(parts[0], number))
                .collect();
            found.extend(others.into_iter().flatten());
        }
        for file in found {
            self.add_part(file);
        }
    }

    /// Reads another part of the same model from the same directory. The error says why it can't be
    /// used.
    fn read_sibling(&self, one: &UnassignedFile, number: u64) -> Result<UnassignedFile, String> {
        let Some(name) = one.header.name_of(number) else {
            return Err(format!("{} was not found", one.part_name(number)));
        };
        let path = one.path.with_file_name(name);
        let was_replaced = |other: &UnassignedFile| {
            other.deleted && other.group_key(GroupBy::Names) == one.group_key(GroupBy::Names)
        };
        let file = if self.unassigned.iter().any(was_replaced) {
            Err(
                "other parts were replaced after the engine loaded them, so this one may be newer too"
                    .to_owned(),
            )
        } else if one.is_our_path {
            open_file(&path).map_err(|error| open_error(&error))
        } else {
            self.open_in_engine_root(&path)
        };
        // The files of a model can be replaced one after the other. The remaining old ones don't
        // belong to the new model.
        let file = file.and_then(|file| match self.was_used(&file) {
            true => Err("it belongs to the previous model at this path".to_owned()),
            false => Ok(file),
        });
        let found = file.and_then(|file| self.read_headers(&path, &file, one.by_user));
        let reason = match found.map(|mut found| found.pop()) {
            Ok(Some(other))
                if other.header.index() == number && other.header.count() == one.header.count() =>
            {
                let is_our_path = one.is_our_path;
                return Ok(UnassignedFile {
                    is_our_path,
                    ..other
                });
            }
            Ok(_) => "it is a different part or belongs to another model".to_owned(),
            Err(reason) => reason,
        };
        let path = path.display();
        Err(format!(
            "{} can't be used: {path}: {reason}",
            one.part_name(number)
        ))
    }

    /// Returns why a model named by the user can't be used, or, if there is no usable model at all,
    /// why the engine's own ones can't. `None` if there is no problem.
    pub fn error(&self) -> Option<String> {
        let counts = |named: bool| named || self.models.is_empty();
        if let Some(error) = self.errors.iter().find(|error| counts(error.by_user)) {
            return Some(error.reason.clone());
        }
        let file = self.unassigned.iter().find(|file| counts(file.by_user))?;
        // With standard names, the message can say which file is missing.
        let group_by = match file.header.name_of(0) {
            Some(_) => GroupBy::Names,
            None => GroupBy::Numbers,
        };
        let family = file.group_key(group_by);
        let error_of = |number| {
            let is_same = |other: &&UnassignedFile| {
                other.header.index() == number && other.group_key(group_by) == family
            };
            let mut is_same = self.unassigned.iter().filter(is_same);
            match (is_same.next(), is_same.next()) {
                (Some(_), None) => None,
                (Some(first), Some(second)) => Some(format!(
                    "{} and {} are both {}. Pass every part of the model with --model",
                    first.path.display(),
                    second.path.display(),
                    file.part_name(number)
                )),
                (None, _) => {
                    let reason = self.read_sibling(file, number).err()?;
                    let (path, own) = (file.path.display(), file.part_name(file.header.index()));
                    Some(format!(
                        "{path} is {own}, but {reason}. Pass every part with --model"
                    ))
                }
            }
        };
        (0..file.header.count()).find_map(error_of)
    }
}

#[cfg(test)]
pub mod tests {
    use std::{
        io::Write,
        os::unix::fs::OpenOptionsExt,
        process::{Child, ChildStdout, Command, Stdio},
        slice,
    };

    use tt_fixtures::{ArchivedFile, archive};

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
            let close = |number| format!("exec {number}<&-\n");
            self.run((3..10).map(close).collect());
            self.open_more(3, files);
        }

        /// Opens more files, with file descriptors from `first` on.
        fn open_more(&mut self, first: u8, files: &[&Path]) {
            let open =
                |(number, file): (u8, &&Path)| format!("exec {number}<'{}'\n", file.display());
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
            files.scan(&Mappings::default());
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
            let generated = tt_fixtures::model(&dir, "split").unwrap();
            let entries = tt_model::open(&generated.files[0])
                .unwrap()
                .table()
                .entries
                .clone();
            let paths = names.map(|name| dir.join(name));
            for (from, to) in generated.files.iter().zip(&paths) {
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

    /// Limits for the duration of a calculation refer to the CPU time, because the elapsed time
    /// depends on what else is running.
    pub use crate::system::cpu_time;

    const USUAL: [&str; 3] = [
        "tiny-00001-of-00003.gguf",
        "tiny-00002-of-00003.gguf",
        "tiny-00003-of-00003.gguf",
    ];

    /// Returns the paths of the models that were found, sorted.
    fn paths(files: &Files) -> Vec<&Path> {
        let mut paths: Vec<&Path> = files.models.iter().map(|f| f.path.as_path()).collect();
        paths.sort_unstable();
        paths
    }

    #[test]
    fn file_id_matches_the_one_in_proc_maps() {
        let own = std::env::current_exe().unwrap();
        let maps = Process::current().mappings().unwrap();
        let mapped = maps
            .iter()
            .find(|mapping| Path::new(&mapping.path) == own)
            .unwrap();
        assert_eq!(maps_id(&File::open(&own).unwrap()).ok(), mapped.file);
        assert!(!may_be_model(&open_file(&own).unwrap()));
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
        assert_eq!(files.models[0].model.table().entries, entries);
    }

    #[test]
    fn user_can_name_every_part() {
        let dir = Directory::new("named");
        let (parts, entries) = dir.split("blobs", ["c", "a", "b"]);
        let shell = Shell::new(&[]);
        let files = shell.files(&[&parts[1], &parts[0], &parts[2]]);
        assert_eq!(paths(&files), [&parts[0]]);
        assert_eq!(files.models[0].model.table().entries, entries);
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
        let model = files
            .models
            .iter()
            .find(|model| model.path == Path::new("model"));
        let entries = model.unwrap().model.table().entries.iter();
        let entries_at: Vec<(&str, u32)> = entries.map(|e| (e.name.as_str(), e.file.0)).collect();
        // The table in the extra file replaces the one in the model.
        let expected = [
            ("output.weight", 0),
            ("blk.0.attn_q.weight", 1),
            ("blk.0.attn_k.weight", 1),
            (PER_LAYER, 2),
        ];
        assert_eq!(entries_at, expected);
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
        assert!(files.models.is_empty());
        let reason = files.error().unwrap();
        assert!(
            reason.starts_with(&format!("{first} is part 1 of 3, but part 2 of 3")),
            "{reason}"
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
        let mut files = shell.files(&[]);
        assert_eq!(names(&files), [["1"], ["2"]]);
        // The next scan continues where this one stopped.
        files.scan(&Mappings::default());
        assert_eq!(names(&files), [["1"], ["2"], ["3"], ["4"]]);
        // The limit doesn't apply to files named by the user.
        assert_eq!(shell.files(&[&paths[3], &paths[2]]).models.len(), 4);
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
        files.scan_with_limit(4 * FILE_BYTES, &Mappings::default());
        assert!(files.models.is_empty());
        assert_eq!(files.error().as_deref(), Some(TOO_MANY));
        // The next scan continues where this one stopped.
        files.scan_with_limit(4 * FILE_BYTES, &Mappings::default());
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
        files.scan(&Mappings::parse(&format!(
            "7f0000000000-7f0000001000 r--s 00000000 08:01 1 {}/two\\012lines.gguf (deleted)\n",
            dir.0.display()
        )));
        assert!(files.models.is_empty());
        let mut files = Files::new(shell.process(), &[]).unwrap();
        files.scan(&Mappings::default());
        assert_eq!(paths(&files), [&strange]);
    }

    #[test]
    fn vocabulary_is_read_from_the_file_that_was_found() {
        let dir = Directory::new("words");
        let complete = tt_fixtures::model(&dir.0, "dense").unwrap().files[0].clone();
        let (parts, _) = dir.split("split", ["c", "a", "b"]);
        let mut shell = Shell::new(&[]);
        shell.open(&[&complete, &parts[1], &parts[0], &parts[2]]);
        let mut files = shell.files(&[]);
        assert_eq!(files.models.len(), 2);
        // Delete one model, and replace the first part of the other with a file without a
        // vocabulary.
        fs::remove_file(&complete).unwrap();
        write_model(&dir.0.join("newer"), &["output.weight"]);
        fs::rename(dir.0.join("newer"), &parts[0]).unwrap();
        // Reading them twice must work, too.
        for _ in 0..2 {
            files.read_vocabularies().unwrap();
            for on_disk in &mut files.models {
                let vocabulary = on_disk.vocabulary.take().unwrap();
                assert_eq!(vocabulary.get(20), Some(&b"token 20"[..]));
            }
        }
    }

    #[test]
    fn one_model_with_a_vocabulary_is_enough() {
        let dir = Directory::new("some-words");
        let complete = tt_fixtures::model(&dir.0, "dense").unwrap().files[0].clone();
        let without = dir.0.join("without.gguf");
        write_model(&without, &["output.weight"]);
        let has_words = |files: &Files| -> Vec<bool> {
            let of_model = |on_disk: &ModelOnDisk| on_disk.vocabulary.is_some();
            files.models.iter().map(of_model).collect()
        };
        let mut shell = Shell::new(&[]);
        // No model has been loaded yet, so this isn't an error.
        let mut files = shell.files(&[]);
        assert_eq!(files.read_vocabularies(), Ok(()));
        shell.open(&[&without]);
        files.scan(&Mappings::default());
        assert_eq!(has_words(&files), [false]);
        let reason = files.read_vocabularies().unwrap_err();
        assert!(reason.starts_with(without.to_str().unwrap()), "{reason}");
        shell.open_more(4, &[&complete]);
        files.scan(&Mappings::default());
        assert_eq!(has_words(&files), [false, true]);
        assert_eq!(files.read_vocabularies(), Ok(()));
    }

    /// In this case the command line contains the paths of the other parts.
    #[test]
    fn parts_in_different_directories_are_joined() {
        let dir = Directory::new("several");
        let (parts, _) = dir.split("first", USUAL);
        let elsewhere = |part: &PathBuf| {
            let dir = dir.0.join(part.file_name().unwrap());
            fs::rename(part, &dir).unwrap();
            dir.to_str().unwrap().to_owned()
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
        fn file_names(on_disk: &ModelOnDisk) -> Vec<&str> {
            let files = on_disk.model.files().iter();
            files.map(|file| file.name.as_str()).collect()
        }
        let mut names: Vec<Vec<&str>> = files.models.iter().map(file_names).collect();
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
        assert_eq!(files.models[0].model.table().entries, entries);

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
        assert_eq!(files.models[0].path, Path::new(USUAL[0]));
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
        let reason = format!(
            "{} and {} are both part 1 of 3. Pass every part of the model with --model",
            one[0].display(),
            two[0].display()
        );
        assert_eq!(files.error(), Some(reason));

        // If the user names the parts of one model, the remaining ones belong to the other.
        let files = shell.files(&[&two[2], &two[0], &two[1]]);
        assert_eq!(names(&files), [["1", "2", "3"], ["4", "5", "6"]]);
        assert_eq!(
            files.models[0].path, two[0],
            "models named by the user come first"
        );
        assert_eq!(files.error(), None);
    }

    #[test]
    fn part_named_by_the_user_is_joined_with_open_parts() {
        let dir = Directory::new("one-named");
        let (parts, _) = dir.split("blobs", ["1", "2", "3"]);
        let mut shell = Shell::new(&[]);
        let files = shell.files(&[&parts[1]]);
        let part = parts[1].display();
        let reason = format!(
            "{part} is part 2 of 3, but part 1 of 3 was not found. Pass every part with --model"
        );
        assert_eq!((files.models.len(), files.error()), (0, Some(reason)));
        shell.open(&[&parts[0], &parts[2]]);
        let files = shell.files(&[&parts[1]]);
        assert_eq!(names(&files), [["1", "2", "3"]]);
        assert_eq!(files.error(), None);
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
        assert_eq!(files.models[0].model.table().entries, entries);

        fs::remove_file(&parts[2]).unwrap();
        let files = shell.files(&[]);
        let (open, removed) = (parts[1].display(), parts[2].display());
        let reason = format!(
            "{open} is part 2 of 3, but part 3 of 3 can't be used: {removed}: no such file. Pass every \
             part with --model"
        );
        assert_eq!((files.models.len(), files.error()), (0, Some(reason)));
    }

    #[test]
    fn model_at_returns_none_for_unknown_files_and_anonymous_memory() {
        let dir = Directory::new("mapped");
        let made = |label| tt_fixtures::model(&dir.0, label).unwrap().files[0].clone();
        let (first, second, unknown) = (made("dense"), made("padded"), made("tied"));
        let files = Files::new(Process::current(), &[first, second.clone()]).unwrap();
        let mapped = [&second, &unknown]
            .map(|path| FileMapping::new(&File::open(path).unwrap(), 1).unwrap());
        let maps = Process::current().mappings().unwrap();
        let model = |mapped: &FileMapping| files.model_at(maps.at(mapped.address()).unwrap());
        assert_eq!(mapped.each_ref().map(model), [Some(1), None]);
        let memory = maps
            .iter()
            .find(|mapping| mapping.path == "[stack]")
            .unwrap();
        assert_eq!(files.model_at(memory), None);
    }

    /// Writes a llamafile with these models inside, which have the names of their labels. Returns
    /// where each begins. The archive begins with another file, as in a real one.
    fn write_llamafile(path: &Path, dir: &Directory, labels: &[&str]) -> Vec<u64> {
        let read = |label: &&str| {
            let model = tt_fixtures::model(&dir.0, label).unwrap();
            (format!("{label}.gguf"), fs::read(&model.files[0]).unwrap())
        };
        let models: Vec<(String, Vec<u8>)> = labels.iter().map(read).collect();
        let symbols = vec![0; 1 << 17];
        let mut files = vec![ArchivedFile::stored(".symtab.amd64", &symbols)];
        files.extend(
            models
                .iter()
                .map(|(name, data)| ArchivedFile::stored(name, data)),
        );
        let (bytes, starts) = archive(b"MZqFpD='", &files, true);
        fs::write(path, bytes).unwrap();
        let starts = starts.into_iter().skip(1);
        starts.map(|start| start.try_into().unwrap()).collect()
    }

    #[test]
    fn models_in_a_llamafile_are_found_at_their_own_mappings() {
        let dir = Directory::new("llamafile");
        let path = dir.0.join("some.llamafile");
        let starts = write_llamafile(&path, &dir, &["dense", "adapter", "padded"]);
        // The loader of a llamafile gets its path as an argument.
        let shell = Shell::new(&[path.to_str().unwrap(), "--server"]);
        let mut files = shell.files(&[]);
        assert_eq!(models(&files), ["dense", "padded"]);
        assert_eq!(paths(&files), [&path, &path]);
        assert!(files.models[0].shares_file_with(&files.models[1]));
        files.read_vocabularies().unwrap();
        for on_disk in &files.models {
            let vocabulary = on_disk.vocabulary.as_ref().unwrap();
            assert_eq!(vocabulary.get(20), Some(&b"token 20"[..]));
        }

        let mapped = FileMapping::new(&File::open(&path).unwrap(), 1).unwrap();
        let maps = Process::current().mappings().unwrap();
        let mapping = maps.at(mapped.address()).unwrap();
        let model_at = |offset_bytes| {
            let mapping = Mapping {
                offset_bytes,
                ..mapping.clone()
            };
            files.model_at(&mapping)
        };
        // The program, and the archive with all models.
        assert_eq!([0, starts[0] - (1 << 17)].map(model_at), [None; 2]);
        assert_eq!([starts[0], starts[0] - 4096].map(model_at), [Some(0); 2]);
        assert_eq!([starts[1], starts[2]].map(model_at), [None, Some(1)]);

        let file_pages = fs::metadata(&path).unwrap().len().div_ceil(4096);
        for (on_disk, start) in files.models.iter().zip([starts[0], starts[2]]) {
            let traced = on_disk.mappings(4096).next().unwrap();
            let first = start / 4096;
            let pages = on_disk.model.size_bytes().div_ceil(4096);
            let expected = (file_pages, (first, first + pages));
            assert_eq!((traced.pages, traced.traced), expected);
        }
    }

    #[test]
    fn llamafile_without_a_model_is_only_an_error_if_the_user_names_it() {
        let dir = Directory::new("no-model");
        let path = dir.0.join("some.llamafile");
        write_llamafile(&path, &dir, &[]);
        let separate = tt_fixtures::model(&dir.0, "dense").unwrap().files[0].clone();
        let [program, model] = [&path, &separate].map(|path| path.to_str().unwrap());
        let files = Shell::new(&[program, "-m", model]).files(&[]);
        assert_eq!((models(&files), files.error()), (vec!["dense"], None));
        let refused = Files::new(Process::current(), slice::from_ref(&path)).err();
        let expected = format!("{program}: this llamafile contains no model");
        assert_eq!(refused.unwrap(), expected);
    }

    #[test]
    fn overwritten_model_in_a_llamafile_is_a_separate_model() {
        let dir = Directory::new("rewritten");
        let path = dir.0.join("some.llamafile");
        write_llamafile(&path, &dir, &["dense"]);
        let shell = Shell::new(&[path.to_str().unwrap()]);
        let mut files = shell.files(&[]);
        for (label, expected) in [
            ("dense", vec!["dense"]),
            ("padded", vec!["dense", "padded"]),
        ] {
            // The timestamp only changes once per tick of the kernel's clock.
            std::thread::sleep(std::time::Duration::from_millis(20));
            write_llamafile(&path, &dir, &[label]);
            files.scan(&Mappings::default());
            assert_eq!(models(&files), expected);
            assert_eq!(files.models[0].is_outdated, label == "padded");
        }
    }

    /// Replaces the file at this path with another model, like an update does.
    fn replace_file(path: &Path, dir: &Directory, label: &str) {
        let newer = tt_fixtures::model(&dir.0, label).unwrap();
        fs::rename(&newer.files[0], path).unwrap();
    }

    /// Returns the names of the models, in the order in which they were found.
    fn models(files: &Files) -> Vec<&str> {
        files
            .models
            .iter()
            .map(|model| model.model.name())
            .collect()
    }

    /// A server can unload its model when idle, and load the file again later.
    #[test]
    fn new_file_at_a_known_path_is_a_separate_model() {
        let dir = Directory::new("newer");
        let path = dir.0.join("served.gguf");
        replace_file(&path, &dir, "dense");
        let mut shell = Shell::new(&["-m", path.to_str().unwrap()]);
        shell.open(&[&path]);
        let mut files = shell.files(&[]);
        assert_eq!(models(&files), ["dense"]);
        replace_file(&path, &dir, "padded");
        shell.open(&[&path]);
        for _ in 0..2 {
            files.scan(&Mappings::default());
            assert_eq!(models(&files), ["dense", "padded"]);
        }
    }

    /// `cp` and `llama-quantize` write to the existing file, so it keeps its inode.
    #[test]
    fn overwritten_file_is_a_separate_model() {
        let dir = Directory::new("overwritten");
        let path = dir.0.join("served.gguf");
        replace_file(&path, &dir, "dense");
        let newer = tt_fixtures::model(&dir.0, "padded").unwrap().files[0].clone();
        let mut shell = Shell::new(&["-m", path.to_str().unwrap()]);
        let mut files = shell.files(&[]);
        assert_eq!(models(&files), ["dense"]);
        let inode = || fs::metadata(&path).unwrap().ino();
        let before = inode();
        fs::copy(&newer, &path).unwrap();
        assert_eq!(inode(), before);
        shell.open(&[&path]);
        for _ in 0..2 {
            files.scan(&Mappings::default());
            assert_eq!(models(&files), ["dense", "padded"]);
        }
        let is_open = |model: &ModelOnDisk| model.is_open_in(&files.open_files);
        assert_eq!(
            files.models.iter().map(is_open).collect::<Vec<_>>(),
            [false, true]
        );
        let must_be_released = files.models.iter().map(ModelOnDisk::must_be_released);
        assert_eq!(must_be_released.collect::<Vec<_>>(), [true, false]);
    }

    /// Renaming a file changes the same timestamp as writing to it. Writing the same content does
    /// so as well.
    #[test]
    fn file_with_the_same_tensors_is_still_the_same_model() {
        let dir = Directory::new("same");
        let paths = ["served.gguf", "renamed.gguf"].map(|name| dir.0.join(name));
        replace_file(&paths[0], &dir, "dense");
        let shell = Shell::new(&paths.each_ref().map(|path| path.to_str().unwrap()));
        let mut files = shell.files(&[]);
        let version = |files: &Files| files.models[0].parts[0].version;
        let before = version(&files);
        // The timestamp only changes once per tick of the kernel's clock.
        std::thread::sleep(std::time::Duration::from_millis(20));
        fs::rename(&paths[0], &paths[1]).unwrap();
        files.scan(&Mappings::default());
        let renamed = version(&files);
        std::thread::sleep(std::time::Duration::from_millis(20));
        fs::write(&paths[1], fs::read(&paths[1]).unwrap()).unwrap();
        files.scan(&Mappings::default());
        let written = version(&files);
        assert!(before != renamed && renamed != written);
        assert_eq!(
            (models(&files), files.models[0].is_outdated),
            (vec!["dense"], false)
        );
    }

    /// Reading the file again could load its first page back into RAM after the kernel has evicted
    /// it.
    #[test]
    fn model_that_changed_during_a_scan_is_not_read_by_the_next_one() {
        let dir = Directory::new("changed");
        let path = dir.0.join("served.gguf");
        replace_file(&path, &dir, "dense");
        let shell = Shell::new(&["-m", path.to_str().unwrap()]);
        let mut files = shell.files(&[]);
        let earlier = FileVersion {
            size_bytes: 1,
            changed: (0, 0),
        };
        files.checked = [(
            (path, files.models[0].parts[0].stat_id.clone()),
            Some(earlier),
        )]
        .into();
        files.scan(&Mappings::default());
        assert_eq!(models(&files), ["dense"]);
        // A scan that reads the file stores its current version.
        assert_eq!(files.checked.values().collect::<Vec<_>>(), [&Some(earlier)]);
    }

    /// Copying a large model takes longer than the time between two scans.
    #[test]
    fn file_that_was_incomplete_is_read_again() {
        let dir = Directory::new("incomplete");
        let path = dir.0.join("served.gguf");
        let source = tt_fixtures::model(&dir.0, "padded").unwrap().files[0].clone();
        let bytes = fs::read(&source).unwrap();
        let (first, rest) = bytes.split_at(bytes.len() / 2);
        let shell = Shell::new(&["-m", path.to_str().unwrap()]);
        for size_first in [false, true] {
            let mut file = File::create(&path).unwrap();
            if size_first {
                file.set_len(bytes.len().try_into().unwrap()).unwrap();
            }
            let mut files = shell.files(&[]);
            assert_eq!((files.models.len(), files.error()), (0, None));
            file.write_all(first).unwrap();
            files.scan(&Mappings::default());
            let error = files.error();
            // If the file has its final size, only the tensor data is missing.
            assert_eq!(files.models.len(), usize::from(size_first));
            assert_eq!(error.is_some(), !size_first, "{error:?}");
            file.write_all(rest).unwrap();
            files.scan(&Mappings::default());
            assert_eq!((models(&files), files.error()), (vec!["padded"], None));
            let reasons: Vec<&String> = files.errors.iter().map(|error| &error.reason).collect();
            assert_eq!(reasons, [""; 0]);
        }
    }

    /// llama.cpp's expert cache keeps the files of a loaded model open, and so do other programs.
    #[test]
    fn mapped_file_that_stays_open_is_not_loading() {
        let dir = Directory::new("direct");
        let path = tt_fixtures::model(&dir.0, "dense").unwrap().files[0].clone();
        let is_loading = |flags, is_mapped, may_stay_open| {
            let mut options = File::options();
            let file = options.read(true).custom_flags(flags).open(&path).unwrap();
            let mut engine = Command::new("sleep").arg("60").stdin(file).spawn().unwrap();
            let process = Process(i32::try_from(engine.id()).unwrap());
            let mut files = Files::new(process, slice::from_ref(&path)).unwrap();
            files.may_stay_open = may_stay_open;
            // `files` has mapped the file in this process.
            files.scan(&match is_mapped {
                true => Process::current().mappings().unwrap(),
                false => Mappings::default(),
            });
            engine.kill().unwrap();
            engine.wait().unwrap();
            files.models[0].is_open_in(&files.loading_files)
        };
        assert!(!is_loading(libc::O_DIRECT, true, false));
        assert!(is_loading(libc::O_DIRECT, false, false));
        assert!(is_loading(0, true, false));
        assert!(!is_loading(0, true, true));
        assert!(is_loading(0, false, true));
    }

    /// Otherwise the disk space would only be freed when tensortop ends.
    #[test]
    fn deleted_file_is_released_once_the_engine_has_closed_it() {
        let dir = Directory::new("deleted");
        let path = dir.0.join("served.gguf");
        replace_file(&path, &dir, "dense");
        let mut shell = Shell::new(&[]);
        shell.open(&[&path]);
        let mut files = shell.files(&[]);
        fs::remove_file(&path).unwrap();
        files.scan(&Mappings::default());
        assert!(!files.models[0].must_be_released());
        shell.open(&[]);
        files.scan(&Mappings::default());
        let model = &mut files.models[0];
        assert!(model.must_be_released());
        let own_mappings = || {
            let maps = Process::current().mappings().unwrap();
            let path = path.to_str().unwrap();
            maps.iter()
                .filter(|mapping| mapping.path.starts_with(path))
                .count()
        };
        assert_eq!((own_mappings(), model.mappings(4096).count()), (1, 1));
        model.release();
        assert_eq!((own_mappings(), model.mappings(4096).count()), (0, 0));
        assert!(!model.must_be_released());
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
        replace_file(&path, &dir, "dense");
        let files = shell.files(&[]);
        assert_eq!(
            (models(&files), paths(&files)),
            (vec!["served.gguf"], vec![&*path])
        );

        // If the engine has copied its model, only the path is left to find it.
        shell.open(&[]);
        assert_eq!(models(&shell.files(&[])), ["dense"]);
    }

    /// Replaces a part of the model "split" with a part of the same model named "newer".
    fn replace_with_newer(part: &Path) {
        let mut bytes = fs::read(part).unwrap();
        // The name is only in the first part, after its length.
        if let Some(at) = bytes.windows(9).position(|w| w == b"\x05\0\0\0\0\0\0\0s") {
            bytes[at + 8..at + 13].copy_from_slice(b"newer");
        }
        let new = part.with_extension("new");
        fs::write(&new, bytes).unwrap();
        fs::rename(new, part).unwrap();
    }

    /// The engine doesn't have the files open, so only the command line leads to them.
    #[test]
    fn parts_that_are_replaced_one_by_one_are_not_mixed() {
        let dir = Directory::new("parts-in-turn");
        let (parts, _) = dir.split("served", USUAL);
        let shell = Shell::new(&["-m", parts[0].to_str().unwrap()]);
        let mut files = shell.files(&[]);
        for part in &parts {
            assert_eq!(models(&files), ["split"]);
            replace_with_newer(part);
            files.scan(&Mappings::default());
        }
        assert_eq!(models(&files), ["split", "newer"]);
        let inodes = files.models[1].parts.iter().map(|part| part.id.inode);
        let expected = parts.map(|part| fs::metadata(part).unwrap().ino());
        assert_eq!(inodes.collect::<Vec<_>>(), expected);
    }

    #[test]
    fn old_and_new_parts_are_not_mixed() {
        let dir = Directory::new("parts-replaced");
        let (parts, entries) = dir.split("served", USUAL);
        let all = [&*parts[0], &*parts[1], &*parts[2]];
        let mut shell = Shell::new(&["-m", parts[0].to_str().unwrap()]);
        shell.open(&all);
        replace_with_newer(all[0]);
        let files = shell.files(&[]);
        assert_eq!(
            (models(&files), names(&files)),
            (vec!["split"], vec![USUAL.to_vec()])
        );
        assert_eq!(files.models[0].model.table().entries, entries);

        replace_with_newer(all[1]);
        replace_with_newer(all[2]);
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
        let reason = format!(
            "part 3 of 3 can't be used: {}: other parts were replaced after the engine loaded them, \
             so this one may be newer too. Pass every part with --model",
            parts[2].display()
        );
        let error = files.error().unwrap();
        assert!(
            files.models.is_empty() && error.ends_with(&reason),
            "{error}"
        );
        // The user may know, so naming the part is accepted.
        assert_eq!(names(&shell.files(&[&parts[2]])), [USUAL]);
    }
}
