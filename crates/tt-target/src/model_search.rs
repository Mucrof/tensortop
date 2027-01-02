//! Identifies the models of an engine by the content of its memory.
//!
//! An engine that has copied its model has the file neither mapped nor open. If the file was chosen
//! in a window or is named in a configuration file, for example, it isn't on the command line either.
//! The same is true for the encoder for images that `llama-server -hf` downloads together with a
//! model. The path is usually still in the engine's memory, but so are the paths of files that the
//! engine doesn't use. For this reason, a file only counts if the engine has loaded the tensors in it.

use std::{
    borrow::Cow,
    cmp::Reverse,
    collections::{BTreeSet, HashSet},
    ffi::OsStr,
    io::BufRead,
    iter,
    os::unix::ffi::OsStrExt,
    path::{Path, PathBuf},
    sync::atomic::Ordering,
    time::{Duration, Instant},
};

use tt_model::{Model, TensorId, TensorTable};

use crate::{
    buffer::Memory,
    files::{Files, ModelOnDisk},
    memory::{FileId, Process},
    merged::{self, matches_file, tensors_in},
    raw_struct::Weight,
    search::{Scan, Searcher},
    speech_part::find_prefix,
};

/// The names of the files have this extension.
const EXTENSION: &[u8] = b"gguf";
/// The same after the dot of a UTF-16 string, where the second byte of each of these characters is
/// zero.
const EXTENSION_IN_UTF_16: &[u8] = b"\0g\0g\0u\0f\0";
/// Maximum length of a path.
/// KERNEL(7.0, 7.4): include/uapi/linux/limits.h PATH_MAX
const MAX_PATH_BYTES: usize = 4096;
/// Maximum number of different texts that are checked for a path. A program can contain a whole
/// catalog of models.
const MAX_TEXTS: usize = 1000;
/// Maximum number of texts that are looked at, including equal ones. Each can take a few
/// microseconds, because it can have 4 KiB. An engine has a few of them, but any user can fill the
/// memory of a process with them, and that must not hold up a scan of all processes.
const MAX_OCCURRENCES: usize = 50_000;
/// A path that is a part of a text can have this many slashes. A text can contain many other paths
/// before it, for example in JSON.
const MAX_SLASHES: usize = 32;
/// Maximum duration of reading and comparing the files. This usually takes a few milliseconds per
/// file. But the kernel can need 17 ms for a path that doesn't exist, if it leads through 40 symlinks
/// with long targets, and 1,000 texts can contain 33,000 paths. Comparing a file takes 2.5 µs per
/// tensor in the engine's memory, which can contain hundreds of thousands. If the files are on a very
/// slow disk, this limit means that the model isn't found, and the user has to name it.
const MAX_DURATION: Duration = Duration::from_secs(5);
/// How many tensors of a buffer are compared with the file, and how many bytes of each.
const COMPARED_TENSORS: usize = 8;
const COMPARED_BYTES: u64 = 4096;

/// The loaded models whose files are already known. A search ignores them. Comparing them as well
/// could read evicted pages of their files from disk, and these reads would be reported as if the
/// engine had caused them.
#[derive(Default)]
pub struct KnownModels {
    models: Vec<Model>,
    /// See [`ModelOnDisk::stat_ids`].
    files: HashSet<FileId>,
}

impl KnownModels {
    pub fn new<'a>(loaded: impl Iterator<Item = &'a ModelOnDisk>) -> KnownModels {
        let mut known = KnownModels::default();
        for on_disk in loaded {
            known.models.push(on_disk.model.clone());
            known.files.extend(on_disk.stat_ids().cloned());
        }
        known
    }

    /// Whether this buffer belongs to one of the models. Models never share a buffer, but two of
    /// them can have a few tensors with the same name and size, so most of the tensors have to match.
    fn own(&self, buffer: &[Weight]) -> bool {
        self.models.iter().any(|model| {
            let is_from_it = |weight: &&Weight| {
                let tensors = tensors_in(weight, model);
                let mut all = tensors.iter();
                !tensors.is_empty()
                    && all.all(|(tensor, part)| !merged::differs_from_file(part, model, *tensor))
            };
            buffer.iter().filter(is_from_it).count() * 2 > buffer.len()
                || find_prefix(buffer.iter(), model).is_some()
        })
    }
}

/// A model that the engine has loaded and whose path is in its memory.
#[derive(PartialEq, Debug)]
pub struct LoadedModel {
    /// Path as the engine sees it. For a split model, this is the path of the first part.
    pub path: PathBuf,
    /// See [`ModelOnDisk::stat_ids`].
    pub files: Vec<FileId>,
    pub table: TensorTable,
}

impl LoadedModel {
    pub fn new(on_disk: &ModelOnDisk) -> LoadedModel {
        LoadedModel {
            path: on_disk.path.clone(),
            files: on_disk.stat_ids().cloned().collect(),
            table: on_disk.model.table().clone(),
        }
    }
}

/// Returns the models that the engine has loaded and whose paths are in its memory, except for the
/// known ones.
pub fn find_models(searcher: &Searcher, known: &KnownModels) -> Vec<LoadedModel> {
    let process = searcher.process;
    let maps = process.mappings().unwrap_or_default();
    let mut buffers = searcher.all_tensors(&maps);
    buffers.retain(|buffer| !known.own(buffer));
    // A router, for example, knows the paths of many models but loads none of them. Don't read the
    // files then.
    if buffers.is_empty() {
        return Vec::new();
    }
    let mut texts = TextScan::default();
    searcher.read_memory(&maps, &mut texts);
    let is_cancelled = || searcher.cancelled.load(Ordering::Relaxed);
    let paths = texts.found.iter().flat_map(|text| paths_in(text));
    let paths = paths.take_while(|_| !is_cancelled());
    let models = loaded_models(process, &buffers, paths, &known.files, MAX_DURATION);
    // One of the files that were not read could match better.
    if is_cancelled() {
        return Vec::new();
    }
    models.iter().map(LoadedModel::new).collect()
}

/// Returns the models at these paths whose tensors are in the engine's buffers. Returns none if this
/// takes longer than `max_duration`, because one of the other files could match better.
fn loaded_models<'a>(
    process: Process,
    buffers: &[Vec<Weight>],
    paths: impl Iterator<Item = &'a Path>,
    known: &HashSet<FileId>,
    max_duration: Duration,
) -> Vec<ModelOnDisk> {
    let started = Instant::now();
    let has_time = || started.elapsed() < max_duration;
    let mut models = Files::read_models(process, paths.take_while(|_| has_time()), known);
    let compared = models.iter().take_while(|_| has_time());
    let matches = compared.map(|on_disk| Match::new(process, buffers, on_disk));
    let matches: Vec<Match> = matches.collect();
    if !has_time() {
        return Vec::new();
    }
    let mut is_loaded = matches.iter().map(|one| one.is_loaded(&matches));
    models.retain(|_| is_loaded.next() == Some(true));
    models
}

/// How well a file matches the tensors in the engine's memory.
struct Match {
    /// The engine's buffers that contain tensors of this file, by index.
    buffers: BTreeSet<usize>,
    /// Number of the file's tensors in these buffers.
    found: usize,
    /// Number of the other tensors in the file that the engine normally loads.
    missing: usize,
    /// Whether the engine has loaded one of the missing tensors with another type, size or content.
    /// Two quantizations of a model can have most of their tensors in common.
    has_other_version: bool,
}

impl Match {
    fn new(process: Process, buffers: &[Vec<Weight>], on_disk: &ModelOnDisk) -> Match {
        let model = &on_disk.model;
        let (mut of_file, mut found) = (BTreeSet::new(), BTreeSet::new());
        let mut others = BTreeSet::new();
        for (index, weights) in buffers.iter().enumerate() {
            let tensors = weights.iter().flat_map(|weight| tensors_in(weight, model));
            let tensors: Vec<(TensorId, Cow<'_, Weight>)> = tensors.collect();
            let ids = tensors.iter().map(|(tensor, _)| *tensor);
            if differs_from_file(process, &tensors, on_disk) {
                others.extend(ids);
            } else if !tensors.is_empty() {
                of_file.insert(index);
                found.extend(ids);
            }
        }
        let expected = model.tensors().filter(|(_, tensor)| !tensor.skipped);
        let missing = expected.filter(|(tensor, _)| !found.contains(tensor));
        let missing: Vec<TensorId> = missing.map(|(tensor, _)| tensor).collect();
        Match {
            buffers: of_file,
            found: found.len(),
            missing: missing.len(),
            has_other_version: missing.iter().any(|tensor| others.contains(tensor)),
        }
    }

    /// Whether the engine has loaded this file and none of the others. Every model has its own
    /// buffers, so if several files match the same buffer, only the best of them counts.
    fn is_loaded(&self, all: &[Match]) -> bool {
        let rank = |one: &Match| (one.found, Reverse(one.missing));
        let is_as_good = |other: &&Match| {
            other.is_possible()
                && !other.buffers.is_disjoint(&self.buffers)
                && rank(other) >= rank(self)
        };
        // This includes the file itself. If there is another one, it's unknown which of them the
        // engine has loaded.
        self.is_possible() && all.iter().filter(is_as_good).count() == 1
    }

    /// A few tensors can be missing, for example if they are swapped out or the engine ignores them.
    fn is_possible(&self) -> bool {
        !self.has_other_version && self.missing * 10 < self.found
    }
}

/// Whether one of these tensors has another type, size or content in the engine than in the file.
/// Two finetunes of a model only differ in the content.
fn differs_from_file(
    process: Process,
    tensors: &[(TensorId, Cow<'_, Weight>)],
    on_disk: &ModelOnDisk,
) -> bool {
    // The others can't be read, or their data has another layout than in the file.
    let is_comparable = |(_, weight): &&(TensorId, Cow<'_, Weight>)| {
        let is_merged = matches!(weight, Cow::Owned(_));
        weight.memory == Some(Memory::Cpu) && !weight.is_repacked && !is_merged
    };
    let comparable: Vec<_> = tensors.iter().filter(is_comparable).collect();
    let distance = comparable.len().div_ceil(COMPARED_TENSORS).max(1);
    let mut compared = comparable.into_iter().step_by(distance);
    let mut all = tensors.iter();
    all.any(|(tensor, weight)| !matches_file(weight, &on_disk.model, *tensor))
        || compared.any(|(tensor, weight)| has_other_data(process, weight, on_disk, *tensor))
}

/// Whether the engine has other data in a tensor than the file. Only the middle of the tensor is
/// compared. Returns false if it can't be read.
fn has_other_data(
    process: Process,
    weight: &Weight,
    on_disk: &ModelOnDisk,
    tensor: TensorId,
) -> bool {
    let count = weight.size_bytes.min(COMPARED_BYTES);
    let offset = (weight.size_bytes - count) / 2;
    let count = usize::try_from(count).unwrap_or(0);
    let (mut in_engine, mut in_file) = (vec![0; count], vec![0; count]);
    let piece = (weight.data.plus(offset), count);
    process.read_pieces(&[piece], &mut in_engine).is_ok()
        && on_disk.read_tensor(tensor, offset, &mut in_file).is_ok()
        && in_engine != in_file
}

/// Collects all texts in the engine's memory that end like the name of a model file.
#[derive(Default)]
struct TextScan {
    /// Sorted, so that the result doesn't change if there are too many files to read all of them.
    found: BTreeSet<Vec<u8>>,
    /// Number of texts so far, including equal ones.
    occurrences: usize,
}

impl Scan for TextScan {
    fn overlap_bytes(&self) -> usize {
        MAX_PATH_BYTES
    }

    fn add_chunk(&mut self, chunk: &[u8]) {
        for text in texts(chunk).take(MAX_OCCURRENCES - self.occurrences) {
            self.occurrences += 1;
            if self.found.len() < MAX_TEXTS && !self.found.contains(&*text) {
                self.found.insert(text.into_owned());
            }
        }
    }
}

/// Returns the texts that end like the name of a model file. Every control character ends the
/// previous text, such as the zero after a string or a line break.
///
/// .NET stores strings in UTF-16, and the UTF-8 copy for llama.cpp is freed when the model is
/// loaded.
pub fn texts(bytes: &[u8]) -> impl Iterator<Item = Cow<'_, [u8]>> {
    let mut rest = bytes;
    // `skip_until` uses `memchr`, which is much faster than a comparison at every byte.
    let after_dots = iter::from_fn(move || {
        let skipped = rest.skip_until(b'.').ok()?;
        (skipped > 0).then_some(bytes.len() - rest.len())
    });
    after_dots.filter_map(|at| {
        let up_to = |end: usize| &bytes[end.saturating_sub(MAX_PATH_BYTES)..end];
        if bytes[at..].starts_with(EXTENSION) {
            let text = up_to(at + EXTENSION.len());
            let before = text.iter().rposition(u8::is_ascii_control);
            Some(Cow::Borrowed(&text[before.map_or(0, |at| at + 1)..]))
        } else if bytes[at..].starts_with(EXTENSION_IN_UTF_16) {
            let units = up_to(at + EXTENSION_IN_UTF_16.len()).as_rchunks().1;
            let units: Vec<u16> = units.iter().map(|unit| u16::from_le_bytes(*unit)).collect();
            let is_control =
                |unit: &u16| u8::try_from(*unit).is_ok_and(|one| one.is_ascii_control());
            let before = units.iter().rposition(is_control);
            let text = String::from_utf16_lossy(&units[before.map_or(0, |at| at + 1)..]);
            Some(Cow::Owned(text.into_bytes()))
        } else {
            None
        }
    })
}

/// Returns the paths that a text can end with: the whole text, or the rest from one of the last
/// slashes on. In a log message or in JSON, for example, there is something else before the path.
pub fn paths_in(text: &[u8]) -> impl Iterator<Item = &Path> {
    let slashes = (1..text.len()).rev().filter(|at| text[*at] == b'/');
    let starts: Vec<usize> = slashes.take(MAX_SLASHES).chain([0]).collect();
    let paths = starts.into_iter().rev().map(|start| &text[start..]);
    paths.map(|path| Path::new(OsStr::from_bytes(path)))
}

#[cfg(test)]
mod tests {
    use std::{env, fs, path::PathBuf, sync::atomic::AtomicBool};

    use super::*;
    use crate::{
        memory::{Address, Mappings},
        search::{CHUNK_BYTES, tests::searcher},
        system::FreshMemory,
    };

    /// A file that matches one buffer.
    fn matching(buffer: usize, found: usize, missing: usize) -> Match {
        Match {
            buffers: BTreeSet::from([buffer]),
            found,
            missing,
            has_other_version: false,
        }
    }

    #[test]
    fn only_the_best_match_for_a_buffer_is_loaded() {
        let other_version = Match {
            has_other_version: true,
            ..matching(0, 100, 1)
        };
        let cases: [(&[Match], &[bool]); 6] = [
            // Two models in the same engine.
            (&[matching(0, 100, 0), matching(1, 20, 0)], &[true, true]),
            (&[matching(0, 100, 0), matching(0, 100, 0)], &[false, false]),
            // The second file has one more tensor, which the engine hasn't loaded.
            (&[matching(0, 100, 0), matching(0, 100, 1)], &[true, false]),
            (&[matching(0, 100, 1), matching(0, 1, 0)], &[true, false]),
            (&[matching(0, 100, 10), other_version], &[false, false]),
            (&[matching(0, 0, 0)], &[false]),
        ];
        for (index, (matches, expected)) in cases.into_iter().enumerate() {
            let loaded = matches.iter().map(|one| one.is_loaded(matches));
            assert_eq!(loaded.collect::<Vec<_>>(), expected, "case {index}");
        }
    }

    /// Creates a model file, and returns its path and the weights of an engine that has loaded it
    /// into the memory of a GPU.
    fn loaded_file(name: &str) -> (PathBuf, Vec<Weight>) {
        let dir = env::current_exe().unwrap().with_file_name(name);
        fs::create_dir_all(&dir).unwrap();
        let file = tt_fixtures::routed(&dir, 6).unwrap().file;
        let on_disk = read(&file);
        let weights = on_disk.model.tensors().map(|(_, tensor)| Weight {
            name: tensor.name.clone(),
            ty: tensor.ty.0,
            size_bytes: tensor.range.len_bytes(),
            data: Address::NONE,
            memory: Some(Memory::GpuOffset),
            is_repacked: false,
            rows: 1,
            experts: 1,
            buffer: Address::NONE,
        });
        let weights = weights.collect();
        (file, weights)
    }

    fn read(file: &Path) -> ModelOnDisk {
        let mut models = Files::read_models(Process::current(), iter::once(file), &HashSet::new());
        models.remove(0)
    }

    /// With a GPU, the embedding table can be the only tensor that stays in RAM, and it can be the
    /// only difference between two quantizations.
    #[test]
    fn file_with_another_version_of_a_tensor_is_rejected() {
        let process = Process::current();
        let (file, weights) = loaded_file("model-search");
        let on_disk = &read(&file);
        let (table, others): (Vec<_>, Vec<_>) = weights
            .into_iter()
            .partition(|weight| weight.name == "token_embd.weight");
        let is_possible = |table: Option<Weight>| {
            let buffers = [table.into_iter().collect(), others.clone()];
            Match::new(process, &buffers, on_disk).is_possible()
        };
        let table = table.into_iter().next().unwrap();
        assert!(is_possible(Some(table.clone())));
        let ty = table.ty + 1;
        assert!(!is_possible(Some(Weight { ty, ..table })));
        // The engine can also ignore a tensor.
        assert!(is_possible(None));
    }

    #[test]
    fn model_is_not_found_if_there_was_no_time_to_compare_all_files() {
        let (file, weights) = loaded_file("model-search-time");
        let found = |max_duration| {
            let paths = iter::once(file.as_path());
            let (buffers, known) = ([weights.clone()], HashSet::new());
            loaded_models(Process::current(), &buffers, paths, &known, max_duration).len()
        };
        assert_eq!((found(Duration::MAX), found(Duration::ZERO)), (1, 0));
    }

    /// Otherwise the search could cause disk reads that are reported as those of the engine.
    #[test]
    fn known_model_is_not_read_again() {
        let (file, weights) = loaded_file("model-search-known");
        let known = KnownModels::new(iter::once(&read(&file)));
        let paths = iter::once(file.as_path());
        let process = Process::current();
        assert!(Files::read_models(process, paths, &known.files).is_empty());
        assert!(known.own(&weights));
        // The engine can have created a few tensors itself.
        let other = |weight: &Weight| Weight {
            name: format!("{}.lora_a", weight.name),
            ..weight.clone()
        };
        let with_others = [&weights[..], &[other(&weights[0]), other(&weights[1])]].concat();
        assert!(known.own(&with_others));
        // A draft model has the same names, but most of its tensors are smaller.
        let smaller = |weight: &Weight| Weight {
            size_bytes: weight.size_bytes / 2,
            ..weight.clone()
        };
        let mut draft_model: Vec<Weight> = weights.iter().map(smaller).collect();
        draft_model[0] = weights[0].clone();
        assert!(!known.own(&draft_model));
        assert!(!KnownModels::default().own(&weights));
    }

    /// Any user can run a process with such memory, and we scan all processes.
    #[test]
    fn number_of_checked_texts_and_paths_is_limited() {
        let (utf_8, utf_16) = (&b".gguf\0"[..], &b"\0.\0g\0g\0u\0f\0\0\0"[..]);
        for text in [utf_8, utf_16] {
            let mut scan = TextScan::default();
            // Many small chunks, because another test searches the memory of this process.
            let chunk = text.repeat(100);
            for _ in 0..MAX_OCCURRENCES / 100 {
                scan.add_chunk(&chunk);
            }
            scan.add_chunk(b"/models/a.gguf");
            assert_eq!(scan.found.len(), 1, "{:?}", scan.found);
        }
        let deep = [&b"/a".repeat(MAX_PATH_BYTES / 2)[..], b"/a.gguf"].concat();
        assert_eq!(paths_in(&deep).count(), 1 + MAX_SLASHES);
    }

    #[test]
    fn paths_are_recognized_in_other_text() {
        let long = [&[b'x'; 5000][..], b" /models/a.gguf"].concat();
        let cases: [(&[u8], &[&str]); 7] = [
            (b"\0/models/a.gguf\0/b", &["/models/a.gguf"]),
            (b"\x07models/a.gguf", &["models/a.gguf"]),
            (b"LLAMA_ARG_MODEL=/models/a.gguf\0", &["/models/a.gguf"]),
            (
                b"{\"model\":\"/my models/a.gguf\",\"draft\":\"/models/b.gguf\"}",
                &["/my models/a.gguf", "/models/b.gguf"],
            ),
            (
                b"loading\n/models/\xc3\xa4.gguf\n",
                &["/models/\u{e4}.gguf"],
            ),
            (b"/models/a.ggml\0a.ggu", &[]),
            (&long, &["/models/a.gguf"]),
        ];
        for (memory, expected) in cases {
            let texts: Vec<_> = texts(memory).collect();
            let found: Vec<&Path> = texts.iter().flat_map(|text| paths_in(text)).collect();
            let text = String::from_utf8_lossy(memory);
            for path in expected {
                assert!(found.contains(&Path::new(path)), "{text}: {found:?}");
            }
            assert_eq!(found.is_empty(), expected.is_empty(), "{text}: {found:?}");
        }
    }

    #[test]
    fn utf_16_path_is_found() {
        let path = "models/\u{e4}\u{4e2d}\u{1f600}.gguf";
        let units: Vec<u16> = path.encode_utf16().collect();
        let length = u32::try_from(units.len()).unwrap();
        // A string object of .NET: the address of its type, its length and the characters.
        let mut object = 0x7502_8c06_dd58_u64.to_le_bytes().to_vec();
        object.extend(length.to_le_bytes());
        object.extend(units.iter().flat_map(|unit| unit.to_le_bytes()));
        object.extend([0; 2]);
        assert_eq!(texts(&object).collect::<Vec<_>>(), [path.as_bytes()]);
    }

    #[test]
    fn path_on_a_chunk_boundary_is_found() {
        // This constant is in read-only memory, which isn't searched.
        const TEXT: &[u8] = b"/models/on-a-boundary.gguf";
        let mut memory = FreshMemory::new(2 * CHUNK_BYTES);
        // Only resident pages are read, and the first chunk starts at the first one.
        memory[..=CHUNK_BYTES].fill(1);
        memory[CHUNK_BYTES - TEXT.len() / 2..][..TEXT.len()].copy_from_slice(TEXT);
        let cancelled = AtomicBool::new(false);
        let searcher = searcher(&cancelled);
        let mut scan = TextScan::default();
        // The memory of other tests can contain more texts than the scan looks at.
        let start = memory.as_ptr().addr();
        let end = start + memory.len();
        let maps = Mappings::parse(&format!("{start:x}-{end:x} rw-p 00000000 00:00 0 \n"));
        searcher.read_memory(&maps, &mut scan);
        assert!(scan.found.contains(TEXT));
    }
}
