//! Opens a model: a single GGUF file, all parts of a split model, or a model inside a llamafile.

use std::ffi::{OsStr, OsString};
use std::fs::File;
use std::io::{Seek, SeekFrom};
use std::ops::Range;
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::path::Path;

use crate::error::escape_name;
use crate::header::{self, Header, check_count};
use crate::input::read_error;
use crate::ollama::ENCODER;
use crate::title::title;
use crate::zip::{Compression, Member, is_llamafile, members};
use crate::{Error, FileIndex, Model, ModelFile, TableEntry, TensorTable};

/// Opens a model. If it is split, `path` can be any of its parts, and the others have to be in the
/// same directory. If it's a llamafile with several models, this returns the first one that isn't an
/// encoder for images or audio.
pub fn open(path: &Path) -> Result<Model, Error> {
    let part = read_part(path)?;
    let mut parts = Vec::new();
    for number in (0..part.count).filter(|number| *number != part.index) {
        parts.push(part.read_other(number, path)?);
    }
    parts.push(part);
    join_parts(parts)
}

fn read_part(path: &Path) -> Result<Part, Error> {
    // Check the type before opening the file: opening a FIFO blocks until there is a writer, and
    // opening a device can have side effects.
    let metadata = std::fs::metadata(path).map_err(|error| read_error(&error))?;
    if !metadata.is_file() {
        return Err(Error::new("not a regular file"));
    }
    let file = File::open(path).map_err(|error| read_error(&error))?;
    let mut encoder = None;
    for data in GgufData::find(path.file_name().unwrap_or_default(), &file)? {
        let part = Part::read(&data, &file)?;
        if part.header.metadata.text("general.architecture") != Ok(Some(ENCODER)) {
            return Ok(part);
        }
        encoder.get_or_insert(part);
    }
    encoder.ok_or_else(|| Error::new("this llamafile contains no model"))
}

/// A GGUF file, which can be inside a llamafile.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct GgufData {
    /// File name without the directory.
    pub name: OsString,
    /// Where it is in the file on disk.
    pub bytes: Range<u64>,
}

/// Maximum number of models to read from a llamafile. Usually there is one, or a model and its
/// encoder for images.
const MAX_MODELS: usize = 16;

impl GgufData {
    /// The whole file, without a check that it's a GGUF file. `name` is its name without the
    /// directory.
    pub(crate) fn whole(name: &OsStr, file: &File) -> Result<GgufData, Error> {
        let metadata = file.metadata().map_err(|error| read_error(&error))?;
        let (name, bytes) = (name.to_owned(), 0..metadata.len());
        Ok(GgufData { name, bytes })
    }

    /// Returns the models in an open file. This is the whole file, whatever it contains, unless it's
    /// a llamafile. That can contain several models, or none. `name` is the name of the open file
    /// without the directory.
    pub fn find(name: &OsStr, file: &File) -> Result<Vec<GgufData>, Error> {
        if !is_llamafile(file)? {
            return Ok(vec![GgufData::whole(name, file)?]);
        }
        // An engine can't map a compressed model. The extension is also how a llamafile finds the
        // model in another one.
        // ENGINE(llamafile 0.10.7): llamafile/llamafile.c llamafile_open_zip
        let is_model = |member: &Member| {
            let extension = Path::new(&member.name).extension();
            member.compression == Compression::None
                && extension.is_some_and(|extension| extension.eq_ignore_ascii_case("gguf"))
        };
        let members = members(file)?;
        let models = members.iter().filter(|member| is_model(member));
        let data = |member: &Member| {
            let name = Path::new(&member.name).file_name().unwrap_or_default();
            let (name, bytes) = (name.to_owned(), member.data(file)?);
            Ok(GgufData { name, bytes })
        };
        models.take(MAX_MODELS).map(data).collect()
    }

    /// Sets the position of the file to the start of the model. Returns its size.
    pub(crate) fn seek(&self, mut file: &File) -> Result<u64, Error> {
        let start = SeekFrom::Start(self.bytes.start);
        file.seek(start).map_err(|error| read_error(&error))?;
        Ok(self.bytes.end.saturating_sub(self.bytes.start))
    }
}

/// A model file whose header has been read: a complete model, or one part of a split model. The
/// part number comes from the metadata, so the file can have any name.
pub struct Part {
    name: OsString,
    /// Where it is in the file on disk. The tensors have offsets in the same file.
    bytes: Range<u64>,
    header: Header,
    index: u64,
    count: u64,
    total_tensors: Option<u64>,
}

impl Part {
    /// Reads the header of a model in an open file.
    pub fn read(data: &GgufData, file: &File) -> Result<Part, Error> {
        let size_bytes = data.seek(file)?;
        let mut header = header::read(file, size_bytes)?;
        for tensor in &mut header.tensors {
            tensor.offset_bytes = tensor.offset_bytes.saturating_add(data.bytes.start);
        }
        let number = |key| header.metadata.number(key);
        let count = number("split.count")?.unwrap_or(1).max(1);
        let index = match count {
            1 => 0,
            _ => number("split.no")?.unwrap_or(0),
        };
        if index >= count {
            return Err(Error::new(format!(
                "invalid part number {} of {count}",
                index.saturating_add(1)
            )));
        }
        if count > 1 && data.bytes.start > 0 {
            return Err(Error::new("split models in a llamafile aren't supported"));
        }
        Ok(Part {
            name: data.name.clone(),
            bytes: data.bytes.clone(),
            index,
            count,
            total_tensors: number("split.tensors.count")?,
            header,
        })
    }

    /// Part number, starting at 0.
    pub fn index(&self) -> u64 {
        self.index
    }

    /// Number of parts of the model.
    pub fn count(&self) -> u64 {
        self.count
    }

    /// Number of tensors in all parts together. `None` if this part doesn't specify it.
    pub fn total_tensors(&self) -> Option<u64> {
        self.total_tensors
    }

    /// Whether this file has the same size and the same tensors as one file of a model.
    pub fn matches(&self, table: &TensorTable, file: FileIndex) -> bool {
        let index = usize::try_from(file.0).unwrap_or(usize::MAX);
        let is_same_part = |known: &ModelFile| (known.model_start..known.size_bytes) == self.bytes;
        let known = table.entries.iter().filter(|entry| entry.file == file);
        let own = self.header.tensors.iter().cloned();
        table.files.get(index).is_some_and(is_same_part)
            && own
                .map(|entry| TableEntry { file, ..entry })
                .eq(known.cloned())
    }

    /// Returns whether this is a LoRA adapter or a control vector. These modify a model, but they
    /// are not a model themselves.
    // ENGINE(llama.cpp b13710): src/llama-adapter.cpp llama_adapter_lora_init_impl,
    // tools/cvector-generator/cvector-generator.cpp export_gguf
    pub fn is_adapter(&self) -> bool {
        let is = |key, value| self.header.metadata.text(key) == Ok(Some(value));
        is("general.type", "adapter") || is("general.architecture", "controlvector")
    }

    /// Returns the file name of part `number`. `None` if the name of this part doesn't have the
    /// usual form, `NAME-00001-of-00003.gguf`, from which the other names are derived.
    pub fn name_of(&self, number: u64) -> Option<OsString> {
        let mut name = self.base_name()?.to_vec();
        name.extend(file_suffix(number, self.count).into_bytes());
        Some(OsString::from_vec(name))
    }

    /// Returns the beginning of the file name, which is the same for all parts.
    fn base_name(&self) -> Option<&[u8]> {
        let ending = file_suffix(self.index, self.count);
        self.name.as_bytes().strip_suffix(ending.as_bytes())
    }

    /// Reads part `number` from the same directory. `path` is the path of this part.
    fn read_other(&self, number: u64, path: &Path) -> Result<Part, Error> {
        let name = self.name_of(number).ok_or_else(|| {
            let ending = file_suffix(self.index, self.count);
            Error::new(format!(
                "it is one part of a split model, and the others can only be found if its name ends with {ending}"
            ))
        })?;
        let path = path.with_file_name(&name);
        let name = escape_name(&name.to_string_lossy());
        if path.try_exists().is_ok_and(|exists| !exists) {
            return Err(Error::new(format!("part {name} is missing")));
        }
        let other = read_part(&path)
            .map_err(|error| Error::new(format!("cannot use part {name}: {error}")))?;
        if (other.index, other.count) != (number, self.count) {
            return Err(Error::new(format!(
                "{name} is a different part or belongs to another model"
            )));
        }
        Ok(other)
    }
}

/// Returns how the file name of part `number` ends. `number` starts at 0, the numbers in file names
/// at 1.
// ENGINE(llama.cpp b13710): src/llama.cpp llama_split_path
fn file_suffix(number: u64, count: u64) -> String {
    format!("-{:05}-of-{count:05}.gguf", number.saturating_add(1))
}

/// Builds a model from its parts, which can be in any order. Only the first part contains the
/// metadata of the model.
pub fn join_parts(mut parts: Vec<Part>) -> Result<Model, Error> {
    parts.sort_by_key(|part| part.index);
    let Some(first) = parts.first() else {
        return Err(Error::new("there are no parts"));
    };
    let is_whole = (0..first.count).eq(parts.iter().map(|part| part.index));
    if !is_whole || parts.iter().any(|part| part.count != first.count) {
        return Err(Error::new("the parts do not form a complete model"));
    }
    let metadata = &first.header.metadata;
    let architecture = metadata
        .text("general.architecture")?
        .unwrap_or_default()
        .to_owned();
    let used = |suffix: &str| {
        let key = format!("{architecture}.{suffix}");
        let used = metadata.numbers(&key)?.iter();
        used.map(|used| u32::try_from(*used))
            .collect::<Result<Vec<u32>, _>>()
            .map_err(|_| Error::new(format!("metadata key {} is too large", escape_name(&key))))
    };
    let experts_used = used("expert_used_count")?;
    let value_experts_used = used("attention.value_expert_used_count")?;
    let name = match metadata.text("general.name")? {
        Some(name) => title(name, metadata.number("general.file_type")?),
        None => {
            // The metadata has no name, so use the file name, without the ending of a split part.
            let shared = first.base_name().filter(|_| first.count > 1);
            let name = shared.unwrap_or(first.name.as_bytes());
            String::from_utf8_lossy(name).into_owned()
        }
    };
    let specified = first.total_tensors;
    let mut files = Vec::new();
    let mut entries = Vec::new();
    for (file, part) in (0..).map(FileIndex).zip(parts) {
        files.push(ModelFile {
            name: part.name.to_string_lossy().into_owned(),
            size_bytes: part.bytes.end,
            model_start: part.bytes.start,
        });
        let tensors = part.header.tensors.into_iter();
        entries.extend(tensors.map(|entry| TableEntry { file, ..entry }));
    }
    let found = u64::try_from(entries.len()).unwrap_or(u64::MAX);
    check_count(found)?;
    if let Some(specified) = specified
        && specified != found
        && files.len() > 1
    {
        return Err(Error::new(format!(
            "the parts have {found} tensors in total, but the first part says {specified}"
        )));
    }
    Model::new(TensorTable {
        name,
        architecture,
        files,
        entries,
        experts_used,
        value_experts_used,
    })
}
