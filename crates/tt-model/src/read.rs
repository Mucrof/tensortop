//! Opens a model: one GGUF file, or all parts of a split one.

use std::ffi::{OsStr, OsString};
use std::fs::File;
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::path::Path;

use crate::error::shown;
use crate::header::{self, Header, check_count};
use crate::input::unreadable;
use crate::title::title;
use crate::{Error, FileNo, Model, ModelFile, Table, TableEntry};

/// Reads the header of a model file, and of its other parts when the model is split. Any part can
/// be named, and the others have to lie beside it.
pub fn open(path: &Path) -> Result<Model, Error> {
    let part = read(path)?;
    let mut parts = Vec::new();
    for no in (0..part.count).filter(|no| *no != part.no) {
        parts.push(part.read_other(no, path)?);
    }
    parts.push(part);
    join(parts)
}

fn read(path: &Path) -> Result<Part, Error> {
    // This comes before opening it: a pipe would wait for somebody who writes, and a device can do
    // something when it is opened.
    let about = std::fs::metadata(path).map_err(|why| unreadable(&why))?;
    if !about.is_file() {
        return Err(Error::new("it is no ordinary file"));
    }
    let file = File::open(path).map_err(|why| unreadable(&why))?;
    Part::read(path.file_name().unwrap_or_default(), &file)
}

/// One file of a model whose header was read: the whole model, or a part of a split one. A part says
/// itself which one it is, so its name can be anything.
pub struct Part {
    name: OsString,
    size_bytes: u64,
    header: Header,
    no: u64,
    count: u64,
    total_tensors: Option<u64>,
}

impl Part {
    /// Reads the header of an open file. `name` is what the file is called, without its directory.
    pub fn read(name: &OsStr, file: &File) -> Result<Part, Error> {
        let about = file.metadata().map_err(|why| unreadable(&why))?;
        let header = header::read(file, about.len())?;
        let number = |key| header.settings.number(key);
        let count = number("split.count")?.unwrap_or(1).max(1);
        let no = match count {
            1 => 0,
            _ => number("split.no")?.unwrap_or(0),
        };
        if no >= count {
            return Err(Error::new(format!(
                "it says that it is part {} of {count}",
                no.saturating_add(1)
            )));
        }
        Ok(Part {
            name: name.to_owned(),
            size_bytes: about.len(),
            no,
            count,
            total_tensors: number("split.tensors.count")?,
            header,
        })
    }

    /// Which part it is, counted from 0.
    pub fn no(&self) -> u64 {
        self.no
    }

    /// How many parts the model has.
    pub fn count(&self) -> u64 {
        self.count
    }

    /// How many tensors all parts have together. None when this one does not say it.
    pub fn total_tensors(&self) -> Option<u64> {
        self.total_tensors
    }

    pub fn size_bytes(&self) -> u64 {
        self.size_bytes
    }

    /// Whether it is an adapter, or a vector that steers a model. Such a file changes how a model
    /// computes, and is none itself.
    // ENGINE(llama.cpp b13710): src/llama-adapter.cpp llama_adapter_lora_init_impl,
    // tools/cvector-generator/cvector-generator.cpp export_gguf
    pub fn is_adapter(&self) -> bool {
        let says = |key, what| self.header.settings.text(key) == Ok(Some(what));
        says("general.type", "adapter") || says("general.architecture", "controlvector")
    }

    /// What the part with this number is called. None when this one does not have the usual name, from
    /// which that of the others follows.
    pub fn name_of(&self, no: u64) -> Option<OsString> {
        let mut name = self.stem()?.to_vec();
        name.extend(ending(no, self.count).into_bytes());
        Some(OsString::from_vec(name))
    }

    /// What the names of all parts begin with.
    fn stem(&self) -> Option<&[u8]> {
        let ending = ending(self.no, self.count);
        self.name.as_bytes().strip_suffix(ending.as_bytes())
    }

    /// The part with this number, from the directory in which this one lies at `path`.
    fn read_other(&self, no: u64, path: &Path) -> Result<Part, Error> {
        let name = self.name_of(no).ok_or_else(|| {
            let ending = ending(self.no, self.count);
            Error::new(format!(
                "it is one part of a model, and the others can only be found when its name ends in {ending}"
            ))
        })?;
        let path = path.with_file_name(&name);
        let name = shown(&name.to_string_lossy());
        if path.try_exists().is_ok_and(|exists| !exists) {
            return Err(Error::new(format!("its part {name} is missing")));
        }
        let other = read(&path)
            .map_err(|why| Error::new(format!("its part {name} cannot be used: {why}")))?;
        if (other.no, other.count) != (no, self.count) {
            return Err(Error::new(format!(
                "its part {name} says that it is another part, or belongs to another model"
            )));
        }
        Ok(other)
    }
}

/// How the name of a part ends. The numbers in the names count from 1.
// ENGINE(llama.cpp b13710): src/llama.cpp llama_split_path
fn ending(no: u64, count: u64) -> String {
    format!("-{:05}-of-{count:05}.gguf", no.saturating_add(1))
}

/// Makes a model of its parts, which can come in any order. Only the first part has the settings of
/// the model.
pub fn join(mut parts: Vec<Part>) -> Result<Model, Error> {
    parts.sort_by_key(|part| part.no);
    let Some(first) = parts.first() else {
        return Err(Error::new("it has no parts"));
    };
    let is_whole = (0..first.count).eq(parts.iter().map(|part| part.no));
    if !is_whole || parts.iter().any(|part| part.count != first.count) {
        return Err(Error::new("its parts do not make up one model"));
    }
    let settings = &first.header.settings;
    let architecture = settings
        .text("general.architecture")?
        .unwrap_or_default()
        .to_owned();
    let used = |setting: &str| {
        let key = format!("{architecture}.{setting}");
        let used = settings.numbers(&key)?.iter();
        used.map(|used| u32::try_from(*used))
            .collect::<Result<Vec<u32>, _>>()
            .map_err(|_| Error::new(format!("its setting {} is absurd", shown(&key))))
    };
    let experts_used = used("expert_used_count")?;
    let value_experts_used = used("attention.value_expert_used_count")?;
    let name = match settings.text("general.name")? {
        Some(name) => title(name, settings.number("general.file_type")?),
        None => {
            // What the names of several files share stands for the model.
            let shared = first.stem().filter(|_| first.count > 1);
            let name = shared.unwrap_or(first.name.as_bytes());
            String::from_utf8_lossy(name).into_owned()
        }
    };
    let stated = first.total_tensors;
    let mut files = Vec::new();
    let mut entries = Vec::new();
    for (file, part) in (0..).map(FileNo).zip(parts) {
        files.push(ModelFile {
            name: part.name.to_string_lossy().into_owned(),
            size_bytes: part.size_bytes,
        });
        let tensors = part.header.tensors.into_iter();
        entries.extend(tensors.map(|entry| TableEntry { file, ..entry }));
    }
    let found = u64::try_from(entries.len()).unwrap_or(u64::MAX);
    check_count(found)?;
    if let Some(stated) = stated
        && stated != found
        && files.len() > 1
    {
        return Err(Error::new(format!(
            "its parts hold {found} tensors together, and the first part speaks of {stated}"
        )));
    }
    Model::new(Table {
        name,
        architecture,
        files,
        entries,
        experts_used,
        value_experts_used,
    })
}
