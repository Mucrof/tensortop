//! Opens a model: one GGUF file, or all parts of a split one.

use std::ffi::OsString;
use std::fs::File;
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::path::{Path, PathBuf};

use crate::error::shown;
use crate::header::{self, Header, check_count};
use crate::input::unreadable;
use crate::title::title;
use crate::{Error, FileNo, Model, ModelFile, Table, TableEntry};

/// Reads the header of a model file, and of its other parts when the model is split. Any part can
/// be named, and the others have to lie beside it.
pub fn open(path: &Path) -> Result<Model, Error> {
    let part = Part::read(path)?;
    let count = part.header.settings.number("split.count")?.unwrap_or(1);
    let table = if count > 1 {
        let no = part.header.settings.number("split.no")?.unwrap_or(0);
        let names = Names::of(path, no, count)?;
        let mut parts = Vec::new();
        for no in 0..count {
            parts.push(names.read(no)?);
        }
        join(parts, names.stem())?
    } else {
        let name = part.file.name.clone();
        join(vec![part], name)?
    };
    Model::new(table)
}

/// One file with its header.
struct Part {
    file: ModelFile,
    header: Header,
}

impl Part {
    fn read(path: &Path) -> Result<Part, Error> {
        // This comes before opening it: a pipe would wait for somebody who writes, and a device
        // can do something when it is opened.
        let about = std::fs::metadata(path).map_err(|why| unreadable(&why))?;
        if !about.is_file() {
            return Err(Error::new("it is no ordinary file"));
        }
        let file = File::open(path).map_err(|why| unreadable(&why))?;
        let about = file.metadata().map_err(|why| unreadable(&why))?;
        let header = header::read(file, about.len())?;
        let name = path.file_name().unwrap_or_default();
        Ok(Part {
            file: ModelFile {
                name: name.to_string_lossy().into_owned(),
                size_bytes: about.len(),
            },
            header,
        })
    }
}

/// The names of all parts of a split model.
struct Names<'a> {
    /// A path in the directory that holds them.
    beside: &'a Path,
    /// What the names begin with.
    stem: Vec<u8>,
    count: u64,
}

impl<'a> Names<'a> {
    /// The names, after that of the part with this number, which counts from 0.
    fn of(path: &'a Path, no: u64, count: u64) -> Result<Names<'a>, Error> {
        if no >= count {
            return Err(Error::new(format!(
                "it says that it is part {} of {count}",
                no.saturating_add(1)
            )));
        }
        let ending = ending(no, count);
        let name = path.file_name().unwrap_or_default().as_bytes();
        let stem = name.strip_suffix(ending.as_bytes()).ok_or_else(|| {
            Error::new(format!(
                "it is one part of a model, and the others can only be found when its name ends in {ending}"
            ))
        })?;
        Ok(Names {
            beside: path,
            stem: stem.to_vec(),
            count,
        })
    }

    fn stem(&self) -> String {
        String::from_utf8_lossy(&self.stem).into_owned()
    }

    fn path(&self, no: u64) -> PathBuf {
        let mut name = OsString::from_vec(self.stem.clone());
        name.push(ending(no, self.count));
        self.beside.with_file_name(name)
    }

    fn read(&self, no: u64) -> Result<Part, Error> {
        let path = self.path(no);
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let name = shown(&name);
        if path.try_exists().is_ok_and(|exists| !exists) {
            return Err(Error::new(format!("its part {name} is missing")));
        }
        let wrong = |why: Error| Error::new(format!("its part {name} cannot be used: {why}"));
        let part = Part::read(&path).map_err(wrong)?;
        let settings = &part.header.settings;
        if settings.number("split.no").map_err(wrong)? != Some(no)
            || settings.number("split.count").map_err(wrong)? != Some(self.count)
        {
            return Err(Error::new(format!(
                "its part {name} says that it is another part, or belongs to another model"
            )));
        }
        Ok(part)
    }
}

/// How the name of a part ends. The numbers in the names count from 1.
// ENGINE(llama.cpp b13710): src/llama.cpp llama_split_path
fn ending(no: u64, count: u64) -> String {
    format!("-{:05}-of-{count:05}.gguf", no.saturating_add(1))
}

/// One table for all parts. Only the first part has the settings of the model.
fn join(parts: Vec<Part>, name_of_files: String) -> Result<Table, Error> {
    let Some(first) = parts.first() else {
        return Err(Error::new("it has no parts"));
    };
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
        None => name_of_files,
    };
    let stated = settings.number("split.tensors.count")?;
    let mut files = Vec::new();
    let mut entries = Vec::new();
    for (file, part) in (0..).map(FileNo).zip(parts) {
        files.push(part.file);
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
    Ok(Table {
        name,
        architecture,
        files,
        entries,
        experts_used,
        value_experts_used,
    })
}
