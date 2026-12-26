//! Finds the model files of an engine: first what it has mapped or open, then what its command line
//! names. A path is looked up as the engine sees it, because it can live in a container.

use std::{
    collections::HashSet,
    fs::{self, File},
    io::{self, Read},
    path::{Path, PathBuf},
};

use tt_model::Model;

use crate::{
    memory::{FileId, Mapping, Mappings, Process},
    system,
};

/// A model on the disk.
pub struct OnDisk {
    /// As the engine sees it.
    pub path: PathBuf,
    pub model: Model,
    /// Each of its files, as the lists of mappings name it.
    ids: Vec<FileId>,
}

impl OnDisk {
    /// Which of its files lies here, by its place among the files of the model.
    pub fn file_at(&self, mapping: &Mapping) -> Option<usize> {
        let id = mapping.file.as_ref()?;
        self.ids.iter().position(|own| own == id)
    }

    /// `path` leads there from here.
    fn open(path: &Path, seen_as: PathBuf) -> Result<OnDisk, String> {
        let model = tt_model::open(path).map_err(|why| why.to_string())?;
        let id = |name: &str| id_of(&File::open(path.with_file_name(name))?);
        let ids: io::Result<Vec<FileId>> = model.files().iter().map(|f| id(&f.name)).collect();
        Ok(OnDisk {
            path: seen_as,
            model,
            ids: ids.map_err(|why| why.to_string())?,
        })
    }

    /// The same for a file that is deleted or covered by another one, and to which only this link
    /// still leads. The other parts of a split model cannot be found from there.
    fn open_link(link: &Path, seen_as: PathBuf) -> Result<OnDisk, String> {
        let model = tt_model::open(link).map_err(|why| why.to_string())?;
        let id = File::open(link)
            .and_then(|f| id_of(&f))
            .map_err(|why| why.to_string())?;
        let mut table = model.table().clone();
        if let ([file], Some(name)) = (table.files.as_mut_slice(), seen_as.file_name()) {
            file.name = name.to_string_lossy().into_owned();
        }
        let model = Model::new(table).map_err(|why| why.to_string())?;
        Ok(OnDisk {
            path: seen_as,
            model,
            ids: vec![id],
        })
    }
}

/// The name of a file as the kernel writes it into the lists of mappings. `stat` can name another
/// device for the same file, so the file is mapped here and looked up in our own list.
fn id_of(file: &File) -> io::Result<FileId> {
    let mapped = system::Mapped::new(file, 1)?;
    let maps = fs::read_to_string("/proc/self/maps").map(|text| Mappings::parse(&text))?;
    let mapping = maps.at(mapped.address()).and_then(|m| m.file.clone());
    mapping.ok_or_else(|| io::ErrorKind::NotFound.into())
}

/// Whether this is an ordinary file that begins like a model. It is opened only when it is
/// ordinary: a pipe would hold us up for ever, and a device can do something when it is opened.
fn is_model(path: &Path) -> bool {
    let start = || -> io::Result<[u8; 4]> {
        let mut start = [0; 4];
        if fs::metadata(path)?.is_file() {
            File::open(path)?.read_exact(&mut start)?;
        }
        Ok(start)
    };
    start().is_ok_and(|start| start == *b"GGUF")
}

/// The model files of one engine.
pub struct Files {
    process: Process,
    /// What was looked at, model or not.
    seen: HashSet<PathBuf>,
    pub found: Vec<OnDisk>,
}

impl Files {
    /// `named` are files that the user names. They come first.
    pub fn new(process: Process, named: &[PathBuf]) -> Result<Files, String> {
        let mut files = Files {
            process,
            seen: HashSet::new(),
            found: Vec::new(),
        };
        for path in named {
            let own = OnDisk::open(path, path.clone());
            files
                .found
                .push(own.map_err(|why| format!("{}: {why}", path.display()))?);
        }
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
    }

    /// Takes this file when it is a model. `link` leads to it also when its path does not.
    fn consider(&mut self, path: &Path, link: Option<PathBuf>) {
        if !self.seen.insert(path.to_path_buf()) {
            return;
        }
        let there = match path.strip_prefix("/") {
            Ok(path) => self.process.file("root").join(path),
            Err(_) => self.process.file("cwd").join(path),
        };
        let by_link = link.filter(|link| is_model(link));
        let id = by_link
            .as_ref()
            .and_then(|link| id_of(&File::open(link).ok()?).ok());
        let known = |on_disk: &OnDisk| id.as_ref().is_some_and(|id| on_disk.ids.contains(id));
        if self.found.iter().any(known) {
            return;
        }
        // A file under the same path can be a newer one.
        let by_path = is_model(&there).then(|| OnDisk::open(&there, path.to_path_buf()).ok());
        let by_path = by_path
            .flatten()
            .filter(|on_disk| id.is_none() || known(on_disk));
        let found = by_path.or_else(|| OnDisk::open_link(&by_link?, path.to_path_buf()).ok());
        if let Some(found) = found
            && !self.found.iter().any(|other| other.ids == found.ids)
        {
            self.found.push(found);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_has_the_name_that_the_mappings_give_it() {
        let own = std::env::current_exe().unwrap();
        let maps = Process::own().mappings().unwrap();
        let mapped = maps.iter().find(|m| Path::new(&m.path) == own).unwrap();
        assert_eq!(id_of(&File::open(&own).unwrap()).ok(), mapped.file);
        assert!(!is_model(&own) && !is_model(Path::new("/dev/zero")));
    }
}
