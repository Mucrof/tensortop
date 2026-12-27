//! Looks into a process, and understands the engine in it before anything is attached.

use std::{
    fs::{self, File},
    io,
    path::PathBuf,
};

use tt_model::Words;
use tt_session::Start;

use crate::{
    Error, about,
    files::Files,
    ggml::{self, Layout},
    image::{Image, images, look_into_program},
    memory::{Address, Mappings, Process},
    place::{self, Place},
    system,
};

/// Computes a work list. Every pass goes through it.
pub const COMPUTE: &str = "ggml_backend_sched_graph_compute_async";
/// Resets a scheduler, before a new list is written.
const RESET: &str = "ggml_backend_sched_reset";
/// Looks up rows of a table, and the weights of the experts that a token uses. It lies in the
/// library for the processor.
/// ENGINE(llama.cpp b13710): ggml/src/ggml-cpu/ops.h
pub const LOOK_UP: &str = "ggml_compute_forward_get_rows";

/// Where the probes go that are there from the start.
pub struct Places {
    pub compute: Place,
    pub reset: Place,
    /// None when the engine does not have the function.
    pub look_up: Option<Place>,
}

/// Whether we lack the right to read this memory. An ordinary user sees what their own processes have
/// mapped, but on many systems not what stands there. The kernel looks at this right first, so any
/// address will do.
/// KERNEL(7.0, 7.4): mm/process_vm_access.c process_vm_rw_core
pub fn is_closed(process: Process) -> bool {
    let read = process.read::<1>(Address::NONE);
    read.is_err_and(|why| why.kind() == io::ErrorKind::PermissionDenied)
}

/// An engine that is understood and can be followed.
pub struct Engine {
    pub(crate) process: Process,
    /// Becomes readable when the process ends.
    pub(crate) end: File,
    pub(crate) layout: Layout,
    pub(crate) places: Places,
    pub(crate) files: Files,
    /// Whether it is followed which experts are used.
    pub(crate) experts: bool,
    /// The words of each model, for a model that has them. Empty unless somebody has asked for the
    /// text.
    pub(crate) words: Vec<Option<Words>>,
    library: String,
}

fn failed(what: &str) -> impl Fn(io::Error) -> Error {
    move |why| match why.kind() {
        io::ErrorKind::PermissionDenied => Error::NeedsRoot,
        io::ErrorKind::NotFound => Error::Gone,
        _ if why.raw_os_error() == Some(libc::ESRCH) => Error::Gone,
        _ => Error::System(format!("{what}: {why}")),
    }
}

fn function(process: Process, image: &Image, name: &str) -> Option<Address> {
    image.function(process, name).ok().flatten()
}

/// What holds an engine, with the addresses of both functions that it cannot lack. A library that was
/// put in front of the engine can export one of them as well, but not both.
fn engines(process: Process, images: &[Image]) -> Vec<(&Image, Address, Address)> {
    let function = |image, name| function(process, image, name);
    let engine = |image| Some((image, function(image, COMPUTE)?, function(image, RESET)?));
    images.iter().filter_map(engine).collect()
}

impl Engine {
    /// `models` are files that the user names, for an engine that shows none.
    pub fn open(pid: u32, models: &[PathBuf]) -> Result<Engine, Error> {
        let process = Process(i32::try_from(pid).map_err(|_| Error::Gone)?);
        let end = system::end_of(process.0).map_err(failed("waiting for its end"))?;
        let maps = process.mappings().map_err(failed("its memory"))?;
        if maps.is_empty() {
            // The memory of a process goes with its first thread. The threads of the kernel have none
            // either, nor does a process that has ended and still stands in the list.
            // KERNEL(7.0, 7.4): fs/proc/base.c proc_mem_open
            let threads = fs::read_dir(process.file("task")).map_or(0, Iterator::count);
            return Err(if threads > 1 {
                Error::FirstThreadEnded
            } else {
                Error::NoEngine
            });
        }
        // Asked first and only once, because the kernel writes every refusal into its log.
        if is_closed(process) {
            return Err(Error::NeedsRoot);
        }
        let (mut images, left_out) = images(process, &maps);
        if engines(process, &images).is_empty() {
            // One that cannot be read has no engine that we could follow.
            let _ = look_into_program(process, &mut images, "ggml_");
        }
        let (library, compute, reset) = match engines(process, &images).as_slice() {
            [] => return Err(left_out.map_or(Error::NoEngine, Error::System)),
            [one] => *one,
            several => return Err(Error::SeveralEngines(several.len())),
        };
        let layout = ggml::compare(process, library).map_err(Error::UnknownLayout)?;
        if let Some(mapping) = maps.at(compute) {
            // Only root can follow the link to its file, and without that there is no probe.
            // KERNEL(7.0, 7.4): fs/proc/base.c proc_map_files_get_link
            let link = format!("map_files/{:x}-{:x}", mapping.start.0, mapping.end.0);
            fs::metadata(process.file(&link)).map_err(failed("the link to its library"))?;
        }
        let look_ups: Vec<Address> = images
            .iter()
            .filter_map(|i| function(process, i, LOOK_UP))
            .collect();
        let place = |at| place::of_function(process, &maps, at).map_err(Error::NoPlace);
        let look_up = match look_ups.as_slice() {
            [one] => Some(place(*one)?),
            _ => None,
        };
        let places = Places {
            compute: place(compute)?,
            reset: place(reset)?,
            look_up,
        };
        let files = Engine::files(process, &maps, models)?;
        let library = library.path.clone();
        Ok(Engine {
            process,
            end,
            layout,
            places,
            files,
            experts: true,
            words: Vec::new(),
            library,
        })
    }

    /// Does not look which experts are used. That needs a probe which every thread of the engine
    /// passes in every layer, and it is the dearest part of following an engine.
    #[must_use]
    pub fn without_experts(self) -> Engine {
        Engine {
            experts: false,
            ..self
        }
    }

    /// Also sees which words go into each pass. They are what somebody writes and reads, so they have
    /// to be asked for. One model with words is enough: that for the pictures has none.
    pub fn with_text(self) -> Result<Engine, Error> {
        let (mut words, mut why_not) = (Vec::new(), None);
        for model in &self.files.found {
            let of_model = model.words();
            why_not = why_not.or(of_model.as_ref().err().cloned());
            words.push(of_model.ok());
        }
        match why_not {
            Some(why) if words.iter().all(Option::is_none) => Err(Error::NoWords(why)),
            _ => Ok(Engine { words, ..self }),
        }
    }

    fn files(process: Process, maps: &Mappings, models: &[PathBuf]) -> Result<Files, Error> {
        let mut files = Files::new(process, models).map_err(Error::BadModel)?;
        files.look(maps);
        match files.why_not() {
            Some(why) => Err(Error::BadModel(why)),
            None if files.found.is_empty() => Err(Error::NoModel),
            None => Ok(files),
        }
    }

    /// The model files that were found, as the engine sees them, and their sizes.
    pub fn models(&self) -> impl Iterator<Item = (&std::path::Path, u64)> {
        self.files
            .found
            .iter()
            .map(|f| (f.path.as_path(), f.model.size_bytes()))
    }

    /// What is known before anything is observed, without the sources.
    pub(crate) fn start(&self) -> Result<Start, Error> {
        let page = system::page_bytes().and_then(tt_model::PageSize::new);
        Ok(Start {
            version: env!("CARGO_PKG_VERSION").to_owned(),
            date: system::date(),
            made_up: false,
            page: page
                .ok_or_else(|| Error::System("the size of a page is not known".to_owned()))?,
            machine: about::machine(),
            target: about::target(self.process),
            engine: Some(about::engine(
                self.process,
                &self.library,
                self.layout.version.clone(),
            )),
            sources: Vec::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::{env, os::unix::process::parent_id, process::Command, thread, time::Duration};

    use tt_fixtures::{Server, routed};

    use super::*;

    fn why_not(pid: u32) -> Option<Error> {
        Engine::open(pid, &[]).err()
    }

    #[test]
    fn a_process_that_has_ended_is_no_engine() {
        // It stays in the list of processes until somebody asks how it has ended.
        let mut ended = Command::new("true").spawn().unwrap();
        let stat = format!("/proc/{}/stat", ended.id());
        while !fs::read_to_string(&stat).unwrap().contains(") Z ") {
            thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(why_not(ended.id()), Some(Error::NoEngine));
        ended.wait().unwrap();
    }

    /// The process that has started the tests belongs to the same user, and is none of our own
    /// children. Most systems let only root read the memory of such a process.
    #[test]
    fn a_process_that_only_root_can_read_may_be_an_engine() {
        let is_root = fs::read_to_string("/proc/self/status")
            .unwrap()
            .contains("Uid:\t0\t");
        let rule = fs::read_to_string("/proc/sys/kernel/yama/ptrace_scope");
        let is_open = is_root || rule.map_or(true, |rule| rule.trim() == "0");
        let expected = if is_open {
            Error::NoEngine
        } else {
            Error::NeedsRoot
        };
        assert_eq!(why_not(parent_id()), Some(expected));
    }

    /// We may read the memory of a process that we have started ourselves, and still have no probe in
    /// it. On some systems this holds for all processes of a user.
    #[test]
    #[ignore = "needs the engine"]
    fn engine_that_can_be_read_is_not_followed_without_root() {
        let place = env::temp_dir().join(format!("tensortop-{}", std::process::id()));
        fs::create_dir(&place).unwrap();
        let model = routed(&place, 1).unwrap();
        let server = Server::start(&model.file, &[], &[]).unwrap();
        assert_eq!(why_not(server.pid()), Some(Error::NeedsRoot));
        drop(server);
        fs::remove_dir_all(&place).unwrap();
    }
}
