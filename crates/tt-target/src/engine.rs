//! Opens the engine in a process: finds its functions and model files and checks the layout of its
//! structs, before anything is attached.

use std::{
    fs::{self, File},
    io,
    path::PathBuf,
};

use tt_session::Start;

use crate::{
    Error, about,
    counters::own_bytes,
    files::Files,
    ggml::{self, Layout},
    image::{Image, images, look_into_program},
    memory::{Address, Mappings, Process},
    place::{self, Place},
    system,
};

/// Computes a graph. Every pass goes through this function.
pub const COMPUTE: &str = "ggml_backend_sched_graph_compute_async";
/// Resets a scheduler. Called before a new graph is built.
const RESET: &str = "ggml_backend_sched_reset";

/// Locations of the probes that are attached from the start.
pub struct Places {
    pub compute: Place,
    pub reset: Place,
}

/// Whether we lack permission to read this process's memory. On many systems, users can list the
/// mappings of their own processes but not read the memory. The kernel checks the permission before
/// the address, so any address works.
/// KERNEL(7.0, 7.4): mm/process_vm_access.c process_vm_rw_core
pub fn is_closed(process: Process) -> bool {
    let read = process.read::<1>(Address::NONE);
    read.is_err_and(|why| why.kind() == io::ErrorKind::PermissionDenied)
}

/// An engine that can be traced. It may have no model: a server can unload an idle model, and a
/// model that is loaded later is found then.
pub struct Engine {
    pub(crate) process: Process,
    /// A pidfd, which becomes readable when the process exits.
    pub(crate) end: File,
    pub(crate) layout: Layout,
    pub(crate) places: Places,
    pub(crate) files: Files,
    /// Whether to trace which experts are used.
    pub(crate) experts: bool,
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

pub fn function(process: Process, image: &Image, name: &str) -> Option<Address> {
    image.function(process, name).ok().flatten()
}

/// Returns the images that contain an engine, with the addresses of the two functions it must have.
/// A preloaded library that wraps one of them doesn't count as an engine.
fn engines(process: Process, images: &[Image]) -> Vec<(&Image, Address, Address)> {
    let function = |image, name| function(process, image, name);
    let engine = |image| Some((image, function(image, COMPUTE)?, function(image, RESET)?));
    images.iter().filter_map(engine).collect()
}

/// Returns the program and its libraries. The functions of a statically linked engine are included.
/// The second value is the reason why a library was skipped, if one was.
pub fn images_of(process: Process, maps: &Mappings) -> (Vec<Image>, Option<String>) {
    let (mut images, left_out) = images(process, maps);
    if engines(process, &images).is_empty() {
        // If the program's file can't be read, no probe could be attached to it either.
        let _ = look_into_program(process, &mut images, "ggml_");
    }
    (images, left_out)
}

impl Engine {
    /// `models` are files named by the user, for an engine whose model files can't be found.
    pub fn open(pid: u32, models: &[PathBuf]) -> Result<Engine, Error> {
        let process = Process(i32::try_from(pid).map_err(|_| Error::Gone)?);
        let end = system::end_of(process.0).map_err(failed("cannot wait for its exit"))?;
        let maps = process
            .mappings()
            .map_err(failed("cannot read its memory map"))?;
        if maps.is_empty() {
            // `maps` is empty once the main thread has exited, even if other threads are still
            // running. It's also empty for zombies and kernel threads.
            // KERNEL(7.0, 7.4): fs/proc/base.c proc_mem_open
            let threads = fs::read_dir(process.file("task")).map_or(0, Iterator::count);
            return Err(if threads > 1 {
                Error::FirstThreadEnded
            } else {
                Error::NoEngine
            });
        }
        // Check this first and only once, because the kernel logs every denied access.
        if is_closed(process) {
            return Err(Error::NeedsRoot);
        }
        let (images, left_out) = images_of(process, &maps);
        let (library, compute, reset) = match engines(process, &images).as_slice() {
            [] => return Err(left_out.map_or(Error::NoEngine, Error::System)),
            [one] => *one,
            several => return Err(Error::SeveralEngines(several.len())),
        };
        let layout = ggml::compare(process, library).map_err(Error::UnknownLayout)?;
        if let Some(mapping) = maps.at(compute) {
            // Attaching a probe requires this link, and only root can follow it.
            // KERNEL(7.0, 7.4): fs/proc/base.c proc_map_files_get_link
            let link = format!("map_files/{:x}-{:x}", mapping.start.0, mapping.end.0);
            fs::metadata(process.file(&link)).map_err(failed("cannot open its library"))?;
        }
        let place = |at| place::of_function(process, &maps, at).map_err(Error::NoPlace);
        let places = Places {
            compute: place(compute)?,
            reset: place(reset)?,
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
            library,
        })
    }

    /// Turns off expert tracing. It needs a probe that every thread of the engine hits in every
    /// layer, which makes it the most expensive part of tracing.
    #[must_use]
    pub fn without_experts(self) -> Engine {
        Engine {
            experts: false,
            ..self
        }
    }

    /// Turns on the text of each pass. It's off by default because prompts and answers can be
    /// private. If no model has a readable vocabulary, this fails, but the engine can still be
    /// traced.
    pub fn read_text(&mut self) -> Result<(), Error> {
        self.files.read_words().map_err(Error::NoWords)
    }

    fn files(process: Process, maps: &Mappings, models: &[PathBuf]) -> Result<Files, Error> {
        let mut files = Files::new(process, models).map_err(Error::BadModel)?;
        files.look(maps);
        files.why_not().map(Error::BadModel).map_or(Ok(files), Err)
    }

    /// Paths and sizes of the models found so far. The paths are the ones that the engine sees.
    pub fn models(&self) -> impl Iterator<Item = (&std::path::Path, u64)> {
        self.files
            .found
            .iter()
            .map(|f| (f.path.as_path(), f.model.size_bytes()))
    }

    /// Whether one of its model files is open, which is only the case while it's being loaded.
    pub(crate) fn loads_a_model(&self) -> bool {
        let mut found = self.files.found.iter();
        found.any(|of| of.is_among(&self.files.open))
    }

    /// Whether it seems to have a model in memory: a model file is mapped, or there is enough
    /// anonymous memory for a copy.
    pub(crate) fn has_a_model(&self) -> bool {
        let maps = self.process.mappings().unwrap_or_default();
        let own_bytes = own_bytes(self.process, &maps);
        let mut found = self.files.found.iter();
        found.any(|of| of.is_mapped(&maps) || own_bytes >= of.least_copied_bytes())
    }

    /// Returns what is known about the session before tracing starts. `sources` is still empty.
    pub(crate) fn start(&self) -> Result<Start, Error> {
        let page = system::page_bytes().and_then(tt_model::PageSize::new);
        Ok(Start {
            version: env!("CARGO_PKG_VERSION").to_owned(),
            date: system::date(),
            made_up: false,
            page: page.ok_or_else(|| Error::System("the page size is unknown".to_owned()))?,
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
    fn zombie_process_is_not_an_engine() {
        // The process stays a zombie until we wait for it.
        let mut ended = Command::new("true").spawn().unwrap();
        let stat = format!("/proc/{}/stat", ended.id());
        while !fs::read_to_string(&stat).unwrap().contains(") Z ") {
            thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(why_not(ended.id()), Some(Error::NoEngine));
        ended.wait().unwrap();
    }

    /// Our parent process belongs to the same user but isn't our child, so most systems only let
    /// root read its memory.
    #[test]
    fn process_with_unreadable_memory_needs_root() {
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

    /// Users can read the memory of processes that they started, and on some systems of all their
    /// processes. Attaching a probe still needs root.
    #[test]
    #[ignore = "needs the engine"]
    fn engine_with_readable_memory_still_needs_root() {
        let place = env::temp_dir().join(format!("tensortop-{}", std::process::id()));
        fs::create_dir(&place).unwrap();
        let model = routed(&place, 1).unwrap();
        let server = Server::start(&model.file, &[], &[]).unwrap();
        assert_eq!(why_not(server.pid()), Some(Error::NeedsRoot));
        drop(server);
        fs::remove_dir_all(&place).unwrap();
    }
}
