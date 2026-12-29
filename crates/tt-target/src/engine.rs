//! Opens the engine in a process: finds its functions and model files and checks the layout of its
//! structs, before anything is attached.

use std::{
    fs::{self, File},
    io,
    path::PathBuf,
};

use tt_session::Start;

use crate::{
    Error,
    counters::anonymous_bytes,
    files::Files,
    ggml::{self, Layout},
    image::{Image, add_symtab_functions, images},
    info,
    memory::{Address, Mappings, Process},
    probe_location::{self, ProbeLocation},
    system,
};

/// Computes a graph. Every pass goes through this function.
pub const COMPUTE_FUNCTION: &str = "ggml_backend_sched_graph_compute_async";
/// Resets a scheduler. Called before a new graph is built.
const RESET_FUNCTION: &str = "ggml_backend_sched_reset";
/// Start of the names of all functions that we look up. The ones with `iqk_` only exist in
/// ik_llama.cpp.
const FUNCTION_PREFIXES: [&str; 2] = ["ggml_", "iqk_"];

/// Locations of the probes that are attached from the start.
pub struct ProbeLocations {
    pub compute: ProbeLocation,
    pub reset: ProbeLocation,
}

/// Whether we lack permission to read this process's memory. On many systems, users can list the
/// mappings of their own processes but not read the memory. The kernel checks the permission before
/// the address, so any address works.
/// KERNEL(7.0, 7.4): mm/process_vm_access.c process_vm_rw_core
pub fn is_unreadable(process: Process) -> bool {
    let read = process.read::<1>(Address::NONE);
    read.is_err_and(|error| error.kind() == io::ErrorKind::PermissionDenied)
}

/// An engine that can be traced. It may have no model: a server can unload an idle model, and a
/// model that is loaded later is found then.
pub struct Engine {
    pub(crate) process: Process,
    /// A pidfd, which becomes readable when the process exits.
    pub(crate) pidfd: File,
    pub(crate) layout: Layout,
    pub(crate) probe_locations: ProbeLocations,
    pub(crate) files: Files,
    /// Whether to trace which experts are used.
    pub(crate) traces_experts: bool,
    library: String,
}

fn failed(what: &str) -> impl Fn(io::Error) -> Error {
    move |error| match error.kind() {
        io::ErrorKind::PermissionDenied => Error::NeedsRoot,
        io::ErrorKind::NotFound => Error::NoProcess,
        _ if error.raw_os_error() == Some(libc::ESRCH) => Error::NoProcess,
        _ => Error::System(format!("{what}: {error}")),
    }
}

pub fn find_function(process: Process, image: &Image, name: &str) -> Option<Address> {
    image.function(process, name).ok().flatten()
}

/// Returns the images that contain an engine, with the addresses of the two functions it must have.
/// A preloaded library that wraps one of them doesn't count as an engine.
fn engine_images(process: Process, images: &[Image]) -> Vec<(&Image, Address, Address)> {
    let function = |image, name| find_function(process, image, name);
    let engine = |image| {
        Some((
            image,
            function(image, COMPUTE_FUNCTION)?,
            function(image, RESET_FUNCTION)?,
        ))
    };
    images.iter().filter_map(engine).collect()
}

/// Returns the program and its libraries. The functions of a statically linked engine are included.
/// The second value is the reason why a library was skipped, if one was.
pub fn find_images(process: Process, maps: &Mappings) -> (Vec<Image>, Option<String>) {
    let (mut images, limit_error) = images(process, maps);
    if engine_images(process, &images).is_empty() {
        // If the program's file can't be read, no probe could be attached to it either.
        let _ = add_symtab_functions(process, &mut images, &FUNCTION_PREFIXES);
    }
    (images, limit_error)
}

impl Engine {
    /// `models` are files named by the user, for an engine whose model files can't be found.
    pub fn open(pid: u32, models: &[PathBuf]) -> Result<Engine, Error> {
        let process = Process(i32::try_from(pid).map_err(|_| Error::NoProcess)?);
        let end = system::open_pidfd(process.0).map_err(failed("cannot wait for its exit"))?;
        let maps = process
            .mappings()
            .map_err(failed("cannot read its memory map"))?;
        if maps.is_empty() {
            // `maps` is empty once the main thread has exited, even if other threads are still
            // running. It's also empty for zombies and kernel threads.
            // KERNEL(7.0, 7.4): fs/proc/base.c proc_mem_open
            let threads = fs::read_dir(process.file("task")).map_or(0, Iterator::count);
            return Err(if threads > 1 {
                Error::MainThreadExited
            } else {
                Error::NoEngine
            });
        }
        // Check this first and only once, because the kernel logs every denied access.
        if is_unreadable(process) {
            return Err(Error::NeedsRoot);
        }
        let (images, limit_error) = find_images(process, &maps);
        let (library, compute, reset) = match engine_images(process, &images).as_slice() {
            [] => return Err(limit_error.map_or(Error::NoEngine, Error::System)),
            [one] => *one,
            several => return Err(Error::MultipleEngines(several.len())),
        };
        let layout = ggml::detect_layout(process, library).map_err(Error::UnknownLayout)?;
        if let Some(mapping) = maps.at(compute) {
            // Attaching a probe requires this link, and only root can follow it.
            // KERNEL(7.0, 7.4): fs/proc/base.c proc_map_files_get_link
            let link = format!("map_files/{:x}-{:x}", mapping.start.0, mapping.end.0);
            fs::metadata(process.file(&link)).map_err(failed("cannot open its library"))?;
        }
        let location =
            |at| probe_location::function_entry(process, &maps, at).map_err(Error::NoProbeLocation);
        let probe_locations = ProbeLocations {
            compute: location(compute)?,
            reset: location(reset)?,
        };
        let files = Engine::find_files(process, &maps, models)?;
        let library = library.path.clone();
        Ok(Engine {
            process,
            pidfd: end,
            layout,
            probe_locations,
            files,
            traces_experts: true,
            library,
        })
    }

    /// Turns off expert tracing. It needs a probe that every thread of the engine hits in every
    /// layer, which makes it the most expensive part of tracing.
    #[must_use]
    pub fn without_experts(self) -> Engine {
        Engine {
            traces_experts: false,
            ..self
        }
    }

    /// Turns on the text of each pass. It's off by default because prompts and answers can be
    /// private. If no model has a readable vocabulary, this fails, but the engine can still be
    /// traced.
    pub fn enable_text(&mut self) -> Result<(), Error> {
        self.files.read_vocabularies().map_err(Error::NoVocabulary)
    }

    fn find_files(process: Process, maps: &Mappings, models: &[PathBuf]) -> Result<Files, Error> {
        let mut files = Files::new(process, models).map_err(Error::BadModel)?;
        files.scan(maps);
        files.error().map(Error::BadModel).map_or(Ok(files), Err)
    }

    /// Paths and sizes of the models found so far. The paths are the ones that the engine sees.
    pub fn models(&self) -> impl Iterator<Item = (&std::path::Path, u64)> {
        self.files
            .models
            .iter()
            .map(|f| (f.path.as_path(), f.model.size_bytes()))
    }

    /// Whether it has a model file open in order to load it.
    pub(crate) fn is_loading_model(&self) -> bool {
        let mut found = self.files.models.iter();
        found.any(|model| model.is_open_in(&self.files.loading_files))
    }

    /// Whether it seems to have a model in memory: a model file is mapped, or there is enough
    /// anonymous memory for a copy.
    pub(crate) fn has_model(&self) -> bool {
        let maps = self.process.mappings().unwrap_or_default();
        let own_bytes = anonymous_bytes(self.process, &maps);
        let mut found = self.files.models.iter();
        found.any(|model| model.is_mapped(&maps) || own_bytes >= model.min_copied_bytes())
    }

    /// Returns what is known about the session before tracing starts. `sources` is still empty.
    pub(crate) fn session_start(&self) -> Result<Start, Error> {
        let page = system::page_bytes().and_then(tt_model::PageSize::new);
        Ok(Start {
            version: env!("CARGO_PKG_VERSION").to_owned(),
            date: system::date(),
            is_synthetic: false,
            page: page.ok_or_else(|| Error::System("the page size is unknown".to_owned()))?,
            machine: info::machine(),
            target: info::target(self.process),
            engine: Some(info::engine(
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
    use crate::ggml::{IK_LLAMA_CPP, LLAMA_CPP};

    fn open_error(pid: u32) -> Option<Error> {
        Engine::open(pid, &[]).err()
    }

    /// Otherwise the function isn't found in a statically linked engine.
    #[test]
    fn expert_functions_have_one_of_the_searched_prefixes() {
        for variant in [&LLAMA_CPP, &IK_LLAMA_CPP] {
            let (_, function) = variant.expert_probe;
            let mut prefixes = FUNCTION_PREFIXES.iter();
            assert!(prefixes.any(|p| function.starts_with(p)), "{function}");
        }
    }

    #[test]
    fn zombie_process_is_not_an_engine() {
        // The process stays a zombie until we wait for it.
        let mut ended = Command::new("true").spawn().unwrap();
        let stat = format!("/proc/{}/stat", ended.id());
        while !fs::read_to_string(&stat).unwrap().contains(") Z ") {
            thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(open_error(ended.id()), Some(Error::NoEngine));
        ended.wait().unwrap();
    }

    /// Our parent process belongs to the same user but isn't our child, so most systems only let
    /// root read its memory.
    #[test]
    fn process_with_unreadable_memory_needs_root() {
        let is_root = fs::read_to_string("/proc/self/status")
            .unwrap()
            .contains("Uid:\t0\t");
        let ptrace_scope = fs::read_to_string("/proc/sys/kernel/yama/ptrace_scope");
        let is_open = is_root || ptrace_scope.map_or(true, |scope| scope.trim() == "0");
        let expected = if is_open {
            Error::NoEngine
        } else {
            Error::NeedsRoot
        };
        assert_eq!(open_error(parent_id()), Some(expected));
    }

    /// Users can read the memory of processes that they started, and on some systems of all their
    /// processes. Attaching a probe still needs root.
    #[test]
    #[ignore = "needs the engine"]
    fn engine_with_readable_memory_still_needs_root() {
        let dir = env::temp_dir().join(format!("tensortop-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let model = routed(&dir, 1).unwrap();
        let server = Server::start(&model.file, &[], &[]).unwrap();
        assert_eq!(open_error(server.pid()), Some(Error::NeedsRoot));
        drop(server);
        fs::remove_dir_all(&dir).unwrap();
    }
}
