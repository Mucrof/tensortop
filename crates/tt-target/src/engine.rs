//! Opens the engine in a process: finds its functions and model files and checks the layout of its
//! structs, before anything is attached.

use std::{
    fs::{self, File},
    io, mem,
    path::PathBuf,
    sync::atomic::AtomicBool,
};

use tt_session::Start;

use crate::{
    Error,
    counters::anonymous_bytes,
    files::{Files, mapping_link},
    ggml::{self, Layout},
    image::{Image, add_llamafile, add_symtab_functions, images},
    info,
    memory::{Address, Mapping, Mappings, Process, file_name},
    model_search::{KnownModels, find_models},
    probe_location::{self, ProbeLocation},
    search::{MAX_SCAN_BYTES, Searcher},
    system,
};

/// Computes a graph. Every pass goes through this function.
pub const COMPUTE_FUNCTION: &str = "ggml_backend_sched_graph_compute_async";
/// Resets a scheduler. Called before a new graph is built.
const RESET_FUNCTION: &str = "ggml_backend_sched_reset";
/// Waits until all backends of a scheduler have finished their work.
const SYNCHRONIZE_FUNCTION: &str = "ggml_backend_sched_synchronize";
/// Start of the names of all functions that we look up. The ones with `iqk_` only exist in
/// ik_llama.cpp. The last one is the class `llama_moe_cache`.
const FUNCTION_PREFIXES: [&str; 3] = ["ggml_", "iqk_", "_ZN15llama_moe_cache"];

/// Locations of the probes that are attached from the start.
pub struct ProbeLocations {
    pub compute: ProbeLocation,
    pub reset: ProbeLocation,
    /// `None` if it can't be probed. The passes on a GPU have no known duration then.
    pub synchronize: Option<ProbeLocation>,
}

/// Whether we lack permission to read this process's memory. On many systems, users can list the
/// mappings of their own processes but not read the memory. The kernel checks the permission before
/// the address, so any address works.
/// KERNEL(7.0, 7.4): mm/process_vm_access.c process_vm_rw_core
pub fn is_unreadable(process: Process) -> bool {
    let read = process.read::<1>(Address::NONE);
    read.is_err_and(|error| error.kind() == io::ErrorKind::PermissionDenied)
}

/// What we need to know about ggml in this process to trace the passes.
pub(crate) struct Ggml {
    pub(crate) layout: Layout,
    pub(crate) probe_locations: ProbeLocations,
    library: String,
}

/// An engine that can be traced. It may have no model: a server can unload an idle model, and a
/// model that is loaded later is found then.
pub struct Engine {
    pub(crate) process: Process,
    /// A pidfd, which becomes readable when the process exits.
    pub(crate) pidfd: File,
    /// The error says why the passes can't be traced. The engine has mapped a model file then, so
    /// we can still report which parts of the file are in RAM and which are read from disk.
    pub(crate) ggml: Result<Ggml, Error>,
    pub(crate) files: Files,
    /// Whether [`Engine::search_models`] was called.
    has_searched: bool,
    /// Whether to trace which experts are used.
    pub(crate) traces_experts: bool,
    /// Whether to check which tensors and experts are accessed.
    pub(crate) checks_accessed_bits: bool,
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

/// Whether a path has a name that is typical for an engine. The library with ggml's scheduler, or a
/// program that has it built in, is usually named after ggml or llama.cpp.
pub fn has_engine_name(path: &str) -> bool {
    let name = file_name(path);
    ["ggml", "llama"].iter().any(|part| name.contains(part))
}

/// Whether the program of this process has such a name.
pub fn has_engine_program(process: Process) -> bool {
    if let Some(program) = process.program_of_loader() {
        return has_engine_name(&program);
    }
    let program = process.file("exe").read_link().unwrap_or_default();
    has_engine_name(&program.to_string_lossy())
}

/// Returns the program and its libraries. The functions of a statically linked engine and those of a
/// llamafile are included. The second value is the reason why an engine may have been missed, as a
/// sentence about the process.
pub fn find_images(process: Process, maps: &Mappings) -> (Vec<Image>, Option<String>) {
    let (mut images, mut limit_error) = images(process, maps);
    if engine_images(process, &images).is_empty() {
        // Only the file contains the functions that a program doesn't export. In an AppImage, root
        // can't read it. Other programs in one don't have such a name, and may start an engine.
        let result = add_symtab_functions(process, &mut images, &FUNCTION_PREFIXES);
        // For a llamafile, the first result is about its loader.
        let result = result.and(add_llamafile(
            process,
            maps,
            &mut images,
            &FUNCTION_PREFIXES,
        ));
        if let Err(error) = result
            && has_engine_program(process)
        {
            limit_error = Some(format!("the symbols of its program can't be read: {error}"));
        }
    }
    (images, limit_error)
}

/// Checks that we can follow the link to the file that is mapped here. Tracing the engine requires
/// that, and only root can do it.
/// KERNEL(7.0, 7.4): fs/proc/base.c proc_map_files_get_link
fn check_link(process: Process, mapping: &Mapping) -> Result<(), Error> {
    let link = system::open_path(&process.file(&mapping_link(mapping)));
    link.map(drop).map_err(failed("cannot open its files"))
}

impl Ggml {
    fn find(process: Process, maps: &Mappings) -> Result<Ggml, Error> {
        let (images, limit_error) = find_images(process, maps);
        let (library, compute, reset) = match engine_images(process, &images).as_slice() {
            [] => return Err(limit_error.map_or(Error::NoEngine, Error::System)),
            [one] => *one,
            several => return Err(Error::MultipleEngines(several.len())),
        };
        let layout = ggml::detect_layout(process, library).map_err(Error::UnknownLayout)?;
        if let Some(mapping) = maps.at(compute) {
            check_link(process, mapping)?;
        }
        let location =
            |at| probe_location::function_entry(process, maps, at).map_err(Error::NoProbeLocation);
        let synchronize = find_function(process, library, SYNCHRONIZE_FUNCTION);
        // The eBPF program reads the number of backends.
        let synchronize = synchronize.filter(|_| layout.n_backends.is_some());
        Ok(Ggml {
            probe_locations: ProbeLocations {
                compute: location(compute)?,
                reset: location(reset)?,
                synchronize: synchronize.and_then(|at| location(at).ok()),
            },
            layout,
            library: library.path.clone(),
        })
    }
}

impl Engine {
    /// `models` are files named by the user, for an engine whose model files can't be found.
    /// `is_selected` says whether the user has selected this process or one of its ancestors. If
    /// not, a process without ggml is only an engine if it has the name of one, because many
    /// programs can map a model file, for example to check it.
    pub fn open(pid: u32, models: &[PathBuf], is_selected: bool) -> Result<Engine, Error> {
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
        let ggml = Ggml::find(process, &maps);
        let files = match &ggml {
            Ok(_) => Engine::find_files(process, &maps, models, false)?,
            Err(error) => Engine::find_mapped_files(process, &maps, models, is_selected, error)?,
        };
        Ok(Engine {
            process,
            pidfd: end,
            ggml,
            files,
            has_searched: false,
            traces_experts: true,
            checks_accessed_bits: false,
        })
    }

    /// Searches the engine's memory for its model, if no model was found in another way. This can
    /// take half a second. A model that is loaded later is found while the engine has the file open.
    pub fn search_model(&mut self) {
        if self.files.models.is_empty() {
            self.search_models();
        }
    }

    /// Adds the models that the engine has loaded and whose files were not found in another way, such
    /// as an encoder for images that isn't on the command line. [`Engine::trace`] does this as well,
    /// but only after a second.
    pub fn search_models(&mut self) {
        let (Ok(ggml), Some(page_bytes)) = (&self.ggml, system::page_bytes()) else {
            return;
        };
        if mem::replace(&mut self.has_searched, true) {
            return;
        }
        let searcher = Searcher {
            process: self.process,
            layout: ggml.layout.clone(),
            page_bytes,
            max_bytes: MAX_SCAN_BYTES,
            cancelled: &AtomicBool::new(false),
        };
        let known = KnownModels::new(self.files.models.iter());
        self.files.add_found(&find_models(&searcher, &known));
        self.files
            .scan(&self.process.mappings().unwrap_or_default());
    }

    /// Returns the model files of an engine whose passes can't be traced. Fails with the given
    /// reason if there is nothing else to report about it either.
    fn find_mapped_files(
        process: Process,
        maps: &Mappings,
        models: &[PathBuf],
        is_selected: bool,
        error: &Error,
    ) -> Result<Files, Error> {
        let is_candidate = match error {
            Error::NeedsRoot | Error::NoProcess => false,
            Error::NoEngine => is_selected || has_engine_program(process),
            _ => true,
        };
        let files = is_candidate.then(|| Engine::find_files(process, maps, models, true).ok());
        let files = files.flatten().ok_or_else(|| error.clone())?;
        let is_model = |mapping: &&Mapping| {
            let mut models = files.models.iter();
            models.any(|model| model.file_at(mapping).is_some())
        };
        let mapped = maps.iter().find(is_model).ok_or_else(|| error.clone())?;
        check_link(process, mapped)?;
        Ok(files)
    }

    /// Why its passes can't be traced, or `None` if they can.
    pub fn passes_error(&self) -> Option<&Error> {
        self.ggml.as_ref().err()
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

    /// Turns on checking the accessed bits, which show which tensors and experts are used even if the
    /// passes can't be traced. It's off by default because the bits have to be cleared.
    #[must_use]
    pub fn with_accessed_bits(self) -> Engine {
        Engine {
            checks_accessed_bits: true,
            ..self
        }
    }

    /// Turns on the text of each pass. It's off by default because prompts and answers can be
    /// private. If no model has a readable vocabulary, this fails, but the engine can still be
    /// traced.
    pub fn enable_text(&mut self) -> Result<(), Error> {
        self.files.read_vocabularies().map_err(Error::NoVocabulary)
    }

    fn find_files(
        process: Process,
        maps: &Mappings,
        models: &[PathBuf],
        may_stay_open: bool,
    ) -> Result<Files, Error> {
        let mut files = Files::new(process, models).map_err(Error::BadModel)?;
        files.may_stay_open = may_stay_open;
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
        let engine =
            |ggml: &Ggml| info::engine(self.process, &ggml.library, ggml.layout.version.clone());
        Ok(Start {
            version: env!("CARGO_PKG_VERSION").to_owned(),
            date: system::date(),
            is_synthetic: false,
            page: page.ok_or_else(|| Error::System("the page size is unknown".to_owned()))?,
            machine: info::machine(),
            target: info::target(self.process),
            engine: self.ggml.as_ref().ok().map(engine),
            sources: Vec::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::{
        env,
        io::Read,
        os::unix::{fs::PermissionsExt, process::parent_id},
        process::{Command, Stdio},
        slice, thread,
        time::Duration,
    };

    use tt_fixtures::{Server, routed};

    use super::*;
    use crate::{
        doctor::engines,
        find::FoundProcess,
        ggml::{IK_LLAMA_CPP, LLAMA_CPP},
    };

    fn open_error(pid: u32) -> Option<Error> {
        Engine::open(pid, &[], true).err()
    }

    /// Otherwise the function isn't found in a statically linked engine.
    #[test]
    fn expert_functions_have_one_of_the_searched_prefixes() {
        let variants = [&LLAMA_CPP, &IK_LLAMA_CPP[0]];
        let lists = variants.map(|all| [all.expert_probes, all.optional_expert_probes]);
        for (_, function) in lists.iter().flatten().copied().flatten() {
            let mut prefixes = FUNCTION_PREFIXES.iter();
            assert!(prefixes.any(|p| function.starts_with(p)), "{function}");
        }
    }

    /// As with a statically linked engine in an AppImage.
    #[test]
    #[ignore = "needs root"]
    fn root_unreadable_program_is_only_listed_if_it_has_the_name_of_an_engine() {
        let dir = env::temp_dir().join(format!("tensortop-symbols-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let errors = ["llama-server", "other"].map(|name| {
            let program = dir.join(name);
            // Not one of the coreutils, which can be a single program that rejects other names.
            fs::copy("/bin/sh", &program).unwrap();
            // It can be executed, but not read.
            fs::set_permissions(&program, fs::Permissions::from_mode(0o111)).unwrap();
            let mut command = Command::new(&program);
            // It prints a line when it runs, and then waits for input until it is killed.
            let command = command.args(["-c", "echo; read line"]);
            let command = command.stdin(Stdio::piped()).stdout(Stdio::piped());
            let mut process = command.spawn().unwrap();
            let mut output = process.stdout.take().unwrap();
            output.read_exact(&mut [0]).unwrap();
            let found = || {
                system::respect_file_permissions().unwrap();
                let found = FoundProcess {
                    pid: process.id(),
                    program: name.to_owned(),
                    engine: Engine::open(process.id(), &[], false),
                };
                let listed = engines(slice::from_ref(&found));
                let listed: Vec<Option<Error>> = listed.into_iter().map(|one| one.error).collect();
                (found.engine.err().unwrap(), listed)
            };
            let errors = thread::scope(|scope| scope.spawn(found).join().unwrap());
            process.kill().unwrap();
            process.wait().unwrap();
            errors
        });
        fs::remove_dir_all(&dir).unwrap();
        let reason = "the symbols of its program can't be read: Permission denied (os error 13)";
        let unreadable = Error::System(reason.to_owned());
        let listed = vec![Some(unreadable.clone())];
        assert_eq!(errors, [(unreadable, listed), (Error::NoEngine, vec![])]);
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
