//! Looks into a process, and understands the engine in it before anything is attached.

use std::{fs::File, io, path::PathBuf};

use tt_session::Start;

use crate::{
    Error, about,
    files::Files,
    ggml::{self, Layout},
    image::{Image, images},
    memory::{Address, Mappings, Process},
    place::{self, Place},
    system,
};

/// Computes a work list. Every pass goes through it.
const COMPUTE: &str = "ggml_backend_sched_graph_compute_async";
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

impl Engine {
    /// `models` are files that the user names, for an engine that shows none.
    pub fn open(pid: u32, models: &[PathBuf]) -> Result<Engine, Error> {
        let process = Process(i32::try_from(pid).map_err(|_| Error::Gone)?);
        let end = system::end_of(process.0).map_err(failed("waiting for its end"))?;
        let maps = process.mappings().map_err(failed("its memory"))?;
        if maps.is_empty() {
            return Err(Error::FirstThreadEnded);
        }
        let images = images(process, &maps);
        let has = |image: &Image, name: &str| image.function(process, name).ok().flatten();
        // A library that was put in front of the engine can export one of its functions as well, but
        // not all of them.
        let engines = images
            .iter()
            .filter_map(|i| Some((i, has(i, COMPUTE)?, has(i, RESET)?)));
        let engines: Vec<(&Image, Address, Address)> = engines.collect();
        let (library, compute, reset) = match engines.as_slice() {
            [] => return Err(Error::NoEngine),
            [one] => *one,
            several => return Err(Error::SeveralEngines(several.len())),
        };
        let layout = ggml::compare(process, library).map_err(Error::UnknownLayout)?;
        let look_ups: Vec<Address> = images.iter().filter_map(|i| has(i, LOOK_UP)).collect();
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

    fn files(process: Process, maps: &Mappings, models: &[PathBuf]) -> Result<Files, Error> {
        let mut files = Files::new(process, models).map_err(Error::BadModel)?;
        files.look(maps);
        if files.found.is_empty() {
            Err(Error::NoModel)
        } else {
            Ok(files)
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
