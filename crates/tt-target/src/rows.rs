//! Manages the probe on ggml's `GET_ROWS` implementation, which reports the chosen experts and the
//! input tokens of a pass.
//!
//! The function is in the CPU backend library, and an engine can ship a dozen variants of that
//! library. At startup, it loads one after the other to find the best one for this CPU. If we
//! attach that early, the library may not be there yet, or the engine may unload it again, so the
//! probe has to move with it.
//! ENGINE(llama.cpp b13710): ggml/src/ggml-backend-reg.cpp ggml_backend_load_best

use std::{
    collections::HashSet,
    sync::{Mutex, PoisonError},
};

use tt_probe::Attached;
use tt_session::Reason;

use crate::{
    engine::{function, images_of},
    memory::{Address, FileId, Mapping, Mappings, Process},
    place::{self, Place},
};

/// Reads rows of an embedding table. llama.cpp also uses it to look up the routing weights of the
/// chosen experts.
/// ENGINE(llama.cpp b13710): ggml/src/ggml-cpu/ops.h
const LOOK_UP: &str = "ggml_compute_forward_get_rows";

/// Why the experts can't be traced. `None` if the probe is attached.
#[derive(Default)]
pub struct Unseen(Mutex<Option<Reason>>);

impl Unseen {
    pub fn because(why: Option<Reason>) -> Unseen {
        Unseen(Mutex::new(why))
    }

    pub fn why(&self) -> Option<Reason> {
        let why = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        why.clone()
    }

    /// Sets the reason and returns whether it has changed.
    fn set(&self, why: Option<Reason>) -> bool {
        let mut known = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let is_new = *known != why;
        *known = why;
        is_new
    }
}

pub struct Rows<'a> {
    process: Process,
    unseen: &'a Unseen,
    /// The executable files that were mapped during the last search for the function.
    among: HashSet<FileId>,
    /// The library that contains the function, and the probe.
    probe: Option<(Mapping, Attached)>,
}

impl Rows<'_> {
    pub fn new(process: Process, unseen: &Unseen) -> Rows<'_> {
        Rows {
            process,
            unseen,
            among: HashSet::new(),
            probe: None,
        }
    }

    /// Moves the probe if the engine has loaded or unloaded libraries since the last call. Returns
    /// whether the reason in `unseen` has changed.
    pub fn follow(
        &mut self,
        maps: &Mappings,
        attach: impl FnOnce(&Place) -> Result<Attached, Reason>,
    ) -> bool {
        let is_there = |(library, _): &(Mapping, Attached)| maps.at(library.start) == Some(library);
        let code = maps.iter().filter(|mapping| mapping.executable);
        let files: HashSet<FileId> = code.filter_map(|mapping| mapping.file.clone()).collect();
        if files == self.among || self.probe.as_ref().is_some_and(is_there) {
            return false;
        }
        self.among = files;
        let probe = find(self.process, maps).and_then(|(library, place)| {
            let probe = attach(&place)?;
            Ok((library, probe))
        });
        // An exiting process has no mappings left. Don't report that as an error.
        let is_over = || self.process.mappings().is_ok_and(|maps| maps.is_empty());
        if probe.is_err() && is_over() {
            return false;
        }
        let is_new = self.unseen.set(probe.as_ref().err().cloned());
        // This drops the old probe. It comes last because detaching takes a while.
        self.probe = probe.ok();
        is_new
    }

    /// Returns the probe, so that the caller can detach it together with the others.
    pub fn into_probe(self) -> Option<Attached> {
        self.probe.map(|(_, probe)| probe)
    }
}

fn find(process: Process, maps: &Mappings) -> Result<(Mapping, Place), Reason> {
    let (images, _) = images_of(process, maps);
    let functions = images
        .iter()
        .filter_map(|image| function(process, image, LOOK_UP));
    let found: Vec<Address> = functions.collect();
    let library = match found.as_slice() {
        [one] => maps.at(*one).map(|library| (*one, library)),
        _ => None,
    };
    let (at, library) = library.ok_or_else(|| Reason::EngineLacks(LOOK_UP.to_owned()))?;
    let place = place::of_function(process, maps, at).map_err(Reason::UnknownLayout)?;
    Ok((library.clone(), place))
}
