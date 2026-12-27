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

use tt_probe::AttachedProbe;
use tt_session::Reason;

use crate::{
    engine::{find_function, find_images},
    memory::{Address, FileId, Mapping, Mappings, Process},
    probe_location::{self, ProbeLocation},
};

/// Reads rows of an embedding table. llama.cpp also uses it to look up the routing weights of the
/// chosen experts.
/// ENGINE(llama.cpp b13710): ggml/src/ggml-cpu/ops.h
const GET_ROWS_FUNCTION: &str = "ggml_compute_forward_get_rows";

/// Why the experts can't be traced. `None` if the probe is attached.
#[derive(Default)]
pub struct ExpertStatus(Mutex<Option<Reason>>);

impl ExpertStatus {
    pub fn new(reason: Option<Reason>) -> ExpertStatus {
        ExpertStatus(Mutex::new(reason))
    }

    pub fn reason(&self) -> Option<Reason> {
        let reason = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        reason.clone()
    }

    /// Sets the reason and returns whether it has changed.
    fn set(&self, reason: Option<Reason>) -> bool {
        let mut known = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let is_new = *known != reason;
        *known = reason;
        is_new
    }
}

pub struct ExpertProbe<'a> {
    process: Process,
    status: &'a ExpertStatus,
    /// The executable files that were mapped during the last search for the function.
    searched_files: HashSet<FileId>,
    /// The library that contains the function, and the probe.
    probe: Option<(Mapping, AttachedProbe)>,
}

impl ExpertProbe<'_> {
    pub fn new(process: Process, status: &ExpertStatus) -> ExpertProbe<'_> {
        ExpertProbe {
            process,
            status,
            searched_files: HashSet::new(),
            probe: None,
        }
    }

    /// Moves the probe if the engine has loaded or unloaded libraries since the last call. Returns
    /// whether the reason in `status` has changed.
    pub fn update(
        &mut self,
        maps: &Mappings,
        attach: impl FnOnce(&ProbeLocation) -> Result<AttachedProbe, Reason>,
    ) -> bool {
        let is_mapped =
            |(library, _): &(Mapping, AttachedProbe)| maps.at(library.start) == Some(library);
        let code = maps.iter().filter(|mapping| mapping.executable);
        let files: HashSet<FileId> = code.filter_map(|mapping| mapping.file.clone()).collect();
        if files == self.searched_files || self.probe.as_ref().is_some_and(is_mapped) {
            return false;
        }
        self.searched_files = files;
        let probe = find(self.process, maps).and_then(|(library, location)| {
            let probe = attach(&location)?;
            Ok((library, probe))
        });
        // An exiting process has no mappings left. Don't report that as an error.
        let is_over = || self.process.mappings().is_ok_and(|maps| maps.is_empty());
        if probe.is_err() && is_over() {
            return false;
        }
        let is_new = self.status.set(probe.as_ref().err().cloned());
        // This drops the old probe. It comes last because detaching takes a while.
        self.probe = probe.ok();
        is_new
    }

    /// Returns the probe, so that the caller can detach it together with the others.
    pub fn into_probe(self) -> Option<AttachedProbe> {
        self.probe.map(|(_, probe)| probe)
    }
}

fn find(process: Process, maps: &Mappings) -> Result<(Mapping, ProbeLocation), Reason> {
    let (images, _) = find_images(process, maps);
    let functions = images
        .iter()
        .filter_map(|image| find_function(process, image, GET_ROWS_FUNCTION));
    let found: Vec<Address> = functions.collect();
    let library = match found.as_slice() {
        [one] => maps.at(*one).map(|library| (*one, library)),
        _ => None,
    };
    let (at, library) = library.ok_or_else(|| Reason::EngineLacks(GET_ROWS_FUNCTION.to_owned()))?;
    let location =
        probe_location::function_entry(process, maps, at).map_err(Reason::UnknownLayout)?;
    Ok((library.clone(), location))
}
