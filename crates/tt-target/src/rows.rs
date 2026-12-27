//! The probe on the function that looks up rows of a table. It shows which experts are used, and which
//! words go into a pass.
//!
//! The function lies in the library for the processor, and an engine can bring a dozen of those. When it
//! starts it tries them one after the other, and it keeps the best. So whoever looks early finds one
//! that is gone a moment later, or none at all. The probe follows the library.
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

/// Looks up rows of a table, and the weights of the experts that a token uses.
/// ENGINE(llama.cpp b13710): ggml/src/ggml-cpu/ops.h
const LOOK_UP: &str = "ggml_compute_forward_get_rows";

/// Why nobody sees which experts are used, when nobody does.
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

    /// Whether this is news.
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
    /// The program and the libraries among which the function was sought last.
    among: HashSet<FileId>,
    /// The library that holds it, and the probe.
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

    /// Puts the probe where the function is now. The answer is whether something new is known about why
    /// nobody sees the experts.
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
        // An engine that ends has no memory any more, and then nothing is news.
        let is_over = || self.process.mappings().is_ok_and(|maps| maps.is_empty());
        if probe.is_err() && is_over() {
            return false;
        }
        let is_new = self.unseen.set(probe.as_ref().err().cloned());
        // The one before goes only now, because that takes a while.
        self.probe = probe.ok();
        is_new
    }

    /// The probe, for whoever takes it out.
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
