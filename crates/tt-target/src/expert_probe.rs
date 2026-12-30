//! Manages the probes that report the chosen experts of a pass. In llama.cpp, one is on the
//! implementation of `GET_ROWS` and also reports the input tokens. This operation reads rows of an
//! embedding table, and llama.cpp also uses it to look up the routing weights of the chosen
//! experts. If a GPU has chosen the experts, it has also done this lookup. The other probes then
//! report the experts when the CPU starts to compute them, or when the engine uploads them for the
//! GPU.
//!
//! Most of these functions are in the CPU backend library, and an engine can ship a dozen variants
//! of that library. At startup, it loads one after the other to find the best one for this CPU. If
//! we attach that early, the library may not be there yet, or the engine may unload it again, so
//! the probes have to move with it.
//! ENGINE(llama.cpp b13710): ggml/src/ggml-backend-reg.cpp ggml_backend_load_best

use std::sync::{Mutex, PoisonError};

use tt_probe::{AttachedProbe, Probe};
use tt_session::Reason;

use crate::{
    engine::{find_function, find_images},
    ggml::Variant,
    image::Image,
    memory::{Address, Mapping, Mappings, Process},
    probe_location::{self, ProbeLocation},
};

/// Why the experts can't be traced. `None` if the probes are attached.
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

pub struct ExpertProbes<'a> {
    process: Process,
    /// Contains the eBPF programs, and the names of the functions that they belong to.
    variant: &'static Variant,
    status: &'a ExpertStatus,
    /// The code that was mapped at the last search for the functions. Empty if the search has to be
    /// repeated in any case.
    searched_code: Vec<Mapping>,
    /// The probes, with the library that contains the function. Empty if one can't be attached.
    probes: Vec<(Mapping, AttachedProbe)>,
}

impl ExpertProbes<'_> {
    pub fn new<'a>(
        process: Process,
        variant: &'static Variant,
        status: &'a ExpertStatus,
    ) -> ExpertProbes<'a> {
        ExpertProbes {
            process,
            variant,
            status,
            searched_code: Vec::new(),
            probes: Vec::new(),
        }
    }

    /// Moves the probes if the engine has loaded or unloaded libraries since the last call. Returns
    /// whether the reason in `status` has changed.
    pub fn update(
        &mut self,
        maps: &Mappings,
        attach: impl Fn(Probe, &ProbeLocation) -> Result<AttachedProbe, Reason>,
    ) -> bool {
        let is_mapped =
            |(library, _): &(Mapping, AttachedProbe)| maps.at(library.start) == Some(library);
        let are_attached = !self.probes.is_empty() && self.probes.iter().all(is_mapped);
        let code = maps.code();
        if code == self.searched_code || are_attached {
            return false;
        }
        self.searched_code = code;
        let (images, _) = find_images(self.process, maps);
        let attached = |(program, function): &(Probe, &'static str)| {
            let (library, location) = find(self.process, &images, function, maps)?;
            Ok((library, attach(*program, &location)?))
        };
        let probes = self.variant.expert_probes.iter().map(attached);
        let mut probes: Result<Vec<_>, Reason> = probes.collect();
        if let Ok(probes) = &mut probes {
            let optional = self.variant.optional_expert_probes.iter();
            probes.extend(optional.filter_map(|one| attached(one).ok()));
        } else {
            let now = self.process.mappings().unwrap_or_default();
            // An exiting process has no mappings left. Don't report that as an error.
            if now.is_empty() {
                return false;
            }
            // The engine has unloaded a library since `maps` was read. It can load the same one
            // again at the same address, so the next search must not be skipped.
            if now.code() != self.searched_code {
                self.searched_code.clear();
            }
        }
        let is_new = self.status.set(probes.as_ref().err().cloned());
        // This drops the old probes. It comes last because detaching takes a while.
        self.probes = probes.unwrap_or_default();
        is_new
    }

    /// Returns the probes, so that the caller can detach them together with the others.
    pub fn into_probes(self) -> impl Iterator<Item = AttachedProbe> {
        self.probes.into_iter().map(|(_, probe)| probe)
    }
}

fn find(
    process: Process,
    images: &[Image],
    function: &str,
    maps: &Mappings,
) -> Result<(Mapping, ProbeLocation), Reason> {
    let functions = images
        .iter()
        .filter_map(|image| find_function(process, image, function));
    let found: Vec<Address> = functions.collect();
    let library = match found.as_slice() {
        [one] => maps.at(*one).map(|library| (*one, library)),
        _ => None,
    };
    let (at, library) = library.ok_or_else(|| Reason::EngineLacks(function.to_owned()))?;
    let location =
        probe_location::function_entry(process, maps, at).map_err(Reason::UnknownLayout)?;
    Ok((library.clone(), location))
}

#[cfg(test)]
mod tests {
    use tt_fixtures::Server;

    use super::*;
    use crate::ggml::LLAMA_CPP;

    /// Returns the mappings as if the CPU library were at another address.
    fn with_moved_library(process: Process) -> Mappings {
        let text = process.read_text("maps").unwrap();
        let (library, others): (Vec<&str>, Vec<&str>) =
            text.lines().partition(|line| line.contains("libggml-cpu"));
        let start = |line: &str| u64::from_str_radix(line.split_once('-').unwrap().0, 16).unwrap();
        let first = start(library[0]);
        let moved = library.iter().map(|line| {
            let (range, rest) = line.split_once(' ').unwrap();
            let end = u64::from_str_radix(range.split_once('-').unwrap().1, 16).unwrap();
            // Nothing is mapped at such a low address.
            let [start, end] = [start(line), end].map(|at| at - first + 0x10_0000);
            format!("{start:x}-{end:x} {rest}")
        });
        let lines: Vec<String> = moved.chain(others.into_iter().map(str::to_owned)).collect();
        Mappings::parse(&lines.join("\n"))
    }

    /// The engine loads the best library twice: to compare it with the others, and then to use it.
    /// If it is unloaded during the first search, there has to be another one after the second
    /// load.
    #[test]
    #[ignore = "needs root and the engine"]
    fn root_failed_search_is_repeated_if_the_library_was_unloaded_meanwhile() {
        let name = format!("llama-server-moved-{}", std::process::id());
        let server = Server::start_called(&name, &[]).unwrap();
        let process = Process(server.pid().cast_signed());
        let (outdated, current) = (with_moved_library(process), process.mappings().unwrap());
        let status = ExpertStatus::new(None);
        let function = LLAMA_CPP.expert_probes[0].1;
        let mut probes = ExpertProbes::new(process, &LLAMA_CPP, &status);
        let was_found = Reason::KernelRejected("the function was found".to_owned());
        let mut reason = |maps: &Mappings| {
            probes.update(maps, |_, _| Err(was_found.clone()));
            status.reason()
        };
        let not_found = Reason::EngineLacks(function.to_owned());
        assert_eq!(reason(&outdated), Some(not_found));
        assert_eq!(reason(&current), Some(was_found.clone()));
    }
}
