//! What can be found out before anything is followed: which engines run here, and what this machine
//! lets us see of them.

use std::{
    collections::HashSet,
    fs::{self, File},
    io::{self, Read},
    os::unix::fs::MetadataExt,
};

use crate::{
    Error,
    engine::COMPUTE,
    files::{Files, OnDisk},
    find::Found,
    memory::{Mappings, Process},
};

/// An engine that runs.
pub struct Running {
    pub pid: u32,
    pub program: String,
    /// The names of its models, and their sizes in bytes.
    pub models: Vec<(String, u64)>,
    /// None when it can be followed.
    pub why_not: Option<Error>,
}

/// Whether we run as root. In a container root can lack the rights that make the difference.
/// KERNEL(7.0, 7.4): fs/proc/base.c task_dump_owner
pub fn is_root() -> bool {
    fs::metadata("/proc/self").is_ok_and(|own| own.uid() == 0)
}

/// The engines among these processes. An engine of another user is among them only when we are root.
pub fn engines(found: &[Found]) -> Vec<Running> {
    found.iter().filter_map(running).collect()
}

/// None when no engine runs in this process, or when nobody can tell from here.
fn running(found: &Found) -> Option<Running> {
    let (models, why_not) = match &found.engine {
        Ok(engine) => (names(&engine.files), None),
        Err(Error::NoEngine | Error::Gone | Error::FirstThreadEnded | Error::System(_)) => {
            return None;
        }
        Err(why) => {
            let process = Process(i32::try_from(found.pid).ok()?);
            let maps = process.mappings().ok()?;
            let mut files = Files::new(process, &[]).ok()?;
            files.look(&maps);
            // Then its memory has not been looked at.
            let unknown = *why == Error::NeedsRoot;
            if unknown && (files.found.is_empty() || !runs_an_engine(process, &maps)) {
                return None;
            }
            (names(&files), Some(why.clone()))
        }
    };
    Some(Running {
        pid: found.pid,
        program: found.program.clone(),
        models,
        why_not,
    })
}

fn names(files: &Files) -> Vec<(String, u64)> {
    let name = |of: &OnDisk| (of.model.name().to_owned(), of.model.size_bytes());
    files.found.iter().map(name).collect()
}

/// Whether one of the libraries of this process, or its program, names the function that every pass
/// goes through. Their files can be read without root, and the memory cannot.
fn runs_an_engine(process: Process, maps: &Mappings) -> bool {
    let mut seen = HashSet::new();
    let code = maps.iter().filter(|m| m.executable && m.file.is_some());
    code.filter(|m| seen.insert(&m.path)).any(|m| {
        let path = process.file("root").join(m.path.trim_start_matches('/'));
        let is_file = fs::metadata(&path).is_ok_and(|about| about.is_file());
        is_file && File::open(path).is_ok_and(|file| holds(file, COMPUTE, 1 << 20).unwrap_or(false))
    })
}

/// Whether this text stands somewhere in a file, of which so many bytes are read at once.
fn holds(mut file: impl Read, text: &str, piece_bytes: u64) -> io::Result<bool> {
    let mut bytes = Vec::new();
    loop {
        // The end of the piece before can be the beginning of the text.
        let read_before = bytes.len().saturating_sub(text.len() - 1);
        bytes.drain(..read_before);
        if file.by_ref().take(piece_bytes).read_to_end(&mut bytes)? == 0 {
            return Ok(false);
        }
        if bytes.windows(text.len()).any(|w| w == text.as_bytes()) {
            return Ok(true);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_text_is_found_wherever_it_stands_in_a_file() {
        for before in 0..40 {
            for behind in 0..10 {
                let file = ["g".repeat(before), "ggml_go".to_owned(), "g".repeat(behind)].concat();
                for piece in 1..12 {
                    let held = |text| holds(file.as_bytes(), text, piece).unwrap();
                    assert!(held("ggml_go"), "{file} in pieces of {piece}");
                    assert!(!held("ggml_got") && !held("gml_ggo"));
                }
            }
        }
        assert!(!holds(io::empty(), "ggml_go", 5).unwrap());
    }
}
