//! Finds the engines that run.

use std::{collections::HashSet, fs, path::PathBuf};

use crate::{
    Engine, Error,
    memory::{Process, Stat},
};

/// A process that was asked for, or one that it has started.
pub struct Found {
    pub pid: u32,
    pub program: String,
    /// The engine in it, or why it has none that can be followed.
    pub engine: Result<Engine, Error>,
}

/// One line of the list of processes.
pub struct Entry {
    pub pid: u32,
    pub stat: Stat,
    process: Process,
}

impl Entry {
    fn new(pid: u32) -> Option<Entry> {
        let process = Process(i32::try_from(pid).ok()?);
        let stat = process.stat()?;
        Some(Entry { pid, stat, process })
    }

    /// The name of the program. The kernel cuts it, and the program itself says the rest.
    fn program(&self) -> String {
        let short = &self.stat.program;
        let arguments = self.process.arguments();
        let whole = arguments.first().and_then(|path| path.rsplit('/').next());
        let whole = whole.filter(|name| name.starts_with(short));
        whole.unwrap_or(short).to_owned()
    }

    fn is_called(&self, name: &str) -> bool {
        // Nearly all processes are told apart by the short name, and that is known already.
        name.starts_with(&self.stat.program) && self.program() == name
    }
}

/// The processes with this number or name and everything that they have started, or all processes. This
/// one is never among them.
pub fn among(which: Option<&str>) -> Vec<Entry> {
    let own = std::process::id();
    let pids = fs::read_dir("/proc").into_iter().flatten().flatten();
    let pids = pids.filter_map(|entry| entry.file_name().to_str()?.parse::<u32>().ok());
    let others = pids.filter(|pid| *pid != own);
    let mut all: Vec<Entry> = others.filter_map(Entry::new).collect();
    if let Some(which) = which {
        let number = which.parse::<u32>().ok();
        let is_it = |e: &Entry| number.map_or_else(|| e.is_called(which), |pid| e.pid == pid);
        let mut wanted: HashSet<u32> = all.iter().filter(|e| is_it(e)).map(|e| e.pid).collect();
        // A child can stand in front of its parent in the list.
        while let Some(child) = all
            .iter()
            .find(|e| wanted.contains(&e.stat.parent) && !wanted.contains(&e.pid))
        {
            wanted.insert(child.pid);
        }
        all.retain(|e| wanted.contains(&e.pid));
    }
    all
}

/// Looks at the processes with this number or name and at everything that they have started, or at
/// all processes. An engine that only starts others for its models is found in this way. The ones
/// that can be followed come first, and among them those that have a model.
pub fn find(which: Option<&str>, models: &[PathBuf]) -> Vec<Found> {
    let look = |e: Entry| Found {
        pid: e.pid,
        program: e.program(),
        engine: Engine::open(e.pid, models),
    };
    let mut found: Vec<Found> = among(which).into_iter().map(look).collect();
    let has_model = |engine: &Engine| engine.models().next().is_some();
    found.sort_by_key(|f| {
        (
            f.engine.is_err(),
            !f.engine.as_ref().is_ok_and(has_model),
            f.pid,
        )
    });
    found
}

#[cfg(test)]
mod tests {
    use std::{ffi::OsStr, os::unix::ffi::OsStrExt, os::unix::fs::symlink, process::Command};

    use super::*;

    #[test]
    fn a_program_whose_name_is_no_text_is_found() {
        let dir = format!("tensortop-find-{}", std::process::id());
        let dir = std::env::temp_dir().join(dir);
        fs::create_dir(&dir).unwrap();
        let program = dir.join(OsStr::from_bytes(b"\xff"));
        symlink("/bin/sleep", &program).unwrap();
        let mut sleeper = Command::new(&program).arg("60").spawn().unwrap();
        let found = find(Some(&sleeper.id().to_string()), &[]);
        sleeper.kill().unwrap();
        sleeper.wait().unwrap();
        fs::remove_dir_all(&dir).unwrap();
        let pids: Vec<u32> = found.iter().map(|found| found.pid).collect();
        assert_eq!(pids, [sleeper.id()]);
    }
}
