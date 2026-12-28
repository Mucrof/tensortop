//! Finds running engines.

use std::{collections::HashSet, fs, path::PathBuf};

use crate::{
    Engine, Error,
    memory::{Process, Stat},
};

/// A process that was asked for, or a descendant of one.
pub struct FoundProcess {
    pub pid: u32,
    pub program: String,
    /// The engine in this process, or the reason why there is none that can be traced.
    pub engine: Result<Engine, Error>,
}

/// An entry in the process list.
pub struct ProcessEntry {
    pub pid: u32,
    pub stat: Stat,
    pub process: Process,
}

impl ProcessEntry {
    fn new(pid: u32) -> Option<ProcessEntry> {
        let process = Process(i32::try_from(pid).ok()?);
        let stat = process.stat()?;
        Some(ProcessEntry { pid, stat, process })
    }

    /// The full program name. The kernel truncates it, so the rest comes from the command line.
    fn program(&self) -> String {
        let short = &self.stat.program;
        let arguments = self.process.arguments();
        let program = arguments.first().and_then(|path| path.rsplit('/').next());
        let program = program.filter(|name| name.starts_with(short));
        program.unwrap_or(short).to_owned()
    }

    fn has_name(&self, name: &str) -> bool {
        // Compare the short name first. It's already known and rules out nearly all processes.
        name.starts_with(&self.stat.program) && self.program() == name
    }
}

/// Adds the PIDs of all descendants of the processes in `pids`.
pub fn add_descendants(all: &[ProcessEntry], pids: &mut HashSet<u32>) {
    // A child can come before its parent in the list, so repeat until nothing is added.
    while let Some(child) = all
        .iter()
        .find(|e| pids.contains(&e.stat.parent) && !pids.contains(&e.pid))
    {
        pids.insert(child.pid);
    }
}

/// Returns the processes with this PID or name and all their descendants, or all processes if
/// `which` is `None`. Our own process is never included.
pub fn select_processes(which: Option<&str>) -> Vec<ProcessEntry> {
    let own = std::process::id();
    let pids = fs::read_dir("/proc").into_iter().flatten().flatten();
    let pids = pids.filter_map(|entry| entry.file_name().to_str()?.parse::<u32>().ok());
    let others = pids.filter(|pid| *pid != own);
    let mut all: Vec<ProcessEntry> = others.filter_map(ProcessEntry::new).collect();
    if let Some(which) = which {
        let number = which.parse::<u32>().ok();
        let is_it = |e: &ProcessEntry| number.map_or_else(|| e.has_name(which), |pid| e.pid == pid);
        let mut wanted: HashSet<u32> = all.iter().filter(|e| is_it(e)).map(|e| e.pid).collect();
        add_descendants(&all, &mut wanted);
        all.retain(|e| wanted.contains(&e.pid));
    }
    all
}

/// Looks for engines in the processes with this PID or name and in all their descendants, or in all
/// processes if `which` is `None`. A router, for example, starts a child process for each model.
/// Engines that can be traced come first, and among them those with a model.
pub fn find_engines(which: Option<&str>, models: &[PathBuf]) -> Vec<FoundProcess> {
    let poll = |e: ProcessEntry| FoundProcess {
        pid: e.pid,
        program: e.program(),
        engine: Engine::open(e.pid, models),
    };
    let mut processes: Vec<FoundProcess> = select_processes(which).into_iter().map(poll).collect();
    let has_model = |engine: &Engine| engine.models().next().is_some();
    processes.sort_by_key(|f| {
        (
            f.engine.is_err(),
            !f.engine.as_ref().is_ok_and(has_model),
            f.pid,
        )
    });
    processes
}

#[cfg(test)]
mod tests {
    use std::{ffi::OsStr, os::unix::ffi::OsStrExt, os::unix::fs::symlink, process::Command};

    use super::*;

    #[test]
    fn process_with_a_non_utf8_name_is_found() {
        let dir = format!("tensortop-find-{}", std::process::id());
        let dir = std::env::temp_dir().join(dir);
        fs::create_dir(&dir).unwrap();
        let program = dir.join(OsStr::from_bytes(b"\xff"));
        symlink("/bin/sleep", &program).unwrap();
        let mut start_process = Command::new(&program).arg("60").spawn().unwrap();
        let processes = find_engines(Some(&start_process.id().to_string()), &[]);
        start_process.kill().unwrap();
        start_process.wait().unwrap();
        fs::remove_dir_all(&dir).unwrap();
        let pids: Vec<u32> = processes.iter().map(|process| process.pid).collect();
        assert_eq!(pids, [start_process.id()]);
    }
}
