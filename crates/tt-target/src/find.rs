//! Finds running engines.

use std::{collections::HashSet, fs, path::PathBuf};

use crate::{
    Engine, Error,
    memory::{Process, Stat, may_be_short_for},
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

    fn program(&self) -> String {
        self.process.program_name(&self.stat.program)
    }

    fn has_name(&self, name: &str) -> bool {
        // Compare the short name first. It's already known and rules out nearly all processes.
        may_be_short_for(&self.stat.program, name) && self.program() == name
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
/// The engines with the most to show come first.
pub fn find_engines(which: Option<&str>, models: &[PathBuf]) -> Vec<FoundProcess> {
    let poll = |e: ProcessEntry| {
        let mut engine = Engine::open(e.pid, models, which.is_some());
        if let Ok(engine) = &mut engine {
            engine.search_model();
        }
        FoundProcess {
            pid: e.pid,
            program: e.program(),
            engine,
        }
    };
    let mut processes: Vec<FoundProcess> = select_processes(which).into_iter().map(poll).collect();
    let rank = |found: &FoundProcess| match &found.engine {
        Ok(engine) if engine.passes_error().is_some() => 1,
        Ok(engine) if engine.models().next().is_some() => 0,
        Ok(_) => 2,
        Err(_) => 3,
    };
    processes.sort_by_key(|found| (rank(found), found.pid));
    processes
}

#[cfg(test)]
mod tests {
    use std::{
        ffi::OsStr,
        os::unix::{ffi::OsStrExt, fs::symlink},
        process::{Command, Stdio},
        thread,
        time::Duration,
    };

    use super::*;

    /// Starts a program with this name, or a loader that runs it. Returns its PID, and the processes
    /// that are found with this selector, or with the PID if there is none.
    fn find_program(
        name: &[u8],
        loader: &[&str],
        selector: Option<&str>,
    ) -> (u32, Vec<FoundProcess>) {
        let dir = format!("tensortop-find-{}-{}", std::process::id(), name.len());
        let dir = std::env::temp_dir().join(dir);
        fs::create_dir(&dir).unwrap();
        let program = dir.join(OsStr::from_bytes(name));
        symlink("/bin/sh", &program).unwrap();
        let words = loader.iter().map(OsStr::new).chain([program.as_os_str()]);
        let words: Vec<&OsStr> = words.collect();
        // It waits for input until it is killed.
        let mut command = Command::new(words[0]);
        let command = command.args(&words[1..]).args(["-c", "read line"]);
        let command = command.stdin(Stdio::piped());
        let mut start_process = command.spawn().unwrap();
        let pid = start_process.id();
        // The kernel shows the command line a moment after the name.
        while Process(pid.cast_signed()).arguments().len() < 2 {
            thread::sleep(Duration::from_millis(1));
        }
        let processes = find_engines(Some(selector.unwrap_or(&pid.to_string())), &[]);
        start_process.kill().unwrap();
        start_process.wait().unwrap();
        fs::remove_dir_all(&dir).unwrap();
        (pid, processes)
    }

    #[test]
    fn process_with_a_non_utf8_name_is_found() {
        let (pid, processes) = find_program(b"\xff", &[], None);
        let pids: Vec<u32> = processes.iter().map(|process| process.pid).collect();
        assert_eq!(pids, [pid]);
    }

    #[test]
    fn process_is_found_by_name_if_the_kernel_cuts_it_off_in_a_character() {
        // The kernel shows 15 bytes, and the last character has two.
        let name = format!("find-{:09}\u{fc}", std::process::id());
        let (pid, processes) = find_program(name.as_bytes(), &[], Some(&name));
        assert_eq!(pids_and_names(&processes), [(pid, name.as_str())]);
    }

    /// LocalAI starts its engine like this. The loader of an older glibc and that of a llamafile have
    /// other names.
    #[test]
    fn process_started_with_the_dynamic_loader_has_the_name_of_its_program() {
        let name = format!("loaded-{}", std::process::id());
        let loader = Process::current().dynamic_loader();
        let dir = std::env::temp_dir().join(format!("tensortop-{name}"));
        fs::create_dir(&dir).unwrap();
        let [old, ape] = ["ld-2.31.so", ".ape-1.10"].map(|name| {
            let renamed = dir.join(name);
            fs::copy(&loader, &renamed).unwrap();
            renamed.into_os_string().into_string().unwrap()
        });
        for loader in [
            &[loader.as_str()][..],
            &[&loader, "--library-path", "/usr/lib"],
            &[&old],
            &[&ape],
        ] {
            let (pid, processes) = find_program(name.as_bytes(), loader, Some(&name));
            assert_eq!(pids_and_names(&processes), [(pid, name.as_str())]);
        }
        fs::remove_dir_all(&dir).unwrap();
    }

    fn pids_and_names(found: &[FoundProcess]) -> Vec<(u32, &str)> {
        let names = found.iter().map(|one| (one.pid, one.program.as_str()));
        names.collect()
    }
}
