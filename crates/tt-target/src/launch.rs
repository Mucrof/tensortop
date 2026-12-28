//! Starts an engine as the user who ran `sudo`, and stops it again.

#![allow(unsafe_code, reason = "each call says why it is sound")]

use std::{
    ffi::{CStr, OsString},
    io,
    os::unix::{ffi::OsStringExt, process::CommandExt},
    process::{Child, Command, ExitStatus},
    ptr, thread,
    time::{Duration, Instant},
};

use crate::{find::select_processes, memory::Process};

/// How long the engine gets to exit after SIGTERM. llama-server first finishes the current pass,
/// which can take seconds.
const STOP_TIMEOUT: Duration = Duration::from_secs(5);

/// An engine that we have started, or a script that starts one. It's stopped when this is dropped.
pub struct LaunchedEngine {
    child: Child,
    /// The exit status, once it has been stopped.
    status: Option<ExitStatus>,
}

impl LaunchedEngine {
    /// Starts the command, by default as the current user. If `user` contains a user ID and a group
    /// ID, it's started as this user, with their groups and their home directory.
    ///
    /// The process gets its own session without a terminal. So Ctrl+C in our terminal doesn't reach
    /// it, and it can't open `/dev/tty` to write to the screen, as llama-cli does.
    ///
    /// If tensortop is killed, the kernel sends SIGTERM to the process, but not to others that it
    /// has started. The kernel does this when the thread that started the process exits, so this
    /// has to be called on the main thread.
    /// KERNEL(7.0, 7.4): kernel/exit.c forget_original_parent
    /// ENGINE(llama.cpp b13710): common/console.cpp init
    pub fn start(command: &mut Command, user: Option<(u32, u32)>) -> io::Result<LaunchedEngine> {
        let user = user.map(|(uid, gid)| User::find(uid, gid)).transpose()?;
        if let Some(user) = &user {
            // sudo sets these to the values of root.
            let variables = [
                ("USER", &user.name),
                ("LOGNAME", &user.name),
                ("HOME", &user.home),
                ("SHELL", &user.shell),
            ];
            command.envs(variables.into_iter().filter(|(_, value)| !value.is_empty()));
        }
        let prepare = move || {
            // SAFETY: the call has no arguments.
            check(unsafe { libc::setsid() })?;
            if let Some(user) = &user {
                user.switch()?;
            }
            // This comes last, because changing the user clears the signal.
            // KERNEL(7.0, 7.4): kernel/cred.c commit_creds
            // SAFETY: the call only takes integers.
            check(unsafe { libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM) })
        };
        // SAFETY: `prepare` only makes system calls. It doesn't allocate memory or take a lock that
        // another thread could have held during the fork.
        unsafe { command.pre_exec(prepare) };
        Ok(LaunchedEngine {
            child: command.spawn()?,
            status: None,
        })
    }

    pub fn pid(&self) -> u32 {
        self.child.id()
    }

    /// Whether the process has exited. It stays a zombie until [`LaunchedEngine::stop`] is called,
    /// so its PID can't be reused before that.
    pub fn has_exited(&self) -> bool {
        let stat = self.process().and_then(Process::stat);
        stat.is_none_or(|stat| stat.has_exited)
    }

    /// Stops the process and everything in its process group with SIGTERM, or with SIGKILL if that
    /// takes too long. Returns the exit status of the process, even if it had already exited.
    pub fn stop(mut self) -> io::Result<ExitStatus> {
        self.stop_within(STOP_TIMEOUT)
    }

    fn stop_within(&mut self, timeout: Duration) -> io::Result<ExitStatus> {
        if let Some(status) = self.status {
            return Ok(status);
        }
        self.signal_group(libc::SIGTERM);
        let deadline = Instant::now() + timeout;
        while self.is_group_running() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(10));
        }
        self.signal_group(libc::SIGKILL);
        let status = self.child.wait()?;
        self.status = Some(status);
        Ok(status)
    }

    /// Must not be called after waiting for the process, because the ID of the group is its PID,
    /// which can be reused then.
    fn signal_group(&self, signal: i32) {
        if let Some(Process(group)) = self.process() {
            // SAFETY: the call only takes integers. If it fails, there is nothing left to stop.
            unsafe { libc::killpg(group, signal) };
        }
    }

    fn is_group_running(&self) -> bool {
        let mut all = select_processes(None).into_iter();
        all.any(|entry| entry.stat.group == self.pid() && !entry.stat.has_exited)
    }

    fn process(&self) -> Option<Process> {
        i32::try_from(self.pid()).ok().map(Process)
    }
}

impl Drop for LaunchedEngine {
    fn drop(&mut self) {
        let _ = self.stop_within(STOP_TIMEOUT);
    }
}

fn check(result: i32) -> io::Result<()> {
    match result {
        0.. => Ok(()),
        _ => Err(io::Error::last_os_error()),
    }
}

/// An entry in the user database. The texts are empty if the user has no entry.
#[derive(Default)]
struct User {
    uid: libc::uid_t,
    gid: libc::gid_t,
    /// All groups of the user. GPU devices, for example, are often only accessible to the group
    /// `render`.
    groups: Vec<libc::gid_t>,
    name: OsString,
    home: OsString,
    shell: OsString,
}

impl User {
    /// Looks up a user through the C library, because users don't have to be in `/etc/passwd`.
    fn find(uid: u32, gid: u32) -> io::Result<User> {
        const TEXT_BYTES: usize = 64 << 10;
        // KERNEL(7.0, 7.4): include/uapi/linux/limits.h NGROUPS_MAX
        const MAX_GROUPS: usize = 65536;
        // SAFETY: all fields are integers or pointers, so zero is a valid value.
        let mut entry: libc::passwd = unsafe { std::mem::zeroed() };
        let mut texts = vec![0; TEXT_BYTES];
        let mut found = ptr::null_mut();
        // SAFETY: all pointers are valid for writes, and `texts` has `TEXT_BYTES` bytes.
        let error = unsafe {
            libc::getpwuid_r(
                uid,
                &raw mut entry,
                texts.as_mut_ptr(),
                TEXT_BYTES,
                &raw mut found,
            )
        };
        if error != 0 {
            return Err(io::Error::from_raw_os_error(error));
        }
        let mut user = User {
            uid,
            gid,
            groups: vec![gid],
            ..User::default()
        };
        if found.is_null() {
            return Ok(user);
        }
        let text = |start: *const libc::c_char| {
            // SAFETY: the C library has written NUL-terminated strings into `texts`.
            let text = unsafe { CStr::from_ptr(start) };
            OsString::from_vec(text.to_bytes().to_vec())
        };
        (user.name, user.home, user.shell) = (
            text(entry.pw_name),
            text(entry.pw_dir),
            text(entry.pw_shell),
        );
        user.groups.resize(MAX_GROUPS, gid);
        let mut count = i32::try_from(MAX_GROUPS).map_err(io::Error::other)?;
        // SAFETY: the name is NUL-terminated, and `groups` has `count` entries.
        let result = unsafe {
            libc::getgrouplist(entry.pw_name, gid, user.groups.as_mut_ptr(), &raw mut count)
        };
        check(result)?;
        user.groups.truncate(usize::try_from(count).unwrap_or(0));
        Ok(user)
    }

    /// Makes the calling process, which must have a single thread, run as this user. That also
    /// clears its capabilities.
    fn switch(&self) -> io::Result<()> {
        // SAFETY: the pointer and the length belong to the same vector.
        check(unsafe { libc::setgroups(self.groups.len(), self.groups.as_ptr()) })?;
        // SAFETY: the call only takes an integer.
        check(unsafe { libc::setgid(self.gid) })?;
        // SAFETY: the call only takes an integer.
        check(unsafe { libc::setuid(self.uid) })
    }
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        io::{BufRead, BufReader, PipeReader},
        os::unix::process::ExitStatusExt,
        process::Stdio,
    };

    use super::*;

    type Output = BufReader<PipeReader>;

    /// Starts a shell script. Its output can be read from the returned pipe.
    fn launch(script: &str, user: Option<(u32, u32)>) -> (LaunchedEngine, Output) {
        let (reader, writer) = io::pipe().unwrap();
        let mut command = Command::new("sh");
        command.args(["-c", script]).stdin(Stdio::null());
        command.stdout(writer);
        let engine = LaunchedEngine::start(&mut command, user).unwrap();
        (engine, BufReader::new(reader))
    }

    fn next_line(output: &mut Output) -> String {
        let mut line = String::new();
        output.read_line(&mut line).unwrap();
        line.trim_end().to_owned()
    }

    fn wait_for_exit(pid: &str) {
        let stat = format!("/proc/{pid}/stat");
        let deadline = Instant::now() + Duration::from_secs(20);
        while fs::read_to_string(&stat).is_ok_and(|stat| !stat.contains(") Z ")) {
            assert!(Instant::now() < deadline, "process {pid} is still running");
            thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn launched_process_has_its_own_session_without_a_terminal() {
        let script = "cut -d ' ' -f 5,6 /proc/$$/stat; (: < /dev/tty) 2> /dev/null; echo $?";
        let (engine, mut output) = launch(script, None);
        let pid = engine.pid();
        assert_eq!(next_line(&mut output), format!("{pid} {pid}"));
        assert_ne!(next_line(&mut output), "0");
        wait_for_exit(&pid.to_string());
        assert!(engine.stop().unwrap().success());
    }

    #[test]
    fn stop_ends_the_children_as_well() {
        let (engine, mut output) = launch("sleep 60 & echo $!; wait", None);
        let child = next_line(&mut output);
        assert!(!engine.has_exited());
        assert_eq!(engine.stop().unwrap().signal(), Some(libc::SIGTERM));
        wait_for_exit(&child);
        // A script can also leave the engine behind.
        let (engine, mut output) = launch("sleep 60 & echo $!", None);
        let child = next_line(&mut output);
        wait_for_exit(&engine.pid().to_string());
        assert!(engine.has_exited());
        assert_eq!(engine.stop().unwrap().code(), Some(0));
        wait_for_exit(&child);
    }

    /// The engine of a script can take longer to exit than the script.
    #[test]
    fn stop_lets_the_children_finish() {
        let child = "trap 'sleep 0.3; echo finished; exit' TERM; echo ready; sleep 20 & wait";
        let (engine, mut output) = launch(&format!("({child}) & wait"), None);
        assert_eq!(next_line(&mut output), "ready");
        assert_eq!(engine.stop().unwrap().signal(), Some(libc::SIGTERM));
        assert_eq!(next_line(&mut output), "finished");
    }

    #[test]
    fn process_that_ignores_sigterm_is_killed() {
        let script = "trap '' TERM; echo ready; sleep 20";
        let (mut engine, mut output) = launch(script, None);
        assert_eq!(next_line(&mut output), "ready");
        let status = engine.stop_within(Duration::from_millis(300)).unwrap();
        assert_eq!(status.signal(), Some(libc::SIGKILL));
        assert_eq!(engine.stop().unwrap(), status);
    }

    /// The kernel sends the signal when the thread that started the process exits, which also
    /// happens if tensortop is killed.
    #[test]
    fn process_exits_together_with_the_thread_that_started_it() {
        let start = || launch("echo ready; exec sleep 60", None);
        let (engine, mut output) = thread::spawn(start).join().unwrap();
        assert!(["ready", ""].contains(&&*next_line(&mut output)));
        wait_for_exit(&engine.pid().to_string());
        assert_eq!(engine.stop().unwrap().signal(), Some(libc::SIGTERM));
    }

    #[test]
    fn missing_program_is_reported() {
        let mut command = Command::new("no-such-program");
        let error = LaunchedEngine::start(&mut command, None).err().unwrap();
        assert_eq!(error.kind(), io::ErrorKind::NotFound);
    }

    fn output_of(command: &mut Command) -> String {
        let output = command.output().unwrap();
        assert!(output.status.success());
        String::from_utf8(output.stdout).unwrap().trim().to_owned()
    }

    #[test]
    #[ignore = "needs root"]
    fn root_process_runs_as_the_given_user() {
        let own = |name: &str| std::env::var(name).ok()?.parse::<u32>().ok();
        // A system user, if the test wasn't started with sudo.
        let (uid, gid) = own("SUDO_UID").zip(own("SUDO_GID")).unwrap_or((1, 1));
        let entry = output_of(Command::new("getent").args(["passwd", &uid.to_string()]));
        let fields: Vec<&str> = entry.split(':').collect();
        let (name, home, shell) = (fields[0], fields[5], fields[6]);
        let groups = output_of(Command::new("id").args(["-G", name]));

        let script = "grep -E '^(Uid|Gid|CapEff|CapPrm):' /proc/$$/status; id -G; \
                      echo $USER $LOGNAME $HOME $SHELL; echo $EXTRA; echo end";
        let (reader, writer) = io::pipe().unwrap();
        let mut command = Command::new("sh");
        command.args(["-c", script]).stdout(writer);
        command.env("EXTRA", "is kept");
        let engine = LaunchedEngine::start(&mut command, Some((uid, gid))).unwrap();
        drop(command);
        let shown = io::read_to_string(reader).unwrap();
        assert!(engine.stop().unwrap().success());
        let sorted = |text: &str| {
            let mut all: Vec<u32> = text.split(' ').map(|id| id.parse().unwrap()).collect();
            all.sort_unstable();
            all
        };
        let lines: Vec<&str> = shown.lines().collect();
        assert_eq!(lines[0], format!("Uid:\t{uid}\t{uid}\t{uid}\t{uid}"));
        assert_eq!(lines[1], format!("Gid:\t{gid}\t{gid}\t{gid}\t{gid}"));
        assert_eq!(
            lines[2..4],
            ["CapPrm:\t0000000000000000", "CapEff:\t0000000000000000"]
        );
        assert_eq!(sorted(lines[4]), sorted(&groups));
        assert_eq!(lines[5], format!("{name} {name} {home} {shell}"));
        assert_eq!(lines[6..], ["is kept", "end"]);

        // This user has no entry in the user database.
        let (engine, output) = launch("id -u; id -G; echo $HOME", Some((54321, 54322)));
        let own_home = std::env::var("HOME").unwrap_or_default();
        assert_eq!(
            io::read_to_string(output).unwrap(),
            format!("54321\n54322\n{own_home}\n")
        );
        assert!(engine.stop().unwrap().success());
    }
}
