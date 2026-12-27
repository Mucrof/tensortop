//! A pseudo-terminal for tests. The standard library can't create one, so this uses `script` from
//! util-linux, which runs a shell with a single command.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use rustix::termios::{Winsize, tcsetwinsize};

/// How long a test waits before it fails. Normally this takes a moment, but the machine may be
/// busy.
pub const PATIENCE: Duration = Duration::from_secs(30);

pub struct Terminal {
    script: Child,
    keys: ChildStdin,
    output: Arc<Mutex<Vec<u8>>>,
    place: PathBuf,
}

/// How the command has ended.
pub struct Ended {
    /// Exit status as reported by the shell: 128 plus the signal number after a signal.
    pub status: String,
    /// The output of `stty -g` before and after the command.
    pub settings: [String; 2],
}

impl Terminal {
    /// Runs a command in a terminal of 80 by 24 characters. Its working directory is `place`, which
    /// must not be shared with other tests.
    pub fn start(place: &Path, command: &[&str]) -> Terminal {
        let quoted: Vec<String> = command
            .iter()
            .map(|word| format!("'{}'", word.replace('\'', r"'\''")))
            .collect();
        let shell = format!(
            "stty rows 24 cols 80; stty -g > before; echo \"$(tty)\" > name\n\
             sh -c 'echo $$ > pid; exec \"$@\"' sh {}\n\
             echo $? > status; stty -g > after; echo the end\n",
            quoted.join(" ")
        );
        fs::write(place.join("commands"), shell).unwrap();
        let mut script = Command::new("script")
            .args([
                "--quiet",
                "--flush",
                "--command",
                "sh commands",
                "/dev/null",
            ])
            .current_dir(place)
            .env("SHELL", "/bin/sh")
            .env("TERM", "xterm-256color")
            .env_remove("COLORTERM")
            .env_remove("NO_COLOR")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("this test needs `script` from util-linux");
        let keys = script.stdin.take().unwrap();
        let mut from = script.stdout.take().unwrap();
        let output = Arc::new(Mutex::new(Vec::new()));
        let into = Arc::clone(&output);
        thread::spawn(move || {
            let mut bytes = [0; 4096];
            while let Ok(count @ 1..) = from.read(&mut bytes) {
                into.lock().unwrap().extend(&bytes[..count]);
            }
        });
        Terminal {
            script,
            keys,
            output,
            place: place.to_owned(),
        }
    }

    pub fn press(&mut self, keys: &str) {
        self.keys.write_all(keys.as_bytes()).unwrap();
        self.keys.flush().unwrap();
    }

    /// Sets only the size. `stty` would also set the terminal modes, and for that the kernel waits
    /// until all output has been written. If `stty` is killed while it waits, it can't exit.
    ///
    /// KERNEL(7.0, 7.4): drivers/tty/tty_ioctl.c set_termios
    pub fn resize(&self, columns: u16, rows: u16) {
        let size = Winsize {
            ws_row: rows,
            ws_col: columns,
            ws_xpixel: 0,
            ws_ypixel: 0,
        };
        let terminal = File::open(self.told("name")).unwrap();
        tcsetwinsize(terminal, size).unwrap();
    }

    /// The PID of the command.
    pub fn pid(&self) -> String {
        self.told("pid")
    }

    /// Sends a signal to the command, unless it has exited already.
    pub fn signal(&self, signal: &str) {
        let _ = Command::new("kill")
            .args(["-s", signal, &self.pid()])
            .stderr(Stdio::null())
            .status();
    }

    /// Stops reading the output of the command, and returns once a write of the command blocks.
    /// This relies on the command drawing a new picture after each change of the size.
    pub fn stop_reading(&self) {
        run(&format!("kill -s STOP {}", self.script.id()));
        let start = Instant::now();
        for columns in 100.. {
            let before = self.written_bytes();
            self.resize(columns, 40);
            // Drawing a picture takes much less than a second.
            let second = Instant::now() + Duration::from_secs(1);
            while self.written_bytes() == before && Instant::now() < second {
                thread::sleep(Duration::from_millis(1));
            }
            if self.written_bytes() == before {
                return;
            }
            assert!(start.elapsed() < PATIENCE, "the command never blocks");
        }
    }

    pub fn read_on(&self) {
        run(&format!("kill -s CONT {}", self.script.id()));
    }

    /// Closes the terminal.
    pub fn close(&mut self) {
        self.script.kill().unwrap();
    }

    /// Number of bytes that the command has written to any file, or `None` if it has exited. A
    /// blocked write is not included.
    pub fn written_bytes(&self) -> Option<u64> {
        let counters = fs::read_to_string(self.process().join("io")).ok()?;
        let line = counters
            .lines()
            .find_map(|line| line.strip_prefix("wchar: "));
        line?.parse().ok()
    }

    /// Whether the command has this file open.
    pub fn has_open(&self, name: &str) -> bool {
        let files = fs::read_dir(self.process().join("fd")).unwrap();
        let mut paths = files.filter_map(|file| fs::read_link(file.ok()?.path()).ok());
        paths.any(|path| path.ends_with(name))
    }

    /// Whether the command is still running. A zombie process has no executable.
    pub fn runs(&self) -> bool {
        fs::read_link(self.process().join("exe")).is_ok()
    }

    fn process(&self) -> PathBuf {
        Path::new("/proc").join(self.pid())
    }

    pub fn shown(&self) -> Shown {
        show(&self.output.lock().unwrap())
    }

    /// Waits until this text is on the terminal.
    pub fn wait_for(&self, text: &str) {
        let start = Instant::now();
        loop {
            let shown = self.shown().text();
            if shown.contains(text) {
                return;
            }
            assert!(
                start.elapsed() < PATIENCE,
                "timed out waiting for {text:?} on this terminal:\n{shown}"
            );
            thread::sleep(Duration::from_millis(5));
        }
    }

    /// Waits until the command has exited.
    pub fn ended(&self) -> Ended {
        Ended {
            status: self.told("status"),
            settings: [self.told("before"), self.told("after")],
        }
    }

    /// Waits until the command has exited, and returns what is left on the terminal.
    pub fn left(self) -> Shown {
        // The shell prints this last, so everything before it has arrived as well.
        self.wait_for("the end");
        self.shown()
    }

    /// Waits for the shell to write a line to this file, and returns it.
    fn told(&self, file: &str) -> String {
        let read = || fs::read_to_string(self.place.join(file)).unwrap_or_default();
        wait(&format!("a line in the file {file}"), || {
            read().ends_with('\n')
        });
        read().trim().to_owned()
    }
}

impl Drop for Terminal {
    /// Closing the terminal ends the command, so a failed test leaves no process behind.
    fn drop(&mut self) {
        let _ = self.script.kill();
        let _ = self.script.wait();
    }
}

/// Creates an empty directory for one test.
pub fn place(test: &str) -> PathBuf {
    let place = Path::new(env!("CARGO_TARGET_TMPDIR")).join(test);
    let _ = fs::remove_dir_all(&place);
    fs::create_dir_all(&place).unwrap();
    place
}

pub fn wait(what: &str, mut reached: impl FnMut() -> bool) {
    let start = Instant::now();
    while !reached() {
        assert!(start.elapsed() < PATIENCE, "timed out waiting for {what}");
        thread::sleep(Duration::from_millis(5));
    }
}

fn run(command: &str) {
    let status = Command::new("sh").args(["-c", command]).status().unwrap();
    assert!(status.success(), "{command}: {status}");
}

/// The state of a terminal.
#[derive(Default)]
pub struct Shown {
    /// The normal and the alternate screen.
    screens: [Vec<Vec<char>>; 2],
    other: usize,
    pub cursor_hidden: bool,
}

impl Shown {
    pub fn on_other_screen(&self) -> bool {
        self.other == 1
    }

    pub fn lines(&self) -> Vec<String> {
        let line = |line: &Vec<char>| line.iter().collect::<String>().trim_end().to_owned();
        self.screens[self.other].iter().map(line).collect()
    }

    pub fn text(&self) -> String {
        self.lines().join("\n")
    }

    fn put(&mut self, row: usize, column: usize, c: char) {
        let screen = &mut self.screens[self.other];
        screen.resize(screen.len().max(row + 1), Vec::new());
        let line = &mut screen[row];
        line.resize(line.len().max(column + 1), ' ');
        line[column] = c;
    }
}

/// Interprets the output of a command. Only the escape sequences that the program is supposed to
/// write are allowed, so a file name can't smuggle in others.
fn show(output: &[u8]) -> Shown {
    let text = String::from_utf8_lossy(output);
    let mut shown = Shown::default();
    let (mut row, mut column) = (0, 0);
    let mut rest = text.as_ref();
    while let Some(c) = rest.chars().next() {
        rest = &rest[c.len_utf8()..];
        match c {
            '\u{1b}' => {
                // The rest of the sequence has not arrived yet.
                let Some(end) = rest.find(|c: char| c.is_ascii_alphabetic()) else {
                    break;
                };
                let sequence = &rest[..=end];
                rest = &rest[end + 1..];
                match sequence {
                    "[?1049h" => (shown.other, shown.screens[1]) = (1, Vec::new()),
                    "[?1049l" => shown.other = 0,
                    "[?25l" => shown.cursor_hidden = true,
                    "[?25h" => shown.cursor_hidden = false,
                    "[2J" => shown.screens[shown.other].clear(),
                    _ if sequence.ends_with('m') => {}
                    _ => {
                        let place = sequence.strip_prefix('[').and_then(|s| s.strip_suffix('H'));
                        let place = place.and_then(|place| place.split_once(';'));
                        let (r, c) = place
                            .unwrap_or_else(|| panic!("unexpected escape sequence {sequence:?}"));
                        (row, column) = (
                            r.parse::<usize>().unwrap() - 1,
                            c.parse::<usize>().unwrap() - 1,
                        );
                    }
                }
            }
            '\r' => column = 0,
            '\n' => row += 1,
            c => {
                assert!(!c.is_control(), "unexpected control character {c:?}");
                shown.put(row, column, c);
                column += 1;
            }
        }
    }
    shown
}
