//! A terminal for tests. The program `script` of util-linux makes a pseudo-terminal, and a shell in
//! it runs one command. The standard library cannot make a terminal.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use rustix::termios::{Winsize, tcsetwinsize};

/// How long a test waits for something that has to happen. It takes a moment only, but other
/// programs can keep the machine busy.
pub const PATIENCE: Duration = Duration::from_secs(30);

pub struct Terminal {
    script: Child,
    keys: ChildStdin,
    output: Arc<Mutex<Vec<u8>>>,
    place: PathBuf,
}

/// How the command has ended.
pub struct Ended {
    /// As the shell gives it: 128 and the number of the signal that ended the command.
    pub status: String,
    /// The settings of the terminal, before the command and after it.
    pub settings: [String; 2],
}

impl Terminal {
    /// Runs a command in a terminal of 80 by 24. It begins in the directory `place`, which belongs to
    /// this test alone.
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
            .expect("the program script of util-linux makes the terminal");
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

    /// Sets the size and nothing else. The program `stty` also sets the modes of the terminal. For that
    /// it waits as long as a write of the command does, and when it is killed meanwhile, the kernel does
    /// not let it end.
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

    /// The number of the command's process.
    pub fn pid(&self) -> String {
        self.told("pid")
    }

    /// Sends a signal to the command. When it has ended already, nothing happens.
    pub fn signal(&self, signal: &str) {
        let _ = Command::new("kill")
            .args(["-s", signal, &self.pid()])
            .stderr(Stdio::null())
            .status();
    }

    /// From now on nobody takes what the command writes. Returns when a write of the command waits
    /// for somebody who does. The command has to draw anew when the size changes.
    pub fn stop_reading(&self) {
        run(&format!("kill -s STOP {}", self.script.id()));
        let start = Instant::now();
        for columns in 100.. {
            let before = self.written_bytes();
            self.resize(columns, 40);
            // A picture takes much less than this second.
            let second = Instant::now() + Duration::from_secs(1);
            while self.written_bytes() == before && Instant::now() < second {
                thread::sleep(Duration::from_millis(1));
            }
            if self.written_bytes() == before {
                return;
            }
            assert!(start.elapsed() < PATIENCE, "the terminal takes everything");
        }
    }

    pub fn read_on(&self) {
        run(&format!("kill -s CONT {}", self.script.id()));
    }

    /// Takes the terminal away.
    pub fn close(&mut self) {
        self.script.kill().unwrap();
    }

    /// How much the command has written, to whatever file. A write that waits does not count yet.
    /// None when the command has ended.
    pub fn written_bytes(&self) -> Option<u64> {
        let counters = fs::read_to_string(self.process().join("io")).ok()?;
        let line = counters
            .lines()
            .find_map(|line| line.strip_prefix("wchar: "));
        line?.parse().ok()
    }

    /// Whether the command holds this file open.
    pub fn has_open(&self, name: &str) -> bool {
        let files = fs::read_dir(self.process().join("fd")).unwrap();
        let mut paths = files.filter_map(|file| fs::read_link(file.ok()?.path()).ok());
        paths.any(|path| path.ends_with(name))
    }

    /// Whether the command still runs. One that has ended can wait for its parent to look at it, and
    /// has no program any more.
    pub fn runs(&self) -> bool {
        fs::read_link(self.process().join("exe")).is_ok()
    }

    fn process(&self) -> PathBuf {
        Path::new("/proc").join(self.pid())
    }

    pub fn shown(&self) -> Shown {
        show(&self.output.lock().unwrap())
    }

    /// Waits until this is on the terminal.
    pub fn wait_for(&self, text: &str) {
        let start = Instant::now();
        loop {
            let shown = self.shown().text();
            if shown.contains(text) {
                return;
            }
            assert!(
                start.elapsed() < PATIENCE,
                "waited in vain for {text:?} on this terminal:\n{shown}"
            );
            thread::sleep(Duration::from_millis(5));
        }
    }

    /// Waits until the command has ended.
    pub fn ended(&self) -> Ended {
        Ended {
            status: self.told("status"),
            settings: [self.told("before"), self.told("after")],
        }
    }

    /// Waits until the command has ended, and gives what it leaves behind on the terminal.
    pub fn left(self) -> Shown {
        // The shell writes this last, so everything before it has arrived as well.
        self.wait_for("the end");
        self.shown()
    }

    /// The line that the shell has written into this file.
    fn told(&self, file: &str) -> String {
        let read = || fs::read_to_string(self.place.join(file)).unwrap_or_default();
        wait(&format!("a line in the file {file}"), || {
            read().ends_with('\n')
        });
        read().trim().to_owned()
    }
}

impl Drop for Terminal {
    /// A test that fails leaves no process behind: the end of the terminal ends the command.
    fn drop(&mut self) {
        let _ = self.script.kill();
        let _ = self.script.wait();
    }
}

/// An empty directory for the files of one test.
pub fn place(test: &str) -> PathBuf {
    let place = Path::new(env!("CARGO_TARGET_TMPDIR")).join(test);
    let _ = fs::remove_dir_all(&place);
    fs::create_dir_all(&place).unwrap();
    place
}

pub fn wait(what: &str, mut reached: impl FnMut() -> bool) {
    let start = Instant::now();
    while !reached() {
        assert!(start.elapsed() < PATIENCE, "waited in vain for {what}");
        thread::sleep(Duration::from_millis(5));
    }
}

fn run(command: &str) {
    let status = Command::new("sh").args(["-c", command]).status().unwrap();
    assert!(status.success(), "{command}: {status}");
}

/// What a terminal shows.
#[derive(Default)]
pub struct Shown {
    /// The ordinary screen and the other one, which a program can switch to and back.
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

/// What a terminal shows after these bytes. This knows the sequences that the program has a reason
/// to write and fails on every other one, so none can hide in a name.
fn show(output: &[u8]) -> Shown {
    let text = String::from_utf8_lossy(output);
    let mut shown = Shown::default();
    let (mut row, mut column) = (0, 0);
    let mut rest = text.as_ref();
    while let Some(c) = rest.chars().next() {
        rest = &rest[c.len_utf8()..];
        match c {
            '\u{1b}' => {
                // A sequence whose end has not arrived yet.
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
                        let (r, c) = place.unwrap_or_else(|| panic!("a sequence {sequence:?}"));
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
                assert!(!c.is_control(), "a control character {c:?}");
                shown.put(row, column, c);
                column += 1;
            }
        }
    }
    shown
}
