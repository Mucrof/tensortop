//! A program without ggml that maps a model file.

use std::{
    fs,
    io::{BufRead, BufReader, Error, Result, Write},
    path::Path,
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
};

/// Prints "done" when it has mapped the file, and after each command. `read START END` reads one
/// byte of each page in this range of the file. The file stays open, as with Python's `mmap` module.
const PROGRAM: &str = r#"
    #include <fcntl.h>
    #include <stdio.h>
    #include <sys/mman.h>
    #include <sys/stat.h>
    #include <unistd.h>

    int main(int count, char ** arguments) {
        struct stat info;
        int file = open(arguments[1], O_RDONLY);
        if (file < 0 || fstat(file, &info)) return 1;
        volatile const char * data = mmap(0, info.st_size, PROT_READ, MAP_SHARED, file, 0);
        if (data == MAP_FAILED) return 1;
        for (char line[100];;) {
            puts("done");
            fflush(stdout);
            if (!fgets(line, sizeof line, stdin)) return 0;
            size_t start, end;
            if (sscanf(line, "read %zu %zu", &start, &end) != 2) return 1;
            for (; start < end; start += sysconf(_SC_PAGESIZE)) data[start];
        }
    }
"#;

/// A process without ggml that has mapped a model file and keeps it open. It is killed on drop.
#[derive(Debug)]
pub struct Mapper {
    process: Child,
    /// `None` once it was told to exit.
    input: Option<ChildStdin>,
    output: BufReader<ChildStdout>,
}

impl Mapper {
    /// Compiles the program in the directory of `file` and starts it.
    pub fn start(file: &Path) -> Result<Mapper> {
        let program = file.with_file_name("mapper");
        let source = program.with_extension("c");
        fs::write(&source, PROGRAM)?;
        let mut compiler = Command::new("cc");
        if !compiler
            .arg("-o")
            .args([&program, &source])
            .status()?
            .success()
        {
            return Err(Error::other("cannot compile the program"));
        }
        let mut process = Command::new(&program)
            .arg(file)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let output = process.stdout.take().ok_or(Error::other("no output"))?;
        let mut mapper = Mapper {
            input: process.stdin.take(),
            output: BufReader::new(output),
            process,
        };
        mapper.wait_until_done()?;
        Ok(mapper)
    }

    pub fn pid(&self) -> u32 {
        self.process.id()
    }

    /// Reads one byte of each page in this range of the file.
    pub fn read(&mut self, start: u64, end: u64) -> Result<()> {
        self.run(&format!("read {start} {end}"))
    }

    /// Makes the process exit and waits for it.
    pub fn exit(mut self) -> Result<()> {
        self.input = None;
        self.process.wait().map(drop)
    }

    fn run(&mut self, command: &str) -> Result<()> {
        let input = self.input.as_mut().ok_or(Error::other("it has exited"))?;
        writeln!(input, "{command}")?;
        self.wait_until_done()
    }

    fn wait_until_done(&mut self) -> Result<()> {
        let mut line = String::new();
        self.output.read_line(&mut line)?;
        match line.as_str() {
            "done\n" => Ok(()),
            _ => Err(Error::other(format!("the program failed: {line:?}"))),
        }
    }
}

impl Drop for Mapper {
    fn drop(&mut self) {
        let _ = self.process.kill();
        let _ = self.process.wait();
    }
}
