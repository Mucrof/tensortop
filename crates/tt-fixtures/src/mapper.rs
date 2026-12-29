//! A program without ggml that maps a model file.

use std::{
    ffi::OsStr,
    fs,
    io::{BufRead, BufReader, Error, Result, Write},
    path::Path,
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
};

/// Prints "done" when it has mapped the file, and after each command:
///
/// - `read START END` reads one byte of each page in this range of the file.
/// - `unmap OFFSET` removes the page table entry of one page, as the kernel does when it evicts the
///   page. The next access maps it again.
/// - `flush` flushes the TLB, and adds new pages to the LRU lists.
/// - `fill` reads many other pages, which replace those of the file in the TLB. This isn't a TLB
///   flush by the kernel.
/// - `load PATH` loads a library.
/// - `start` runs the program from the other arguments as a child process.
/// - `close` closes the file, as llama.cpp does when it has loaded the model. Until then the file
///   stays open, as with Python's `mmap` module.
const PROGRAM: &str = r#"
    #define _GNU_SOURCE
    #include <dlfcn.h>
    #include <fcntl.h>
    #include <sched.h>
    #include <signal.h>
    #include <stdio.h>
    #include <string.h>
    #include <sys/mman.h>
    #include <sys/prctl.h>
    #include <sys/stat.h>
    #include <unistd.h>

    static void run(char ** arguments) {
        int nothing = open("/dev/null", O_RDWR);
        for (int number = 0; number < 3; number++) dup2(nothing, number);
        prctl(PR_SET_PDEATHSIG, SIGKILL);
        execv(arguments[0], arguments);
        _exit(1);
    }

    static int flush(void) {
        size_t size = 64 * sysconf(_SC_PAGESIZE);
        int flags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE;
        void * other = mmap(0, size, PROT_READ | PROT_WRITE, flags, -1, 0);
        /* Each CPU collects new pages before it adds them to an LRU list, and until then the kernel
         * can't clear their accessed bits. MADV_COLD adds those of the current CPU.
         * KERNEL(7.0, 7.4): mm/madvise.c madvise_cold */
        cpu_set_t all, one;
        if (other == MAP_FAILED || sched_getaffinity(0, sizeof all, &all)) return 1;
        for (int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
            if (!CPU_ISSET(cpu, &all)) continue;
            CPU_ZERO(&one);
            CPU_SET(cpu, &one);
            if (sched_setaffinity(0, sizeof one, &one) || madvise(other, 1, MADV_COLD)) return 1;
        }
        /* If an entry is still in the TLB, the CPU doesn't set its accessed bit again. Unmapping
         * more than 33 pages flushes the whole TLB on x86. mprotect on the file would do that too,
         * but if one page of a folio has the bit, it sets the bits of the others.
         * KERNEL(7.0, 7.4): arch/x86/mm/tlb.c tlb_single_page_flush_ceiling, mm/mprotect.c
         * mprotect_folio_pte_batch */
        return sched_setaffinity(0, sizeof all, &all) || munmap(other, size);
    }

    static int fill(void) {
        /* Eight times as many as the TLB of any current CPU can hold. They are all mapped to the
         * same page of zeros. */
        enum { PAGES = 32768 };
        static volatile const char * other;
        size_t size = sysconf(_SC_PAGESIZE);
        if (!other) {
            int flags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE;
            other = mmap(0, PAGES * size, PROT_READ, flags, -1, 0);
            if (other == MAP_FAILED) return 1;
            madvise((void *) other, PAGES * size, MADV_NOHUGEPAGE);
        }
        for (size_t page = 0; page < PAGES; page++) other[page * size];
        return 0;
    }

    int main(int count, char ** arguments) {
        struct stat info;
        int file = open(arguments[1], O_RDONLY);
        if (file < 0 || fstat(file, &info)) return 1;
        volatile const char * data = mmap(0, info.st_size, PROT_READ, MAP_SHARED, file, 0);
        if (data == MAP_FAILED) return 1;
        /* Each page gets a separate page table entry, regardless of how the kernel has read the
         * file. This fails if the kernel has no huge pages. */
        madvise((void *) data, info.st_size, MADV_NOHUGEPAGE);
        for (char line[4096], path[4096] = "";;) {
            puts("done");
            fflush(stdout);
            if (!fgets(line, sizeof line, stdin)) return 0;
            size_t start, end;
            if (sscanf(line, "read %zu %zu", &start, &end) == 2) {
                for (; start < end; start += sysconf(_SC_PAGESIZE)) data[start];
            } else if (sscanf(line, "unmap %zu", &start) == 1) {
                size_t size = sysconf(_SC_PAGESIZE);
                if (madvise((void *) (data + start), size, MADV_DONTNEED)) return 1;
            } else if (!strcmp(line, "flush\n")) {
                if (flush()) return 1;
            } else if (!strcmp(line, "fill\n")) {
                if (fill()) return 1;
            } else if (sscanf(line, "load %4095[^\n]", path) == 1) {
                if (!dlopen(path, RTLD_NOW)) return 1;
            } else if (!strcmp(line, "start\n") && count > 2) {
                if (!fork()) run(arguments + 2);
            } else if (!strcmp(line, "close\n")) {
                if (close(file)) return 1;
            } else {
                return 1;
            }
        }
    }
"#;

/// A process without ggml that has mapped a model file. It is killed on drop.
#[derive(Debug)]
pub struct Mapper {
    process: Child,
    /// `None` once it was told to exit.
    input: Option<ChildStdin>,
    output: BufReader<ChildStdout>,
}

impl Mapper {
    /// Compiles the program in the directory of `file` and starts it. `child` is the program that
    /// [`Mapper::start_child`] runs, followed by its arguments.
    pub fn start(file: &Path, child: &[&OsStr]) -> Result<Mapper> {
        let program = file.with_file_name("mapper");
        let source = program.with_extension("c");
        fs::write(&source, PROGRAM)?;
        let mut compiler = Command::new("cc");
        let compiler = compiler.arg("-o").args([&program, &source]).arg("-ldl");
        if !compiler.status()?.success() {
            return Err(Error::other("cannot compile the program"));
        }
        let mut process = Command::new(&program)
            .arg(file)
            .args(child)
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

    /// Removes the page table entry of the page at this offset in the file. The next access maps it
    /// again.
    pub fn unmap_page(&mut self, offset: u64) -> Result<()> {
        self.run(&format!("unmap {offset}"))
    }

    /// Makes sure that the kernel can clear the accessed bits of all pages that were read, and that
    /// the next access to a page sets its bit.
    pub fn flush(&mut self) -> Result<()> {
        self.run("flush")
    }

    /// Makes sure that the next access to a page of the file sets its accessed bit, like
    /// [`Mapper::flush`], but the kernel doesn't flush the TLB.
    pub fn fill_tlb(&mut self) -> Result<()> {
        self.run("fill")
    }

    pub fn load_library(&mut self, library: &Path) -> Result<()> {
        self.run(&format!("load {}", library.display()))
    }

    /// Starts the child process. It is killed when this process exits.
    pub fn start_child(&mut self) -> Result<()> {
        self.run("start")
    }

    /// Closes the file. It stays mapped.
    pub fn close_file(&mut self) -> Result<()> {
        self.run("close")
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
