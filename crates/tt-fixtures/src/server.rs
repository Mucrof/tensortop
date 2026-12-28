use std::{
    fs::{self, File},
    io::{Error, Read, Result, Write},
    net::{TcpListener, TcpStream},
    ops::Deref,
    os::unix::{fs::FileExt, process::CommandExt},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::atomic::{AtomicBool, Ordering},
    thread,
    time::{Duration, Instant},
};

/// A running llama-server with two compute threads and one slot. The process is killed on drop, so
/// it also ends when a test fails.
#[derive(Debug)]
pub struct Server {
    program: Child,
    client: Client,
}

/// Sends requests to a llama-server.
#[derive(Clone, Copy, Debug)]
pub struct Client {
    port: u16,
}

/// Returns the program and the options of a llama-server that isn't running yet, and a client for
/// it. The program is in the directory `TENSORTOP_ENGINE_DIR`.
pub fn server_command() -> Result<(PathBuf, Vec<String>, Client)> {
    let engine = std::env::var_os("TENSORTOP_ENGINE_DIR")
        .ok_or_else(|| Error::other("TENSORTOP_ENGINE_DIR is not set"))?;
    // Binding port 0 and closing the socket again gives us a port that is currently free.
    let port = TcpListener::bind("127.0.0.1:0")?.local_addr()?.port();
    let options = ["-t", "2", "-c", "4096", "-np", "1", "--port"];
    let mut options: Vec<String> = options.map(str::to_owned).to_vec();
    options.push(port.to_string());
    let program = PathBuf::from(engine).join("llama-server");
    Ok((program, options, Client { port }))
}

impl Server {
    /// Starts the llama-server in the directory `TENSORTOP_ENGINE_DIR` and waits until it accepts
    /// requests.
    pub fn start(model: &Path, options: &[&str], variables: &[(&str, &str)]) -> Result<Server> {
        let variables = variables.iter().copied();
        Server::run(|server| server.arg("-m").arg(model).args(options).envs(variables))
    }

    /// Like [`Server::start`], but passes the model in an environment variable instead of on the
    /// command line. Its path can then only be found while the server has the file open or mapped.
    pub fn start_unnamed(model: &Path, options: &[&str]) -> Result<Server> {
        // ENGINE(llama.cpp b13710): common/arg.cpp LLAMA_ARG_MODEL
        Server::run(|server| server.env("LLAMA_ARG_MODEL", model).args(options))
    }

    /// Starts a server with this name in `argv[0]`, so a test can tell it apart from other engines.
    /// The name must start with `llama-server`, because tensortop ignores an `argv[0]` that doesn't
    /// begin with the process name in the kernel (`comm`). Without `-m` in `options`, no model is
    /// loaded.
    pub fn start_called(name: &str, options: &[&str]) -> Result<Server> {
        Server::run(|server| server.arg0(name).args(options))
    }

    /// Starts a server in router mode. It loads no model itself. When a request names a model in
    /// this directory, the router starts a child server for it. The children exit together with the
    /// router.
    /// ENGINE(llama.cpp b13710): tools/server/server-models.cpp
    pub fn start_router(models: &Path, options: &[&str]) -> Result<Server> {
        Server::run(|server| server.arg("--models-dir").arg(models).args(options))
    }

    fn run(with: impl FnOnce(&mut Command) -> &mut Command) -> Result<Server> {
        let (program, options, client) = server_command()?;
        let mut program = Command::new(program);
        program
            .args(options)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        let program = with(&mut program).spawn()?;
        let server = Server { program, client };
        server.wait_until_ready()?;
        Ok(server)
    }

    pub fn pid(&self) -> u32 {
        self.program.id()
    }

    /// Returns the bytes of the engine's code that differ between memory and file, for example the
    /// breakpoint of a uprobe. Needs root, because it reads `/proc/PID/mem`.
    pub fn modified_code(&self) -> Result<Vec<String>> {
        let own = |name: &str| format!("/proc/{}/{name}", self.pid());
        let program = fs::read_link(own("exe"))?;
        let memory = File::open(own("mem"))?;
        let number = |text: &str| u64::from_str_radix(text, 16).map_err(Error::other);
        let (mut changed, mut compared) = (Vec::new(), 0);
        for line in fs::read_to_string(own("maps"))?.lines() {
            let parts: Vec<&str> = line.split_whitespace().collect();
            let [range, mode, offset, _, _, path] = parts[..] else {
                continue;
            };
            // llama.cpp's shared libraries are in the same directory as the program. A static build
            // has none.
            if !mode.contains('x') || Path::new(path).parent() != program.parent() {
                continue;
            }
            let (start, end) = range.split_once('-').unwrap_or_default();
            let (start, end) = (number(start)?, number(end)?);
            let mut in_memory = vec![0; usize::try_from(end - start).unwrap_or(0)];
            memory.read_exact_at(&mut in_memory, start)?;
            // The last page of a mapping can extend past the end of the file.
            let mut in_file = vec![0; in_memory.len()];
            let bytes = File::open(path)?.read_at(&mut in_file, number(offset)?)?;
            let differs = |at: &usize| in_memory[*at] != in_file[*at];
            let describe = |at| format!("{path} at {at:#x}: {:#x}", in_memory[at]);
            changed.extend((0..bytes).filter(differs).map(describe));
            compared += 1;
        }
        if compared == 0 {
            return Err(Error::other(
                "found no code of the engine in its memory map",
            ));
        }
        Ok(changed)
    }
}

impl Deref for Server {
    type Target = Client;

    fn deref(&self) -> &Client {
        &self.client
    }
}

impl Client {
    /// Waits until the server accepts requests.
    pub fn wait_until_ready(&self) -> Result<()> {
        let started = Instant::now();
        while !self.is_ready() {
            if started.elapsed() > Duration::from_secs(20) {
                return Err(Error::other("llama-server did not start within 20 seconds"));
            }
            thread::sleep(Duration::from_millis(50));
        }
        Ok(())
    }

    fn is_ready(&self) -> bool {
        self.request("GET /health", "")
            .is_ok_and(|answer| answer.contains(" 200 "))
    }

    fn request(&self, what: &str, body: &str) -> Result<String> {
        let mut stream = TcpStream::connect(("127.0.0.1", self.port))?;
        let length = body.len();
        write!(
            stream,
            "{what} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n\
             Content-Length: {length}\r\nConnection: close\r\n\r\n{body}"
        )?;
        let mut answer = String::new();
        stream.read_to_string(&mut answer)?;
        Ok(answer)
    }

    /// Generates `tokens` tokens after this prompt with greedy sampling. Returns whether the
    /// request succeeded.
    pub fn complete(&self, prompt: &[u32], tokens: usize) -> Result<bool> {
        self.complete_with("", prompt, tokens)
    }

    /// Same as [`Server::complete`], for the model with this name. Only a router looks at the name.
    pub fn complete_with(&self, model: &str, prompt: &[u32], tokens: usize) -> Result<bool> {
        let body = format!(
            r#"{{"model":"{model}","prompt":{prompt:?},"n_predict":{tokens},"temperature":0,"cache_prompt":false,"ignore_eos":true}}"#
        );
        let answer = self.request("POST /completion", &body)?;
        Ok(answer.starts_with("HTTP/1.1 200 "))
    }

    /// Asks a router to stop the child server of this model, without waiting for it to exit.
    /// Returns false if it isn't running.
    pub fn unload(&self, model: &str) -> Result<bool> {
        let body = format!(r#"{{"model":"{model}"}}"#);
        let answer = self.request("POST /models/unload", &body)?;
        Ok(answer.starts_with("HTTP/1.1 200 "))
    }

    /// Waits until the server has unloaded its idle model. It only does that if it was started with
    /// `--sleep-idle-seconds`. The next completion request loads the model again, but polling
    /// `/props` as done here doesn't.
    pub fn wait_until_asleep(&self) -> Result<()> {
        let started = Instant::now();
        while !self
            .request("GET /props", "")?
            .contains(r#""is_sleeping":true"#)
        {
            if started.elapsed() > Duration::from_secs(20) {
                return Err(Error::other(
                    "llama-server did not unload its model within 20 seconds",
                ));
            }
            thread::sleep(Duration::from_millis(50));
        }
        Ok(())
    }

    /// Keeps the server generating while `callback` runs, and stops when `callback` returns or
    /// panics.
    pub fn busy_during<T>(&self, callback: impl FnOnce() -> T) -> T {
        self.busy_with("", callback)
    }

    /// Same as [`Server::busy_during`], for the model with this name. Only a router looks at the
    /// name.
    pub fn busy_with<T>(&self, model: &str, callback: impl FnOnce() -> T) -> T {
        let over = AtomicBool::new(false);
        thread::scope(|scope| {
            scope.spawn(|| {
                while !over.load(Ordering::Relaxed) {
                    assert!(
                        self.complete_with(model, &[1, 2, 3], 100)
                            .is_ok_and(|has_dropped| has_dropped)
                    );
                }
            });
            let _stop_on_drop = SetOnDrop(&over);
            callback()
        })
    }
}

struct SetOnDrop<'a>(&'a AtomicBool);

impl Drop for SetOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.program.kill();
        let _ = self.program.wait();
    }
}
