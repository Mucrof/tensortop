use std::{
    fs::{self, File},
    io::{Error, Read, Result, Write},
    net::{TcpListener, TcpStream},
    ops::Deref,
    os::unix::{fs::FileExt, process::CommandExt},
    path::{Path, PathBuf},
    process::{Child, ChildStderr, Command, Stdio},
    sync::{
        OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use crate::{encoders::Media, routed::token_text};

/// Stands for an image or for audio in the text of a request. By default, the current server uses a
/// random text.
// ENGINE(llama.cpp b13710): tools/server/server-common.cpp get_media_marker
const MEDIA_MARKER: &str = "<__media__>";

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

/// Encodes bytes as text, as the server expects images and audio.
fn base64(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let encode = |group: &[u8]| {
        let bits = (0..3).fold(0_u32, |bits, at| {
            bits << 8 | u32::from(group.get(at).copied().unwrap_or(0))
        });
        // Each group of three bytes becomes four digits. Those without any input are replaced by "=".
        let digits = [18, 12, 6, 0].map(|shift| char::from(DIGITS[(bits >> shift & 63) as usize]));
        let used = group.len() + 1;
        let padding = ["", "=", "=="][4 - used];
        digits[..used].iter().collect::<String>() + padding
    };
    bytes.chunks(3).map(encode).collect()
}

/// Returns the directory with the engine for the tests, which is set in `TENSORTOP_ENGINE_DIR`.
pub fn engine_directory() -> Result<PathBuf> {
    let engine = std::env::var_os("TENSORTOP_ENGINE_DIR");
    let engine = engine.ok_or_else(|| Error::other("TENSORTOP_ENGINE_DIR is not set"))?;
    Ok(PathBuf::from(engine))
}

/// Returns the path of the llama-server in the directory `TENSORTOP_ENGINE_DIR`.
fn server_path() -> Result<PathBuf> {
    Ok(engine_directory()?.join("llama-server"))
}

/// Returns the program and the options of a llama-server that isn't running yet, and a client for
/// it. The program is in the directory `TENSORTOP_ENGINE_DIR`.
pub fn server_command() -> Result<(PathBuf, Vec<String>, Client)> {
    let (options, client) = server_options()?;
    Ok((server_path()?, options, client))
}

fn server_options() -> Result<(Vec<String>, Client)> {
    // Binding port 0 and closing the socket again gives us a port that is currently free.
    let port = TcpListener::bind("127.0.0.1:0")?.local_addr()?.port();
    let options = ["-t", "2", "-c", "4096", "-np", "1", "--port"];
    let mut options: Vec<String> = options.map(str::to_owned).to_vec();
    options.push(port.to_string());
    if is_ik_llama_cpp()? {
        // Otherwise the server writes the file llama.log into the current directory.
        options.push("--log-disable".to_owned());
    }
    Ok((options, Client { port }))
}

/// Returns the help text of the llama-server in `TENSORTOP_ENGINE_DIR`, which shows the options that
/// it has.
fn help() -> Result<&'static str> {
    static HELP: OnceLock<String> = OnceLock::new();
    if let Some(help) = HELP.get() {
        return Ok(help);
    }
    let output = Command::new(server_path()?).arg("--help").output()?;
    Ok(HELP.get_or_init(|| String::from_utf8_lossy(&output.stdout).into_owned()))
}

/// Returns whether the engine in `TENSORTOP_ENGINE_DIR` is ik_llama.cpp, which only repacks tensors
/// if it is told to.
/// ENGINE(ik_llama.cpp 34eb4f67): common/common.cpp gpt_params_find_arg
pub fn is_ik_llama_cpp() -> Result<bool> {
    Ok(help()?.contains("--run-time-repack"))
}

/// Translates the options about loading a model for ik_llama.cpp, and for older versions of
/// llama.cpp without `--load-mode`.
fn translated<'a>(options: &[&'a str]) -> Result<Vec<&'a str>> {
    if help()?.contains("--load-mode") {
        return Ok(options.to_vec());
    }
    let is_ik_llama_cpp = is_ik_llama_cpp()?;
    let mut translated = Vec::new();
    let mut options = options.iter();
    while let Some(option) = options.next() {
        match *option {
            "--no-repack" if is_ik_llama_cpp => {}
            "--load-mode" => match options.next() {
                Some(&"mmap") => {}
                // Repacks the tensors after copying them. llama.cpp does this by default.
                Some(&"none") if is_ik_llama_cpp => translated.push("--run-time-repack"),
                Some(&"none") => translated.push("--no-mmap"),
                Some(&"dio") if !is_ik_llama_cpp => translated.push("--direct-io"),
                other => {
                    let reason = format!("this engine has no load mode {other:?}");
                    return Err(Error::other(reason));
                }
            },
            other => translated.push(other),
        }
    }
    Ok(translated)
}

impl Server {
    /// Starts the llama-server in the directory `TENSORTOP_ENGINE_DIR` and waits until it accepts
    /// requests.
    pub fn start(model: &Path, options: &[&str], variables: &[(&str, &str)]) -> Result<Server> {
        let (options, variables) = (translated(options)?, variables.iter().copied());
        Server::run(|server| server.arg("-m").arg(model).args(options).envs(variables))
    }

    /// Starts the llama-server in the directory `TENSORTOP_GPU_ENGINE_DIR`, which needs a build
    /// with Vulkan, and waits until it accepts requests. All layers are on the first device. Without
    /// a GPU, this can also be the software driver of Mesa.
    pub fn start_on_gpu(
        model: &Path,
        options: &[&str],
        variables: &[(&str, &str)],
    ) -> Result<Server> {
        let engine = std::env::var_os("TENSORTOP_GPU_ENGINE_DIR");
        let engine = engine.ok_or_else(|| Error::other("TENSORTOP_GPU_ENGINE_DIR is not set"))?;
        // ENGINE(llama.cpp b13710): .github/workflows/build-vulkan.yml disables these two functions
        // for the software driver. It is only used if its device is selected explicitly.
        let for_driver = [
            ("GGML_VK_VISIBLE_DEVICES", "0"),
            ("GGML_VK_DISABLE_F16", "1"),
            ("GGML_VK_DISABLE_COOPMAT", "1"),
            ("LP_NUM_THREADS", "2"),
        ];
        Server::run_program(&Path::new(&engine).join("llama-server"), |server| {
            let server = server.arg("-m").arg(model).args(["--gpu-layers", "99"]);
            let server = server.args(options).envs(for_driver);
            server.envs(variables.iter().copied())
        })
    }

    /// Like [`Server::start`], but passes the model in an environment variable instead of on the
    /// command line. If the server has copied the model, its path is then only in its memory.
    pub fn start_unnamed(
        model: &Path,
        options: &[&str],
        variables: &[(&str, &str)],
    ) -> Result<Server> {
        // ENGINE(llama.cpp b13710): common/arg.cpp LLAMA_ARG_MODEL
        let (options, variables) = (translated(options)?, variables.iter().copied());
        Server::run(|server| {
            let server = server.env("LLAMA_ARG_MODEL", model).envs(variables);
            server.args(options)
        })
    }

    /// Starts a server without waiting for it. Its dynamic linker prints a line for every symbol, and
    /// blocks when the returned pipe is full. At that time, it has mapped all libraries, but the
    /// tables in most of them are still empty. It continues when the pipe is read.
    pub fn start_unlinked(model: &Path) -> Result<(Server, ChildStderr)> {
        let (options, client) = server_options()?;
        let mut program = Command::new(server_path()?)
            .args(options)
            .arg("-m")
            .arg(model)
            .env("LD_DEBUG", "bindings")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()?;
        let messages = program.stderr.take();
        let server = Server { program, client };
        Ok((server, messages.ok_or_else(|| Error::other("no pipe"))?))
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
        Server::run_program(&server_path()?, with)
    }

    fn run_program(
        program: &Path,
        with: impl FnOnce(&mut Command) -> &mut Command,
    ) -> Result<Server> {
        let (options, client) = server_options()?;
        let mut program = Command::new(program);
        program
            .args(options)
            .env("LLAMA_MEDIA_MARKER", MEDIA_MARKER)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        let program = with(&mut program).spawn()?;
        let mut server = Server { program, client };
        let started = Instant::now();
        while !client.is_ready() {
            if let Some(status) = server.program.try_wait()? {
                return Err(Error::other(format!("llama-server failed: {status}")));
            }
            wait_since(started)?;
        }
        Ok(server)
    }

    pub fn pid(&self) -> u32 {
        self.program.id()
    }

    /// Returns the bytes of the engine's code that differ between memory and file, for example the
    /// breakpoint of a uprobe. Needs root, because it reads `/proc/PID/mem`.
    pub fn modified_code(&self) -> Result<Vec<String>> {
        let own = |name: &str| format!("/proc/{}/{name}", self.pid());
        let memory = File::open(own("mem"))?;
        let number = |text: &str| u64::from_str_radix(text, 16).map_err(Error::other);
        let (mut changed, mut compared) = (Vec::new(), 0);
        for line in fs::read_to_string(own("maps"))?.lines() {
            let parts: Vec<&str> = line.split_whitespace().collect();
            let [range, mode, offset, _, _, path] = parts[..] else {
                continue;
            };
            // The names of the engine's libraries are the same in every build, but their
            // directories aren't. A static build has none.
            let name = Path::new(path).file_name().unwrap_or_default();
            let name = name.to_string_lossy();
            if !mode.contains('x') || !(name.contains("llama") || name.contains("ggml")) {
                continue;
            }
            let (start, end) = range.split_once('-').unwrap_or_default();
            let (start, end) = (number(start)?, number(end)?);
            let mut in_memory = vec![0; usize::try_from(end - start).unwrap_or(0)];
            memory.read_exact_at(&mut in_memory, start)?;
            // The last page of a mapping can extend past the end of the file.
            let mut in_file = vec![0; in_memory.len()];
            let bytes = File::open(path)?.read_at(&mut in_file, number(offset)?)?;
            compared += 1;
            // Comparing the bytes one by one takes a second in a debug build.
            if in_memory[..bytes] == in_file[..bytes] {
                continue;
            }
            let differs = |at: &usize| in_memory[*at] != in_file[*at];
            let describe = |at| format!("{path} at {at:#x}: {:#x}", in_memory[at]);
            changed.extend((0..bytes).filter(differs).map(describe));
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

/// Sleeps until the next check of a server that was started at this time. Returns an error if it
/// takes too long. With the software GPU, a virtual machine can need more than 20 seconds.
fn wait_since(started: Instant) -> Result<()> {
    if started.elapsed() > Duration::from_secs(60) {
        return Err(Error::other("llama-server did not start within 60 seconds"));
    }
    thread::sleep(Duration::from_millis(50));
    Ok(())
}

impl Client {
    /// Waits until the server accepts requests.
    pub fn wait_until_ready(&self) -> Result<()> {
        let started = Instant::now();
        while !self.is_ready() {
            wait_since(started)?;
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

    /// Like [`Client::complete`], for a prompt that contains an image or audio after the first
    /// `before` tokens. The server has to be started with `--mmproj`.
    pub fn complete_with_media(
        &self,
        before: &[u32],
        media: &Media,
        after: &[u32],
        tokens: usize,
    ) -> Result<bool> {
        let text = |tokens: &[u32]| tokens.iter().copied().map(token_text).collect::<String>();
        let (before, after) = (text(before), text(after));
        let data = base64(&media.bytes);
        let body = format!(
            r#"{{"prompt":{{"prompt_string":"{before}{MEDIA_MARKER}{after}","multimodal_data":["{data}"]}},"n_predict":{tokens},"temperature":0,"cache_prompt":false,"ignore_eos":true}}"#
        );
        let answer = self.request("POST /completion", &body)?;
        Ok(answer.starts_with("HTTP/1.1 200 "))
    }

    /// Computes the embedding of these tokens. Returns whether the request succeeded. The server has
    /// to be started with `--embeddings`.
    pub fn embed(&self, tokens: &[u32]) -> Result<bool> {
        let body = format!(r#"{{"input":{tokens:?}}}"#);
        let answer = self.request("POST /v1/embeddings", &body)?;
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
