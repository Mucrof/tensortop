use std::{
    fs::{self, File},
    io::{Error, Read, Result, Write},
    net::{TcpListener, TcpStream},
    os::unix::{fs::FileExt, process::CommandExt},
    path::Path,
    process::{Child, Command, Stdio},
    sync::atomic::{AtomicBool, Ordering},
    thread,
    time::{Duration, Instant},
};

/// A running llama-server with two compute threads and room for one conversation. It ends when this
/// is dropped, and so with a test that fails.
#[derive(Debug)]
pub struct Server {
    program: Child,
    port: u16,
}

impl Server {
    /// Starts the one in the directory that the variable TENSORTOP_ENGINE_DIR names, and waits until
    /// it takes requests.
    pub fn start(model: &Path, options: &[&str], variables: &[(&str, &str)]) -> Result<Server> {
        let variables = variables.iter().copied();
        Server::run(|server| server.arg("-m").arg(model).args(options).envs(variables))
    }

    /// The same, but its command line does not name the model. So nobody can find the file as long as
    /// the engine has it neither open nor mapped.
    pub fn start_unnamed(model: &Path, options: &[&str]) -> Result<Server> {
        // ENGINE(llama.cpp b13710): common/arg.cpp LLAMA_ARG_MODEL
        Server::run(|server| server.env("LLAMA_ARG_MODEL", model).args(options))
    }

    /// One whose process has this name, which has to begin with the usual one. So nobody else has a
    /// process that is called like this. Without the option `-m` it has no model.
    pub fn start_called(name: &str, options: &[&str]) -> Result<Server> {
        Server::run(|server| server.arg0(name).args(options))
    }

    /// One that loads no model itself. It starts another one for each model in this directory, as soon as
    /// somebody asks for it by the name of its file, and takes that one with it when it ends.
    /// ENGINE(llama.cpp b13710): tools/server/server-models.cpp
    pub fn start_router(models: &Path, options: &[&str]) -> Result<Server> {
        Server::run(|server| server.arg("--models-dir").arg(models).args(options))
    }

    fn run(with: impl FnOnce(&mut Command) -> &mut Command) -> Result<Server> {
        let engine = std::env::var_os("TENSORTOP_ENGINE_DIR")
            .ok_or_else(|| Error::other("TENSORTOP_ENGINE_DIR is not set"))?;
        // Bound and let go, so that nobody else has it at this moment.
        let port = TcpListener::bind("127.0.0.1:0")?.local_addr()?.port();
        let mut program = Command::new(Path::new(&engine).join("llama-server"));
        program
            .args(["-t", "2", "-c", "4096", "-np", "1"])
            .args(["--port", &port.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        let program = with(&mut program).spawn()?;
        let server = Server { program, port };
        let started = Instant::now();
        while !server.is_ready() {
            if started.elapsed() > Duration::from_secs(20) {
                return Err(Error::other("the engine does not start"));
            }
            thread::sleep(Duration::from_millis(50));
        }
        Ok(server)
    }

    pub fn pid(&self) -> u32 {
        self.program.id()
    }

    fn is_ready(&self) -> bool {
        self.ask("GET /health", "")
            .is_ok_and(|answer| answer.contains(" 200 "))
    }

    fn ask(&self, what: &str, body: &str) -> Result<String> {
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

    /// Lets it write so many tokens after these, always the likeliest. The answer is whether it did.
    pub fn complete(&self, prompt: &[u32], tokens: usize) -> Result<bool> {
        self.complete_with("", prompt, tokens)
    }

    /// The same with the model that has this name. Only a router asks for it.
    pub fn complete_with(&self, model: &str, prompt: &[u32], tokens: usize) -> Result<bool> {
        let body = format!(
            r#"{{"model":"{model}","prompt":{prompt:?},"n_predict":{tokens},"temperature":0,"cache_prompt":false,"ignore_eos":true}}"#
        );
        let answer = self.ask("POST /completion", &body)?;
        Ok(answer.starts_with("HTTP/1.1 200 "))
    }

    /// Ends the engine that a router has started for this model. The answer is whether there was one.
    pub fn unload(&self, model: &str) -> Result<bool> {
        let body = format!(r#"{{"model":"{model}"}}"#);
        let answer = self.ask("POST /models/unload", &body)?;
        Ok(answer.starts_with("HTTP/1.1 200 "))
    }

    /// Waits until it has given its model back, because nobody asks it anything. It does so only when it
    /// was started with `--sleep-idle-seconds`. The next request wakes it, but this one does not.
    pub fn falls_asleep(&self) -> Result<()> {
        let started = Instant::now();
        while !self
            .ask("GET /props", "")?
            .contains(r#""is_sleeping":true"#)
        {
            if started.elapsed() > Duration::from_secs(20) {
                return Err(Error::other("the engine does not fall asleep"));
            }
            thread::sleep(Duration::from_millis(50));
        }
        Ok(())
    }

    /// Lets it write all the time while this is done, and to its end also when this fails.
    pub fn busy_during<T>(&self, work: impl FnOnce() -> T) -> T {
        let over = AtomicBool::new(false);
        thread::scope(|scope| {
            scope.spawn(|| {
                while !over.load(Ordering::Relaxed) {
                    assert!(self.complete(&[1, 2, 3], 100).is_ok_and(|did| did));
                }
            });
            let _over = SetAtEnd(&over);
            work()
        })
    }

    /// The bytes of its code that are others in its memory than in its files. A probe is one. Only
    /// root can read this memory.
    pub fn changed_code(&self) -> Result<Vec<String>> {
        let own = |name: &str| format!("/proc/{}/{name}", self.pid());
        let program = fs::read_link(own("exe"))?;
        let memory = File::open(own("mem"))?;
        let number = |text: &str| u64::from_str_radix(text, 16).map_err(Error::other);
        let (mut changed, mut compared) = (Vec::new(), 0);
        for line in fs::read_to_string(own("maps"))?.lines() {
            let parts: Vec<&str> = line.split_whitespace().collect();
            let [place, rights, offset, _, _, path] = parts[..] else {
                continue;
            };
            // The libraries of an engine lie beside its program, or it has none and holds everything.
            if !rights.contains('x') || Path::new(path).parent() != program.parent() {
                continue;
            }
            let (start, end) = place.split_once('-').unwrap_or_default();
            let (start, end) = (number(start)?, number(end)?);
            let mut there = vec![0; usize::try_from(end - start).unwrap_or(0)];
            memory.read_exact_at(&mut there, start)?;
            // The last page of the memory goes on behind the end of the file.
            let mut here = vec![0; there.len()];
            let bytes = File::open(path)?.read_at(&mut here, number(offset)?)?;
            let differs = |at: &usize| there[*at] != here[*at];
            let told = |at| format!("{path} at {at:#x}: {:#x}", there[at]);
            changed.extend((0..bytes).filter(differs).map(told));
            compared += 1;
        }
        if compared == 0 {
            return Err(Error::other("nothing of the engine was compared"));
        }
        Ok(changed)
    }
}

struct SetAtEnd<'a>(&'a AtomicBool);

impl Drop for SetAtEnd<'_> {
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
