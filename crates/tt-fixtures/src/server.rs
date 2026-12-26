use std::{
    io::{Error, Read, Result, Write},
    net::{TcpListener, TcpStream},
    path::Path,
    process::{Child, Command, Stdio},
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
        let engine = std::env::var_os("TENSORTOP_ENGINE_DIR")
            .ok_or_else(|| Error::other("TENSORTOP_ENGINE_DIR is not set"))?;
        // Bound and let go, so that nobody else has it at this moment.
        let port = TcpListener::bind("127.0.0.1:0")?.local_addr()?.port();
        let program = Command::new(Path::new(&engine).join("llama-server"))
            .arg("-m")
            .arg(model)
            .args(["-t", "2", "-c", "4096", "-np", "1"])
            .args(["--port", &port.to_string()])
            .args(options)
            .envs(variables.iter().copied())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()?;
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
        let body = format!(
            r#"{{"prompt":{prompt:?},"n_predict":{tokens},"temperature":0,"cache_prompt":false,"ignore_eos":true}}"#
        );
        let answer = self.ask("POST /completion", &body)?;
        Ok(answer.starts_with("HTTP/1.1 200 "))
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.program.kill();
        let _ = self.program.wait();
    }
}
