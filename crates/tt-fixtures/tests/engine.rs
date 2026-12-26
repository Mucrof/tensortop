//! The generated models, given to the engine itself.

use std::path::Path;
use std::process::{Command, Stdio};

/// Without this test a generated file could be a model for this crate only, and a reader that
/// fails on real files would pass its tests.
#[test]
#[ignore = "needs the engine"]
fn engine_loads_every_generated_model() {
    let engine = std::env::var("TENSORTOP_ENGINE_DIR")
        .expect("TENSORTOP_ENGINE_DIR names the directory of llama-completion");
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("engine_loads");
    std::fs::create_dir_all(&dir).unwrap();
    let mut unexpected = Vec::new();
    for made in tt_fixtures::models(&dir).unwrap() {
        let run = Command::new(Path::new(&engine).join("llama-completion"))
            .arg("-m")
            .arg(&made.files[0])
            .args(["-p", "some text", "-n", "2", "-t", "2", "-c", "64"])
            .args(["-no-cnv", "--temp", "0"])
            .stdin(Stdio::null())
            .output()
            .unwrap();
        // Only the status counts. The engine can end before its last output is written, and does so
        // on a busy machine.
        // ENGINE(llama.cpp b13710): common/log.cpp common_log_main
        if run.status.success() != made.engine_loads {
            let says = String::from_utf8_lossy(&run.stderr);
            let why: Vec<&str> = says.lines().filter(|line| line.contains(" E ")).collect();
            let why = why.join(" / ");
            unexpected.push(format!("{}: {} {why}", made.label, run.status));
        }
    }
    assert!(
        unexpected.is_empty(),
        "not as the generator says:\n{}",
        unexpected.join("\n")
    );
}
