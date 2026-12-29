//! Loads the generated models with the real engine.

use std::path::Path;
use std::process::{Command, Stdio};

/// Without this test, the generator and our reader could share a misunderstanding of the format:
/// the reader would pass its tests and still fail on real files.
#[test]
#[ignore = "needs the engine"]
fn engine_loads_exactly_the_models_marked_loadable() {
    let engine = std::env::var("TENSORTOP_ENGINE_DIR")
        .expect("set TENSORTOP_ENGINE_DIR to the directory that contains llama-completion");
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("engine_loads");
    std::fs::create_dir_all(&dir).unwrap();
    let mut unexpected = Vec::new();
    for generated in tt_fixtures::models(&dir).unwrap() {
        // These models can't tokenize text. Without a prompt, the engine starts with the BOS token.
        let run = Command::new(Path::new(&engine).join("llama-completion"))
            .arg("-m")
            .arg(&generated.files[0])
            .args(["-p", "", "-n", "2", "-t", "2", "-c", "64"])
            .args(["-no-cnv", "--temp", "0"])
            .stdin(Stdio::null())
            .output()
            .unwrap();
        // Only check the exit status. llama.cpp doesn't flush its logger before it exits, so the
        // last messages can be missing if the machine is busy.
        // ENGINE(llama.cpp b13710): common/log.cpp common_log_main
        if run.status.success() != generated.is_loadable {
            let says = String::from_utf8_lossy(&run.stderr);
            let errors: Vec<&str> = says.lines().filter(|line| line.contains(" E ")).collect();
            let reason = errors.join(" / ");
            unexpected.push(format!("{}: {} {reason}", generated.label, run.status));
        }
    }
    assert!(
        unexpected.is_empty(),
        "the engine didn't treat these models as expected:\n{}",
        unexpected.join("\n")
    );
}
