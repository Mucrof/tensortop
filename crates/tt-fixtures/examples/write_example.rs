//! Regenerates the example recording in the repository, `crates/tt-session/tests/example.ttrec`.

use std::error::Error;
use std::fs;

fn main() -> Result<(), Box<dyn Error>> {
    let mut recordings = tt_fixtures::recordings();
    recordings.retain(|recording| recording.label == "example");
    let example = recordings.pop().ok_or("there is no example")?;
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../tt-session/tests/example.ttrec"
    );
    fs::write(path, example.text)?;
    Ok(())
}
