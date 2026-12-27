//! Recordings in tests. Those that are written here are minimal: a small dense model, and passes at
//! regular intervals.

#![allow(
    dead_code,
    reason = "each test program only uses a part of this module"
)]

use std::fs::{self, File};
use std::path::Path;

use tt_session::Observation;
use tt_session::recording::Reader;

/// A line that starts with a space continues the previous line.
const HEADER: &str = r#"
{"tensortop":1,"version":"0.1.0","made_up":true,"page":4096,
 "sources":{"tensors":"working","experts":"working","ram":"working","disk":"working"}}
{"model":1,"at":0,"name":"Small","architecture":"llama","experts_used":[],"value_experts_used":[],
 "files":[["small.gguf",12288]],"tensors":[["blk.0.ffn_up.weight",0,[64,32],0,4096,8192]]}
{"ram":1,"at":0,"pages":[[0,0,3,0]],"copies":[],"tables":[]}
{"list":1,"model":1,"scheduler":1,"reads":[[0,"whole","file"]],
 "experts":[],"matched":1,"cache":4096}
"#;

/// Each pass generates one token and takes half of `pace_ms`. The first one starts after `pace_ms`.
pub fn text(passes: u64, pace_ms: u64) -> String {
    let pace = pace_ms * 1_000_000;
    let mut text = HEADER.trim_start().replace("\n ", "");
    for pass in 1..=passes {
        let (begins, elapsed_ms, over) = (pass * pace, pace / 2, (pass + 1) * pace);
        text += &format!(
            r#"{{"begin":{pass},"at":{begins},"list":1,"tokens":1,"outputs":1}}
{{"pass":{pass},"ns":{elapsed_ms},"experts":[],"rows":[]}}
{{"disk":[{pass}],"at":{over},"model":1,"read":[],"gone":[],"tables":[]}}
"#
        );
    }
    text
}

/// Writes the text to the file `recording`.
pub fn write(dir: &Path, text: &str) {
    fs::write(dir.join("recording"), text).unwrap();
}

/// Reads all observations from the file `recording`.
pub fn read(dir: &Path) -> Vec<Observation> {
    let mut lines = Reader::new(File::open(dir.join("recording")).unwrap()).unwrap();
    let all = lines.by_ref().map(Result::unwrap).collect();
    assert!(!lines.is_truncated(), "the recording is truncated");
    all
}
