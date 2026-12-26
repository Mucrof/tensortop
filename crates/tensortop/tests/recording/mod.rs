//! A recording for tests, written by hand in the documented form: a small model without experts, and
//! passes that follow each other at an even pace.

use std::fs;
use std::path::Path;

/// A line that begins with a space belongs to the one above it.
const BEGINNING: &str = r#"
{"tensortop":1,"version":"0.1.0","made_up":true,"page":4096,
 "sources":{"tensors":"working","experts":"working","ram":"working","disk":"working"}}
{"model":1,"at":0,"name":"Small","architecture":"llama","experts_used":[],"value_experts_used":[],
 "files":[["small.gguf",12288]],"tensors":[["blk.0.ffn_up.weight",0,[64,32],0,4096,8192]]}
{"ram":1,"at":0,"pages":[[0,0,3,0]],"copies":[],"tables":[]}
{"list":1,"model":1,"scheduler":1,"reads":[[0,"whole","file"]],
 "experts":[],"matched":1,"cache":4096}
"#;

/// Every pass generates one token. The first begins one pace after the recording, and each takes
/// half a pace.
pub fn text(passes: u64, pace_ms: u64) -> String {
    let pace = pace_ms * 1_000_000;
    let mut text = BEGINNING.trim_start().replace("\n ", "");
    for pass in 1..=passes {
        let (begins, took, over) = (pass * pace, pace / 2, (pass + 1) * pace);
        text += &format!(
            r#"{{"begin":{pass},"at":{begins},"list":1,"tokens":1,"outputs":1}}
{{"pass":{pass},"ns":{took},"experts":[],"rows":[]}}
{{"disk":[{pass}],"at":{over},"model":1,"read":[],"gone":[],"tables":[]}}
"#
        );
    }
    text
}

/// Writes it to the file `recording`.
pub fn write(place: &Path, text: &str) {
    fs::write(place.join("recording"), text).unwrap();
}
