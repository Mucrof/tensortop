//! Files with a fault: the reader refuses them, and says why in a sentence.

// The setting that lets tests unwrap does not reach the functions beside them.
#![allow(clippy::unwrap_used)]

mod common;

use std::fs;

use common::consistent;

#[test]
fn every_broken_file_is_refused_with_a_reason() {
    let directory = common::directory("broken");
    let broken = tt_fixtures::broken();
    assert!(!broken.is_empty());
    for file in broken {
        let path = directory.join(format!("{}.gguf", file.label));
        fs::write(&path, &file.bytes).unwrap();
        match tt_model::open(&path) {
            Ok(_) => panic!("{} opens, but {}", file.label, file.wrong),
            Err(why) => consistent::check_sentence(&why),
        }
    }
}

/// Otherwise the test above could pass with a reader that refuses everything.
#[test]
fn the_file_that_the_broken_ones_are_made_of_opens() {
    let path = common::directory("sound").join("model.gguf");
    fs::write(&path, tt_fixtures::sound()).unwrap();
    consistent::check(&tt_model::open(&path).unwrap());
}
