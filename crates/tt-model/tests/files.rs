//! Files that are written here byte by byte, for what the generator of models does not write.

// The setting that lets tests unwrap does not reach the functions beside them.
#![allow(clippy::unwrap_used)]

mod common;

use std::fs::File;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use common::bytes::{Listed, header, list, number_setting, setting, text_setting, write_sparse};
use tt_model::{Model, Part, join};

const F32: u32 = 0;
/// A number that no type has.
const UNKNOWN: u32 = 1000;

const U8: u32 = 0;
const I8: u32 = 1;
const I32: u32 = 5;
const FRACTION: u32 = 6;
const TEXT: u32 = 8;
const LIST: u32 = 9;
const U64: u32 = 10;
const I64: u32 = 11;

/// One tensor of 256 bytes.
const ONE: [Listed; 1] = [("output_norm.weight", &[64], F32, 0)];

fn write(path: &Path, settings: &[Vec<u8>], tensors: &[Listed], data_bytes: u64) {
    write_sparse(path, &header(settings, tensors), data_bytes);
}

fn open(path: &Path) -> Result<Model, String> {
    tt_model::open(path).map_err(|why| why.to_string())
}

fn refused(path: &Path) -> String {
    match open(path) {
        Ok(_) => panic!("{path:?} opens"),
        Err(why) => why,
    }
}

#[test]
fn a_model_has_the_name_that_the_file_states_or_that_of_the_file() {
    let path = common::directory("name").join("the-file.gguf");
    let name = |name| text_setting("general.name", name);
    let q4_k_m = || number_setting("general.file_type", 15);
    let table: [(Vec<Vec<u8>>, &str); 6] = [
        (vec![name("Tiny"), q4_k_m()], "Tiny Q4_K_M"),
        (vec![name("Tiny")], "Tiny"),
        (vec![name(" \t ")], "the-file.gguf"),
        (vec![name(&"long".repeat(1000))], "the-file.gguf"),
        (vec![q4_k_m()], "the-file.gguf"),
        (vec![], "the-file.gguf"),
    ];
    for (settings, expected) in table {
        write(&path, &settings, &ONE, 256);
        assert_eq!(open(&path).unwrap().name(), expected);
    }
}

/// Writes one part of a split model with one tensor in each part. The number counts from 0.
fn write_part(directory: &Path, name: &str, no: u32, count: u32, tensor: &str) -> PathBuf {
    let path = directory.join(name);
    let settings = [
        number_setting("split.no", no),
        number_setting("split.count", count),
        number_setting("split.tensors.count", count),
    ];
    write(&path, &settings, &[(tensor, &[64], F32, 0)], 256);
    path
}

#[test]
fn the_parts_of_a_split_model_find_each_other() {
    let directory = common::directory("parts");
    let first = write_part(&directory, "tiny-00001-of-00002.gguf", 0, 2, "one");
    let second = directory.join("tiny-00002-of-00002.gguf");

    let missing = "its part tiny-00002-of-00002.gguf is missing";
    assert_eq!(refused(&first), missing);

    write_part(&directory, "tiny-00002-of-00002.gguf", 1, 2, "two");
    for part in [&first, &second] {
        let model = open(part).unwrap();
        // The parts have no name of their own, so what their names share stands for it.
        assert_eq!(model.name(), "tiny");
        assert_eq!(model.files().len(), 2);
        assert_eq!(model.tensors().count(), 2);
    }

    let another = "its part tiny-00002-of-00002.gguf says that it is another part, or belongs to \
                   another model";
    write_part(&directory, "tiny-00002-of-00002.gguf", 0, 2, "two");
    assert_eq!(refused(&first), another);
    write_part(&directory, "tiny-00002-of-00002.gguf", 1, 3, "two");
    assert_eq!(refused(&first), another);

    write_part(&directory, "tiny-00002-of-00002.gguf", 1, 2, "one");
    assert_eq!(refused(&first), "it lists the tensor one twice");

    write(&second, &[], &[], 0);
    assert_eq!(refused(&first), another);

    write_sparse(&second, b"GGUF", 0);
    assert_eq!(
        refused(&first),
        "its part tiny-00002-of-00002.gguf cannot be used: it ends in the middle of its header"
    );
}

#[test]
fn a_part_with_another_name_says_how_its_name_has_to_end() {
    let directory = common::directory("renamed");
    let path = write_part(&directory, "renamed.gguf", 1, 3, "two");
    assert!(refused(&path).ends_with("when its name ends in -00002-of-00003.gguf"));
    let path = write_part(&directory, "beyond.gguf", 3, 3, "two");
    assert_eq!(refused(&path), "it says that it is part 4 of 3");
}

/// A part that somebody else has opened.
fn part(path: &Path) -> Part {
    let part = Part::read(path.file_name().unwrap(), &File::open(path).unwrap());
    part.unwrap_or_else(|why| panic!("{path:?}: {why}"))
}

#[test]
fn open_parts_are_joined_by_their_numbers_whatever_their_names() {
    let directory = common::directory("open-parts");
    let write = |name, no, tensor| write_part(&directory, name, no, 3, tensor);
    let blobs = [
        write("c", 1, "two"),
        write("a", 2, "three"),
        write("b", 0, "one"),
    ];
    let model = join(blobs.iter().map(|path| part(path)).collect()).unwrap();
    let names = model.tensors().map(|(_, tensor)| tensor.name.as_str());
    assert_eq!(names.collect::<Vec<_>>(), ["one", "two", "three"]);
    let files = model.files().iter().map(|file| file.name.as_str());
    assert_eq!(files.collect::<Vec<_>>(), ["b", "c", "a"]);
    assert_eq!(model.name(), "b", "nothing better is known");

    let about = part(&blobs[0]);
    let said = (about.no(), about.count(), about.total_tensors());
    assert_eq!(said, (1, 3, Some(3)));
    assert_eq!(about.name_of(0), None);
    let usual = part(&write("tiny-00002-of-00003.gguf", 1, "two"));
    assert_eq!(usual.name_of(0).unwrap(), "tiny-00001-of-00003.gguf");

    let refused = |paths: &[&PathBuf]| join(paths.iter().map(|path| part(path)).collect());
    let another = write_part(&directory, "d", 1, 2, "two");
    for wrong in [
        &[][..],
        &[&blobs[2]],
        &[&blobs[0], &blobs[1]],
        &[&blobs[0], &blobs[1], &blobs[2], &blobs[0]],
        &[&blobs[2], &another, &blobs[1]],
    ] {
        assert!(refused(wrong).is_err(), "{wrong:?}");
    }
}

#[test]
fn an_adapter_says_that_it_is_one() {
    let path = common::directory("adapter").join("some.gguf");
    let architecture = |name| text_setting("general.architecture", name);
    let kind = |name| text_setting("general.type", name);
    let table = [
        (vec![architecture("llama"), kind("adapter")], true),
        (vec![architecture("controlvector")], true),
        (vec![architecture("llama"), kind("model")], false),
        (vec![architecture("llama")], false),
        (vec![number_setting("general.type", 1)], false),
    ];
    for (settings, expected) in table {
        write(&path, &settings, &ONE, 256);
        assert_eq!(part(&path).is_adapter(), expected);
    }
}

#[test]
fn a_model_without_all_of_its_tensors_is_refused() {
    let directory = common::directory("fewer");
    let first = write_part(&directory, "tiny-00001-of-00002.gguf", 0, 2, "one");
    let second = directory.join("tiny-00002-of-00002.gguf");
    let settings = [
        number_setting("split.no", 1),
        number_setting("split.count", 2),
    ];
    write(&second, &settings, &[], 0);
    assert_eq!(
        refused(&first),
        "its parts hold 1 tensors together, and the first part speaks of 2"
    );
}

#[test]
fn a_tensor_of_an_unknown_type_ends_before_the_next_one() {
    let path = common::directory("unknown-type").join("model.gguf");
    let tensors: [Listed; 3] = [
        // The last in the file is the first in the list. It has room for seven bytes in each row.
        ("last", &[5, 10], UNKNOWN, 128),
        // Three rows of 21 bytes, and one byte in front of the next tensor.
        ("one", &[7, 3], UNKNOWN, 0),
        ("two", &[16], F32, 64),
    ];
    write(&path, &[], &tensors, 128 + 79);
    let model = open(&path).unwrap();
    let sizes: Vec<(&str, u64)> = model
        .tensors()
        .map(|(_, tensor)| (tensor.name.as_str(), tensor.range.len_bytes()))
        .collect();
    assert_eq!(sizes, [("one", 63), ("two", 64), ("last", 70)]);

    write(&path, &[], &tensors, 128 + 9);
    assert_eq!(refused(&path), "the file has no room for the tensor last");
}

#[test]
fn a_setting_that_cannot_be_right_is_named() {
    let path = common::directory("settings").join("model.gguf");
    let used = |kind, value: &[u8]| setting("tiny.expert_used_count", kind, value);
    let table = [
        // The sign is the highest bit of each width. Looked for elsewhere, this one would be 255.
        (used(I8, &(-1i8).to_le_bytes()), "is negative"),
        (used(I32, &(-1i32).to_le_bytes()), "is negative"),
        (used(I64, &(-1i64).to_le_bytes()), "is negative"),
        (used(U64, &(1u64 << 32).to_le_bytes()), "is absurd"),
        (used(FRACTION, &1.5f32.to_le_bytes()), "is no whole number"),
        (used(TEXT, &0u64.to_le_bytes()), "is no whole number"),
        (
            used(LIST, &list(U8, 1025, &[1; 1025])),
            "has more numbers than a model has layers",
        ),
    ];
    let architecture = || text_setting("general.architecture", "tiny");
    for (used, expected) in table {
        write(&path, &[architecture(), used], &ONE, 256);
        let expected = format!("its setting tiny.expert_used_count {expected}");
        assert_eq!(refused(&path), expected);
    }
    // Nobody asks for the settings of another model.
    let other = setting("other.expert_used_count", I32, &(-1i32).to_le_bytes());
    write(&path, &[architecture(), other], &ONE, 256);
    assert!(open(&path).is_ok());

    let split = setting("split.count", LIST, &list(U8, 2, &[1, 1]));
    write(&path, &[split], &ONE, 256);
    assert_eq!(refused(&path), "its setting split.count is a list");
}

#[test]
fn a_file_cannot_keep_the_reader_busy_with_settings() {
    let path = common::directory("many-settings").join("model.gguf");
    let many = |count| {
        let setting = |no| number_setting(&format!("{no}.expert_used_count"), 1);
        (0..count).map(setting).collect::<Vec<_>>()
    };
    write(&path, &many(64), &ONE, 256);
    assert!(open(&path).is_ok());
    write(&path, &many(65), &ONE, 256);
    assert_eq!(refused(&path), "it has the settings of too many models");

    // Behind this stand only zeros, which are settings without a name.
    let mut header = header(&[], &[]);
    header[16..24].copy_from_slice(&1_000_000u64.to_le_bytes());
    write_sparse(&path, &header, 1 << 30);
    assert_eq!(
        refused(&path),
        "it states 1000000 settings, which is more than any model needs"
    );
}

/// Without these bounds, a file made for it could fill the memory or keep its reader busy for hours.
#[test]
fn a_file_cannot_keep_the_reader_busy_with_tensors_or_a_long_text() {
    let path = common::directory("many-tensors").join("model.gguf");
    // Behind the header stand only zeros, which are tensors without a name.
    let mut header = header(&[], &[]);
    header[8..16].copy_from_slice(&65_537u64.to_le_bytes());
    write_sparse(&path, &header, 1 << 30);
    assert_eq!(
        refused(&path),
        "it lists 65537 tensors, which is more than any engine can load"
    );

    let long = setting("tiny.text", TEXT, &(300u64 << 20).to_le_bytes());
    write(&path, &[long], &ONE, 1 << 30);
    assert_eq!(
        refused(&path),
        "its header is longer than that of any model"
    );
}

#[test]
fn what_is_no_ordinary_file_is_not_opened() {
    let directory = common::directory("no-file");
    assert_eq!(refused(&directory), "it is no ordinary file");
    assert_eq!(refused(Path::new("/dev/null")), "it is no ordinary file");
    assert_eq!(refused(&directory.join("nothing")), "there is no such file");
    let empty = directory.join("empty.gguf");
    write_sparse(&empty, b"", 0);
    assert_eq!(refused(&empty), "it is no GGUF file");
}

#[test]
fn the_time_to_open_a_file_does_not_grow_with_its_tensors() {
    const TENSORS: u64 = 1000;
    const SHAPE: &[u64] = &[4096, 4096];
    const SIZE_BYTES: u64 = 4096 * 4096 * 4;
    let path = common::directory("huge").join("model.gguf");
    let names: Vec<String> = (0..TENSORS)
        .map(|no| format!("blk.{no}.attn_q.weight"))
        .collect();
    let tensors: Vec<Listed> = (0..)
        .zip(&names)
        .map(|(no, name)| (name.as_str(), SHAPE, F32, no * SIZE_BYTES))
        .collect();
    write(&path, &[], &tensors, TENSORS * SIZE_BYTES);
    let start = Instant::now();
    let model = open(&path).unwrap();
    let elapsed = start.elapsed();
    assert!(model.size_bytes() > 60_000_000_000);
    assert_eq!(model.layers().len(), 1000);
    assert!(elapsed < Duration::from_secs(1), "{elapsed:?}");
}
