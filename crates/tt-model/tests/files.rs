//! Files that are written byte by byte, for cases that the model generator doesn't cover.

// The clippy option that allows unwrap in tests only covers functions marked `#[test]`, not their
// helper functions.
#![allow(clippy::unwrap_used)]

mod common;

use std::ffi::OsStr;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use common::bytes::{TensorInfo, array, entry, header, string_entry, u32_entry, write_sparse};
use tt_fixtures::{ArchivedFile, archive};
use tt_model::{GgufData, Model, ModelFile, Part, Vocabulary, join_parts};

const F32: u32 = 0;
/// Not the number of any tensor type.
const UNKNOWN: u32 = 1000;

const U8: u32 = 0;
const I8: u32 = 1;
const I32: u32 = 5;
const FRACTION: u32 = 6;
const TEXT: u32 = 8;
const ARRAY: u32 = 9;
const U64: u32 = 10;
const I64: u32 = 11;

/// A single tensor of 256 bytes.
const ONE_TENSOR: [TensorInfo; 1] = [("output_norm.weight", &[64], F32, 0)];

fn write(path: &Path, metadata: &[Vec<u8>], tensors: &[TensorInfo], data_bytes: u64) {
    write_sparse(path, &header(metadata, tensors), data_bytes);
}

fn open(path: &Path) -> Result<Model, String> {
    tt_model::open(path).map_err(|error| error.to_string())
}

fn open_error(path: &Path) -> String {
    match open(path) {
        Ok(_) => panic!("{path:?} should have been rejected"),
        Err(reason) => reason,
    }
}

#[test]
fn model_name_falls_back_to_file_name() {
    let path = common::directory("name").join("the-file.gguf");
    let name = |name| string_entry("general.name", name);
    let q4_k_m = || u32_entry("general.file_type", 15);
    let table: [(Vec<Vec<u8>>, &str); 6] = [
        (vec![name("Tiny"), q4_k_m()], "Tiny Q4_K_M"),
        (vec![name("Tiny")], "Tiny"),
        (vec![name(" \t ")], "the-file.gguf"),
        (vec![name(&"long".repeat(1000))], "the-file.gguf"),
        (vec![q4_k_m()], "the-file.gguf"),
        (vec![], "the-file.gguf"),
    ];
    for (metadata, expected) in table {
        write(&path, &metadata, &ONE_TENSOR, 256);
        assert_eq!(open(&path).unwrap().name(), expected);
    }
}

/// Writes one part of a split model that has one tensor per part. `number` starts at 0.
fn write_part(directory: &Path, name: &str, number: u32, count: u32, tensor: &str) -> PathBuf {
    let path = directory.join(name);
    let metadata = [
        u32_entry("split.no", number),
        u32_entry("split.count", count),
        u32_entry("split.tensors.count", count),
    ];
    write(&path, &metadata, &[(tensor, &[64], F32, 0)], 256);
    path
}

#[test]
fn split_model_opens_from_any_part_and_rejects_wrong_parts() {
    let directory = common::directory("parts");
    let first = write_part(&directory, "tiny-00001-of-00002.gguf", 0, 2, "one");
    let second = directory.join("tiny-00002-of-00002.gguf");

    let missing = "part tiny-00002-of-00002.gguf is missing";
    assert_eq!(open_error(&first), missing);

    write_part(&directory, "tiny-00002-of-00002.gguf", 1, 2, "two");
    for part in [&first, &second] {
        let model = open(part).unwrap();
        // The metadata has no name, so it is the common beginning of the file names.
        assert_eq!(model.name(), "tiny");
        assert_eq!(model.files().len(), 2);
        assert_eq!(model.tensors().count(), 2);
    }

    let another = "tiny-00002-of-00002.gguf is a different part or belongs to another model";
    write_part(&directory, "tiny-00002-of-00002.gguf", 0, 2, "two");
    assert_eq!(open_error(&first), another);
    write_part(&directory, "tiny-00002-of-00002.gguf", 1, 3, "two");
    assert_eq!(open_error(&first), another);

    write_part(&directory, "tiny-00002-of-00002.gguf", 1, 2, "one");
    assert_eq!(open_error(&first), "duplicate tensor one");

    write(&second, &[], &[], 0);
    assert_eq!(open_error(&first), another);

    write_sparse(&second, b"GGUF", 0);
    assert_eq!(
        open_error(&first),
        "cannot use part tiny-00002-of-00002.gguf: the header is truncated"
    );
}

#[test]
fn renamed_part_is_rejected_with_the_expected_name_ending() {
    let directory = common::directory("renamed");
    let path = write_part(&directory, "renamed.gguf", 1, 3, "two");
    assert!(open_error(&path).ends_with("if its name ends with -00002-of-00003.gguf"));
    let path = write_part(&directory, "beyond.gguf", 3, 3, "two");
    assert_eq!(open_error(&path), "invalid part number 4 of 3");
}

/// Reads a part from an open file.
fn part(path: &Path) -> Part {
    let file = File::open(path).unwrap();
    let data = GgufData::find(path.file_name().unwrap(), &file).unwrap();
    Part::read(&data[0], &file).unwrap_or_else(|error| panic!("{path:?}: {error}"))
}

#[test]
fn join_orders_parts_by_number_not_by_file_name() {
    let directory = common::directory("open-parts");
    let write = |name, number, tensor| write_part(&directory, name, number, 3, tensor);
    let blobs = [
        write("c", 1, "two"),
        write("a", 2, "three"),
        write("b", 0, "one"),
    ];
    let model = join_parts(blobs.iter().map(|path| part(path)).collect()).unwrap();
    let names = model.tensors().map(|(_, tensor)| tensor.name.as_str());
    assert_eq!(names.collect::<Vec<_>>(), ["one", "two", "three"]);
    let files = model.files().iter().map(|file| file.name.as_str());
    assert_eq!(files.collect::<Vec<_>>(), ["b", "c", "a"]);
    assert_eq!(model.name(), "b", "should be the first part's file name");

    let about = part(&blobs[0]);
    let parsed = (about.index(), about.count(), about.total_tensors());
    assert_eq!(parsed, (1, 3, Some(3)));
    assert_eq!(about.name_of(0), None);
    let usual = part(&write("tiny-00002-of-00003.gguf", 1, "two"));
    assert_eq!(usual.name_of(0).unwrap(), "tiny-00001-of-00003.gguf");

    let refused = |paths: &[&PathBuf]| join_parts(paths.iter().map(|path| part(path)).collect());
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
fn lora_adapters_and_control_vectors_are_detected() {
    let path = common::directory("adapter").join("some.gguf");
    let architecture = |name| string_entry("general.architecture", name);
    let kind = |name| string_entry("general.type", name);
    let table = [
        (vec![architecture("llama"), kind("adapter")], true),
        (vec![architecture("controlvector")], true),
        (vec![architecture("llama"), kind("model")], false),
        (vec![architecture("llama")], false),
        (vec![u32_entry("general.type", 1)], false),
    ];
    for (metadata, expected) in table {
        write(&path, &metadata, &ONE_TENSOR, 256);
        assert_eq!(part(&path).is_adapter(), expected);
    }
}

/// Writes a llamafile with these files inside. Returns where the data of each begins.
fn write_llamafile(path: &Path, files: &[ArchivedFile]) -> Vec<u64> {
    let (bytes, starts) = archive(b"MZqFpD='", files, true);
    std::fs::write(path, bytes).unwrap();
    let starts = starts
        .into_iter()
        .map(|start| u64::try_from(start).unwrap());
    starts.collect()
}

/// Returns a model file with one tensor, which has the name of the architecture.
fn model_of(architecture: &str) -> Vec<u8> {
    let metadata = [string_entry("general.architecture", architecture)];
    let mut bytes = header(&metadata, &[(architecture, &[64], F32, 0)]);
    bytes.extend([0; 256]);
    bytes
}

/// Everything except for the offsets is the same as in a separate file, also the size of the model.
#[test]
fn model_in_a_llamafile_is_read_with_its_offsets_in_that_file() {
    let directory = common::directory("inside");
    for generated in common::models()
        .iter()
        .filter(|generated| generated.files.len() == 1)
    {
        let separate = open(&generated.files[0]).unwrap();
        let data = std::fs::read(&generated.files[0]).unwrap();
        let path = directory.join("the.llamafile");
        let files = [
            ArchivedFile::stored(".args", b"-m\n/zip/model.GGUF"),
            ArchivedFile::stored("models/model.GGUF", &data),
        ];
        let start = write_llamafile(&path, &files)[1];
        let inside = open(&path).unwrap();

        let mut expected = separate.table().clone();
        expected.files[0] = ModelFile {
            name: "model.GGUF".to_owned(),
            size_bytes: start + separate.size_bytes(),
            model_start: start,
        };
        if expected.name == separate.files()[0].name {
            expected.name = "model.GGUF".to_owned();
        }
        for entry in &mut expected.entries {
            entry.offset_bytes += start;
        }
        assert_eq!(*inside.table(), expected, "{}", generated.label);
        assert_eq!(inside.size_bytes(), separate.size_bytes());

        let file = File::open(&path).unwrap();
        let found = GgufData::find(OsStr::new("the.llamafile"), &file).unwrap();
        let read = |vocabulary: Result<Vocabulary, _>| {
            let words = |vocabulary: Vocabulary| vocabulary.get(20).map(<[u8]>::to_vec);
            vocabulary.map(words).ok()
        };
        let vocabulary = read(Vocabulary::from_data(&found[0], &file));
        assert_eq!(vocabulary, read(Vocabulary::read(&generated.files[0])));
    }
}

#[test]
fn encoder_in_a_llamafile_is_only_opened_without_a_model() {
    let path = common::directory("several").join("several.llamafile");
    let (encoder, model) = (model_of("clip"), model_of("llama"));
    let encoder = ArchivedFile::stored("mmproj.gguf", &encoder);
    let model = ArchivedFile::stored("text.gguf", &model);
    for (files, expected) in [
        (&[encoder, model][..], "text.gguf"),
        (&[model, encoder], "text.gguf"),
        (&[encoder], "mmproj.gguf"),
    ] {
        write_llamafile(&path, files);
        assert_eq!(open(&path).unwrap().name(), expected);
    }
}

#[test]
fn llamafile_without_a_usable_model_is_rejected() {
    let path = common::directory("unusable").join("unusable.llamafile");
    let model = model_of("llama");
    let split = [u32_entry("split.no", 0), u32_entry("split.count", 2)];
    let split = header(&split, &[]);
    let compressed = ArchivedFile {
        method: 8,
        ..ArchivedFile::stored("model.gguf", &model)
    };
    let none = "this llamafile contains no model";
    for (file, expected) in [
        (compressed, none),
        (ArchivedFile::stored("model.bin", &model), none),
        (
            ArchivedFile::stored("model.gguf", &model[..model.len() - 1]),
            "tensor llama extends past the end of the file",
        ),
        (
            ArchivedFile::stored("model-00001-of-00002.gguf", &split),
            "split models in a llamafile aren't supported",
        ),
    ] {
        write_llamafile(&path, &[file]);
        assert_eq!(open_error(&path), expected);
    }
}

#[test]
fn split_model_with_missing_tensors_is_rejected() {
    let directory = common::directory("fewer");
    let first = write_part(&directory, "tiny-00001-of-00002.gguf", 0, 2, "one");
    let second = directory.join("tiny-00002-of-00002.gguf");
    let metadata = [u32_entry("split.no", 1), u32_entry("split.count", 2)];
    write(&second, &metadata, &[], 0);
    assert_eq!(
        open_error(&first),
        "the parts have 1 tensors in total, but the first part says 2"
    );
}

#[test]
fn size_of_unknown_type_is_derived_from_the_next_offset() {
    let path = common::directory("unknown-type").join("model.gguf");
    let tensors: [TensorInfo; 3] = [
        // Listed first but stored last. There is space for seven bytes per row.
        ("last", &[5, 10], UNKNOWN, 128),
        // Three rows of 21 bytes, followed by one byte of padding.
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
    assert_eq!(
        open_error(&path),
        "tensor last extends past the end of the file"
    );
}

/// The files of Agention's fork use some type numbers for other types than ik_llama.cpp does. A
/// metadata key distinguishes them.
#[test]
fn trellis_types_are_recognized_by_a_metadata_key() {
    let path = common::directory("trellis").join("model.gguf");
    let names: Vec<String> = (143..151).map(|ty: u32| ty.to_string()).collect();
    let info = |(ty, name)| -> TensorInfo { (name, &[128], ty, u64::from(ty - 143) * 64) };
    let tensors: Vec<TensorInfo> = (143_u32..)
        .zip(names.iter().map(String::as_str))
        .map(info)
        .collect();
    let types = |metadata: &[Vec<u8>]| {
        write(&path, metadata, &tensors, 8 * 64);
        let model = open(&path).unwrap();
        let types = model.tensors().map(|(_, tensor)| tensor.ty.to_string());
        types.collect::<Vec<_>>()
    };
    let ik_llama_cpp = [
        "PTQ1_0", "IQ4_KS", "IQ2_KS", "IQ4_KSS", "type 147", "type 148", "type 149", "type 150",
    ];
    assert_eq!(types(&[]), ik_llama_cpp);
    let agention = [
        "PTQ1_0", "TQ2_T", "TQK6", "TQK7", "TQP5", "TQP6", "TQP7", "type 150",
    ];
    let key = u32_entry("agention.trellis.state_bits", 15);
    assert_eq!(types(&[key]), agention);
}

#[test]
fn invalid_metadata_value_is_named_in_the_error() {
    let path = common::directory("settings").join("model.gguf");
    let used = |kind, value: &[u8]| entry("tiny.expert_used_count", kind, value);
    let table = [
        // The position of the sign bit depends on the type. If only bit 63 was checked, this would
        // be 255.
        (used(I8, &(-1i8).to_le_bytes()), "is negative"),
        (used(I32, &(-1i32).to_le_bytes()), "is negative"),
        (used(I64, &(-1i64).to_le_bytes()), "is negative"),
        (used(U64, &(1u64 << 32).to_le_bytes()), "is too large"),
        (used(FRACTION, &1.5f32.to_le_bytes()), "is not an integer"),
        (used(TEXT, &0u64.to_le_bytes()), "is not an integer"),
        (
            used(ARRAY, &array(U8, 1025, &[1; 1025])),
            "has more values than a model has layers",
        ),
    ];
    let architecture = || string_entry("general.architecture", "tiny");
    for (used, expected) in table {
        write(&path, &[architecture(), used], &ONE_TENSOR, 256);
        let expected = format!("metadata key tiny.expert_used_count {expected}");
        assert_eq!(open_error(&path), expected);
    }
    // Keys with the prefix of another architecture are not used, so their values don't matter.
    let other = entry("other.expert_used_count", I32, &(-1i32).to_le_bytes());
    write(&path, &[architecture(), other], &ONE_TENSOR, 256);
    assert!(open(&path).is_ok());

    let split = entry("split.count", ARRAY, &array(U8, 2, &[1, 1]));
    write(&path, &[split], &ONE_TENSOR, 256);
    assert_eq!(open_error(&path), "metadata key split.count is an array");
}

#[test]
fn too_many_metadata_entries_are_rejected() {
    let path = common::directory("many-settings").join("model.gguf");
    let many = |count| {
        let setting = |number| u32_entry(&format!("{number}.expert_used_count"), 1);
        (0..count).map(setting).collect::<Vec<_>>()
    };
    write(&path, &many(64), &ONE_TENSOR, 256);
    assert!(open(&path).is_ok());
    write(&path, &many(65), &ONE_TENSOR, 256);
    assert_eq!(
        open_error(&path),
        "it has metadata for too many architectures"
    );

    // Only zeros follow the header. They would be read as key-value pairs with an empty key.
    let mut header = header(&[], &[]);
    header[16..24].copy_from_slice(&1_000_000u64.to_le_bytes());
    write_sparse(&path, &header, 1 << 30);
    assert_eq!(
        open_error(&path),
        "it has 1000000 metadata keys, more than any model needs"
    );
}

/// Without these limits, a malicious file could fill the memory or keep the parser busy for hours.
#[test]
fn too_many_tensors_or_a_huge_string_are_rejected() {
    let path = common::directory("many-tensors").join("model.gguf");
    // Only zeros follow the header. They would be read as tensor infos with an empty name.
    let mut header = header(&[], &[]);
    header[8..16].copy_from_slice(&65_537u64.to_le_bytes());
    write_sparse(&path, &header, 1 << 30);
    assert_eq!(
        open_error(&path),
        "it has 65537 tensors, more than any engine can load"
    );

    let long = entry("tiny.text", TEXT, &(300u64 << 20).to_le_bytes());
    write(&path, &[long], &ONE_TENSOR, 1 << 30);
    assert_eq!(open_error(&path), "the header is too long");
}

#[test]
fn only_regular_files_are_opened() {
    let directory = common::directory("no-file");
    assert_eq!(open_error(&directory), "not a regular file");
    assert_eq!(open_error(Path::new("/dev/null")), "not a regular file");
    assert_eq!(open_error(&directory.join("nothing")), "no such file");
    let empty = directory.join("empty.gguf");
    write_sparse(&empty, b"", 0);
    assert_eq!(open_error(&empty), "not a GGUF file");
}

#[test]
fn opening_a_huge_model_takes_less_than_a_second() {
    const TENSORS: u64 = 1000;
    const SHAPE: &[u64] = &[4096, 4096];
    const SIZE_BYTES: u64 = 4096 * 4096 * 4;
    let path = common::directory("huge").join("model.gguf");
    let names: Vec<String> = (0..TENSORS)
        .map(|number| format!("blk.{number}.attn_q.weight"))
        .collect();
    let tensors: Vec<TensorInfo> = (0..)
        .zip(&names)
        .map(|(number, name)| (name.as_str(), SHAPE, F32, number * SIZE_BYTES))
        .collect();
    write(&path, &[], &tensors, TENSORS * SIZE_BYTES);
    let start = Instant::now();
    let model = open(&path).unwrap();
    let elapsed = start.elapsed();
    assert!(model.size_bytes() > 60_000_000_000);
    assert_eq!(model.layers().len(), 1000);
    assert!(elapsed < Duration::from_secs(1), "{elapsed:?}");
}
