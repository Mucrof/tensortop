//! Opens all generated models and compares them with what the generator says it wrote.

// The clippy option that allows unwrap in tests only covers functions marked `#[test]`, not their
// helper functions.
#![allow(clippy::unwrap_used)]

mod common;

use std::collections::{BTreeMap, BTreeSet};

use tt_fixtures::{Made, MadeTensor, Place, Read, Row};
use tt_model::{ByteRange, FileNo, Kind, Model, Piece, Reading, SetNo, Tensor, TensorNo, Words};

fn open(made: &Made) -> Model {
    tt_model::open(&made.files[0]).unwrap_or_else(|why| panic!("{}: {why}", made.label))
}

/// Calls `check` for every tensor of every model, with the tensor as written and as read.
fn each_tensor(mut check: impl FnMut(&str, &MadeTensor, TensorNo, &Tensor, &Model)) {
    for made in common::models() {
        let model = open(made);
        for written in &made.tensors {
            let what = format!("{}: {:?}", made.label, written.name);
            let no = model
                .find(&written.name)
                .unwrap_or_else(|| panic!("{what} is missing"));
            check(&what, written, no, model.tensor(no).unwrap(), &model);
        }
    }
}

/// Removes trailing dimensions of length 1. The generator reports them if it has written them, but
/// the parser drops them.
fn without_ones(shape: &[u64]) -> &[u64] {
    match shape {
        [first @ .., 1] if !first.is_empty() => without_ones(first),
        _ => shape,
    }
}

fn layer(row: Row) -> Option<u32> {
    match row {
        Row::Layer(number) => Some(number),
        Row::End => None,
    }
}

#[test]
fn types_shapes_and_ranges_match_the_generator() {
    each_tensor(|what, written, _, read, _| {
        assert_eq!(read.ty.0, written.type_number, "{what}");
        assert_eq!(read.shape, without_ones(&written.shape), "{what}");
        let place = ByteRange {
            file: FileNo(written.file),
            start: written.offset_bytes,
            end: written.offset_bytes + written.size_bytes,
        };
        assert_eq!(read.range, place, "{what}");
    });
}

#[test]
fn tensor_names_and_file_sizes_match_the_generator() {
    for made in common::models() {
        let model = open(made);
        let read: Vec<&str> = model.tensors().map(|(_, t)| t.name.as_str()).collect();
        let names: BTreeSet<&str> = read.iter().copied().collect();
        let written: BTreeSet<&str> = made.tensors.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, written, "{}", made.label);
        assert_eq!(read.len(), made.tensors.len(), "{}", made.label);
        assert_eq!(model.table().architecture, made.architecture);
        let sizes: Vec<u64> = model.files().iter().map(|file| file.size_bytes).collect();
        let on_disk = made.files.iter().map(|path| path.metadata().unwrap().len());
        assert_eq!(sizes, on_disk.collect::<Vec<u64>>(), "{}", made.label);
    }
}

#[test]
fn vocabulary_is_read_from_the_first_part() {
    // Some of the files that llama.cpp can't load have no vocabulary.
    for made in common::models().iter().filter(|made| made.engine_loads) {
        let words =
            Words::read(&made.files[0]).unwrap_or_else(|why| panic!("{}: {why}", made.label));
        for no in [0, 1, 20] {
            let word = format!("token {no}");
            assert_eq!(words.get(no), Some(word.as_bytes()), "{}", made.label);
        }
        for file in &made.files[1..] {
            let why = Words::read(file).err().unwrap();
            assert_eq!(why.to_string(), "it has no vocabulary", "{}", made.label);
        }
    }
}

#[test]
fn layers_and_kinds_match_the_generator() {
    each_tensor(|what, written, no, read, model| {
        assert_eq!(read.layer, layer(written.row), "{what}");
        let fits = match written.place {
            Place::Small => matches!(read.kind, Kind::Norm | Kind::Router | Kind::Other),
            Place::Attention(_) => matches!(read.kind, Kind::Attention(_)),
            Place::Shared => read.kind == Kind::SharedExperts,
            Place::FeedForward(_) => read.kind == Kind::FeedForward,
            Place::Experts => read.kind == Kind::Experts,
            Place::Table => read.kind == Kind::Table,
            Place::Output => read.kind == Kind::Output,
        };
        assert!(
            fits,
            "{what} has kind {:?}, but was written as {:?}",
            read.kind, written.place
        );
        for layer in model.layers() {
            let holds = layer.tensors.contains(&no);
            assert_eq!(holds, Some(layer.number) == read.layer, "{what}");
        }
    });
}

#[test]
fn access_patterns_and_skipped_tensors_match_the_generator() {
    each_tensor(|what, written, _, read, model| {
        let reading = match written.read {
            Read::Whole => Reading::Whole,
            Read::ByExpert { experts, used } => {
                let set = read.expert_set.and_then(|set| model.expert_set(set));
                let set = set.unwrap_or_else(|| panic!("{what} has no expert set"));
                assert_eq!(set.experts, experts, "{what}");
                assert_eq!(set.used_per_token, Some(used), "{what}");
                Reading::ByExpert { experts }
            }
            Read::ByRow { rows } => Reading::ByRow { rows },
            Read::ByRowAndWhole { rows } => Reading::ByRowAndWhole { rows },
        };
        assert_eq!(read.reading, reading, "{what}");
        assert_eq!(read.skipped, !written.loaded, "{what}");
    });
}

#[test]
fn expert_sets_contain_the_stacks_that_share_expert_ids() {
    for made in common::models() {
        let model = open(made);
        // No generated layer has two sets with the same number of experts, so that number is enough
        // to tell them apart.
        let mut written: BTreeMap<(Option<u32>, u32), BTreeSet<&str>> = BTreeMap::new();
        for tensor in &made.tensors {
            if let Read::ByExpert { experts, .. } = tensor.read {
                let set = written.entry((layer(tensor.row), experts)).or_default();
                set.insert(&tensor.name);
            }
        }
        let mut read = BTreeMap::new();
        for (no, set) in (0..).map(SetNo).zip(model.expert_sets()) {
            let tensors = set.tensors.iter().map(|no| model.tensor(*no).unwrap());
            assert!(tensors.clone().all(|tensor| tensor.expert_set == Some(no)));
            let names: BTreeSet<&str> = tensors.map(|tensor| tensor.name.as_str()).collect();
            read.insert((set.layer, set.experts), names);
            for layer in model.layers() {
                let holds = layer.expert_sets.contains(&no);
                assert_eq!(holds, Some(layer.number) == set.layer, "{}", made.label);
            }
        }
        assert_eq!(read, written, "{}", made.label);
        assert_eq!(read.len(), model.expert_sets().len(), "{}", made.label);
    }
}

#[test]
fn expert_slices_are_where_the_generator_wrote_them() {
    each_tensor(|what, written, no, read, model| {
        let Read::ByExpert { experts, .. } = written.read else {
            return;
        };
        let each = written.size_bytes / u64::from(experts);
        for expert in 0..experts {
            let start = written.offset_bytes + each * u64::from(expert);
            let slice = ByteRange {
                file: FileNo(written.file),
                start,
                end: start + each,
            };
            let ranges = model.ranges(Piece::Slice { tensor: no, expert });
            assert_eq!(ranges, [slice], "{what}, expert {expert}");
            let set = read.expert_set.unwrap();
            let of_expert = model.ranges(Piece::Expert { set, expert });
            assert!(of_expert.contains(&slice), "{what}, expert {expert}");
        }
        let beyond = Piece::Slice {
            tensor: no,
            expert: experts,
        };
        assert_eq!(model.ranges(beyond), [], "{what}");
    });
}

#[test]
fn expert_sizes_add_up_to_the_size_of_the_set() {
    for made in common::models() {
        let model = open(made);
        for (no, set) in (0..).map(SetNo).zip(model.expert_sets()) {
            let experts = (0..set.experts).map(|expert| Piece::Expert { set: no, expert });
            let shared_out: u64 = experts.map(|piece| model.piece_bytes(piece)).sum();
            let stacks = set.tensors.iter().map(|no| Piece::Tensor(*no));
            let all: u64 = stacks.map(|piece| model.piece_bytes(piece)).sum();
            assert_eq!(shared_out, all, "{}", made.label);
        }
    }
}

#[test]
fn bytes_per_token_match_the_generator() {
    for made in common::models() {
        let token = open(made).one_token();
        assert_eq!(token.total_bytes(), made.one_token_bytes, "{}", made.label);
        assert!(!token.incomplete, "{}", made.label);
    }
}

#[test]
fn split_model_opens_from_any_part() {
    let models = common::models();
    assert!(models.iter().any(|made| made.files.len() > 1));
    for made in models {
        let model = open(made);
        for part in &made.files {
            assert_eq!(tt_model::open(part).as_ref(), Ok(&model), "{part:?}");
        }
    }
}

#[test]
fn model_can_be_rebuilt_from_its_table() {
    // This is how a model is read from a recording, which only contains the table.
    for made in common::models() {
        let model = open(made);
        assert_eq!(Model::new(model.table().clone()).as_ref(), Ok(&model));
    }
}
