//! Opens all generated models and compares them with what the generator says it wrote.

// The clippy option that allows unwrap in tests only covers functions marked `#[test]`, not their
// helper functions.
#![allow(clippy::unwrap_used)]

mod common;

use std::collections::{BTreeMap, BTreeSet};

use tt_fixtures::{ExpectedRead, GeneratedModel, GeneratedTensor, MapPosition, Row};
use tt_model::{
    ByteRange, FileIndex, Model, Piece, ReadPattern, SetId, Tensor, TensorId, TensorKind,
    Vocabulary,
};

fn open(generated: &GeneratedModel) -> Model {
    tt_model::open(&generated.files[0])
        .unwrap_or_else(|error| panic!("{}: {error}", generated.label))
}

/// Calls `check` for every tensor of every model, with the tensor as written and as read.
fn each_tensor(mut check: impl FnMut(&str, &GeneratedTensor, TensorId, &Tensor, &Model)) {
    for generated in common::models() {
        let model = open(generated);
        for written in &generated.tensors {
            let context = format!("{}: {:?}", generated.label, written.name);
            let id = model
                .find(&written.name)
                .unwrap_or_else(|| panic!("{context} is missing"));
            check(&context, written, id, model.tensor(id).unwrap(), &model);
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
        Row::NonLayer => None,
    }
}

#[test]
fn types_shapes_and_ranges_match_the_generator() {
    each_tensor(|context, written, _, read, _| {
        assert_eq!(read.ty.0, written.type_number, "{context}");
        assert_eq!(read.shape, without_ones(&written.shape), "{context}");
        let range = ByteRange {
            file: FileIndex(written.file),
            start: written.offset_bytes,
            end: written.offset_bytes + written.size_bytes,
        };
        assert_eq!(read.range, range, "{context}");
    });
}

#[test]
fn tensor_names_and_file_sizes_match_the_generator() {
    for generated in common::models() {
        let model = open(generated);
        let read: Vec<&str> = model.tensors().map(|(_, t)| t.name.as_str()).collect();
        let names: BTreeSet<&str> = read.iter().copied().collect();
        let written: BTreeSet<&str> = generated.tensors.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, written, "{}", generated.label);
        assert_eq!(read.len(), generated.tensors.len(), "{}", generated.label);
        assert_eq!(model.table().architecture, generated.architecture);
        let sizes: Vec<u64> = model.files().iter().map(|file| file.size_bytes).collect();
        let on_disk = generated
            .files
            .iter()
            .map(|path| path.metadata().unwrap().len());
        assert_eq!(sizes, on_disk.collect::<Vec<u64>>(), "{}", generated.label);
    }
}

#[test]
fn vocabulary_is_read_from_the_first_part() {
    // Some of the files that llama.cpp can't load have no vocabulary.
    for generated in common::models()
        .iter()
        .filter(|generated| generated.is_loadable)
    {
        let vocabulary = Vocabulary::read(&generated.files[0])
            .unwrap_or_else(|error| panic!("{}: {error}", generated.label));
        for number in [0, 1, 20] {
            let word = format!("token {number}");
            assert_eq!(
                vocabulary.get(number),
                Some(word.as_bytes()),
                "{}",
                generated.label
            );
        }
        for file in &generated.files[1..] {
            let error = Vocabulary::read(file).err().unwrap();
            assert_eq!(
                error.to_string(),
                "it has no vocabulary",
                "{}",
                generated.label
            );
        }
    }
}

#[test]
fn layers_and_kinds_match_the_generator() {
    each_tensor(|context, written, id, read, model| {
        assert_eq!(read.layer, layer(written.row), "{context}");
        let fits = match written.position {
            MapPosition::Small => matches!(
                read.kind,
                TensorKind::Norm | TensorKind::Router | TensorKind::Other
            ),
            MapPosition::Attention(_) => matches!(read.kind, TensorKind::Attention(_)),
            MapPosition::Shared => read.kind == TensorKind::SharedExperts,
            MapPosition::FeedForward(_) => read.kind == TensorKind::FeedForward,
            MapPosition::Experts => read.kind == TensorKind::Experts,
            MapPosition::Adapters => read.kind == TensorKind::Adapters,
            MapPosition::Table => read.kind == TensorKind::Table,
            MapPosition::Output => read.kind == TensorKind::Output,
        };
        assert!(
            fits,
            "{context} has kind {:?}, but was written as {:?}",
            read.kind, written.position
        );
        for layer in model.layers() {
            let holds = layer.tensors.contains(&id);
            assert_eq!(holds, Some(layer.number) == read.layer, "{context}");
        }
    });
}

#[test]
fn access_patterns_and_skipped_tensors_match_the_generator() {
    each_tensor(|context, written, _, read, model| {
        let read_pattern = match written.read_pattern {
            ExpectedRead::Whole => ReadPattern::Whole,
            ExpectedRead::ByExpert { experts, used } => {
                let set = read.expert_set.and_then(|set| model.expert_set(set));
                let set = set.unwrap_or_else(|| panic!("{context} has no expert set"));
                assert_eq!(set.experts, experts, "{context}");
                assert_eq!(set.used_per_token, Some(used), "{context}");
                let is_adapters = written.position == MapPosition::Adapters;
                assert_eq!(set.is_adapters, is_adapters, "{context}");
                ReadPattern::ByExpert { experts }
            }
            ExpectedRead::ByRow { rows } => ReadPattern::ByRow { rows },
            ExpectedRead::ByRowAndWhole { rows } => ReadPattern::ByRowAndWhole { rows },
        };
        assert_eq!(read.read_pattern, read_pattern, "{context}");
        assert_eq!(read.skipped, !written.is_loaded, "{context}");
    });
}

#[test]
fn expert_sets_contain_the_stacks_that_share_expert_ids() {
    for generated in common::models() {
        let model = open(generated);
        // No generated layer has two sets with the same number of experts, so that number is enough
        // to tell them apart.
        let mut written: BTreeMap<(Option<u32>, u32), BTreeSet<&str>> = BTreeMap::new();
        for tensor in &generated.tensors {
            if let ExpectedRead::ByExpert { experts, .. } = tensor.read_pattern {
                let set = written.entry((layer(tensor.row), experts)).or_default();
                set.insert(&tensor.name);
            }
        }
        let mut read = BTreeMap::new();
        for (id, set) in (0..).map(SetId).zip(model.expert_sets()) {
            let tensors = set.tensors.iter().map(|id| model.tensor(*id).unwrap());
            assert!(tensors.clone().all(|tensor| tensor.expert_set == Some(id)));
            let names: BTreeSet<&str> = tensors.map(|tensor| tensor.name.as_str()).collect();
            read.insert((set.layer, set.experts), names);
            for layer in model.layers() {
                let holds = layer.expert_sets.contains(&id);
                assert_eq!(
                    holds,
                    Some(layer.number) == set.layer,
                    "{}",
                    generated.label
                );
            }
        }
        assert_eq!(read, written, "{}", generated.label);
        assert_eq!(read.len(), model.expert_sets().len(), "{}", generated.label);
    }
}

#[test]
fn expert_slices_are_where_the_generator_wrote_them() {
    each_tensor(|context, written, id, read, model| {
        let ExpectedRead::ByExpert { experts, .. } = written.read_pattern else {
            return;
        };
        let each = written.size_bytes / u64::from(experts);
        for expert in 0..experts {
            let start = written.offset_bytes + each * u64::from(expert);
            let slice = ByteRange {
                file: FileIndex(written.file),
                start,
                end: start + each,
            };
            let ranges = model.ranges(Piece::Slice { tensor: id, expert });
            assert_eq!(ranges, [slice], "{context}, expert {expert}");
            let set = read.expert_set.unwrap();
            let of_expert = model.ranges(Piece::Expert { set, expert });
            assert!(of_expert.contains(&slice), "{context}, expert {expert}");
        }
        let beyond = Piece::Slice {
            tensor: id,
            expert: experts,
        };
        assert_eq!(model.ranges(beyond), [], "{context}");
    });
}

#[test]
fn expert_sizes_add_up_to_the_size_of_the_set() {
    for generated in common::models() {
        let model = open(generated);
        for (id, set) in (0..).map(SetId).zip(model.expert_sets()) {
            let experts = (0..set.experts).map(|expert| Piece::Expert { set: id, expert });
            let shared_out: u64 = experts.map(|piece| model.piece_bytes(piece)).sum();
            let stacks = set.tensors.iter().map(|id| Piece::Tensor(*id));
            let all: u64 = stacks.map(|piece| model.piece_bytes(piece)).sum();
            assert_eq!(shared_out, all, "{}", generated.label);
        }
    }
}

#[test]
fn bytes_per_token_match_the_generator() {
    for generated in common::models() {
        let token = open(generated).one_token_reads();
        assert_eq!(
            token.total_bytes(),
            generated.one_token_bytes,
            "{}",
            generated.label
        );
        assert!(!token.incomplete, "{}", generated.label);
    }
}

#[test]
fn split_model_opens_from_any_part() {
    let models = common::models();
    assert!(models.iter().any(|generated| generated.files.len() > 1));
    for generated in models {
        let model = open(generated);
        for part in &generated.files {
            assert_eq!(tt_model::open(part).as_ref(), Ok(&model), "{part:?}");
        }
    }
}

#[test]
fn model_can_be_rebuilt_from_its_table() {
    // This is how a model is read from a recording, which only contains the table.
    for generated in common::models() {
        let model = open(generated);
        assert_eq!(Model::new(model.table().clone()).as_ref(), Ok(&model));
    }
}
