//! The reader against the generator: every model file that it writes, compared with the table that
//! it kept when it wrote the file.

// The setting that lets tests unwrap does not reach the functions beside them.
#![allow(clippy::unwrap_used)]

mod common;

use std::collections::{BTreeMap, BTreeSet};

use tt_fixtures::{Made, MadeTensor, Place, Read, Row};
use tt_model::{ByteRange, FileNo, Kind, Model, Piece, Reading, SetNo, Tensor, TensorNo, Words};

fn open(made: &Made) -> Model {
    tt_model::open(&made.files[0]).unwrap_or_else(|why| panic!("{}: {why}", made.label))
}

/// Calls `check` with every tensor of every model, as it was written and as it was read.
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

/// The generator keeps the shape as it is stored, and some writers add ones at its end.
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
fn every_tensor_is_where_the_generator_wrote_it() {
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
fn the_reader_finds_no_tensor_that_nobody_wrote() {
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
fn the_words_are_in_the_first_file() {
    // An engine loads no model without words.
    for made in common::models().iter().filter(|made| made.engine_loads) {
        let words =
            Words::read(&made.files[0]).unwrap_or_else(|why| panic!("{}: {why}", made.label));
        for no in [0, 1, 20] {
            let word = format!("token {no}");
            assert_eq!(words.get(no), Some(word.as_bytes()), "{}", made.label);
        }
        for file in &made.files[1..] {
            let why = Words::read(file).err().unwrap();
            assert_eq!(why.to_string(), "it has no words", "{}", made.label);
        }
    }
}

#[test]
fn layers_and_kinds_follow_from_the_names() {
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
            "{what} is {:?} and not {:?}",
            read.kind, written.place
        );
        for layer in model.layers() {
            let holds = layer.tensors.contains(&no);
            assert_eq!(holds, Some(layer.number) == read.layer, "{what}");
        }
    });
}

#[test]
fn a_tensor_is_read_the_way_that_the_generator_says() {
    each_tensor(|what, written, _, read, model| {
        let reading = match written.read {
            Read::Whole => Reading::Whole,
            Read::ByExpert { experts, used } => {
                let set = read.expert_set.and_then(|set| model.expert_set(set));
                let set = set.unwrap_or_else(|| panic!("{what} belongs to no set"));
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
fn a_set_holds_the_stacks_that_share_their_expert_numbers() {
    for made in common::models() {
        let model = open(made);
        // No layer of the generator has two sets with the same number of experts.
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
fn every_expert_is_one_slice_of_each_of_its_stacks() {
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
fn every_byte_of_a_set_belongs_to_one_expert() {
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
fn one_token_reads_as_much_as_the_generator_computed() {
    for made in common::models() {
        let token = open(made).one_token();
        assert_eq!(token.total_bytes(), made.one_token_bytes, "{}", made.label);
        assert!(!token.incomplete, "{}", made.label);
    }
}

#[test]
fn any_part_of_a_split_model_opens_all_of_it() {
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
fn a_recording_gives_the_same_model_as_the_file() {
    // A recording keeps nothing but the table.
    for made in common::models() {
        let model = open(made);
        assert_eq!(Model::new(model.table().clone()).as_ref(), Ok(&model));
    }
}
