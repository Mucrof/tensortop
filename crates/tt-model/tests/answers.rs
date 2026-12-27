//! What follows from the names, the types and the shapes of a model, for tables written by hand.

// The setting that lets tests unwrap does not reach the functions beside them.
#![allow(clippy::unwrap_used)]

use tt_model::{FileNo, Model, ModelFile, Reading, Table, TableEntry, TensorType};

const F32: u32 = 0;
const F16: u32 = 1;
const Q4_0: u32 = 2;
const Q8_0: u32 = 8;
const Q2_K: u32 = 10;
const Q4_K: u32 = 12;
const Q5_K: u32 = 13;
const IQ4_NL: u32 = 20;
const I8: u32 = 24;
const MXFP4: u32 = 39;

type Line<'a> = (&'a str, u32, &'a [u64]);

/// These tensors, one after another in one file.
fn made(architecture: &str, tensors: &[Line]) -> Table {
    let mut end = 0;
    let mut entries = Vec::new();
    for (name, ty, shape) in tensors {
        let ty = TensorType(*ty);
        let size_bytes = ty.size_bytes(shape).unwrap();
        entries.push(TableEntry {
            name: (*name).to_owned(),
            ty,
            shape: shape.to_vec(),
            file: FileNo(0),
            offset_bytes: end,
            size_bytes,
        });
        end += size_bytes;
    }
    Table {
        name: "by hand".to_owned(),
        architecture: architecture.to_owned(),
        files: vec![ModelFile {
            name: "model.gguf".to_owned(),
            size_bytes: end,
        }],
        entries,
        experts_used: Vec::new(),
        value_experts_used: Vec::new(),
    }
}

fn model(architecture: &str, tensors: &[Line]) -> Model {
    Model::new(made(architecture, tensors)).unwrap()
}

fn reading(model: &Model, name: &str) -> Reading {
    let no = model.find(name).unwrap();
    model.tensor(no).unwrap().reading
}

#[test]
fn an_engine_converts_only_the_matrices_that_it_multiplies_with() {
    let output: Line = ("output.weight", F16, &[64, 64]);
    let matrix = "blk.0.attn_q.weight";
    let stack = "blk.0.ffn_up_exps.weight";
    let tokens = "token_embd.weight";
    let table: [(Line, bool); 21] = [
        ((matrix, Q4_0, &[64, 64]), true),
        ((matrix, Q4_K, &[256, 64]), true),
        ((matrix, IQ4_NL, &[64, 64]), true),
        ((matrix, MXFP4, &[64, 64]), true),
        ((matrix, Q8_0, &[64, 64]), false),
        ((matrix, Q5_K, &[256, 64]), false),
        ((matrix, F16, &[64, 64]), false),
        // Only for processors that can do more.
        ((matrix, Q2_K, &[256, 64]), false),
        // Eight rows are mixed with each other.
        ((matrix, Q4_0, &[64, 8]), true),
        ((matrix, Q4_0, &[64, 60]), false),
        ((matrix, Q4_0, &[64, 4]), false),
        ((matrix, Q4_0, &[64]), false),
        ((stack, Q4_0, &[64, 64, 6]), true),
        ((stack, Q4_0, &[64, 60, 8]), false),
        // The engine looks for a stack with three dimensions.
        ((stack, Q4_0, &[64, 64, 1]), false),
        // A stack that holds no experts.
        (("blk.0.mixer.weight", Q4_0, &[64, 64, 8]), false),
        (("blk.0.ffn_up_exps.bias", Q4_0, &[64, 8]), false),
        ((tokens, Q4_0, &[64, 96]), false),
        (("per_layer_token_embd.weight", Q4_0, &[64, 96]), false),
        (("blk.0.ffn_gate_inp.weight", Q4_0, &[64, 8]), true),
        (("blk.0.cross_attn_rel_b.weight", Q4_0, &[64, 64]), false),
    ];
    for (line, expected) in table {
        let model = model("llama", &[line, output]);
        let converted = model.converted_at_load().count();
        assert_eq!(converted, usize::from(expected), "{line:?}");
    }
}

#[test]
fn a_token_table_is_converted_when_it_serves_as_the_output_matrix() {
    let tokens: Line = ("token_embd.weight", Q4_0, &[64, 96]);
    let table = [("llama", 1), ("bitnet", 0), ("bert", 0), ("clip", 0)];
    for (architecture, expected) in table {
        let model = model(architecture, &[tokens]);
        assert_eq!(
            model.converted_at_load().count(),
            expected,
            "{architecture}"
        );
    }
}

#[test]
fn a_token_table_is_read_whole_when_nothing_else_makes_the_scores() {
    let tokens: Line = ("token_embd.weight", F32, &[64, 96]);
    let output: Line = ("output.weight", F32, &[64, 96]);
    let by_row = Reading::ByRow { rows: 96 };
    let both = Reading::ByRowAndWhole { rows: 96 };
    let table: [(&str, &[Line], Reading, u64); 5] = [
        ("llama", &[tokens, output], by_row, 256 + 96 * 256),
        ("llama", &[tokens], both, 96 * 256),
        ("unheard-of", &[tokens], both, 96 * 256),
        // These turn a text into one list of numbers and give no token a score.
        ("bert", &[tokens], by_row, 256),
        ("nomic-bert-moe", &[tokens], by_row, 256),
    ];
    for (architecture, tensors, expected, token_bytes) in table {
        let model = model(architecture, tensors);
        assert_eq!(reading(&model, "token_embd.weight"), expected);
        assert_eq!(model.one_token().total_bytes(), token_bytes);
    }
}

/// These choose between answers that stand in the text. They look up the rows of those answers in the
/// matrix that turns a result into scores elsewhere, and in the token table when they have none.
#[test]
fn a_model_that_chooses_an_answer_reads_the_output_matrix_by_row() {
    let tokens: Line = ("token_embd.weight", Q4_0, &[64, 96]);
    let output: Line = ("output.weight", Q4_0, &[64, 96]);
    let by_row = Reading::ByRow { rows: 96 };
    for architecture in ["clef", "clef-omni", "clef2"] {
        let both = model(architecture, &[tokens, output]);
        assert_eq!(reading(&both, "output.weight"), by_row);
        assert_eq!(reading(&both, "token_embd.weight"), by_row);
        let alone = model(architecture, &[tokens]);
        assert_eq!(reading(&alone, "token_embd.weight"), by_row);
        // A row has two blocks of 18 bytes.
        for (model, token_bytes) in [(both, 72), (alone, 36)] {
            assert_eq!(model.one_token().total_bytes(), token_bytes);
            assert_eq!(model.converted_at_load().count(), 0);
        }
    }
}

#[test]
fn the_file_says_for_all_layers_or_for_each_how_many_experts_a_token_uses() {
    let stack: &[u64] = &[64, 32, 8];
    let layers: [Line; 3] = [
        ("blk.0.ffn_up_exps.weight", F32, stack),
        ("blk.1.ffn_up_exps.weight", F32, stack),
        ("blk.2.ffn_up_exps.weight", F32, stack),
    ];
    // What the file says; what holds for the layers 0, 1 and 2.
    let table: [(&[u32], [Option<u32>; 3]); 5] = [
        (&[2], [Some(2), Some(2), Some(2)]),
        (&[1, 0, 3], [Some(1), None, Some(3)]),
        (&[1, 2], [Some(1), Some(2), None]),
        (&[100], [Some(8), Some(8), Some(8)]),
        (&[], [None, None, None]),
    ];
    let slice_bytes = 64 * 32 * 4;
    for (stated, expected) in table {
        let mut table = made("olmoe", &layers);
        table.experts_used = stated.to_vec();
        let model = Model::new(table).unwrap();
        let sets = model.expert_sets().iter();
        let used: Vec<Option<u32>> = sets.map(|set| set.used_per_token).collect();
        assert_eq!(used, expected, "{stated:?}");
        let token = model.one_token();
        // At least one expert is used where nothing is said.
        let slices: u32 = expected.iter().map(|used| used.unwrap_or(1)).sum();
        assert_eq!(token.expert_bytes, u64::from(slices) * slice_bytes);
        assert_eq!(token.incomplete, expected.contains(&None), "{stated:?}");
    }
}

/// It is stored like a plain matrix, and its offsets like a plain row. Without a rule for the row,
/// the offsets would belong to no expert.
#[test]
fn a_stack_of_one_expert_is_a_set_too() {
    let up: Line = ("blk.0.ffn_up_exps.weight", F32, &[64, 32]);
    let offsets: Line = ("blk.0.ffn_up_exps.bias", F32, &[32]);
    let model = model("olmoe", &[up, offsets]);
    let sets = model.expert_sets().iter();
    let sets: Vec<_> = sets.map(|set| (set.experts, set.tensors.len())).collect();
    assert_eq!(sets, [(1, 2)]);
}

/// Several experts share a group, so two that were chosen can lie in the same one. Counted like
/// experts, the groups would make a sum look complete that nobody can know.
#[test]
fn nobody_knows_beforehand_how_many_groups_of_experts_a_token_uses() {
    let stack: &[u64] = &[64, 32, 8];
    let experts: Line = ("blk.0.ffn_up_exps.weight", F32, stack);
    let groups: Line = ("blk.0.ffn_up_chexps.weight", F32, stack);
    let mut table = made("grovemoe", &[experts, groups]);
    table.experts_used = vec![2];
    let model = Model::new(table).unwrap();
    let sets = model.expert_sets().iter();
    let used: Vec<Option<u32>> = sets.map(|set| set.used_per_token).collect();
    assert_eq!(used, [Some(2), None]);
    let token = model.one_token();
    assert_eq!(token.expert_bytes, (2 + 1) * 64 * 32 * 4);
    assert!(token.incomplete);
}

/// Nobody can say of these which bytes belong to which expert.
#[test]
fn a_stack_that_has_no_slices_is_no_set_of_experts() {
    let gate: Line = ("blk.0.attn_q.weight", F32, &[64, 64]);
    let mut interleaved = made("olmoe", &[gate, ("blk.0.ffn_ilv_exps.weight", I8, &[640])]);
    interleaved.experts_used = vec![2];
    let mut uneven = made(
        "olmoe",
        &[gate, ("blk.0.ffn_up_exps.weight", I8, &[10, 8, 8])],
    );
    uneven.experts_used = vec![2];
    uneven.entries[1].ty = TensorType(1000);
    uneven.entries[1].size_bytes = 639;
    for table in [interleaved, uneven] {
        let model = Model::new(table).unwrap();
        assert!(model.expert_sets().is_empty());
        let token = model.one_token();
        assert_eq!(token.total_bytes(), 64 * 64 * 4);
        assert!(token.incomplete);
    }
}

#[test]
fn a_layer_that_guesses_further_tokens_is_skipped_unless_it_is_all_there_is() {
    let guess: Line = ("blk.2.nextn.eh_proj.weight", F32, &[64, 32]);
    let beside: Line = ("blk.2.attn_q.weight", F32, &[64, 32]);
    let first: Line = ("blk.0.attn_q.weight", F32, &[64, 32]);
    let norm: Line = ("output_norm.weight", F32, &[64]);
    let table: [(&[Line], &[&str]); 2] = [
        (&[first, beside, guess, norm], &[beside.0, guess.0]),
        // A helper model in a file of its own.
        (&[beside, guess, norm], &[]),
    ];
    for (tensors, expected) in table {
        let model = model("glm4moe", tensors);
        let skipped = model.tensors().filter(|(_, tensor)| tensor.skipped);
        let skipped: Vec<&str> = skipped.map(|(_, tensor)| tensor.name.as_str()).collect();
        assert_eq!(skipped, expected);
    }
}

/// A recording states the same table, and nobody can trust that either.
#[test]
fn a_table_that_contradicts_itself_is_no_model() {
    type Change = fn(&mut Table);
    let changes: [(Change, &str); 7] = [
        (|table| table.entries[1].file = FileNo(1), "is not listed"),
        (|table| table.entries[1].size_bytes += 1, "beyond the end"),
        (
            |table| table.entries[1].offset_bytes = u64::MAX,
            "beyond the end",
        ),
        (|table| table.entries[0].size_bytes += 1, "overlap"),
        (|table| table.entries.swap(0, 1), "stands behind"),
        (
            |table| table.entries[1].name = table.entries[0].name.clone(),
            "twice",
        ),
        (
            |table| {
                table.files[0].size_bytes = u64::MAX;
                table.files.push(table.files[0].clone());
            },
            "larger than any disk",
        ),
    ];
    let good = made("llama", &[("one", F32, &[64]), ("two", F32, &[64])]);
    assert!(Model::new(good.clone()).is_ok());
    for (change, expected) in changes {
        let mut bad = good.clone();
        change(&mut bad);
        let why = Model::new(bad).unwrap_err().to_string();
        assert!(why.contains(expected), "{expected}: {why}");
    }
}

/// A small recording can name millions of them, and each takes memory.
#[test]
fn a_table_lists_no_more_tensors_than_any_engine_can_load() {
    let entry = |no: u64| TableEntry {
        name: no.to_string(),
        ty: TensorType(F32),
        shape: vec![1],
        file: FileNo(0),
        offset_bytes: 4 * no,
        size_bytes: 4,
    };
    let mut table = made("llama", &[]);
    table.files[0].size_bytes = 1 << 20;
    table.entries = (0..1 << 16).map(entry).collect();
    assert!(Model::new(table.clone()).is_ok());
    table.entries.push(entry(1 << 16));
    assert_eq!(
        Model::new(table).unwrap_err().to_string(),
        "it lists 65537 tensors, which is more than any engine can load"
    );
}
