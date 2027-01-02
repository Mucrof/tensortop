//! What is derived from tensor names, types and shapes, tested with hand-written tensor tables.

// The clippy option that allows unwrap in tests only covers functions marked `#[test]`, not their
// helper functions.
#![allow(clippy::unwrap_used)]

use tt_model::{
    AttentionPart, FileIndex, Model, ModelFile, ReadPattern, TableEntry, TensorKind, TensorTable,
    TensorType, is_encoder_tensor,
};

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

type TensorSpec<'a> = (&'a str, u32, &'a [u64]);

/// Returns a table of these tensors, stored one after the other in a single file.
fn table_of(architecture: &str, tensors: &[TensorSpec]) -> TensorTable {
    let mut end = 0;
    let mut entries = Vec::new();
    for (name, ty, shape) in tensors {
        let ty = TensorType(*ty);
        let size_bytes = ty.size_bytes(shape).unwrap();
        entries.push(TableEntry {
            name: (*name).to_owned(),
            ty,
            shape: shape.to_vec(),
            file: FileIndex(0),
            offset_bytes: end,
            size_bytes,
        });
        end += size_bytes;
    }
    TensorTable {
        name: "by hand".to_owned(),
        architecture: architecture.to_owned(),
        files: vec![ModelFile {
            name: "model.gguf".to_owned(),
            size_bytes: end,
            model_start: 0,
        }],
        entries,
        experts_used: Vec::new(),
        value_experts_used: Vec::new(),
    }
}

fn model(architecture: &str, tensors: &[TensorSpec]) -> Model {
    Model::new(table_of(architecture, tensors)).unwrap()
}

fn read_pattern(model: &Model, name: &str) -> ReadPattern {
    let id = model.find(name).unwrap();
    model.tensor(id).unwrap().read_pattern
}

#[test]
fn only_matmul_weights_of_supported_types_are_repacked() {
    let output: TensorSpec = ("output.weight", F16, &[64, 64]);
    let matrix = "blk.0.attn_q.weight";
    let stack = "blk.0.ffn_up_exps.weight";
    let tokens = "token_embd.weight";
    let table: [(TensorSpec, bool); 21] = [
        ((matrix, Q4_0, &[64, 64]), true),
        ((matrix, Q4_K, &[256, 64]), true),
        ((matrix, IQ4_NL, &[64, 64]), true),
        ((matrix, MXFP4, &[64, 64]), true),
        ((matrix, Q8_0, &[64, 64]), false),
        ((matrix, Q5_K, &[256, 64]), false),
        ((matrix, F16, &[64, 64]), false),
        // Repacking Q2_K needs AVX-512.
        ((matrix, Q2_K, &[256, 64]), false),
        // The number of rows has to be a multiple of 8.
        ((matrix, Q4_0, &[64, 8]), true),
        ((matrix, Q4_0, &[64, 60]), false),
        ((matrix, Q4_0, &[64, 4]), false),
        ((matrix, Q4_0, &[64]), false),
        ((stack, Q4_0, &[64, 64, 6]), true),
        ((stack, Q4_0, &[64, 60, 8]), false),
        // ggml counts two dimensions here, but an expert tensor needs three to be repacked.
        ((stack, Q4_0, &[64, 64, 1]), false),
        // Three dimensions, but not an expert tensor.
        (("blk.0.mixer.weight", Q4_0, &[64, 64, 8]), false),
        (("blk.0.ffn_up_exps.bias", Q4_0, &[64, 8]), false),
        ((tokens, Q4_0, &[64, 96]), false),
        (("per_layer_token_embd.weight", Q4_0, &[64, 96]), false),
        (("blk.0.ffn_gate_inp.weight", Q4_0, &[64, 8]), true),
        (("blk.0.cross_attn_rel_b.weight", Q4_0, &[64, 64]), false),
    ];
    for (line, expected) in table {
        let model = model("llama", &[line, output]);
        let repacked = model.repacked_at_load().count();
        assert_eq!(repacked, usize::from(expected), "{line:?}");
    }
}

#[test]
fn embedding_table_is_repacked_if_it_is_also_the_output_matrix() {
    let tokens: TensorSpec = ("token_embd.weight", Q4_0, &[64, 96]);
    let table = [
        ("llama", 1),
        ("bitnet", 0),
        ("bert", 0),
        ("clip", 0),
        // These load the output matrix too, but never use it.
        ("gemma-embedding", 1),
        ("llama-embed", 1),
        ("t5encoder", 1),
    ];
    for (architecture, expected) in table {
        let model = model(architecture, &[tokens]);
        assert_eq!(model.repacked_at_load().count(), expected, "{architecture}");
    }
}

#[test]
fn embedding_table_is_read_whole_only_if_used_for_logits() {
    let tokens: TensorSpec = ("token_embd.weight", F32, &[64, 96]);
    let output: TensorSpec = ("output.weight", F32, &[64, 96]);
    let by_row = ReadPattern::ByRow { rows: 96 };
    let both = ReadPattern::ByRowAndWhole { rows: 96 };
    let table: [(&str, &[TensorSpec], ReadPattern, u64); 8] = [
        ("llama", &[tokens, output], by_row, 256 + 96 * 256),
        ("llama", &[tokens], both, 96 * 256),
        ("unheard-of", &[tokens], both, 96 * 256),
        // Embedding models don't compute logits.
        ("bert", &[tokens], by_row, 256),
        ("nomic-bert-moe", &[tokens], by_row, 256),
        ("gemma-embedding", &[tokens], by_row, 256),
        ("llama-embed", &[tokens], by_row, 256),
        ("t5encoder", &[tokens], by_row, 256),
    ];
    for (architecture, tensors, expected, token_bytes) in table {
        let model = model(architecture, tensors);
        assert_eq!(read_pattern(&model, "token_embd.weight"), expected);
        assert_eq!(model.one_token_reads().total_bytes(), token_bytes);
    }
}

/// A decision head looks up the tokens of the answer options in the output matrix, or in the
/// embedding table if there is no output matrix.
#[test]
fn decision_head_reads_the_output_matrix_by_row() {
    let tokens: TensorSpec = ("token_embd.weight", Q4_0, &[64, 96]);
    let output: TensorSpec = ("output.weight", Q4_0, &[64, 96]);
    let by_row = ReadPattern::ByRow { rows: 96 };
    for architecture in ["clef", "clef-omni", "clef2"] {
        let both = model(architecture, &[tokens, output]);
        assert_eq!(read_pattern(&both, "output.weight"), by_row);
        assert_eq!(read_pattern(&both, "token_embd.weight"), by_row);
        let alone = model(architecture, &[tokens]);
        assert_eq!(read_pattern(&alone, "token_embd.weight"), by_row);
        // A Q4_0 row of 64 elements has two blocks of 18 bytes.
        for (model, token_bytes) in [(both, 72), (alone, 36)] {
            assert_eq!(model.one_token_reads().total_bytes(), token_bytes);
            assert_eq!(model.repacked_at_load().count(), 0);
        }
    }
}

#[test]
fn number_of_used_experts_can_be_global_or_per_layer() {
    let stack_shape: &[u64] = &[64, 32, 8];
    let layers: [TensorSpec; 3] = [
        ("blk.0.ffn_up_exps.weight", F32, stack_shape),
        ("blk.1.ffn_up_exps.weight", F32, stack_shape),
        ("blk.2.ffn_up_exps.weight", F32, stack_shape),
    ];
    // Metadata value, and the expected numbers for layers 0, 1 and 2.
    let table: [(&[u32], [Option<u32>; 3]); 5] = [
        (&[2], [Some(2), Some(2), Some(2)]),
        (&[1, 0, 3], [Some(1), None, Some(3)]),
        (&[1, 2], [Some(1), Some(2), None]),
        (&[100], [Some(8), Some(8), Some(8)]),
        (&[], [None, None, None]),
    ];
    let slice_bytes = 64 * 32 * 4;
    for (specified, expected) in table {
        let mut table = table_of("olmoe", &layers);
        table.experts_used = specified.to_vec();
        let model = Model::new(table).unwrap();
        let sets = model.expert_sets().iter();
        let used: Vec<Option<u32>> = sets.map(|set| set.used_per_token).collect();
        assert_eq!(used, expected, "{specified:?}");
        let token = model.one_token_reads();
        // An unknown number counts as one expert.
        let slices: u32 = expected.iter().map(|used| used.unwrap_or(1)).sum();
        assert_eq!(token.expert_bytes, u64::from(slices) * slice_bytes);
        assert_eq!(token.incomplete, expected.contains(&None), "{specified:?}");
    }
}

/// With a single expert, the stacked tensor has the shape of a normal matrix, and its biases have
/// the shape of a normal bias vector. Both still belong to the expert set.
#[test]
fn single_expert_forms_an_expert_set() {
    let up: TensorSpec = ("blk.0.ffn_up_exps.weight", F32, &[64, 32]);
    let offsets: TensorSpec = ("blk.0.ffn_up_exps.bias", F32, &[32]);
    let model = model("olmoe", &[up, offsets]);
    let sets = model.expert_sets().iter();
    let sets: Vec<_> = sets.map(|set| (set.experts, set.tensors.len())).collect();
    assert_eq!(sets, [(1, 2)]);
}

/// Several experts share a chunk expert, so two selected experts may need only one chunk expert.
/// The number of bytes per token is therefore incomplete, even though the file specifies how many
/// experts are used.
#[test]
fn number_of_used_chunk_experts_is_unknown() {
    let stack_shape: &[u64] = &[64, 32, 8];
    let experts: TensorSpec = ("blk.0.ffn_up_exps.weight", F32, stack_shape);
    let groups: TensorSpec = ("blk.0.ffn_up_chexps.weight", F32, stack_shape);
    let mut table = table_of("grovemoe", &[experts, groups]);
    table.experts_used = vec![2];
    let model = Model::new(table).unwrap();
    let sets = model.expert_sets().iter();
    let used: Vec<Option<u32>> = sets.map(|set| set.used_per_token).collect();
    assert_eq!(used, [Some(2), None]);
    let token = model.one_token_reads();
    assert_eq!(token.expert_bytes, (2 + 1) * 64 * 32 * 4);
    assert!(token.incomplete);
}

/// The bytes of a single expert can't be located in these tensors.
#[test]
fn stack_without_equal_slices_forms_no_expert_set() {
    let gate: TensorSpec = ("blk.0.attn_q.weight", F32, &[64, 64]);
    let mut interleaved = table_of("olmoe", &[gate, ("blk.0.ffn_ilv_exps.weight", I8, &[640])]);
    interleaved.experts_used = vec![2];
    let mut uneven = table_of(
        "olmoe",
        &[gate, ("blk.0.ffn_up_exps.weight", I8, &[10, 8, 8])],
    );
    uneven.experts_used = vec![2];
    uneven.entries[1].ty = TensorType(1000);
    uneven.entries[1].size_bytes = 639;
    for table in [interleaved, uneven] {
        let model = Model::new(table).unwrap();
        assert!(model.expert_sets().is_empty());
        let token = model.one_token_reads();
        assert_eq!(token.total_bytes(), 64 * 64 * 4);
        assert!(token.incomplete);
    }
}

#[test]
fn mtp_layers_are_skipped_unless_the_file_has_no_others() {
    let guess: TensorSpec = ("blk.2.nextn.eh_proj.weight", F32, &[64, 32]);
    let beside: TensorSpec = ("blk.2.attn_q.weight", F32, &[64, 32]);
    let first: TensorSpec = ("blk.0.attn_q.weight", F32, &[64, 32]);
    let norm: TensorSpec = ("output_norm.weight", F32, &[64]);
    let table: [(&[TensorSpec], &[&str]); 2] = [
        (&[first, beside, guess, norm], &[beside.0, guess.0]),
        // A draft model that consists only of MTP layers.
        (&[beside, guess, norm], &[]),
    ];
    for (tensors, expected) in table {
        let model = model("glm4moe", tensors);
        let skipped = model.tensors().filter(|(_, tensor)| tensor.skipped);
        let skipped: Vec<&str> = skipped.map(|(_, tensor)| tensor.name.as_str()).collect();
        assert_eq!(skipped, expected);
    }
}

/// Ollama's build of llama.cpp renames some tensors of the files in its older format.
#[test]
fn renamed_tensors_are_found_by_both_names() {
    let table = [
        ("gptoss", "blk.7.attn_sinks", "blk.7.attn_sinks.weight"),
        (
            "gptoss",
            "blk.7.ffn_norm.weight",
            "blk.7.post_attention_norm.weight",
        ),
        (
            "glmocr",
            "blk.7.attn_out.weight",
            "blk.7.attn_output.weight",
        ),
        (
            "glmocr",
            "blk.7.post_ffn_norm.weight",
            "blk.7.post_ffw_norm.weight",
        ),
        ("qwen35moe", "blk.7.ssm_dt", "blk.7.ssm_dt.bias"),
        ("gemma3", "dense.1.weight", "dense_3.weight"),
        // The name is only changed for some architectures.
        ("llama", "blk.7.ffn_norm.weight", "blk.7.ffn_norm.weight"),
    ];
    for (architecture, name, engine_name) in table {
        let model = model(architecture, &[(name, F32, &[64])]);
        let (id, tensor) = model.tensors().next().unwrap();
        assert_eq!(
            (tensor.name.as_str(), tensor.engine_name()),
            (name, engine_name)
        );
        assert_eq!(
            [name, engine_name].map(|name| model.find(name)),
            [Some(id); 2]
        );
    }
    // If the file contains the other name as well, it belongs to the tensor with that name.
    let tensors: [TensorSpec; 2] = [
        ("blk.0.attn_sinks", F32, &[4]),
        ("blk.0.attn_sinks.weight", F32, &[4]),
    ];
    let model = model("gptoss", &tensors);
    let found = tensors.map(|(name, ..)| model.find(name).unwrap().0);
    assert_eq!(found, [0, 1]);
}

/// Some of Ollama's files contain an encoder for images as well.
#[test]
fn encoder_is_only_used_if_the_file_contains_nothing_else() {
    let names = ["v.blk.0.attn_k.weight", "model.vision_tower.std_bias"];
    let encoder = names.map(|name| -> TensorSpec { (name, F32, &[64, 64]) });
    let output: TensorSpec = ("output.weight", F32, &[64, 96]);
    for (architecture, encoder_bytes) in [("gemma4", 0), ("clip", 2 * 64 * 256)] {
        let model = model(architecture, &[output, encoder[0], encoder[1]]);
        let is_encoder = architecture == "clip";
        assert_eq!(model.is_encoder(), is_encoder);
        assert_eq!(
            model.one_token_reads().total_bytes(),
            96 * 256 + encoder_bytes
        );
    }
    assert!(names.into_iter().all(is_encoder_tensor));
    assert!(!is_encoder_tensor("output.weight"));
}

/// A file can contain an encoder for images and one for audio.
#[test]
fn encoders_have_layers_in_their_own_file() {
    let tensors: [TensorSpec; 5] = [
        ("v.patch_embd.weight", F32, &[16, 16, 3, 64]),
        ("v.blk.0.attn_out.weight", F32, &[64, 64]),
        ("v.blk.1.ffn_up.weight", F32, &[64, 64]),
        ("a.blk.1.ffn_up.weight", F32, &[64, 64]),
        ("mm.a.mlp.1.weight", F32, &[64, 64]),
    ];
    let layers_of = |architecture| {
        let model = model(architecture, &tensors);
        let layers = model.layers().iter().map(|layer| {
            let tensors = layer.tensors.iter().map(|id| id.0);
            (layer.number, tensors.collect::<Vec<_>>())
        });
        let output = model.find("v.blk.0.attn_out.weight").unwrap();
        let kind = model.tensor(output).unwrap().kind;
        (layers.collect::<Vec<_>>(), kind)
    };
    let output = TensorKind::Attention(AttentionPart::Output);
    assert_eq!(
        layers_of("clip"),
        (vec![(0, vec![1]), (1, vec![2, 3])], output)
    );
    // The layers of the text model have the same numbers.
    assert_eq!(layers_of("gemma4"), (vec![], TensorKind::Other));
}

/// A table can also come from a recording, which is untrusted input like a model file.
#[test]
fn inconsistent_tables_are_rejected() {
    type Change = fn(&mut TensorTable);
    let changes: [(Change, &str); 8] = [
        (|table| table.entries[1].file = FileIndex(1), "unknown file"),
        (|table| table.entries[1].size_bytes += 1, "past the end"),
        (
            |table| table.entries[1].offset_bytes = u64::MAX,
            "past the end",
        ),
        (|table| table.files[0].model_start = 1, "before the model"),
        (|table| table.entries[0].size_bytes += 1, "overlap"),
        (|table| table.entries.swap(0, 1), "comes after"),
        (
            |table| table.entries[1].name = table.entries[0].name.clone(),
            "duplicate tensor one",
        ),
        (
            |table| {
                table.files[0].size_bytes = u64::MAX;
                table.files.push(table.files[0].clone());
            },
            "too large",
        ),
    ];
    let good = table_of("llama", &[("one", F32, &[64]), ("two", F32, &[64])]);
    assert!(Model::new(good.clone()).is_ok());
    for (change, expected) in changes {
        let mut bad = good.clone();
        change(&mut bad);
        let reason = Model::new(bad).unwrap_err().to_string();
        assert!(reason.contains(expected), "{expected}: {reason}");
    }
}

/// Otherwise a small recording could use up a lot of memory by listing millions of tensors.
#[test]
fn table_with_too_many_tensors_is_rejected() {
    let entry = |number: u64| TableEntry {
        name: number.to_string(),
        ty: TensorType(F32),
        shape: vec![1],
        file: FileIndex(0),
        offset_bytes: 4 * number,
        size_bytes: 4,
    };
    let mut table = table_of("llama", &[]);
    table.files[0].size_bytes = 1 << 20;
    table.entries = (0..1 << 16).map(entry).collect();
    assert!(Model::new(table.clone()).is_ok());
    table.entries.push(entry(1 << 16));
    assert_eq!(
        Model::new(table).unwrap_err().to_string(),
        "it has 65537 tensors, more than any engine can load"
    );
}
