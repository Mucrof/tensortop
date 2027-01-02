//! Tensors that an engine merges while it loads a model.
//!
//! The options `--merge-up-gate-experts` and `--merge-qkv` of ik_llama.cpp combine matrices that are
//! always used together. Ollama does the same with some of the models in its older file format. The
//! compute graph then contains the merged tensor, which isn't in the model file, so it has to be
//! split into the tensors of the file again.
//!
//! ENGINE(ik_llama.cpp 34eb4f67): src/llama-load-tensors.cpp merge_up_gate_exps, merge_qkv
//! ENGINE(ollama 0.40.26): llama/compat/llama-ollama-compat.cpp register_gemma4_moe_gate_up_load,
//! register_glm4_ffn_concat

use std::borrow::Cow;

use tt_model::{Model, TensorId};

use crate::{
    ggml::{is_converted, type_before_repacking},
    memory::Address,
    raw_struct::Weight,
    search::TensorKey,
};

/// Names of the merged tensors, and their parts in the order in which they are in memory.
const MERGED: [(&str, &[&str]); 4] = [
    ("ffn_gate_up_exps", &["ffn_gate_exps", "ffn_up_exps"]),
    // The merged tensor has the name of its second part.
    ("ffn_up", &["ffn_gate", "ffn_up"]),
    ("attn_qkv", &["attn_q", "attn_k", "attn_v"]),
    // Used if the type of the value matrix is different.
    ("attn_qk", &["attn_q", "attn_k"]),
];

/// Architectures whose files Ollama changes like this, and the tensor that it creates in a layer.
const MERGED_BY_OLLAMA: [(&str, &str); 2] = [("gemma4", "ffn_gate_up_exps"), ("glmocr", "ffn_up")];

/// Returns the tensors of the model file that this weight contains, each with its own name, size
/// and address. That is usually just the tensor with the same name. The result is empty if the file
/// doesn't have such tensors.
pub fn tensors_in<'a>(weight: &'a Weight, model: &Model) -> Vec<(TensorId, Cow<'a, Weight>)> {
    let size_bytes = |tensor| Some(model.tensor(tensor)?.range.len_bytes());
    let same_name = model.find(&weight.name);
    if same_name.and_then(size_bytes) != Some(weight.size_bytes)
        && let Some(parts) = split(weight, model)
    {
        return parts;
    }
    let same_name = same_name.map(|tensor| (tensor, Cow::Borrowed(weight)));
    same_name.into_iter().collect()
}

/// Whether the tensor in the file has the same type and size. A file can also contain tensors that
/// were repacked before they were saved.
pub fn matches_file(weight: &Weight, model: &Model, tensor: TensorId) -> bool {
    model.tensor(tensor).is_some_and(|t| {
        type_before_repacking(t.ty.0) == weight.ty && t.range.len_bytes() == weight.size_bytes
    })
}

/// Whether the engine can't have loaded this tensor from the file. Two quantizations of a model have
/// the same tensor names, for example.
pub fn differs_from_file(weight: &Weight, model: &Model, tensor: TensorId) -> bool {
    let Some(in_file) = model.tensor(tensor) else {
        return false;
    };
    let ty = type_before_repacking(in_file.ty.0);
    // Ollama removes unused rows at the end of an embedding table.
    // ENGINE(ollama 0.40.26): llama/compat/llama-ollama-compat.cpp handle_gemma3n
    let is_shortened = weight.name == "token_embd.weight"
        && weight.ty == ty
        && weight.size_bytes < in_file.range.len_bytes();
    !matches_file(weight, model, tensor) && !is_converted(ty, weight.ty) && !is_shortened
}

/// Splits a merged tensor. Returns `None` if it isn't one, or if the sizes of the parts don't match.
fn split<'a>(weight: &Weight, model: &Model) -> Option<Vec<(TensorId, Cow<'a, Weight>)>> {
    MERGED.iter().find_map(|(merged, parts)| {
        let (layer, ending) = weight.name.split_once(&format!(".{merged}."))?;
        let (mut end, mut split) = (weight.data.0, Vec::new());
        for part in *parts {
            let name = format!("{layer}.{part}.{ending}");
            let tensor = model.find(&name)?;
            let size_bytes = model.tensor(tensor)?.range.len_bytes();
            // For experts this is only an approximation, because the engine stores the matrices of
            // each expert next to each other. It makes a difference if some of them are swapped
            // out: the RAM usage is then assigned to the wrong experts.
            let data = Address(end);
            end = end.checked_add(size_bytes)?;
            let part = Weight {
                name,
                size_bytes,
                data,
                ..weight.clone()
            };
            split.push((tensor, Cow::Owned(part)));
        }
        let parts_bytes = end - weight.data.0;
        // For the biases of the experts, ik_llama.cpp allocates one row per neuron instead of one
        // per expert, and leaves the additional rows unused.
        let has_unused_rows = (*merged, ending) == ("ffn_gate_up_exps", "bias");
        let is_match =
            parts_bytes == weight.size_bytes || has_unused_rows && parts_bytes < weight.size_bytes;
        is_match.then_some(split)
    })
}

/// Returns the merged tensors that are in memory after Ollama has loaded this file. Another engine
/// loads the parts instead.
pub fn merged_by_ollama(model: &Model) -> Vec<TensorKey> {
    let architecture = model.table().architecture.as_str();
    let created = MERGED_BY_OLLAMA.iter().find(|(of, _)| *of == architecture);
    let rule = created.and_then(|(_, name)| MERGED.iter().find(|(merged, _)| merged == name));
    let Some((merged, parts)) = rule else {
        return Vec::new();
    };
    let merge = |layer: u32| {
        let name = |tensor: &str| format!("blk.{layer}.{tensor}.weight");
        let parts = parts
            .iter()
            .map(|part| model.tensor(model.find(&name(part))?));
        let parts: Vec<_> = parts.collect::<Option<_>>()?;
        let sizes = parts.iter().map(|part| part.range.len_bytes());
        Some(TensorKey {
            name: name(merged),
            ty: type_before_repacking(parts.first()?.ty.0),
            size_bytes: sizes.sum(),
        })
    };
    let layers = model.layers().iter();
    layers.filter_map(|layer| merge(layer.number)).collect()
}

#[cfg(test)]
pub mod tests {
    use tt_model::{FileIndex, ModelFile, TableEntry, TensorTable, TensorType};

    use super::*;
    use crate::buffer::Memory;

    pub const F32: u32 = 0;

    /// A model that contains only these tensors, given by their names and sizes.
    pub fn model(architecture: &str, tensors: &[(&str, u64)]) -> Model {
        let mut end = 0;
        let entry = |(name, size_bytes): &(&str, u64)| {
            end += size_bytes;
            TableEntry {
                name: (*name).to_owned(),
                ty: TensorType(F32),
                shape: vec![size_bytes / 4],
                file: FileIndex(0),
                offset_bytes: end - size_bytes,
                size_bytes: *size_bytes,
            }
        };
        let entries: Vec<TableEntry> = tensors.iter().map(entry).collect();
        let file = ModelFile {
            name: "model.gguf".to_owned(),
            size_bytes: end,
            model_start: 0,
        };
        let table = TensorTable {
            name: "model".to_owned(),
            architecture: architecture.to_owned(),
            files: vec![file],
            entries,
            experts_used: Vec::new(),
            value_experts_used: Vec::new(),
        };
        Model::new(table).unwrap()
    }

    /// Names, sizes and addresses of the tensors in a weight that is at address 1000.
    fn parts(name: &str, size_bytes: u64, model: &Model) -> Vec<(String, u64, u64)> {
        let weight = Weight {
            name: name.to_owned(),
            ty: F32,
            size_bytes,
            data: Address(1000),
            memory: Some(Memory::Cpu),
            is_repacked: false,
            rows: 1,
            experts: 1,
            buffer: Address::NONE,
        };
        let part = |(tensor, part): (TensorId, Cow<'_, Weight>)| {
            assert_eq!(model.find(&part.name), Some(tensor));
            (part.name.clone(), part.size_bytes, part.data.0)
        };
        tensors_in(&weight, model).into_iter().map(part).collect()
    }

    fn part(name: &str, size_bytes: u64, address: u64) -> (String, u64, u64) {
        (name.to_owned(), size_bytes, address)
    }

    /// In a GLM-OCR model, Ollama appends `ffn_up` to `ffn_gate` and calls the result `ffn_up`.
    #[test]
    fn weight_with_the_name_of_a_part_is_only_split_if_it_contains_all_parts() {
        const GATE: &str = "blk.0.ffn_gate.weight";
        const UP: &str = "blk.0.ffn_up.weight";
        let model = model("glmocr", &[(GATE, 64), (UP, 64)]);
        let both = [part(GATE, 64, 1000), part(UP, 64, 1064)];
        assert_eq!(parts(UP, 128, &model), both);
        assert_eq!(parts(UP, 64, &model), [part(UP, 64, 1000)]);
        // The caller compares the size and doesn't accept this one.
        assert_eq!(parts(UP, 96, &model), [part(UP, 96, 1000)]);
        assert_eq!(parts(GATE, 128, &model), [part(GATE, 128, 1000)]);
    }

    #[test]
    fn only_merged_biases_of_experts_can_be_larger_than_their_parts() {
        const NAMES: [&str; 4] = [
            "blk.0.ffn_gate_exps.weight",
            "blk.0.ffn_up_exps.weight",
            "blk.0.ffn_gate_exps.bias",
            "blk.0.ffn_up_exps.bias",
        ];
        let model = model("gpt-oss", &NAMES.map(|name| (name, 32)));
        let weights = [part(NAMES[0], 32, 1000), part(NAMES[1], 32, 1032)];
        let biases = [part(NAMES[2], 32, 1000), part(NAMES[3], 32, 1032)];
        let merged = |ending: &str, size_bytes| {
            parts(
                &format!("blk.0.ffn_gate_up_exps.{ending}"),
                size_bytes,
                &model,
            )
        };
        assert_eq!(merged("weight", 64), weights);
        assert_eq!(merged("weight", 128), []);
        assert_eq!(merged("bias", 64), biases);
        assert_eq!(merged("bias", 128), biases);
        assert_eq!(merged("bias", 60), []);
    }

    #[test]
    fn tensors_merged_by_ollama_depend_on_the_architecture() {
        let tensors = [
            ("blk.0.ffn_gate.weight", 64),
            ("blk.0.ffn_up.weight", 64),
            ("blk.0.ffn_gate_exps.weight", 96),
            ("blk.0.ffn_up_exps.weight", 96),
            // Not merged, because the other part is missing.
            ("blk.1.ffn_up.weight", 64),
            ("blk.1.ffn_up_exps.weight", 96),
        ];
        let merged = |architecture| {
            let keys = merged_by_ollama(&model(architecture, &tensors)).into_iter();
            keys.map(|key| (key.name, key.size_bytes))
                .collect::<Vec<_>>()
        };
        let experts = ("blk.0.ffn_gate_up_exps.weight".to_owned(), 192);
        assert_eq!(merged("gemma4"), [experts]);
        assert_eq!(merged("glmocr"), [("blk.0.ffn_up.weight".to_owned(), 128)]);
        assert_eq!(merged("llama"), []);
    }
}
