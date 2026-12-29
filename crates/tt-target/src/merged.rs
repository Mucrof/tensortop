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

use crate::{memory::Address, raw_struct::Weight};

/// Names of the merged tensors, and their parts in the order in which they are in memory.
const MERGED: [(&str, &[&str]); 4] = [
    ("ffn_gate_up_exps", &["ffn_gate_exps", "ffn_up_exps"]),
    // The merged tensor has the name of its second part.
    ("ffn_up", &["ffn_gate", "ffn_up"]),
    ("attn_qkv", &["attn_q", "attn_k", "attn_v"]),
    // Used if the type of the value matrix is different.
    ("attn_qk", &["attn_q", "attn_k"]),
];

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
        (end - weight.data.0 == weight.size_bytes).then_some(split)
    })
}

#[cfg(test)]
mod tests {
    use tt_model::{FileIndex, ModelFile, TableEntry, TensorTable, TensorType};

    use super::*;

    const F32: u32 = 0;

    /// A model that contains only these tensors, given by their names and sizes.
    fn model(architecture: &str, tensors: &[(&str, u64)]) -> Model {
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
            is_repacked: false,
            experts: 1,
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
}
