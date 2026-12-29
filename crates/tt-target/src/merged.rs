//! Tensors that an engine merges while it loads a model.
//!
//! The options `--merge-up-gate-experts` and `--merge-qkv` of ik_llama.cpp combine matrices that are
//! always used together. Ollama does the same with the experts in older files of Gemma 4. The
//! compute graph then contains the merged tensor, which isn't in the model file, so it has to be
//! split into the tensors of the file again.
//!
//! ENGINE(ik_llama.cpp 34eb4f67): src/llama-load-tensors.cpp merge_up_gate_exps, merge_qkv
//! ENGINE(ollama 0.40.26): llama/compat/llama-ollama-compat.cpp register_gemma4_moe_gate_up_load

use std::borrow::Cow;

use tt_model::{Model, TensorId};

use crate::{memory::Address, raw_struct::Weight};

/// Names of the merged tensors, and their parts in the order in which they are in memory.
const MERGED: [(&str, &[&str]); 3] = [
    ("ffn_gate_up_exps", &["ffn_gate_exps", "ffn_up_exps"]),
    ("attn_qkv", &["attn_q", "attn_k", "attn_v"]),
    // Used if the type of the value matrix is different.
    ("attn_qk", &["attn_q", "attn_k"]),
];

/// Returns the tensors of the model file that this weight contains, each with its own name, size
/// and address. That is usually just the tensor with the same name. The result is empty if the file
/// doesn't have such tensors.
pub fn tensors_in<'a>(weight: &'a Weight, model: &Model) -> Vec<(TensorId, Cow<'a, Weight>)> {
    if let Some(tensor) = model.find(&weight.name) {
        return vec![(tensor, Cow::Borrowed(weight))];
    }
    let split = |(merged, parts): &(&str, &[&str])| {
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
    };
    MERGED.iter().find_map(split).unwrap_or_default()
}
