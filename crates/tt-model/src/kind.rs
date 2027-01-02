//! Derives the role of a tensor, and how an engine reads it, from its name and shape.
//!
//! This is a prediction based on the file alone. For a running engine, the compute graph shows how
//! a tensor is really read.

/// Role of a tensor in the model.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum TensorKind {
    /// Attention matrix.
    Attention(AttentionPart),
    /// Matrix of a feed-forward block without experts.
    FeedForward,
    /// Matrix of the shared experts, which every token uses.
    SharedExperts,
    /// Stacked expert tensor with one matrix per expert, or its biases or scales.
    Experts,
    /// Stacked LoRA adapters that are a part of the model, with one matrix per adapter slot. Each
    /// token uses one slot.
    Adapters,
    /// Selects the experts, such as `ffn_gate_inp`.
    Router,
    /// Weight or bias of a normalization, such as `attn_norm`.
    Norm,
    /// Table that is read by row, such as the token embeddings.
    Table,
    /// Output matrix, which computes the logits.
    Output,
    /// Everything else, including unknown names.
    Other,
}

/// Attention matrices in their usual order: Q, K, V, output.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum AttentionPart {
    Query,
    Key,
    Value,
    Output,
    Other,
}

/// Which part of a tensor a pass reads.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ReadPattern {
    /// All of it.
    Whole,
    /// The slices of the selected experts or adapters. `experts` is the number of slices in the
    /// tensor.
    ByExpert { experts: u32 },
    /// The rows that are looked up. `rows` is the number of rows in the tensor.
    ByRow { rows: u64 },
    /// Some rows at the start of a pass, and all of it at the end: an embedding table that is also
    /// the output matrix.
    ByRowAndWhole { rows: u64 },
}

/// Stacked tensors in the same family are indexed by the same expert IDs. A layer can have several
/// families, each with its own number of experts.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub(crate) enum ExpertFamily {
    FeedForward,
    /// Chunk experts (`_chexps`). Several of the router's experts share one of them.
    Grouped,
    /// Experts for the value matrix of the attention (`attn_v_exps`).
    AttentionValue,
    /// LoRA adapters that are a part of the model.
    Adapters,
}

/// Parsed tensor name: `blk.3.attn_q.weight` has layer 3, base `attn_q` and suffix `weight`.
///
/// The base can contain dots, and some names have no suffix, so only known suffixes are split off.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct TensorName<'a> {
    pub layer: Option<u32>,
    pub base: &'a str,
    pub suffix: &'a str,
}

const SUFFIXES: [&str; 4] = ["weight", "bias", "scale", "input_scale"];

impl<'a> TensorName<'a> {
    pub(crate) fn parse(name: &'a str) -> TensorName<'a> {
        let (layer, rest) = match split_layer(name) {
            Some((layer, rest)) => (Some(layer), rest),
            None => (None, name),
        };
        let (base, suffix) = SUFFIXES
            .into_iter()
            .find_map(|suffix| Some((rest.strip_suffix(suffix)?.strip_suffix('.')?, suffix)))
            .unwrap_or((rest, ""));
        TensorName {
            layer,
            base,
            suffix,
        }
    }
}

/// Splits a name into the layer number and the rest. An encoder and a decoder layer with the same
/// number (`enc.blk.0`, `dec.blk.0`) count as one layer.
fn split_layer(name: &str) -> Option<(u32, &str)> {
    let inside = name
        .strip_prefix("enc.")
        .or_else(|| name.strip_prefix("dec."))
        .unwrap_or(name);
    let (number, rest) = inside.strip_prefix("blk.")?.split_once('.')?;
    // llama.cpp allows 512 layers. Numbers that don't fit into a u16 are not treated as layers, so
    // that a loop up to the last layer stays short even for a malicious file.
    let number: u16 = number.parse().ok()?;
    Some((u32::from(number), rest))
}

// Tensor names, and the operation that uses each tensor:
// ENGINE(llama.cpp b13710): src/llama-arch.cpp LLM_TENSOR_NAMES
// ENGINE(llama.cpp b13710): src/llama-arch.cpp LLM_TENSOR_INFOS

/// Tensors that are read with `GET_ROWS`.
const TABLES: [&str; 15] = [
    "token_embd",
    "position_embd",
    "token_types",
    "value_embd",
    "mask_embd",
    "per_layer_token_embd",
    "attn_rel_b",
    "attn_compressor_ape",
    "indexer_compressor_ape",
    "ffn_gate_tid2eid",
    "ffn_exp_embd",
    "nextn.embed_tokens",
    "markov_w1",
    "selector_predecessor",
    "selector_successor",
];
/// Tensors that take part in selecting the experts.
const ROUTERS: [&str; 9] = [
    "ffn_gate_inp",
    "ffn_gate_inp_shexp",
    "attn_v_gate",
    "ffn_router_fc1",
    "ffn_router_fc2",
    "ffn_router_eda",
    "ffn_router_out",
    "exp_probs_b",
    "exp_probs_b_vl",
];
/// Tensors that llama.cpp ignores, because no operation uses them.
const NEVER_LOADED: [&str; 3] = [
    "cross_attn_rel_b",
    "masked_embd_centroids",
    "masked_embd_ordering",
];

/// Returns the family of a stacked expert tensor, or `None` for other tensors.
///
/// All architectures use the same name endings. `ffn_norm_exps` has one of them too, but it is a
/// single norm for all experts.
pub(crate) fn family(base: &str) -> Option<ExpertFamily> {
    if base.ends_with("_chexps") {
        Some(ExpertFamily::Grouped)
    } else if !base.ends_with("_exps") || base.contains("norm") {
        None
    } else if base.starts_with("attn_") {
        Some(ExpertFamily::AttentionValue)
    } else {
        Some(ExpertFamily::FeedForward)
    }
}

/// Returns whether this tensor contains the LoRA adapters of a model that has several of them. The
/// engine selects one for each token, depending on the control tokens before it. Slot 0 contains
/// zeros and is for tokens without an adapter. In a separate adapter file, the names are different
/// (`blk.0.attn_q.weight.lora_a`).
// ENGINE(llama.cpp b13710): src/models/granite-switch.cpp load_arch_tensors
fn is_adapter_stack(base: &str, architecture: &str) -> bool {
    let matrix = [".lora_a", ".lora_b"]
        .iter()
        .find_map(|end| base.strip_suffix(end));
    architecture == "graniteswitch" && matrix.is_some_and(|matrix| !matrix.contains('.'))
}

pub(crate) fn never_loaded(base: &str) -> bool {
    NEVER_LOADED.contains(&base)
}

/// Returns whether a tensor belongs to an MTP (multi-token prediction) layer. These layers are
/// recognized by name, because the metadata key for their number is optional.
// ENGINE(llama.cpp b13710): src/llama-model.cpp llama_model_base::nextn_flags
pub(crate) fn is_mtp_tensor(name: TensorName) -> bool {
    name.layer.is_some() && name.base.starts_with("nextn.")
}

/// Returns whether this is the name of an embedding table that is read with the token IDs of the
/// input. A layer for multi-token prediction can have its own one.
// ENGINE(llama.cpp b13710): src/models/deepseek4.cpp llama_model_deepseek4::graph_mtp
pub fn is_token_table(name: &str) -> bool {
    let name = TensorName::parse(name);
    ["token_embd", "nextn.embed_tokens"].contains(&name.base) && name.suffix == "weight"
}

/// Returns whether this architecture has a decision head, which scores answer options from the
/// prompt instead of computing logits. These models read `output.weight` by row.
// ENGINE(llama.cpp b13710): src/models/clef.cpp llama_clef_head::load_tensors
// ENGINE(llama.cpp b13710): src/llama-arch.cpp LLM_ARCH_NAMES
fn has_decision_head(architecture: &str) -> bool {
    ["clef", "clef-omni", "clef2"].contains(&architecture)
}

/// Returns whether llama.cpp loads an output matrix for this architecture but never uses it. These
/// are embedding models whose code is derived from a model that generates text.
// ENGINE(llama.cpp b13710): src/models/gemma-embedding.cpp llama_model_gemma_embedding::graph
// ENGINE(llama.cpp b13710): src/models/llama.cpp llama_model_llama::graph
// ENGINE(llama.cpp b13710): src/models/t5.cpp llama_model_t5::graph
pub(crate) fn has_unused_output(architecture: &str) -> bool {
    ["gemma-embedding", "llama-embed", "t5encoder"].contains(&architecture)
}

/// Returns whether a model of this architecture computes its logits with the embedding table if it
/// has no output matrix. Embedding models, such as BERT and its variants, and models with a
/// decision head don't compute logits at all.
// ENGINE(llama.cpp b13710): src/models/bert.cpp load_arch_tensors
pub(crate) fn has_tied_output(architecture: &str) -> bool {
    !architecture.contains("bert")
        && !has_unused_output(architecture)
        && !has_decision_head(architecture)
}

/// Returns the role of a tensor. `shape` must not have trailing dimensions of length 1.
pub(crate) fn kind(name: TensorName, shape: &[u64], architecture: &str) -> TensorKind {
    let weight = name.suffix == "weight";
    let matrix = weight && shape.len() >= 2;
    match name.base {
        // A single number is a scale for all experts together, not one per expert.
        base if family(base).is_some() && shape != [1] => TensorKind::Experts,
        base if is_adapter_stack(base, architecture) => TensorKind::Adapters,
        base if TABLES.contains(&base) && weight => TensorKind::Table,
        base if ROUTERS.contains(&base) => TensorKind::Router,
        base if base.contains("norm") => TensorKind::Norm,
        "output" if matrix && has_decision_head(architecture) => TensorKind::Table,
        "output" if matrix => TensorKind::Output,
        base if base.ends_with("_shexp") && matrix => TensorKind::SharedExperts,
        base if matrix && (base.starts_with("attn_") || base.starts_with("cross_attn_")) => {
            TensorKind::Attention(match base {
                "attn_q" => AttentionPart::Query,
                "attn_k" => AttentionPart::Key,
                "attn_v" => AttentionPart::Value,
                "attn_output" | "attn_o" | "attn_out" => AttentionPart::Output,
                _ => AttentionPart::Other,
            })
        }
        "ffn_gate" | "ffn_down" | "ffn_up" if matrix => TensorKind::FeedForward,
        _ => TensorKind::Other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parts(name: &str) -> (Option<u32>, &str, &str) {
        let name = TensorName::parse(name);
        (name.layer, name.base, name.suffix)
    }

    #[test]
    fn name_is_split_at_known_suffix_not_last_dot() {
        // These names occur in real files.
        assert_eq!(parts("blk.3.attn_q.weight"), (Some(3), "attn_q", "weight"));
        assert_eq!(parts("output_norm.weight"), (None, "output_norm", "weight"));
        assert_eq!(parts("blk.12.ssm_a"), (Some(12), "ssm_a", ""));
        assert_eq!(
            parts("blk.40.nextn.eh_proj.weight"),
            (Some(40), "nextn.eh_proj", "weight")
        );
        assert_eq!(
            parts("blk.7.ffn_up_exps.input_scale"),
            (Some(7), "ffn_up_exps", "input_scale")
        );
        assert_eq!(
            parts("dec.blk.2.attn_o.weight"),
            (Some(2), "attn_o", "weight")
        );
    }

    #[test]
    fn malformed_layer_prefix_or_suffix_stays_in_base() {
        assert_eq!(parts(""), (None, "", ""));
        assert_eq!(parts("weight"), (None, "weight", ""));
        assert_eq!(parts(".weight"), (None, "", "weight"));
        assert_eq!(
            parts("blk.x.attn_q.weight"),
            (None, "blk.x.attn_q", "weight")
        );
        assert_eq!(parts("blk.70000.a"), (None, "blk.70000.a", ""));
        assert_eq!(parts("blk.7"), (None, "blk.7", ""));
    }

    #[test]
    fn other_tables_are_not_read_with_token_ids() {
        for name in ["token_embd.weight", "blk.61.nextn.embed_tokens.weight"] {
            assert!(is_token_table(name), "{name}");
        }
        // The last one is also read for images, with a single padding token.
        for name in [
            "position_embd.weight",
            "token_types.weight",
            "per_layer_token_embd.weight",
        ] {
            assert!(!is_token_table(name), "{name}");
        }
    }

    #[test]
    fn kind_is_derived_from_name_and_shape() {
        use AttentionPart::{Key, Output, Value};
        let row: &[u64] = &[64];
        let matrix: &[u64] = &[64, 32];
        let stack_shape: &[u64] = &[64, 32, 8];
        let table = [
            ("blk.0.attn_k.weight", matrix, TensorKind::Attention(Key)),
            ("blk.0.attn_v.weight", matrix, TensorKind::Attention(Value)),
            (
                "enc.blk.0.attn_o.weight",
                matrix,
                TensorKind::Attention(Output),
            ),
            (
                "blk.0.attn_qkv.weight",
                matrix,
                TensorKind::Attention(AttentionPart::Other),
            ),
            ("blk.0.attn_k.bias", row, TensorKind::Other),
            ("blk.0.attn_k_norm.weight", row, TensorKind::Norm),
            ("blk.0.attn_q.weight.lora_a", matrix, TensorKind::Other),
            ("blk.0.attn_v_exps.weight", stack_shape, TensorKind::Experts),
            ("blk.0.attn_v_gate.weight", matrix, TensorKind::Router),
            ("blk.0.ffn_up.weight", matrix, TensorKind::FeedForward),
            (
                "blk.0.ffn_up_shexp.weight",
                matrix,
                TensorKind::SharedExperts,
            ),
            ("blk.0.ffn_up_exps.weight", stack_shape, TensorKind::Experts),
            ("blk.0.ffn_up_exps.bias", matrix, TensorKind::Experts),
            ("blk.0.ffn_up_exps.scale", row, TensorKind::Experts),
            ("blk.0.ffn_up_exps.scale", &[1], TensorKind::Other),
            (
                "blk.0.ffn_gate_up_exps.weight",
                stack_shape,
                TensorKind::Experts,
            ),
            (
                "blk.0.ffn_down_chexps.weight",
                stack_shape,
                TensorKind::Experts,
            ),
            ("blk.0.ffn_norm_exps.weight", row, TensorKind::Norm),
            ("blk.0.ffn_gate_inp.weight", matrix, TensorKind::Router),
            ("blk.0.ffn_gate_inp_shexp.weight", row, TensorKind::Router),
            ("blk.0.exp_probs_b.bias", row, TensorKind::Router),
            ("token_embd.weight", matrix, TensorKind::Table),
            ("per_layer_token_embd.scale", row, TensorKind::Other),
            ("output.weight", matrix, TensorKind::Output),
            ("output.bias", row, TensorKind::Other),
            ("rope_freqs.weight", row, TensorKind::Other),
            ("something.new", matrix, TensorKind::Other),
        ];
        for (name, shape, expected) in table {
            let found = kind(TensorName::parse(name), shape, "llama");
            assert_eq!(found, expected, "{name}");
        }
    }

    #[test]
    fn only_granite_switch_contains_stacked_adapters() {
        let found = |name, architecture| kind(TensorName::parse(name), &[64, 8, 3], architecture);
        let stacked = "blk.0.attn_q.lora_a";
        assert_eq!(found(stacked, "graniteswitch"), TensorKind::Adapters);
        assert_eq!(found(stacked, "granite"), TensorKind::Other);
        let separate = "blk.0.attn_q.weight.lora_a";
        assert_eq!(found(separate, "graniteswitch"), TensorKind::Other);
    }
}
