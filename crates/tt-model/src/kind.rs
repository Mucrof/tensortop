//! What a tensor is for, and how an engine reads it. Both follow from its name and its shape.
//!
//! A running engine has the last word: its work list says what it reads and how. This is what can
//! be said about a file.

/// The part that a tensor has in the model.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Kind {
    /// A matrix of the attention.
    Attention(AttentionPart),
    /// A matrix of a feed-forward block without experts.
    FeedForward,
    /// A matrix of the experts that every token uses.
    SharedExperts,
    /// A stack with one matrix per expert, or what belongs to such a stack: one row of offsets or
    /// one factor per expert.
    Experts,
    /// What chooses the experts.
    Router,
    /// The factors and offsets of a normalisation.
    Norm,
    /// A table that is read by row, such as the one that holds a row for every word piece.
    Table,
    /// The matrix that turns the result of the last layer into a score for every word piece.
    Output,
    /// Everything else, also names that nobody here knows.
    Other,
}

/// The matrices that nearly every attention has, in the order in which people name them.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum AttentionPart {
    Query,
    Key,
    Value,
    Output,
    Other,
}

/// Which of its bytes one pass reads.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Reading {
    /// All of them.
    Whole,
    /// The slices of the chosen experts.
    ByExpert { experts: u32 },
    /// The rows that were looked up.
    ByRow { rows: u64 },
    /// Looked-up rows at the start of a pass, and everything at its end: a token table that is the
    /// output matrix as well.
    ByRowAndWhole { rows: u64 },
}

/// The stacks that are read by the same expert numbers. A layer can hold several such families, each
/// with its own count.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub(crate) enum Family {
    FeedForward,
    /// Several experts of the router share one of these.
    Grouped,
    AttentionValue,
}

/// A tensor name taken apart: `blk.3.attn_q.weight` is layer 3, `attn_q` and `weight`. The part in
/// the middle can hold dots, and some names have no suffix, so only a known suffix is cut off.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Name<'a> {
    pub layer: Option<u32>,
    pub base: &'a str,
    pub suffix: &'a str,
}

const SUFFIXES: [&str; 4] = ["weight", "bias", "scale", "input_scale"];

impl<'a> Name<'a> {
    pub(crate) fn parse(name: &'a str) -> Name<'a> {
        let (layer, rest) = match split_layer(name) {
            Some((layer, rest)) => (Some(layer), rest),
            None => (None, name),
        };
        let (base, suffix) = SUFFIXES
            .into_iter()
            .find_map(|suffix| Some((rest.strip_suffix(suffix)?.strip_suffix('.')?, suffix)))
            .unwrap_or((rest, ""));
        Name {
            layer,
            base,
            suffix,
        }
    }
}

/// The number of the layer, and the name inside of it. The two halves of a translation model, which
/// both begin with layer 0, share their numbers.
fn split_layer(name: &str) -> Option<(u32, &str)> {
    let inside = name
        .strip_prefix("enc.")
        .or_else(|| name.strip_prefix("dec."))
        .unwrap_or(name);
    let (number, rest) = inside.strip_prefix("blk.")?.split_once('.')?;
    // Engines stop at a few hundred layers. A number that is too large for this type is no layer,
    // and nobody who counts up to the last layer then counts for ever.
    let number: u16 = number.parse().ok()?;
    Some((u32::from(number), rest))
}

// The names, and the operation that reads each tensor.
// ENGINE(llama.cpp b13710): src/llama-arch.cpp LLM_TENSOR_NAMES
// ENGINE(llama.cpp b13710): src/llama-arch.cpp LLM_TENSOR_INFOS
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
/// Files hold these, but the engine has no operation that reads them, and so it does not load them.
const NEVER_LOADED: [&str; 3] = [
    "cross_attn_rel_b",
    "masked_embd_centroids",
    "masked_embd_ordering",
];

/// The endings are the same in every model, also for stacks that only some of them have. One norm has
/// such an ending as well, but it holds for all experts.
pub(crate) fn family(base: &str) -> Option<Family> {
    if base.ends_with("_chexps") {
        Some(Family::Grouped)
    } else if !base.ends_with("_exps") || base.contains("norm") {
        None
    } else if base.starts_with("attn_") {
        Some(Family::AttentionValue)
    } else {
        Some(Family::FeedForward)
    }
}

pub(crate) fn never_loaded(base: &str) -> bool {
    NEVER_LOADED.contains(&base)
}

/// Whether a tensor belongs to a layer that guesses the tokens after the next one. The name is the
/// only thing that tells such a layer from the others in every file.
// ENGINE(llama.cpp b13710): src/llama-model.cpp llama_model_base::nextn_flags
pub(crate) fn guesses_ahead(name: Name) -> bool {
    name.layer.is_some() && name.base.starts_with("nextn.")
}

/// Whether a model of this architecture chooses between answers that stand in the text. It gives no
/// word piece a score, and looks up the words of the answers in what is the output matrix elsewhere.
// ENGINE(llama.cpp b13710): src/models/clef.cpp llama_clef_head::load_tensors
// ENGINE(llama.cpp b13710): src/llama-arch.cpp LLM_ARCH_NAMES
fn chooses_an_answer(architecture: &str) -> bool {
    ["clef", "clef-omni", "clef2"].contains(&architecture)
}

/// Whether a model of this architecture without an output matrix computes its scores with the token
/// table. Those that turn a text into one list of numbers have no scores either.
// ENGINE(llama.cpp b13710): src/models/bert.cpp load_arch_tensors
pub(crate) fn scores_with_token_table(architecture: &str) -> bool {
    !architecture.contains("bert") && !chooses_an_answer(architecture)
}

/// `shape` is without the ones at its end, which some writers add.
pub(crate) fn kind(name: Name, shape: &[u64], architecture: &str) -> Kind {
    let weight = name.suffix == "weight";
    let matrix = weight && shape.len() >= 2;
    match name.base {
        // A single number is a factor that holds for all experts, so it belongs to none of them.
        base if family(base).is_some() && shape != [1] => Kind::Experts,
        base if TABLES.contains(&base) && weight => Kind::Table,
        base if ROUTERS.contains(&base) => Kind::Router,
        base if base.contains("norm") => Kind::Norm,
        "output" if matrix && chooses_an_answer(architecture) => Kind::Table,
        "output" if matrix => Kind::Output,
        base if base.ends_with("_shexp") && matrix => Kind::SharedExperts,
        base if matrix && (base.starts_with("attn_") || base.starts_with("cross_attn_")) => {
            Kind::Attention(match base {
                "attn_q" => AttentionPart::Query,
                "attn_k" => AttentionPart::Key,
                "attn_v" => AttentionPart::Value,
                "attn_output" | "attn_o" => AttentionPart::Output,
                _ => AttentionPart::Other,
            })
        }
        "ffn_gate" | "ffn_down" | "ffn_up" if matrix => Kind::FeedForward,
        _ => Kind::Other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parts(name: &str) -> (Option<u32>, &str, &str) {
        let name = Name::parse(name);
        (name.layer, name.base, name.suffix)
    }

    #[test]
    fn a_name_is_cut_at_a_known_suffix_and_not_at_the_last_dot() {
        // Written by hand after names in real files.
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
    fn a_name_that_nobody_knows_is_taken_as_it_is() {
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
    fn a_kind_follows_from_the_name_and_the_shape() {
        use AttentionPart::{Key, Output, Value};
        let row: &[u64] = &[64];
        let matrix: &[u64] = &[64, 32];
        let stack: &[u64] = &[64, 32, 8];
        let table = [
            ("blk.0.attn_k.weight", matrix, Kind::Attention(Key)),
            ("blk.0.attn_v.weight", matrix, Kind::Attention(Value)),
            ("enc.blk.0.attn_o.weight", matrix, Kind::Attention(Output)),
            (
                "blk.0.attn_qkv.weight",
                matrix,
                Kind::Attention(AttentionPart::Other),
            ),
            ("blk.0.attn_k.bias", row, Kind::Other),
            ("blk.0.attn_k_norm.weight", row, Kind::Norm),
            ("blk.0.attn_q.weight.lora_a", matrix, Kind::Other),
            ("blk.0.attn_v_exps.weight", stack, Kind::Experts),
            ("blk.0.attn_v_gate.weight", matrix, Kind::Router),
            ("blk.0.ffn_up.weight", matrix, Kind::FeedForward),
            ("blk.0.ffn_up_shexp.weight", matrix, Kind::SharedExperts),
            ("blk.0.ffn_up_exps.weight", stack, Kind::Experts),
            ("blk.0.ffn_up_exps.bias", matrix, Kind::Experts),
            ("blk.0.ffn_up_exps.scale", row, Kind::Experts),
            ("blk.0.ffn_up_exps.scale", &[1], Kind::Other),
            ("blk.0.ffn_gate_up_exps.weight", stack, Kind::Experts),
            ("blk.0.ffn_down_chexps.weight", stack, Kind::Experts),
            ("blk.0.ffn_norm_exps.weight", row, Kind::Norm),
            ("blk.0.ffn_gate_inp.weight", matrix, Kind::Router),
            ("blk.0.ffn_gate_inp_shexp.weight", row, Kind::Router),
            ("blk.0.exp_probs_b.bias", row, Kind::Router),
            ("token_embd.weight", matrix, Kind::Table),
            ("per_layer_token_embd.scale", row, Kind::Other),
            ("output.weight", matrix, Kind::Output),
            ("output.bias", row, Kind::Other),
            ("rope_freqs.weight", row, Kind::Other),
            ("something.new", matrix, Kind::Other),
        ];
        for (name, shape, expected) in table {
            let found = kind(Name::parse(name), shape, "llama");
            assert_eq!(found, expected, "{name}");
        }
    }
}
