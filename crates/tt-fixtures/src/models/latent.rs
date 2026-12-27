//! Models with multi-head latent attention (MLA), as in DeepSeek-V2. It has six matrices and caches
//! a compressed form of the keys and values.

// ENGINE(llama.cpp b13710): src/models/deepseek2.cpp load_arch_tensors

use super::plan::{
    HEADS, Layer, ModelPlan, WIDTH, non_layer_tensors, number, plan, required_metadata,
};
use crate::gguf::Type::{F16, F32, Q4_0, Q8_0};
use crate::gguf::Value;

const DENSE_HIDDEN: u64 = 96;
const HIDDEN: u64 = 32;
const EXPERTS: u64 = 6;
const USED: u32 = 2;
const QUERY_RANK: u64 = 32;
const RANK: u64 = 48;
const HEAD: u64 = 32;
/// Dimensions per head that carry the rotary position embedding.
const ROPE: u64 = 8;

/// A dense layer, followed by two MoE layers with shared experts. Two of the attention matrices
/// have three dimensions although they aren't stacked experts. In the last layer, a single tensor
/// contains the `gate` and `up` matrices of all experts.
pub(super) fn shared_experts() -> ModelPlan {
    const SHARED: u64 = 2;
    let mut first = Layer::new(0);
    attention(&mut first);
    dense(&mut first);
    let mut second = Layer::new(1);
    attention(&mut second);
    experts(&mut second, SHARED);
    gate_and_up(&mut second);
    let mut third = Layer::new(2);
    attention(&mut third);
    experts(&mut third, SHARED);
    let both = [WIDTH, 2 * HIDDEN, EXPERTS];
    third.experts(USED, "ffn_gate_up_exps.weight", Q4_0, &both);
    let more = [
        ("leading_dense_block_count", Value::u32(1)),
        ("expert_shared_count", number(SHARED)),
    ];
    latent("shared-experts", [first, second, third], &more)
}

/// The last layer is a NextN/MTP layer, which predicts additional tokens. llama.cpp doesn't load it
/// by default, so a pass reads nothing from it. The tensors of its shared experts are empty,
/// because one of their dimensions is 0.
// ENGINE(llama.cpp b13710): src/llama-model.cpp llama_model_base::nextn_flags
pub(super) fn skipped_layer() -> ModelPlan {
    let mut first = Layer::new(0);
    attention(&mut first);
    dense(&mut first);
    let mut second = Layer::new(1);
    attention(&mut second);
    dense(&mut second);
    let mut last = Layer::skipped_layer(2);
    attention(&mut last);
    experts(&mut last, 0);
    gate_and_up(&mut last);
    last.small("nextn.eh_proj.weight", &[2 * WIDTH, WIDTH]);
    last.small("nextn.enorm.weight", &[WIDTH]);
    last.small("nextn.hnorm.weight", &[WIDTH]);
    let more = [
        ("leading_dense_block_count", Value::u32(2)),
        ("nextn_predict_layers", Value::u32(1)),
        ("expert_shared_count", Value::u32(0)),
    ];
    latent("skipped-layer", [first, second, last], &more)
}

fn attention(layer: &mut Layer) {
    layer.attention(0, "attn_k_b.weight", F32, &[HEAD - ROPE, RANK, HEADS]);
    layer.attention(1, "attn_kv_a_mqa.weight", F16, &[WIDTH, RANK + ROPE]);
    layer.small("attn_kv_a_norm.weight", &[RANK]);
    layer.small("attn_norm.weight", &[WIDTH]);
    layer.attention(2, "attn_output.weight", Q8_0, &[HEADS * HEAD, WIDTH]);
    layer.attention(3, "attn_q_a.weight", F16, &[WIDTH, QUERY_RANK]);
    layer.small("attn_q_a_norm.weight", &[QUERY_RANK]);
    layer.attention(4, "attn_q_b.weight", Q8_0, &[QUERY_RANK, HEADS * HEAD]);
    layer.attention(5, "attn_v_b.weight", F16, &[RANK, HEAD, HEADS]);
}

fn dense(layer: &mut Layer) {
    layer.feed_forward(0, "ffn_down.weight", Q8_0, &[DENSE_HIDDEN, WIDTH]);
    layer.feed_forward(1, "ffn_gate.weight", Q8_0, &[WIDTH, DENSE_HIDDEN]);
    layer.small("ffn_norm.weight", &[WIDTH]);
    layer.feed_forward(2, "ffn_up.weight", Q8_0, &[WIDTH, DENSE_HIDDEN]);
}

/// Adds everything that an MoE layer has besides the `gate` and `up` matrices of its experts.
fn experts(layer: &mut Layer, shared: u64) {
    let shared = HIDDEN * shared;
    layer.small("exp_probs_b.bias", &[EXPERTS]);
    layer.experts(
        USED,
        "ffn_down_exps.weight",
        Q8_0,
        &[HIDDEN, WIDTH, EXPERTS],
    );
    layer.shared("ffn_down_shexp.weight", F16, &[shared, WIDTH]);
    layer.small("ffn_gate_inp.weight", &[WIDTH, EXPERTS]);
    layer.shared("ffn_gate_shexp.weight", F16, &[WIDTH, shared]);
    layer.small("ffn_norm.weight", &[WIDTH]);
    layer.shared("ffn_up_shexp.weight", F16, &[WIDTH, shared]);
}

fn gate_and_up(layer: &mut Layer) {
    layer.experts(
        USED,
        "ffn_gate_exps.weight",
        Q4_0,
        &[WIDTH, HIDDEN, EXPERTS],
    );
    layer.experts(USED, "ffn_up_exps.weight", Q4_0, &[WIDTH, HIDDEN, EXPERTS]);
}

fn latent(label: &'static str, layers: [Layer; 3], more: &[(&str, Value)]) -> ModelPlan {
    let mut tensors = non_layer_tensors(F16, WIDTH);
    tensors.extend(layers.into_iter().flat_map(|layer| layer.tensors));
    let mut all = vec![
        ("feed_forward_length", number(DENSE_HIDDEN)),
        ("attention.q_lora_rank", number(QUERY_RANK)),
        ("attention.kv_lora_rank", number(RANK)),
        // llama.cpp caches the compressed form as if it were a single head.
        ("attention.head_count_kv", Value::u32(1)),
        ("attention.key_length", number(RANK + ROPE)),
        ("attention.value_length", number(RANK)),
        ("attention.key_length_mla", number(HEAD)),
        ("attention.value_length_mla", number(HEAD)),
        ("rope.dimension_count", number(ROPE)),
        ("expert_count", number(EXPERTS)),
        ("expert_used_count", Value::u32(USED)),
        ("expert_feed_forward_length", number(HIDDEN)),
    ];
    all.extend(more.iter().cloned());
    plan(
        label,
        "deepseek2",
        required_metadata("deepseek2", WIDTH, 3, &all),
        tensors,
    )
}
