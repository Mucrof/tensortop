//! MoE models.

use super::plan::{
    HEADS, Layer, ModelPlan, WIDTH, non_layer_tensors, number, plan, required_metadata,
};
use crate::gguf::Type::{F32, Mxfp4, Q4_0, Q4K, Q6K, Q8_0};
use crate::gguf::Value;

/// Two layers with eight experts, of which every token uses three. An expert takes up more space in
/// `ffn_down_exps` than in the other two tensors, because that one has a different type.
// ENGINE(llama.cpp b13710): src/models/olmoe.cpp load_arch_tensors
pub(super) fn experts() -> ModelPlan {
    // Blocks of Q4_K and Q6_K have 256 numbers.
    const WIDTH: u64 = 256;
    const ALL: u64 = 8;
    const USED: u32 = 3;
    let mut tensors = non_layer_tensors(Q4K, WIDTH);
    for number in 0..2 {
        let mut layer = Layer::new(number);
        layer.attention(1, "attn_k.weight", Q4K, &[WIDTH, WIDTH]);
        layer.small("attn_k_norm.weight", &[WIDTH]);
        layer.small("attn_norm.weight", &[WIDTH]);
        layer.attention(3, "attn_output.weight", Q4K, &[WIDTH, WIDTH]);
        layer.attention(0, "attn_q.weight", Q4K, &[WIDTH, WIDTH]);
        layer.small("attn_q_norm.weight", &[WIDTH]);
        layer.attention(2, "attn_v.weight", Q6K, &[WIDTH, WIDTH]);
        layer.experts(USED, "ffn_down_exps.weight", Q6K, &[WIDTH, WIDTH, ALL]);
        layer.experts(USED, "ffn_gate_exps.weight", Q4K, &[WIDTH, WIDTH, ALL]);
        layer.small("ffn_gate_inp.weight", &[WIDTH, ALL]);
        layer.small("ffn_norm.weight", &[WIDTH]);
        layer.experts(USED, "ffn_up_exps.weight", Q4K, &[WIDTH, WIDTH, ALL]);
        tensors.extend(layer.tensors);
    }
    let more = [
        ("feed_forward_length", number(WIDTH)),
        ("expert_count", number(ALL)),
        ("expert_used_count", Value::u32(USED)),
    ];
    plan(
        "experts",
        "olmoe",
        required_metadata("olmoe", WIDTH, 2, &more),
        tensors,
    )
}

/// More experts than a narrow terminal has columns. Their number isn't a multiple of any common
/// terminal width.
// ENGINE(llama.cpp b13710): src/models/qwen3moe.cpp load_arch_tensors
pub(super) fn many_experts() -> ModelPlan {
    const HIDDEN: u64 = 32;
    const ALL: u64 = 130;
    const USED: u32 = 5;
    const HEAD: u64 = WIDTH / HEADS;
    let mut tensors = non_layer_tensors(Q8_0, WIDTH);
    for number in 0..2 {
        let mut layer = Layer::new(number);
        layer.attention(1, "attn_k.weight", Q8_0, &[WIDTH, WIDTH]);
        layer.small("attn_k_norm.weight", &[HEAD]);
        layer.small("attn_norm.weight", &[WIDTH]);
        layer.attention(3, "attn_output.weight", Q8_0, &[WIDTH, WIDTH]);
        layer.attention(0, "attn_q.weight", Q8_0, &[WIDTH, WIDTH]);
        layer.small("attn_q_norm.weight", &[HEAD]);
        layer.attention(2, "attn_v.weight", Q8_0, &[WIDTH, WIDTH]);
        layer.experts(USED, "ffn_down_exps.weight", Q4_0, &[HIDDEN, WIDTH, ALL]);
        layer.experts(USED, "ffn_gate_exps.weight", Q4_0, &[WIDTH, HIDDEN, ALL]);
        layer.small("ffn_gate_inp.weight", &[WIDTH, ALL]);
        layer.small("ffn_norm.weight", &[WIDTH]);
        layer.experts(USED, "ffn_up_exps.weight", Q4_0, &[WIDTH, HIDDEN, ALL]);
        tensors.extend(layer.tensors);
    }
    let more = [
        ("feed_forward_length", number(HIDDEN)),
        ("expert_count", number(ALL)),
        ("expert_used_count", Value::u32(USED)),
        ("expert_feed_forward_length", number(HIDDEN)),
    ];
    let keys = required_metadata("qwen3moe", WIDTH, 2, &more);
    plan("many-experts", "qwen3moe", keys, tensors)
}

/// The experts also have biases. These are stacked tensors with two dimensions instead of three.
// ENGINE(llama.cpp b13710): src/models/openai-moe.cpp load_arch_tensors
pub(super) fn expert_biases(label: &'static str) -> ModelPlan {
    const HIDDEN: u64 = 96;
    const ALL: u64 = 4;
    const USED: u32 = 2;
    let mut tensors = non_layer_tensors(Q8_0, WIDTH);
    for number in 0..2 {
        let mut layer = Layer::new(number);
        layer.small("attn_k.bias", &[WIDTH]);
        layer.attention(1, "attn_k.weight", Q8_0, &[WIDTH, WIDTH]);
        layer.small("attn_norm.weight", &[WIDTH]);
        layer.small("attn_output.bias", &[WIDTH]);
        layer.attention(3, "attn_output.weight", Q8_0, &[WIDTH, WIDTH]);
        layer.small("attn_q.bias", &[WIDTH]);
        layer.attention(0, "attn_q.weight", Q8_0, &[WIDTH, WIDTH]);
        layer.small("attn_sinks.weight", &[HEADS]);
        layer.small("attn_v.bias", &[WIDTH]);
        layer.attention(2, "attn_v.weight", Q8_0, &[WIDTH, WIDTH]);
        layer.experts(USED, "ffn_down_exps.bias", F32, &[WIDTH, ALL]);
        layer.experts(USED, "ffn_down_exps.weight", Mxfp4, &[HIDDEN, WIDTH, ALL]);
        layer.experts(USED, "ffn_gate_exps.bias", F32, &[HIDDEN, ALL]);
        layer.experts(USED, "ffn_gate_exps.weight", Mxfp4, &[WIDTH, HIDDEN, ALL]);
        layer.small("ffn_gate_inp.bias", &[ALL]);
        layer.small("ffn_gate_inp.weight", &[WIDTH, ALL]);
        layer.experts(USED, "ffn_up_exps.bias", F32, &[HIDDEN, ALL]);
        layer.experts(USED, "ffn_up_exps.weight", Mxfp4, &[WIDTH, HIDDEN, ALL]);
        layer.small("post_attention_norm.weight", &[WIDTH]);
        tensors.extend(layer.tensors);
    }
    let more = [
        ("feed_forward_length", number(HIDDEN)),
        ("attention.sliding_window", Value::u32(128)),
        ("expert_count", number(ALL)),
        ("expert_used_count", Value::u32(USED)),
        ("expert_feed_forward_length", number(HIDDEN)),
    ];
    plan(
        label,
        "gpt-oss",
        required_metadata("gpt-oss", WIDTH, 2, &more),
        tensors,
    )
}

/// The second layer selects experts twice: three of six in the attention, and two of five in the
/// feed-forward part.
// ENGINE(llama.cpp b13710): src/models/k2-horizon.cpp load_arch_tensors
pub(super) fn two_expert_sets() -> ModelPlan {
    const DENSE_HIDDEN: u64 = 128;
    const HIDDEN: u64 = 64;
    const ALL: u64 = 5;
    const USED: u32 = 2;
    const ALL_VALUES: u64 = 6;
    const USED_VALUES: u32 = 3;
    let mut first = Layer::new(0);
    first.small("attn_norm.weight", &[WIDTH]);
    first.attention(0, "attn_q.weight", Q8_0, &[WIDTH, WIDTH]);
    first.attention(1, "attn_k.weight", Q8_0, &[WIDTH, WIDTH]);
    first.small("attn_q_norm.weight", &[WIDTH]);
    first.small("attn_k_norm.weight", &[WIDTH]);
    first.attention(2, "attn_v.weight", Q8_0, &[WIDTH, WIDTH]);
    first.attention(3, "attn_output.weight", Q8_0, &[WIDTH, WIDTH]);
    first.small("ffn_norm.weight", &[WIDTH]);
    first.feed_forward(0, "ffn_gate.weight", Q8_0, &[WIDTH, DENSE_HIDDEN]);
    first.feed_forward(1, "ffn_down.weight", Q8_0, &[DENSE_HIDDEN, WIDTH]);
    first.feed_forward(2, "ffn_up.weight", Q8_0, &[WIDTH, DENSE_HIDDEN]);
    let mut second = Layer::new(1);
    second.small("attn_norm.weight", &[WIDTH]);
    second.attention(0, "attn_q.weight", Q8_0, &[WIDTH, WIDTH]);
    second.attention(1, "attn_k.weight", Q8_0, &[WIDTH, WIDTH]);
    second.small("attn_v_gate.weight", &[WIDTH, ALL_VALUES]);
    second.experts(
        USED_VALUES,
        "attn_v_exps.weight",
        Q8_0,
        &[WIDTH, WIDTH, ALL_VALUES],
    );
    second.attention(2, "attn_output.weight", Q8_0, &[WIDTH, WIDTH]);
    second.small("ffn_norm.weight", &[WIDTH]);
    second.small("ffn_gate_inp.weight", &[WIDTH, ALL]);
    second.small("exp_probs_b.bias", &[ALL]);
    second.experts(USED, "ffn_up_exps.weight", Q8_0, &[WIDTH, HIDDEN, ALL]);
    second.experts(USED, "ffn_gate_exps.weight", Q8_0, &[WIDTH, HIDDEN, ALL]);
    second.experts(USED, "ffn_down_exps.weight", Q8_0, &[HIDDEN, WIDTH, ALL]);
    let mut tensors = non_layer_tensors(Q8_0, WIDTH);
    tensors.extend(first.tensors);
    tensors.extend(second.tensors);
    let more = [
        ("feed_forward_length", number(DENSE_HIDDEN)),
        ("leading_dense_block_count", Value::u32(1)),
        ("expert_count", number(ALL)),
        ("expert_used_count", Value::u32(USED)),
        ("expert_feed_forward_length", number(HIDDEN)),
        ("attention.value_expert_count", number(ALL_VALUES)),
        ("attention.value_expert_used_count", Value::u32(USED_VALUES)),
    ];
    plan(
        "two-expert-sets",
        "k2-horizon",
        required_metadata("k2-horizon", WIDTH, 2, &more),
        tensors,
    )
}

/// Every layer has only one role. The first one is a state-space layer (Mamba-2) and the second one
/// is attention only. The other two are MoE layers, which differ in the number of experts, the
/// number used per token and the size of an expert. For the last two of these, the metadata has
/// arrays with one value per layer, while `expert_count` is only the maximum.
// ENGINE(llama.cpp b13710): src/models/nemotron-h.cpp load_arch_tensors
pub(super) fn experts_per_layer() -> ModelPlan {
    const SHARED_HIDDEN: u64 = 64;
    const MOST: u64 = 8;
    const STATE: u64 = 16;
    const GROUPS: u64 = 2;
    const INNER: u64 = 128;
    const CONVOLVED: u64 = INNER + 2 * GROUPS * STATE;
    let mut state = Layer::new(0);
    state.small("attn_norm.weight", &[WIDTH]);
    state.small("ssm_a", &[1, HEADS]);
    state.small("ssm_conv1d.bias", &[CONVOLVED]);
    state.small("ssm_conv1d.weight", &[4, CONVOLVED]);
    state.small("ssm_d", &[1, HEADS]);
    state.small("ssm_dt.bias", &[HEADS]);
    state.small("ssm_in.weight", &[WIDTH, INNER + CONVOLVED + HEADS]);
    state.small("ssm_norm.weight", &[INNER / GROUPS, GROUPS]);
    state.small("ssm_out.weight", &[INNER, WIDTH]);
    let mut attention = Layer::new(1);
    attention.attention(1, "attn_k.weight", Q8_0, &[WIDTH, WIDTH]);
    attention.small("attn_norm.weight", &[WIDTH]);
    attention.attention(3, "attn_output.weight", Q8_0, &[WIDTH, WIDTH]);
    attention.attention(0, "attn_q.weight", Q8_0, &[WIDTH, WIDTH]);
    attention.attention(2, "attn_v.weight", Q8_0, &[WIDTH, WIDTH]);
    let mut tensors = non_layer_tensors(Q8_0, WIDTH);
    tensors.extend(state.tensors);
    tensors.extend(attention.tensors);
    for (number, all, used, hidden_size) in [(2, MOST, 2, 32), (3, 6, 4, 64)] {
        let mut layer = Layer::new(number);
        layer.small("attn_norm.weight", &[WIDTH]);
        layer.small("exp_probs_b.bias", &[all]);
        layer.experts(
            used,
            "ffn_down_exps.weight",
            Q8_0,
            &[hidden_size, WIDTH, all],
        );
        layer.shared("ffn_down_shexp.weight", Q8_0, &[SHARED_HIDDEN, WIDTH]);
        layer.small("ffn_gate_inp.weight", &[WIDTH, all]);
        layer.experts(used, "ffn_up_exps.weight", Q8_0, &[WIDTH, hidden_size, all]);
        layer.shared("ffn_up_shexp.weight", Q8_0, &[WIDTH, SHARED_HIDDEN]);
        tensors.extend(layer.tensors);
    }
    let by_layer = |values: [i32; 4]| Value::array(&values.map(Value::i32));
    let more = [
        ("attention.layer_norm_epsilon", Value::f32(1e-5)),
        ("attention.head_count_kv", by_layer([0, 4, 0, 0])),
        ("feed_forward_length", by_layer([0, 0, 64, 64])),
        ("ssm.conv_kernel", Value::u32(4)),
        ("ssm.inner_size", number(INNER)),
        ("ssm.state_size", number(STATE)),
        ("ssm.time_step_rank", number(HEADS)),
        ("ssm.group_count", number(GROUPS)),
        ("expert_count", number(MOST)),
        ("expert_used_count", by_layer([0, 0, 2, 4])),
        ("expert_feed_forward_length", by_layer([0, 0, 32, 64])),
        ("expert_shared_count", Value::u32(1)),
        ("expert_shared_feed_forward_length", number(SHARED_HIDDEN)),
    ];
    let keys = required_metadata("nemotron_h_moe", WIDTH, 4, &more);
    plan("experts-per-layer", "nemotron_h_moe", keys, tensors)
}
