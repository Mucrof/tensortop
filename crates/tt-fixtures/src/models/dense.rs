//! Models without experts.

use super::plan::{Layer, ModelPlan, WIDTH, non_layer_tensors, number, plan, required_metadata};
use crate::gguf::Type::{F16, Q4_0, Q8_0};
use crate::gguf::Value;
use crate::{ExpectedRead, MapPosition};

/// A model without experts. The tensors of a layer are sorted by name, so the attention matrices
/// aren't stored in the order in which the map shows them.
// ENGINE(llama.cpp b13710): src/models/llama.cpp load_arch_tensors
pub(super) fn dense(label: &'static str, layers: u32, hidden_size: u64) -> ModelPlan {
    let mut tensors = non_layer_tensors(Q8_0, WIDTH);
    for number in 0..layers {
        let mut layer = Layer::new(number);
        layer.attention(1, "attn_k.weight", Q8_0, &[WIDTH, WIDTH]);
        layer.small("attn_norm.weight", &[WIDTH]);
        layer.attention(3, "attn_output.weight", Q8_0, &[WIDTH, WIDTH]);
        layer.attention(0, "attn_q.weight", Q8_0, &[WIDTH, WIDTH]);
        layer.attention(2, "attn_v.weight", Q8_0, &[WIDTH, WIDTH]);
        layer.feed_forward(0, "ffn_down.weight", F16, &[hidden_size, WIDTH]);
        layer.feed_forward(1, "ffn_gate.weight", Q4_0, &[WIDTH, hidden_size]);
        layer.small("ffn_norm.weight", &[WIDTH]);
        layer.feed_forward(2, "ffn_up.weight", Q4_0, &[WIDTH, hidden_size]);
        tensors.extend(layer.tensors);
    }
    let more = [("feed_forward_length", number(hidden_size))];
    plan(
        label,
        "llama",
        required_metadata("llama", WIDTH, layers, &more),
        tensors,
    )
}

/// A model with tied embeddings: it has no output matrix, so llama.cpp uses the embedding table
/// instead.
pub(super) fn tied_embeddings() -> ModelPlan {
    let mut plan = dense("tied", 3, 128);
    plan.tensors
        .retain(|tensor| tensor.position != MapPosition::Output);
    for tensor in &mut plan.tensors {
        if let ExpectedRead::ByRow { rows } = tensor.read_pattern {
            tensor.read_pattern = ExpectedRead::ByRowAndWhole { rows };
        }
    }
    plan
}

/// A model with two LoRA adapters for each matrix. They are stacked, with a slot for tokens without
/// an adapter before them.
// ENGINE(llama.cpp b13710): src/models/granite-switch.cpp load_arch_tensors
pub(super) fn stacked_adapters() -> ModelPlan {
    const HIDDEN: u64 = 128;
    const RANK: u64 = 8;
    const ADAPTERS: u32 = 2;
    let mut tensors = non_layer_tensors(Q8_0, WIDTH);
    for number in 0..2 {
        let mut layer = Layer::new(number);
        layer.small("attn_norm.weight", &[WIDTH]);
        layer.attention(0, "attn_qkv.weight", Q8_0, &[WIDTH, 3 * WIDTH]);
        layer.attention(1, "attn_output.weight", Q8_0, &[WIDTH, WIDTH]);
        layer.small("ffn_norm.weight", &[WIDTH]);
        layer.feed_forward(0, "ffn_gate.weight", Q8_0, &[WIDTH, HIDDEN]);
        layer.feed_forward(1, "ffn_down.weight", Q8_0, &[HIDDEN, WIDTH]);
        layer.feed_forward(2, "ffn_up.weight", Q8_0, &[WIDTH, HIDDEN]);
        for (matrix, input, output) in [
            ("attn_q", WIDTH, WIDTH),
            ("attn_k", WIDTH, WIDTH),
            ("attn_v", WIDTH, WIDTH),
            ("attn_output", WIDTH, WIDTH),
            ("ffn_gate", WIDTH, HIDDEN),
            ("ffn_up", WIDTH, HIDDEN),
            ("ffn_down", HIDDEN, WIDTH),
        ] {
            let slots = u64::from(ADAPTERS) + 1;
            layer.adapters(&format!("{matrix}.lora_a"), F16, &[input, RANK, slots]);
            layer.adapters(&format!("{matrix}.lora_b"), F16, &[RANK, output, slots]);
        }
        tensors.extend(layer.tensors);
    }
    let activate = Value::array(&[Value::i32(90), Value::i32(91)]);
    let substitute = Value::array(&[Value::i32(1), Value::i32(1)]);
    let more = [
        ("feed_forward_length", number(HIDDEN)),
        ("logit_scale", Value::f32(1.0)),
        ("adapters.count", Value::u32(ADAPTERS)),
        ("adapters.lora_rank", number(RANK)),
        ("adapters.token_ids_activate", activate),
        ("adapters.token_ids_substitute", substitute),
    ];
    let keys = required_metadata("graniteswitch", WIDTH, 2, &more);
    plan("stacked-adapters", "graniteswitch", keys, tensors)
}

/// A model with metadata values of every type. A reader has to skip them to get to the tensors.
pub(super) fn every_metadata_type() -> ModelPlan {
    let mut plan = dense("every-value", 3, 128);
    // Type number, and size of one value in bytes.
    let numbers: [(u32, usize); 11] = [
        (0, 1),
        (1, 1),
        (2, 2),
        (3, 2),
        (4, 4),
        (5, 4),
        (6, 4),
        (7, 1),
        (10, 8),
        (11, 8),
        (12, 8),
    ];
    for (type_number, size) in numbers {
        let value = Value {
            type_number,
            bytes: vec![1; size],
        };
        let list = Value::array(&[value.clone(), value.clone(), value.clone()]);
        plan.metadata
            .push((format!("some.value.{type_number}"), value));
        plan.metadata
            .push((format!("some.list.{type_number}"), list));
    }
    plan.metadata
        .push(("some.empty.text".to_owned(), Value::string("")));
    plan.metadata
        .push(("some.empty.list".to_owned(), Value::array(&[])));
    plan
}
