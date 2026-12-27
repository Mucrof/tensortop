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
