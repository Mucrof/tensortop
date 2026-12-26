//! Models without experts.

use super::plan::{Layer, Plan, WIDTH, ends, keys, number, plan};
use crate::gguf::Type::{F16, Q4_0, Q8_0};
use crate::gguf::Value;
use crate::{Place, Read};

/// Layers without experts. The tensors of a layer stand in the order of their names, so the
/// matrices of the attention do not stand in the order of the map.
// ENGINE(llama.cpp b13710): src/models/llama.cpp load_arch_tensors
pub(super) fn dense(label: &'static str, layers: u32, hidden: u64) -> Plan {
    let mut tensors = ends(Q8_0, WIDTH);
    for number in 0..layers {
        let mut layer = Layer::new(number);
        layer.attention(1, "attn_k.weight", Q8_0, &[WIDTH, WIDTH]);
        layer.small("attn_norm.weight", &[WIDTH]);
        layer.attention(3, "attn_output.weight", Q8_0, &[WIDTH, WIDTH]);
        layer.attention(0, "attn_q.weight", Q8_0, &[WIDTH, WIDTH]);
        layer.attention(2, "attn_v.weight", Q8_0, &[WIDTH, WIDTH]);
        layer.feed_forward(0, "ffn_down.weight", F16, &[hidden, WIDTH]);
        layer.feed_forward(1, "ffn_gate.weight", Q4_0, &[WIDTH, hidden]);
        layer.small("ffn_norm.weight", &[WIDTH]);
        layer.feed_forward(2, "ffn_up.weight", Q4_0, &[WIDTH, hidden]);
        tensors.extend(layer.tensors);
    }
    let more = [("feed_forward_length", number(hidden))];
    plan(label, "llama", keys("llama", WIDTH, layers, &more), tensors)
}

/// Without an output matrix the engine uses the token table for both.
pub(super) fn tied() -> Plan {
    let mut plan = dense("tied", 3, 128);
    plan.tensors.retain(|tensor| tensor.place != Place::Output);
    for tensor in &mut plan.tensors {
        if let Read::ByRow { rows } = tensor.read {
            tensor.read = Read::ByRowAndWhole { rows };
        }
    }
    plan
}

/// Keys with values of every type, which a reader has to step over to reach the tensors.
pub(super) fn every_value() -> Plan {
    let mut plan = dense("every-value", 3, 128);
    // The number of each type, and the size of one value.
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
        let list = Value::list(&[value.clone(), value.clone(), value.clone()]);
        plan.keys.push((format!("some.value.{type_number}"), value));
        plan.keys.push((format!("some.list.{type_number}"), list));
    }
    plan.keys
        .push(("some.empty.text".to_owned(), Value::text("")));
    plan.keys
        .push(("some.empty.list".to_owned(), Value::list(&[])));
    plan
}
