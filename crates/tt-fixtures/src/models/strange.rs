//! Files that no engine loads as a model, and that a reader opens all the same.

use super::dense::dense;
use super::plan::{Layer, Plan, TOKENS, Tensor, WIDTH, end, plan};
use crate::gguf::Type::{self, F32, Q8_0};
use crate::gguf::Value;
use crate::{Place, Read};

/// The size of such a tensor follows only from where the next one begins, or the file ends.
pub(super) fn unknown_type() -> Plan {
    let mut plan = dense("unknown-type", 3, 128);
    plan.engine_loads = false;
    for tensor in &mut plan.tensors {
        if tensor.place == Place::FeedForward(2) {
            tensor.kind = Type::Unknown;
        }
    }
    plan
}

/// Tensors that stand on no list of names, in a file of a kind that nobody has seen. It has a token
/// table and no output matrix, so the table serves as both, as in nearly every kind that is known.
pub(super) fn unknown_names() -> Plan {
    let mut layer = Layer::new(0);
    layer.small("mixer_core.weight", &[WIDTH, WIDTH]);
    layer.small("mixer_core", &[WIDTH]);
    layer.small("mixer_stack.weight", &[WIDTH, 8, 4]);
    // The layers between are missing.
    let mut far = Layer::new(7);
    far.attention(0, "attn_q.weight", Q8_0, &[WIDTH, WIDTH]);
    let table = end("token_embd.weight", Q8_0, &[WIDTH, TOKENS], Place::Table);
    let mut tensors = vec![Tensor {
        read: Read::ByRowAndWhole { rows: TOKENS },
        ..table
    }];
    tensors.extend(layer.tensors);
    tensors.extend(far.tensors);
    for name in ["tower.3.weight", "blk.one.attn_q.weight", "blk.", "weight"] {
        tensors.push(end(name, F32, &[WIDTH], Place::Small));
    }
    let keys = vec![("general.architecture".to_owned(), Value::text("unheard-of"))];
    Plan {
        engine_loads: false,
        ..plan("unknown-names", "unheard-of", keys, tensors)
    }
}

/// Names with characters that a terminal obeys: they clear the screen, change its title, ring,
/// begin a new line, or turn the direction of the text.
pub(super) fn hostile_names() -> Plan {
    const ARCHITECTURE: &str = "llama\u{1b}]0;a title\u{7}";
    let mut layer = Layer::new(0);
    layer.small("\u{1b}[2J\u{1b}[31mffn_norm.weight", &[WIDTH]);
    layer.small("ffn_norm.weight\r\nend: 0 bytes", &[WIDTH]);
    let mut tensors = layer.tensors;
    tensors.push(end("\u{9b}31m\u{7}", F32, &[WIDTH], Place::Small));
    tensors.push(end("\u{202e}thgiew.\u{0085}", F32, &[WIDTH], Place::Small));
    let keys = vec![("general.architecture".to_owned(), Value::text(ARCHITECTURE))];
    Plan {
        engine_loads: false,
        ..plan("hostile-names", ARCHITECTURE, keys, tensors)
    }
}

/// Changes to a model instead of a model. No row of the map is meant for them.
// ENGINE(llama.cpp b13710): src/llama-adapter.cpp llama_adapter_lora_init_impl
pub(super) fn adapter() -> Plan {
    const RANK: u64 = 8;
    let mut layer = Layer::new(0);
    layer.small("attn_q.weight.lora_a", &[WIDTH, RANK]);
    layer.small("attn_q.weight.lora_b", &[RANK, WIDTH]);
    let keys = vec![
        ("general.type".to_owned(), Value::text("adapter")),
        ("general.architecture".to_owned(), Value::text("llama")),
        ("adapter.type".to_owned(), Value::text("lora")),
        ("adapter.lora.alpha".to_owned(), Value::f32(16.0)),
    ];
    Plan {
        engine_loads: false,
        ..plan("adapter", "llama", keys, layer.tensors)
    }
}
