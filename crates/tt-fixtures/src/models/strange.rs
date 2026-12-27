//! Files that llama.cpp can't load as a model, but that a reader must be able to open.

use super::dense::dense;
use super::plan::{Layer, Plan, TOKENS, Tensor, WIDTH, end, plan};
use crate::gguf::Type::{self, F32, Q8_0};
use crate::gguf::Value;
use crate::{Place, Read};

/// Some of the tensors have an unknown type. Their size only follows from the offset of the next
/// tensor, or from the end of the file.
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

/// Unknown tensor names in a file with an unknown architecture. It has an embedding table but no
/// output matrix, so the table is expected to serve as both, as in nearly every known architecture.
pub(super) fn unknown_names() -> Plan {
    let mut layer = Layer::new(0);
    layer.small("mixer_core.weight", &[WIDTH, WIDTH]);
    layer.small("mixer_core", &[WIDTH]);
    layer.small("mixer_stack.weight", &[WIDTH, 8, 4]);
    // Layers 1 to 6 are missing.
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

/// Names with control characters that a terminal would interpret: they clear the screen, change the
/// window title, ring the bell, start a new line or reverse the text direction.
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

/// A LoRA adapter, which contains changes to a model instead of a model. The map isn't meant for
/// such files.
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
