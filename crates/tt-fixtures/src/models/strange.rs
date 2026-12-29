//! Files that llama.cpp can't load as a model, but that a reader must be able to open.

use super::dense::dense;
use super::experts::expert_biases;
use super::plan::{Layer, ModelPlan, TOKENS, Tensor, WIDTH, non_layer_tensor, plan};
use crate::gguf::Type::{self, F32, Q8_0};
use crate::gguf::Value;
use crate::{ExpectedRead, MapPosition};

/// Some of the tensors have an unknown type. Their size only follows from the offset of the next
/// tensor, or from the end of the file.
pub(super) fn unknown_type() -> ModelPlan {
    let mut plan = dense("unknown-type", 3, 128);
    plan.is_loadable = false;
    for tensor in &mut plan.tensors {
        if tensor.position == MapPosition::FeedForward(2) {
            tensor.kind = Type::Unknown;
        }
    }
    plan
}

/// The model `expert-biases` in the format of Ollama's former engine. Some tensors have other names,
/// and the file also contains an encoder for images. Ollama's build of llama.cpp can load it.
// ENGINE(ollama 0.40.26): llama/compat/llama-ollama-compat.cpp handle_gptoss
pub(super) fn ollama_format() -> ModelPlan {
    let mut model = expert_biases("ollama-format");
    model.architecture = "gptoss";
    model.is_loadable = false;
    for (key, value) in &mut model.metadata {
        *key = key.replace("gpt-oss.", "gptoss.");
        if key == "general.architecture" {
            *value = Value::string("gptoss");
        }
    }
    for tensor in &mut model.tensors {
        let changes = [
            (".attn_output.", ".attn_out."),
            (".attn_sinks.weight", ".attn_sinks"),
            (".post_attention_norm.", ".ffn_norm."),
        ];
        for (name, old_name) in changes {
            tensor.name = tensor.name.replace(name, old_name);
        }
    }
    for name in ["v.blk.0.attn_k.weight", "mm.0.weight"] {
        model.tensors.push(Tensor {
            is_loaded: false,
            ..non_layer_tensor(name, F32, &[WIDTH, WIDTH], MapPosition::Small)
        });
    }
    model
}

/// Unknown tensor names in a file with an unknown architecture. It has an embedding table but no
/// output matrix, so the table is expected to serve as both, as in nearly every known architecture.
pub(super) fn unknown_names() -> ModelPlan {
    let mut layer = Layer::new(0);
    layer.small("mixer_core.weight", &[WIDTH, WIDTH]);
    layer.small("mixer_core", &[WIDTH]);
    layer.small("mixer_stack.weight", &[WIDTH, 8, 4]);
    // Layers 1 to 6 are missing.
    let mut far = Layer::new(7);
    far.attention(0, "attn_q.weight", Q8_0, &[WIDTH, WIDTH]);
    let table = non_layer_tensor(
        "token_embd.weight",
        Q8_0,
        &[WIDTH, TOKENS],
        MapPosition::Table,
    );
    let mut tensors = vec![Tensor {
        read_pattern: ExpectedRead::ByRowAndWhole { rows: TOKENS },
        ..table
    }];
    tensors.extend(layer.tensors);
    tensors.extend(far.tensors);
    for name in ["tower.3.weight", "blk.one.attn_q.weight", "blk.", "weight"] {
        tensors.push(non_layer_tensor(name, F32, &[WIDTH], MapPosition::Small));
    }
    let keys = vec![(
        "general.architecture".to_owned(),
        Value::string("unheard-of"),
    )];
    ModelPlan {
        is_loadable: false,
        ..plan("unknown-names", "unheard-of", keys, tensors)
    }
}

/// Names with control characters that a terminal would interpret: they clear the screen, change the
/// window title, ring the bell, start a new line or reverse the text direction.
pub(super) fn hostile_names() -> ModelPlan {
    const ARCHITECTURE: &str = "llama\u{1b}]0;a title\u{7}";
    let mut layer = Layer::new(0);
    layer.small("\u{1b}[2J\u{1b}[31mffn_norm.weight", &[WIDTH]);
    layer.small("ffn_norm.weight\r\nend: 0 bytes", &[WIDTH]);
    let mut tensors = layer.tensors;
    tensors.push(non_layer_tensor(
        "\u{9b}31m\u{7}",
        F32,
        &[WIDTH],
        MapPosition::Small,
    ));
    tensors.push(non_layer_tensor(
        "\u{202e}thgiew.\u{0085}",
        F32,
        &[WIDTH],
        MapPosition::Small,
    ));
    let keys = vec![(
        "general.architecture".to_owned(),
        Value::string(ARCHITECTURE),
    )];
    ModelPlan {
        is_loadable: false,
        ..plan("hostile-names", ARCHITECTURE, keys, tensors)
    }
}

/// A LoRA adapter, which contains changes to a model instead of a model. The map isn't meant for
/// such files.
// ENGINE(llama.cpp b13710): src/llama-adapter.cpp llama_adapter_lora_init_impl
pub(super) fn adapter() -> ModelPlan {
    const RANK: u64 = 8;
    let mut layer = Layer::new(0);
    layer.small("attn_q.weight.lora_a", &[WIDTH, RANK]);
    layer.small("attn_q.weight.lora_b", &[RANK, WIDTH]);
    let keys = vec![
        ("general.type".to_owned(), Value::string("adapter")),
        ("general.architecture".to_owned(), Value::string("llama")),
        ("adapter.type".to_owned(), Value::string("lora")),
        ("adapter.lora.alpha".to_owned(), Value::f32(16.0)),
    ];
    ModelPlan {
        is_loadable: false,
        ..plan("adapter", "llama", keys, layer.tensors)
    }
}
