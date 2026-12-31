//! Model files in the format of Ollama's former engine.
//!
//! Ollama uses llama.cpp now, but still publishes some models in its older format, and users have
//! others that they downloaded earlier. In these files, a few tensors have names that llama.cpp
//! doesn't know, and the text model can be in the same file as the encoder for images or audio.
//! Ollama's build of llama.cpp renames these tensors and ignores the encoder when it loads the text
//! model.

// ENGINE(ollama 0.40.26): llama/compat/llama-ollama-compat.cpp translate_metadata

/// The architectures that have the tensor, its name in the file, and its name in the engine. The
/// names don't include the layer.
const RENAMED: [(&[&str], &str, &str); 15] = [
    (
        &["gptoss", "glmocr"],
        "attn_out.weight",
        "attn_output.weight",
    ),
    (&["gptoss"], "attn_out.bias", "attn_output.bias"),
    (&["gptoss"], "attn_sinks", "attn_sinks.weight"),
    (&["gptoss"], "ffn_norm.weight", "post_attention_norm.weight"),
    (
        &["glmocr"],
        "post_attn_norm.weight",
        "post_attention_norm.weight",
    ),
    (&["glmocr"], "post_ffn_norm.weight", "post_ffw_norm.weight"),
    (
        &["gemma4"],
        "ffn_gate_inp.per_expert_scale",
        "ffn_down_exps.scale",
    ),
    (
        &["nemotron_h_moe", "nemotron_h_omni"],
        "ffn_latent_in.weight",
        "ffn_latent_down.weight",
    ),
    (
        &["nemotron_h_moe", "nemotron_h_omni"],
        "ffn_latent_out.weight",
        "ffn_latent_up.weight",
    ),
    (
        &["qwen35", "qwen35moe", "qwen3next"],
        "ssm_dt",
        "ssm_dt.bias",
    ),
    (&["laguna"], "attn_g.weight", "attn_gate.weight"),
    // EmbeddingGemma.
    (&["gemma3"], "dense.0.weight", "dense_2.weight"),
    (&["gemma3"], "dense.1.weight", "dense_3.weight"),
    (&["gemma3"], "norm.weight", "output_norm.weight"),
    (&["lfm2"], "output_norm.weight", "token_embd_norm.weight"),
];

/// The architecture of a file that only contains an encoder for images or audio.
pub(crate) const ENCODER: &str = "clip";

/// Start of the names of tensors that belong to an encoder for images or audio, or to the projector
/// after it. No text model of llama.cpp has such names.
const ENCODER_PARTS: [&str; 5] = ["v.", "mm.", "a.", "s.", "model.vision_tower."];

/// Returns the name of this tensor in the engine if it differs from the one in the file.
pub(crate) fn renamed(architecture: &str, name: &str) -> Option<String> {
    let of_layer = name
        .strip_prefix("blk.")
        .and_then(|rest| Some(rest.split_once('.')?.1));
    let general = of_layer.unwrap_or(name);
    let mut table = RENAMED.iter();
    let (.., new) = table
        .find(|(architectures, old, _)| architectures.contains(&architecture) && *old == general)?;
    Some(format!("{}{new}", &name[..name.len() - general.len()]))
}

/// Whether a tensor with this name belongs to an encoder.
pub(crate) fn has_encoder_name(name: &str) -> bool {
    ENCODER_PARTS.iter().any(|start| name.starts_with(start))
}

/// Whether the tensor belongs to an encoder or an MTP layer in the file of a text model.
pub(crate) fn is_outside_text_model(architecture: &str, name: &str) -> bool {
    architecture != ENCODER && (has_encoder_name(name) || name.starts_with("mtp."))
}
