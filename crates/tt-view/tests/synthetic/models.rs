//! Models with the tensor names, types and shapes of real ones, but without any weights.

use tt_model::{FileIndex, Model, ModelFile, TableEntry, TensorTable, TensorType};

const F32: TensorType = TensorType(0);
const F16: TensorType = TensorType(1);
const Q8_0: TensorType = TensorType(8);
const Q4_K: TensorType = TensorType(12);
const Q6_K: TensorType = TensorType(14);
const MXFP4: TensorType = TensorType(39);

struct Tensors {
    entries: Vec<TableEntry>,
    end: u64,
}

impl Tensors {
    fn new() -> Tensors {
        Tensors {
            entries: Vec::new(),
            // Space for the metadata and the tensor table.
            end: 2 << 20,
        }
    }

    fn add(&mut self, name: &str, ty: TensorType, shape: &[u64]) {
        let size_bytes = ty.size_bytes(shape).unwrap();
        self.entries.push(TableEntry {
            name: format!("{name}.weight"),
            ty,
            shape: shape.to_vec(),
            file: FileIndex(0),
            offset_bytes: self.end,
            size_bytes,
        });
        self.end = (self.end + size_bytes).next_multiple_of(32);
    }

    fn model(self, name: &str, architecture: &str, experts_used: &[u32]) -> Model {
        let file = ModelFile {
            name: format!("{name}.gguf"),
            size_bytes: self.end,
            model_start: 0,
        };
        Model::new(TensorTable {
            name: name.to_owned(),
            architecture: architecture.to_owned(),
            files: vec![file],
            entries: self.entries,
            experts_used: experts_used.to_vec(),
            value_experts_used: Vec::new(),
        })
        .unwrap()
    }
}

/// In a Q4_K_M file, some layers use more bits for two of their matrices.
fn more_bits(layer: u64, layers: u64) -> TensorType {
    let eighth = layers / 8;
    if layer < eighth || layer >= 7 * eighth || (layer - eighth) % 3 == 2 {
        Q6_K
    } else {
        Q4_K
    }
}

/// 16 layers with 64 experts each.
pub fn olmoe() -> Model {
    let (width, layers) = (2048, 16);
    let mut tensors = Tensors::new();
    tensors.add("token_embd", Q4_K, &[width, 50304]);
    for layer in 0..layers {
        let mut add = |name: &str, ty, shape: &[u64]| {
            tensors.add(&format!("blk.{layer}.{name}"), ty, shape);
        };
        add("attn_norm", F32, &[width]);
        add("attn_q", Q4_K, &[width, width]);
        add("attn_k", Q4_K, &[width, width]);
        add("attn_v", more_bits(layer, layers), &[width, width]);
        add("attn_output", Q4_K, &[width, width]);
        add("attn_q_norm", F32, &[width]);
        add("attn_k_norm", F32, &[width]);
        add("ffn_norm", F32, &[width]);
        add("ffn_gate_inp", F32, &[width, 64]);
        add("ffn_gate_exps", Q4_K, &[width, 1024, 64]);
        add(
            "ffn_down_exps",
            more_bits(layer, layers),
            &[1024, width, 64],
        );
        add("ffn_up_exps", Q4_K, &[width, 1024, 64]);
    }
    tensors.add("output_norm", F32, &[width]);
    tensors.add("output", Q6_K, &[width, 50304]);
    tensors.model("OLMoE-1B-7B Q4_K_M", "olmoe", &[8])
}

/// 32 layers without experts.
pub fn dense() -> Model {
    let (width, layers) = (4096, 32);
    let mut tensors = Tensors::new();
    tensors.add("token_embd", Q4_K, &[width, 128_256]);
    for layer in 0..layers {
        let mut add = |name: &str, ty, shape: &[u64]| {
            tensors.add(&format!("blk.{layer}.{name}"), ty, shape);
        };
        add("attn_norm", F32, &[width]);
        add("attn_q", Q4_K, &[width, width]);
        add("attn_k", Q4_K, &[width, 1024]);
        add("attn_v", more_bits(layer, layers), &[width, 1024]);
        add("attn_output", Q4_K, &[width, width]);
        add("ffn_norm", F32, &[width]);
        add("ffn_gate", Q4_K, &[width, 14336]);
        add("ffn_down", more_bits(layer, layers), &[14336, width]);
        add("ffn_up", Q4_K, &[width, 14336]);
    }
    tensors.add("output_norm", F32, &[width]);
    tensors.add("rope_freqs", F32, &[64]);
    tensors.add("output", Q6_K, &[width, 128_256]);
    tensors.model("Llama 3.1 8B Instruct Q4_K_M", "llama", &[])
}

/// 40 layers without experts, with two LoRA adapters for each matrix.
pub fn granite_switch() -> Model {
    let (width, hidden, rank, slots) = (4096, 12800, 64, 3);
    let mut entries = Tensors::new();
    entries.add("token_embd", Q6_K, &[width, 100_355]);
    for layer in 0..40 {
        let mut add = |name: &str, ty, shape: &[u64]| {
            entries.add(&format!("blk.{layer}.{name}"), ty, shape);
        };
        add("attn_norm", F32, &[width]);
        add("attn_qkv", more_bits(layer, 40), &[width, 6144]);
        add("attn_output", Q4_K, &[width, width]);
        add("ffn_norm", F32, &[width]);
        add("ffn_gate", Q4_K, &[width, hidden]);
        add("ffn_down", more_bits(layer, 40), &[hidden, width]);
        add("ffn_up", Q4_K, &[width, hidden]);
        for (matrix, input, output) in [
            ("attn_q", width, width),
            ("attn_k", width, 1024),
            ("attn_v", width, 1024),
            ("attn_output", width, width),
            ("ffn_gate", width, hidden),
            ("ffn_up", width, hidden),
            ("ffn_down", hidden, width),
        ] {
            add(&format!("{matrix}.lora_a"), F16, &[input, rank, slots]);
            add(&format!("{matrix}.lora_b"), F16, &[rank, output, slots]);
        }
    }
    entries.add("output_norm", F32, &[width]);
    for entry in &mut entries.entries {
        // These are the only tensors without the suffix.
        if let Some(name) = entry
            .name
            .strip_suffix(".weight")
            .filter(|n| n.contains(".lora_"))
        {
            entry.name = name.to_owned();
        }
    }
    entries.model("Granite Switch 4.1 8B Q4_K_M", "graniteswitch", &[])
}

/// The encoder for images of a model with vision, which is in a separate file.
pub fn image_encoder() -> Model {
    let (width, layers) = (1152, 27);
    let mut tensors = Tensors::new();
    tensors.add("v.patch_embd", F16, &[14, 14, 3, width]);
    tensors.add("v.position_embd", F32, &[width, 4096]);
    for layer in 0..layers {
        let mut add = |name: &str, ty, shape: &[u64]| {
            tensors.add(&format!("v.blk.{layer}.{name}"), ty, shape);
        };
        add("ln1", F32, &[width]);
        for matrix in ["attn_q", "attn_k", "attn_v", "attn_out"] {
            add(matrix, F16, &[width, width]);
        }
        add("ln2", F32, &[width]);
        add("ffn_up", F16, &[width, 4304]);
        add("ffn_down", F16, &[4304, width]);
    }
    tensors.add("mm.input_projection", F16, &[2560, width]);
    tensors.model("mmproj-gemma-3-4b-it-f16", "clip", &[])
}

/// 36 layers with 128 experts each. Too large for the RAM of most machines.
pub fn gpt_oss() -> Model {
    let width = 2880;
    let mut tensors = Tensors::new();
    tensors.add("token_embd", Q8_0, &[width, 201_088]);
    for layer in 0..36 {
        let mut add = |name: &str, ty, shape: &[u64]| {
            tensors.add(&format!("blk.{layer}.{name}"), ty, shape);
        };
        add("attn_norm", F32, &[width]);
        add("attn_q", Q8_0, &[width, 4096]);
        add("attn_k", Q8_0, &[width, 512]);
        add("attn_v", Q8_0, &[width, 512]);
        add("attn_output", Q8_0, &[4096, width]);
        add("ffn_norm", F32, &[width]);
        add("ffn_gate_inp", F32, &[width, 128]);
        for name in ["ffn_gate_exps", "ffn_down_exps", "ffn_up_exps"] {
            add(name, MXFP4, &[width, width, 128]);
        }
    }
    tensors.add("output_norm", F32, &[width]);
    tensors.add("output", Q8_0, &[width, 201_088]);
    tensors.model("gpt-oss-120b MXFP4", "gpt-oss", &[4])
}

/// 61 layers. The first three are dense. The others have 256 experts, and a shared one that every
/// token uses.
pub fn deepseek() -> Model {
    let (width, layers) = (7168, 61);
    let mut tensors = Tensors::new();
    tensors.add("token_embd", Q4_K, &[width, 129_280]);
    for layer in 0..layers {
        let mut add = |name: &str, ty, shape: &[u64]| {
            tensors.add(&format!("blk.{layer}.{name}"), ty, shape);
        };
        add("attn_norm", F32, &[width]);
        add("attn_q_a", Q4_K, &[width, 1536]);
        add("attn_q_a_norm", F32, &[1536]);
        add("attn_q_b", Q4_K, &[1536, 24576]);
        add("attn_kv_a_mqa", Q4_K, &[width, 512 + 256]);
        add("attn_kv_a_norm", F32, &[512]);
        add("attn_k_b", Q4_K, &[512, 16384]);
        add("attn_v_b", Q6_K, &[512, 16384]);
        add("attn_output", Q4_K, &[16384, width]);
        add("ffn_norm", F32, &[width]);
        let down = more_bits(layer, layers);
        if layer < 3 {
            add("ffn_gate", Q4_K, &[width, 18432]);
            add("ffn_down", down, &[18432, width]);
            add("ffn_up", Q4_K, &[width, 18432]);
        } else {
            add("ffn_gate_inp", F32, &[width, 256]);
            add("ffn_gate_shexp", Q4_K, &[width, 2048]);
            add("ffn_down_shexp", Q6_K, &[2048, width]);
            add("ffn_up_shexp", Q4_K, &[width, 2048]);
            add("ffn_gate_exps", Q4_K, &[width, 2048, 256]);
            add("ffn_down_exps", down, &[2048, width, 256]);
            add("ffn_up_exps", Q4_K, &[width, 2048, 256]);
        }
    }
    tensors.add("output_norm", F32, &[width]);
    tensors.add("output", Q6_K, &[width, 129_280]);
    tensors.model("DeepSeek-V3-0324 Q4_K_M", "deepseek2", &[8])
}
