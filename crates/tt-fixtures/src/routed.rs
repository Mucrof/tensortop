//! A small MoE model with hand-made weights, so the experts that each token uses are known in
//! advance.
//!
//! The embedding of token `t` is 8 in dimension `t % 16` and 0 in all others. The attention
//! matrices are zero, so attention adds nothing. In every layer, the router maps each of the first
//! 16 dimensions to two experts and slightly prefers one of them. The experts write only to
//! dimensions after the first 16, so a layer has no influence on the routing in the layers after
//! it. The output matrix gives the most weight to what layer 0 has written: the next token is the
//! preferred expert of layer 0. So the model only generates tokens below 16.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::gguf::{self, Type, Value};

pub(crate) const WIDTH: u64 = 128;
const EXPERT_WIDTH: u64 = 64;
const HEADS: u32 = 4;
const EXPERTS: u32 = 16;
const TOKENS: u32 = 128;
/// The first `KINDS` dimensions of the embedding encode the token modulo `KINDS`.
pub(crate) const KINDS: u32 = 16;
/// Stands for a token that a DFlash draft model has to predict. The main model never generates it.
pub const MASK_TOKEN: u32 = TOKENS - 4;
const ALIGNMENT: u32 = 4096;
/// Number in the embedding of a token that stands for its kind.
pub(crate) const STRENGTH: f32 = 8.0;
/// In Qwen 3.5, every fourth layer has attention. The others have a recurrent network instead, which
/// begins with a convolution over this number of tokens.
const ATTENTION_INTERVAL: u32 = 4;
const CONVOLUTION_WIDTH: u32 = 4;

/// A model file written by [`routed`], [`routed_with_biases`] or [`routed_with_head`].
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Routed {
    pub file: PathBuf,
    /// Number of layers, not counting the prediction head. Limited by `WIDTH`, because the experts
    /// of every layer write to dimensions of their own.
    pub layers: u32,
    /// Number of tensors in the file.
    pub tensors: u32,
}

/// Writes a model with this number of layers to `dir`.
///
/// Use six layers to test a probe that reads the expert numbers during a pass. With two layers, a
/// probe that fires too late still finds the numbers in the compute buffer. With six, they have
/// been overwritten by then.
pub fn routed(dir: &Path, layers: u32) -> io::Result<Routed> {
    let file = dir.join(format!("routed-{layers}.gguf"));
    write(file, layers, Architecture::Qwen3Moe)
}

/// Like [`routed`], but with the architecture of gpt-oss, whose experts also have biases. llama.cpp
/// adds them in a separate operation, which can run on another device than the multiplication.
pub fn routed_with_biases(dir: &Path, layers: u32) -> io::Result<Routed> {
    let file = dir.join(format!("biases-{layers}.gguf"));
    write(file, layers, Architecture::GptOss)
}

/// Like [`routed`], but with the architecture of Qwen 3.5 MoE and a prediction head, which llama.cpp
/// uses to draft tokens if it is started with `--spec-type draft-mtp`. The head is one more layer
/// with its own experts and its own embedding table. It always predicts the same token as the model,
/// so the engine accepts every draft.
pub fn routed_with_head(dir: &Path, layers: u32) -> io::Result<Routed> {
    let file = dir.join(format!("head-{layers}.gguf"));
    write(file, layers, Architecture::Qwen35Moe)
}

/// Writes an EAGLE3 draft model for a model of [`routed`] with at least five layers. llama.cpp uses it
/// if it is started with `--spec-type draft-eagle3`. The file contains neither an embedding table nor
/// an output matrix, because llama.cpp then uses those of the main model.
///
/// After every pass of the main model, the encoder of the draft model multiplies the inputs of
/// layers 1, 3 and 5 of the main model by `fc.weight`. Here, this selects the input of layer 1, in
/// which layer 0 has already written the next token. The decoder replaces a token in this state with
/// the one that follows it, so it always predicts the same tokens as the main model.
// ENGINE(llama.cpp b13710): src/models/eagle3.cpp, common/speculative.cpp
// common_speculative_impl_draft_eagle3
pub fn eagle3_draft(dir: &Path) -> io::Result<PathBuf> {
    let first_input = matrix(3 * WIDTH, WIDTH, |row, at| one_if(at == row));
    let draft = DraftModel {
        architecture: "eagle3",
        key: ("target_hidden_size", number(WIDTH)),
        encoder: f32_bytes(&first_input),
        norm: "blk.0.attn_norm_2.weight",
        // The input of the attention also contains the embedding of the token.
        attention_columns: 2 * WIDTH,
        token_dimension: output_dimension(0),
    };
    draft.write(dir)
}

/// Writes a DFlash draft model for a model of [`routed`] with at least five layers. llama.cpp uses it
/// if it is started with `--spec-type draft-dflash`. Like an EAGLE3 model, it uses the embedding
/// table and the output matrix of the main model.
///
/// It predicts a whole draft in one pass, which contains the last token and a [`MASK_TOKEN`] for each
/// token to predict. After every pass of the main model, the encoder adds the state of that model to
/// the KV cache. Here, attention has no effect, and the decoder predicts for each token the one that
/// follows it. So it always drafts the token after [`MASK_TOKEN`], and the main model rejects most of
/// the drafts.
// ENGINE(llama.cpp b13710): src/models/dflash.cpp, common/speculative.cpp
// common_speculative_impl_draft_dflash
pub fn dflash_draft(dir: &Path) -> io::Result<PathBuf> {
    let draft = DraftModel {
        architecture: "dflash",
        key: ("block_size", Value::u32(8)),
        encoder: zeros(3 * WIDTH, WIDTH),
        norm: "enc.output_norm.weight",
        attention_columns: WIDTH,
        token_dimension: 0,
    };
    draft.write(dir)
}

/// The differences between draft models with an encoder. All of them have a single layer.
struct DraftModel {
    architecture: &'static str,
    /// A key that only this architecture has.
    key: (&'static str, Value),
    /// Contents of `fc.weight`.
    encoder: Vec<u8>,
    /// Name of a norm that only this architecture has.
    norm: &'static str,
    attention_columns: u64,
    /// The first of the `KINDS` dimensions that encode the token in the input of the layer.
    token_dimension: u64,
}

impl DraftModel {
    fn write(self, dir: &Path) -> io::Result<PathBuf> {
        let keys = [
            ("context_length", Value::u32(4096)),
            ("embedding_length", number(WIDTH)),
            ("block_count", Value::u32(1)),
            ("feed_forward_length", number(WIDTH)),
            ("attention.head_count", Value::u32(HEADS)),
            ("attention.layer_norm_rms_epsilon", Value::f32(1e-5)),
            ("target_layers", Value::array(&[1, 3, 5].map(Value::u32))),
            self.key,
        ];
        let empty = |name, columns| (name, vec![columns, WIDTH], zeros(columns, WIDTH));
        let square = |name, values: &[f32]| (name, vec![WIDTH, WIDTH], f32_bytes(values));
        let norm = |name| (name, vec![WIDTH], ones(WIDTH));
        let select = matrix(WIDTH, WIDTH, |token, at| {
            one_if(token < u64::from(KINDS) && at == self.token_dimension + token)
        });
        // The output matrix finds the predicted token in the dimensions from this one on.
        let first = output_dimension(0);
        let replace = matrix(WIDTH, WIDTH, |row, token| {
            let next = first_expert(u32::try_from(token).unwrap_or(0), 0);
            one_if(row == first + u64::from(next)) - one_if(row == first + token)
        });
        let tensors = [
            ("fc.weight", vec![3 * WIDTH, WIDTH], self.encoder),
            norm("output_norm.weight"),
            norm(self.norm),
            norm("blk.0.attn_norm.weight"),
            empty("blk.0.attn_q.weight", self.attention_columns),
            empty("blk.0.attn_k.weight", self.attention_columns),
            empty("blk.0.attn_v.weight", self.attention_columns),
            empty("blk.0.attn_output.weight", WIDTH),
            norm("blk.0.ffn_norm.weight"),
            square("blk.0.ffn_gate.weight", &select),
            square("blk.0.ffn_down.weight", &replace),
            square("blk.0.ffn_up.weight", &select),
        ];
        let tensors = tensors.map(|(name, shape, data)| (name.to_owned(), shape, Type::F32, data));
        let file = dir.join(format!("{}.gguf", self.architecture));
        let bytes = file_bytes(self.architecture, &keys, &vocabulary(), &tensors)?;
        fs::write(&file, bytes)?;
        Ok(file)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Architecture {
    Qwen3Moe,
    GptOss,
    Qwen35Moe,
}

fn write(file: PathBuf, layers: u32, architecture: Architecture) -> io::Result<Routed> {
    let tensors = tensors(layers, architecture);
    fs::write(&file, bytes(layers, architecture, &tensors)?)?;
    Ok(Routed {
        file,
        layers,
        tensors: u32::try_from(tensors.len()).map_err(io::Error::other)?,
    })
}

impl Routed {
    /// Experts that this token uses in this layer, in ascending order. The prediction head has the
    /// number after the last layer.
    pub fn experts(&self, token: u32, layer: u32) -> [u32; 2] {
        let mut both = [first_expert(token, layer), second_expert(token, layer)];
        both.sort_unstable();
        both
    }

    /// The token that the model predicts after this one.
    pub fn next(&self, token: u32) -> u32 {
        first_expert(token, 0)
    }
}

fn first_expert(token: u32, layer: u32) -> u32 {
    let kind = token % KINDS;
    match layer {
        0 => (5 * kind + 3) % EXPERTS,
        _ => ((2 * layer + 1) * kind + layer) % EXPERTS,
    }
}

fn second_expert(token: u32, layer: u32) -> u32 {
    (first_expert(token, layer) + 7) % EXPERTS
}

/// Builds a matrix in row-major order from a function of row and column.
pub(crate) fn matrix(columns: u64, rows: u64, number: impl Fn(u64, u64) -> f32) -> Vec<f32> {
    let row = |row| (0..columns).map(move |column| (row, column));
    (0..rows)
        .flat_map(row)
        .map(|(row, column)| number(row, column))
        .collect()
}

pub(crate) fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|number| number.to_le_bytes())
        .collect()
}

fn zeros(columns: u64, rows: u64) -> Vec<u8> {
    f32_bytes(&matrix(columns, rows, |_, _| 0.0))
}

fn ones(count: u64) -> Vec<u8> {
    f32_bytes(&matrix(count, 1, |_, _| 1.0))
}

/// Encodes numbers that are 0 or 1 as Q4_0, which can represent them exactly. A block of 32 numbers
/// has a 16-bit float as its scale, and a 4-bit value `q` stands for `(q - 8) * scale`. With a
/// scale of -1/8, 0 stands for 1.0 and 8 for 0.0.
/// ENGINE(llama.cpp b13710): ggml/src/ggml-common.h block_q4_0
fn q4_0_bytes(values: &[f32]) -> Vec<u8> {
    const MINUS_ONE_EIGHTH: [u8; 2] = [0x00, 0xb0];
    let step = |number: f32| if number > 0.5 { 0 } else { 8 };
    let block = |block: &[f32; 32]| {
        let (low, high) = block.split_at(16);
        let steps = low
            .iter()
            .zip(high)
            .map(|(low, high)| step(*low) | step(*high) << 4);
        MINUS_ONE_EIGHTH
            .into_iter()
            .chain(steps)
            .collect::<Vec<u8>>()
    };
    values.as_chunks().0.iter().flat_map(block).collect()
}

/// First of the 16 dimensions that the experts of this layer write to, one per expert.
fn output_dimension(layer: u32) -> u64 {
    u64::from(KINDS + EXPERTS * layer)
}

pub(crate) fn one_if(is_it: bool) -> f32 {
    if is_it { 1.0 } else { 0.0 }
}

/// Name, shape, type and data of a tensor.
pub(crate) type Tensor = (String, Vec<u64>, Type, Vec<u8>);

// ENGINE(llama.cpp b13710): src/models/qwen3moe.cpp, src/models/openai-moe.cpp,
// src/models/qwen35moe.cpp load_arch_tensors
fn tensors(layers: u32, architecture: Architecture) -> Vec<Tensor> {
    let is = |expert: u64, wanted: u32| expert == u64::from(wanted);
    let token = |number: u64| u32::try_from(number).unwrap_or(u32::MAX);
    let head_width = WIDTH / u64::from(HEADS);
    let end = output_dimension(layers);

    let embeddings = matrix(WIDTH, TOKENS.into(), |t, at| {
        STRENGTH * one_if(at == t % u64::from(KINDS))
    });
    let embeddings = f32_bytes(&embeddings);
    let output = |t: u64, at: u64| {
        let is_layer_output = (u64::from(KINDS)..end).contains(&at);
        let strength = if t < u64::from(EXPERTS) { 10.0 } else { 4.0 };
        strength * one_if(is_layer_output && t == at - u64::from(KINDS))
    };
    let mut tensors: Vec<Tensor> = vec![
        (
            "token_embd.weight".to_owned(),
            vec![WIDTH, TOKENS.into()],
            Type::F32,
            embeddings.clone(),
        ),
        (
            "output_norm.weight".to_owned(),
            vec![WIDTH],
            Type::F32,
            ones(WIDTH),
        ),
        (
            "output.weight".to_owned(),
            vec![WIDTH, TOKENS.into()],
            Type::F32,
            f32_bytes(&matrix(WIDTH, TOKENS.into(), output)),
        ),
    ];
    let head = (architecture == Architecture::Qwen35Moe).then_some(layers);
    for layer in (0..layers).chain(head) {
        let is_head = head == Some(layer);
        let router = matrix(WIDTH, EXPERTS.into(), |expert, at| {
            let known = at < u64::from(KINDS);
            2.0 * one_if(known && is(expert, first_expert(token(at), layer)))
                + 1.9 * one_if(known && is(expert, second_expert(token(at), layer)))
        });
        let one_up = |row: u64, at: u64| one_if(row == 0 && at < u64::from(KINDS));
        let up: Vec<f32> = (0..EXPERTS)
            .flat_map(|_| matrix(WIDTH, EXPERT_WIDTH, one_up))
            .collect();
        let down: Vec<f32> = (0..EXPERTS)
            .flat_map(|expert| {
                // The experts of the head write what layer 0 writes for the same token.
                let to = if is_head {
                    let kind = (0..KINDS).find(|kind| first_expert(*kind, layer) == expert);
                    output_dimension(0) + u64::from(first_expert(kind.unwrap_or(0), 0))
                } else {
                    output_dimension(layer) + u64::from(expert)
                };
                matrix(EXPERT_WIDTH, WIDTH, move |row, at| {
                    one_if(at == 0 && row == to)
                })
            })
            .collect();
        // Everything outside of the experts is zero, so it adds nothing.
        let empty = |name, columns, rows| {
            let shape = vec![columns, rows];
            (name, shape, Type::F32, zeros(columns, rows))
        };
        let vector = |name, width| (name, vec![width], Type::F32, zeros(width, 1));
        let square = |name| empty(name, WIDTH, WIDTH);
        let norm = |name, width| (name, vec![width], Type::F32, ones(width));
        let mut layer_tensors = vec![norm("attn_norm.weight", WIDTH)];
        let is_recurrent = architecture == Architecture::Qwen35Moe
            && !is_head
            && (layer + 1) % ATTENTION_INTERVAL != 0;
        layer_tensors.extend(if is_recurrent {
            let heads = u64::from(HEADS);
            vec![
                empty("attn_qkv.weight", WIDTH, 3 * WIDTH),
                empty("attn_gate.weight", WIDTH, WIDTH),
                empty("ssm_conv1d.weight", CONVOLUTION_WIDTH.into(), 3 * WIDTH),
                vector("ssm_dt.bias", heads),
                vector("ssm_a", heads),
                empty("ssm_beta.weight", WIDTH, heads),
                empty("ssm_alpha.weight", WIDTH, heads),
                norm("ssm_norm.weight", head_width),
                square("ssm_out.weight"),
            ]
        } else {
            let query_rows = match architecture {
                Architecture::Qwen3Moe | Architecture::GptOss => WIDTH,
                // The second half is a gate for the result of the attention.
                Architecture::Qwen35Moe => 2 * WIDTH,
            };
            vec![
                empty("attn_q.weight", WIDTH, query_rows),
                square("attn_k.weight"),
                square("attn_v.weight"),
                square("attn_output.weight"),
            ]
        });
        if architecture != Architecture::GptOss && !is_recurrent {
            layer_tensors.extend([
                norm("attn_q_norm.weight", head_width),
                norm("attn_k_norm.weight", head_width),
            ]);
        }
        layer_tensors.push(match architecture {
            Architecture::Qwen3Moe => norm("ffn_norm.weight", WIDTH),
            Architecture::GptOss | Architecture::Qwen35Moe => {
                norm("post_attention_norm.weight", WIDTH)
            }
        });
        let experts = u64::from(EXPERTS);
        layer_tensors.extend([
            (
                "ffn_gate_inp.weight",
                vec![WIDTH, experts],
                Type::F32,
                f32_bytes(&router),
            ),
            (
                "ffn_gate_exps.weight",
                vec![WIDTH, EXPERT_WIDTH, experts],
                Type::Q4_0,
                q4_0_bytes(&up),
            ),
            (
                "ffn_down_exps.weight",
                vec![EXPERT_WIDTH, WIDTH, experts],
                Type::Q4_0,
                q4_0_bytes(&down),
            ),
            (
                "ffn_up_exps.weight",
                vec![WIDTH, EXPERT_WIDTH, experts],
                Type::Q4_0,
                q4_0_bytes(&up),
            ),
        ]);
        layer_tensors.extend(match architecture {
            Architecture::Qwen3Moe => vec![],
            Architecture::GptOss => vec![
                // ik_llama.cpp doesn't load the model without these three.
                vector("attn_q.bias", WIDTH),
                vector("attn_k.bias", WIDTH),
                vector("attn_v.bias", WIDTH),
                vector("attn_output.bias", WIDTH),
                vector("attn_sinks.weight", u64::from(HEADS)),
                vector("ffn_gate_inp.bias", experts),
                empty("ffn_gate_exps.bias", EXPERT_WIDTH, experts),
                empty("ffn_down_exps.bias", WIDTH, experts),
                empty("ffn_up_exps.bias", EXPERT_WIDTH, experts),
            ],
            Architecture::Qwen35Moe => vec![
                vector("ffn_gate_inp_shexp.weight", WIDTH),
                empty("ffn_gate_shexp.weight", WIDTH, EXPERT_WIDTH),
                empty("ffn_down_shexp.weight", EXPERT_WIDTH, WIDTH),
                empty("ffn_up_shexp.weight", WIDTH, EXPERT_WIDTH),
            ],
        });
        if is_head {
            // The input is the embedding of the token, followed by the last state of the model,
            // which the head ignores.
            let only_token = matrix(2 * WIDTH, WIDTH, |row, at| one_if(at == row));
            layer_tensors.extend([
                (
                    "nextn.embed_tokens.weight",
                    vec![WIDTH, TOKENS.into()],
                    Type::F32,
                    embeddings.clone(),
                ),
                (
                    "nextn.eh_proj.weight",
                    vec![2 * WIDTH, WIDTH],
                    Type::F32,
                    f32_bytes(&only_token),
                ),
                norm("nextn.enorm.weight", WIDTH),
                norm("nextn.hnorm.weight", WIDTH),
                norm("nextn.shared_head_norm.weight", WIDTH),
            ]);
        }
        let named = |(name, shape, ty, data)| (format!("blk.{layer}.{name}"), shape, ty, data);
        tensors.extend(layer_tensors.into_iter().map(named));
    }
    tensors
}

fn bytes(layers: u32, architecture: Architecture, tensors: &[Tensor]) -> io::Result<Vec<u8>> {
    let (name, head_layers) = match architecture {
        Architecture::Qwen3Moe => ("qwen3moe", 0),
        Architecture::GptOss => ("gpt-oss", 0),
        Architecture::Qwen35Moe => ("qwen35moe", 1),
    };
    let mut keys = vec![
        ("context_length", Value::u32(4096)),
        ("embedding_length", number(WIDTH)),
        ("block_count", Value::u32(layers + head_layers)),
        // Not used, because all layers have experts, but older versions of ik_llama.cpp need it.
        ("feed_forward_length", number(WIDTH)),
        ("attention.head_count", Value::u32(HEADS)),
        ("attention.layer_norm_rms_epsilon", Value::f32(1e-5)),
        ("expert_count", Value::u32(EXPERTS)),
        ("expert_used_count", Value::u32(2)),
        ("expert_feed_forward_length", number(EXPERT_WIDTH)),
    ];
    keys.extend(match architecture {
        Architecture::Qwen3Moe => vec![],
        Architecture::GptOss => vec![("attention.sliding_window", Value::u32(4096))],
        Architecture::Qwen35Moe => vec![
            ("nextn_predict_layers", Value::u32(head_layers)),
            ("expert_shared_feed_forward_length", number(EXPERT_WIDTH)),
            (
                "rope.dimension_sections",
                Value::array(&[6, 5, 5, 0].map(Value::u32)),
            ),
            ("full_attention_interval", Value::u32(ATTENTION_INTERVAL)),
            ("ssm.conv_kernel", Value::u32(CONVOLUTION_WIDTH)),
            ("ssm.inner_size", number(WIDTH)),
            ("ssm.state_size", number(WIDTH / u64::from(HEADS))),
            ("ssm.time_step_rank", Value::u32(HEADS)),
            ("ssm.group_count", Value::u32(HEADS)),
        ],
    });
    file_bytes(name, &keys, &vocabulary(), tensors)
}

pub(crate) fn number(number: u64) -> Value {
    Value::u32(u32::try_from(number).unwrap_or(0))
}

/// Text of a token.
pub(crate) fn token_text(token: u32) -> String {
    format!("tok_{token}")
}

/// Returns the keys that describe the vocabulary.
fn vocabulary() -> Vec<(&'static str, Value)> {
    let tokens = (0..TOKENS).map(|token| Value::string(&token_text(token)));
    // The engine only finds tokens of this type in a text if their parts aren't tokens as well.
    // ENGINE(llama.cpp b13710): include/llama.h LLAMA_TOKEN_TYPE_USER_DEFINED
    let user_defined = (0..TOKENS).map(|_| Value::i32(4));
    vec![
        ("tokenizer.ggml.model", Value::string("llama")),
        (
            "tokenizer.ggml.tokens",
            Value::array(&tokens.collect::<Vec<_>>()),
        ),
        (
            "tokenizer.ggml.token_type",
            Value::array(&user_defined.collect::<Vec<_>>()),
        ),
        // Otherwise the engine adds a token at the beginning of a text.
        ("tokenizer.ggml.add_bos_token", Value::bool(false)),
        // The model never generates these tokens. By default, 0 to 2 would be the special ones.
        ("tokenizer.ggml.unknown_token_id", Value::u32(TOKENS - 3)),
        ("tokenizer.ggml.bos_token_id", Value::u32(TOKENS - 2)),
        ("tokenizer.ggml.eos_token_id", Value::u32(TOKENS - 1)),
        ("tokenizer.ggml.mask_token_id", Value::u32(MASK_TOKEN)),
    ]
}

/// Returns a model file with these tensors. The names in `keys` don't include the architecture,
/// which is added as a prefix. Those in `other_keys` are complete.
pub(crate) fn file_bytes(
    architecture: &str,
    keys: &[(&str, Value)],
    other_keys: &[(&str, Value)],
    tensors: &[Tensor],
) -> io::Result<Vec<u8>> {
    let general = [
        ("general.architecture", Value::string(architecture)),
        ("general.alignment", Value::u32(ALIGNMENT)),
    ];
    let unchanged = |(name, value): &(&str, Value)| ((*name).to_owned(), value.clone());
    let with_prefix =
        |(name, value): &(&str, Value)| (format!("{architecture}.{name}"), value.clone());
    let keys: Vec<(String, Value)> = general
        .iter()
        .map(unchanged)
        .chain(keys.iter().map(with_prefix))
        .chain(other_keys.iter().map(unchanged))
        .collect();
    let count = |count: usize| u64::try_from(count).map_err(io::Error::other);
    let mut file = gguf::header(gguf::VERSION, count(tensors.len())?, count(keys.len())?);
    file.extend(keys.iter().flat_map(|(name, value)| gguf::key(name, value)));
    let mut data = Vec::new();
    for (name, shape, ty, contents) in tensors {
        file.extend(gguf::tensor_info(
            name,
            shape,
            ty.number(),
            count(data.len())?,
        ));
        data.extend(contents);
        gguf::pad(&mut data, ALIGNMENT);
    }
    gguf::pad(&mut file, ALIGNMENT);
    file.extend(data);
    Ok(file)
}
