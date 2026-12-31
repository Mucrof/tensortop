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

const WIDTH: u64 = 128;
const EXPERT_WIDTH: u64 = 64;
const HEADS: u32 = 4;
const EXPERTS: u32 = 16;
const TOKENS: u32 = 128;
/// The first `KINDS` dimensions of the embedding encode the token modulo `KINDS`.
const KINDS: u32 = 16;
const ALIGNMENT: u32 = 4096;

/// A model file written by [`routed`] or [`routed_with_biases`].
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Routed {
    pub file: PathBuf,
    /// Limited by `WIDTH`, because the experts of every layer write to dimensions of their own.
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
    write(dir.join(format!("routed-{layers}.gguf")), layers, false)
}

/// Like [`routed`], but with the architecture of gpt-oss, whose experts also have biases. llama.cpp
/// adds them in a separate operation, which can run on another device than the multiplication.
pub fn routed_with_biases(dir: &Path, layers: u32) -> io::Result<Routed> {
    write(dir.join(format!("biases-{layers}.gguf")), layers, true)
}

fn write(file: PathBuf, layers: u32, has_biases: bool) -> io::Result<Routed> {
    let tensors = tensors(layers, has_biases);
    fs::write(&file, bytes(layers, has_biases, &tensors)?)?;
    Ok(Routed {
        file,
        layers,
        tensors: u32::try_from(tensors.len()).map_err(io::Error::other)?,
    })
}

impl Routed {
    /// Experts that this token uses in this layer, in ascending order.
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
fn matrix(columns: u64, rows: u64, number: impl Fn(u64, u64) -> f32) -> Vec<f32> {
    let row = |row| (0..columns).map(move |column| (row, column));
    (0..rows)
        .flat_map(row)
        .map(|(row, column)| number(row, column))
        .collect()
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|number| number.to_le_bytes())
        .collect()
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

fn one_if(is_it: bool) -> f32 {
    if is_it { 1.0 } else { 0.0 }
}

/// Name, shape, type and data of a tensor.
type Tensor = (String, Vec<u64>, Type, Vec<u8>);

// ENGINE(llama.cpp b13710): src/models/qwen3moe.cpp, src/models/openai-moe.cpp load_arch_tensors
fn tensors(layers: u32, has_biases: bool) -> Vec<Tensor> {
    let is = |expert: u64, wanted: u32| expert == u64::from(wanted);
    let token = |number: u64| u32::try_from(number).unwrap_or(u32::MAX);
    let ones = |count: u64| f32_bytes(&matrix(count, 1, |_, _| 1.0));
    let zeros = |columns: u64, rows: u64| f32_bytes(&matrix(columns, rows, |_, _| 0.0));
    let head_width = WIDTH / u64::from(HEADS);
    let end = output_dimension(layers);

    let embedding = |t: u64, at: u64| 8.0 * one_if(at == t % u64::from(KINDS));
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
            f32_bytes(&matrix(WIDTH, TOKENS.into(), embedding)),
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
    for layer in 0..layers {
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
                let to = output_dimension(layer) + u64::from(expert);
                matrix(EXPERT_WIDTH, WIDTH, move |row, at| {
                    one_if(at == 0 && row == to)
                })
            })
            .collect();
        let square = |name| (name, vec![WIDTH, WIDTH], Type::F32, zeros(WIDTH, WIDTH));
        let norm = |name, width| (name, vec![width], Type::F32, ones(width));
        let mut layer_tensors = vec![
            norm("attn_norm.weight", WIDTH),
            square("attn_q.weight"),
            square("attn_k.weight"),
            square("attn_v.weight"),
            square("attn_output.weight"),
        ];
        layer_tensors.extend(if has_biases {
            vec![norm("post_attention_norm.weight", WIDTH)]
        } else {
            vec![
                norm("attn_q_norm.weight", head_width),
                norm("attn_k_norm.weight", head_width),
                norm("ffn_norm.weight", WIDTH),
            ]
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
        if has_biases {
            // They are zero, so they don't change the result.
            let vector = |name, width| (name, vec![width], Type::F32, zeros(width, 1));
            let stacked = |name, width| {
                let shape = vec![width, experts];
                (name, shape, Type::F32, zeros(width, experts))
            };
            layer_tensors.extend([
                vector("attn_output.bias", WIDTH),
                vector("attn_sinks.weight", u64::from(HEADS)),
                vector("ffn_gate_inp.bias", experts),
                stacked("ffn_gate_exps.bias", EXPERT_WIDTH),
                stacked("ffn_down_exps.bias", WIDTH),
                stacked("ffn_up_exps.bias", EXPERT_WIDTH),
            ]);
        }
        let named = |(name, shape, ty, data)| (format!("blk.{layer}.{name}"), shape, ty, data);
        tensors.extend(layer_tensors.into_iter().map(named));
    }
    tensors
}

fn bytes(layers: u32, has_biases: bool, tensors: &[Tensor]) -> io::Result<Vec<u8>> {
    let architecture = if has_biases { "gpt-oss" } else { "qwen3moe" };
    let tokens: Vec<Value> = (0..TOKENS)
        .map(|t| Value::string(&format!("tok_{t}")))
        .collect();
    let number = |number: u64| Value::u32(u32::try_from(number).unwrap_or(0));
    let of_architecture = |(name, value)| (format!("{architecture}.{name}"), value);
    let general = |(name, value): (&str, Value)| (name.to_owned(), value);
    let mut keys = Vec::from(
        [
            ("general.architecture", Value::string(architecture)),
            ("general.alignment", Value::u32(ALIGNMENT)),
        ]
        .map(general),
    );
    keys.extend(
        [
            ("context_length", Value::u32(4096)),
            ("embedding_length", number(WIDTH)),
            ("block_count", Value::u32(layers)),
            ("attention.head_count", Value::u32(HEADS)),
            ("attention.layer_norm_rms_epsilon", Value::f32(1e-5)),
            ("expert_count", Value::u32(EXPERTS)),
            ("expert_used_count", Value::u32(2)),
            ("expert_feed_forward_length", number(EXPERT_WIDTH)),
        ]
        .map(of_architecture),
    );
    if has_biases {
        keys.push(of_architecture((
            "attention.sliding_window",
            Value::u32(4096),
        )));
    }
    keys.extend(
        [
            // The vocabulary can't tokenize text, so requests have to contain token IDs.
            ("tokenizer.ggml.model", Value::string("llama")),
            ("tokenizer.ggml.tokens", Value::array(&tokens)),
            // The model never generates these tokens. By default, 0 to 2 would be the special ones.
            ("tokenizer.ggml.unknown_token_id", Value::u32(TOKENS - 3)),
            ("tokenizer.ggml.bos_token_id", Value::u32(TOKENS - 2)),
            ("tokenizer.ggml.eos_token_id", Value::u32(TOKENS - 1)),
        ]
        .map(general),
    );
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
