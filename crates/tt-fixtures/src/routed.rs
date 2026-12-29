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

/// A model file written by [`routed`].
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Routed {
    pub file: PathBuf,
    /// Limited by `WIDTH`, because the experts of every layer write to dimensions of their own.
    pub layers: u32,
}

/// Writes a model with this number of layers to `dir`.
///
/// Use six layers to test a probe that reads the expert numbers during a pass. With two layers, a
/// probe that fires too late still finds the numbers in the compute buffer. With six, they have
/// been overwritten by then.
pub fn routed(dir: &Path, layers: u32) -> io::Result<Routed> {
    let file = dir.join(format!("routed-{layers}.gguf"));
    fs::write(&file, bytes(layers)?)?;
    Ok(Routed { file, layers })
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

fn bytes(layers: u32) -> io::Result<Vec<u8>> {
    let is = |expert: u64, wanted: u32| expert == u64::from(wanted);
    let token = |number: u64| u32::try_from(number).unwrap_or(u32::MAX);
    let ones = |count: u64| f32_bytes(&matrix(count, 1, |_, _| 1.0));
    let zeros = f32_bytes(&matrix(WIDTH, WIDTH, |_, _| 0.0));
    let head_width = WIDTH / u64::from(HEADS);
    let end = output_dimension(layers);

    let embedding = |t: u64, at: u64| 8.0 * one_if(at == t % u64::from(KINDS));
    let output = |t: u64, at: u64| {
        let is_layer_output = (u64::from(KINDS)..end).contains(&at);
        let strength = if t < u64::from(EXPERTS) { 10.0 } else { 4.0 };
        strength * one_if(is_layer_output && t == at - u64::from(KINDS))
    };
    let mut tensors: Vec<(String, Vec<u64>, Type, Vec<u8>)> = vec![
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
        let square = vec![WIDTH, WIDTH];
        let layer_tensors = [
            ("attn_norm", vec![WIDTH], Type::F32, ones(WIDTH)),
            ("attn_q", square.clone(), Type::F32, zeros.clone()),
            ("attn_k", square.clone(), Type::F32, zeros.clone()),
            ("attn_v", square.clone(), Type::F32, zeros.clone()),
            ("attn_output", square, Type::F32, zeros.clone()),
            ("attn_q_norm", vec![head_width], Type::F32, ones(head_width)),
            ("attn_k_norm", vec![head_width], Type::F32, ones(head_width)),
            ("ffn_norm", vec![WIDTH], Type::F32, ones(WIDTH)),
            (
                "ffn_gate_inp",
                vec![WIDTH, EXPERTS.into()],
                Type::F32,
                f32_bytes(&router),
            ),
            (
                "ffn_gate_exps",
                vec![WIDTH, EXPERT_WIDTH, EXPERTS.into()],
                Type::Q4_0,
                q4_0_bytes(&up),
            ),
            (
                "ffn_down_exps",
                vec![EXPERT_WIDTH, WIDTH, EXPERTS.into()],
                Type::Q4_0,
                q4_0_bytes(&down),
            ),
            (
                "ffn_up_exps",
                vec![WIDTH, EXPERT_WIDTH, EXPERTS.into()],
                Type::Q4_0,
                q4_0_bytes(&up),
            ),
        ];
        let named =
            |(name, shape, ty, data)| (format!("blk.{layer}.{name}.weight"), shape, ty, data);
        tensors.extend(layer_tensors.into_iter().map(named));
    }

    let tokens: Vec<Value> = (0..TOKENS)
        .map(|t| Value::string(&format!("tok_{t}")))
        .collect();
    let keys = [
        ("general.architecture", Value::string("qwen3moe")),
        ("general.alignment", Value::u32(ALIGNMENT)),
        ("qwen3moe.context_length", Value::u32(4096)),
        (
            "qwen3moe.embedding_length",
            Value::u32(u32::try_from(WIDTH).unwrap_or(0)),
        ),
        ("qwen3moe.block_count", Value::u32(layers)),
        ("qwen3moe.attention.head_count", Value::u32(HEADS)),
        (
            "qwen3moe.attention.layer_norm_rms_epsilon",
            Value::f32(1e-5),
        ),
        ("qwen3moe.expert_count", Value::u32(EXPERTS)),
        ("qwen3moe.expert_used_count", Value::u32(2)),
        (
            "qwen3moe.expert_feed_forward_length",
            Value::u32(u32::try_from(EXPERT_WIDTH).unwrap_or(0)),
        ),
        // The vocabulary can't tokenize text, so requests have to contain token IDs.
        ("tokenizer.ggml.model", Value::string("llama")),
        ("tokenizer.ggml.tokens", Value::array(&tokens)),
        // The model never generates these tokens. By default, 0 to 2 would be the special ones.
        ("tokenizer.ggml.unknown_token_id", Value::u32(TOKENS - 3)),
        ("tokenizer.ggml.bos_token_id", Value::u32(TOKENS - 2)),
        ("tokenizer.ggml.eos_token_id", Value::u32(TOKENS - 1)),
    ];
    let count = |count: usize| u64::try_from(count).map_err(io::Error::other);
    let mut file = gguf::header(gguf::VERSION, count(tensors.len())?, count(keys.len())?);
    file.extend(keys.iter().flat_map(|(name, value)| gguf::key(name, value)));
    let mut data = Vec::new();
    for (name, shape, ty, contents) in tensors {
        file.extend(gguf::tensor_info(
            &name,
            &shape,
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
