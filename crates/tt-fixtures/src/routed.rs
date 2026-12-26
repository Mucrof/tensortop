//! A model whose router is written so that the experts of every token are known beforehand.
//!
//! The embedding of a token puts 8 on one of the first 16 numbers, by its remainder. Attention adds
//! nothing. The router of each layer sends every such number to two experts, one of them a little
//! more strongly. Each layer writes only behind these 16 numbers, so what one layer does changes
//! nothing for the router of the next. The output matrix reads what the first layer has written: the
//! next token is the stronger expert of the first layer.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::gguf::{self, Type, Value};

const WIDTH: u64 = 128;
const EXPERT_WIDTH: u64 = 64;
const HEADS: u32 = 4;
const EXPERTS: u32 = 16;
const TOKENS: u32 = 128;
/// So many numbers at the front of the embedding say which token it is.
const KINDS: u32 = 16;
const ALIGNMENT: u32 = 4096;

/// A model with known experts, on the disk.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Routed {
    pub file: PathBuf,
    /// At most six, because each writes to a place of its own.
    pub layers: u32,
}

/// Two layers are not enough for a test of a program that reads the numbers of the experts while
/// the engine computes: one that comes too late still finds them there. With six it does not.
pub fn routed(dir: &Path, layers: u32) -> io::Result<Routed> {
    let file = dir.join(format!("routed-{layers}.gguf"));
    fs::write(&file, bytes(layers)?)?;
    Ok(Routed { file, layers })
}

impl Routed {
    /// The experts that this token uses in this layer, in ascending order.
    pub fn experts(&self, token: u32, layer: u32) -> [u32; 2] {
        let mut both = [stronger(token, layer), weaker(token, layer)];
        both.sort_unstable();
        both
    }

    /// The token that the model writes after this one.
    pub fn next(&self, token: u32) -> u32 {
        stronger(token, 0)
    }
}

fn stronger(token: u32, layer: u32) -> u32 {
    let kind = token % KINDS;
    match layer {
        0 => (5 * kind + 3) % EXPERTS,
        _ => ((2 * layer + 1) * kind + layer) % EXPERTS,
    }
}

fn weaker(token: u32, layer: u32) -> u32 {
    (stronger(token, layer) + 7) % EXPERTS
}

/// A matrix, from the number that stands in each row and column.
fn matrix(columns: u64, rows: u64, number: impl Fn(u64, u64) -> f32) -> Vec<f32> {
    let row = |row| (0..columns).map(move |column| (row, column));
    (0..rows)
        .flat_map(row)
        .map(|(row, column)| number(row, column))
        .collect()
}

fn plain(numbers: &[f32]) -> Vec<u8> {
    numbers
        .iter()
        .flat_map(|number| number.to_le_bytes())
        .collect()
}

/// Four bits for a number that is 0 or 1, which this form holds exactly: a block of 32 numbers is
/// a factor, here -1/8 as a half, and 32 steps from -8 on, here 0 for a one and 8 for a zero.
/// ENGINE(llama.cpp b13710): ggml/src/ggml-common.h block_q4_0
fn four_bits(numbers: &[f32]) -> Vec<u8> {
    const MINUS_AN_EIGHTH: [u8; 2] = [0x00, 0xb0];
    let step = |number: f32| if number > 0.5 { 0 } else { 8 };
    let block = |block: &[f32; 32]| {
        let (low, high) = block.split_at(16);
        let steps = low
            .iter()
            .zip(high)
            .map(|(low, high)| step(*low) | step(*high) << 4);
        MINUS_AN_EIGHTH
            .into_iter()
            .chain(steps)
            .collect::<Vec<u8>>()
    };
    numbers.as_chunks().0.iter().flat_map(block).collect()
}

/// Where a layer writes the output of its first expert.
fn written_at(layer: u32) -> u64 {
    u64::from(KINDS + EXPERTS * layer)
}

fn one_if(is_it: bool) -> f32 {
    if is_it { 1.0 } else { 0.0 }
}

fn bytes(layers: u32) -> io::Result<Vec<u8>> {
    let is = |expert: u64, wanted: u32| expert == u64::from(wanted);
    let token = |number: u64| u32::try_from(number).unwrap_or(u32::MAX);
    let ones = |count: u64| plain(&matrix(count, 1, |_, _| 1.0));
    let nothing = plain(&matrix(WIDTH, WIDTH, |_, _| 0.0));
    let head_width = WIDTH / u64::from(HEADS);
    let end = written_at(layers);

    let embedding = |t: u64, at: u64| 8.0 * one_if(at == t % u64::from(KINDS));
    let output = |t: u64, at: u64| {
        let of_layers = (u64::from(KINDS)..end).contains(&at);
        let strength = if t < u64::from(EXPERTS) { 10.0 } else { 4.0 };
        strength * one_if(of_layers && t == at - u64::from(KINDS))
    };
    let mut tensors: Vec<(String, Vec<u64>, Type, Vec<u8>)> = vec![
        (
            "token_embd.weight".to_owned(),
            vec![WIDTH, TOKENS.into()],
            Type::F32,
            plain(&matrix(WIDTH, TOKENS.into(), embedding)),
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
            plain(&matrix(WIDTH, TOKENS.into(), output)),
        ),
    ];
    for layer in 0..layers {
        let router = matrix(WIDTH, EXPERTS.into(), |expert, at| {
            let known = at < u64::from(KINDS);
            2.0 * one_if(known && is(expert, stronger(token(at), layer)))
                + 1.9 * one_if(known && is(expert, weaker(token(at), layer)))
        });
        let one_up = |row: u64, at: u64| one_if(row == 0 && at < u64::from(KINDS));
        let up: Vec<f32> = (0..EXPERTS)
            .flat_map(|_| matrix(WIDTH, EXPERT_WIDTH, one_up))
            .collect();
        let down: Vec<f32> = (0..EXPERTS)
            .flat_map(|expert| {
                let to = written_at(layer) + u64::from(expert);
                matrix(EXPERT_WIDTH, WIDTH, move |row, at| {
                    one_if(at == 0 && row == to)
                })
            })
            .collect();
        let square = vec![WIDTH, WIDTH];
        let of_layer = [
            ("attn_norm", vec![WIDTH], Type::F32, ones(WIDTH)),
            ("attn_q", square.clone(), Type::F32, nothing.clone()),
            ("attn_k", square.clone(), Type::F32, nothing.clone()),
            ("attn_v", square.clone(), Type::F32, nothing.clone()),
            ("attn_output", square, Type::F32, nothing.clone()),
            ("attn_q_norm", vec![head_width], Type::F32, ones(head_width)),
            ("attn_k_norm", vec![head_width], Type::F32, ones(head_width)),
            ("ffn_norm", vec![WIDTH], Type::F32, ones(WIDTH)),
            (
                "ffn_gate_inp",
                vec![WIDTH, EXPERTS.into()],
                Type::F32,
                plain(&router),
            ),
            (
                "ffn_gate_exps",
                vec![WIDTH, EXPERT_WIDTH, EXPERTS.into()],
                Type::Q4_0,
                four_bits(&up),
            ),
            (
                "ffn_down_exps",
                vec![EXPERT_WIDTH, WIDTH, EXPERTS.into()],
                Type::Q4_0,
                four_bits(&down),
            ),
            (
                "ffn_up_exps",
                vec![WIDTH, EXPERT_WIDTH, EXPERTS.into()],
                Type::Q4_0,
                four_bits(&up),
            ),
        ];
        let named =
            |(name, shape, ty, data)| (format!("blk.{layer}.{name}.weight"), shape, ty, data);
        tensors.extend(of_layer.into_iter().map(named));
    }

    let words: Vec<Value> = (0..TOKENS)
        .map(|t| Value::text(&format!("tok_{t}")))
        .collect();
    let keys = [
        ("general.architecture", Value::text("qwen3moe")),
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
        // A vocabulary that turns no text into tokens. Whoever asks the engine sends numbers.
        ("tokenizer.ggml.model", Value::text("test")),
        ("tokenizer.ggml.tokens", Value::list(&words)),
    ];
    let count = |count: usize| u64::try_from(count).map_err(io::Error::other);
    let mut file = gguf::head(gguf::VERSION, count(tensors.len())?, count(keys.len())?);
    file.extend(keys.iter().flat_map(|(name, value)| gguf::key(name, value)));
    let mut data = Vec::new();
    for (name, shape, ty, contents) in tensors {
        file.extend(gguf::record(&name, &shape, ty.number(), count(data.len())?));
        data.extend(contents);
        gguf::pad(&mut data, ALIGNMENT);
    }
    gguf::pad(&mut file, ALIGNMENT);
    file.extend(data);
    Ok(file)
}
