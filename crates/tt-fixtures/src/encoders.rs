//! An encoder for images and one for audio with hand-made weights, in one file.
//!
//! Almost all weights are zero, so the input has no influence on the output. Each embedding that the
//! encoders compute is that of one token of the text model. Therefore it's known in advance which
//! experts the text model uses for an image or for audio.

use std::collections::BTreeSet;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::gguf::{Type, Value};
use crate::routed::{
    KINDS, STRENGTH, Tensor, WIDTH as TEXT_WIDTH, f32_bytes, file_bytes, matrix, number, one_if,
};

const WIDTH: u64 = 32;
const FEED_FORWARD_WIDTH: u64 = 64;
const PATCH_SIZE: u64 = 16;
/// The engine changes the size of every image to this number of patches.
const PATCHES: u64 = 4;
/// The encoder for images has one more layer, which the engine doesn't compute.
const LAYERS: u32 = 2;
/// ik_llama.cpp doesn't accept another number.
const MEL_BINS: u64 = 128;
/// The engine pads audio to 30 seconds, which are 3000 frames of the spectrogram. A convolution with
/// a stride of 2 turns them into this number of positions.
const POSITIONS: u64 = 1500;
/// Number of positions that are combined into one embedding. It has to be a divisor of `POSITIONS`,
/// because b8681 would otherwise expect one embedding less than it computes, and abort.
const STACKED: u64 = 20;
/// Width of the second to last matrix for audio, of which one half is a gate for the other.
const GATED_WIDTH: u64 = 64;
/// The text model uses the same experts for a part of an image or of audio as for these tokens.
const IMAGE_TOKEN: u32 = 5;
const AUDIO_TOKEN: u32 = 9;

/// A file with two encoders, written by [`encoders`]. llama.cpp loads it with `--mmproj`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Encoders {
    pub file: PathBuf,
    /// Names of the tensors that the engine reads to encode an image.
    pub image_tensors: BTreeSet<String>,
    /// Names of the tensors that the engine reads to encode audio.
    pub audio_tensors: BTreeSet<String>,
}

/// An input for an encoder.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Media {
    /// Contents of the image or audio file.
    pub(crate) bytes: Vec<u8>,
    /// The text model treats the encoded input like these tokens.
    pub tokens: Vec<u32>,
}

impl Media {
    /// An image with a single pixel.
    pub fn image() -> Media {
        Media {
            bytes: b"P6 1 1 255 rgb".to_vec(),
            tokens: vec![IMAGE_TOKEN; to_usize(PATCHES)],
        }
    }

    /// A tenth of a second of silence, with 16,000 samples per second and 16 bits per sample.
    pub fn audio() -> Media {
        const SAMPLES_BYTES: u32 = 3200;
        let format = [
            // Format, number of channels
            &[1_u16, 1].map(u16::to_le_bytes).concat()[..],
            // Samples per second, bytes per second
            &[16_000_u32, 32_000].map(u32::to_le_bytes).concat(),
            // Bytes per sample, bits per sample
            &[2_u16, 16].map(u16::to_le_bytes).concat(),
        ];
        let bytes = [
            &b"RIFF"[..],
            &(36 + SAMPLES_BYTES).to_le_bytes(),
            b"WAVEfmt ",
            &16_u32.to_le_bytes(),
            &format.concat(),
            b"data",
            &SAMPLES_BYTES.to_le_bytes(),
            &[0; SAMPLES_BYTES as usize],
        ];
        Media {
            bytes: bytes.concat(),
            tokens: vec![AUDIO_TOKEN; to_usize(POSITIONS / STACKED)],
        }
    }
}

fn to_usize(number: u64) -> usize {
    usize::try_from(number).unwrap_or(usize::MAX)
}

/// Writes a file with two encoders for the models of [`routed`](crate::routed()). The one for images
/// has the architecture of LLaVA 1.5, and the one for audio that of Ultravox.
// ENGINE(llama.cpp b13710): tools/mtmd/models/llava.cpp, tools/mtmd/models/whisper-enc.cpp
pub fn encoders(dir: &Path) -> io::Result<Encoders> {
    let image = image_tensors();
    let audio = audio_tensors();
    let names = |tensors: &[Tensor]| tensors.iter().map(|(name, ..)| name.clone()).collect();
    let unused = layer("v", LAYERS);
    let file = dir.join("encoders.gguf");
    let bytes = file_bytes(
        "clip",
        &keys(),
        &[],
        &[&image[..], &audio, &unused].concat(),
    )?;
    fs::write(&file, bytes)?;
    Ok(Encoders {
        file,
        image_tensors: names(&image),
        audio_tensors: names(&audio),
    })
}

fn keys() -> Vec<(&'static str, Value)> {
    let thirds =
        |number| Value::array(&[Value::f32(number), Value::f32(number), Value::f32(number)]);
    vec![
        ("has_vision_encoder", Value::bool(true)),
        ("vision.projector_type", Value::string("mlp")),
        ("vision.image_size", number(2 * PATCH_SIZE)),
        ("vision.patch_size", number(PATCH_SIZE)),
        ("vision.image_mean", thirds(0.5)),
        ("vision.image_std", thirds(0.5)),
        ("vision.embedding_length", number(WIDTH)),
        ("vision.feed_forward_length", number(FEED_FORWARD_WIDTH)),
        ("vision.block_count", Value::u32(LAYERS + 1)),
        ("vision.projection_dim", number(TEXT_WIDTH)),
        ("vision.attention.head_count", Value::u32(2)),
        ("vision.attention.layer_norm_epsilon", Value::f32(1e-5)),
        ("has_audio_encoder", Value::bool(true)),
        ("audio.projector_type", Value::string("ultravox")),
        ("audio.num_mel_bins", number(MEL_BINS)),
        ("audio.projector.stack_factor", number(STACKED)),
        ("audio.embedding_length", number(WIDTH)),
        ("audio.feed_forward_length", number(FEED_FORWARD_WIDTH)),
        ("audio.block_count", Value::u32(LAYERS)),
        ("audio.projection_dim", number(TEXT_WIDTH)),
        ("audio.attention.head_count", Value::u32(2)),
        ("audio.attention.layer_norm_epsilon", Value::f32(1e-5)),
    ]
}

/// The tensors that the engine reads for an image. The bias of the last matrix is the embedding of
/// [`IMAGE_TOKEN`], and everything before it is zero.
fn image_tensors() -> Vec<Tensor> {
    let mut tensors = vec![
        kernel("v.patch_embd.weight", &[PATCH_SIZE, PATCH_SIZE, 3, WIDTH]),
        zeros("v.position_embd.weight", &[WIDTH, PATCHES]),
        zeros("mm.0.weight", &[WIDTH, TEXT_WIDTH]),
        zeros("mm.0.bias", &[TEXT_WIDTH]),
        zeros("mm.2.weight", &[TEXT_WIDTH, TEXT_WIDTH]),
        filled("mm.2.bias", &[TEXT_WIDTH], |at, _| {
            embedding(IMAGE_TOKEN, at)
        }),
    ];
    tensors.extend((0..LAYERS).flat_map(|number| layer("v", number)));
    tensors
}

/// The tensors that the engine reads for audio. The output of the last layer is 1 everywhere, because
/// that is what the table of positions contains. So is the input of the last matrix, which is the
/// result of a normalization.
fn audio_tensors() -> Vec<Tensor> {
    let stacked = STACKED * WIDTH;
    let mut tensors = vec![
        kernel("a.conv1d.1.weight", &[3, MEL_BINS, WIDTH]),
        zeros("a.conv1d.1.bias", &[1, WIDTH]),
        kernel("a.conv1d.2.weight", &[3, WIDTH, WIDTH]),
        zeros("a.conv1d.2.bias", &[1, WIDTH]),
        ones("a.position_embd.weight", &[WIDTH, POSITIONS]),
        ones("mm.a.norm_pre.weight", &[stacked]),
        filled("mm.a.mlp.1.weight", &[stacked, GATED_WIDTH], |at, _| {
            one_if(at == 0)
        }),
        ones("mm.a.norm_mid.weight", &[GATED_WIDTH / 2]),
        filled(
            "mm.a.mlp.2.weight",
            &[GATED_WIDTH / 2, TEXT_WIDTH],
            |at, row| one_if(at == 0) * embedding(AUDIO_TOKEN, row),
        ),
    ];
    tensors.extend((0..LAYERS).flat_map(|number| layer("a", number)));
    tensors
}

/// The embedding of a token in this dimension.
fn embedding(token: u32, dimension: u64) -> f32 {
    STRENGTH * one_if(dimension == u64::from(token % KINDS))
}

/// A layer that adds nothing to its input.
fn layer(encoder: &str, number: u32) -> Vec<Tensor> {
    let name = |name| format!("{encoder}.blk.{number}.{name}");
    vec![
        ones(&name("ln1.weight"), &[WIDTH]),
        zeros(&name("ln1.bias"), &[WIDTH]),
        zeros(&name("attn_q.weight"), &[WIDTH, WIDTH]),
        zeros(&name("attn_q.bias"), &[WIDTH]),
        zeros(&name("attn_k.weight"), &[WIDTH, WIDTH]),
        zeros(&name("attn_v.weight"), &[WIDTH, WIDTH]),
        zeros(&name("attn_v.bias"), &[WIDTH]),
        zeros(&name("attn_out.weight"), &[WIDTH, WIDTH]),
        zeros(&name("attn_out.bias"), &[WIDTH]),
        ones(&name("ln2.weight"), &[WIDTH]),
        zeros(&name("ln2.bias"), &[WIDTH]),
        zeros(&name("ffn_up.weight"), &[WIDTH, FEED_FORWARD_WIDTH]),
        zeros(&name("ffn_up.bias"), &[FEED_FORWARD_WIDTH]),
        zeros(&name("ffn_down.weight"), &[FEED_FORWARD_WIDTH, WIDTH]),
        zeros(&name("ffn_down.bias"), &[WIDTH]),
    ]
}

/// A tensor with a number for each column and row.
fn filled(name: &str, shape: &[u64], number: impl Fn(u64, u64) -> f32) -> Tensor {
    let (columns, rows) = (shape[0], shape[1..].iter().product());
    let data = f32_bytes(&matrix(columns, rows, |row, column| number(column, row)));
    (name.to_owned(), shape.to_vec(), Type::F32, data)
}

fn zeros(name: &str, shape: &[u64]) -> Tensor {
    filled(name, shape, |_, _| 0.0)
}

fn ones(name: &str, shape: &[u64]) -> Tensor {
    filled(name, shape, |_, _| 1.0)
}

/// The kernel of a convolution with only zeros. Some versions of the engine need this type for it.
fn kernel(name: &str, shape: &[u64]) -> Tensor {
    let data = vec![0; to_usize(Type::F16.size_bytes(shape))];
    (name.to_owned(), shape.to_vec(), Type::F16, data)
}
