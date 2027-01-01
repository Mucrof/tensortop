//! Description of a model file before it is written.
//!
//! Every tensor is listed with its position on the map and how it is read. These are written out
//! instead of derived from the tensor's name, so they are an independent check of a reader that
//! does derive them.

use crate::gguf::Type::{self, F32};
use crate::gguf::{self, Value};
use crate::{ExpectedRead, MapPosition, Row};

pub(super) const WIDTH: u64 = 64;
pub(super) const HEADS: u64 = 4;
pub(super) const TOKENS: u64 = 96;

/// A model to write.
pub(super) struct ModelPlan {
    pub(super) label: &'static str,
    pub(super) architecture: &'static str,
    pub(super) is_loadable: bool,
    pub(super) version: u32,
    pub(super) alignment: u32,
    pub(super) metadata: Vec<(String, Value)>,
    /// In the order in which the files contain them.
    pub(super) tensors: Vec<Tensor>,
    /// Number of tensors in each file except the last one.
    pub(super) split_after: Vec<usize>,
    /// Write all shapes with four dimensions, filled up with 1.
    pub(super) pad_shapes: bool,
    /// Leave a gap before every tensor, and list the tensors in reverse order.
    pub(super) scattered: bool,
    /// Number of unused bytes at the end of the file.
    pub(super) trailing_bytes: usize,
}

/// A tensor to write.
pub(super) struct Tensor {
    pub(super) name: String,
    pub(super) kind: Type,
    pub(super) shape: Vec<u64>,
    pub(super) row: Row,
    pub(super) position: MapPosition,
    pub(super) read_pattern: ExpectedRead,
    pub(super) is_loaded: bool,
}

/// A model with these keys and tensors, and with default values for everything else.
pub(super) fn plan(
    label: &'static str,
    architecture: &'static str,
    keys: Vec<(String, Value)>,
    tensors: Vec<Tensor>,
) -> ModelPlan {
    ModelPlan {
        label,
        architecture,
        is_loadable: true,
        version: gguf::VERSION,
        alignment: gguf::DEFAULT_ALIGNMENT,
        metadata: keys,
        tensors,
        split_after: Vec::new(),
        pad_shapes: false,
        scattered: false,
        trailing_bytes: 0,
    }
}

/// Metadata that llama.cpp requires for every model, plus `more` keys of this architecture. The
/// tokenizer "llama" only needs a list of tokens.
// ENGINE(llama.cpp b13710): src/llama-model.cpp load_hparams
// ENGINE(llama.cpp b13710): src/llama-vocab.cpp llama_vocab::impl::load
pub(super) fn required_metadata(
    architecture: &str,
    width: u64,
    layers: u32,
    more: &[(&str, Value)],
) -> Vec<(String, Value)> {
    let tokens: Vec<Value> = (0..TOKENS)
        .map(|token| Value::string(&format!("token {token}")))
        .collect();
    let mut keys = vec![
        (
            "general.architecture".to_owned(),
            Value::string(architecture),
        ),
        ("general.type".to_owned(), Value::string("model")),
        ("tokenizer.ggml.model".to_owned(), Value::string("llama")),
        ("tokenizer.ggml.tokens".to_owned(), Value::array(&tokens)),
    ];
    let architectures = [
        ("context_length", Value::u32(256)),
        ("embedding_length", number(width)),
        ("block_count", Value::u32(layers)),
        ("attention.head_count", number(HEADS)),
        ("attention.layer_norm_rms_epsilon", Value::f32(1e-5)),
    ];
    for (name, value) in architectures.iter().chain(more) {
        keys.push((format!("{architecture}.{name}"), value.clone()));
    }
    keys
}

pub(super) fn number(value: u64) -> Value {
    Value::u32(u32::try_from(value).unwrap_or(u32::MAX))
}

/// The three tensors outside the layers.
pub(super) fn non_layer_tensors(kind: Type, width: u64) -> Vec<Tensor> {
    vec![
        non_layer_tensor(
            "token_embd.weight",
            kind,
            &[width, TOKENS],
            MapPosition::Table,
        ),
        non_layer_tensor("output_norm.weight", F32, &[width], MapPosition::Small),
        non_layer_tensor("output.weight", kind, &[width, TOKENS], MapPosition::Output),
    ]
}

pub(super) fn non_layer_tensor(
    name: &str,
    kind: Type,
    shape: &[u64],
    position: MapPosition,
) -> Tensor {
    let read = match position {
        MapPosition::Table => ExpectedRead::ByRow { rows: TOKENS },
        _ => ExpectedRead::Whole,
    };
    Tensor {
        name: name.to_owned(),
        kind,
        shape: shape.to_vec(),
        row: Row::NonLayer,
        position,
        read_pattern: read,
        is_loaded: true,
    }
}

/// Collects the tensors of one layer.
pub(super) struct Layer {
    number: u32,
    is_loaded: bool,
    pub(super) tensors: Vec<Tensor>,
}

impl Layer {
    pub(super) fn new(number: u32) -> Layer {
        Layer {
            number,
            is_loaded: true,
            tensors: Vec::new(),
        }
    }

    /// A layer that llama.cpp doesn't load by default.
    pub(super) fn skipped_layer(number: u32) -> Layer {
        Layer {
            is_loaded: false,
            ..Layer::new(number)
        }
    }

    fn add(
        &mut self,
        name: &str,
        kind: Type,
        shape: &[u64],
        position: MapPosition,
        read: ExpectedRead,
    ) {
        let name = format!("blk.{}.{name}", self.number);
        let row = Row::Layer(self.number);
        self.tensors.push(Tensor {
            name,
            kind,
            shape: shape.to_vec(),
            row,
            position,
            read_pattern: read,
            is_loaded: self.is_loaded,
        });
    }

    pub(super) fn small(&mut self, name: &str, shape: &[u64]) {
        self.add(name, F32, shape, MapPosition::Small, ExpectedRead::Whole);
    }

    pub(super) fn attention(&mut self, index: u32, name: &str, kind: Type, shape: &[u64]) {
        self.add(
            name,
            kind,
            shape,
            MapPosition::Attention(index),
            ExpectedRead::Whole,
        );
    }

    pub(super) fn feed_forward(&mut self, index: u32, name: &str, kind: Type, shape: &[u64]) {
        self.add(
            name,
            kind,
            shape,
            MapPosition::FeedForward(index),
            ExpectedRead::Whole,
        );
    }

    pub(super) fn shared(&mut self, name: &str, kind: Type, shape: &[u64]) {
        self.add(name, kind, shape, MapPosition::Shared, ExpectedRead::Whole);
    }

    /// Adds a stacked expert tensor. The last dimension of its shape is the number of experts, and
    /// every token uses `used` of them.
    pub(super) fn experts(&mut self, used: u32, name: &str, kind: Type, shape: &[u64]) {
        let read = by_expert(shape, used);
        self.add(name, kind, shape, MapPosition::Experts, read);
    }

    /// Adds stacked adapters. The last dimension of their shape is the number of slots, and every
    /// token uses one of them.
    pub(super) fn adapters(&mut self, name: &str, kind: Type, shape: &[u64]) {
        let read = by_expert(shape, 1);
        self.add(name, kind, shape, MapPosition::Adapters, read);
    }
}

fn by_expert(shape: &[u64], used: u32) -> ExpectedRead {
    let count = shape.last().copied().unwrap_or(0);
    let experts = u32::try_from(count).unwrap_or(0);
    ExpectedRead::ByExpert { experts, used }
}
