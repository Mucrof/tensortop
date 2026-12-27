//! Description of a model file before it is written.
//!
//! Every tensor is listed with its position on the map and how it is read. These are written out
//! instead of derived from the tensor's name, so they are an independent check of a reader that
//! does derive them.

use crate::gguf::Type::{self, F32};
use crate::gguf::{self, Value};
use crate::{Place, Read, Row};

pub(super) const WIDTH: u64 = 64;
pub(super) const HEADS: u64 = 4;
pub(super) const TOKENS: u64 = 96;

/// A model to write.
pub(super) struct Plan {
    pub(super) label: &'static str,
    pub(super) architecture: &'static str,
    pub(super) engine_loads: bool,
    pub(super) version: u32,
    pub(super) alignment: u32,
    pub(super) keys: Vec<(String, Value)>,
    /// In the order in which the files contain them.
    pub(super) tensors: Vec<Tensor>,
    /// Number of tensors in each file except the last one.
    pub(super) split: Vec<usize>,
    /// Write all shapes with four dimensions, filled up with 1.
    pub(super) four_lengths: bool,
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
    pub(super) place: Place,
    pub(super) read: Read,
    pub(super) loaded: bool,
}

/// A model with these keys and tensors, and with default values for everything else.
pub(super) fn plan(
    label: &'static str,
    architecture: &'static str,
    keys: Vec<(String, Value)>,
    tensors: Vec<Tensor>,
) -> Plan {
    Plan {
        label,
        architecture,
        engine_loads: true,
        version: gguf::VERSION,
        alignment: gguf::USUAL_ALIGNMENT,
        keys,
        tensors,
        split: Vec::new(),
        four_lengths: false,
        scattered: false,
        trailing_bytes: 0,
    }
}

/// Metadata that llama.cpp requires for every model, plus `more` keys of this architecture. The
/// tokenizer "test" only needs a list of tokens.
// ENGINE(llama.cpp b13710): src/llama-model.cpp load_hparams
// ENGINE(llama.cpp b13710): src/llama-vocab.cpp llama_vocab::impl::load
pub(super) fn keys(
    architecture: &str,
    width: u64,
    layers: u32,
    more: &[(&str, Value)],
) -> Vec<(String, Value)> {
    let tokens: Vec<Value> = (0..TOKENS)
        .map(|token| Value::text(&format!("token {token}")))
        .collect();
    let mut keys = vec![
        ("general.architecture".to_owned(), Value::text(architecture)),
        ("general.type".to_owned(), Value::text("model")),
        ("tokenizer.ggml.model".to_owned(), Value::text("test")),
        ("tokenizer.ggml.tokens".to_owned(), Value::list(&tokens)),
    ];
    let of_every_architecture = [
        ("context_length", Value::u32(256)),
        ("embedding_length", number(width)),
        ("block_count", Value::u32(layers)),
        ("attention.head_count", number(HEADS)),
        ("attention.layer_norm_rms_epsilon", Value::f32(1e-5)),
    ];
    for (name, value) in of_every_architecture.iter().chain(more) {
        keys.push((format!("{architecture}.{name}"), value.clone()));
    }
    keys
}

pub(super) fn number(value: u64) -> Value {
    Value::u32(u32::try_from(value).unwrap_or(u32::MAX))
}

/// The three tensors outside the layers.
pub(super) fn ends(kind: Type, width: u64) -> Vec<Tensor> {
    vec![
        end("token_embd.weight", kind, &[width, TOKENS], Place::Table),
        end("output_norm.weight", F32, &[width], Place::Small),
        end("output.weight", kind, &[width, TOKENS], Place::Output),
    ]
}

pub(super) fn end(name: &str, kind: Type, shape: &[u64], place: Place) -> Tensor {
    let read = match place {
        Place::Table => Read::ByRow { rows: TOKENS },
        _ => Read::Whole,
    };
    Tensor {
        name: name.to_owned(),
        kind,
        shape: shape.to_vec(),
        row: Row::End,
        place,
        read,
        loaded: true,
    }
}

/// Collects the tensors of one layer.
pub(super) struct Layer {
    number: u32,
    loaded: bool,
    pub(super) tensors: Vec<Tensor>,
}

impl Layer {
    pub(super) fn new(number: u32) -> Layer {
        Layer {
            number,
            loaded: true,
            tensors: Vec::new(),
        }
    }

    /// A layer that llama.cpp doesn't load by default.
    pub(super) fn skipped(number: u32) -> Layer {
        Layer {
            loaded: false,
            ..Layer::new(number)
        }
    }

    fn add(&mut self, name: &str, kind: Type, shape: &[u64], place: Place, read: Read) {
        let name = format!("blk.{}.{name}", self.number);
        let row = Row::Layer(self.number);
        self.tensors.push(Tensor {
            name,
            kind,
            shape: shape.to_vec(),
            row,
            place,
            read,
            loaded: self.loaded,
        });
    }

    pub(super) fn small(&mut self, name: &str, shape: &[u64]) {
        self.add(name, F32, shape, Place::Small, Read::Whole);
    }

    pub(super) fn attention(&mut self, place: u32, name: &str, kind: Type, shape: &[u64]) {
        self.add(name, kind, shape, Place::Attention(place), Read::Whole);
    }

    pub(super) fn feed_forward(&mut self, place: u32, name: &str, kind: Type, shape: &[u64]) {
        self.add(name, kind, shape, Place::FeedForward(place), Read::Whole);
    }

    pub(super) fn shared(&mut self, name: &str, kind: Type, shape: &[u64]) {
        self.add(name, kind, shape, Place::Shared, Read::Whole);
    }

    /// Adds a stacked expert tensor. The last dimension of its shape is the number of experts, and
    /// every token uses `used` of them.
    pub(super) fn experts(&mut self, used: u32, name: &str, kind: Type, shape: &[u64]) {
        let experts = shape
            .last()
            .and_then(|&count| u32::try_from(count).ok())
            .unwrap_or(0);
        self.add(
            name,
            kind,
            shape,
            Place::Experts,
            Read::ByExpert { experts, used },
        );
    }
}
