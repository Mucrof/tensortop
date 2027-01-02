//! Parses GGUF model files into tensors, layers and experts, with the byte range of each.
//!
//! A model is a single file or all parts of a split one. Only the headers are read. What a tensor
//! is for, and which of its bytes a pass reads, is derived from its name and shape.
//!
//! The crate does no I/O except reading the files it is given. Running engines and the display are
//! handled elsewhere.

#![forbid(unsafe_code)]

mod error;
mod header;
mod input;
mod kind;
mod metadata;
mod model;
mod ollama;
mod pages;
mod read;
mod repack;
mod table;
mod tensor;
mod tensor_type;
mod title;
mod types;
mod vocabulary;
pub mod zip;

pub use error::Error;
pub use kind::{AttentionPart, ReadPattern, TensorKind, is_token_table};
pub use model::{ExpertSet, Layer, Model, OneTokenReads, Piece};
pub use ollama::is_encoder_tensor;
pub use pages::{PageRange, PageSize};
pub use read::{GgufData, Part, join_parts, open};
pub use table::{ModelFile, TableEntry, TensorTable};
pub use tensor::Tensor;
pub use tensor_type::{Block, TensorType};
pub use types::{ByteRange, FileIndex, SetId, TensorId};
pub use vocabulary::Vocabulary;
