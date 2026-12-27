//! Parses GGUF model files into tensors, layers and experts, with the byte range of each.
//!
//! A model is a single file or all parts of a split one. Only the headers are read. What a tensor
//! is for, and which of its bytes a pass reads, is derived from its name and shape.
//!
//! The crate does no I/O except reading the files it is given. Running engines and the display are
//! handled elsewhere.

#![forbid(unsafe_code)]

mod convert;
mod error;
mod header;
mod input;
mod kind;
mod model;
mod pages;
mod read;
mod settings;
mod table;
mod tensor;
mod tensor_type;
mod title;
mod types;
mod words;

pub use error::Error;
pub use kind::{AttentionPart, Kind, Reading};
pub use model::{ExpertSet, Layer, Model, OneToken, Piece};
pub use pages::{PageRange, PageSize};
pub use read::{Part, join, open};
pub use table::{ModelFile, Table, TableEntry};
pub use tensor::Tensor;
pub use tensor_type::{Block, TensorType};
pub use types::{ByteRange, FileNo, SetNo, TensorNo};
pub use words::Words;
