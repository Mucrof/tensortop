//! What a model file holds: its tensors, layers and experts, and where the bytes of each are.
//!
//! A model file is a GGUF file or the parts of a split one. This crate reads only its header, knows
//! what every tensor is for and how an engine reads it, and answers with ranges of bytes. It makes
//! no other system call than reading the files that it is given, and it knows nothing about running
//! engines or about how something is shown.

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
