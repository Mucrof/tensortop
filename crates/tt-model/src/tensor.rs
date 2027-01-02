//! A tensor, and the byte ranges of its expert slices and rows.

use crate::kind::{TensorName, kind};
use crate::ollama::{renamed, without_encoder};
use crate::tensor_type::rows;
use crate::{ByteRange, ReadPattern, SetId, TableEntry, TensorKind, TensorType};

/// A tensor of the model.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Tensor {
    pub name: String,
    pub ty: TensorType,
    /// Dimensions in ggml's order, without trailing dimensions of length 1. Never empty.
    pub shape: Vec<u64>,
    pub range: ByteRange,
    pub layer: Option<u32>,
    pub kind: TensorKind,
    /// Also `Whole` for a stacked tensor if its slices can't be located.
    pub read_pattern: ReadPattern,
    /// The set of a stacked expert tensor or of stacked adapters.
    pub expert_set: Option<SetId>,
    /// Set if a pass doesn't use the tensor with default options, because it belongs to an MTP layer
    /// or to an encoder for images or audio, or because no operation uses it.
    pub skipped: bool,
    /// Name in the engine, if it differs from the one in the file. See [`Tensor::engine_name`].
    pub renamed: Option<String>,
}

impl Tensor {
    /// `is_tied_output` is set for an embedding table that is also the output matrix. Computing the
    /// logits reads all of its rows.
    pub(crate) fn new(
        entry: &TableEntry,
        range: ByteRange,
        architecture: &str,
        is_tied_output: bool,
    ) -> Tensor {
        let renamed = renamed(architecture, &entry.name);
        let name = renamed.as_ref().unwrap_or(&entry.name);
        let name = TensorName::parse(without_encoder(architecture, name));
        let shape = without_ones(&entry.shape);
        let kind = kind(name, &shape, architecture);
        let size = range.len_bytes();
        let read_pattern = match kind {
            TensorKind::Experts | TensorKind::Adapters => expert_count(name.suffix, &shape, size)
                .map(|experts| ReadPattern::ByExpert { experts }),
            TensorKind::Table => row_count(&shape, size).map(|rows| {
                if is_tied_output {
                    ReadPattern::ByRowAndWhole { rows }
                } else {
                    ReadPattern::ByRow { rows }
                }
            }),
            _ => None,
        };
        Tensor {
            name: entry.name.clone(),
            ty: entry.ty,
            shape,
            range,
            layer: name.layer,
            kind,
            read_pattern: read_pattern.unwrap_or(ReadPattern::Whole),
            expert_set: None,
            skipped: false,
            renamed,
        }
    }

    /// Returns the name of the tensor in the engine. This is almost always the one in the file.
    pub fn engine_name(&self) -> &str {
        self.renamed.as_ref().unwrap_or(&self.name)
    }

    /// Returns the bytes from `start` to `end`, relative to the start of the tensor. The range is
    /// cut off at the end of the tensor. `None` if nothing is left.
    pub(crate) fn sub_range(&self, start: u64, end: u64) -> Option<ByteRange> {
        let part = ByteRange {
            file: self.range.file,
            start: self.range.start.saturating_add(start),
            end: self.range.start.saturating_add(end).min(self.range.end),
        };
        (!part.is_empty()).then_some(part)
    }

    pub(crate) fn slice(&self, expert: u32) -> Option<ByteRange> {
        let ReadPattern::ByExpert { experts } = self.read_pattern else {
            return None;
        };
        if expert >= experts {
            return None;
        }
        let each = self.range.len_bytes() / u64::from(experts);
        let start = each * u64::from(expert);
        self.sub_range(start, start + each)
    }

    pub(crate) fn rows(&self, first: u64, count: u64) -> Option<ByteRange> {
        let (ReadPattern::ByRow { rows } | ReadPattern::ByRowAndWhole { rows }) = self.read_pattern
        else {
            return None;
        };
        let each = self.range.len_bytes() / rows;
        let end = first.saturating_add(count).min(rows);
        self.sub_range(each * first.min(rows), each * end)
    }
}

/// Removes trailing dimensions of length 1. Some tools write four dimensions for every tensor,
/// others only as many as it needs.
// ENGINE(llama.cpp b13710): ggml/src/ggml.c ggml_n_dims
fn without_ones(shape: &[u64]) -> Vec<u64> {
    let trailing_ones = shape.iter().rev().take_while(|length| **length == 1);
    let mut shape = shape[..shape.len() - trailing_ones.count()].to_vec();
    if shape.is_empty() {
        shape.push(1);
    }
    shape
}

/// Returns the number of slices in a stacked expert tensor. `None` if it has an unexpected shape,
/// or if its size isn't a multiple of the number of slices, so that they can't be located.
// ENGINE(llama.cpp b13710): src/llama-model-loader.cpp llama_model_loader::create_tensor
fn expert_count(suffix: &str, shape: &[u64], size_bytes: u64) -> Option<u32> {
    let count = match (suffix, shape) {
        // One row of biases per expert.
        ("bias", [_, count]) => *count,
        // One scale per expert, or one row of scales.
        ("scale" | "input_scale", [count] | [_, count]) => *count,
        // One matrix per expert.
        (_, [_, _, count]) => *count,
        // A single expert, whose dimension of length 1 was removed.
        (_, [_, _]) | ("bias", [_]) => 1,
        _ => return None,
    };
    let experts = u32::try_from(count).ok().filter(|count| *count > 0)?;
    (size_bytes > 0 && size_bytes.is_multiple_of(u64::from(experts))).then_some(experts)
}

fn row_count(shape: &[u64], size_bytes: u64) -> Option<u64> {
    let rows = rows(shape)?;
    (rows > 0 && size_bytes > 0 && size_bytes.is_multiple_of(rows)).then_some(rows)
}
