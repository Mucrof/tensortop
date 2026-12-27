//! A tensor, and the byte ranges of its expert slices and rows.

use crate::kind::{Name, kind};
use crate::tensor_type::rows;
use crate::{ByteRange, Kind, Reading, SetNo, TableEntry, TensorType};

/// A tensor of the model.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Tensor {
    pub name: String,
    pub ty: TensorType,
    /// Dimensions in ggml's order, without trailing dimensions of length 1. Never empty.
    pub shape: Vec<u64>,
    pub range: ByteRange,
    pub layer: Option<u32>,
    pub kind: Kind,
    /// Also `Whole` for a stacked expert tensor if its slices can't be located.
    pub reading: Reading,
    /// The expert set of a stacked expert tensor.
    pub expert_set: Option<SetNo>,
    /// Set if llama.cpp doesn't load the tensor with default options, because it belongs to an MTP
    /// layer or because no operation uses it.
    pub skipped: bool,
}

impl Tensor {
    /// `scores_too` is set for an embedding table that is also the output matrix. Computing the
    /// logits reads all of its rows.
    pub(crate) fn new(
        entry: &TableEntry,
        range: ByteRange,
        architecture: &str,
        scores_too: bool,
    ) -> Tensor {
        let name = Name::parse(&entry.name);
        let shape = without_ones(&entry.shape);
        let kind = kind(name, &shape, architecture);
        let size = range.len_bytes();
        let reading = match kind {
            Kind::Experts => {
                experts_in(name.suffix, &shape, size).map(|experts| Reading::ByExpert { experts })
            }
            Kind::Table => rows_in(&shape, size).map(|rows| {
                if scores_too {
                    Reading::ByRowAndWhole { rows }
                } else {
                    Reading::ByRow { rows }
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
            reading: reading.unwrap_or(Reading::Whole),
            expert_set: None,
            skipped: false,
        }
    }

    /// Returns the bytes from `start` to `end`, relative to the start of the tensor. The range is
    /// cut off at the end of the tensor. `None` if nothing is left.
    pub(crate) fn part(&self, start: u64, end: u64) -> Option<ByteRange> {
        let part = ByteRange {
            file: self.range.file,
            start: self.range.start.saturating_add(start),
            end: self.range.start.saturating_add(end).min(self.range.end),
        };
        (!part.is_empty()).then_some(part)
    }

    pub(crate) fn slice(&self, expert: u32) -> Option<ByteRange> {
        let Reading::ByExpert { experts } = self.reading else {
            return None;
        };
        if expert >= experts {
            return None;
        }
        let each = self.range.len_bytes() / u64::from(experts);
        let start = each * u64::from(expert);
        self.part(start, start + each)
    }

    pub(crate) fn rows(&self, first: u64, count: u64) -> Option<ByteRange> {
        let (Reading::ByRow { rows } | Reading::ByRowAndWhole { rows }) = self.reading else {
            return None;
        };
        let each = self.range.len_bytes() / rows;
        let end = first.saturating_add(count).min(rows);
        self.part(each * first.min(rows), each * end)
    }
}

/// Removes trailing dimensions of length 1. Some tools write four dimensions for every tensor,
/// others only as many as it needs.
// ENGINE(llama.cpp b13710): ggml/src/ggml.c ggml_n_dims
fn without_ones(shape: &[u64]) -> Vec<u64> {
    let ones = shape.iter().rev().take_while(|length| **length == 1);
    let mut shape = shape[..shape.len() - ones.count()].to_vec();
    if shape.is_empty() {
        shape.push(1);
    }
    shape
}

/// Returns the number of slices in a stacked expert tensor. `None` if it has an unexpected shape,
/// or if its size isn't a multiple of the number of slices, so that they can't be located.
// ENGINE(llama.cpp b13710): src/llama-model-loader.cpp llama_model_loader::create_tensor
fn experts_in(suffix: &str, shape: &[u64], size_bytes: u64) -> Option<u32> {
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

fn rows_in(shape: &[u64], size_bytes: u64) -> Option<u64> {
    let rows = rows(shape)?;
    (rows > 0 && size_bytes > 0 && size_bytes.is_multiple_of(rows)).then_some(rows)
}
