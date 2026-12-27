//! One tensor: what it is for, how it is read, and where its parts are.

use crate::kind::{Name, kind};
use crate::tensor_type::rows;
use crate::{ByteRange, Kind, Reading, SetNo, TableEntry, TensorType};

/// A tensor of the model.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Tensor {
    pub name: String,
    pub ty: TensorType,
    /// As stored, without the ones that some writers add at the end. It never is empty.
    pub shape: Vec<u64>,
    pub range: ByteRange,
    pub layer: Option<u32>,
    pub kind: Kind,
    /// `Whole` also for a stack of experts when nobody knows where the slice of each begins.
    pub reading: Reading,
    /// The set of experts whose slices it holds.
    pub expert_set: Option<SetNo>,
    /// An engine that is started with default options does not load it. It belongs to a layer that
    /// guesses the tokens after the next one, or no operation reads it.
    pub skipped: bool,
}

impl Tensor {
    /// `scores_too` says of a table that the engine also computes the scores with it, which reads
    /// all of its rows.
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

    /// Some of its bytes, counted from its start. None when there are none.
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

/// Some writers store four dimensions for every tensor, others only those that it has. Both mean
/// the same tensor.
// ENGINE(llama.cpp b13710): ggml/src/ggml.c ggml_n_dims
fn without_ones(shape: &[u64]) -> Vec<u64> {
    let ones = shape.iter().rev().take_while(|length| **length == 1);
    let mut shape = shape[..shape.len() - ones.count()].to_vec();
    if shape.is_empty() {
        shape.push(1);
    }
    shape
}

/// How many slices a stacked tensor has. None when it has none, or when its bytes cannot be shared
/// out evenly, because then nobody knows where a slice begins.
// ENGINE(llama.cpp b13710): src/llama-model-loader.cpp llama_model_loader::create_tensor
fn experts_in(suffix: &str, shape: &[u64], size_bytes: u64) -> Option<u32> {
    let count = match (suffix, shape) {
        // One row of offsets for each expert.
        ("bias", [_, count]) => *count,
        // One factor for each expert, or one row of them.
        ("scale" | "input_scale", [count] | [_, count]) => *count,
        // One matrix for each expert.
        (_, [_, _, count]) => *count,
        // A stack of one is stored like a plain matrix, and its offsets like a plain row.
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
