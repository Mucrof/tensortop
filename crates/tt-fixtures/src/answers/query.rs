//! Translates the part of a model that a query is about into byte ranges of its tensors.

use std::ops::Range;

use super::PAGE;
use crate::Part;
use crate::event::{Model, Tensor};

/// File number, and page number within that file.
pub(super) type Page = (u32, u64);

/// The bytes of one tensor that a query is about.
pub(super) struct TensorQuery<'a> {
    /// Index of the tensor in its model.
    pub index: usize,
    pub tensor: &'a Tensor,
    pub pieces: Vec<Piece>,
}

/// A contiguous byte range, relative to the start of the tensor. In a stacked expert tensor, all of
/// it belongs to one expert.
pub(super) struct Piece {
    pub bytes: Range<u64>,
    pub expert: Option<u32>,
}

impl Piece {
    pub(super) fn size(&self) -> u64 {
        self.bytes.end - self.bytes.start
    }
}

impl TensorQuery<'_> {
    pub(super) fn bytes(&self) -> u64 {
        self.pieces.iter().map(Piece::size).sum()
    }

    pub(super) fn is_whole(&self) -> bool {
        self.bytes() == self.tensor.size_bytes
    }

    /// The pages that contain a piece, and how many of its bytes are in each.
    pub(super) fn pages(&self, piece: &Piece) -> Vec<(Page, u64)> {
        let start = self.tensor.offset_bytes + piece.bytes.start;
        let end = self.tensor.offset_bytes + piece.bytes.end;
        (start / PAGE..end.div_ceil(PAGE))
            .map(|page| {
                let first = start.max(page * PAGE);
                let last = end.min((page + 1) * PAGE);
                ((self.tensor.file, page), last - first)
            })
            .collect()
    }
}

/// Splits a query by tensor. A byte that belongs to several parts is included once.
pub(super) fn queries<'a>(model: &'a Model, part: &Part) -> Vec<TensorQuery<'a>> {
    let mut arguments = Vec::new();
    for (number, tensor) in model.tensors.iter().enumerate() {
        let mut ranges = Vec::new();
        add_ranges(tensor, part, &mut ranges);
        let pieces: Vec<Piece> = merge(ranges)
            .into_iter()
            .flat_map(|range| split_by_expert(tensor, range))
            .collect();
        if !pieces.is_empty() {
            arguments.push(TensorQuery {
                index: number,
                tensor,
                pieces,
            });
        }
    }
    arguments
}

/// Adds the bytes of this tensor that belong to the part.
fn add_ranges(tensor: &Tensor, part: &Part, ranges: &mut Vec<Range<u64>>) {
    match part {
        Part::WholeModel => ranges.push(0..tensor.size_bytes),
        Part::Tensor(name) => {
            if *name == tensor.name {
                ranges.push(0..tensor.size_bytes);
            }
        }
        Part::Expert { tensors, expert } => {
            if tensors.contains(&tensor.name) {
                let slice_bytes = tensor.slice_bytes();
                let start = u64::from(*expert) * slice_bytes;
                ranges.push(start..start + slice_bytes);
            }
        }
        Part::Rows {
            tensor: name,
            first,
            rows,
        } => {
            if *name == tensor.name {
                let row_bytes = tensor.row_bytes();
                ranges.push(first * row_bytes..(first + rows) * row_bytes);
            }
        }
        Part::Bytes {
            tensor: name,
            start,
            end,
        } => {
            if *name == tensor.name {
                ranges.push(*start..*end);
            }
        }
        Part::Union(parts) => {
            for part in parts {
                add_ranges(tensor, part, ranges);
            }
        }
    }
}

/// Merges ranges that overlap or touch.
fn merge(mut ranges: Vec<Range<u64>>) -> Vec<Range<u64>> {
    ranges.sort_unstable_by_key(|range| range.start);
    let mut merged: Vec<Range<u64>> = Vec::new();
    for range in ranges {
        match merged.last_mut() {
            Some(last) if range.start <= last.end => last.end = last.end.max(range.end),
            _ => merged.push(range),
        }
    }
    merged
}

fn split_by_expert(tensor: &Tensor, range: Range<u64>) -> Vec<Piece> {
    let Some(experts) = tensor.experts else {
        return vec![Piece {
            bytes: range,
            expert: None,
        }];
    };
    let slice_bytes = tensor.slice_bytes();
    (0..experts)
        .map(|expert| {
            let start = u64::from(expert) * slice_bytes;
            Piece {
                bytes: range.start.max(start)..range.end.min(start + slice_bytes),
                expert: Some(expert),
            }
        })
        .filter(|piece| piece.bytes.start < piece.bytes.end)
        .collect()
}
