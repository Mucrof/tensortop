//! Translates the part of a model that a query is about into byte ranges of its tensors.

use std::ops::Range;

use super::PAGE;
use crate::Part;
use crate::story::{Model, Tensor};

/// File number, and page number within that file.
pub(super) type Page = (u32, u64);

/// The bytes of one tensor that a query is about.
pub(super) struct Asked<'a> {
    /// Index of the tensor in its model.
    pub number: usize,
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

impl Asked<'_> {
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
pub(super) fn asked<'a>(model: &'a Model, part: &Part) -> Vec<Asked<'a>> {
    let mut question = Vec::new();
    for (number, tensor) in model.tensors.iter().enumerate() {
        let mut ranges = Vec::new();
        collect(tensor, part, &mut ranges);
        let pieces: Vec<Piece> = joined(ranges)
            .into_iter()
            .flat_map(|range| cut_into_experts(tensor, range))
            .collect();
        if !pieces.is_empty() {
            question.push(Asked {
                number,
                tensor,
                pieces,
            });
        }
    }
    question
}

/// Adds the bytes of this tensor that belong to the part.
fn collect(tensor: &Tensor, part: &Part, ranges: &mut Vec<Range<u64>>) {
    match part {
        Part::Everything => ranges.push(0..tensor.size_bytes),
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
        Part::Several(parts) => {
            for part in parts {
                collect(tensor, part, ranges);
            }
        }
    }
}

/// Merges ranges that overlap or touch.
fn joined(mut ranges: Vec<Range<u64>>) -> Vec<Range<u64>> {
    ranges.sort_unstable_by_key(|range| range.start);
    let mut joined: Vec<Range<u64>> = Vec::new();
    for range in ranges {
        match joined.last_mut() {
            Some(last) if range.start <= last.end => last.end = last.end.max(range.end),
            _ => joined.push(range),
        }
    }
    joined
}

fn cut_into_experts(tensor: &Tensor, range: Range<u64>) -> Vec<Piece> {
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
