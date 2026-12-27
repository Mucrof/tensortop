//! Positions of the tensors in the model files, and the byte ranges that a query is about.

use tt_model::{Model, PageSize, Piece, Reading};

use crate::numbers::{count, place};

/// Position and layout of one tensor.
#[derive(Debug)]
pub(crate) struct Place {
    /// Offset of the first byte. Offsets count through all files as if they were one, with each
    /// file starting on a page boundary.
    pub start: u64,
    pub size_bytes: u64,
    /// The pages that contain nothing but this tensor, as a byte range relative to its start.
    pub own_pages: (u64, u64),
    /// Page range of its file.
    pub file: (u32, u32),
    pub row_bytes: u64,
    /// Whether the engine reads it by row, judging by its name.
    pub has_rows: bool,
    /// Index of its expert set, and the number of experts in it. A tensor without a set counts as a
    /// single expert.
    pub set: Option<usize>,
    pub experts: u64,
    /// Size of one expert.
    pub slice_bytes: u64,
}

/// The experts that a layer chooses from. Each pass stores a bitmap with one bit per expert, for
/// all sets.
#[derive(Debug)]
pub(crate) struct Set {
    pub experts: u32,
    /// The range of words in that bitmap that belong to this set.
    pub words: (usize, usize),
}

#[derive(Debug)]
pub(crate) struct Places {
    pub page_bytes: u64,
    pub tensors: Vec<Place>,
    pub files: Vec<(u32, u32)>,
    pub sets: Vec<Set>,
    pub words: usize,
}

/// Limits that keep a corrupt recording from using up all memory, because some data is stored per
/// page and per expert. Real models stay far below them.
const MOST_BYTES: u64 = 1 << 50;
const MOST_PAGES: u32 = 1 << 31;
const MOST_EXPERTS: u32 = 1 << 20;

impl Places {
    /// `None` if the model is too large.
    pub(crate) fn new(model: &Model, page: PageSize) -> Option<Places> {
        if model.size_bytes() > MOST_BYTES {
            return None;
        }
        let page_bytes = page.bytes();
        let mut files = Vec::new();
        let mut pages = 0u32;
        for file in model.files() {
            let end = u32::try_from(file.size_bytes.div_ceil(page_bytes)).ok()?;
            let end = pages.checked_add(end).filter(|end| *end <= MOST_PAGES)?;
            files.push((pages, end));
            pages = end;
        }
        let mut sets = Vec::new();
        let (mut experts, mut words) = (0u32, 0);
        for set in model.expert_sets() {
            experts = experts.checked_add(set.experts)?;
            let end = words + place(set.experts.div_ceil(64));
            sets.push(Set {
                experts: set.experts,
                words: (words, end),
            });
            words = end;
        }
        if experts > MOST_EXPERTS {
            return None;
        }
        let of = |(_, tensor): (_, &tt_model::Tensor)| {
            let file = *files.get(place(tensor.range.file.0))?;
            let size_bytes = tensor.range.len_bytes();
            let own = page.filled(&tensor.range);
            let own_pages = match own.is_empty() {
                true => (0, 0),
                false => (
                    own.start * page_bytes - tensor.range.start,
                    own.end * page_bytes - tensor.range.start,
                ),
            };
            let rows = tensor.shape.iter().skip(1);
            let rows = rows.fold(1u64, |rows, length| rows.saturating_mul(*length));
            let set = tensor.expert_set.map(|set| place(set.0));
            let experts = set
                .and_then(|set| sets.get(set))
                .map_or(1, |set| set.experts);
            Some(Place {
                start: u64::from(file.0) * page_bytes + tensor.range.start,
                size_bytes,
                own_pages,
                file,
                row_bytes: size_bytes.checked_div(rows).unwrap_or(0),
                has_rows: matches!(
                    tensor.reading,
                    Reading::ByRow { .. } | Reading::ByRowAndWhole { .. }
                ),
                set,
                experts: u64::from(experts),
                slice_bytes: size_bytes.checked_div(u64::from(experts)).unwrap_or(0),
            })
        };
        let tensors = model.tensors().map(of).collect::<Option<Vec<Place>>>()?;
        Some(Places {
            page_bytes,
            tensors,
            files,
            sets,
            words,
        })
    }

    pub(crate) fn pages(&self) -> u32 {
        self.files.last().map_or(0, |(_, end)| *end)
    }

    /// Returns the range of pages that contain these bytes of a tensor.
    pub(crate) fn touched(&self, tensor: &Place, start: u64, end: u64) -> (u32, u32) {
        let page = |page: u64| u32::try_from(page).unwrap_or(tensor.file.1);
        (
            page((tensor.start + start) / self.page_bytes),
            page((tensor.start + end).div_ceil(self.page_bytes)),
        )
    }

    /// Returns the part of an expert bitmap that belongs to the set of this tensor. Empty if it has
    /// none.
    pub(crate) fn of_set<'a>(&self, tensor: &Place, seen: &'a [u64]) -> &'a [u64] {
        let set = tensor.set.and_then(|set| self.sets.get(set));
        set.and_then(|set| seen.get(set.words.0..set.words.1))
            .unwrap_or(&[])
    }
}

/// A contiguous byte range of a tensor, relative to its start.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(crate) struct Part {
    pub tensor: usize,
    pub start: u64,
    pub end: u64,
    /// First and last expert that these bytes belong to. Stored here because it's needed again for
    /// every pass, and division is slow.
    pub experts: (u64, u64),
}

/// The bytes that a query is about, as ranges that don't overlap.
#[derive(Debug)]
pub(crate) struct Asked(Vec<Part>);

/// The bytes of one tensor that a query is about.
#[derive(Clone, Copy, Debug)]
pub(crate) struct OfTensor<'a> {
    pub no: usize,
    pub place: &'a Place,
    pub parts: &'a [Part],
    pub bytes: u64,
}

impl OfTensor<'_> {
    pub(crate) fn is_whole(&self) -> bool {
        self.bytes == self.place.size_bytes
    }

    /// Whether the query is about the same experts in both tensors.
    pub(crate) fn has_experts_of(&self, other: &OfTensor) -> bool {
        let alike = |(one, other): (&Part, &Part)| one.experts == other.experts;
        self.place.set.is_some()
            && self.place.set == other.place.set
            && self.is_whole() == other.is_whole()
            && self.parts.len() == other.parts.len()
            && self.parts.iter().zip(other.parts).all(alike)
    }

    /// Returns the parts that are within the given byte range.
    pub(crate) fn within(&self, (start, end): (u64, u64)) -> impl Iterator<Item = (u64, u64)> {
        let parts = self.parts.iter();
        let both = parts.map(move |part| (part.start.max(start), part.end.min(end)));
        both.filter(|(start, end)| start < end)
    }
}

impl Asked {
    pub(crate) fn new(model: &Model, places: &Places, pieces: &[Piece]) -> Asked {
        let mut parts = Vec::with_capacity(pieces.len().max(4));
        let mut add = |tensor: usize, start: u64, end: u64, experts: (u64, u64)| {
            if start < end {
                parts.push(Part {
                    tensor,
                    start,
                    end,
                    experts,
                });
            }
        };
        for piece in pieces {
            match *piece {
                Piece::Tensor(no) => {
                    if let Some(of) = places.tensors.get(place(no.0)) {
                        add(place(no.0), 0, of.size_bytes, (0, of.experts - 1));
                    }
                }
                Piece::Expert { set, expert } => {
                    let set = model.expert_set(set).filter(|set| expert < set.experts);
                    let expert = u64::from(expert);
                    for tensor in set.into_iter().flat_map(|set| &set.tensors) {
                        let of = places.tensors.get(place(tensor.0));
                        let bytes = of.map_or(0, |of| of.slice_bytes);
                        let (start, end) = (bytes * expert, bytes * (expert + 1));
                        add(place(tensor.0), start, end, (expert, expert));
                    }
                }
                Piece::Slice { tensor, .. }
                | Piece::Rows { tensor, .. }
                | Piece::Bytes { tensor, .. } => {
                    let from = model.tensor(tensor).map_or(0, |of| of.range.start);
                    let of = places.tensors.get(place(tensor.0));
                    let expert = |byte: u64| of.map_or(0, |of| byte / of.slice_bytes.max(1));
                    for range in model.ranges(*piece) {
                        let (start, end) = (range.start - from, range.end - from);
                        let experts = (expert(start), expert(end.saturating_sub(1)));
                        add(place(tensor.0), start, end, experts);
                    }
                }
            }
        }
        let in_order = |two: &[Part]| {
            two[0].tensor < two[1].tensor
                || (two[0].tensor == two[1].tensor && two[0].end < two[1].start)
        };
        if !parts.windows(2).all(in_order) {
            parts.sort_unstable();
            parts.dedup_by(|next, last| {
                let joins = next.tensor == last.tensor && next.start <= last.end;
                if joins {
                    last.end = last.end.max(next.end);
                    last.experts.1 = last.experts.1.max(next.experts.1);
                }
                joins
            });
        }
        Asked(parts)
    }

    pub(crate) fn tensors<'a>(&'a self, places: &'a Places) -> impl Iterator<Item = OfTensor<'a>> {
        let of_one = self.0.chunk_by(|one, other| one.tensor == other.tensor);
        of_one.filter_map(|parts| {
            let no = parts.first()?.tensor;
            Some(OfTensor {
                no,
                place: places.tensors.get(no)?,
                parts,
                bytes: parts.iter().map(|part| part.end - part.start).sum(),
            })
        })
    }
}

/// Whether the bit of an expert is set.
pub(crate) fn has(seen: &[u64], expert: u64) -> bool {
    let word = usize::try_from(expert / 64)
        .ok()
        .and_then(|word| seen.get(word));
    word.is_some_and(|word| word >> (expert % 64) & 1 == 1)
}

/// Returns how many of the bytes belong to experts whose bit is set.
pub(crate) fn seen_bytes(tensor: &OfTensor, seen: &[u64]) -> u64 {
    let slice = tensor.place.slice_bytes;
    if slice == 0 {
        return 0;
    }
    let of_part = |part: &Part| {
        let (first, last) = part.experts;
        if first == last {
            return if has(seen, first) {
                part.end - part.start
            } else {
                0
            };
        }
        let mut bytes = ones(seen, first, last) * slice;
        if has(seen, first) {
            bytes -= part.start - first * slice;
        }
        if has(seen, last) {
            bytes -= (last + 1) * slice - part.end;
        }
        bytes
    };
    tensor.parts.iter().map(of_part).sum()
}

/// Returns how many of the bits from `first` to `last` are set.
fn ones(seen: &[u64], first: u64, last: u64) -> u64 {
    let of_word = |(word, bits): (u64, &u64)| {
        let mut bits = *bits;
        if word * 64 < first {
            bits &= u64::MAX.checked_shl(shift(first - word * 64)).unwrap_or(0);
        }
        if word * 64 + 63 > last {
            let more = word * 64 + 63 - last;
            bits &= u64::MAX.checked_shr(shift(more)).unwrap_or(0);
        }
        u64::from(bits.count_ones())
    };
    (0..).zip(seen).map(of_word).sum()
}

fn shift(bits: u64) -> u32 {
    u32::try_from(bits).unwrap_or(u32::MAX)
}

pub(crate) fn all_ones(seen: &[u64]) -> u64 {
    seen.iter().map(|word| u64::from(word.count_ones())).sum()
}

/// Calls `tell` with the byte ranges that belong to experts whose bit is set, in ascending order.
pub(crate) fn seen_parts(tensor: &OfTensor, seen: &[u64], mut tell: impl FnMut(u64, u64)) {
    let slice = tensor.place.slice_bytes;
    for part in tensor.parts {
        let (mut from, last) = part.experts;
        while let Some(first) = next(seen, from, true).filter(|first| *first <= last) {
            from = next(seen, first, false).unwrap_or(u64::MAX).min(last + 1);
            tell(
                (first * slice).max(part.start),
                (from * slice).min(part.end),
            );
        }
    }
}

/// Returns the first expert from `from` on whose bit is set, or whose bit isn't set if `with_bit`
/// is false.
fn next(seen: &[u64], from: u64, with_bit: bool) -> Option<u64> {
    let mut no = usize::try_from(from / 64).ok()?;
    let word = |no: usize| {
        seen.get(no)
            .map(|word| if with_bit { *word } else { !word })
    };
    let mut bits = word(no)? & (u64::MAX << (from % 64));
    while bits == 0 {
        no += 1;
        bits = word(no)?;
    }
    Some(count(no) * 64 + u64::from(bits.trailing_zeros()))
}
