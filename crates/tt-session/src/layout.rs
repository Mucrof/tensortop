//! Positions of the tensors in the model files, and the byte ranges that a query is about.

use tt_model::{Model, PageSize, Piece, ReadPattern};

use crate::numbers::{count, index};

/// Position and layout of one tensor.
#[derive(Debug)]
pub(crate) struct TensorLayout {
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
    /// Whether it contains the biases of experts. The engine's expert cache doesn't contain them.
    // ENGINE(llama.cpp b13710): src/llama-moe-cache.cpp llama_moe_cache_layer_experts
    pub is_bias: bool,
}

/// The experts that a layer chooses from. Each pass stores a bitmap with one bit per expert, for
/// all sets.
#[derive(Debug)]
pub(crate) struct SetLayout {
    pub experts: u32,
    /// The range of words in that bitmap that belong to this set.
    pub words: (usize, usize),
}

#[derive(Debug)]
pub(crate) struct ModelLayout {
    pub page_bytes: u64,
    pub tensors: Vec<TensorLayout>,
    pub files: Vec<(u32, u32)>,
    pub sets: Vec<SetLayout>,
    pub words: usize,
}

/// Limits that keep a corrupt recording from using up all memory, because some data is stored per
/// page and per expert. Real models stay far below them.
const MAX_BYTES: u64 = 1 << 50;
const MAX_PAGES: u32 = 1 << 31;
const MAX_EXPERTS: u32 = 1 << 20;
/// Maximum number of expert sets. Some lookups go through all of them. llama.cpp supports 512
/// layers, and a layer has up to four sets.
// ENGINE(llama.cpp b13710): src/llama-hparams.h LLAMA_MAX_LAYERS
const MAX_EXPERT_SETS: usize = 1 << 12;
/// Maximum number of experts in all tensors together. A report needs about 100 bytes for each of
/// them. This is enough for 512 layers that have four tensors with 1024 experts each.
// ENGINE(llama.cpp b13710): src/llama-hparams.h LLAMA_MAX_EXPERTS
const MAX_SLICES: u64 = 1 << 21;

impl ModelLayout {
    /// `None` if the model is too large.
    pub(crate) fn new(model: &Model, page: PageSize) -> Option<ModelLayout> {
        if model.size_bytes() > MAX_BYTES {
            return None;
        }
        let page_bytes = page.bytes();
        let mut files = Vec::new();
        let mut pages = 0u32;
        for file in model.files() {
            let end = u32::try_from(file.size_bytes.div_ceil(page_bytes)).ok()?;
            let end = pages.checked_add(end).filter(|end| *end <= MAX_PAGES)?;
            files.push((pages, end));
            pages = end;
        }
        let mut sets = Vec::new();
        let (mut experts, mut words) = (0u32, 0);
        for set in model.expert_sets() {
            experts = experts.checked_add(set.experts)?;
            let end = words + index(set.experts.div_ceil(64));
            sets.push(SetLayout {
                experts: set.experts,
                words: (words, end),
            });
            words = end;
        }
        if experts > MAX_EXPERTS || sets.len() > MAX_EXPERT_SETS {
            return None;
        }
        let layout = |(_, tensor): (_, &tt_model::Tensor)| {
            let file = *files.get(index(tensor.range.file.0))?;
            let size_bytes = tensor.range.len_bytes();
            let own = page.contained(&tensor.range);
            let own_pages = match own.is_empty() {
                true => (0, 0),
                false => (
                    own.start * page_bytes - tensor.range.start,
                    own.end * page_bytes - tensor.range.start,
                ),
            };
            let rows = tensor.shape.iter().skip(1);
            let rows = rows.fold(1u64, |rows, length| rows.saturating_mul(*length));
            let set = tensor.expert_set.map(|set| index(set.0));
            let experts = set
                .and_then(|set| sets.get(set))
                .map_or(1, |set| set.experts);
            Some(TensorLayout {
                start: u64::from(file.0) * page_bytes + tensor.range.start,
                size_bytes,
                own_pages,
                file,
                row_bytes: size_bytes.checked_div(rows).unwrap_or(0),
                has_rows: matches!(
                    tensor.read_pattern,
                    ReadPattern::ByRow { .. } | ReadPattern::ByRowAndWhole { .. }
                ),
                set,
                experts: u64::from(experts),
                slice_bytes: size_bytes.checked_div(u64::from(experts)).unwrap_or(0),
                is_bias: set.is_some() && tensor.name.ends_with(".bias"),
            })
        };
        let tensors = model
            .tensors()
            .map(layout)
            .collect::<Option<Vec<TensorLayout>>>()?;
        let slices: u64 = tensors.iter().map(|tensor| tensor.experts).sum();
        if slices > MAX_SLICES {
            return None;
        }
        Some(ModelLayout {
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
    pub(crate) fn pages_of(&self, tensor: &TensorLayout, start: u64, end: u64) -> (u32, u32) {
        let page = |page: u64| u32::try_from(page).unwrap_or(tensor.file.1);
        (
            page((tensor.start + start) / self.page_bytes),
            page((tensor.start + end).div_ceil(self.page_bytes)),
        )
    }

    /// Returns the part of an expert bitmap that belongs to the set of this tensor. Empty if it has
    /// none.
    pub(crate) fn set_bits<'a>(&self, tensor: &TensorLayout, experts: &'a [u64]) -> &'a [u64] {
        let set = tensor.set.and_then(|set| self.sets.get(set));
        set.and_then(|set| experts.get(set.words.0..set.words.1))
            .unwrap_or(&[])
    }

    /// Same as `set_bits`, but for a bitmap of the experts in the engine's expert cache. Empty if the
    /// cache doesn't contain this tensor.
    pub(crate) fn cached_bits<'a>(&self, tensor: &TensorLayout, cached: &'a [u64]) -> &'a [u64] {
        match tensor.is_bias {
            true => &[],
            false => self.set_bits(tensor, cached),
        }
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
pub(crate) struct Query(Vec<Part>);

/// The bytes of one tensor that a query is about.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TensorQuery<'a> {
    pub index: usize,
    pub layout: &'a TensorLayout,
    pub parts: &'a [Part],
    pub bytes: u64,
}

impl TensorQuery<'_> {
    pub(crate) fn is_whole(&self) -> bool {
        self.bytes == self.layout.size_bytes
    }

    /// Whether the query is about the same experts in both tensors.
    pub(crate) fn has_same_experts(&self, other: &TensorQuery) -> bool {
        let alike = |(one, other): (&Part, &Part)| one.experts == other.experts;
        self.layout.set.is_some()
            && self.layout.set == other.layout.set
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

impl Query {
    pub(crate) fn new(model: &Model, layout: &ModelLayout, pieces: &[Piece]) -> Query {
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
                Piece::Tensor(id) => {
                    if let Some(layout) = layout.tensors.get(index(id.0)) {
                        add(index(id.0), 0, layout.size_bytes, (0, layout.experts - 1));
                    }
                }
                Piece::Expert { set, expert } => {
                    let set = model.expert_set(set).filter(|set| expert < set.experts);
                    let expert = u64::from(expert);
                    for tensor in set.into_iter().flat_map(|set| &set.tensors) {
                        let layout = layout.tensors.get(index(tensor.0));
                        let bytes = layout.map_or(0, |layout| layout.slice_bytes);
                        let (start, end) = (bytes * expert, bytes * (expert + 1));
                        add(index(tensor.0), start, end, (expert, expert));
                    }
                }
                Piece::Slice { tensor, .. }
                | Piece::Rows { tensor, .. }
                | Piece::Bytes { tensor, .. } => {
                    let from = model.tensor(tensor).map_or(0, |tensor| tensor.range.start);
                    let layout = layout.tensors.get(index(tensor.0));
                    let expert =
                        |byte: u64| layout.map_or(0, |layout| byte / layout.slice_bytes.max(1));
                    for range in model.ranges(*piece) {
                        let (start, end) = (range.start - from, range.end - from);
                        let experts = (expert(start), expert(end.saturating_sub(1)));
                        add(index(tensor.0), start, end, experts);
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
                let is_adjacent = next.tensor == last.tensor && next.start <= last.end;
                if is_adjacent {
                    last.end = last.end.max(next.end);
                    last.experts.1 = last.experts.1.max(next.experts.1);
                }
                is_adjacent
            });
        }
        Query(parts)
    }

    /// Returns a query without the bytes in the engine's expert cache, and the number of these bytes.
    /// `cached` has one bit for each expert of the model. `None` if none of the bytes are in the cache.
    pub(crate) fn without_cached(
        &self,
        layout: &ModelLayout,
        cached: &[u64],
    ) -> Option<(Query, u64)> {
        let cached = |tensor: &TensorQuery| layout.cached_bits(tensor.layout, cached);
        let bytes = |tensor: TensorQuery| expert_bytes(&tensor, cached(&tensor));
        let cached_bytes = self.tensors(layout).map(bytes).sum();
        if cached_bytes == 0 {
            return None;
        }
        let mut parts = Vec::with_capacity(self.0.len());
        for tensor in self.tensors(layout) {
            let uncached: Vec<u64> = cached(&tensor).iter().map(|word| !word).collect();
            if uncached.is_empty() {
                parts.extend_from_slice(tensor.parts);
                continue;
            }
            let slice = tensor.layout.slice_bytes.max(1);
            for_each_expert_range(&tensor, &uncached, |start, end| {
                parts.push(Part {
                    tensor: tensor.index,
                    start,
                    end,
                    experts: (start / slice, (end - 1) / slice),
                });
            });
        }
        Some((Query(parts), cached_bytes))
    }

    pub(crate) fn tensors<'a>(
        &'a self,
        layout: &'a ModelLayout,
    ) -> impl Iterator<Item = TensorQuery<'a>> {
        let by_tensor = self.0.chunk_by(|one, other| one.tensor == other.tensor);
        by_tensor.filter_map(|parts| {
            let index = parts.first()?.tensor;
            Some(TensorQuery {
                index,
                layout: layout.tensors.get(index)?,
                parts,
                bytes: parts.iter().map(|part| part.end - part.start).sum(),
            })
        })
    }
}

/// Whether the bit of an expert is set.
pub(crate) fn has_expert(experts: &[u64], expert: u64) -> bool {
    let word = usize::try_from(expert / 64)
        .ok()
        .and_then(|word| experts.get(word));
    word.is_some_and(|word| word >> (expert % 64) & 1 == 1)
}

/// Returns how many of the bytes belong to experts whose bit is set.
pub(crate) fn expert_bytes(tensor: &TensorQuery, experts: &[u64]) -> u64 {
    let slice = tensor.layout.slice_bytes;
    if slice == 0 {
        return 0;
    }
    let part_bytes = |part: &Part| {
        let (first, last) = part.experts;
        if first == last {
            return if has_expert(experts, first) {
                part.end - part.start
            } else {
                0
            };
        }
        let mut bytes = count_ones(experts, first, last) * slice;
        if has_expert(experts, first) {
            bytes -= part.start - first * slice;
        }
        if has_expert(experts, last) {
            bytes -= (last + 1) * slice - part.end;
        }
        bytes
    };
    tensor.parts.iter().map(part_bytes).sum()
}

/// Returns how many of the bits from `first` to `last` are set.
fn count_ones(experts: &[u64], first: u64, last: u64) -> u64 {
    let ones_in_word = |(word, bits): (u64, &u64)| {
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
    (0..).zip(experts).map(ones_in_word).sum()
}

fn shift(bits: u64) -> u32 {
    u32::try_from(bits).unwrap_or(u32::MAX)
}

pub(crate) fn total_ones(experts: &[u64]) -> u64 {
    experts
        .iter()
        .map(|word| u64::from(word.count_ones()))
        .sum()
}

/// Calls `visit` with the byte ranges that belong to experts whose bit is set, in ascending order.
pub(crate) fn for_each_expert_range(
    tensor: &TensorQuery,
    experts: &[u64],
    mut visit: impl FnMut(u64, u64),
) {
    let slice = tensor.layout.slice_bytes;
    for part in tensor.parts {
        let (mut from, last) = part.experts;
        while let Some(first) = next_expert(experts, from, true).filter(|first| *first <= last) {
            from = next_expert(experts, first, false)
                .unwrap_or(u64::MAX)
                .min(last + 1);
            visit(
                (first * slice).max(part.start),
                (from * slice).min(part.end),
            );
        }
    }
}

/// Returns the first expert from `from` on whose bit is set, or whose bit isn't set if `with_bit`
/// is false.
fn next_expert(experts: &[u64], from: u64, with_bit: bool) -> Option<u64> {
    let mut index = usize::try_from(from / 64).ok()?;
    let word = |index: usize| {
        experts
            .get(index)
            .map(|word| if with_bit { *word } else { !word })
    };
    let mut bits = word(index)? & (u64::MAX << (from % 64));
    while bits == 0 {
        index += 1;
        bits = word(index)?;
    }
    Some(count(index) * 64 + u64::from(bits.trailing_zeros()))
}
