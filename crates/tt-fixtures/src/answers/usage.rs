//! What passes used, and how much RAM is needed to keep it resident.

use std::collections::BTreeSet;

use super::PAGE;
use super::memory::FolioOrders;
use super::passes::RecordedPass;
use super::query::{Page, Piece, TensorQuery};
use crate::event::{Access, Location};
use crate::{ExpectedUsage, UnknownReason};

/// What some passes used of the bytes of one tensor that a query is about.
#[derive(Default)]
pub(super) struct CombinedUsage<'a> {
    /// Pieces that were used.
    pub pieces: Vec<&'a Piece>,
    /// Size of the rows that were looked up. It isn't reported which rows these were.
    pub rows_bytes: u64,
    /// Size of other experts that were used, but whose numbers are unknown.
    pub unobserved_bytes: u64,
    /// Maximum number of bytes that may have been used in addition to these.
    pub possible_bytes: u64,
    pub reason: Option<UnknownReason>,
}

impl CombinedUsage<'_> {
    pub(super) fn bytes(&self) -> u64 {
        let pieces: u64 = self.pieces.iter().map(|piece| piece.size()).sum();
        pieces + self.rows_bytes + self.unobserved_bytes
    }
}

/// What these passes used of a tensor in total. If `location` is set, only reads from that location
/// count.
pub(super) fn combined_usage<'a>(
    query: &'a TensorQuery,
    passes: &[RecordedPass],
    location: Option<Location>,
) -> CombinedUsage<'a> {
    let mut ways = Vec::new();
    let mut not_ended = false;
    for pass in passes {
        for read in &pass.graph.reads {
            if read.tensor == query.index
                && location.is_none_or(|location| location == read.location)
            {
                match pass.end {
                    Some(_) => ways.push((pass, read.access)),
                    None => not_ended = true,
                }
            }
        }
    }
    let mut used = if ways.iter().any(|(_, access)| *access == Access::Whole) {
        CombinedUsage {
            pieces: query.pieces.iter().collect(),
            ..CombinedUsage::default()
        }
    } else if ways.iter().any(|(_, access)| *access == Access::Rows) {
        rows(query, ways.iter().map(|(pass, _)| *pass))
    } else {
        experts(query, ways.iter().map(|(pass, _)| *pass))
    };
    let rest_bytes = query.bytes() - used.bytes();
    if not_ended && rest_bytes > 0 {
        used.possible_bytes = rest_bytes;
        used.reason = Some(UnknownReason::NotEnded);
    }
    used
}

fn rows<'a, 'p>(
    query: &'a TensorQuery,
    passes: impl Iterator<Item = &'p RecordedPass<'p>>,
) -> CombinedUsage<'a> {
    let mut rows = 0;
    for end in passes.filter_map(|pass| pass.end) {
        let lookups = end.rows.iter().filter(|(table, _)| *table == query.index);
        rows += lookups.map(|(_, rows)| rows).sum::<u64>();
    }
    // It isn't reported whether a row was looked up twice, so assume that all of them are distinct.
    let bytes = (rows * query.tensor.row_bytes()).min(query.bytes());
    if query.is_whole() {
        CombinedUsage {
            rows_bytes: bytes,
            ..CombinedUsage::default()
        }
    } else {
        CombinedUsage {
            possible_bytes: bytes,
            reason: (bytes > 0).then_some(UnknownReason::RowsRevealText),
            ..CombinedUsage::default()
        }
    }
}

fn experts<'a, 'p>(
    query: &'a TensorQuery,
    passes: impl Iterator<Item = &'p RecordedPass<'p>>,
) -> CombinedUsage<'a> {
    let all = query.tensor.experts.unwrap_or(0);
    let mut used_experts = BTreeSet::new();
    // For passes with incomplete expert numbers: the minimum number of experts that one of them
    // used, and the maximum number that is missing in all of them together.
    let mut at_least = 0;
    let mut unseen = 0;
    let mut cause = None;
    for pass in passes {
        let set = pass
            .graph
            .selections
            .iter()
            .position(|set| set.tensors.contains(&query.index));
        let Some((set, end)) = set.zip(pass.end) else {
            continue;
        };
        let experts = &end.experts[set];
        used_experts.extend(experts.experts.iter().copied());
        if let Some(reason) = &experts.incomplete {
            // Every token uses the same number of distinct experts.
            let one_token = pass.graph.selections[set].used_per_token;
            at_least = at_least.max(one_token);
            unseen += match pass.begin.tokens {
                1 if one_token > 0 => one_token - count(&experts.experts),
                _ => all,
            };
            cause = cause.or(Some(reason.clone()));
        }
    }
    let (used, others): (Vec<&Piece>, Vec<&Piece>) = query.pieces.iter().partition(|piece| {
        piece
            .expert
            .is_some_and(|expert| used_experts.contains(&expert))
    });
    let experts = count(&used_experts);
    let at_most = all.min(experts + unseen);
    let (unobserved_bytes, possible_bytes) = if query.is_whole() {
        let at_least = at_least.max(experts);
        let slice_bytes = query.tensor.slice_bytes();
        (
            u64::from(at_least - experts) * slice_bytes,
            u64::from(at_most - at_least) * slice_bytes,
        )
    } else if at_most > experts {
        (0, others.iter().map(|piece| piece.size()).sum())
    } else {
        (0, 0)
    };
    CombinedUsage {
        pieces: used,
        unobserved_bytes,
        possible_bytes,
        reason: cause.filter(|_| possible_bytes > 0),
        rows_bytes: 0,
    }
}

fn count<'a>(experts: impl IntoIterator<Item = &'a u32>) -> u32 {
    experts.into_iter().map(|_| 1).sum()
}

/// What these passes used in total of everything that the query is about.
pub(super) fn usage(queries: &[TensorQuery], passes: &[RecordedPass]) -> ExpectedUsage {
    let uses: Vec<CombinedUsage> = queries
        .iter()
        .map(|query| combined_usage(query, passes, None))
        .collect();
    let bytes: u64 = uses.iter().map(CombinedUsage::bytes).sum();
    let reason = uses.iter().find_map(|used| used.reason.clone());
    match reason {
        None if bytes == 0 => ExpectedUsage::No,
        Some(reason) if bytes == 0 => ExpectedUsage::Unknown(reason),
        reason => ExpectedUsage::Yes {
            bytes,
            at_least: reason.is_some(),
        },
    }
}

/// Size of the folios of the file that contain used bytes. For locations outside the file, and for
/// tensors whose pages are only reported as a total, just the used bytes count. A tensor that is
/// read from two locations counts for both. GPU memory doesn't count.
pub(super) fn needed_ram(
    queries: &[TensorQuery],
    passes: &[RecordedPass],
    folios: &FolioOrders,
    is_counted: impl Fn(usize) -> bool,
) -> Option<u64> {
    if !folios.any_known() {
        return None;
    }
    let locations = [
        Location::File,
        Location::Repacked,
        Location::Copied,
        Location::Unknown,
    ];
    let mut units_used = BTreeSet::new();
    let mut bytes = 0;
    for query in queries {
        for location in locations {
            let used = combined_usage(query, passes, Some(location));
            if location == Location::File && !is_counted(query.index) {
                for piece in &used.pieces {
                    units_used.extend(
                        query
                            .pages(piece)
                            .iter()
                            .map(|(page, _)| folios.folio_of(*page)),
                    );
                }
                // It's unknown in which folios these are.
                bytes += used.unobserved_bytes + used.rows_bytes;
            } else {
                bytes += used.bytes();
            }
        }
    }
    // If the folio size of a page has changed, the page can be in two of these folios. It counts
    // once.
    let pages: BTreeSet<Page> = units_used
        .into_iter()
        .flat_map(|((file, first), pages)| (first..first + pages).map(move |page| (file, page)))
        .collect();
    Some(pages.iter().map(|_| PAGE).sum::<u64>() + bytes)
}
