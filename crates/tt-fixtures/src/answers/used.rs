//! What passes used, and what that takes in RAM.

use std::collections::BTreeSet;

use super::PAGE;
use super::asked::{Asked, Page, Piece};
use super::memory::Units;
use super::passes::Seen;
use crate::story::{Home, How};
use crate::{Used, Why};

/// What some passes used of one tensor, as far as a question is about it.
#[derive(Default)]
pub(super) struct Use<'a> {
    /// The pieces that were used.
    pub pieces: Vec<&'a Piece>,
    /// The size of the rows that were looked up. Nobody says which rows they were.
    pub rows_bytes: u64,
    /// The size of further experts that were used. Nobody saw which they were.
    pub unseen_bytes: u64,
    /// So many more bytes may have been used.
    pub perhaps_bytes: u64,
    pub why: Option<Why>,
}

impl Use<'_> {
    pub(super) fn bytes(&self) -> u64 {
        let pieces: u64 = self.pieces.iter().map(|piece| piece.size()).sum();
        pieces + self.rows_bytes + self.unseen_bytes
    }
}

/// What these passes used of a tensor, taken together. With a home, only what they read there.
pub(super) fn use_of<'a>(asked: &'a Asked, passes: &[Seen], home: Option<Home>) -> Use<'a> {
    let mut ways = Vec::new();
    let mut not_ended = false;
    for pass in passes {
        for read in &pass.list.reads {
            if read.tensor == asked.number && home.is_none_or(|home| home == read.home) {
                match pass.end {
                    Some(_) => ways.push((pass, read.how)),
                    None => not_ended = true,
                }
            }
        }
    }
    let mut used = if ways.iter().any(|(_, how)| *how == How::Whole) {
        Use {
            pieces: asked.pieces.iter().collect(),
            ..Use::default()
        }
    } else if ways.iter().any(|(_, how)| *how == How::Rows) {
        rows(asked, ways.iter().map(|(pass, _)| *pass))
    } else {
        experts(asked, ways.iter().map(|(pass, _)| *pass))
    };
    let rest_bytes = asked.bytes() - used.bytes();
    if not_ended && rest_bytes > 0 {
        used.perhaps_bytes = rest_bytes;
        used.why = Some(Why::NotEnded);
    }
    used
}

fn rows<'a, 'p>(asked: &'a Asked, passes: impl Iterator<Item = &'p Seen<'p>>) -> Use<'a> {
    let mut rows = 0;
    for end in passes.filter_map(|pass| pass.end) {
        let of_this = end.rows.iter().filter(|(table, _)| *table == asked.number);
        rows += of_this.map(|(_, rows)| rows).sum::<u64>();
    }
    // Nobody says whether a row came twice, so they count as if none did.
    let bytes = (rows * asked.tensor.row_bytes()).min(asked.bytes());
    if asked.is_whole() {
        Use {
            rows_bytes: bytes,
            ..Use::default()
        }
    } else {
        Use {
            perhaps_bytes: bytes,
            why: (bytes > 0).then_some(Why::RowsAreText),
            ..Use::default()
        }
    }
}

fn experts<'a, 'p>(asked: &'a Asked, passes: impl Iterator<Item = &'p Seen<'p>>) -> Use<'a> {
    let all = asked.tensor.experts.unwrap_or(0);
    let mut seen = BTreeSet::new();
    // How many experts were used by one pass whose numbers are not complete, at least. And how many
    // of all passes together were not seen, at most.
    let mut at_least = 0;
    let mut unseen = 0;
    let mut why = None;
    for pass in passes {
        let set = pass
            .list
            .sets
            .iter()
            .position(|set| set.tensors.contains(&asked.number));
        let Some((set, end)) = set.zip(pass.end) else {
            continue;
        };
        let chosen = &end.experts[set];
        seen.extend(chosen.seen.iter().copied());
        if let Some(reason) = &chosen.missing {
            // Every token uses the same number of experts, and different ones.
            let one_token = pass.list.sets[set].used_per_token;
            at_least = at_least.max(one_token);
            unseen += match pass.begin.tokens {
                1 if one_token > 0 => one_token - count(&chosen.seen),
                _ => all,
            };
            why = why.or(Some(reason.clone()));
        }
    }
    let (used, others): (Vec<&Piece>, Vec<&Piece>) = asked
        .pieces
        .iter()
        .partition(|piece| piece.expert.is_some_and(|expert| seen.contains(&expert)));
    let seen = count(&seen);
    let at_most = all.min(seen + unseen);
    let (unseen_bytes, perhaps_bytes) = if asked.is_whole() {
        let at_least = at_least.max(seen);
        let slice_bytes = asked.tensor.slice_bytes();
        (
            u64::from(at_least - seen) * slice_bytes,
            u64::from(at_most - at_least) * slice_bytes,
        )
    } else if at_most > seen {
        (0, others.iter().map(|piece| piece.size()).sum())
    } else {
        (0, 0)
    };
    Use {
        pieces: used,
        unseen_bytes,
        perhaps_bytes,
        why: why.filter(|_| perhaps_bytes > 0),
        rows_bytes: 0,
    }
}

fn count<'a>(experts: impl IntoIterator<Item = &'a u32>) -> u32 {
    experts.into_iter().map(|_| 1).sum()
}

/// What these passes used of everything that the question is about, taken together.
pub(super) fn used(question: &[Asked], passes: &[Seen]) -> Used {
    let uses: Vec<Use> = question
        .iter()
        .map(|asked| use_of(asked, passes, None))
        .collect();
    let bytes: u64 = uses.iter().map(Use::bytes).sum();
    let why = uses.iter().find_map(|used| used.why.clone());
    match why {
        None if bytes == 0 => Used::No,
        Some(why) if bytes == 0 => Used::Unknown(why),
        why => Used::Yes {
            bytes,
            at_least: why.is_some(),
        },
    }
}

/// The size of the units of the file that have a used byte in them. Of a tensor whose pages are only
/// counted, and outside of the file, the bytes themselves count. A tensor that is read in two places
/// counts at both.
pub(super) fn need(
    question: &[Asked],
    passes: &[Seen],
    units: &Units,
    is_counted: impl Fn(usize) -> bool,
) -> Option<u64> {
    if !units.are_told() {
        return None;
    }
    let homes = [
        Home::File,
        Home::Converted,
        Home::Copied,
        Home::Gpu,
        Home::Unknown,
    ];
    let mut units_used = BTreeSet::new();
    let mut bytes = 0;
    for asked in question {
        for home in homes {
            let used = use_of(asked, passes, Some(home));
            if home == Home::File && !is_counted(asked.number) {
                for piece in &used.pieces {
                    units_used.extend(
                        asked
                            .pages(piece)
                            .iter()
                            .map(|(page, _)| units.around(*page)),
                    );
                }
                // Nobody knows where these lie.
                bytes += used.unseen_bytes + used.rows_bytes;
            } else {
                bytes += used.bytes();
            }
        }
    }
    // A page can have changed its unit, and then it lies in two of them.
    let pages: BTreeSet<Page> = units_used
        .into_iter()
        .flat_map(|((file, first), pages)| (first..first + pages).map(move |page| (file, page)))
        .collect();
    Some(pages.iter().map(|_| PAGE).sum::<u64>() + bytes)
}
