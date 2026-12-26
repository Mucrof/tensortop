//! Which pages of a model's files are in RAM, now and after earlier lines.
//!
//! The pages of all files are counted through, and cut into blocks. Every block has its own list of
//! changes. A list begins with the whole state of the block, and a new one is begun after some
//! changes, so that no question has to go back far.

use std::collections::{BTreeMap, VecDeque};

use crate::numbers::place;
use crate::past::Line;

/// Pages that lie side by side, up to, but not including, `end`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Pages {
    pub first: u32,
    pub end: u32,
    /// The kernel keeps them in units of two to the power of this many pages.
    pub unit: u8,
}

/// The same pages in ascending order, each once. When two runs name a page, the later one counts.
pub(crate) fn in_order(mut runs: Vec<Pages>) -> Vec<Pages> {
    runs.retain(|run| run.first < run.end);
    if runs.windows(2).all(|two| two[0].end <= two[1].first) {
        return runs;
    }
    let mut ends: BTreeMap<u32, (u32, u8)> = BTreeMap::new();
    for run in runs {
        // What stands there already keeps only the pages before and behind the new run.
        if let Some((first, (end, unit))) = ends.range(..run.first).next_back().map(copied)
            && end > run.first
        {
            ends.insert(first, (run.first, unit));
            if end > run.end {
                ends.insert(run.end, (end, unit));
            }
        }
        while let Some((first, (end, unit))) = ends.range(run.first..run.end).next().map(copied) {
            ends.remove(&first);
            if end > run.end {
                ends.insert(run.end, (end, unit));
            }
        }
        ends.insert(run.first, (run.end, run.unit));
    }
    let run = |(first, (end, unit))| Pages { first, end, unit };
    ends.into_iter().map(run).collect()
}

fn copied<K: Copy, V: Copy>((key, value): (&K, &V)) -> (K, V) {
    (*key, *value)
}

/// What is known about a page.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub(crate) struct State {
    pub in_ram: bool,
    /// As it was last seen.
    pub unit: u8,
}

/// Pages of a block, counted from its start, that have the same state from a line on.
#[derive(Clone, Copy, Debug)]
struct Change {
    line: Line,
    first: u16,
    last: u16,
    state: State,
}

/// Some changes, one after the other. The first ones give the state of the whole block.
#[derive(Debug)]
struct Part {
    changes: Vec<Change>,
    /// So many changes find room before the next part begins.
    most: usize,
}

/// A small block, so that few changes meet in one, and not too many blocks in a large model.
const LEAST_PAGES: u32 = 512;
const MOST_BLOCKS: u32 = 65_536;
/// Fewer would write the state of a block too often, and more would make a question slow.
const LEAST_CHANGES: usize = 16;
const MOST_CHANGES: usize = 1_024;

#[derive(Debug)]
pub(crate) struct Ram {
    /// A block has two to the power of this many pages.
    shift: u32,
    blocks: Vec<VecDeque<Part>>,
    bytes: usize,
}

impl Ram {
    pub(crate) fn new(pages: u32) -> Ram {
        let block = (pages / MOST_BLOCKS + 1)
            .next_power_of_two()
            .max(LEAST_PAGES);
        let shift = block.trailing_zeros();
        let blocks = pages.div_ceil(block);
        Ram {
            shift,
            blocks: (0..blocks).map(|_| VecDeque::new()).collect(),
            bytes: 0,
        }
    }

    /// The memory that the changes take.
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }

    /// Tells the state of these pages after a line, run by run in ascending order.
    pub(crate) fn each(&self, line: Line, first: u32, end: u32, mut tell: impl FnMut(Pages, bool)) {
        let mut from = first;
        while from < end {
            let block = from >> self.shift;
            let start = block << self.shift;
            let last = (end - 1).min(start | self.within());
            let mut told = |first: u16, last: u16, state: State| {
                let run = Pages {
                    first: start + u32::from(first),
                    end: start + u32::from(last) + 1,
                    unit: state.unit,
                };
                tell(run, state.in_ram);
            };
            let changes = self
                .blocks
                .get(place(block))
                .map_or(&[][..], |parts| at(parts, line));
            paint(
                changes,
                offset(from - start),
                offset(last - start),
                &mut told,
            );
            match last.checked_add(1) {
                Some(next) => from = next,
                None => return,
            }
        }
    }

    /// Takes in pages that came into RAM or left it. Tells every block of which a part is over.
    pub(crate) fn change(
        &mut self,
        line: Line,
        runs: &[Pages],
        in_ram: bool,
        mut over: impl FnMut(u32),
    ) {
        for run in runs {
            let state = State {
                in_ram,
                unit: run.unit,
            };
            let mut from = run.first;
            while from < run.end {
                let block = from >> self.shift;
                let start = block << self.shift;
                let last = (run.end - 1).min(start | self.within());
                let change = Change {
                    line,
                    first: offset(from - start),
                    last: offset(last - start),
                    state,
                };
                if self.add(block, change) {
                    over(block);
                }
                match last.checked_add(1) {
                    Some(next) => from = next,
                    None => return,
                }
            }
        }
    }

    /// Takes in all pages that are in RAM. The others are not, and keep the size of their unit.
    pub(crate) fn look(&mut self, line: Line, in_ram: &[Pages], mut over: impl FnMut(u32)) {
        let mut rest = in_ram;
        for block in (0..).take(self.blocks.len()) {
            let start = block << self.shift;
            let last = start | self.within();
            let of_block = rest.partition_point(|run| run.first <= last);
            let listed = &rest[..of_block];
            // The last run can go on in the next block.
            let done = rest.partition_point(|run| run.end - 1 <= last);
            rest = &rest[done..];
            let old = self.state(block);
            if old.is_empty() && listed.is_empty() {
                continue;
            }
            let mut new: Vec<Change> = Vec::new();
            for change in &old {
                let unit = change.state.unit;
                new.push(Change {
                    line,
                    state: State {
                        in_ram: false,
                        unit,
                    },
                    ..*change
                });
            }
            for run in listed {
                new.push(Change {
                    line,
                    first: offset(run.first.max(start) - start),
                    last: offset((run.end - 1).min(last) - start),
                    state: State {
                        in_ram: true,
                        unit: run.unit,
                    },
                });
            }
            let new = joined(&new, line, offset(self.within()));
            let same = |(old, new): (&Change, &Change)| {
                (old.first, old.last, old.state) == (new.first, new.last, new.state)
            };
            if old.len() == new.len() && old.iter().zip(&new).all(same) {
                continue;
            }
            if self.begin_part(block, new) {
                over(block);
            }
        }
    }

    /// Forgets the oldest part of a block.
    pub(crate) fn forget_part(&mut self, block: u32) {
        let parts = self.blocks.get_mut(place(block));
        if let Some(part) = parts.and_then(VecDeque::pop_front) {
            self.bytes = self.bytes.saturating_sub(part.bytes());
        }
    }

    /// The last page of a block, counted from its start.
    fn within(&self) -> u32 {
        (1 << self.shift) - 1
    }

    /// The runs of a block as they are now, in ascending order. Empty when nothing was ever told.
    fn state(&self, block: u32) -> Vec<Change> {
        let parts = &self.blocks[place(block)];
        parts.back().map_or(Vec::new(), |part| {
            joined(&part.changes, Line::MAX, offset(self.within()))
        })
    }

    /// Whether an older part stays behind a new one.
    fn add(&mut self, block: u32, change: Change) -> bool {
        let last = offset(self.within());
        let Some(parts) = self.blocks.get_mut(place(block)) else {
            return false;
        };
        if let Some(part) = parts.back_mut()
            && part.changes.len() < part.most
        {
            if part.changes.len() == part.changes.capacity() {
                let more = part.changes.len().max(4);
                let before = part.bytes();
                part.changes
                    .reserve_exact(more.min(part.most - part.changes.len()));
                self.bytes += part.bytes() - before;
            }
            part.changes.push(change);
            return false;
        }
        // The new part begins with the state after this change.
        let mut changes = match parts.back() {
            Some(part) => part.changes.clone(),
            None => Vec::new(),
        };
        changes.push(change);
        let state = joined(&changes, change.line, last);
        self.begin_part(block, state)
    }

    /// Whether an older part stays behind the new one.
    fn begin_part(&mut self, block: u32, mut state: Vec<Change>) -> bool {
        // They are read from the last one on, and then every one of them goes on where the one
        // before it ended.
        state.reverse();
        state.shrink_to_fit();
        let part = Part {
            most: state.len() + state.len().clamp(LEAST_CHANGES, MOST_CHANGES),
            changes: state,
        };
        self.bytes += part.bytes();
        let parts = &mut self.blocks[place(block)];
        parts.push_back(part);
        parts.len() > 1
    }

    /// The memory of all changes, counted again.
    #[cfg(test)]
    pub(crate) fn counted(&self) -> usize {
        self.blocks.iter().flatten().map(Part::bytes).sum()
    }
}

impl Part {
    fn bytes(&self) -> usize {
        size_of::<Part>() + self.changes.capacity() * size_of::<Change>()
    }
}

/// The changes of a block that count for a line.
fn at(parts: &VecDeque<Part>, line: Line) -> &[Change] {
    let begins = |part: &Part| {
        part.changes
            .first()
            .is_some_and(|change| change.line <= line)
    };
    let part = match parts.back() {
        Some(newest) if begins(newest) => newest,
        _ => {
            let later = parts.partition_point(begins);
            let Some(part) = later.checked_sub(1).and_then(|no| parts.get(no)) else {
                return &[];
            };
            part
        }
    };
    let later = match part.changes.last() {
        Some(newest) if newest.line <= line => part.changes.len(),
        _ => part.changes.partition_point(|change| change.line <= line),
    };
    &part.changes[..later]
}

/// Tells the state of these pages in ascending order. A later change lies over an earlier one.
fn paint(
    mut changes: &[Change],
    mut first: u16,
    last: u16,
    tell: &mut impl FnMut(u16, u16, State),
) {
    while let Some((change, before)) = changes.split_last() {
        changes = before;
        if change.last < first || last < change.first {
            continue;
        }
        if first < change.first {
            // A part has a limited number of changes, so this does not go deep.
            paint(before, first, change.first - 1, tell);
        }
        tell(first.max(change.first), last.min(change.last), change.state);
        if last <= change.last {
            return;
        }
        first = change.last + 1;
    }
    tell(first, last, State::default());
}

/// The state after all of these changes, as few runs in ascending order.
fn joined(changes: &[Change], line: Line, last: u16) -> Vec<Change> {
    let mut runs: Vec<Change> = Vec::new();
    paint(
        changes,
        0,
        last,
        &mut |first, last, state| match runs.last_mut() {
            Some(before) if before.state == state => before.last = last,
            _ => runs.push(Change {
                line,
                first,
                last,
                state,
            }),
        },
    );
    runs
}

fn offset(page: u32) -> u16 {
    u16::try_from(page).unwrap_or(u16::MAX)
}

/// How many bytes of `start..end` lie in these runs, which stand in ascending order.
pub(crate) fn bytes_in(runs: &[(u32, u32)], page_bytes: u64, start: u64, end: u64) -> u64 {
    let from = runs.partition_point(|(_, last)| u64::from(*last) * page_bytes <= start);
    let mut bytes = 0;
    for (first, last) in &runs[from..] {
        let first = (u64::from(*first) * page_bytes).max(start);
        if first >= end {
            break;
        }
        bytes += (u64::from(*last) * page_bytes).min(end) - first;
    }
    bytes
}

/// How many pages these runs have, each counted once.
pub(crate) fn pages_in(mut runs: Vec<(u32, u32)>) -> u64 {
    runs.sort_unstable();
    let (mut pages, mut done) = (0, 0);
    for (first, end) in runs {
        let first = first.max(done);
        pages += u64::from(end.saturating_sub(first));
        done = done.max(end);
    }
    pages
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(first: u32, end: u32, unit: u8) -> Pages {
        Pages { first, end, unit }
    }

    fn states(ram: &Ram, line: Line, first: u32, end: u32) -> Vec<(u32, u32, u8, bool)> {
        let mut told = Vec::new();
        ram.each(line, first, end, |pages, in_ram| {
            told.push((pages.first, pages.end, pages.unit, in_ram));
        });
        told
    }

    #[test]
    fn a_later_run_wins_where_two_name_a_page() {
        let runs = vec![
            run(5, 9, 1),
            run(0, 6, 2),
            run(3, 4, 3),
            run(9, 9, 7),
            run(8, 12, 0),
        ];
        let wanted = vec![
            run(0, 3, 2),
            run(3, 4, 3),
            run(4, 6, 2),
            run(6, 8, 1),
            run(8, 12, 0),
        ];
        assert_eq!(in_order(runs), wanted);
    }

    #[test]
    fn the_past_stays_as_it_was_when_pages_come_and_go() {
        let mut ram = Ram::new(2_000);
        ram.look(1, &[run(100, 700, 0)], |_| {});
        ram.change(2, &[run(300, 600, 2)], false, |_| {});
        ram.change(3, &[run(400, 401, 0)], true, |_| {});
        let first = [
            (0, 100, 0, false),
            (100, 512, 0, true),
            (512, 700, 0, true),
            (700, 800, 0, false),
        ];
        assert_eq!(states(&ram, 1, 0, 800), first);
        assert_eq!(
            states(&ram, 2, 299, 301),
            [(299, 300, 0, true), (300, 301, 2, false)]
        );
        assert_eq!(
            states(&ram, 9, 399, 402),
            [
                (399, 400, 2, false),
                (400, 401, 0, true),
                (401, 402, 2, false)
            ]
        );
        assert_eq!(states(&ram, 0, 100, 101), [(100, 101, 0, false)]);
    }

    /// The same changes with a state that is written out page by page.
    #[test]
    fn many_changes_give_the_state_that_a_simple_list_has() {
        let mut ram = Ram::new(1_500);
        let mut simple = vec![State::default(); 1_500];
        let mut then = Vec::new();
        let mut number = 7u32;
        let mut next = |most: u32| {
            number = number.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (number >> 8) % most
        };
        for line in 1..=600 {
            let first = next(1_500);
            let pages = run(
                first,
                (first + 1 + next(300)).min(1_500),
                u8::try_from(next(4)).unwrap(),
            );
            let looks = next(50) == 0;
            let in_ram = looks || next(2) == 0;
            if looks {
                simple.iter_mut().for_each(|state| state.in_ram = false);
                ram.look(line, &[pages], |_| {});
            } else {
                ram.change(line, &[pages], in_ram, |_| {});
            }
            for page in pages.first..pages.end {
                simple[place(page)] = State {
                    in_ram,
                    unit: pages.unit,
                };
            }
            then.push(simple.clone());
        }
        for (line, simple) in (1..).zip(&then) {
            let mut pages = 0;
            ram.each(line, 0, 1_500, |run, in_ram| {
                for page in run.first..run.end {
                    assert_eq!(
                        simple[place(page)],
                        State {
                            in_ram,
                            unit: run.unit
                        },
                        "page {page} after line {line}"
                    );
                    pages += 1;
                }
            });
            assert_eq!(pages, 1_500);
        }
        assert_eq!(ram.bytes(), ram.counted());
    }
}
