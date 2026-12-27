//! Checks that the synthetic recordings are possible. Expected answers for a sequence of events
//! that can't occur would prove nothing.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use super::stories;
use crate::story::{Begin, Disk, End, Event, Home, How, List, Model, Ram, Run, Tensor};
use crate::{MadeState, Why};

const PAGE: u64 = 4096;
/// Smallest amount that can be read from a disk.
const BLOCK: u64 = 512;

/// File number, and page number within that file.
type Page = (u32, u64);

/// Pages that are already in RAM when a line says that they were read. This is only possible if
/// they were evicted and read again within the same interval.
fn read_again(label: &str) -> Vec<Page> {
    match label {
        "passes" => vec![(0, 7)],
        _ => Vec::new(),
    }
}

#[test]
fn synthetic_recordings_are_possible() {
    for story in stories() {
        let mut so_far = SoFar {
            tells_text: story.head.sources.contains(&("text", MadeState::Working)),
            ..SoFar::default()
        };
        for (place, event) in story.events.iter().enumerate() {
            // Line 1 is the header.
            let line = place + 2;
            if let Err(why) = so_far.apply(event) {
                panic!("{}, line {line}: {why}", story.label);
            }
        }
        if let Err(why) = so_far.finish() {
            panic!("{}: {why}", story.label);
        }
        assert_eq!(so_far.again, read_again(story.label), "{}", story.label);
    }
}

#[derive(Default)]
struct SoFar<'a> {
    /// Whether the text source is on.
    tells_text: bool,
    at: u64,
    /// CPU time, and bytes read from disk.
    counters: [u64; 2],
    models: BTreeMap<u32, &'a Model>,
    /// Models that are being loaded, and models that were unloaded.
    loading: BTreeSet<u32>,
    gone: BTreeSet<u32>,
    lists: BTreeMap<u32, &'a List>,
    /// Tensors of each model that are known to have a copy.
    copies: BTreeSet<(u32, usize)>,
    /// What is in RAM of each model: the listed pages, and the number of bytes for tensors whose
    /// pages are hidden.
    memory: BTreeMap<u32, (BTreeSet<Page>, BTreeMap<usize, u64>)>,
    begun: BTreeMap<u64, &'a Begin>,
    ended: BTreeMap<u64, &'a End>,
    /// Tensors of each model whose pages the last snapshot only reported as a total.
    counted: BTreeMap<u32, BTreeSet<usize>>,
    /// Pages that were in RAM when a pass began, or that were read while it ran. A pass has no
    /// entry if its interval wasn't reported.
    there: BTreeMap<u64, BTreeSet<Page>>,
    /// Tensors whose pages were only reported as a total during a pass.
    unsure: BTreeMap<u64, BTreeSet<usize>>,
    /// Pages that were read although they were already in RAM.
    again: Vec<Page>,
    over: bool,
}

fn ensure(is_so: bool, why: &str) -> Result<(), String> {
    match is_so {
        true => Ok(()),
        false => Err(why.to_owned()),
    }
}

impl<'a> SoFar<'a> {
    fn apply(&mut self, event: &'a Event) -> Result<(), String> {
        ensure(!self.over, "an event after the engine has exited")?;
        match event {
            Event::Model(model) => {
                self.clock(model.at)?;
                ensure(
                    !self.models.contains_key(&model.number),
                    "the model number is taken",
                )?;
                in_order(model)?;
                self.models.insert(model.number, model);
            }
            Event::ModelLoading { model, at } => {
                self.clock(*at)?;
                self.known(*model)?;
                self.gone.remove(model);
                ensure(
                    self.loading.insert(*model),
                    "the model is already being loaded",
                )?;
            }
            Event::ModelLoaded { model, at } => {
                self.clock(*at)?;
                self.loaded(*model)?;
                self.loading.remove(model);
            }
            Event::ModelGone { model, at } => {
                self.clock(*at)?;
                self.loaded(*model)?;
                self.loading.remove(model);
                self.gone.insert(*model);
            }
            Event::List(list) => {
                self.check_list(list)?;
                let read = list.reads.iter().map(|read| (read.tensor, read.home));
                self.add_copies(list.model, read);
                ensure(
                    self.lists.insert(list.number, list).is_none(),
                    "the graph number is taken",
                )?;
            }
            Event::Placed(placed) => {
                self.clock(placed.at)?;
                let model = self.loaded(placed.model)?;
                let is_loaded = !self.loading.contains(&placed.model);
                ensure(is_loaded, "a location while the model is being loaded")?;
                let mut tensors = placed.tensors.iter();
                let is_there = tensors.all(|(tensor, _)| *tensor < model.tensors.len());
                ensure(is_there, "no such tensor")?;
                self.add_copies(placed.model, placed.tensors.iter().copied());
            }
            Event::Begin(begin) => {
                self.clock(begin.at)?;
                let list = self.lists.get(&begin.list).ok_or("unknown graph")?;
                self.loaded(list.model)?;
                // The first pass proves that loading has finished.
                self.loading.remove(&list.model);
                ensure(
                    0 < begin.tokens && begin.outputs <= begin.tokens,
                    "no tokens, or more outputs than tokens",
                )?;
                ensure(
                    self.begun.keys().all(|call| *call < begin.call),
                    "the call numbers are not ascending",
                )?;
                self.begun.insert(begin.call, begin);
            }
            Event::End(end) => {
                ensure(
                    self.tells_text || end.text.is_none(),
                    "text although the text source is off",
                )?;
                self.check_end(end)?;
                ensure(
                    self.ended.insert(end.call, end).is_none(),
                    "the pass ends twice",
                )?;
            }
            Event::Ram(ram) => {
                self.clock(ram.at)?;
                self.check_snapshot(ram)?;
            }
            Event::Disk(disk) => {
                self.clock(disk.at)?;
                self.check_period(disk)?;
            }
            Event::Alive {
                at,
                cpu_ns,
                read_bytes,
                ..
            } => {
                self.clock(*at)?;
                let now = [*cpu_ns, *read_bytes];
                let grows = self.counters.iter().zip(&now).all(|(old, new)| old <= new);
                ensure(grows, "a counter decreases")?;
                self.counters = now;
            }
            Event::Lost { at, .. } | Event::Source { at, .. } => {
                self.clock(*at)?;
            }
            Event::TargetGone { at } => {
                self.clock(*at)?;
                self.over = true;
            }
            Event::Strange(_) => {}
        }
        Ok(())
    }

    fn clock(&mut self, at: u64) -> Result<(), String> {
        ensure(self.at <= at, "the time decreases")?;
        self.at = at;
        Ok(())
    }

    fn known(&self, model: u32) -> Result<&'a Model, String> {
        Ok(self.models.get(&model).copied().ok_or("unknown model")?)
    }

    /// Returns the model if it's loaded or being loaded.
    fn loaded(&self, model: u32) -> Result<&'a Model, String> {
        ensure(!self.gone.contains(&model), "the model is not loaded")?;
        self.known(model)
    }

    fn add_copies(&mut self, model: u32, tensors: impl Iterator<Item = (usize, Home)>) {
        let copies = tensors.filter(|(_, home)| matches!(home, Home::Converted | Home::Copied));
        self.copies
            .extend(copies.map(|(tensor, _)| (model, tensor)));
    }

    fn check_list(&self, list: &List) -> Result<(), String> {
        let model = self.loaded(list.model)?;
        for read in &list.reads {
            let is_stack = model.tensors[read.tensor].experts.is_some();
            ensure(
                is_stack == (read.how == How::Experts),
                "the wrong kind of read for this tensor",
            )?;
        }
        for tensor in list.sets.iter().flat_map(|set| &set.tensors) {
            let is_read = list.reads.iter().any(|read| read.tensor == *tensor);
            ensure(is_read, "an expert set contains a tensor that is not read")?;
        }
        Ok(())
    }

    fn check_end(&self, end: &End) -> Result<(), String> {
        let begin = self.begun.get(&end.call).ok_or("the pass never began")?;
        let list = self.lists[&begin.list];
        let model = self.models[&list.model];
        ensure(
            end.experts.len() == list.sets.len(),
            "wrong number of expert sets",
        )?;
        for (chosen, set) in end.experts.iter().zip(&list.sets) {
            let all = model.tensors[set.tensors[0]].experts.unwrap_or(0);
            let seen = u32::try_from(chosen.seen.len()).unwrap_or(u32::MAX);
            let used = set.used_per_token;
            ensure(
                chosen.seen.is_sorted_by(|a, b| a < b),
                "the expert numbers are not ascending",
            )?;
            ensure(
                chosen.seen.iter().all(|expert| *expert < all),
                "unknown expert",
            )?;
            let fits = match &chosen.missing {
                // If no logits are requested, the last layer has nothing to compute.
                None if seen == 0 => begin.outputs == 0,
                None => used <= seen && seen <= all.min(used.saturating_mul(begin.tokens)),
                Some(Why::LongPass { followed }) => *followed < begin.tokens && seen >= used,
                Some(_) => seen < all.min(used.saturating_mul(begin.tokens)),
            };
            ensure(fits, "impossible number of experts")?;
        }
        let looked_up: Vec<usize> = end.rows.iter().map(|(table, _)| *table).collect();
        let by_row = list.reads.iter().filter(|read| read.how == How::Rows);
        let by_row: Vec<usize> = by_row.map(|read| read.tensor).collect();
        ensure(
            looked_up == by_row,
            "the embedding tables differ from those in the graph",
        )?;
        let one_each = |(_, rows): &(usize, u64)| *rows == u64::from(begin.tokens);
        ensure(end.rows.iter().all(one_each), "not one row per token")
    }

    /// Tensors whose pages a snapshot would only report as a total now: the embedding tables, and
    /// tensors without experts that no graph has contained yet.
    fn to_count(&self, model: &Model) -> BTreeSet<usize> {
        let lists = self.lists.values();
        let reads = lists
            .filter(|list| list.model == model.number)
            .flat_map(|list| &list.reads);
        let by_row = reads.clone().filter(|read| read.how == How::Rows);
        let tables: BTreeSet<usize> = by_row.map(|read| read.tensor).collect();
        let named: BTreeSet<usize> = reads.map(|read| read.tensor).collect();
        let is_counted = |tensor: &usize| {
            let of = &model.tensors[*tensor];
            let may_be_table = of.experts.is_none() && !named.contains(tensor);
            of.name == "token_embd.weight" || tables.contains(tensor) || may_be_table
        };
        (0..model.tensors.len()).filter(is_counted).collect()
    }

    /// Tensors whose pages the last snapshot only reported as a total. If there was none yet, those
    /// that a snapshot would treat that way now.
    fn counted(&self, model: &Model) -> BTreeSet<usize> {
        let counted = self.counted.get(&model.number).cloned();
        counted.unwrap_or_else(|| self.to_count(model))
    }

    /// Whether this page is only included in a total instead of being listed.
    fn is_hidden(&self, model: &Model, page: Page) -> bool {
        self.counted(model).iter().any(|number| {
            let tensor = &model.tensors[*number];
            tensor.file == page.0 && whole_pages(tensor).contains(&page.1)
        })
    }

    /// Checks the pages listed in one line and returns them individually.
    fn check_pages(&self, model: &Model, runs: &[Run]) -> Result<BTreeSet<Page>, String> {
        let mut units = BTreeMap::new();
        for run in runs {
            let file = usize::try_from(run.file).unwrap_or(usize::MAX);
            let (_, size_bytes) = model.files.get(file).ok_or("no such file")?;
            for number in run.first..run.first + run.pages {
                let page = (run.file, number);
                ensure(
                    number * PAGE < *size_bytes,
                    "a page past the end of the file",
                )?;
                ensure(
                    !self.is_hidden(model, page),
                    "a page is listed that should be hidden",
                )?;
                ensure(
                    units.insert(page, run.unit).is_none(),
                    "a page is listed twice",
                )?;
            }
        }
        // The kernel reads, keeps and evicts a folio as a whole.
        for ((file, number), unit) in &units {
            let first = number >> unit << unit;
            for other in first..first + (1 << unit) {
                let page = (*file, other);
                let is_told = units.get(&page) == Some(unit) || self.is_hidden(model, page);
                ensure(is_told, &format!("page {other} of the folio is missing"))?;
            }
        }
        Ok(units.into_keys().collect())
    }

    fn check_snapshot(&mut self, ram: &Ram) -> Result<(), String> {
        // The page cache is also checked while the model isn't loaded.
        let model = self.known(ram.model)?;
        ensure(
            ram.copies.is_empty() || !self.gone.contains(&ram.model),
            "a copy of a model that is not loaded",
        )?;
        self.counted.insert(ram.model, self.to_count(model));
        let pages = self.check_pages(model, &ram.pages)?;
        for (tensor, start, end) in &ram.copies {
            let is_known = self.copies.contains(&(ram.model, *tensor));
            ensure(is_known, "unknown copy")?;
            let size_bytes = model.tensors[*tensor].size_bytes;
            ensure(
                start < end && *end <= size_bytes,
                "a range outside the copy",
            )?;
        }
        let mut hidden = BTreeMap::new();
        for (tensor, bytes) in &ram.tables {
            self.fits(model, *tensor, *bytes)?;
            hidden.insert(*tensor, *bytes);
        }
        self.memory.insert(ram.model, (pages, hidden));
        Ok(())
    }

    /// Checks whether the hidden pages of a tensor can have this many bytes in RAM.
    fn fits(&self, model: &Model, tensor: usize, bytes: u64) -> Result<(), String> {
        let tensor = &model.tensors[tensor];
        let pages = whole_pages(tensor);
        let is_hidden = !pages.is_empty() && self.is_hidden(model, (tensor.file, pages.start));
        ensure(is_hidden, "a total for a tensor whose pages are listed")?;
        let all_bytes = (pages.end - pages.start) * PAGE;
        ensure(
            bytes.is_multiple_of(PAGE) && bytes <= all_bytes,
            "impossible number of hidden bytes",
        )
    }

    fn check_period(&mut self, disk: &Disk) -> Result<(), String> {
        let model = self.known(disk.model)?;
        let read = self.check_pages(model, &disk.read)?;
        let gone = self.check_pages(model, &disk.gone)?;
        for call in &disk.calls {
            ensure(
                self.begun.contains_key(call),
                "an interval with a pass that never began",
            )?;
        }
        let (mut pages, mut hidden) = self.memory.remove(&disk.model).unwrap_or_default();
        let counted = self.counted(model);
        for call in &disk.calls {
            if self.lists[&self.begun[call].list].model == disk.model {
                let there = self.there.entry(*call).or_insert_with(|| pages.clone());
                there.extend(&read);
                self.unsure.entry(*call).or_default().extend(&counted);
            }
        }
        self.again.extend(pages.intersection(&read));
        pages.extend(&read);
        ensure(gone.is_subset(&pages), "an evicted page was not in RAM")?;
        pages.retain(|page| !gone.contains(page));
        for (tensor, read, gone) in &disk.tables {
            let bytes = hidden.entry(*tensor).or_default();
            ensure(
                *read + *gone > 0 && *gone <= *bytes + *read,
                "an empty entry, or more bytes evicted than were in RAM",
            )?;
            *bytes = *bytes + read - gone;
            self.fits(model, *tensor, *bytes)?;
        }
        self.memory.insert(disk.model, (pages, hidden));
        let came = !read.is_empty() || disk.tables.iter().any(|(_, read, _)| *read > 0);
        ensure(
            disk.again_bytes == 0 || came,
            "pages were read again, but none was read before",
        )?;
        ensure(
            disk.again_bytes.is_multiple_of(PAGE) && disk.other_bytes.is_multiple_of(BLOCK),
            "not a multiple of the page or block size",
        )
    }

    /// Checks that everything a pass used from the file was in RAM or was read while the pass ran,
    /// and that helpers read less than the main scheduler.
    fn finish(&self) -> Result<(), String> {
        for (call, end) in &self.ended {
            let (Some(there), begin) = (self.there.get(call), self.begun[call]) else {
                continue;
            };
            let list = self.lists[&begin.list];
            let model = self.models[&list.model];
            for read in list.reads.iter().filter(|read| read.home == Home::File) {
                let tensor = &model.tensors[read.tensor];
                let mut needed: BTreeSet<Page> = match read.how {
                    How::Rows => BTreeSet::new(),
                    How::Whole => touched_pages(tensor, 0, tensor.size_bytes).collect(),
                    How::Experts => {
                        let set = list
                            .sets
                            .iter()
                            .position(|set| set.tensors.contains(&read.tensor));
                        let seen = set.map(|set| &end.experts[set].seen);
                        let slice_bytes = tensor.slice_bytes();
                        seen.into_iter()
                            .flatten()
                            .map(|expert| u64::from(*expert) * slice_bytes)
                            .flat_map(|start| touched_pages(tensor, start, start + slice_bytes))
                            .collect()
                    }
                };
                let own_pages = match self.unsure[call].contains(&read.tensor) {
                    true => whole_pages(tensor),
                    false => 0..0,
                };
                needed.retain(|page| !there.contains(page) && !own_pages.contains(&page.1));
                ensure(
                    needed.is_empty(),
                    &format!(
                        "call {call} used pages {needed:?} of {}, which were not in RAM",
                        tensor.name
                    ),
                )?;
            }
        }
        // A scheduler whose graphs read less is a helper, unless the story makes it the main one
        // later.
        let bytes = |list: &List| -> u64 {
            let tensors: BTreeSet<usize> = list.reads.iter().map(|read| read.tensor).collect();
            let sizes = tensors
                .iter()
                .map(|tensor| self.models[&list.model].tensors[*tensor].size_bytes);
            sizes.sum()
        };
        let never_counts_later = |list: &&List| {
            let later = &self.models[&list.model].later;
            !later.iter().any(|(_, main)| *main == list.scheduler)
        };
        let lists = self.lists.values().copied().filter(never_counts_later);
        let (helpers, main): (Vec<&List>, Vec<&List>) = lists.partition(|list| {
            let model = self.models[&list.model];
            model.helps || list.scheduler != model.scheduler
        });
        let least = main
            .iter()
            .map(|list| bytes(list))
            .min()
            .unwrap_or(u64::MAX);
        ensure(
            helpers.iter().all(|list| bytes(list) < least),
            "a draft model reads as much as the main scheduler",
        )
    }
}

/// Checks that the tensors are in ascending order, don't overlap, and are inside their files.
fn in_order(model: &Model) -> Result<(), String> {
    let mut end = (0, 0);
    for tensor in &model.tensors {
        ensure(end <= (tensor.file, tensor.offset_bytes), "tensors overlap")?;
        end = (tensor.file, tensor.offset_bytes + tensor.size_bytes);
        let file = usize::try_from(tensor.file).unwrap_or(usize::MAX);
        let (_, size_bytes) = model.files.get(file).ok_or("no such file")?;
        ensure(
            end.1 <= *size_bytes,
            "a tensor extends past the end of the file",
        )?;
    }
    Ok(())
}

/// The pages that are entirely inside this tensor.
fn whole_pages(tensor: &Tensor) -> Range<u64> {
    tensor.offset_bytes.div_ceil(PAGE)..(tensor.offset_bytes + tensor.size_bytes) / PAGE
}

/// The pages that contain at least one byte of this range of a tensor.
fn touched_pages(tensor: &Tensor, start: u64, end: u64) -> impl Iterator<Item = Page> + use<> {
    let (file, first) = (tensor.file, tensor.offset_bytes);
    ((first + start) / PAGE..(first + end).div_ceil(PAGE)).map(move |page| (file, page))
}
