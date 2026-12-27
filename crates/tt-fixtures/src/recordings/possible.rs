//! A test of the stories themselves: an answer about something that cannot happen proves nothing.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use super::stories;
use crate::story::{Begin, Disk, End, Event, Home, How, List, Model, Ram, Run, Tensor};
use crate::{MadeState, Why};

const PAGE: u64 = 4096;
/// A disk gives no less.
const BLOCK: u64 = 512;

/// The number of a file and of a page in it.
type Page = (u32, u64);

/// The pages that are in RAM when a line says that they were read. It means that they were dropped
/// and read again within the same period.
fn read_again(label: &str) -> Vec<Page> {
    match label {
        "passes" => vec![(0, 7)],
        _ => Vec::new(),
    }
}

#[test]
fn every_story_could_have_happened() {
    for story in stories() {
        let mut so_far = SoFar {
            tells_text: story.head.sources.contains(&("text", MadeState::Working)),
            ..SoFar::default()
        };
        for (place, event) in story.events.iter().enumerate() {
            // The first line of a recording is its head.
            let line = place + 2;
            if let Err(why) = so_far.goes_on_with(event) {
                panic!("{}, line {line}: {why}", story.label);
            }
        }
        if let Err(why) = so_far.ends() {
            panic!("{}: {why}", story.label);
        }
        assert_eq!(so_far.again, read_again(story.label), "{}", story.label);
    }
}

#[derive(Default)]
struct SoFar<'a> {
    /// Whether somebody has asked for the text.
    tells_text: bool,
    at: u64,
    /// Processor time, and bytes read from the disk.
    counters: [u64; 2],
    models: BTreeMap<u32, &'a Model>,
    /// The models that are loading now, and those that went away.
    loading: BTreeSet<u32>,
    gone: BTreeSet<u32>,
    lists: BTreeMap<u32, &'a List>,
    /// The tensors of each model of which a line has named a copy.
    copies: BTreeSet<(u32, usize)>,
    /// What is in RAM of each model: listed pages, and for a tensor whose pages are hidden, bytes.
    memory: BTreeMap<u32, (BTreeSet<Page>, BTreeMap<usize, u64>)>,
    begun: BTreeMap<u64, &'a Begin>,
    ended: BTreeMap<u64, &'a End>,
    /// The tensors of each model whose pages the last look only counted.
    counted: BTreeMap<u32, BTreeSet<usize>>,
    /// The pages that were in RAM when a pass began or came while it ran. A pass whose period
    /// nobody saw does not stand here.
    there: BTreeMap<u64, BTreeSet<Page>>,
    /// The tensors of whose pages only the sum was told meanwhile.
    unsure: BTreeMap<u64, BTreeSet<usize>>,
    /// The pages that a line reads although they are in RAM.
    again: Vec<Page>,
    over: bool,
}

fn must(is_so: bool, why: &str) -> Result<(), String> {
    match is_so {
        true => Ok(()),
        false => Err(why.to_owned()),
    }
}

impl<'a> SoFar<'a> {
    fn goes_on_with(&mut self, event: &'a Event) -> Result<(), String> {
        must(!self.over, "the target has ended")?;
        match event {
            Event::Model(model) => {
                self.clock(model.at)?;
                must(!self.models.contains_key(&model.number), "an old number")?;
                in_order(model)?;
                self.models.insert(model.number, model);
            }
            Event::ModelLoading { model, at } => {
                self.clock(*at)?;
                self.known(*model)?;
                self.gone.remove(model);
                must(self.loading.insert(*model), "it loads already")?;
            }
            Event::ModelLoaded { model, at } => {
                self.clock(*at)?;
                self.there(*model)?;
                self.loading.remove(model);
            }
            Event::ModelGone { model, at } => {
                self.clock(*at)?;
                self.there(*model)?;
                self.loading.remove(model);
                self.gone.insert(*model);
            }
            Event::List(list) => {
                self.sound_list(list)?;
                let read = list.reads.iter().map(|read| (read.tensor, read.home));
                self.copies_of(list.model, read);
                must(
                    self.lists.insert(list.number, list).is_none(),
                    "an old number",
                )?;
            }
            Event::Placed(placed) => {
                self.clock(placed.at)?;
                let model = self.there(placed.model)?;
                let is_loaded = !self.loading.contains(&placed.model);
                must(is_loaded, "it has no place while it loads")?;
                let mut tensors = placed.tensors.iter();
                let is_there = tensors.all(|(tensor, _)| *tensor < model.tensors.len());
                must(is_there, "no such tensor")?;
                self.copies_of(placed.model, placed.tensors.iter().copied());
            }
            Event::Begin(begin) => {
                self.clock(begin.at)?;
                let list = self.lists.get(&begin.list).ok_or("no such list")?;
                self.there(list.model)?;
                // It shows that the load is over.
                self.loading.remove(&list.model);
                must(
                    0 < begin.tokens && begin.outputs <= begin.tokens,
                    "too many outputs",
                )?;
                must(
                    self.begun.keys().all(|call| *call < begin.call),
                    "the calls are not in order",
                )?;
                self.begun.insert(begin.call, begin);
            }
            Event::End(end) => {
                must(self.tells_text || end.text.is_none(), "a text of nobody")?;
                self.sound_end(end)?;
                must(self.ended.insert(end.call, end).is_none(), "it ends twice")?;
            }
            Event::Ram(ram) => {
                self.clock(ram.at)?;
                self.look(ram)?;
            }
            Event::Disk(disk) => {
                self.clock(disk.at)?;
                self.period(disk)?;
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
                must(grows, "a counter goes back")?;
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
        must(self.at <= at, "the clock goes back")?;
        self.at = at;
        Ok(())
    }

    fn known(&self, model: u32) -> Result<&'a Model, String> {
        Ok(self.models.get(&model).copied().ok_or("no such model")?)
    }

    /// The engine has the model, or reads it in.
    fn there(&self, model: u32) -> Result<&'a Model, String> {
        must(!self.gone.contains(&model), "this model is gone")?;
        self.known(model)
    }

    fn copies_of(&mut self, model: u32, tensors: impl Iterator<Item = (usize, Home)>) {
        let copies = tensors.filter(|(_, home)| matches!(home, Home::Converted | Home::Copied));
        self.copies
            .extend(copies.map(|(tensor, _)| (model, tensor)));
    }

    fn sound_list(&self, list: &List) -> Result<(), String> {
        let model = self.there(list.model)?;
        for read in &list.reads {
            let is_stack = model.tensors[read.tensor].experts.is_some();
            must(
                is_stack == (read.how == How::Experts),
                "read in a strange way",
            )?;
        }
        for tensor in list.sets.iter().flat_map(|set| &set.tensors) {
            let is_read = list.reads.iter().any(|read| read.tensor == *tensor);
            must(is_read, "experts of a tensor that is not read")?;
        }
        Ok(())
    }

    fn sound_end(&self, end: &End) -> Result<(), String> {
        let begin = self.begun.get(&end.call).ok_or("it never began")?;
        let list = self.lists[&begin.list];
        let model = self.models[&list.model];
        must(end.experts.len() == list.sets.len(), "sets are missing")?;
        for (chosen, set) in end.experts.iter().zip(&list.sets) {
            let all = model.tensors[set.tensors[0]].experts.unwrap_or(0);
            let seen = u32::try_from(chosen.seen.len()).unwrap_or(u32::MAX);
            let used = set.used_per_token;
            must(chosen.seen.is_sorted_by(|a, b| a < b), "not in order")?;
            must(
                chosen.seen.iter().all(|expert| *expert < all),
                "no such expert",
            )?;
            let fits = match &chosen.missing {
                // The last layer of a pass without an output has nothing to do.
                None if seen == 0 => begin.outputs == 0,
                None => used <= seen && seen <= all.min(used.saturating_mul(begin.tokens)),
                Some(Why::LongPass { followed }) => *followed < begin.tokens && seen >= used,
                Some(_) => seen < all.min(used.saturating_mul(begin.tokens)),
            };
            must(fits, "not so many experts")?;
        }
        let looked_up: Vec<usize> = end.rows.iter().map(|(table, _)| *table).collect();
        let by_row = list.reads.iter().filter(|read| read.how == How::Rows);
        let by_row: Vec<usize> = by_row.map(|read| read.tensor).collect();
        must(looked_up == by_row, "not the tables of the list")?;
        let one_each = |(_, rows): &(usize, u64)| *rows == u64::from(begin.tokens);
        must(end.rows.iter().all(one_each), "not one row for each token")
    }

    /// The tensors whose pages a look would only count now: those with rows, and those that no list
    /// has named.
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

    /// Those that the last look counted. Before the first one, those that it would count.
    fn counted(&self, model: &Model) -> BTreeSet<usize> {
        let counted = self.counted.get(&model.number).cloned();
        counted.unwrap_or_else(|| self.to_count(model))
    }

    /// Whether the lines count this page instead of listing it.
    fn is_hidden(&self, model: &Model, page: Page) -> bool {
        self.counted(model).iter().any(|number| {
            let tensor = &model.tensors[*number];
            tensor.file == page.0 && whole_pages(tensor).contains(&page.1)
        })
    }

    /// Checks pages that one line tells, and gives them one by one.
    fn told(&self, model: &Model, runs: &[Run]) -> Result<BTreeSet<Page>, String> {
        let mut units = BTreeMap::new();
        for run in runs {
            let file = usize::try_from(run.file).unwrap_or(usize::MAX);
            let (_, size_bytes) = model.files.get(file).ok_or("no such file")?;
            for number in run.first..run.first + run.pages {
                let page = (run.file, number);
                must(number * PAGE < *size_bytes, "a page behind the end")?;
                must(!self.is_hidden(model, page), "a hidden page is listed")?;
                must(
                    units.insert(page, run.unit).is_none(),
                    "a page stands twice",
                )?;
            }
        }
        // The kernel reads, keeps and drops a unit as a whole.
        for ((file, number), unit) in &units {
            let first = number >> unit << unit;
            for other in first..first + (1 << unit) {
                let page = (*file, other);
                let is_told = units.get(&page) == Some(unit) || self.is_hidden(model, page);
                must(is_told, &format!("page {other} is missing in its unit"))?;
            }
        }
        Ok(units.into_keys().collect())
    }

    fn look(&mut self, ram: &Ram) -> Result<(), String> {
        // The pages of the files are looked at also when the engine has given the model back.
        let model = self.known(ram.model)?;
        must(
            ram.copies.is_empty() || !self.gone.contains(&ram.model),
            "a copy of a model that is gone",
        )?;
        self.counted.insert(ram.model, self.to_count(model));
        let pages = self.told(model, &ram.pages)?;
        for (tensor, start, end) in &ram.copies {
            let is_known = self.copies.contains(&(ram.model, *tensor));
            must(is_known, "no such copy")?;
            let size_bytes = model.tensors[*tensor].size_bytes;
            must(start < end && *end <= size_bytes, "bytes outside of a copy")?;
        }
        let mut hidden = BTreeMap::new();
        for (tensor, bytes) in &ram.tables {
            self.fits(model, *tensor, *bytes)?;
            hidden.insert(*tensor, *bytes);
        }
        self.memory.insert(ram.model, (pages, hidden));
        Ok(())
    }

    /// Whether so many bytes in the hidden pages of a tensor can be in RAM.
    fn fits(&self, model: &Model, tensor: usize, bytes: u64) -> Result<(), String> {
        let tensor = &model.tensors[tensor];
        let pages = whole_pages(tensor);
        let is_hidden = !pages.is_empty() && self.is_hidden(model, (tensor.file, pages.start));
        must(is_hidden, "the pages of this tensor are listed")?;
        let all_bytes = (pages.end - pages.start) * PAGE;
        must(
            bytes.is_multiple_of(PAGE) && bytes <= all_bytes,
            "not so many hidden bytes",
        )
    }

    fn period(&mut self, disk: &Disk) -> Result<(), String> {
        let model = self.known(disk.model)?;
        let read = self.told(model, &disk.read)?;
        let gone = self.told(model, &disk.gone)?;
        for call in &disk.calls {
            must(self.begun.contains_key(call), "a pass that never began")?;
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
        must(
            gone.is_subset(&pages),
            "a page is dropped that is not in RAM",
        )?;
        pages.retain(|page| !gone.contains(page));
        for (tensor, read, gone) in &disk.tables {
            let bytes = hidden.entry(*tensor).or_default();
            must(
                *read + *gone > 0 && *gone <= *bytes + *read,
                "nothing to drop",
            )?;
            *bytes = *bytes + read - gone;
            self.fits(model, *tensor, *bytes)?;
        }
        self.memory.insert(disk.model, (pages, hidden));
        let came = !read.is_empty() || disk.tables.iter().any(|(_, read, _)| *read > 0);
        must(
            disk.again_bytes == 0 || came,
            "nothing came that can have come again",
        )?;
        must(
            disk.again_bytes.is_multiple_of(PAGE) && disk.other_bytes.is_multiple_of(BLOCK),
            "a part of a page or of a block",
        )
    }

    /// What a pass used of the file was in RAM, or came while it ran.
    fn ends(&self) -> Result<(), String> {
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
                must(
                    needed.is_empty(),
                    &format!("call {call} used {needed:?} of {}, not in RAM", tensor.name),
                )?;
            }
        }
        // Whose lists read less helps, unless the story says that it takes the place of the main one.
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
        must(
            helpers.iter().all(|list| bytes(list) < least),
            "a helper reads more",
        )
    }
}

/// Whether the tensors stand one behind the other, inside of their files.
fn in_order(model: &Model) -> Result<(), String> {
    let mut end = (0, 0);
    for tensor in &model.tensors {
        must(end <= (tensor.file, tensor.offset_bytes), "tensors overlap")?;
        end = (tensor.file, tensor.offset_bytes + tensor.size_bytes);
        let file = usize::try_from(tensor.file).unwrap_or(usize::MAX);
        let (_, size_bytes) = model.files.get(file).ok_or("no such file")?;
        must(end.1 <= *size_bytes, "a tensor behind the end of the file")?;
    }
    Ok(())
}

/// The pages that hold nothing else.
fn whole_pages(tensor: &Tensor) -> Range<u64> {
    tensor.offset_bytes.div_ceil(PAGE)..(tensor.offset_bytes + tensor.size_bytes) / PAGE
}

/// The pages that hold one of these bytes of a tensor.
fn touched_pages(tensor: &Tensor, start: u64, end: u64) -> impl Iterator<Item = Page> + use<> {
    let (file, first) = (tensor.file, tensor.offset_bytes);
    ((first + start) / PAGE..(first + end).div_ceil(PAGE)).map(move |page| (file, page))
}
