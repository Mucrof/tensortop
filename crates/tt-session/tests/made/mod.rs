//! Generates random observations. The same seed always produces the same ones. Most of them are
//! valid, even if a real engine wouldn't behave like that, and some contradict earlier ones.

use tt_model::{
    FileNo, Model, ModelFile, PageRange, PageSize, Piece, SetNo, Table, TableEntry, TensorNo,
    TensorType,
};
use tt_session::{
    Alive, CallNo, ChosenExperts, Copied, DiskPeriod, ExpertProduct, Home, How, InRam, ListNo,
    ModelNo, Observation, PageRun, PassBegan, PassEnded, Placed, Read, Reason, SchedulerNo, Source,
    SourceState, Start, TableBytes, TableRows, TableTraffic, Time, WorkList,
};

/// Pseudorandom numbers (SplitMix64).
#[derive(Clone)]
pub struct Numbers(pub u64);

impl Numbers {
    /// Returns a number less than `most`.
    pub fn below(&mut self, most: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut mixed = self.0;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (mixed ^ (mixed >> 31)) % most.max(1)
    }

    pub fn small(&mut self, most: u32) -> u32 {
        u32::try_from(self.below(u64::from(most))).unwrap()
    }

    /// Returns true in one of `times` cases on average.
    pub fn once_in(&mut self, times: u64) -> bool {
        self.below(times) == 0
    }

    pub fn pick<'a, T>(&mut self, some: &'a [T]) -> &'a T {
        let nth = self.below(u64::try_from(some.len()).unwrap());
        &some[usize::try_from(nth).unwrap()]
    }
}

struct Loaded {
    no: ModelNo,
    model: Model,
    /// The scheduler of the model's first graph, which reads the whole model.
    scheduler: SchedulerNo,
    /// The pages for which the last snapshot only reported a total.
    counted: Vec<(FileNo, PageRange)>,
}

struct Pass {
    call: CallNo,
    list: usize,
    began: u64,
    has_ended: bool,
}

/// Generates observations and tracks the state that they refer to.
pub struct Maker {
    pub numbers: Numbers,
    page: PageSize,
    now: u64,
    watched: u64,
    models: Vec<Loaded>,
    lists: Vec<WorkList>,
    /// The latest passes.
    passes: Vec<Pass>,
    calls: u64,
    counters: Alive,
}

const REASONS: [Reason; 4] = [
    Reason::ComputedOnGpu,
    Reason::NotAsked,
    Reason::LongPass { followed: 3 },
    Reason::Lost { records: 7 },
];
const HOMES: [Home; 8] = [
    Home::File,
    Home::File,
    Home::File,
    Home::File,
    Home::Converted,
    Home::Copied,
    Home::Gpu,
    Home::Unknown,
];

impl Maker {
    pub fn new(seed: u64) -> Maker {
        let mut numbers = Numbers(seed);
        let page = *numbers.pick(&[512, 512, 1024, 4096]);
        Maker {
            numbers,
            page: PageSize::new(page).unwrap(),
            now: 0,
            watched: 0,
            models: Vec::new(),
            lists: Vec::new(),
            passes: Vec::new(),
            calls: 0,
            counters: Alive {
                at: Time(0),
                cpu_ns: 0,
                read_bytes: 0,
                swap_bytes: 0,
            },
        }
    }

    pub fn start(&self) -> Observation {
        Observation::Start(Start {
            version: "0".to_owned(),
            date: None,
            made_up: true,
            page: self.page,
            machine: None,
            target: None,
            engine: None,
            sources: vec![(Source::Tensors, SourceState::Working)],
        })
    }

    /// Returns the next observation. If the session accepts it, call [`Maker::accepted`].
    pub fn next(&mut self) -> Observation {
        self.now += match self.numbers.below(40) {
            0 => 3_500_000_000,
            1 => 1_000_000_000,
            _ => self.numbers.below(20_000_000),
        };
        if self.models.is_empty() || (self.models.len() < 3 && self.numbers.once_in(60)) {
            return self.load();
        }
        let newest = self.models.last().unwrap().no;
        if !self.lists.iter().any(|list| list.model == newest) {
            // An engine can be idle for a while before its first pass.
            return match self.numbers.below(6) {
                0 => self.placed(),
                1 => self.ram_snapshot(),
                _ => self.list(),
            };
        }
        let made = match self.numbers.below(100) {
            0..=27 => self.begin(),
            28..=55 => self.end(),
            56..=77 => self.period(),
            78..=83 => self.ram_snapshot(),
            84..=86 => self.list(),
            87 | 88 => self.placed(),
            89 | 90 => self.presence(),
            91 if self.numbers.once_in(30) => Observation::TargetGone { at: Time(self.now) },
            92 => Observation::Lost {
                source: Source::Disk,
                count: 3,
                at: Time(self.now),
            },
            _ => self.alive(),
        };
        if self.numbers.once_in(15) {
            self.damaged(made)
        } else {
            made
        }
    }

    /// Updates the state after an observation was accepted.
    pub fn accepted(&mut self, observation: &Observation) {
        match observation {
            Observation::ModelFound { model, table, .. } => self.models.push(Loaded {
                no: *model,
                model: Model::new(table.clone()).unwrap(),
                scheduler: SchedulerNo(model.0 * 10),
                counted: Vec::new(),
            }),
            Observation::InRam(ram) => {
                let place = self.models.iter().position(|of| of.no == ram.model);
                let place = place.unwrap();
                self.models[place].counted = self.counted_pages(place);
            }
            Observation::List(list) if !self.lists.iter().any(|known| known.list == list.list) => {
                self.lists.push(list.clone());
            }
            Observation::PassBegan(pass) => {
                let list = self.lists.iter().position(|list| list.list == pass.list);
                self.calls = self.calls.max(pass.call.0);
                self.passes.push(Pass {
                    call: pass.call,
                    list: list.unwrap(),
                    began: pass.at.0,
                    has_ended: false,
                });
                // Observations only refer to the latest passes.
                if self.passes.len() > 5 {
                    self.passes.remove(0);
                }
            }
            Observation::PassEnded(end) => {
                for pass in &mut self.passes {
                    pass.has_ended |= pass.call == end.call;
                }
            }
            Observation::Disk(period) => self.watched = self.watched.max(period.at.0),
            Observation::Alive(alive) => self.counters = *alive,
            _ => {}
        }
    }

    fn load(&mut self) -> Observation {
        let model = ModelNo(u32::try_from(self.models.len()).unwrap() + 1);
        Observation::ModelFound {
            model,
            at: Time(self.now),
            table: self.table(),
            read_ahead_bytes: *self.numbers.pick(&[None, Some(0), Some(8 << 20)]),
        }
    }

    fn table(&mut self) -> Table {
        let numbers = &mut self.numbers;
        let experts = *numbers.pick(&[4, 8, 70]);
        let others = *numbers.pick(&[3, 64, 65]);
        let matrix = [4 + numbers.below(8), 1 + numbers.below(12)];
        let large = if numbers.once_in(5) { 3_000 } else { 30 };
        let mut wanted = vec![
            (
                "token_embd.weight",
                vec![16 + numbers.below(40), 8 + numbers.below(60)],
            ),
            ("blk.0.attn_norm.weight", vec![1 + numbers.below(90)]),
            (
                "blk.0.ffn_gate_exps.weight",
                vec![matrix[0], matrix[1], experts],
            ),
            (
                "blk.0.ffn_down_exps.weight",
                vec![matrix[1], matrix[0], experts],
            ),
            ("blk.1.attn_k.weight", vec![40, 1 + numbers.below(large)]),
            (
                "blk.1.ffn_up_exps.weight",
                vec![5, 1 + numbers.below(40), others],
            ),
            (
                "blk.2.nextn.eh_proj.weight",
                vec![30, 1 + numbers.below(60)],
            ),
            ("output.weight", vec![16, 8 + numbers.below(60)]),
        ];
        if numbers.once_in(3) {
            wanted.pop();
        }
        let second = numbers.below(12);
        let mut files = [0, 0];
        let mut entries = Vec::new();
        for (nth, (name, shape)) in (0..).zip(wanted) {
            let file = usize::from(nth >= second);
            let offset_bytes = files[file] + numbers.pick(&[0, 32, 300, 4_096]);
            let size_bytes = shape.iter().product::<u64>() * 4;
            files[file] = offset_bytes + size_bytes;
            entries.push(TableEntry {
                name: name.to_owned(),
                ty: TensorType(0),
                shape,
                file: FileNo(u32::try_from(file).unwrap()),
                offset_bytes,
                size_bytes,
            });
        }
        let file = |size_bytes: &u64| ModelFile {
            name: format!("{size_bytes}.gguf"),
            size_bytes: size_bytes + 100,
        };
        Table {
            name: "synthetic".to_owned(),
            architecture: "llama".to_owned(),
            files: files.iter().map(file).collect(),
            entries,
            experts_used: Vec::new(),
            value_experts_used: Vec::new(),
        }
    }

    fn list(&mut self) -> Observation {
        // The first graph of a model reads all tensors.
        let newest = self.models.last().unwrap();
        let is_first = !self.lists.iter().any(|list| list.model == newest.no);
        let place = if is_first {
            self.models.len() - 1
        } else {
            self.any_model()
        };
        let numbers = &mut self.numbers;
        let loaded = &self.models[place];
        let mut reads = Vec::new();
        for (tensor, of) in loaded.model.tensors() {
            let how = match of.expert_set {
                Some(_) if !numbers.once_in(8) => How::Experts,
                _ if of.name.starts_with("token") && !numbers.once_in(6) => How::Rows,
                _ if numbers.once_in(9) => How::Rows,
                _ => How::Whole,
            };
            let is_named = !of.name.contains("nextn") || numbers.once_in(5);
            if is_first || (is_named && !numbers.once_in(4)) {
                let home = *numbers.pick(&HOMES);
                reads.push(Read { tensor, how, home });
            }
            if numbers.once_in(9) {
                let home = *numbers.pick(&HOMES);
                reads.push(Read { tensor, how, home });
            }
            if how == How::Rows && numbers.once_in(3) {
                let (how, home) = (How::Whole, *numbers.pick(&HOMES));
                reads.push(Read { tensor, how, home });
            }
        }
        let by_expert = |tensor: TensorNo| {
            let is_this = |read: &Read| read.tensor == tensor && read.how == How::Experts;
            reads.iter().any(is_this)
        };
        let mut experts = Vec::new();
        for set in loaded.model.expert_sets() {
            if set.tensors.iter().any(|tensor| by_expert(*tensor)) || numbers.once_in(3) {
                experts.push(ExpertProduct {
                    tensor: *numbers.pick(&set.tensors),
                    used_per_token: *numbers.pick(&[0, 1, 2, 2, 3]),
                });
            }
        }
        if numbers.once_in(3) {
            experts.reverse();
        }
        let scheduler = match is_first {
            true => loaded.scheduler,
            false => SchedulerNo(loaded.scheduler.0 + numbers.small(3)),
        };
        Observation::List(WorkList {
            list: ListNo(u32::try_from(self.lists.len()).unwrap() + 1),
            model: loaded.no,
            scheduler,
            matched: numbers.small(3).min(u32::from(!reads.is_empty())),
            reads,
            experts,
            cache_bytes: Some(numbers.below(999)).filter(|bytes| *bytes > 99),
        })
    }

    /// Returns the result of a memory search. Sometimes the model isn't loaded, which is an error.
    fn placed(&mut self) -> Observation {
        let place = self.any_model();
        let numbers = &mut self.numbers;
        let loaded = &self.models[place];
        let mut tensors = Vec::new();
        for (tensor, _) in loaded.model.tensors() {
            for _ in 0..*numbers.pick(&[0, 0, 1, 1, 1, 2]) {
                tensors.push((tensor, *numbers.pick(&HOMES)));
            }
        }
        Observation::Placed(Placed {
            model: loaded.no,
            at: Time(self.now),
            tensors,
        })
    }

    fn any_model(&mut self) -> usize {
        let most = u64::try_from(self.models.len()).unwrap();
        usize::try_from(self.numbers.below(most)).unwrap()
    }

    fn begin(&mut self) -> Observation {
        // Usually use one of the latest graphs again.
        let first = self.lists.len().saturating_sub(4);
        let list = match self.numbers.once_in(6) {
            true => self.numbers.pick(&self.lists).list,
            false => self.numbers.pick(&self.lists[first..]).list,
        };
        let tokens = *self.numbers.pick(&[1, 1, 1, 2, 4]);
        // Sometimes report the pass late.
        let late = match self.numbers.once_in(8) {
            true => self.numbers.below(1_000_000_000),
            false => 0,
        };
        Observation::PassBegan(PassBegan {
            call: CallNo(self.calls + 1 + self.numbers.below(2)),
            at: Time(self.now.saturating_sub(late)),
            list,
            tokens,
            outputs: *self.numbers.pick(&[tokens, tokens, tokens, 1, 0]),
        })
    }

    fn end(&mut self) -> Observation {
        let numbers = &mut self.numbers;
        let open: Vec<&Pass> = self.passes.iter().filter(|pass| !pass.has_ended).collect();
        // Usually end the latest pass.
        let pass = match open.last() {
            Some(last) if numbers.once_in(6) => open.first().unwrap_or(last),
            Some(last) => last,
            None => return self.alive(),
        };
        let list = &self.lists[pass.list];
        let loaded = self
            .models
            .iter()
            .find(|model| model.no == list.model)
            .unwrap();
        let mut experts = Vec::new();
        for product in &list.experts {
            let set = loaded
                .model
                .tensor(product.tensor)
                .unwrap()
                .expert_set
                .unwrap();
            let all = loaded.model.expert_set(set).unwrap().experts;
            let rare = *numbers.pick(&[2, 4, 30]);
            experts.push(ChosenExperts {
                seen: (0..all).filter(|_| numbers.once_in(rare)).collect(),
                missing: numbers.once_in(4).then(|| numbers.pick(&REASONS).clone()),
            });
        }
        let mut tables: Vec<TensorNo> = Vec::new();
        for read in list.reads.iter().filter(|read| read.how == How::Rows) {
            if !tables.contains(&read.tensor) {
                tables.push(read.tensor);
            }
        }
        let rows = tables.into_iter().map(|tensor| TableRows {
            tensor,
            rows: *numbers.pick(&[0, 1, 1, 2, 7, 1_000]),
        });
        Observation::PassEnded(PassEnded {
            call: pass.call,
            rows: rows.collect(),
            took_ns: self.now.saturating_sub(pass.began),
            experts,
            text: numbers.once_in(5).then(|| "word".to_owned()),
        })
    }

    fn runs(&mut self, place: usize, most: u32) -> Vec<PageRun> {
        let numbers = &mut self.numbers;
        let files = self.models[place].model.files();
        let mut runs = Vec::new();
        for _ in 0..numbers.small(most) {
            let file = usize::try_from(numbers.below(2)).unwrap();
            let pages = files[file].size_bytes.div_ceil(self.page.bytes());
            let length = if numbers.once_in(3) { pages } else { 12 };
            let start = numbers.below(pages);
            runs.push(PageRun {
                file: FileNo(u32::try_from(file).unwrap()),
                pages: PageRange {
                    start,
                    end: start + numbers.below(length),
                },
                unit: *numbers.pick(&[0, 0, 1, 2, 4, 9]),
            });
        }
        runs
    }

    /// Returns the pages for which a snapshot would now only report a total: all pages that are
    /// entirely inside the embedding table, inside another tensor that a graph has read by row, or
    /// inside a tensor without experts that no graph has named.
    fn counted_pages(&self, place: usize) -> Vec<(FileNo, PageRange)> {
        let of = &self.models[place];
        let lists = self.lists.iter().filter(|list| list.model == of.no);
        let reads: Vec<&Read> = lists.flat_map(|list| &list.reads).collect();
        let is_counted = |tensor: TensorNo, has_experts: bool| {
            let mut hows = reads.iter().filter(|read| read.tensor == tensor);
            let is_known = has_experts || hows.clone().next().is_some();
            tensor == TensorNo(0) || !is_known || hows.any(|read| read.how == How::Rows)
        };
        let tensors = of.model.tensors();
        let tensors = tensors.filter(|(no, of)| is_counted(*no, of.expert_set.is_some()));
        let pages = tensors.map(|(_, tensor)| (tensor.range.file, self.page.filled(&tensor.range)));
        pages.filter(|(_, pages)| !pages.is_empty()).collect()
    }

    /// Removes the pages in `counted` from these runs.
    fn listed(runs: Vec<PageRun>, counted: &[(FileNo, PageRange)]) -> Vec<PageRun> {
        let mut listed = Vec::new();
        for run in runs {
            let mut add = |start: u64, end: u64| {
                if start < end {
                    let pages = PageRange { start, end };
                    listed.push(PageRun { pages, ..run });
                }
            };
            let mut start = run.pages.start;
            // `counted` is sorted in ascending order.
            for (_, pages) in counted.iter().filter(|(file, _)| *file == run.file) {
                add(start, pages.start.min(run.pages.end));
                start = start.max(pages.end);
            }
            add(start, run.pages.end);
        }
        listed
    }

    /// Returns the tensors that have pages of their own, and the total size of these pages.
    fn own_pages(&self, place: usize) -> Vec<(TensorNo, u64)> {
        let tensors = self.models[place].model.tensors().map(|(no, tensor)| {
            let own = self.page.filled(&tensor.range);
            (no, (own.end - own.start) * self.page.bytes())
        });
        tensors.filter(|(_, bytes)| *bytes > 0).collect()
    }

    fn period(&mut self) -> Observation {
        let place = self.any_model();
        let (read, gone) = match self.numbers.once_in(3) {
            true => (Vec::new(), Vec::new()),
            false => (self.runs(place, 5), self.runs(place, 5)),
        };
        // Sometimes list pages that must not be listed.
        let counted = match self.numbers.once_in(20) {
            true => &[],
            false => &self.models[place].counted[..],
        };
        let (read, gone) = (Maker::listed(read, counted), Maker::listed(gone, counted));
        let mut tables = Vec::new();
        for (tensor, bytes) in self.own_pages(place) {
            if self.numbers.once_in(5) {
                tables.push(TableTraffic {
                    tensor,
                    read_bytes: self.numbers.below(bytes),
                    gone_bytes: self.numbers.below(bytes),
                });
            }
        }
        let numbers = &mut self.numbers;
        let mut calls = Vec::new();
        for pass in self.passes.iter().rev().take(3) {
            if !numbers.once_in(3) {
                calls.push(pass.call);
            }
        }
        if numbers.once_in(4) {
            calls.clear();
        }
        // The report can arrive after the next pass has begun.
        let before = self.passes.last().map_or(0, |pass| pass.began);
        let at = if numbers.once_in(4) { before } else { self.now };
        Observation::Disk(DiskPeriod {
            model: self.models[place].no,
            calls,
            at: Time(at.max(self.watched)),
            read,
            gone,
            tables,
            again_bytes: *numbers.pick(&[0, 0, 512, 8_192]),
            other_bytes: *numbers.pick(&[0, 0, 4_096, u64::MAX]),
            uncertain: numbers.once_in(5),
        })
    }

    fn ram_snapshot(&mut self) -> Observation {
        let place = self.any_model();
        let mut pages = self.runs(place, 9);
        if !self.numbers.once_in(5) {
            pages = Maker::listed(pages, &self.counted_pages(place));
        }
        let mut tables = Vec::new();
        for (tensor, own_bytes) in self.own_pages(place) {
            let bytes = *self.numbers.pick(&[0, 0, own_bytes, own_bytes / 2]);
            if bytes > 0 {
                tables.push(TableBytes { tensor, bytes });
            }
        }
        let mut copies = Vec::new();
        for (tensor, of) in self.models[place].model.tensors() {
            for _ in 0..self.numbers.below(3) {
                let start = self.numbers.below(of.range.len_bytes());
                let end = start + self.numbers.below(of.range.len_bytes() - start + 1);
                copies.push(Copied { tensor, start, end });
            }
        }
        Observation::InRam(InRam {
            model: self.models[place].no,
            at: Time(self.now),
            pages,
            copies,
            tables,
        })
    }

    /// Returns a change in the load state of a random model.
    fn presence(&mut self) -> Observation {
        let place = self.any_model();
        let (model, at) = (self.models[place].no, Time(self.now));
        match self.numbers.below(3) {
            0 => Observation::ModelLoading { model, at },
            1 => Observation::ModelLoaded { model, at },
            _ => Observation::ModelGone { model, at },
        }
    }

    fn alive(&mut self) -> Observation {
        let numbers = &mut self.numbers;
        let before = self.counters;
        Observation::Alive(Alive {
            at: Time(self.now),
            cpu_ns: before.cpu_ns + numbers.pick(&[0, 1_000, 5_000_000_000]),
            read_bytes: before.read_bytes + numbers.pick(&[0, 0, 4_096]),
            swap_bytes: *numbers.pick(&[0, 0, 4_096]),
        })
    }

    /// Changes one thing in the observation, which usually makes it invalid.
    fn damaged(&mut self, mut observation: Observation) -> Observation {
        let numbers = &mut self.numbers;
        match &mut observation {
            Observation::ModelFound { model, .. }
            | Observation::ModelLoading { model, .. }
            | Observation::ModelLoaded { model, .. }
            | Observation::ModelGone { model, .. } => model.0 = numbers.small(5),
            Observation::List(list) => match numbers.below(5) {
                0 => list.model.0 += 1,
                1 => list.list.0 = 1,
                2 => list.matched += 2,
                3 => list.experts.truncate(1),
                _ => list.reads.push(Read {
                    tensor: TensorNo(numbers.small(12)),
                    how: *numbers.pick(&[How::Whole, How::Rows, How::Experts]),
                    home: Home::File,
                }),
            },
            Observation::Placed(placed) => match numbers.below(2) {
                0 => placed.model.0 = numbers.small(5),
                _ => {
                    let tensor = TensorNo(numbers.small(12));
                    placed.tensors.push((tensor, Home::Copied));
                }
            },
            Observation::PassBegan(pass) => match numbers.below(3) {
                0 => pass.list.0 += 90,
                1 => pass.at.0 = 0,
                _ => pass.call.0 = pass.call.0.saturating_sub(1 + numbers.below(2)),
            },
            Observation::PassEnded(end) => match numbers.below(5) {
                0 => end.call.0 += 900,
                1 => end.rows.clear(),
                2 => end.experts.truncate(1),
                3 => end
                    .experts
                    .iter_mut()
                    .for_each(|chosen| chosen.seen.push(69)),
                _ => end.rows.extend(end.rows.clone()),
            },
            Observation::Disk(period) => match numbers.below(4) {
                0 => period.at.0 = 0,
                1 => period.calls.push(CallNo(self.calls + 900)),
                2 => period
                    .read
                    .push(run(numbers.small(3), 1 << 60, (1 << 60) + 9)),
                _ => period.gone.push(run(numbers.small(3), 3, 1 << 60)),
            },
            Observation::InRam(ram) => match numbers.below(3) {
                0 => ram.pages.push(run(0, 9, 2)),
                1 => ram.tables.push(TableBytes {
                    tensor: TensorNo(numbers.small(12)),
                    bytes: 1 << 60,
                }),
                _ => ram.copies.push(Copied {
                    tensor: TensorNo(numbers.small(12)),
                    start: 0,
                    end: numbers.below(9_000),
                }),
            },
            _ => {}
        }
        observation
    }

    /// Returns random pieces of this model for a query.
    pub fn random_pieces(numbers: &mut Numbers, model: &Model) -> Vec<Piece> {
        let several = if numbers.once_in(3) { 4 } else { 1 };
        let tensors = u32::try_from(model.tensors().count()).unwrap();
        let one = |numbers: &mut Numbers| {
            let tensor = TensorNo(numbers.small(tensors));
            match numbers.below(6) {
                0 => Piece::Tensor(tensor),
                1 | 2 => Piece::Expert {
                    set: SetNo(numbers.small(2)),
                    expert: numbers.small(9),
                },
                3 => Piece::Slice {
                    tensor,
                    expert: *numbers.pick(&[0, 1, 2, 63, 64, 69]),
                },
                4 => Piece::Rows {
                    tensor,
                    first: numbers.below(9),
                    count: numbers.below(90),
                },
                _ => Piece::Bytes {
                    tensor,
                    start: numbers.below(3_000),
                    end: numbers.below(9_000),
                },
            }
        };
        (0..several).map(|_| one(numbers)).collect()
    }
}

fn run(file: u32, start: u64, end: u64) -> PageRun {
    PageRun {
        file: FileNo(file),
        pages: PageRange { start, end },
        unit: 0,
    }
}
