//! Generates random observations. The same seed always produces the same ones. Most of them are
//! valid, even if a real engine wouldn't behave like that, and some contradict earlier ones.

use tt_model::{
    FileIndex, Model, ModelFile, PageRange, PageSize, Piece, SetId, TableEntry, TensorId,
    TensorTable, TensorType,
};
use tt_session::{
    Access, AccessedWindow, CallId, ComputeGraph, ContextId, CopyRange, DiskInterval,
    ExpertSelection, FoundLocations, GraphId, Location, ModelId, Observation, PageRun, PassBegan,
    PassEnded, PieceList, ProcessCounters, RamSnapshot, Read, Reason, Source, SourceState, Start,
    TableBytes, TableRows, TableTraffic, Time, UncheckedReason, UsedExperts,
};

/// Pseudorandom numbers (SplitMix64).
#[derive(Clone)]
pub struct Random(pub u64);

impl Random {
    /// Returns a number less than `max`.
    pub fn below(&mut self, max: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut mixed = self.0;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (mixed ^ (mixed >> 31)) % max.max(1)
    }

    pub fn below_u32(&mut self, max: u32) -> u32 {
        u32::try_from(self.below(u64::from(max))).unwrap()
    }

    /// Returns true in one of `times` cases on average.
    pub fn one_in(&mut self, times: u64) -> bool {
        self.below(times) == 0
    }

    pub fn pick<'a, T>(&mut self, some: &'a [T]) -> &'a T {
        let nth = self.below(u64::try_from(some.len()).unwrap());
        &some[usize::try_from(nth).unwrap()]
    }
}

struct LoadedModel {
    id: ModelId,
    model: Model,
    /// The context of the model's first graph, which reads the whole model.
    context: ContextId,
    /// The pages for which the last snapshot only reported a total.
    totals_only: Vec<(FileIndex, PageRange)>,
}

struct Pass {
    call: CallId,
    graph: usize,
    start_ns: u64,
    has_ended: bool,
}

/// Generates observations and tracks the state that they refer to.
pub struct Generator {
    pub random: Random,
    page: PageSize,
    now: u64,
    last_interval_end: u64,
    models: Vec<LoadedModel>,
    graphs: Vec<ComputeGraph>,
    /// The latest passes.
    passes: Vec<Pass>,
    calls: u64,
    counters: ProcessCounters,
}

const REASONS: [Reason; 4] = [
    Reason::ComputedOnGpu,
    Reason::Disabled,
    Reason::LongPass { traced: 3 },
    Reason::Lost { events: 7 },
];
const LOCATIONS: [Location; 8] = [
    Location::File,
    Location::File,
    Location::File,
    Location::File,
    Location::Repacked,
    Location::Copied,
    Location::Gpu,
    Location::Unknown,
];

impl Generator {
    pub fn new(seed: u64) -> Generator {
        let mut random = Random(seed);
        let page = *random.pick(&[512, 512, 1024, 4096]);
        Generator {
            random,
            page: PageSize::new(page).unwrap(),
            now: 0,
            last_interval_end: 0,
            models: Vec::new(),
            graphs: Vec::new(),
            passes: Vec::new(),
            calls: 0,
            counters: ProcessCounters {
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
            is_synthetic: true,
            page: self.page,
            machine: None,
            target: None,
            engine: None,
            sources: vec![
                (Source::Tensors, SourceState::Working),
                (Source::Disk, SourceState::Working),
                (Source::Accessed, SourceState::Working),
            ],
        })
    }

    /// Returns the next observation. If the session accepts it, call [`Generator::apply`].
    pub fn next(&mut self) -> Observation {
        self.now += match self.random.below(40) {
            0 => 3_500_000_000,
            1 => 1_000_000_000,
            _ => self.random.below(20_000_000),
        };
        if self.models.is_empty() || (self.models.len() < 3 && self.random.one_in(60)) {
            return self.load();
        }
        let newest = self.models.last().unwrap().id;
        if !self.graphs.iter().any(|graph| graph.model == newest) {
            // An engine can be idle for a while before its first pass.
            return match self.random.below(6) {
                0 => self.found_locations(),
                1 => self.ram_snapshot(),
                _ => self.graph(),
            };
        }
        let observation = match self.random.below(100) {
            0..=27 => self.begin(),
            28..=55 => self.end(),
            56..=77 => self.interval(),
            78..=83 => self.ram_snapshot(),
            84..=86 => self.graph(),
            87 | 88 => self.found_locations(),
            89 | 90 => self.load_state(),
            91 if self.random.one_in(30) => Observation::TargetExited { at: Time(self.now) },
            92 => Observation::Lost {
                source: Source::Disk,
                count: 3,
                at: Time(self.now),
            },
            93 => self.source_change(),
            94..=96 => self.accessed_window(),
            _ => self.counters(),
        };
        if self.random.one_in(15) {
            self.damaged(observation)
        } else {
            observation
        }
    }

    /// Updates the state after an observation was accepted.
    pub fn apply(&mut self, observation: &Observation) {
        match observation {
            Observation::ModelFound { model, table, .. } => self.models.push(LoadedModel {
                id: *model,
                model: Model::new(table.clone()).unwrap(),
                context: ContextId(model.0 * 10),
                totals_only: Vec::new(),
            }),
            Observation::Ram(ram) => {
                let index = self.models.iter().position(|model| model.id == ram.model);
                let index = index.unwrap();
                self.models[index].totals_only = self.totals_only_pages(index);
            }
            Observation::Graph(graph)
                if !self.graphs.iter().any(|known| known.graph == graph.graph) =>
            {
                self.graphs.push(graph.clone());
            }
            Observation::PassBegan(pass) => {
                let graph = self
                    .graphs
                    .iter()
                    .position(|graph| graph.graph == pass.graph);
                self.calls = self.calls.max(pass.call.0);
                self.passes.push(Pass {
                    call: pass.call,
                    graph: graph.unwrap(),
                    start_ns: pass.at.0,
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
            Observation::Disk(interval) => {
                self.last_interval_end = self.last_interval_end.max(interval.end.0)
            }
            Observation::Counters(counters) => self.counters = *counters,
            _ => {}
        }
    }

    fn load(&mut self) -> Observation {
        let model = ModelId(u32::try_from(self.models.len()).unwrap() + 1);
        Observation::ModelFound {
            model,
            at: Time(self.now),
            table: self.table(),
            read_ahead_bytes: *self.random.pick(&[None, Some(0), Some(8 << 20)]),
        }
    }

    fn table(&mut self) -> TensorTable {
        let random = &mut self.random;
        let experts = *random.pick(&[4, 8, 70]);
        let others = *random.pick(&[3, 64, 65]);
        let matrix = [4 + random.below(8), 1 + random.below(12)];
        let large = if random.one_in(5) { 3_000 } else { 30 };
        let mut wanted = vec![
            (
                "token_embd.weight",
                vec![16 + random.below(40), 8 + random.below(60)],
            ),
            ("blk.0.attn_norm.weight", vec![1 + random.below(90)]),
            (
                "blk.0.ffn_gate_exps.weight",
                vec![matrix[0], matrix[1], experts],
            ),
            (
                "blk.0.ffn_down_exps.weight",
                vec![matrix[1], matrix[0], experts],
            ),
            ("blk.0.ffn_down_exps.bias", vec![matrix[0], experts]),
            ("blk.1.attn_k.weight", vec![40, 1 + random.below(large)]),
            (
                "blk.1.ffn_up_exps.weight",
                vec![5, 1 + random.below(40), others],
            ),
            ("blk.2.nextn.eh_proj.weight", vec![30, 1 + random.below(60)]),
            ("output.weight", vec![16, 8 + random.below(60)]),
        ];
        let is_encoder = random.one_in(3);
        if is_encoder {
            wanted.pop();
            // A graph without these tensors encodes an image.
            wanted[4].0 = "a.blk.1.attn_k.weight";
            wanted[6].0 = "a.gen.wav.head.weight";
        }
        let second = random.below(13);
        let mut files = [0, 0];
        let mut entries = Vec::new();
        for (nth, (name, shape)) in (0..).zip(wanted) {
            let file = usize::from(nth >= second);
            let offset_bytes = files[file] + random.pick(&[0, 32, 300, 4_096]);
            let size_bytes = shape.iter().product::<u64>() * 4;
            files[file] = offset_bytes + size_bytes;
            entries.push(TableEntry {
                name: name.to_owned(),
                ty: TensorType(0),
                shape,
                file: FileIndex(u32::try_from(file).unwrap()),
                offset_bytes,
                size_bytes,
            });
        }
        let file = |size_bytes: &u64| ModelFile {
            name: format!("{size_bytes}.gguf"),
            size_bytes: size_bytes + 100,
            model_start: 0,
        };
        TensorTable {
            name: "synthetic".to_owned(),
            architecture: if is_encoder { "clip" } else { "llama" }.to_owned(),
            files: files.iter().map(file).collect(),
            entries,
            experts_used: Vec::new(),
            value_experts_used: Vec::new(),
        }
    }

    fn graph(&mut self) -> Observation {
        // The first graph of a model reads all tensors.
        let newest = self.models.last().unwrap();
        let is_first = !self.graphs.iter().any(|graph| graph.model == newest.id);
        let index = if is_first {
            self.models.len() - 1
        } else {
            self.any_model()
        };
        let random = &mut self.random;
        let model = &self.models[index];
        let mut reads = Vec::new();
        for (tensor, info) in model.model.tensors() {
            let access = match info.expert_set {
                Some(_) if !random.one_in(8) => Access::Experts,
                _ if info.name.starts_with("token") && !random.one_in(6) => Access::Rows,
                _ if random.one_in(9) => Access::Rows,
                _ => Access::Whole,
            };
            let is_named = !info.name.contains("nextn") || random.one_in(5);
            if is_first || (is_named && !random.one_in(4)) {
                let location = *random.pick(&LOCATIONS);
                reads.push(Read {
                    tensor,
                    access,
                    location,
                });
            }
            if random.one_in(9) {
                let location = *random.pick(&LOCATIONS);
                reads.push(Read {
                    tensor,
                    access,
                    location,
                });
            }
            if access == Access::Rows && random.one_in(3) {
                let (access, location) = (Access::Whole, *random.pick(&LOCATIONS));
                reads.push(Read {
                    tensor,
                    access,
                    location,
                });
            }
        }
        let by_expert = |tensor: TensorId| {
            let is_this = |read: &Read| read.tensor == tensor && read.access == Access::Experts;
            reads.iter().any(is_this)
        };
        let mut experts = Vec::new();
        for set in model.model.expert_sets() {
            if set.tensors.iter().any(|tensor| by_expert(*tensor)) || random.one_in(3) {
                experts.push(ExpertSelection {
                    tensor: *random.pick(&set.tensors),
                    used_per_token: *random.pick(&[0, 1, 2, 2, 3]),
                });
            }
        }
        if random.one_in(3) {
            experts.reverse();
        }
        let context = match is_first {
            true => model.context,
            false => ContextId(model.context.0 + random.below_u32(3)),
        };
        let graph = u32::try_from(self.graphs.len()).unwrap() + 1;
        Observation::Graph(ComputeGraph {
            graph: GraphId(graph),
            model: model.id,
            context,
            matched: random.below_u32(3).min(u32::from(!reads.is_empty())),
            reads,
            selections: experts,
            cache_bytes: Some(random.below(999)).filter(|bytes| *bytes > 99),
            uses_expert_cache: random.one_in(3),
            ends_on_gpu: random.one_in(4),
            computes_logits: graph % 5 > 0,
        })
    }

    /// Returns the result of a memory search. Sometimes the model isn't loaded, which is an error.
    fn found_locations(&mut self) -> Observation {
        let index = self.any_model();
        let random = &mut self.random;
        let model = &self.models[index];
        let mut tensors = Vec::new();
        for (tensor, _) in model.model.tensors() {
            for _ in 0..*random.pick(&[0, 0, 1, 1, 1, 2]) {
                tensors.push((tensor, *random.pick(&LOCATIONS)));
            }
        }
        Observation::LocationsFound(FoundLocations {
            model: model.id,
            at: Time(self.now),
            tensors,
        })
    }

    fn any_model(&mut self) -> usize {
        let max = u64::try_from(self.models.len()).unwrap();
        usize::try_from(self.random.below(max)).unwrap()
    }

    fn begin(&mut self) -> Observation {
        // Usually use one of the latest graphs again.
        let first = self.graphs.len().saturating_sub(4);
        let graph = match self.random.one_in(6) {
            true => self.random.pick(&self.graphs).graph,
            false => self.random.pick(&self.graphs[first..]).graph,
        };
        // Encoders have no input tokens.
        let tokens = *self.random.pick(&[1, 1, 1, 2, 4, 0]);
        // Sometimes report the pass late.
        let late = match self.random.one_in(8) {
            true => self.random.below(1_000_000_000),
            false => 0,
        };
        Observation::PassBegan(PassBegan {
            call: CallId(self.calls + 1 + self.random.below(2)),
            at: Time(self.now.saturating_sub(late)),
            graph,
            tokens,
            outputs: *self
                .random
                .pick(&[tokens, tokens, tokens, tokens.min(1), 0]),
        })
    }

    fn end(&mut self) -> Observation {
        let random = &mut self.random;
        let open: Vec<&Pass> = self.passes.iter().filter(|pass| !pass.has_ended).collect();
        // Usually end the latest pass.
        let pass = match open.last() {
            Some(last) if random.one_in(6) => open.first().unwrap_or(last),
            Some(last) => last,
            None => return self.counters(),
        };
        let graph = &self.graphs[pass.graph];
        let model = self
            .models
            .iter()
            .find(|model| model.id == graph.model)
            .unwrap();
        let mut experts = Vec::new();
        // The expert cache contains one in this many experts.
        let rarely_cached = *random.pick(&[1, 2, 9]);
        let looks_up_experts = random.one_in(2);
        for product in &graph.selections {
            let set = model
                .model
                .tensor(product.tensor)
                .unwrap()
                .expert_set
                .unwrap();
            let all = model.model.expert_set(set).unwrap().experts;
            let rare = *random.pick(&[2, 4, 30]);
            experts.push(UsedExperts {
                experts: (0..all).filter(|_| random.one_in(rare)).collect(),
                incomplete: random.one_in(4).then(|| random.pick(&REASONS).clone()),
                cached: (looks_up_experts && !random.one_in(4)).then(|| {
                    let cached = (0..all).filter(|_| random.one_in(rarely_cached));
                    cached.collect()
                }),
            });
        }
        let mut tables: Vec<TensorId> = Vec::new();
        for read in graph
            .reads
            .iter()
            .filter(|read| read.access == Access::Rows)
        {
            if !tables.contains(&read.tensor) {
                tables.push(read.tensor);
            }
        }
        let rows = tables.into_iter().map(|tensor| TableRows {
            tensor,
            rows: *random.pick(&[0, 1, 1, 2, 7, 1_000]),
        });
        let duration_ns = self.now.saturating_sub(pass.start_ns);
        Observation::PassEnded(PassEnded {
            call: pass.call,
            rows: rows.collect(),
            duration_ns: (!random.one_in(6)).then_some(duration_ns),
            experts,
            text: random.one_in(5).then(|| "word".to_owned()),
        })
    }

    fn page_runs(&mut self, index: usize, max: u32) -> Vec<PageRun> {
        let random = &mut self.random;
        let files = self.models[index].model.files();
        let mut runs = Vec::new();
        for _ in 0..random.below_u32(max) {
            let file = usize::try_from(random.below(2)).unwrap();
            let pages = files[file].size_bytes.div_ceil(self.page.bytes());
            let length = if random.one_in(3) { pages } else { 12 };
            let start = random.below(pages);
            runs.push(PageRun {
                file: FileIndex(u32::try_from(file).unwrap()),
                pages: PageRange {
                    start,
                    end: start + random.below(length),
                },
                folio_order: *random.pick(&[0, 0, 1, 2, 4, 9]),
            });
        }
        runs
    }

    /// Returns the pages for which a snapshot would now only report a total: all pages that are
    /// entirely inside the embedding table, inside another tensor that a graph has read by row, or
    /// inside a tensor without experts that no graph has named.
    fn totals_only_pages(&self, index: usize) -> Vec<(FileIndex, PageRange)> {
        let model = &self.models[index];
        let graphs = self.graphs.iter().filter(|graph| graph.model == model.id);
        let reads: Vec<&Read> = graphs.flat_map(|graph| &graph.reads).collect();
        let is_counted = |tensor: TensorId, has_experts: bool| {
            let mut access = reads.iter().filter(|read| read.tensor == tensor);
            let is_known = has_experts || access.clone().next().is_some();
            tensor == TensorId(0) || !is_known || access.any(|read| read.access == Access::Rows)
        };
        let tensors = model.model.tensors();
        let tensors = tensors.filter(|(id, tensor)| is_counted(*id, tensor.expert_set.is_some()));
        let pages =
            tensors.map(|(_, tensor)| (tensor.range.file, self.page.contained(&tensor.range)));
        pages.filter(|(_, pages)| !pages.is_empty()).collect()
    }

    /// Removes the pages in `counted` from these runs.
    fn without_pages(runs: Vec<PageRun>, counted: &[(FileIndex, PageRange)]) -> Vec<PageRun> {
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
    fn own_pages(&self, index: usize) -> Vec<(TensorId, u64)> {
        let tensors = self.models[index].model.tensors().map(|(id, tensor)| {
            let own = self.page.contained(&tensor.range);
            (id, (own.end - own.start) * self.page.bytes())
        });
        tensors.filter(|(_, bytes)| *bytes > 0).collect()
    }

    fn interval(&mut self) -> Observation {
        let index = self.any_model();
        let (read, evicted) = match self.random.one_in(3) {
            true => (Vec::new(), Vec::new()),
            false => (self.page_runs(index, 5), self.page_runs(index, 5)),
        };
        let has_direct_reads = self.random.one_in(4);
        let direct = match has_direct_reads {
            true => self.page_runs(index, 5),
            false => Vec::new(),
        };
        // Sometimes list pages that must not be listed.
        let counted = match self.random.one_in(20) {
            true => &[],
            false => &self.models[index].totals_only[..],
        };
        let [read, evicted, direct] =
            [read, evicted, direct].map(|runs| Generator::without_pages(runs, counted));
        let (mut tables, mut direct_tables) = (Vec::new(), Vec::new());
        for (tensor, bytes) in self.own_pages(index) {
            if self.random.one_in(5) {
                tables.push(TableTraffic {
                    tensor,
                    read_bytes: self.random.below(bytes),
                    evicted_bytes: self.random.below(bytes),
                });
            }
            if has_direct_reads && self.random.one_in(3) {
                let bytes = self.random.below(bytes);
                direct_tables.push(TableBytes { tensor, bytes });
            }
        }
        let random = &mut self.random;
        let mut calls = Vec::new();
        for pass in self.passes.iter().rev().take(3) {
            if !random.one_in(3) {
                calls.push(pass.call);
            }
        }
        if random.one_in(4) {
            calls.clear();
        }
        // The report can arrive after the next pass has begun.
        let before = self.passes.last().map_or(0, |pass| pass.start_ns);
        let at = if random.one_in(4) { before } else { self.now };
        Observation::Disk(DiskInterval {
            model: self.models[index].id,
            calls,
            end: Time(at.max(self.last_interval_end)),
            read,
            evicted,
            tables,
            direct,
            direct_tables,
            reread_bytes: *random.pick(&[0, 0, 512, 8_192]),
            other_bytes: *random.pick(&[0, 0, 4_096, u64::MAX]),
            uncertain: random.one_in(5),
        })
    }

    fn ram_snapshot(&mut self) -> Observation {
        let index = self.any_model();
        let mut pages = self.page_runs(index, 9);
        if !self.random.one_in(5) {
            pages = Generator::without_pages(pages, &self.totals_only_pages(index));
        }
        let mut tables = Vec::new();
        for (tensor, own_bytes) in self.own_pages(index) {
            let bytes = *self.random.pick(&[0, 0, own_bytes, own_bytes / 2]);
            if bytes > 0 {
                tables.push(TableBytes { tensor, bytes });
            }
        }
        let mut copies = Vec::new();
        for (tensor, info) in self.models[index].model.tensors() {
            for _ in 0..self.random.below(3) {
                let start = self.random.below(info.range.len_bytes());
                let end = start + self.random.below(info.range.len_bytes() - start + 1);
                copies.push(CopyRange { tensor, start, end });
            }
        }
        Observation::Ram(RamSnapshot {
            model: self.models[index].id,
            at: Time(self.now),
            pages,
            copies,
            tables,
        })
    }

    /// Returns a window with random results. Sometimes the model isn't loaded, which is an error.
    fn accessed_window(&mut self) -> Observation {
        let index = self.any_model();
        let random = &mut self.random;
        let model = &self.models[index];
        let lists = [
            UncheckedReason::RowsRevealText,
            UncheckedReason::RemovedEntry,
            UncheckedReason::SharedEntry,
            UncheckedReason::Changed,
            UncheckedReason::NotMapped,
        ];
        let mut unchecked: Vec<(UncheckedReason, PieceList)> =
            lists.map(|reason| (reason, PieceList::default())).to_vec();
        let mut accessed = PieceList::default();
        // Selects one of the lists, or none if no access was seen.
        let mut select =
            |random: &mut Random, add: &mut dyn FnMut(&mut PieceList)| match random.below(9) {
                0..=2 => add(&mut accessed),
                3..=5 => add(&mut unchecked[usize::try_from(random.below(5)).unwrap()].1),
                _ => {}
            };
        for (tensor, info) in model.model.tensors() {
            // The tensors of an expert set are normally checked by expert.
            if info.expert_set.is_none() || random.one_in(9) {
                select(random, &mut |list| list.tensors.push(tensor));
            }
        }
        for set in model.model.expert_sets() {
            for expert in 0..set.experts {
                let tensor = *random.pick(&set.tensors);
                select(random, &mut |list| match list.experts.last_mut() {
                    Some((last, experts)) if *last == tensor => experts.push(expert),
                    _ => list.experts.push((tensor, vec![expert])),
                });
            }
        }
        let start = self.now.saturating_sub(random.below(2_000_000_000));
        Observation::Accessed(AccessedWindow {
            model: model.id,
            start: Time(start),
            end: Time(self.now),
            accessed,
            unchecked,
        })
    }

    /// Returns a change in the load state of a random model.
    fn load_state(&mut self) -> Observation {
        let index = self.any_model();
        let (model, at) = (self.models[index].id, Time(self.now));
        match self.random.below(3) {
            0 => Observation::ModelLoading { model, at },
            1 => Observation::ModelLoaded { model, at },
            _ => Observation::ModelUnloaded { model, at },
        }
    }

    fn counters(&mut self) -> Observation {
        let random = &mut self.random;
        let before = self.counters;
        Observation::Counters(ProcessCounters {
            at: Time(self.now),
            cpu_ns: before.cpu_ns + random.pick(&[0, 1_000, 5_000_000_000]),
            read_bytes: before.read_bytes + random.pick(&[0, 0, 4_096]),
            swap_bytes: *random.pick(&[0, 0, 4_096]),
        })
    }

    /// Usually one of the sources that the queries depend on, and it works most of the time.
    fn source_change(&mut self) -> Observation {
        let random = &mut self.random;
        let is_working = !random.one_in(3);
        Observation::SourceChanged {
            source: *random.pick(&[Source::Disk, Source::Accessed, Source::Ram]),
            state: match is_working {
                true => SourceState::Working,
                false => SourceState::Unavailable(random.pick(&REASONS).clone()),
            },
            at: Time(self.now),
        }
    }

    /// Changes one thing in the observation, which usually makes it invalid.
    fn damaged(&mut self, mut observation: Observation) -> Observation {
        let random = &mut self.random;
        match &mut observation {
            Observation::ModelFound { model, .. }
            | Observation::ModelLoading { model, .. }
            | Observation::ModelLoaded { model, .. }
            | Observation::ModelUnloaded { model, .. } => model.0 = random.below_u32(5),
            Observation::Graph(graph) => match random.below(5) {
                0 => graph.model.0 += 1,
                1 => graph.graph.0 = 1,
                2 => graph.matched += 2,
                3 => graph.selections.truncate(1),
                _ => graph.reads.push(Read {
                    tensor: TensorId(random.below_u32(12)),
                    access: *random.pick(&[Access::Whole, Access::Rows, Access::Experts]),
                    location: Location::File,
                }),
            },
            Observation::LocationsFound(found) => match random.below(2) {
                0 => found.model.0 = random.below_u32(5),
                _ => {
                    let tensor = TensorId(random.below_u32(12));
                    found.tensors.push((tensor, Location::Copied));
                }
            },
            Observation::PassBegan(pass) => match random.below(3) {
                0 => pass.graph.0 += 90,
                1 => pass.at.0 = 0,
                _ => pass.call.0 = pass.call.0.saturating_sub(1 + random.below(2)),
            },
            Observation::PassEnded(end) => match random.below(6) {
                0 => end.call.0 += 900,
                1 => end.rows.clear(),
                2 => end.experts.truncate(1),
                3 => end
                    .experts
                    .iter_mut()
                    .for_each(|experts| experts.experts.push(69)),
                4 => end
                    .experts
                    .iter_mut()
                    .for_each(|experts| experts.cached = Some([69].into_iter().collect())),
                _ => end.rows.extend(end.rows.clone()),
            },
            Observation::Disk(interval) => match random.below(4) {
                0 => interval.end.0 = 0,
                1 => interval.calls.push(CallId(self.calls + 900)),
                2 => interval
                    .read
                    .push(run(random.below_u32(3), 1 << 60, (1 << 60) + 9)),
                _ => interval.evicted.push(run(random.below_u32(3), 3, 1 << 60)),
            },
            Observation::Accessed(window) => match random.below(4) {
                0 => window.model.0 = random.below_u32(5),
                1 => window.start.0 = window.end.0 + random.below(2),
                2 => {
                    let tensor = TensorId(random.below_u32(12));
                    window.accessed.tensors.push(tensor);
                }
                _ => {
                    let (tensor, expert) = (random.below_u32(12), random.below_u32(90));
                    let experts = &mut window.accessed.experts;
                    experts.push((TensorId(tensor), vec![expert]));
                }
            },
            Observation::Ram(ram) => match random.below(3) {
                0 => ram.pages.push(run(0, 9, 2)),
                1 => ram.tables.push(TableBytes {
                    tensor: TensorId(random.below_u32(12)),
                    bytes: 1 << 60,
                }),
                _ => ram.copies.push(CopyRange {
                    tensor: TensorId(random.below_u32(12)),
                    start: 0,
                    end: random.below(9_000),
                }),
            },
            _ => {}
        }
        observation
    }

    /// Returns random pieces of this model for a query.
    pub fn random_pieces(random: &mut Random, model: &Model) -> Vec<Piece> {
        let several = if random.one_in(3) { 4 } else { 1 };
        let tensors = u32::try_from(model.tensors().count()).unwrap();
        let one = |random: &mut Random| {
            let tensor = TensorId(random.below_u32(tensors));
            match random.below(6) {
                0 => Piece::Tensor(tensor),
                1 | 2 => Piece::Expert {
                    set: SetId(random.below_u32(2)),
                    expert: random.below_u32(9),
                },
                3 => Piece::Slice {
                    tensor,
                    expert: *random.pick(&[0, 1, 2, 63, 64, 69]),
                },
                4 => Piece::Rows {
                    tensor,
                    first: random.below(9),
                    count: random.below(90),
                },
                _ => Piece::Bytes {
                    tensor,
                    start: random.below(3_000),
                    end: random.below(9_000),
                },
            }
        };
        (0..several).map(|_| one(random)).collect()
    }
}

fn run(file: u32, start: u64, end: u64) -> PageRun {
    PageRun {
        file: FileIndex(file),
        pages: PageRange { start, end },
        folio_order: 0,
    }
}
