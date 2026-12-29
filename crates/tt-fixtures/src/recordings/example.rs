//! The example recording that is part of the repository. It covers every location and every kind of
//! answer, and it's slow enough to watch.
//!
//! The model has 42 tensors, too many to choose the pages by hand. Instead, a small simulation of
//! the page cache reads what a pass needs and evicts the least recently used folios.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use super::{
    Header, RecordingBuilder, Scenario, expert_tensor, idle_interval, known_experts,
    pages_in_folios, reads, tensor,
};
use crate::event::{
    Access, DiskInterval, ExpertSelection, Graph, Location, Model, PageRun, RamSnapshot, Tensor,
    UsedExperts,
};
use crate::numbers::Numbers;
use crate::{ExpectedSourceState, Part, UnknownReason};

const PAGE: u64 = 4096;
/// Folio order: the page cache reads and evicts four pages at a time.
const FOLIO_ORDER: u32 = 2;
const FOLIO_PAGES: u64 = 4;
/// Number of folios that fit into RAM. The file has 69, and the passes read 29 of them.
const MAX_CACHED_FOLIOS: usize = 22;

const LAYERS: usize = 4;
const EXPERTS: u32 = 8;
const USED: usize = 2;

/// The tensors of a layer, in the order of the file.
const TENSORS: [&str; 10] = [
    "attn_norm",
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_output",
    "ffn_norm",
    "ffn_gate_inp",
    "ffn_gate_exps",
    "ffn_down_exps",
    "ffn_up_exps",
];
const TABLE: usize = 0;
const LAST_NORM: usize = 1 + LAYERS * TENSORS.len();

/// Index of a tensor in the model.
fn tensor_index(layer: usize, kind: usize) -> usize {
    1 + layer * TENSORS.len() + kind
}

fn main_model() -> Model {
    let mut tensors = vec![tensor("token_embd.weight", &[64, 256], 0)];
    for layer in 0..LAYERS {
        tensors.extend(TENSORS.map(|kind| {
            let name = format!("blk.{layer}.{kind}.weight");
            match kind {
                "attn_norm" | "ffn_norm" => tensor(&name, &[64], 0),
                "ffn_gate_inp" => tensor(&name, &[64, u64::from(EXPERTS)], 0),
                "ffn_down_exps" => expert_tensor(&name, [32, 64], EXPERTS, 0),
                "ffn_gate_exps" | "ffn_up_exps" => expert_tensor(&name, [64, 32], EXPERTS, 0),
                _ => tensor(&name, &[64, 64], 0),
            }
        }));
    }
    tensors.push(tensor("output_norm.weight", &[64], 0));
    let mut end = 3456;
    for tensor in &mut tensors {
        tensor.offset_bytes = end;
        end += tensor.size_bytes;
    }
    Model {
        number: 1,
        found_ns: 0,
        name: "Example",
        architecture: "llama",
        experts_used: vec![2],
        value_experts_used: Vec::new(),
        read_ahead_bytes: None,
        files: vec![("example.gguf", end)],
        tensors,
        scheduler: 1,
        scheduler_changes: Vec::new(),
        is_draft: false,
    }
}

/// The draft model. It has three tensors of one page each, pages 1 to 3.
fn draft_model() -> Model {
    Model {
        number: 2,
        name: "Example-Helper",
        experts_used: Vec::new(),
        files: vec![("helper.gguf", 4 * PAGE)],
        tensors: vec![
            tensor("token_embd.weight", &[4, 256], PAGE),
            tensor("blk.0.attn_output.weight", &[32, 32], 2 * PAGE),
            tensor("output.weight", &[4, 256], 3 * PAGE),
        ],
        scheduler: 2,
        scheduler_changes: Vec::new(),
        is_draft: true,
        ..main_model()
    }
}

/// Location of a tensor. The first layer is repacked as far as llama.cpp supports it, the second
/// one is read from the file, the third one is copied, and the last one is on the GPU.
fn location(layer: usize, kind: usize) -> Location {
    match (layer, TENSORS[kind]) {
        (0, "attn_norm" | "ffn_norm" | "ffn_gate_inp" | "ffn_down_exps") | (1, _) => Location::File,
        (0, _) => Location::Repacked,
        (2, "attn_k") => Location::Unknown,
        (2, _) => Location::Copied,
        _ => Location::Gpu,
    }
}

/// A graph of the main model. The embedding table is also the output matrix. If no logits are
/// requested, only rows of it are read, and the last layer has nothing to compute after its
/// attention.
fn graph(number: u32, has_output: bool) -> Graph {
    let mut accesses = vec![(TABLE, Access::Rows, Location::File)];
    for layer in 0..LAYERS {
        for (kind, name) in TENSORS.iter().enumerate() {
            let access = match name.ends_with("exps") {
                true => Access::Experts,
                false => Access::Whole,
            };
            let is_idle = !has_output && layer == LAYERS - 1 && name.starts_with("ffn");
            if access == Access::Experts || !is_idle {
                accesses.push((tensor_index(layer, kind), access, location(layer, kind)));
            }
        }
    }
    if has_output {
        accesses.push((LAST_NORM, Access::Whole, Location::File));
        accesses.push((TABLE, Access::Whole, Location::Repacked));
    }
    let set = |layer| ExpertSelection {
        tensors: (0..TENSORS.len())
            .filter(|kind| TENSORS[*kind].ends_with("exps"))
            .map(|kind| tensor_index(layer, kind))
            .collect(),
        used_per_token: 2,
    };
    Graph {
        number,
        model: 1,
        scheduler: 1,
        reads: reads(&accesses),
        selections: (0..LAYERS).map(set).collect(),
        cache_bytes: Some(262144),
    }
}

/// Simulates the engine and the page cache, and writes down what tensortop would see.
struct Simulation {
    recording: RecordingBuilder,
    numbers: Numbers,
    model: Model,
    /// Folios in RAM, least recently used first.
    in_ram: Vec<u64>,
    /// Intervals that haven't been written yet.
    pending_intervals: Vec<DiskInterval>,
    cpu_ns: u64,
    read_bytes: u64,
    swap_bytes: u64,
}

impl Simulation {
    /// Advances the clock by this many milliseconds while `threads` threads compute. The process
    /// counters are sampled once a second.
    fn advance(&mut self, ms: u64, threads: u64) {
        for _ in 0..ms {
            self.recording.at += 1_000_000;
            self.cpu_ns += threads * 1_000_000;
            if self.recording.at.is_multiple_of(1_000_000_000) {
                self.recording
                    .counters(self.cpu_ns, self.read_bytes, self.swap_bytes);
            }
        }
    }

    fn write_intervals(&mut self) {
        for disk in self.pending_intervals.drain(..) {
            self.recording.disk(disk);
        }
    }

    /// Takes a RAM snapshot. If `graphs` is empty, the pages inside a tensor without experts are
    /// only reported as a total. `swapped` contains the copies that are partly swapped out, and how
    /// many bytes at their start are still in RAM.
    fn snapshot(&mut self, graphs: &[Graph], swapped: &[(usize, u64)]) {
        let folios = self.in_ram.iter().copied().collect();
        let (pages, counted) = self.runs_and_totals(&folios, graphs.is_empty());
        let all_reads = graphs.iter().flat_map(|graph| &graph.reads);
        let copies: BTreeSet<usize> = all_reads
            .filter(|read| matches!(read.location, Location::Repacked | Location::Copied))
            .map(|read| read.tensor)
            .collect();
        let end = |tensor: usize| {
            let part = swapped.iter().find(|(other, _)| *other == tensor);
            part.map_or(self.model.tensors[tensor].size_bytes, |(_, end)| *end)
        };
        let copies = copies.into_iter().map(|tensor| (tensor, 0, end(tensor)));
        let copies = copies.filter(|(_, start, end)| start < end).collect();
        self.recording.ram(RamSnapshot {
            model: 1,
            at: 0,
            pages,
            copies,
            tables: counted.into_iter().collect(),
        });
    }

    /// Converts folios to the form that a line has: runs of pages, and the size of the pages that
    /// are only reported as a total.
    fn runs_and_totals(
        &self,
        folios: &BTreeSet<u64>,
        without_list: bool,
    ) -> (Vec<PageRun>, BTreeMap<usize, u64>) {
        let hidden = |page: u64| {
            let mut tensors = self.model.tensors.iter().enumerate();
            let whole = |tensor: &Tensor| {
                let end = tensor.offset_bytes + tensor.size_bytes;
                tensor.offset_bytes <= page * PAGE && (page + 1) * PAGE <= end
            };
            let found = tensors.find(|(_, tensor)| whole(tensor));
            // A tensor with experts can't be an embedding table.
            let may_be_table = |tensor: &Tensor| without_list && tensor.experts.is_none();
            found.filter(|(tensor, info)| *tensor == TABLE || may_be_table(info))
        };
        let mut runs: Vec<PageRun> = Vec::new();
        let mut counted = BTreeMap::new();
        for page in folios
            .iter()
            .flat_map(|folio| folio * FOLIO_PAGES..(folio + 1) * FOLIO_PAGES)
        {
            if let Some((tensor, _)) = hidden(page) {
                *counted.entry(tensor).or_default() += PAGE;
            } else if let Some(run) = runs.last_mut().filter(|run| run.first + run.pages == page) {
                run.pages += 1;
            } else {
                runs.push(pages_in_folios(page, 1, FOLIO_ORDER));
            }
        }
        (runs, counted)
    }

    /// The line for an interval of the main model in which these folios were read and evicted.
    fn interval(
        &self,
        calls: &[u64],
        read: &BTreeSet<u64>,
        evicted: &BTreeSet<u64>,
    ) -> DiskInterval {
        let (read, read_totals) = self.runs_and_totals(read, false);
        let (evicted, left) = self.runs_and_totals(evicted, false);
        let of_table = |counted: &BTreeMap<usize, u64>| counted.get(&TABLE).copied().unwrap_or(0);
        let mut tables = vec![(TABLE, of_table(&read_totals), of_table(&left))];
        tables.retain(|(_, read_totals, left)| read_totals + left > 0);
        DiskInterval {
            read,
            evicted,
            tables,
            ..idle_interval(1, calls)
        }
    }

    /// Evicts the least recently used folios until only `room` of them are left.
    fn evict_until(&mut self, room: usize) -> BTreeSet<u64> {
        let limit_reached = self.in_ram.len().saturating_sub(room);
        self.in_ram.drain(..limit_reached).collect()
    }

    /// Another program reads these folios while the last pass is running, so it's unknown which of
    /// the two caused the reads.
    fn read_by_other_program(&mut self, folios: Range<u64>) {
        let new: BTreeSet<u64> = folios
            .filter(|folio| !self.in_ram.contains(folio))
            .collect();
        self.in_ram.extend(&new);
        let (read, _) = self.runs_and_totals(&new, false);
        if let Some(interval) = self.pending_intervals.first_mut() {
            interval.read.extend(read);
            interval.read.sort_by_key(|run| run.first);
            interval.uncertain = true;
        }
    }

    /// Chooses the experts that a pass uses in every layer. Some experts are used more often than
    /// others, and these are different ones in every layer.
    fn choose(&mut self, tokens: u32) -> Vec<BTreeSet<u32>> {
        let mut experts = Vec::new();
        for layer in (0..EXPERTS).take(LAYERS) {
            let mut of_layer = BTreeSet::new();
            for _ in 0..tokens {
                let mut of_token = BTreeSet::new();
                while of_token.len() < USED {
                    let ranks = [0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 6, 7];
                    let rank = ranks[usize::from(self.numbers.bytes()[0] % 16)];
                    of_token.insert((rank * 3 + layer) % EXPERTS);
                }
                of_layer.extend(of_token);
            }
            experts.push(of_layer);
        }
        experts
    }

    /// Folios of the file that a pass needs.
    fn needed_folios(
        &mut self,
        graph: &Graph,
        tokens: u32,
        experts: &[BTreeSet<u32>],
    ) -> BTreeSet<u64> {
        let mut needed = BTreeSet::new();
        for read in graph
            .reads
            .iter()
            .filter(|read| read.location == Location::File)
        {
            let tensor = &self.model.tensors[read.tensor];
            let pieces: Vec<(u64, u64)> = match read.access {
                Access::Whole => vec![(0, tensor.size_bytes)],
                Access::Rows => (0..tokens)
                    .map(|_| (u64::from(self.numbers.bytes()[0]), tensor.row_bytes()))
                    .collect(),
                Access::Experts => experts[(read.tensor - 1) / TENSORS.len()]
                    .iter()
                    .map(|expert| (u64::from(*expert), tensor.slice_bytes()))
                    .collect(),
            };
            for (number, size_bytes) in pieces {
                let start = tensor.offset_bytes + number * size_bytes;
                let first = start / PAGE / FOLIO_PAGES;
                needed.extend(first..=(start + size_bytes - 1) / PAGE / FOLIO_PAGES);
            }
        }
        needed
    }

    /// Adds a pass of the main model. With `sum`, it begins before the interval of the
    /// previous pass has been reported, so both share one. A pass that takes longer than a second
    /// has two intervals.
    fn pass(
        &mut self,
        graph: &Graph,
        (tokens, outputs): (u32, u32),
        ms: u64,
        text: &'static str,
        sum: bool,
    ) -> u64 {
        let call = self.recording.begin(graph.number, tokens, outputs);
        let mut calls = vec![call];
        if sum {
            calls.insert(0, call - 1);
            self.pending_intervals = vec![idle_interval(2, &calls)];
        } else {
            self.write_intervals();
        }
        let used_experts = self.choose(tokens);
        let needed = self.needed_folios(graph, tokens, &used_experts);
        let read = needed
            .iter()
            .filter(|folio| !self.in_ram.contains(folio))
            .copied()
            .collect::<BTreeSet<u64>>();
        self.read_bytes += read.iter().map(|_| FOLIO_PAGES * PAGE).sum::<u64>();
        self.in_ram.retain(|folio| !needed.contains(folio));
        self.in_ram.extend(&needed);
        let evicted = self.evict_until(MAX_CACHED_FOLIOS);
        if ms > 1000 {
            let first = self.interval(&calls, &read, &BTreeSet::new());
            self.advance(1000, 7);
            self.recording.disk(first);
            self.pending_intervals
                .push(self.interval(&calls, &BTreeSet::new(), &evicted));
            self.advance(ms - 1000, 7);
        } else {
            self.pending_intervals
                .insert(0, self.interval(&calls, &read, &evicted));
            self.advance(ms, 7);
        }
        let mut experts: Vec<UsedExperts> = used_experts
            .iter()
            .map(|experts| known_experts(&experts.iter().copied().collect::<Vec<u32>>()))
            .collect();
        // The last layer is computed on the GPU, so its experts are unknown. If no logits are
        // requested, there is nothing to compute.
        experts[LAYERS - 1] = UsedExperts {
            experts: Vec::new(),
            incomplete: (outputs > 0).then_some(UnknownReason::OnGpu),
        };
        self.recording
            .end(call, experts, vec![(TABLE, u64::from(tokens))]);
        self.recording.text(text);
        call
    }

    /// Adds a pass of the draft model, whose file is always in RAM.
    fn draft_pass(&mut self, tokens: u32) {
        let call = self.recording.begin(3, tokens, 1);
        self.write_intervals();
        self.pending_intervals.push(idle_interval(2, &[call]));
        self.advance(40, 7);
        self.recording
            .end(call, Vec::new(), vec![(TABLE, u64::from(tokens))]);
    }

    /// The draft model proposes two tokens, and the main model checks them together with the one
    /// that it has sampled itself.
    fn generate_pass(&mut self, graph: &Graph, text: &'static str, sum: bool) -> u64 {
        self.draft_pass(1);
        self.draft_pass(1);
        self.pass(graph, (3, 3), 420, text, sum)
    }
}

/// A question, its answer, a pause, and a second question whose first attempt fails.
pub(super) fn example() -> Scenario {
    let mut show = Simulation {
        recording: RecordingBuilder::new(),
        numbers: Numbers::new(),
        model: main_model(),
        // Loading has left the end of the file in RAM. The engine reads hardly anything from that
        // part of the file.
        in_ram: (40..69).collect(),
        pending_intervals: Vec::new(),
        cpu_ns: 4_000_000_000,
        read_bytes: 1_146_880,
        swap_bytes: 0,
    };
    let (read_pattern, answering) = (graph(1, false), graph(2, true));
    show.recording.model(main_model());
    show.recording.model(draft_model());
    show.snapshot(&[], &[]);
    show.advance(2300, 0);

    show.recording.graph(read_pattern.clone());
    show.snapshot(std::slice::from_ref(&read_pattern), &[]);
    show.pass(&read_pattern, (4, 0), 650, "Why is the sky", false);
    show.recording.graph(answering.clone());
    show.pass(&answering, (2, 1), 1300, " blue?", false);
    show.recording.graph(Graph {
        number: 3,
        model: 2,
        scheduler: 2,
        reads: reads(&[
            (0, Access::Rows, Location::File),
            (1, Access::Whole, Location::File),
            (2, Access::Whole, Location::File),
        ]),
        selections: Vec::new(),
        cache_bytes: Some(16384),
    });
    show.recording.ram(RamSnapshot {
        model: 2,
        at: 0,
        pages: vec![
            pages_in_folios(0, 1, FOLIO_ORDER),
            pages_in_folios(2, 2, FOLIO_ORDER),
        ],
        copies: Vec::new(),
        tables: vec![(0, PAGE)],
    });
    show.draft_pass(6);
    show.generate_pass(&answering, " The sky is", false);
    show.generate_pass(&answering, " blue because the", true);
    show.generate_pass(&answering, " air scatters blue", false);
    // Another program reads the model file too.
    show.generate_pass(&answering, " light more than", false);
    show.read_by_other_program(50..54);
    // One event of the next pass is lost because the buffer is full. It contained an expert of the
    // second layer.
    let call = show.pass(&answering, (1, 1), 300, " red", false);
    show.recording.drop_expert(call, 1);
    show.recording.lost("experts", 1);
    show.pass(&answering, (1, 1), 300, " light.", false);

    // The engine is idle. Other programs need memory, so more of the file is evicted, and some of
    // the copies are swapped out.
    show.advance(1000, 0);
    show.write_intervals();
    show.advance(500, 0);
    let evicted = show.evict_until(12);
    let interval = show.interval(&[], &BTreeSet::new(), &evicted);
    show.recording.disk(interval);
    show.swap_bytes = 16384 + 32768;
    show.recording.source(
        "accessed",
        ExpectedSourceState::Unavailable(UnknownReason::KernelLacks(
            "idle page tracking".to_owned(),
        )),
    );
    show.advance(1300, 0);
    let graphs = [read_pattern, answering.clone()];
    show.snapshot(
        &graphs,
        &[(tensor_index(2, 3), 0), (tensor_index(2, 7), 32768)],
    );

    // The next question needs all of this again, including what was swapped out.
    show.pass(&answering, (4, 1), 600, " And at sunset?", false);
    for interval in &mut show.pending_intervals {
        interval.other_bytes = show.swap_bytes;
    }
    show.read_bytes += show.swap_bytes;
    show.swap_bytes = 0;
    show.draft_pass(4);
    show.snapshot(&graphs, &[]);
    // This pass fails, so its end is never reported.
    show.generate_pass(&answering, " Then the light", false);
    show.recording.events.pop();
    show.pass(&answering, (5, 1), 700, " And at sunset, please?", false);
    show.draft_pass(5);
    show.generate_pass(&answering, " Then the light", false);
    show.generate_pass(&answering, " has a longer", false);
    show.pass(&answering, (1, 1), 300, " way.", false);
    show.advance(1000, 0);
    show.write_intervals();
    show.advance(1700, 0);
    show.recording.exited();

    Scenario {
        label: "example",
        header: Header::header_with_text(),
        events: show.recording.events,
        engine_states: show.recording.engine_states,
        parts: vec![(1, parts()), (2, vec![Part::WholeModel])],
        after: vec![2, 7, 14],
        add_unknown_keys: false,
    }
}

/// Tensors and experts in every location.
fn parts() -> Vec<Part> {
    let tensor = |layer: usize, kind: &str| format!("blk.{layer}.{kind}.weight");
    let expert = |layer, expert| Part::Expert {
        tensors: ["ffn_gate_exps", "ffn_down_exps", "ffn_up_exps"]
            .map(|kind| tensor(layer, kind))
            .to_vec(),
        expert,
    };
    vec![
        Part::WholeModel,
        Part::Tensor("token_embd.weight".to_owned()),
        Part::Tensor(tensor(0, "attn_q")),
        Part::Tensor(tensor(1, "attn_q")),
        Part::Tensor(tensor(2, "attn_k")),
        expert(0, 0),
        expert(1, 4),
        expert(2, 1),
        expert(3, 3),
    ]
}
