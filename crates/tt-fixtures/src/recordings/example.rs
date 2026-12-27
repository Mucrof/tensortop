//! The recording that stands in the repository. It has every home and every kind of answer, and it
//! goes on slowly enough to be watched.
//!
//! The model has 42 tensors, so nobody chooses pages by hand here. A small imitation of the kernel
//! reads what a pass needs and drops what was needed longest ago.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use super::{Head, Story, Teller, known, pages_in_units, quiet, reads, stack, tensor};
use crate::numbers::Numbers;
use crate::story::{Chosen, Disk, Home, How, List, Model, Ram, Run, Set, Tensor};
use crate::{MadeState, Part, Why};

const PAGE: u64 = 4096;
/// The kernel reads and drops four pages at once: 2 to the power of this.
const UNIT: u32 = 2;
const UNIT_PAGES: u64 = 4;
/// So many units find room in RAM. The file has 69, and the passes read 29 of them.
const ROOM: usize = 22;

const LAYERS: usize = 4;
const EXPERTS: u32 = 8;
const USED: usize = 2;

/// The tensors of a layer, in the order of the file.
const KINDS: [&str; 10] = [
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
const LAST_NORM: usize = 1 + LAYERS * KINDS.len();

/// The place of a tensor in the model.
fn place(layer: usize, kind: usize) -> usize {
    1 + layer * KINDS.len() + kind
}

fn main_model() -> Model {
    let mut tensors = vec![tensor("token_embd.weight", &[64, 256], 0)];
    for layer in 0..LAYERS {
        tensors.extend(KINDS.map(|kind| {
            let name = format!("blk.{layer}.{kind}.weight");
            match kind {
                "attn_norm" | "ffn_norm" => tensor(&name, &[64], 0),
                "ffn_gate_inp" => tensor(&name, &[64, u64::from(EXPERTS)], 0),
                "ffn_down_exps" => stack(&name, [32, 64], EXPERTS, 0),
                "ffn_gate_exps" | "ffn_up_exps" => stack(&name, [64, 32], EXPERTS, 0),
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
        at: 0,
        name: "Example",
        architecture: "llama",
        experts_used: vec![2],
        value_experts_used: Vec::new(),
        read_ahead_bytes: None,
        files: vec![("example.gguf", end)],
        tensors,
        scheduler: 1,
        later: Vec::new(),
        helps: false,
    }
}

/// One page for each of its three tensors, pages 1 to 3.
fn helper() -> Model {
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
        later: Vec::new(),
        helps: true,
        ..main_model()
    }
}

/// Where the engine reads a tensor of a layer. The first layer is converted as far as the engine
/// can, the second one stays in the file, the third one is copied, and the GPU has the last one.
fn home(layer: usize, kind: usize) -> Home {
    match (layer, KINDS[kind]) {
        (0, "attn_norm" | "ffn_norm" | "ffn_gate_inp" | "ffn_down_exps") | (1, _) => Home::File,
        (0, _) => Home::Converted,
        (2, "attn_k") => Home::Unknown,
        (2, _) => Home::Copied,
        _ => Home::Gpu,
    }
}

/// The token table is the output matrix as well. In a pass without an output nobody reads it whole,
/// and the last layer has nothing to do behind its attention.
fn list(number: u32, has_output: bool) -> List {
    let mut ways = vec![(TABLE, How::Rows, Home::File)];
    for layer in 0..LAYERS {
        for (kind, name) in KINDS.iter().enumerate() {
            let how = match name.ends_with("exps") {
                true => How::Experts,
                false => How::Whole,
            };
            let is_idle = !has_output && layer == LAYERS - 1 && name.starts_with("ffn");
            if how == How::Experts || !is_idle {
                ways.push((place(layer, kind), how, home(layer, kind)));
            }
        }
    }
    if has_output {
        ways.push((LAST_NORM, How::Whole, Home::File));
        ways.push((TABLE, How::Whole, Home::Converted));
    }
    let set = |layer| Set {
        tensors: (0..KINDS.len())
            .filter(|kind| KINDS[*kind].ends_with("exps"))
            .map(|kind| place(layer, kind))
            .collect(),
        used_per_token: 2,
    };
    List {
        number,
        model: 1,
        scheduler: 1,
        reads: reads(&ways),
        sets: (0..LAYERS).map(set).collect(),
        cache_bytes: Some(262144),
    }
}

/// The engine, the kernel, and somebody who watches both.
struct Show {
    tell: Teller,
    numbers: Numbers,
    model: Model,
    /// The units in RAM, the one that was needed last at the end.
    in_ram: Vec<u64>,
    /// Periods that have not been told yet.
    waiting: Vec<Disk>,
    cpu_ns: u64,
    read_bytes: u64,
    swap_bytes: u64,
}

impl Show {
    /// Time goes by, in milliseconds, while so many threads compute. Once a second somebody looks at
    /// the counters.
    fn time(&mut self, ms: u64, threads: u64) {
        for _ in 0..ms {
            self.tell.at += 1_000_000;
            self.cpu_ns += threads * 1_000_000;
            if self.tell.at.is_multiple_of(1_000_000_000) {
                self.tell
                    .alive(self.cpu_ns, self.read_bytes, self.swap_bytes);
            }
        }
    }

    fn tell_periods(&mut self) {
        for disk in self.waiting.drain(..) {
            self.tell.disk(disk);
        }
    }

    /// Looks at everything that is in RAM. Without a list, all that lies wholly in one tensor is
    /// only counted. `swapped` names copies, and how many of their first bytes are not swapped out.
    fn look(&mut self, lists: &[List], swapped: &[(usize, u64)]) {
        let units = self.in_ram.iter().copied().collect();
        let (pages, counted) = self.told(&units, lists.is_empty());
        let all_reads = lists.iter().flat_map(|list| &list.reads);
        let copies: BTreeSet<usize> = all_reads
            .filter(|read| matches!(read.home, Home::Converted | Home::Copied))
            .map(|read| read.tensor)
            .collect();
        let end = |tensor: usize| {
            let part = swapped.iter().find(|(other, _)| *other == tensor);
            part.map_or(self.model.tensors[tensor].size_bytes, |(_, end)| *end)
        };
        let copies = copies.into_iter().map(|tensor| (tensor, 0, end(tensor)));
        let copies = copies.filter(|(_, start, end)| start < end).collect();
        self.tell.ram(Ram {
            model: 1,
            at: 0,
            pages,
            copies,
            tables: counted.into_iter().collect(),
        });
    }

    /// How a line tells these units: as runs of pages, and as the bytes of the pages that it only
    /// counts.
    fn told(&self, units: &BTreeSet<u64>, without_list: bool) -> (Vec<Run>, BTreeMap<usize, u64>) {
        let hidden = |page: u64| {
            let mut tensors = self.model.tensors.iter().enumerate();
            let whole = |tensor: &Tensor| {
                let end = tensor.offset_bytes + tensor.size_bytes;
                tensor.offset_bytes <= page * PAGE && (page + 1) * PAGE <= end
            };
            let found = tensors.find(|(_, tensor)| whole(tensor));
            // Whatever holds experts is no table.
            let may_be_table = |of: &Tensor| without_list && of.experts.is_none();
            found.filter(|(tensor, of)| *tensor == TABLE || may_be_table(of))
        };
        let mut runs: Vec<Run> = Vec::new();
        let mut counted = BTreeMap::new();
        for page in units
            .iter()
            .flat_map(|unit| unit * UNIT_PAGES..(unit + 1) * UNIT_PAGES)
        {
            if let Some((tensor, _)) = hidden(page) {
                *counted.entry(tensor).or_default() += PAGE;
            } else if let Some(run) = runs.last_mut().filter(|run| run.first + run.pages == page) {
                run.pages += 1;
            } else {
                runs.push(pages_in_units(page, 1, UNIT));
            }
        }
        (runs, counted)
    }

    /// The line for a period of the main model in which these units came and left.
    fn period(&self, calls: &[u64], read: &BTreeSet<u64>, gone: &BTreeSet<u64>) -> Disk {
        let (read, came) = self.told(read, false);
        let (gone, left) = self.told(gone, false);
        let of_table = |counted: &BTreeMap<usize, u64>| counted.get(&TABLE).copied().unwrap_or(0);
        let mut tables = vec![(TABLE, of_table(&came), of_table(&left))];
        tables.retain(|(_, came, left)| came + left > 0);
        Disk {
            read,
            gone,
            tables,
            ..quiet(1, calls)
        }
    }

    /// Drops what was needed longest ago, until there is room.
    fn drop_until(&mut self, room: usize) -> BTreeSet<u64> {
        let too_many = self.in_ram.len().saturating_sub(room);
        self.in_ram.drain(..too_many).collect()
    }

    /// Another program reads these units while the last pass runs, so nobody can say which of the two
    /// needed them.
    fn somebody_else_reads(&mut self, units: Range<u64>) {
        let new: BTreeSet<u64> = units.filter(|unit| !self.in_ram.contains(unit)).collect();
        self.in_ram.extend(&new);
        let (read, _) = self.told(&new, false);
        if let Some(period) = self.waiting.first_mut() {
            period.read.extend(read);
            period.read.sort_by_key(|run| run.first);
            period.uncertain = true;
        }
    }

    /// The experts of every layer that a pass uses. Some are more popular than others, and every
    /// layer has other ones.
    fn choose(&mut self, tokens: u32) -> Vec<BTreeSet<u32>> {
        let mut chosen = Vec::new();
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
            chosen.push(of_layer);
        }
        chosen
    }

    /// The units of the file that hold what a pass reads there.
    fn needed(&mut self, list: &List, tokens: u32, chosen: &[BTreeSet<u32>]) -> BTreeSet<u64> {
        let mut needed = BTreeSet::new();
        for read in list.reads.iter().filter(|read| read.home == Home::File) {
            let tensor = &self.model.tensors[read.tensor];
            let pieces: Vec<(u64, u64)> = match read.how {
                How::Whole => vec![(0, tensor.size_bytes)],
                How::Rows => (0..tokens)
                    .map(|_| (u64::from(self.numbers.bytes()[0]), tensor.row_bytes()))
                    .collect(),
                How::Experts => chosen[(read.tensor - 1) / KINDS.len()]
                    .iter()
                    .map(|expert| (u64::from(*expert), tensor.slice_bytes()))
                    .collect(),
            };
            for (number, size_bytes) in pieces {
                let start = tensor.offset_bytes + number * size_bytes;
                let first = start / PAGE / UNIT_PAGES;
                needed.extend(first..=(start + size_bytes - 1) / PAGE / UNIT_PAGES);
            }
        }
        needed
    }

    /// A pass of the main model. With `together` it begins before anybody has collected the period
    /// of the pass before it. One that takes longer than a second has two periods.
    fn pass(
        &mut self,
        list: &List,
        (tokens, outputs): (u32, u32),
        ms: u64,
        text: &'static str,
        together: bool,
    ) -> u64 {
        let call = self.tell.begin(list.number, tokens, outputs);
        let mut calls = vec![call];
        if together {
            calls.insert(0, call - 1);
            self.waiting = vec![quiet(2, &calls)];
        } else {
            self.tell_periods();
        }
        let chosen = self.choose(tokens);
        let needed = self.needed(list, tokens, &chosen);
        let read = needed
            .iter()
            .filter(|unit| !self.in_ram.contains(unit))
            .copied()
            .collect::<BTreeSet<u64>>();
        self.read_bytes += read.iter().map(|_| UNIT_PAGES * PAGE).sum::<u64>();
        self.in_ram.retain(|unit| !needed.contains(unit));
        self.in_ram.extend(&needed);
        let gone = self.drop_until(ROOM);
        if ms > 1000 {
            let first = self.period(&calls, &read, &BTreeSet::new());
            self.time(1000, 7);
            self.tell.disk(first);
            self.waiting
                .push(self.period(&calls, &BTreeSet::new(), &gone));
            self.time(ms - 1000, 7);
        } else {
            self.waiting.insert(0, self.period(&calls, &read, &gone));
            self.time(ms, 7);
        }
        let mut experts: Vec<Chosen> = chosen
            .iter()
            .map(|experts| known(&experts.iter().copied().collect::<Vec<u32>>()))
            .collect();
        // The GPU computes the last layer. Without an output there is nothing to compute.
        experts[LAYERS - 1] = Chosen {
            seen: Vec::new(),
            missing: (outputs > 0).then_some(Why::OnGpu),
        };
        self.tell
            .end(call, experts, vec![(TABLE, u64::from(tokens))]);
        self.tell.text(text);
        call
    }

    /// A pass of the helper, whose file is always in RAM.
    fn help(&mut self, tokens: u32) {
        let call = self.tell.begin(3, tokens, 1);
        self.tell_periods();
        self.waiting.push(quiet(2, &[call]));
        self.time(40, 7);
        self.tell
            .end(call, Vec::new(), vec![(TABLE, u64::from(tokens))]);
    }

    /// The helper proposes two tokens, and the main model checks them together with the one that it
    /// has chosen itself.
    fn answer(&mut self, list: &List, text: &'static str, together: bool) -> u64 {
        self.help(1);
        self.help(1);
        self.pass(list, (3, 3), 420, text, together)
    }
}

/// A question, its answer, a pause, and a second question that goes wrong at first.
pub(super) fn example() -> Story {
    let mut show = Show {
        tell: Teller::new(),
        numbers: Numbers::new(),
        model: main_model(),
        // What the load has left there: the end of the file. The engine reads hardly any of it in
        // the file.
        in_ram: (40..69).collect(),
        waiting: Vec::new(),
        cpu_ns: 4_000_000_000,
        read_bytes: 1_146_880,
        swap_bytes: 0,
    };
    let (reading, answering) = (list(1, false), list(2, true));
    show.tell.model(main_model());
    show.tell.model(helper());
    show.look(&[], &[]);
    show.time(2300, 0);

    show.tell.list(reading.clone());
    show.look(std::slice::from_ref(&reading), &[]);
    show.pass(&reading, (4, 0), 650, "Why is the sky", false);
    show.tell.list(answering.clone());
    show.pass(&answering, (2, 1), 1300, " blue?", false);
    show.tell.list(List {
        number: 3,
        model: 2,
        scheduler: 2,
        reads: reads(&[
            (0, How::Rows, Home::File),
            (1, How::Whole, Home::File),
            (2, How::Whole, Home::File),
        ]),
        sets: Vec::new(),
        cache_bytes: Some(16384),
    });
    show.tell.ram(Ram {
        model: 2,
        at: 0,
        pages: vec![pages_in_units(0, 1, UNIT), pages_in_units(2, 2, UNIT)],
        copies: Vec::new(),
        tables: vec![(0, PAGE)],
    });
    show.help(6);
    show.answer(&answering, " The sky is", false);
    show.answer(&answering, " blue because the", true);
    show.answer(&answering, " air scatters blue", false);
    // Another program reads the file of the model, too.
    show.answer(&answering, " light more than", false);
    show.somebody_else_reads(50..54);
    // One record of the next pass finds no room. It has told an expert of the second layer.
    let call = show.pass(&answering, (1, 1), 300, " red", false);
    show.tell.miss(call, 1);
    show.tell.lose("experts", 1);
    show.pass(&answering, (1, 1), 300, " light.", false);

    // The engine waits. Other programs need memory, so more of the file is dropped, and a part of
    // the copies is swapped out.
    show.time(1000, 0);
    show.tell_periods();
    show.time(500, 0);
    let gone = show.drop_until(12);
    let period = show.period(&[], &BTreeSet::new(), &gone);
    show.tell.disk(period);
    show.swap_bytes = 16384 + 32768;
    show.tell.source(
        "touched",
        MadeState::Missing(Why::KernelLacks("idle page tracking".to_owned())),
    );
    show.time(1300, 0);
    let lists = [reading, answering.clone()];
    show.look(&lists, &[(place(2, 3), 0), (place(2, 7), 32768)]);

    // The next question needs all of it again, also what was swapped out.
    show.pass(&answering, (4, 1), 600, " And at sunset?", false);
    for period in &mut show.waiting {
        period.other_bytes = show.swap_bytes;
    }
    show.read_bytes += show.swap_bytes;
    show.swap_bytes = 0;
    show.help(4);
    show.look(&lists, &[]);
    // An error breaks this pass off, so its end is never told.
    show.answer(&answering, " Then the light", false);
    show.tell.story.pop();
    show.pass(&answering, (5, 1), 700, " And at sunset, please?", false);
    show.help(5);
    show.answer(&answering, " Then the light", false);
    show.answer(&answering, " has a longer", false);
    show.pass(&answering, (1, 1), 300, " way.", false);
    show.time(1000, 0);
    show.tell_periods();
    show.time(1700, 0);
    show.tell.ended();

    Story {
        label: "example",
        head: Head::with_text(),
        events: show.tell.story,
        engine: show.tell.engine,
        parts: vec![(1, parts()), (2, vec![Part::Everything])],
        after: vec![2, 7, 14],
        odd_keys: false,
    }
}

/// One tensor for every home, and experts at most of them.
fn parts() -> Vec<Part> {
    let tensor = |layer: usize, kind: &str| format!("blk.{layer}.{kind}.weight");
    let expert = |layer, expert| Part::Expert {
        tensors: ["ffn_gate_exps", "ffn_down_exps", "ffn_up_exps"]
            .map(|kind| tensor(layer, kind))
            .to_vec(),
        expert,
    };
    vec![
        Part::Everything,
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
