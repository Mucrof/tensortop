//! Benchmark with large models. Measures the time per observation and per query, and the memory per
//! pass. It simulates an engine and runs the queries that the display needs for one frame.
//!
//!     cargo run --release -p tt-session --example big [all|half|huge]

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::Display;
use std::hint::black_box;
use std::process::Command;
use std::time::Instant;

use tt_model::{
    FileIndex, Model, ModelFile, PageRange, PageSize, Piece, SetId, TableEntry, TensorId,
    TensorTable, TensorType,
};
use tt_session::{
    Access, CallId, ComputeGraph, ContextId, DiskInterval, ExpertSelection, GraphId, Location,
    ModelId, ModelView, Observation, PageRun, PassBegan, PassEnded, PassKind, PassNumber,
    ProcessCounters, RamSnapshot, Read, Session, Start, TableRows, Time, UsedExperts,
};

const PAGE: u64 = 4096;
const MODEL: ModelId = ModelId(1);
const EXPERT_TENSORS: [&str; 3] = ["ffn_gate_exps", "ffn_down_exps", "ffn_up_exps"];
const OTHER_TENSORS: [&str; 9] = [
    "attn_norm",
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_output",
    "ffn_norm",
    "ffn_gate_inp",
    "attn_q_norm",
    "attn_k_norm",
];

/// A mixture-of-experts model with three stacked expert tensors per layer.
struct Size {
    name: &'static str,
    layers: u32,
    experts: u32,
    used_per_token: u32,
    /// Shape of the matrix of one expert. Each element has 4 bytes.
    matrix: [u64; 2],
    /// Number of experts per layer that fit in RAM.
    in_ram: u32,
}

/// Pseudorandom numbers (SplitMix64), the same ones in every run.
struct Random(u64);

impl Random {
    fn below(&mut self, max: u32) -> u32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut mixed = self.0;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        u32::try_from((mixed ^ (mixed >> 31)) % u64::from(max)).unwrap_or(0)
    }
}

/// Simulates an engine that runs this model. Some experts are used much more often than others, and
/// the least recently used ones are evicted from RAM first.
struct Engine {
    size: Size,
    model: Model,
    random: Random,
    now: u64,
    call: u64,
    /// The last pass that used each expert, by layer and expert number. `None` if the expert isn't
    /// in RAM.
    last_use: Vec<Vec<Option<u64>>>,
}

fn table(size: &Size) -> TensorTable {
    let mut entries = Vec::new();
    let mut end = 1 << 20;
    let mut add = |name: String, shape: Vec<u64>| {
        let size_bytes = shape.iter().product::<u64>() * 4;
        entries.push(TableEntry {
            name,
            ty: TensorType(0),
            shape,
            file: FileIndex(0),
            offset_bytes: end,
            size_bytes,
        });
        end += size_bytes;
    };
    add("token_embd.weight".to_owned(), vec![2048, 60_000]);
    for layer in 0..size.layers {
        for other in OTHER_TENSORS {
            add(format!("blk.{layer}.{other}.weight"), vec![2048, 513]);
        }
        for stack in EXPERT_TENSORS {
            let [row, rows] = size.matrix;
            let shape = vec![row, rows, u64::from(size.experts)];
            add(format!("blk.{layer}.{stack}.weight"), shape);
        }
    }
    add("output.weight".to_owned(), vec![2048, 60_000]);
    TensorTable {
        name: size.name.to_owned(),
        architecture: "llama".to_owned(),
        files: vec![ModelFile {
            name: "big.gguf".to_owned(),
            size_bytes: end,
            model_start: 0,
        }],
        entries,
        experts_used: vec![size.used_per_token],
        value_experts_used: Vec::new(),
    }
}

impl Engine {
    fn new(size: Size) -> Result<Engine, Box<dyn Error>> {
        let first = |layer: u32| {
            let is_mapped = move |expert| (expert + layer) % size.experts < size.in_ram;
            (0..size.experts).map(move |expert| is_mapped(expert).then_some(0))
        };
        Ok(Engine {
            last_use: (0..size.layers)
                .map(|layer| first(layer).collect())
                .collect(),
            model: Model::new(table(&size))?,
            random: Random(1),
            now: 0,
            call: 0,
            size,
        })
    }

    /// Returns the pages of these experts of a layer, one run per slice.
    fn pages(&self, layer: usize, experts: &[u32]) -> Vec<PageRun> {
        let set = &self.model.expert_sets()[layer];
        let mut runs = Vec::new();
        for tensor in &set.tensors {
            for expert in experts {
                let slice = Piece::Slice {
                    tensor: *tensor,
                    expert: *expert,
                };
                runs.extend(self.model.ranges(slice).iter().map(|range| PageRun {
                    file: range.file,
                    pages: PageRange {
                        start: range.start / PAGE,
                        end: range.end.div_ceil(PAGE),
                    },
                    folio_order: 0,
                }));
            }
        }
        runs
    }

    /// Returns the observations before the first pass.
    fn before(&self) -> Vec<Observation> {
        let tensors = || self.model.tensors();
        let read = |(tensor, info): (TensorId, &tt_model::Tensor)| Read {
            tensor,
            access: match info.expert_set {
                Some(_) => Access::Experts,
                None if info.name.starts_with("token") => Access::Rows,
                None => Access::Whole,
            },
            location: Location::File,
        };
        let sets = self.model.expert_sets().iter();
        let graph = ComputeGraph {
            graph: GraphId(1),
            model: MODEL,
            context: ContextId(1),
            reads: tensors().map(read).collect(),
            selections: sets
                .map(|set| ExpertSelection {
                    tensor: set.tensors[0],
                    used_per_token: self.size.used_per_token,
                })
                .collect(),
            matched: u32::try_from(tensors().count()).unwrap_or(0),
            cache_bytes: None,
            uses_expert_cache: false,
            ends_on_gpu: false,
            computes_logits: true,
        };
        let mut pages = Vec::new();
        for (_, tensor) in tensors().filter(|(_, tensor)| tensor.expert_set.is_none()) {
            pages.push(PageRun {
                file: FileIndex(0),
                pages: PageRange {
                    start: tensor.range.start / PAGE,
                    end: tensor.range.end.div_ceil(PAGE),
                },
                folio_order: 0,
            });
        }
        for (layer, experts) in self.last_use.iter().enumerate() {
            let in_ram = (0..).zip(experts).filter(|(_, last)| last.is_some());
            let in_ram: Vec<u32> = in_ram.map(|(expert, _)| expert).collect();
            pages.extend(self.pages(layer, &in_ram));
        }
        vec![
            Observation::Start(Start {
                version: "0".to_owned(),
                date: None,
                is_synthetic: true,
                page: PageSize::new(PAGE).unwrap_or_else(|| unreachable!()),
                machine: None,
                target: None,
                engine: None,
                sources: Vec::new(),
            }),
            Observation::ModelFound {
                model: MODEL,
                at: Time(0),
                table: self.model.table().clone(),
                read_ahead_bytes: None,
            },
            Observation::Graph(graph),
            Observation::Ram(RamSnapshot {
                model: MODEL,
                at: Time(0),
                pages,
                copies: Vec::new(),
                tables: Vec::new(),
            }),
        ]
    }

    /// Returns the experts that a pass uses in one layer, in ascending order.
    fn choose_experts(&mut self, tokens: u32) -> Vec<u32> {
        let mut experts = Vec::new();
        for _ in 0..self.size.used_per_token * tokens.min(4) {
            // Multiply two uniform random numbers, so that low expert numbers are more frequent.
            let one = u64::from(self.random.below(self.size.experts));
            let other = u64::from(self.random.below(self.size.experts));
            let expert = u32::try_from(one * other / u64::from(self.size.experts)).unwrap_or(0);
            experts.push(expert);
        }
        experts.sort_unstable();
        experts.dedup();
        experts
    }

    /// Returns the observations of the next pass. Every 50th pass processes a prompt.
    fn pass(&mut self) -> Vec<Observation> {
        self.call += 1;
        let tokens = if self.call.is_multiple_of(50) { 100 } else { 1 };
        let begin = PassBegan {
            call: CallId(self.call),
            at: Time(self.now),
            graph: GraphId(1),
            tokens,
            outputs: 1,
        };
        let (mut read, mut evicted, mut experts) = (Vec::new(), Vec::new(), Vec::new());
        for layer in 0..self.last_use.len() {
            let used_experts = self.choose_experts(tokens);
            let last_use = &mut self.last_use[layer];
            let mut missing = used_experts.clone();
            missing.retain(|expert| last_use[usize::try_from(*expert).unwrap_or(0)].is_none());
            for expert in &used_experts {
                last_use[usize::try_from(*expert).unwrap_or(0)] = Some(self.call);
            }
            let mut in_ram: Vec<(u64, u32)> = (0..)
                .zip(last_use.iter())
                .filter_map(|(expert, last)| Some(((*last)?, expert)))
                .collect();
            in_ram.sort_unstable();
            let room = usize::try_from(self.size.in_ram).unwrap_or(0);
            let mut dropped = Vec::new();
            for (last, expert) in in_ram.iter().take(in_ram.len().saturating_sub(room)) {
                if *last < self.call {
                    last_use[usize::try_from(*expert).unwrap_or(0)] = None;
                    dropped.push(*expert);
                }
            }
            read.extend(self.pages(layer, &missing));
            evicted.extend(self.pages(layer, &dropped));
            experts.push(UsedExperts {
                experts: used_experts,
                ..UsedExperts::default()
            });
        }
        let interval = |calls: Vec<CallId>, at: u64, read, evicted| {
            Observation::Disk(DiskInterval {
                model: MODEL,
                calls,
                end: Time(at),
                read,
                evicted,
                tables: Vec::new(),
                direct: Vec::new(),
                direct_tables: Vec::new(),
                reread_bytes: 0,
                other_bytes: 0,
                uncertain: false,
            })
        };
        let (start, ended_at) = (self.now, self.now + 5_000_000);
        self.now = ended_at + 50_000;
        let end = PassEnded {
            call: CallId(self.call),
            duration_ns: Some(ended_at - start),
            experts,
            rows: vec![TableRows {
                tensor: TensorId(0),
                rows: u64::from(tokens),
            }],
            text: None,
        };
        let mut observations = vec![
            Observation::PassBegan(begin),
            interval(Vec::new(), start, Vec::new(), Vec::new()),
            Observation::PassEnded(end),
            interval(vec![CallId(self.call)], ended_at, read, evicted),
        ];
        if self.call.is_multiple_of(200) {
            observations.push(Observation::Counters(ProcessCounters {
                at: Time(self.now),
                cpu_ns: self.now * 6,
                read_bytes: 0,
                swap_bytes: 0,
            }));
        }
        observations
    }
}

/// Measured times in nanoseconds, by operation.
#[derive(Default)]
struct Times(BTreeMap<String, Vec<u64>>);

impl Times {
    fn measure<T>(&mut self, what: &str, decode_accessor: impl FnOnce() -> T) -> T {
        let start = Instant::now();
        let answer = black_box(decode_accessor());
        let ns = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        match self.0.get_mut(what) {
            Some(times) => times.push(ns),
            None => _ = self.0.insert(what.to_owned(), vec![ns]),
        }
        answer
    }

    fn print(&mut self, title: impl Display) {
        println!("\n{title}");
        println!(
            "{:>50} {:>9} {:>9} {:>9}  times",
            "microseconds", "median", "99.9 %", "worst"
        );
        for (what, times) in &mut self.0 {
            times.sort_unstable();
            let micro = |ns: u64| format!("{}.{:02}", ns / 1000, ns % 1000 / 10);
            let at = |part: usize| micro(times[(times.len() - 1) * part / 1000]);
            println!(
                "{what:>50} {:>9} {:>9} {:>9}  {}",
                at(500),
                at(999),
                at(1000),
                times.len()
            );
        }
        self.0.clear();
    }
}

fn kind(observation: &Observation) -> &'static str {
    match observation {
        Observation::PassBegan(_) => "a pass begins",
        Observation::PassEnded(_) => "a pass ends",
        Observation::Disk(interval) if interval.calls.is_empty() => "an interval between passes",
        Observation::Disk(_) => "the interval of a pass",
        Observation::Counters(_) => "the counters",
        Observation::ModelFound { .. } => "a model is loaded",
        Observation::Graph(_) => "a compute graph",
        Observation::Ram(_) => "a RAM snapshot",
        _ => "the rest",
    }
}

/// Runs all queries for one frame of the display, including one for each tensor and each expert.
fn query_frame(session: &Session, after: ModelView<'_>, times: &mut Times) {
    let model = after.model();
    let everything: Vec<Piece> = model.tensors().map(|(id, _)| Piece::Tensor(id)).collect();
    times.measure("the engine and the models", || {
        (session.engine(), session.models())
    });
    times.measure("facts about the whole model", || after.stats(&everything));
    let window = times.measure("the last 64 passes", || {
        after.window(PassKind::Generating, 64)
    });
    times.measure("working set of 64 passes", || {
        window.working_set(&everything)
    });
    let last = after.pass().map_or(0, |pass| pass.number.0);
    for id in (last.saturating_sub(80)..last).map(|number| PassNumber(number + 1)) {
        let Some(after) = times.measure("a pass by its number", || session.at_pass(MODEL, id))
        else {
            continue;
        };
        times.measure("used by a pass, whole model", || after.usage(&everything));
        times.measure("disk reads of a pass, whole model", || {
            after.disk(&everything)
        });
        times.measure("read after a pass, whole model", || {
            after.reads_after_pass(&everything)
        });
    }
    for tensor in &everything {
        times.measure("facts about a tensor", || after.stats(&[*tensor]));
    }
    for (set, info) in (0..).zip(model.expert_sets()) {
        for expert in 0..info.experts {
            let expert = Piece::Expert {
                set: SetId(set),
                expert,
            };
            times.measure("facts about an expert", || after.stats(&[expert]));
            times.measure("uses of an expert in 64 passes", || {
                window.use_count(&[expert])
            });
        }
    }
}

/// Returns the resident set size of this process.
fn resident_bytes() -> u64 {
    let statm = std::fs::read_to_string("/proc/self/statm").unwrap_or_default();
    let pages = statm
        .split(' ')
        .nth(1)
        .and_then(|pages| pages.parse::<u64>().ok());
    pages.unwrap_or(0) * PAGE
}

fn play(size: Size, passes: u64, keep_bytes: usize) -> Result<(), Box<dyn Error>> {
    let mut engine = Engine::new(size)?;
    let size = &engine.size;
    println!(
        "\n\n{}: {} layers, {} experts, {} GB, {} of the experts in RAM",
        size.name,
        size.layers,
        size.experts,
        engine.model.size_bytes() / 1_000_000_000,
        size.in_ram
    );
    let mut session = Session::new(keep_bytes);
    let mut times = Times::default();
    for observation in engine.before() {
        times.measure(kind(&observation), || session.observe(observation))?;
    }
    let (before, resident) = (session.history_bytes(), resident_bytes());
    let mut pages = 0;
    for _ in 0..passes {
        for observation in engine.pass() {
            if let Observation::Disk(interval) = &observation {
                pages += interval.read.len() + interval.evicted.len();
            }
            times.measure(kind(&observation), || session.observe(observation))?;
        }
    }
    let kept = u64::try_from(session.passes(MODEL).count())?;
    times.print(format!(
        "{passes} passes, {kept} of them kept, with {} page runs read or evicted in each",
        pages / usize::try_from(passes)?
    ));
    println!(
        "memory per pass: {} bytes according to the session, {} according to the system",
        (session.history_bytes() - before) / usize::try_from(kept)?,
        resident_bytes().saturating_sub(resident) / kept
    );
    for passes_back in [0, kept - 100] {
        let after = match passes_back {
            0 => session.current(MODEL),
            passes_back => session.at_pass(MODEL, PassNumber(passes - passes_back)),
        };
        let after = after.ok_or("the pass was dropped")?;
        let start = Instant::now();
        query_frame(&session, after, &mut times);
        times.print(format!(
            "All queries of a screen, {passes_back} passes back: {} ms",
            start.elapsed().as_millis()
        ));
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let explanation = |name, in_ram| Size {
        name,
        layers: 48,
        experts: 64,
        used_per_token: 8,
        matrix: [1024, 512],
        in_ram,
    };
    let huge = Size {
        name: "Huge",
        layers: 90,
        experts: 384,
        used_per_token: 8,
        matrix: [1024, 1389],
        in_ram: 77,
    };
    match std::env::args().nth(1).as_deref() {
        Some("all") => play(explanation("All in RAM", 64), 100_000, usize::MAX),
        Some("half") => play(explanation("Half in RAM", 32), 30_000, 256 << 20),
        Some("huge") => play(huge, 300, usize::MAX),
        Some(other) => Err(format!("unknown argument {other}, expected all, half or huge").into()),
        // Run each size in its own process. Otherwise it would reuse memory that an earlier one has
        // freed, and the measured memory per pass would be too low.
        None => {
            for size in ["all", "half", "huge"] {
                Command::new(std::env::current_exe()?).arg(size).status()?;
            }
            Ok(())
        }
    }
}
