//! Measures how long it takes to draw a picture in a large window, for the largest example model
//! and as many passes as a session keeps.
//!
//!     cargo run --release -p tt-view --example speed
//!
//! The session and the screen are the real ones, but the engine is simulated. It picks random
//! experts, once with all of them in RAM and once with only a tenth, so that nearly every pass
//! reads some from disk.

// Panicking is fine in an example.
#![allow(clippy::unwrap_used)]

// This only uses the models, not the scenes.
#[allow(dead_code)]
#[path = "../tests/synthetic/mod.rs"]
mod synthetic;

use std::collections::{BTreeSet, VecDeque};
use std::hint::black_box;
use std::time::Instant;

use synthetic::{Random, Scene, models};
use tt_model::{Model, PageSize, Piece, ReadPattern, TensorId};
use tt_session::{
    Access, CallId, ComputeGraph, ContextId, DiskInterval, ExpertSelection, GraphId, Location,
    ModelId, Observation, PageRun, PassBegan, PassEnded, PassNumber, RamSnapshot, Read, Session,
    Source, SourceState, Start, TableRows, Time, UsedExperts,
};
use tt_view::{ColorSupport, Key, Origin, Screen};

const MODEL: ModelId = ModelId(1);
/// The amount of memory that the program uses for the history.
const MAX_HISTORY_BYTES: usize = 256 << 20;
/// The size of a terminal on a large monitor.
const WINDOW: (u16, u16) = (420, 110);
const PICTURES: usize = 50;

fn main() {
    println!(
        "Time to draw one picture of {}x{} cells in microseconds ({PICTURES} pictures each)",
        WINDOW.0, WINDOW.1
    );
    let model = model();
    // Slightly more passes than the session can keep.
    for (description, in_ram, passes) in [
        ("all experts in RAM", 256, 130_000),
        ("10 % of the experts in RAM", 26, 3_000),
    ] {
        let mut session = Session::new(MAX_HISTORY_BYTES);
        let mut engine = Engine::new(&model, in_ram);
        for observation in engine.initial_observations() {
            session.observe(observation).unwrap();
        }
        for _ in 0..passes {
            for observation in engine.pass() {
                session.observe(observation).unwrap();
            }
        }
        measure(description, &session);
    }

    let mut session = Session::new(MAX_HISTORY_BYTES);
    let mut engine = Engine::new(&model, 26);
    let initial = engine.initial_observations().into_iter();
    for observation in initial.filter(|one| !matches!(one, Observation::Graph(_))) {
        session.observe(observation).unwrap();
    }
    // More seconds than the header shows.
    for _ in 0..100 {
        session.observe(engine.second_without_pass()).unwrap();
    }
    measure("the passes can't be traced", &session);
}

/// Creates a model with a stacked expert tensor of 10 GiB in its last layer.
fn model() -> Model {
    let mut table = models::deepseek().table().clone();
    let stack = "blk.60.ffn_up_exps.weight";
    let index = table.entries.iter().position(|entry| entry.name == stack);
    let (stack, behind) = table.entries[index.unwrap()..].split_first_mut().unwrap();
    stack.shape[1] *= 5;
    let more = stack.size_bytes * 4;
    stack.size_bytes += more;
    for entry in behind {
        entry.offset_bytes += more;
    }
    table.files[0].size_bytes += more;
    Model::new(table).unwrap()
}

/// Measures the pages that show data about the model, for the latest pass and for one far back.
fn measure(description: &str, session: &Session) {
    let kept: Vec<PassNumber> = session.passes(MODEL).map(|pass| pass.number).collect();
    println!("\n{description}, {} passes kept", kept.len());
    println!(
        "{:>50} {:>8} {:>8} {:>8}",
        "", "fastest", "median", "slowest"
    );
    let to_the_stack = [Key::Down; 61].into_iter().chain([Key::Enter]);
    let to_the_stack = to_the_stack.chain([Key::Down; 16]).chain([Key::Enter]);
    for (page, keys) in [
        ("map", Vec::new()),
        ("map of 64 passes", vec![Key::Character('w')]),
        ("list of passes", vec![Key::Character('p')]),
        ("layer", vec![Key::Down, Key::Enter]),
        ("stacked tensor of 10 GiB", to_the_stack.collect()),
    ] {
        let old = kept
            .get(kept.len() / 2)
            .map(|pass| (", old pass", Some(*pass)));
        for (when, pass) in [("", None)].into_iter().chain(old) {
            let mut screen = Screen::new(ColorSupport::Full, Origin::Live);
            if let Some(pass) = pass {
                screen.select_pass(MODEL, pass);
            }
            // The keys need to know the layers, so draw once first.
            draw(&mut screen, session);
            for key in &keys {
                screen.handle_key(*key, session);
            }
            let times = (0..PICTURES).map(|_| draw(&mut screen, session));
            let mut times: Vec<u128> = times.collect();
            times.sort_unstable();
            let [fastest, median, slowest] =
                [0, PICTURES / 2, PICTURES - 1].map(|index| times[index]);
            println!(
                "{:>50} {fastest:>8} {median:>8} {slowest:>8}",
                format!("{page}{when}")
            );
        }
    }
}

/// Returns the time in microseconds.
fn draw(screen: &mut Screen, session: &Session) -> u128 {
    let start = Instant::now();
    black_box(screen.draw_frame(session, WINDOW.0, WINDOW.1));
    start.elapsed().as_micros()
}

struct Engine<'a> {
    model: &'a Model,
    page: PageSize,
    start: Start,
    /// The experts of each set that are in RAM. The first one is evicted next.
    in_ram: Vec<VecDeque<u32>>,
    /// Number of experts per set that fit into RAM.
    room: usize,
    chance: Random,
    call: u64,
}

impl Engine<'_> {
    /// `room` is the number of experts per set that fit into RAM. At the start, these are the first
    /// ones.
    fn new(model: &Model, room: u32) -> Engine<'_> {
        let start = Scene::new(models::olmoe(), 0).start;
        let working = [Source::Tensors, Source::Experts, Source::Ram, Source::Disk];
        Engine {
            page: start.page,
            start: Start {
                sources: working.map(|source| (source, SourceState::Working)).into(),
                ..start
            },
            in_ram: vec![(0..room).collect(); model.expert_sets().len()],
            room: usize::try_from(room).unwrap(),
            chance: Random(1),
            call: 0,
            model,
        }
    }

    /// Returns the pages that only contain these experts of a set.
    fn pages(&self, set: usize, experts: &[u32]) -> Vec<PageRun> {
        let mut pages = Vec::new();
        for tensor in &self.model.expert_sets()[set].tensors {
            for expert in experts {
                let slice = Piece::Slice {
                    tensor: *tensor,
                    expert: *expert,
                };
                pages.extend(self.pages_of(slice));
            }
        }
        pages
    }

    fn pages_of(&self, piece: Piece) -> Vec<PageRun> {
        let ranges = self.model.ranges(piece);
        let pages = ranges.iter().map(|range| PageRun {
            file: range.file,
            pages: self.page.contained(range),
            folio_order: 0,
        });
        pages.collect()
    }

    /// Returns the observations before the first pass.
    fn initial_observations(&self) -> Vec<Observation> {
        let tensors = || self.model.tensors();
        let access = |read_pattern| match read_pattern {
            ReadPattern::ByExpert { .. } => Access::Experts,
            ReadPattern::ByRow { .. } => Access::Rows,
            ReadPattern::Whole | ReadPattern::ByRowAndWhole { .. } => Access::Whole,
        };
        let reads = tensors().map(|(tensor, info)| Read {
            tensor,
            access: access(info.read_pattern),
            location: Location::File,
        });
        let selections = self.model.expert_sets().iter().map(|set| ExpertSelection {
            tensor: set.tensors[0],
            used_per_token: 8,
        });
        let graph = ComputeGraph {
            graph: GraphId(1),
            model: MODEL,
            context: ContextId(1),
            reads: reads.collect(),
            selections: selections.collect(),
            matched: u32::try_from(tensors().count()).unwrap(),
            cache_bytes: None,
            uses_expert_cache: false,
            ends_on_gpu: false,
            computes_logits: true,
        };
        let whole = tensors().filter(|(_, tensor)| tensor.read_pattern == ReadPattern::Whole);
        let whole = whole.flat_map(|(id, _)| self.pages_of(Piece::Tensor(id)));
        let sets = self.in_ram.iter().enumerate();
        let experts = sets.flat_map(|(set, in_ram)| {
            let in_ram: Vec<u32> = in_ram.iter().copied().collect();
            self.pages(set, &in_ram)
        });
        let mut pages: Vec<PageRun> = whole.chain(experts).collect();
        pages.sort_unstable_by_key(|run| run.pages.start);
        vec![
            Observation::Start(self.start.clone()),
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

    /// Simulates a pass. Returns the pages that it reads, those that are evicted, and the experts
    /// that it uses.
    fn use_experts(&mut self) -> (Vec<PageRun>, Vec<PageRun>, Vec<UsedExperts>) {
        let (mut read, mut evicted, mut experts) = (Vec::new(), Vec::new(), Vec::new());
        for set in 0..self.in_ram.len() {
            let all = u64::from(self.model.expert_sets()[set].experts);
            // The product of two random numbers favors small ones, so some experts are common.
            let mut one = || self.chance.below(all) * self.chance.below(all) / all;
            let used: BTreeSet<u64> = (0..8).map(|_| one()).collect();
            let used_experts: Vec<u32> = used
                .iter()
                .map(|number| u32::try_from(*number).unwrap())
                .collect();
            let in_ram = &mut self.in_ram[set];
            let is_missing = |expert: &&u32| !in_ram.contains(expert);
            let missing: Vec<u32> = used_experts.iter().filter(is_missing).copied().collect();
            in_ram.extend(&missing);
            let limit_reached = in_ram.len().saturating_sub(self.room);
            let mut dropped: Vec<u32> = in_ram.drain(..limit_reached).collect();
            dropped.sort_unstable();
            read.extend(self.pages(set, &missing));
            evicted.extend(self.pages(set, &dropped));
            experts.push(UsedExperts {
                experts: used_experts,
                ..UsedExperts::default()
            });
        }
        (read, evicted, experts)
    }

    /// Returns what an engine reads from disk in the next second if its passes can't be traced.
    fn second_without_pass(&mut self) -> Observation {
        self.call += 1;
        // The next one starts with other experts in RAM, so this is a typical amount.
        let (read, evicted, _) = self.use_experts();
        let end = Time(self.call * 1_000_000_000);
        disk_reads(Vec::new(), end, read, evicted)
    }

    /// Returns the observations of the next pass.
    fn pass(&mut self) -> Vec<Observation> {
        self.call += 1;
        let (read, evicted, experts) = self.use_experts();
        const DURATION_NS: u64 = 100_000_000;
        let start = self.call * (DURATION_NS + 1_000_000);
        let calls = vec![CallId(self.call)];
        vec![
            Observation::PassBegan(PassBegan {
                call: CallId(self.call),
                at: Time(start),
                graph: GraphId(1),
                tokens: 1,
                outputs: 1,
            }),
            disk_reads(Vec::new(), Time(start), Vec::new(), Vec::new()),
            Observation::PassEnded(PassEnded {
                call: CallId(self.call),
                duration_ns: Some(DURATION_NS),
                experts,
                rows: vec![TableRows {
                    tensor: TensorId(0),
                    rows: 1,
                }],
                text: None,
            }),
            disk_reads(calls, Time(start + DURATION_NS), read, evicted),
        ]
    }
}

fn disk_reads(
    calls: Vec<CallId>,
    end: Time,
    read: Vec<PageRun>,
    evicted: Vec<PageRun>,
) -> Observation {
    Observation::Disk(DiskInterval {
        model: MODEL,
        calls,
        end,
        read,
        evicted,
        tables: Vec::new(),
        direct: Vec::new(),
        direct_tables: Vec::new(),
        reread_bytes: 0,
        other_bytes: 0,
        uncertain: false,
    })
}
