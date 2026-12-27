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
#[path = "../tests/made_up/mod.rs"]
mod made_up;

use std::collections::{BTreeSet, VecDeque};
use std::hint::black_box;
use std::time::Instant;

use made_up::{Chance, Scene, models};
use tt_model::{Model, PageSize, Piece, Reading, TensorNo};
use tt_session::{
    CallNo, ChosenExperts, DiskPeriod, ExpertProduct, Home, How, InRam, ListNo, ModelNo,
    Observation, PageRun, PassBegan, PassEnded, PassNo, Read, SchedulerNo, Session, Source,
    SourceState, Start, TableRows, Time, WorkList,
};
use tt_view::{Colours, Key, Origin, Screen};

const MODEL: ModelNo = ModelNo(1);
/// The amount of memory that the program uses for the history.
const KEEP_BYTES: usize = 256 << 20;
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
    for (about, in_ram, passes) in [
        ("all experts in RAM", 256, 130_000),
        ("10 % of the experts in RAM", 26, 3_000),
    ] {
        let mut session = Session::new(KEEP_BYTES);
        let mut engine = Engine::new(&model, in_ram);
        for observation in engine.before() {
            session.observe(observation).unwrap();
        }
        for _ in 0..passes {
            for observation in engine.pass() {
                session.observe(observation).unwrap();
            }
        }
        measure(about, &session);
    }
}

/// Creates a model with a stacked expert tensor of 10 GiB in its last layer.
fn model() -> Model {
    let mut table = models::deepseek().table().clone();
    let stack = "blk.60.ffn_up_exps.weight";
    let place = table.entries.iter().position(|entry| entry.name == stack);
    let (stack, behind) = table.entries[place.unwrap()..].split_first_mut().unwrap();
    stack.shape[1] *= 5;
    let more = stack.size_bytes * 4;
    stack.size_bytes += more;
    for entry in behind {
        entry.offset_bytes += more;
    }
    table.files[0].size_bytes += more;
    Model::new(table).unwrap()
}

/// Measures all pages that show data from passes, for the latest pass and for one far back.
fn measure(about: &str, session: &Session) {
    let kept: Vec<PassNo> = session.passes(MODEL).map(|pass| pass.no).collect();
    println!("\n{about}, {} passes kept", kept.len());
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
        for (when, pass) in [("", None), (", old pass", Some(kept[kept.len() / 2]))] {
            let mut screen = Screen::new(Colours::Full, Origin::Live);
            if let Some(pass) = pass {
                screen.stay_at(MODEL, pass);
            }
            // The keys need to know the layers, so draw once first.
            draw(&mut screen, session);
            for key in &keys {
                screen.press(*key, session);
            }
            let times = (0..PICTURES).map(|_| draw(&mut screen, session));
            let mut times: Vec<u128> = times.collect();
            times.sort_unstable();
            let [fastest, median, slowest] = [0, PICTURES / 2, PICTURES - 1].map(|no| times[no]);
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
    black_box(screen.picture(session, WINDOW.0, WINDOW.1));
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
    chance: Chance,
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
            chance: Chance(1),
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
            pages: self.page.filled(range),
            unit: 0,
        });
        pages.collect()
    }

    /// Returns the observations before the first pass.
    fn before(&self) -> Vec<Observation> {
        let tensors = || self.model.tensors();
        let how = |reading| match reading {
            Reading::ByExpert { .. } => How::Experts,
            Reading::ByRow { .. } => How::Rows,
            Reading::Whole | Reading::ByRowAndWhole { .. } => How::Whole,
        };
        let reads = tensors().map(|(tensor, of)| Read {
            tensor,
            how: how(of.reading),
            home: Home::File,
        });
        let products = self.model.expert_sets().iter().map(|set| ExpertProduct {
            tensor: set.tensors[0],
            used_per_token: 8,
        });
        let list = WorkList {
            list: ListNo(1),
            model: MODEL,
            scheduler: SchedulerNo(1),
            reads: reads.collect(),
            experts: products.collect(),
            matched: u32::try_from(tensors().count()).unwrap(),
            cache_bytes: None,
        };
        let whole = tensors().filter(|(_, tensor)| tensor.reading == Reading::Whole);
        let whole = whole.flat_map(|(no, _)| self.pages_of(Piece::Tensor(no)));
        let sets = self.in_ram.iter().enumerate();
        let experts = sets.flat_map(|(set, there)| {
            let there: Vec<u32> = there.iter().copied().collect();
            self.pages(set, &there)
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
            Observation::List(list),
            Observation::InRam(InRam {
                model: MODEL,
                at: Time(0),
                pages,
                copies: Vec::new(),
                tables: Vec::new(),
            }),
        ]
    }

    /// Returns the observations of the next pass.
    fn pass(&mut self) -> Vec<Observation> {
        self.call += 1;
        let (mut read, mut gone, mut experts) = (Vec::new(), Vec::new(), Vec::new());
        for set in 0..self.in_ram.len() {
            let all = u64::from(self.model.expert_sets()[set].experts);
            // The product of two random numbers favors small ones, so some experts are common.
            let mut one = || self.chance.below(all) * self.chance.below(all) / all;
            let chosen: BTreeSet<u64> = (0..8).map(|_| one()).collect();
            let chosen: Vec<u32> = chosen
                .iter()
                .map(|no| u32::try_from(*no).unwrap())
                .collect();
            let there = &mut self.in_ram[set];
            let is_missing = |expert: &&u32| !there.contains(expert);
            let missing: Vec<u32> = chosen.iter().filter(is_missing).copied().collect();
            there.extend(&missing);
            let too_many = there.len().saturating_sub(self.room);
            let mut dropped: Vec<u32> = there.drain(..too_many).collect();
            dropped.sort_unstable();
            read.extend(self.pages(set, &missing));
            gone.extend(self.pages(set, &dropped));
            experts.push(ChosenExperts {
                seen: chosen,
                missing: None,
            });
        }
        const TOOK_NS: u64 = 100_000_000;
        let began = self.call * (TOOK_NS + 1_000_000);
        let calls = vec![CallNo(self.call)];
        let period = |calls, at, read, gone| {
            Observation::Disk(DiskPeriod {
                model: MODEL,
                calls,
                at: Time(at),
                read,
                gone,
                tables: Vec::new(),
                again_bytes: 0,
                other_bytes: 0,
                uncertain: false,
            })
        };
        vec![
            Observation::PassBegan(PassBegan {
                call: CallNo(self.call),
                at: Time(began),
                list: ListNo(1),
                tokens: 1,
                outputs: 1,
            }),
            period(Vec::new(), began, Vec::new(), Vec::new()),
            Observation::PassEnded(PassEnded {
                call: CallNo(self.call),
                took_ns: TOOK_NS,
                experts,
                rows: vec![TableRows {
                    tensor: TensorNo(0),
                    rows: 1,
                }],
                text: None,
            }),
            period(calls, began + TOOK_NS, read, gone),
        ]
    }
}
