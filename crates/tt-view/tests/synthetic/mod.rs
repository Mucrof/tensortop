//! Simulates a running model, for the stored pictures and for the example that draws all views.
//!
//! A random number generator with a fixed seed picks the experts of each pass. A simulated page
//! cache, which evicts the least recently used experts, determines what is in RAM. All numbers in a
//! picture come from the same simulation, so they are as consistent as those of a real engine.

pub mod models;
pub mod scenes;

use std::collections::{BTreeMap, BTreeSet};

use tt_model::{Model, PageSize, Piece, ReadPattern, SetId, Tensor, TensorId};
use tt_session::{
    Accessed, Amount, BytesByLocation, BytesRead, CacheLookups, CallId, DiskActivity, Engine,
    EngineInfo, EngineState, GraphMatch, LoadState, Location, Machine, ModelId, Pass, PassEnd,
    PassKind, PassNumber, Reason, Residency, Source, SourceState, Start, Stats, Target, Time,
    UnattributedReads, Usage, UseCount, WorkingSet,
};
use tt_view::{DiskReads, FrameData, Origin, PieceQuery, RangeUsage, ShownModel, all_tensors};

const GIB: u64 = 1 << 30;
const KIB: u64 = 1 << 10;
const SECOND: u64 = 1_000_000_000;

/// Number of parts of an expert that can be cached, evicted and read separately.
const PARTS_PER_EXPERT: u64 = 8;
/// Number of passes in the window view.
const WINDOW: usize = 64;

/// The prompt and the answer, split into tokens at `|`. The passes process them in this order and
/// start over at the end.
const TEXT: &str = "Tell| me| a| story| about| a| boat|.|\n|Once| there| was| a| small| boat| that| \
    had| never| seen| the| sea|.| It| lay| under| a| wil|low| at| the| river|,| and| every| evening| \
    it| asked| the| water| where| it| was| going|.| \"|To| the| sea|,\"| said| the| water|,| \"|as| \
    always|.\"|\n\n|One| night| the| rain| did| not| stop|,| and| in| the| morning| the| river| \
    stood| at| the| wil|low|.| The| boat| felt| its| rope| grow| tight|.| It| had| waited| so| long| \
    for| this| that| it| forgot| to| be| afraid|.|\n\n|";

/// Pseudorandom numbers that are the same in every run (splitmix64).
pub struct Random(pub u64);

impl Random {
    /// Returns a number from 0 up to, but not including, `end`.
    pub fn below(&mut self, end: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z ^ (z >> 31)) % end
    }
}

#[derive(Clone, Default)]
struct Expert {
    parts_in_ram: u64,
    /// Read during the latest pass or, without passes, in the last second.
    parts_read: u64,
    /// Evicted in the last second. Only set without passes.
    parts_evicted: u64,
    /// The last pass that used this expert, and the last one that used or read it.
    last_use: Option<u64>,
    last_touch: u64,
}

/// What the accessed bit of a tensor or expert has shown.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Check {
    Accessed,
    NotSeen,
    /// The engine reads a copy, so there never was an access.
    NeverSeen,
    /// The accessed page contains other tensors or experts.
    Shared,
    /// The page was evicted or read from disk.
    Changed,
}

/// The results for the latest time window.
struct Checks {
    /// By tensor. Unused for those with experts.
    tensors: Vec<Check>,
    /// By expert set.
    experts: Vec<Vec<Check>>,
}

/// A simulated expert cache in GPU memory. Each expert set has the same number of slots.
struct ExpertCache {
    slots: usize,
    /// The experts of each set that are in the cache, least recently used first.
    experts: Vec<Vec<u32>>,
    /// The same before the latest pass.
    found: Vec<BTreeSet<u32>>,
}

impl ExpertCache {
    /// Uploads the used experts of a set that are missing, and evicts others if there are too many.
    fn look_up(&mut self, set: usize, used: &BTreeSet<u32>) {
        let experts = &mut self.experts[set];
        self.found[set] = experts.iter().copied().collect();
        experts.retain(|expert| !used.contains(expert));
        experts.extend(used);
        experts.drain(..experts.len().saturating_sub(self.slots));
    }
}

/// A simulated pass and its results.
struct SimulatedPass {
    pass: Pass,
    /// The used experts of each set.
    experts: Vec<BTreeSet<u32>>,
    usage: Usage,
    disk: Option<DiskActivity>,
}

/// A simulated model as of its latest pass.
pub struct Scene {
    pub model: Model,
    pub origin: Origin,
    pub start: Start,
    pub engine: Engine,
    pub sources: BTreeMap<Source, SourceState>,
    pub losses: BTreeMap<Source, u64>,
    pub paused: bool,
    pub printed: bool,
    pub notes: Vec<String>,
    pub is_finished: bool,
    pub awaits_next: bool,
    pub has_next: bool,
    /// Position of the model among those that can be shown, and their number.
    pub position: (usize, usize),
    /// One of these models is an encoder for images or audio.
    pub has_encoder: bool,
    /// `None` if no model has been found yet.
    pub load_state: Option<LoadState>,
    /// The oldest and the latest pass that are kept.
    pub kept: Option<(u64, u64)>,
    /// Number of passes that used another llama.cpp context.
    pub passes_left_out: u64,
    pub cache_bytes: Option<u64>,
    /// Whether the engine has an expert cache. Without a simulated one, its content is unknown.
    pub uses_expert_cache: bool,
    expert_cache: Option<ExpertCache>,
    pub read_ahead_bytes: Option<u64>,
    /// Why it's unknown which experts were used. `None` if it's known.
    pub experts_hidden: Option<Reason>,
    pub disk_uncertain: bool,
    /// The latest pass has ended, but its last disk reads haven't been reported yet.
    pub is_disk_partial: bool,
    /// Bytes that the engine read from places other than the model during the latest pass, such as
    /// swap.
    pub other_bytes: u64,
    /// For some tensors, it's unknown whether the file is in RAM in addition to their copies.
    pub unused_cache_at_least: bool,
    /// What was read from disk in the last seconds without a pass, latest first.
    pub reads_by_second: Vec<BytesRead>,
    /// Set if the accessed bits are checked.
    checks: Option<Checks>,
    /// Number of the first pass. It can be greater than 1, so that a picture of pass 122 doesn't
    /// need 121 simulated passes before it.
    first_pass: u64,
    passes: Vec<SimulatedPass>,
    /// The location of each tensor.
    locations: Vec<Location>,
    /// Size of one expert in each tensor, or 0 for a tensor without experts.
    slice_bytes: Vec<u64>,
    experts: Vec<Vec<Expert>>,
    /// How much RAM is available for experts.
    room_bytes: u64,
    random: Random,
    /// How strongly the text favors the common experts.
    skew: u64,
    /// Number of tokens of the story that have been processed.
    processed_tokens: usize,
}

/// Properties of a simulated pass.
#[derive(Clone, Copy, Debug)]
pub struct PassParams {
    pub tokens: u32,
    pub kind: PassKind,
    pub draft_passes: u32,
    pub duration_ns: u64,
}

pub const ONE_TOKEN: PassParams = PassParams {
    tokens: 1,
    kind: PassKind::Generating,
    draft_passes: 0,
    duration_ns: 400_000_000,
};

impl Scene {
    /// Creates a model without any passes. The engine reads all tensors from the file, and no
    /// experts are in RAM.
    pub fn new(model: Model, room_bytes: u64) -> Scene {
        let experts = model.expert_sets().iter();
        let experts =
            experts.map(|set| vec![Expert::default(); usize::try_from(set.experts).unwrap()]);
        let working = [
            Source::Tensors,
            Source::Experts,
            Source::Encoders,
            Source::Ram,
            Source::Disk,
        ];
        Scene {
            origin: Origin::Live,
            start: start(),
            engine: Engine {
                state: EngineState::Waiting,
                since: Time(0),
                now: Time(0),
                swap_bytes: None,
            },
            sources: working.map(|source| (source, SourceState::Working)).into(),
            losses: BTreeMap::new(),
            paused: false,
            printed: false,
            notes: Vec::new(),
            is_finished: false,
            awaits_next: false,
            has_next: false,
            position: (1, 1),
            has_encoder: model.is_encoder(),
            load_state: Some(LoadState::Loaded),
            kept: None,
            passes_left_out: 0,
            cache_bytes: Some(123 << 20),
            uses_expert_cache: false,
            expert_cache: None,
            read_ahead_bytes: Some(128 << 10),
            experts_hidden: None,
            disk_uncertain: false,
            is_disk_partial: false,
            other_bytes: 0,
            unused_cache_at_least: false,
            reads_by_second: Vec::new(),
            checks: None,
            first_pass: 1,
            passes: Vec::new(),
            locations: vec![Location::File; model.tensors().count()],
            slice_bytes: model
                .tensors()
                .map(|(id, tensor)| slice_bytes(&model, id, tensor))
                .collect(),
            experts: experts.collect(),
            room_bytes,
            random: Random(1),
            skew: 4,
            processed_tokens: 0,
            model,
        }
    }

    /// Sets the number of the first pass.
    pub fn starting_at(mut self, first: u64) -> Scene {
        self.first_pass = first;
        self
    }

    /// Starts with all experts in the page cache, as after an earlier run. The first pass evicts
    /// what doesn't fit.
    pub fn with_warm_cache(mut self) -> Scene {
        for expert in self.experts.iter_mut().flatten() {
            *expert = Expert {
                parts_in_ram: PARTS_PER_EXPERT,
                ..Expert::default()
            };
        }
        self
    }

    /// Simulates an engine that needs all experts in every pass, although only half of them fit
    /// into RAM. Its passes are unknown. In the last second, it has read two layers, and the kernel
    /// has evicted the next two.
    pub fn read_without_pass(mut self, seconds: usize) -> Scene {
        let sets = self.experts.len();
        for (set, experts) in self.experts.iter_mut().enumerate() {
            let parts_if = |applies| if applies { PARTS_PER_EXPERT } else { 0 };
            let middle = sets / 2;
            for expert in experts {
                expert.parts_in_ram = parts_if(set < middle);
                expert.parts_read = parts_if(set + 2 == middle || set + 1 == middle);
                expert.parts_evicted = parts_if(set == middle || set == middle + 1);
            }
        }
        let model = (0..sets).map(|set| {
            let parts = self.experts[set].iter().map(|expert| expert.parts_read);
            parts.sum::<u64>() * self.set_bytes_in_file(set) / PARTS_PER_EXPERT
        });
        let latest = model.sum::<u64>();
        for second in 0..seconds {
            let tenths = if second == 0 {
                10
            } else {
                2 + self.random.below(9)
            };
            self.reads_by_second.push(BytesRead {
                model: latest / 10 * tenths,
                other: 0,
            });
        }
        self
    }

    /// Simulates a time window in which the engine has computed several passes and accessed bits were
    /// checked. The engine reads copies of some tensors. An expert is `Changed` if it was read from
    /// disk in the last second. With `huge_pages`, only every eighth expert has a page of its own.
    pub fn check_accesses(mut self, passes: usize, copied: &[TensorId], huge_pages: bool) -> Scene {
        let is_copied = |id: &TensorId| copied.contains(id);
        let tensors = self.model.tensors().map(|(id, tensor)| match () {
            () if is_copied(&id) => Check::NeverSeen,
            () if tensor.range.len_bytes() <= 4 * KIB => Check::Shared,
            () => Check::Accessed,
        });
        let tensors = tensors.collect();
        let mut experts = Vec::new();
        for set in 0..self.experts.len() {
            // One of the tensors is enough to find out which experts were used.
            let stacks = &self.model.expert_sets()[set].tensors;
            let is_hidden = stacks.iter().all(is_copied);
            let used: Vec<_> = (0..passes).map(|_| self.choose(set, ONE_TOKEN)).collect();
            let of_set = (0..).zip(&self.experts[set]).map(|(number, expert)| {
                let is_used = used.iter().any(|used| used.contains(&number));
                match is_used {
                    _ if is_hidden => Check::NeverSeen,
                    _ if expert.parts_read > 0 => Check::Changed,
                    true if huge_pages && number % 8 != 0 => Check::Shared,
                    true => Check::Accessed,
                    false => Check::NotSeen,
                }
            });
            experts.push(of_set.collect());
        }
        self.checks = Some(Checks { tensors, experts });
        self.sources.insert(Source::Accessed, SourceState::Working);
        self
    }

    /// Sets the location from which the engine reads these tensors. Call this before the first
    /// pass.
    pub fn with_location(mut self, location: Location, tensors: &[TensorId]) -> Scene {
        for id in tensors {
            self.locations[usize::try_from(id.0).unwrap()] = location;
        }
        self
    }

    /// Adds an expert cache with room for this many experts of each set. It's empty at first.
    pub fn with_expert_cache(mut self, slots: usize) -> Scene {
        self.uses_expert_cache = true;
        self.expert_cache = Some(ExpertCache {
            slots,
            experts: vec![Vec::new(); self.experts.len()],
            found: vec![BTreeSet::new(); self.experts.len()],
        });
        self
    }

    /// Enables the text source.
    pub fn with_text(mut self) -> Scene {
        self.sources.insert(Source::Text, SourceState::Working);
        self
    }

    /// Removes the text of the last `passes` passes, as if their events had been lost.
    pub fn lose_text(&mut self, passes: usize) {
        for pass in self.passes.iter_mut().rev().take(passes) {
            pass.pass.text = None;
        }
    }

    /// Returns the next tokens of the story.
    fn next_tokens(&mut self, tokens: u32) -> String {
        let begins = self.processed_tokens;
        let tokens = usize::try_from(tokens).unwrap();
        self.processed_tokens += tokens;
        TEXT.split_terminator('|')
            .cycle()
            .skip(begins)
            .take(tokens)
            .collect()
    }

    /// Simulates this many passes with the same properties.
    pub fn run(mut self, passes: u32, like: PassParams) -> Scene {
        for _ in 0..passes {
            self.pass(like);
        }
        self
    }

    fn pass(&mut self, like: PassParams) {
        let number = self.first_pass + u64::try_from(self.passes.len()).unwrap();
        self.skew = (self.skew + self.random.below(3))
            .saturating_sub(1)
            .clamp(2, 7);
        let mut used = Vec::new();
        for set in 0..self.experts.len() {
            let experts = self.choose(set, like);
            if let Some(cache) = &mut self.expert_cache {
                cache.look_up(set, &experts);
            }
            self.read_experts(set, number, &experts);
            used.push(experts);
        }
        self.evict(number);
        let start = self.engine.now;
        let end = Time(start.0 + like.duration_ns);
        self.engine = Engine {
            state: EngineState::Live,
            since: end,
            now: end,
            ..self.engine
        };
        let oldest = self.kept.map_or(number, |(oldest, _)| oldest);
        self.kept = Some((oldest, number));
        let text = Some(self.next_tokens(like.tokens));
        self.passes.push(SimulatedPass {
            pass: Pass {
                number: PassNumber(number),
                call: CallId(number),
                model: ModelId(1),
                kind: like.kind,
                began: start,
                end: PassEnd::Completed {
                    ns: Some(like.duration_ns),
                },
                tokens: like.tokens,
                outputs: 1,
                draft_passes: like.draft_passes,
                disk_shared_with: Vec::new(),
                text,
            },
            experts: used,
            usage: Usage::No,
            disk: None,
        });
        let Stats { used, disk, .. } = self.stats(&tt_view::all_tensors(&self.model));
        if let Some(pass) = self.passes.last_mut() {
            (pass.usage, pass.disk) = (used, disk);
        }
    }

    /// Picks the experts of a pass. Some experts are used far more often than others, and about a
    /// third of those from the previous pass are used again. How often a rare one is picked varies
    /// over time, as it does with real text. Of several adapters, all layers use the same one.
    fn choose(&mut self, set: usize, like: PassParams) -> BTreeSet<u32> {
        if self.model.expert_sets()[set].is_adapters {
            return BTreeSet::from([1]);
        }
        let all = u64::try_from(self.experts[set].len()).unwrap();
        let wanted = self.model.expert_sets()[set].used_per_token;
        let wanted = usize::try_from(wanted.unwrap_or(2)).unwrap();
        let before = self.passes.last().map(|pass| pass.experts[set].clone());
        let before = before.filter(|_| like.tokens == 1).unwrap_or_default();
        let mut selected = BTreeSet::new();
        let common = self.skew;
        for _ in 0..like.tokens.min(200) {
            let kept = before.iter().filter(|_| self.random.below(3) == 0);
            let mut of_token: BTreeSet<u32> = kept.take(wanted).copied().collect();
            while of_token.len() < wanted {
                // Rank of the expert by how often it's used. The minimum of several random numbers
                // favors low ranks, which are the common experts.
                let rank = (0..common).map(|_| self.random.below(all)).min().unwrap();
                // Each set ranks its experts differently.
                let number = (rank * 37 + u64::try_from(set).unwrap() * 11) % all;
                of_token.insert(u32::try_from(number).unwrap());
            }
            selected.extend(of_token);
        }
        selected
    }

    /// Reads the missing parts of the used experts from disk, and some of the next expert as
    /// read-ahead.
    fn read_experts(&mut self, set: usize, pass: u64, used: &BTreeSet<u32>) {
        let in_file = self.set_bytes_in_file(set) > 0;
        for expert in &mut self.experts[set] {
            expert.parts_read = 0;
        }
        for number in used {
            let index = usize::try_from(*number).unwrap();
            let is_hit = self.is_cached(set, *number);
            let expert = &mut self.experts[set][index];
            if is_hit {
                expert.last_use = Some(pass);
                continue;
            }
            let missing = if in_file {
                PARTS_PER_EXPERT - expert.parts_in_ram
            } else {
                0
            };
            expert.parts_read += missing;
            expert.parts_in_ram += missing;
            expert.last_use = Some(pass);
            expert.last_touch = pass;
            if missing == 0 {
                continue;
            }
            // Occasionally the kernel reads far ahead.
            let ahead = if self.random.below(12) == 0 {
                PARTS_PER_EXPERT
            } else {
                self.random.below(3)
            };
            if let Some(next) = self.experts[set].get_mut(index + 1) {
                let read = ahead.min(PARTS_PER_EXPERT - next.parts_in_ram);
                next.parts_read += read;
                next.parts_in_ram += read;
                next.last_touch = pass;
            }
        }
    }

    /// Whether the latest pass found an expert in the expert cache.
    fn is_cached(&self, set: usize, expert: u32) -> bool {
        let cache = self.expert_cache.as_ref();
        cache.is_some_and(|cache| cache.found[set].contains(&expert))
    }

    /// Evicts the least recently used experts until the rest fits into RAM. Experts that this pass
    /// used or read are kept.
    fn evict(&mut self, pass: u64) {
        let part_bytes: Vec<u64> = (0..self.experts.len())
            .map(|set| self.set_bytes_in_file(set) / PARTS_PER_EXPERT)
            .collect();
        let in_ram = |set: &Vec<Expert>| set.iter().map(|expert| expert.parts_in_ram).sum::<u64>();
        let sets = self.experts.iter().zip(&part_bytes);
        let mut taken: u64 = sets.map(|(set, bytes)| in_ram(set) * bytes).sum();
        let mut oldest: Vec<(u64, u64, usize, usize)> = Vec::new();
        for (set, experts) in self.experts.iter().enumerate() {
            for (index, expert) in experts.iter().enumerate() {
                if expert.parts_in_ram > 0 && expert.last_touch < pass {
                    oldest.push((expert.last_touch, self.random.below(1 << 30), set, index));
                }
            }
        }
        oldest.sort_unstable();
        for (_, _, set, index) in oldest {
            let expert = &mut self.experts[set][index];
            while taken > self.room_bytes && expert.parts_in_ram > 0 {
                expert.parts_in_ram -= 1;
                taken -= part_bytes[set];
            }
        }
    }

    /// Size of one expert of this set, counting only the tensors that the engine reads from the
    /// file.
    fn set_bytes_in_file(&self, set: usize) -> u64 {
        let set = &self.model.expert_sets()[set];
        let tensors = set
            .tensors
            .iter()
            .filter(|id| self.location(**id) == Location::File);
        tensors.map(|id| self.slice_bytes(*id)).sum()
    }

    fn slice_bytes(&self, id: TensorId) -> u64 {
        self.slice_bytes[usize::try_from(id.0).unwrap()]
    }

    fn location(&self, id: TensorId) -> Location {
        self.locations[usize::try_from(id.0).unwrap()]
    }

    /// Returns where an expert of a tensor counts in this sum.
    fn expert_location(&self, sum: &Sum, id: TensorId, expert: u32) -> Location {
        let set = self.model.tensor(id).unwrap().expert_set.unwrap();
        let is_cached = self.is_cached(usize::try_from(set.0).unwrap(), expert);
        match sum.counts_cache && is_cached {
            true => Location::Gpu,
            false => self.location(id),
        }
    }

    /// Returns the latest pass, so that a test can modify it.
    pub fn latest(&mut self) -> &mut Pass {
        &mut self.passes.last_mut().unwrap().pass
    }

    /// Makes the last `passes` passes share an interval, so that their disk reads can't be told
    /// apart.
    pub fn share_disk_reads(&mut self, passes: usize) {
        let shared = self.passes.len() - passes..;
        let shared = &mut self.passes[shared];
        let numbers: Vec<PassNumber> = shared.iter().map(|pass| pass.pass.number).collect();
        for pass in shared {
            let others = numbers.iter().filter(|id| **id != pass.pass.number);
            pass.pass.disk_shared_with = others.copied().collect();
        }
    }

    pub fn state(&mut self, state: EngineState, seconds: u64) {
        let since = self.engine.now;
        let now = Time(since.0 + seconds * SECOND);
        self.engine = Engine {
            state,
            since,
            now,
            ..self.engine
        };
    }

    pub fn frame_data(&self) -> FrameData<'_> {
        FrameData {
            origin: self.origin,
            start: Some(&self.start),
            engine: self.engine,
            sources: &self.sources,
            losses: &self.losses,
            paused: self.paused,
            printed: self.printed,
            notes: self.notes.clone(),
            is_finished: self.is_finished,
            awaits_next: self.awaits_next,
            has_next: self.has_next,
            model: self
                .load_state
                .map(|load_state| self.shown_model(load_state)),
        }
    }

    fn shown_model(&self, load_state: LoadState) -> ShownModel<'_> {
        let latest = self.passes.last();
        let prompt = latest.filter(|pass| pass.pass.kind == PassKind::Prompt);
        let prompt = prompt.map(|_| self.passes.iter().rev());
        let prompt = prompt.map(|pass| pass.take_while(|pass| pass.pass.kind == PassKind::Prompt));
        ShownModel {
            model: &self.model,
            load_state,
            position: Some(self.position.0),
            model_count: self.position.1,
            has_encoder: self.has_encoder,
            pass: latest.map(|pass| &pass.pass),
            available_passes: self
                .kept
                .map(|(oldest, latest)| (PassNumber(oldest), PassNumber(latest))),
            passes_left_out: self.passes_left_out,
            window: self.range_usage(self.window()),
            prompt: prompt.map(|pass| self.range_usage(pass)),
            cache_bytes: self.cache_bytes,
            uses_expert_cache: self.uses_expert_cache,
            cache_lookups: Box::new(|pieces| self.cache_lookups(pieces)),
            read_ahead_bytes: self.read_ahead_bytes,
            graph_match: latest.map(|_| GraphMatch {
                tensors: 190,
                matched: 190,
            }),
            stats: Box::new(|pieces| self.stats(pieces)),
            use_count: Box::new(|pieces| self.use_count(pieces)),
            accessed: self.checks.as_ref().map(|checks| -> PieceQuery<Accessed> {
                Box::new(|pieces| self.accessed(checks, pieces))
            }),
            reads_by_second: match latest {
                Some(_) => Vec::new(),
                None => self.reads_by_second.clone(),
            },
            nearby_passes: self.passes.iter().map(|pass| &pass.pass).collect(),
            usage: Box::new(|pass| self.find(pass).map_or(Usage::No, |pass| pass.usage.clone())),
            disk: Box::new(|pass| self.disk(pass)),
            disk_after: Box::new(|_| Some(DiskReads::default())),
        }
    }

    fn disk(&self, pass: PassNumber) -> Option<DiskReads> {
        let latest = self.passes.last().map(|pass| pass.pass.number);
        if Some(pass) != latest {
            return Some(DiskReads {
                model: self.find(pass)?.disk?,
                ..DiskReads::default()
            });
        }
        let model = self.stats(&all_tensors(&self.model)).disk?;
        Some(DiskReads {
            model,
            other: UnattributedReads {
                other_bytes: self.other_bytes,
                is_partial: model.is_partial,
                ..UnattributedReads::default()
            },
        })
    }

    /// Whether the latest pass may have read more than what was reported so far.
    fn is_disk_partial(&self) -> bool {
        let running = |pass: &SimulatedPass| pass.pass.end == PassEnd::Running;
        self.is_disk_partial || self.passes.last().is_some_and(running)
    }

    fn find(&self, pass: PassNumber) -> Option<&SimulatedPass> {
        self.passes
            .iter()
            .find(|simulated| simulated.pass.number == pass)
    }

    /// Returns the last passes that generated text, or those of an encoder that did the same as the
    /// latest one.
    fn window(&self) -> impl Iterator<Item = &SimulatedPass> {
        let kind = self.passes.last().map(|pass| pass.pass.kind);
        let kind = kind.filter(|kind| *kind != PassKind::Prompt);
        let kind = kind.unwrap_or(PassKind::Generating);
        let passes = self.passes.iter().rev();
        let same = passes.filter(move |pass| pass.pass.kind == kind);
        same.take(WINDOW)
    }

    fn range_usage<'a>(&self, passes: impl Iterator<Item = &'a SimulatedPass>) -> RangeUsage {
        let passes: Vec<&SimulatedPass> = passes.collect();
        let (mut used, mut slices) = (0, 0);
        for (set, id) in self.model.expert_sets().iter().zip((0..).map(SetId)) {
            let of_set =
                |pass: &&SimulatedPass| pass.experts[usize::try_from(id.0).unwrap()].clone();
            let experts: BTreeSet<u32> = passes.iter().flat_map(of_set).collect();
            for expert in experts {
                used += self.model.piece_bytes(Piece::Expert { set: id, expert });
                slices += u64::try_from(set.tensors.len()).unwrap();
            }
        }
        for (_, tensor) in self.model.tensors() {
            used += match tensor.read_pattern {
                ReadPattern::Whole | ReadPattern::ByRowAndWhole { .. } => tensor.range.len_bytes(),
                ReadPattern::ByRow { rows } => tensor.range.len_bytes() / rows,
                ReadPattern::ByExpert { .. } => 0,
            };
        }
        let need_bytes = used + slices * 48 * KIB;
        let used = if self.experts_hidden.is_some() {
            Amount::AtLeast(used)
        } else {
            Amount::Exactly(used)
        };
        RangeUsage {
            passes: u32::try_from(passes.len()).unwrap(),
            used: WorkingSet {
                used,
                // The synthetic models have nothing on a GPU.
                used_without_gpu: used,
                need_bytes: Some(need_bytes),
            },
        }
    }

    fn use_count(&self, pieces: &[Piece]) -> UseCount {
        let mut count = UseCount::default();
        for pass in self.window() {
            if pieces.iter().any(|piece| self.is_piece_used(pass, *piece)) {
                count.used += 1;
            } else if self.experts_hidden.is_some() {
                count.unknown += 1;
            }
        }
        count
    }

    fn accessed(&self, checks: &Checks, pieces: &[Piece]) -> Accessed {
        let mut sum = Accessed {
            start: Time(self.engine.now.0 - SECOND / 4),
            end: self.engine.now,
            ..Accessed::default()
        };
        let mut add = |check, bytes| {
            let sum = match check {
                Check::Accessed => &mut sum.accessed_bytes,
                Check::Shared => &mut sum.shared_bytes,
                Check::Changed => &mut sum.changed_bytes,
                Check::NotSeen => &mut sum.not_seen_bytes,
                Check::NeverSeen => {
                    sum.never_seen_bytes += bytes;
                    &mut sum.not_seen_bytes
                }
            };
            *sum += bytes;
        };
        let experts_of = |set: SetId| &checks.experts[usize::try_from(set.0).unwrap()];
        let mut table_bytes = 0;
        for piece in pieces {
            let bytes = self.model.piece_bytes(*piece);
            let id = match piece {
                Piece::Expert { set, expert } => {
                    add(experts_of(*set)[usize::try_from(*expert).unwrap()], bytes);
                    continue;
                }
                Piece::Tensor(id) => *id,
                Piece::Rows { tensor, .. } | Piece::Bytes { tensor, .. } => *tensor,
                Piece::Slice { .. } => unreachable!("slices are never queried"),
            };
            let tensor = self.model.tensor(id).unwrap();
            match (tensor.read_pattern, tensor.expert_set) {
                (ReadPattern::ByRow { .. }, _) => table_bytes += bytes,
                (_, Some(set)) => {
                    let experts = experts_of(set);
                    for check in experts {
                        add(*check, bytes / u64::try_from(experts.len()).unwrap());
                    }
                }
                _ => add(checks.tensors[usize::try_from(id.0).unwrap()], bytes),
            }
        }
        Accessed { table_bytes, ..sum }
    }

    fn cache_lookups(&self, pieces: &[Piece]) -> Option<CacheLookups> {
        let latest = self.passes.last()?;
        self.expert_cache.as_ref()?;
        let (mut queried, mut cached_bytes) = (BTreeSet::new(), 0);
        for piece in pieces {
            let (set, experts, bytes) = match *piece {
                Piece::Expert { set, expert } => {
                    (set, expert..expert + 1, self.model.piece_bytes(*piece))
                }
                Piece::Tensor(id) => {
                    let Some(set) = self.model.tensor(id).unwrap().expert_set else {
                        continue;
                    };
                    let experts = self.model.expert_set(set).unwrap().experts;
                    (set, 0..experts, self.slice_bytes(id))
                }
                _ => unreachable!("only queried for whole tensors and experts"),
            };
            let set = usize::try_from(set.0).unwrap();
            for expert in experts {
                queried.insert((set, expert));
                cached_bytes += if self.is_cached(set, expert) {
                    bytes
                } else {
                    0
                };
            }
        }
        if queried.is_empty() || self.experts_hidden.is_some() {
            return None;
        }
        let number = |experts: &dyn Fn(&(usize, u32)) -> bool| {
            u64::try_from(queried.iter().filter(|expert| experts(expert)).count()).unwrap()
        };
        let is_used = |(set, expert): &(usize, u32)| latest.experts[*set].contains(expert);
        let is_cached = |(set, expert): &(usize, u32)| self.is_cached(*set, *expert);
        Some(CacheLookups {
            experts: number(&|_| true),
            used: number(&is_used),
            hits: number(&|expert| is_used(expert) && is_cached(expert)),
            cached: number(&is_cached),
            cached_bytes,
        })
    }

    fn is_piece_used(&self, pass: &SimulatedPass, piece: Piece) -> bool {
        match piece {
            Piece::Expert { set, expert } => {
                let experts = &pass.experts[usize::try_from(set.0).unwrap()];
                self.experts_hidden.is_none() && experts.contains(&expert)
            }
            _ => true,
        }
    }

    fn sum(&self, pieces: &[Piece], counts_cache: bool) -> Sum {
        let mut sum = Sum {
            counts_cache,
            ..Sum::default()
        };
        for piece in pieces {
            self.add(&mut sum, *piece);
        }
        sum
    }

    fn stats(&self, pieces: &[Piece]) -> Stats {
        let sum = self.sum(pieces, false);
        let works = |source| self.sources.get(&source) == Some(&SourceState::Working);
        let broken_off = |pass: &SimulatedPass| pass.pass.end == PassEnd::Missing;
        let unknown = sum.unknown.map(|_| {
            let reason = self.experts_hidden.clone();
            reason.unwrap_or(Reason::RowsRevealText)
        });
        let used = match (sum.used_bytes, unknown, self.passes.last()) {
            (_, _, None) => Usage::No,
            (_, _, Some(pass)) if broken_off(pass) => Usage::Unknown(Reason::NotEnded),
            (0, None, _) => Usage::No,
            (0, Some(reason), _) => Usage::Unknown(reason),
            (bytes, None, _) if !sum.at_least => Usage::Yes(Amount::Exactly(bytes)),
            (bytes, ..) => Usage::Yes(Amount::AtLeast(bytes)),
        };
        let is_untraced = self.passes.is_empty() && !self.reads_by_second.is_empty();
        let has_reads = !self.passes.is_empty() || is_untraced;
        let known = |locations| match works(Source::Ram) {
            true => locations,
            false => without_ram(locations),
        };
        let mut locations = known(sum.locations);
        if is_untraced {
            locations.assumed_file_bytes = locations.file.bytes();
        }
        let cache = self.expert_cache.as_ref();
        let with_cache = cache.map(|_| known(self.sum(pieces, true).locations));
        Stats {
            size_bytes: pieces
                .iter()
                .map(|piece| self.model.piece_bytes(*piece))
                .sum(),
            locations,
            locations_with_cache: with_cache.unwrap_or(locations),
            unused_cache: if self.unused_cache_at_least {
                Amount::AtLeast(sum.unused_cache_bytes)
            } else {
                Amount::Exactly(sum.unused_cache_bytes)
            },
            used,
            disk: (works(Source::Disk) && has_reads).then_some(DiskActivity {
                uncertain: self.disk_uncertain,
                used: match self.passes.last() {
                    None => Amount::AtLeast(0),
                    Some(pass)
                        if sum.disk.read_bytes > 0
                            && (self.experts_hidden.is_some() || broken_off(pass)) =>
                    {
                        Amount::AtLeast(0)
                    }
                    _ => Amount::Exactly(sum.used_from_disk_bytes),
                },
                is_partial: self.is_disk_partial(),
                ..sum.disk
            }),
            last_use: sum.last_use.map(PassNumber),
        }
    }

    fn add(&self, sum: &mut Sum, piece: Piece) {
        match piece {
            Piece::Expert { set, expert } => {
                for id in &self.model.expert_set(set).unwrap().tensors {
                    self.add_slice(sum, *id, expert);
                }
                if self.experts_hidden.is_some() {
                    sum.unknown = Some(());
                }
            }
            Piece::Tensor(id) => {
                let tensor = self.model.tensor(id).unwrap();
                match tensor.read_pattern {
                    ReadPattern::ByExpert { experts } => self.add_stack(sum, id, tensor, experts),
                    ReadPattern::ByRow { rows } => self.add_table(sum, id, tensor, rows),
                    _ => self.add_whole(sum, id, tensor.range.len_bytes()),
                }
            }
            Piece::Rows { tensor: id, .. } => {
                let tensor = self.model.tensor(id).unwrap();
                let bytes = self.model.piece_bytes(piece);
                match tensor.read_pattern {
                    ReadPattern::ByRow { .. } => {
                        sum.unknown = Some(());
                        sum.locations.file.unknown_bytes += bytes;
                    }
                    _ => self.add_whole(sum, id, bytes),
                }
            }
            Piece::Bytes {
                tensor: id,
                start,
                end,
            } => {
                let tensor = self.model.tensor(id).unwrap();
                match tensor.read_pattern {
                    ReadPattern::ByExpert { .. } => self.add_bytes(sum, id, (start, end)),
                    ReadPattern::ByRow { .. } => sum.locations.file.unknown_bytes += end - start,
                    _ => self.add_whole(sum, id, end - start),
                }
            }
            Piece::Slice { .. } => unreachable!("slices are never queried"),
        }
    }

    /// Adds a byte range within one expert. The parts of an expert that are in RAM are always the
    /// first ones.
    fn add_bytes(&self, sum: &mut Sum, id: TensorId, (start, end): (u64, u64)) {
        let bytes = self.slice_bytes(id);
        let (number, first) = (start / bytes, start / bytes * bytes);
        assert!(end <= first + bytes, "the range spans two experts");
        let location = self.expert_location(sum, id, u32::try_from(number).unwrap());
        if location != Location::File {
            return sum.add_outside_file(location, end - start);
        }
        let set = self.model.tensor(id).unwrap().expert_set.unwrap();
        let experts = &self.experts[usize::try_from(set.0).unwrap()];
        let expert = &experts[usize::try_from(number).unwrap()];
        let in_ram =
            (first + bytes / PARTS_PER_EXPERT * expert.parts_in_ram).clamp(start, end) - start;
        sum.locations.file.in_ram_bytes += in_ram;
        sum.locations.file.not_in_ram_bytes += end - start - in_ram;
    }

    fn add_stack(&self, sum: &mut Sum, id: TensorId, tensor: &Tensor, experts: u32) {
        for expert in 0..experts {
            self.add_slice(sum, id, expert);
        }
        if self.experts_hidden.is_some() && !self.passes.is_empty() {
            // All experts have the same size, so the amount is known even if the expert numbers
            // aren't.
            let set = self.model.expert_set(tensor.expert_set.unwrap()).unwrap();
            let used = u64::from(set.used_per_token.unwrap_or(1));
            sum.used_bytes += tensor.range.len_bytes() / u64::from(experts) * used;
            sum.at_least |= self.passes.last().is_some_and(|pass| pass.pass.tokens > 1);
        }
    }

    fn add_slice(&self, sum: &mut Sum, id: TensorId, number: u32) {
        let set = self.model.tensor(id).unwrap().expert_set.unwrap();
        let expert =
            &self.experts[usize::try_from(set.0).unwrap()][usize::try_from(number).unwrap()];
        let bytes = self.slice_bytes(id);
        let latest = self.passes.last().map(|pass| pass.pass.number.0);
        let is_hidden = self.experts_hidden.is_some();
        let used = !is_hidden && latest.is_some() && expert.last_use == latest;
        let location = self.expert_location(sum, id, number);
        if location == Location::File {
            let in_ram_bytes = bytes / PARTS_PER_EXPERT * expert.parts_in_ram;
            sum.locations.file.in_ram_bytes += in_ram_bytes;
            sum.locations.file.not_in_ram_bytes += bytes - in_ram_bytes;
            let read_bytes = bytes / PARTS_PER_EXPERT * expert.parts_read;
            sum.disk.read_bytes += read_bytes;
            sum.disk.evicted_bytes += bytes / PARTS_PER_EXPERT * expert.parts_evicted;
            let is_cached = self.is_cached(usize::try_from(set.0).unwrap(), number);
            sum.used_from_disk_bytes += if used && !is_cached { read_bytes } else { 0 };
        } else {
            sum.add_outside_file(location, bytes);
        }
        sum.used_bytes += if used { bytes } else { 0 };
        if !is_hidden {
            sum.last_use = sum.last_use.max(expert.last_use);
        }
    }

    /// Adds an embedding table. Every token of a pass looks up one row, and a third of the table is
    /// in RAM.
    fn add_table(&self, sum: &mut Sum, id: TensorId, tensor: &Tensor, rows: u64) {
        let bytes = tensor.range.len_bytes();
        let latest = self.passes.last();
        sum.last_use = sum.last_use.max(latest.map(|pass| pass.pass.number.0));
        let tokens = latest.map_or(0, |pass| pass.pass.tokens);
        sum.used_bytes += bytes / rows * u64::from(tokens);
        if self.location(id) == Location::File {
            sum.locations.file.in_ram_bytes += bytes / 3;
            sum.locations.file.not_in_ram_bytes += bytes - bytes / 3;
        } else {
            sum.add_outside_file(self.location(id), bytes);
        }
    }

    fn add_whole(&self, sum: &mut Sum, id: TensorId, bytes: u64) {
        if self.location(id) == Location::File {
            sum.locations.file.in_ram_bytes += bytes;
        } else {
            sum.add_outside_file(self.location(id), bytes);
        }
        if let Some(pass) = self.passes.last() {
            sum.used_bytes += bytes;
            sum.last_use = sum.last_use.max(Some(pass.pass.number.0));
        }
    }
}

fn slice_bytes(model: &Model, id: TensorId, tensor: &Tensor) -> u64 {
    match tensor.read_pattern {
        ReadPattern::ByExpert { .. } => model.piece_bytes(Piece::Slice {
            tensor: id,
            expert: 0,
        }),
        _ => 0,
    }
}

/// Returns the same locations without the information about what is in RAM.
fn without_ram(locations: BytesByLocation) -> BytesByLocation {
    let unknown = |at: Residency| Residency {
        unknown_bytes: at.bytes(),
        ..Residency::default()
    };
    BytesByLocation {
        file: unknown(locations.file),
        repacked: unknown(locations.repacked),
        copied: unknown(locations.copied),
        gpu: locations.gpu,
        unknown: locations.unknown,
        assumed_file_bytes: locations.assumed_file_bytes,
        scan_only_bytes: locations.scan_only_bytes,
    }
}

/// Running total over several pieces.
#[derive(Default)]
struct Sum {
    /// Whether experts in the expert cache count as in GPU memory.
    counts_cache: bool,
    locations: BytesByLocation,
    unused_cache_bytes: u64,
    used_bytes: u64,
    at_least: bool,
    unknown: Option<()>,
    disk: DiskActivity,
    used_from_disk_bytes: u64,
    last_use: Option<u64>,
}

impl Sum {
    /// Adds bytes that the engine doesn't read from the file. If it reads a copy instead, the
    /// original is still in the page cache.
    fn add_outside_file(&mut self, location: Location, bytes: u64) {
        let at: &mut Residency = match location {
            Location::File => &mut self.locations.file,
            Location::Repacked => &mut self.locations.repacked,
            Location::Copied => &mut self.locations.copied,
            Location::Gpu => &mut self.locations.gpu,
            Location::Unknown => &mut self.locations.unknown,
        };
        match location {
            Location::Unknown => at.unknown_bytes += bytes,
            _ => at.in_ram_bytes += bytes,
        }
        if matches!(location, Location::Repacked | Location::Copied) {
            self.unused_cache_bytes += bytes;
        }
    }
}

fn start() -> Start {
    Start {
        version: "0.1.0".to_owned(),
        date: Some("2027-03-14T15:09:26Z".to_owned()),
        is_synthetic: false,
        page: PageSize::new(4096).unwrap(),
        machine: Some(Machine {
            kernel: "7.0.0-48-generic".to_owned(),
            processor: "a processor with 7 cores".to_owned(),
            memory_bytes: 12 * GIB,
            gpu_bytes: 0,
        }),
        target: Some(Target {
            program: "llama-server".to_owned(),
            pid: 4711,
        }),
        engine: Some(EngineInfo {
            name: "llama.cpp".to_owned(),
            version: "b13710".to_owned(),
            options: vec![("--no-repack".to_owned(), None)],
        }),
        sources: Vec::new(),
    }
}
