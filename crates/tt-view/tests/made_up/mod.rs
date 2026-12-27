//! A running model that nobody runs: for the stored pictures, and for the example that draws all
//! views.
//!
//! Chance decides which experts a pass uses, always the same way. What is in RAM follows from
//! that, with a cache that drops what was not used for the longest time. All numbers in a picture
//! come from the same few states, so they agree with each other as those of a real engine do.

pub mod models;
pub mod scenes;

use std::collections::{BTreeMap, BTreeSet};

use tt_model::{Model, PageSize, Piece, Reading, SetNo, Tensor, TensorNo};
use tt_session::{
    About, Amount, AtHome, CallNo, Engine, EngineState, Facts, FromDisk, Home, Homes, Machine,
    Matched, ModelNo, OfNoPiece, Pass, PassEnd, PassKind, PassNo, Presence, Reason, Source,
    SourceState, Start, Target, Time, Use, Uses, WorkingSet,
};
use tt_view::{Loaded, Moment, Origin, ReadByPass, Total, everything};

const GIB: u64 = 1 << 30;
const KIB: u64 = 1 << 10;
const SECOND: u64 = 1_000_000_000;

/// An expert is in RAM, dropped and read in so many parts.
const PARTS: u64 = 8;
/// The passes that the view of the last passes counts.
const WINDOW: usize = 64;

/// What somebody asks the made-up engine, and what it answers. The passes read it word by word, and
/// begin again when it is over.
const STORY: &str = "Tell| me| a| story| about| a| boat|.|\n|Once| there| was| a| small| boat| that| \
    had| never| seen| the| sea|.| It| lay| under| a| wil|low| at| the| river|,| and| every| evening| \
    it| asked| the| water| where| it| was| going|.| \"|To| the| sea|,\"| said| the| water|,| \"|as| \
    always|.\"|\n\n|One| night| the| rain| did| not| stop|,| and| in| the| morning| the| river| \
    stood| at| the| wil|low|.| The| boat| felt| its| rope| grow| tight|.| It| had| waited| so| long| \
    for| this| that| it| forgot| to| be| afraid|.|\n\n|";

/// Numbers that look like chance and are the same in every run (splitmix64).
pub struct Chance(pub u64);

impl Chance {
    /// From 0 up to, but not including, `end`.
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
    /// Read in the latest pass.
    parts_read: u64,
    /// The pass that used it last, and the one that used or read it last.
    last_use: Option<u64>,
    last_touch: u64,
}

/// A pass and what it did.
struct Done {
    pass: Pass,
    /// The experts of every set.
    experts: Vec<BTreeSet<u32>>,
    used: Use,
    disk: Option<FromDisk>,
}

/// A model that runs, after its latest pass.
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
    pub over: bool,
    pub awaits_next: bool,
    pub has_next: bool,
    /// The place of the model among those that can be shown.
    pub place: (usize, usize),
    /// None as long as nobody has seen a model.
    pub presence: Option<Presence>,
    /// The oldest pass that is kept, and the latest.
    pub kept: Option<(u64, u64)>,
    pub cache_bytes: Option<u64>,
    pub read_ahead_bytes: Option<u64>,
    /// Why nobody knows which experts were used.
    pub experts_hidden: Option<Reason>,
    pub disk_uncertain: bool,
    /// The latest pass has ended, and what it read last is not told yet.
    pub disk_so_far: bool,
    /// What the engine read in the latest pass that was not from the model.
    pub other_bytes: u64,
    /// Nobody knows of some tensors whether the file lies beside their copies.
    pub beside_at_least: bool,
    /// The number of the first pass. A picture of pass 122 needs no more than some before it.
    first: u64,
    done: Vec<Done>,
    /// Where the engine reads each tensor.
    homes: Vec<Home>,
    /// The bytes that each tensor has of one expert.
    slice_bytes: Vec<u64>,
    experts: Vec<Vec<Expert>>,
    /// So many bytes of experts find room in RAM.
    room_bytes: u64,
    chance: Chance,
    /// How much the text keeps to the common experts.
    common: u64,
    /// So many words of the story were read.
    words: usize,
}

/// What one more pass is like.
#[derive(Clone, Copy, Debug)]
pub struct Like {
    pub tokens: u32,
    pub kind: PassKind,
    pub helpers: u32,
    pub took_ns: u64,
}

pub const ONE_TOKEN: Like = Like {
    tokens: 1,
    kind: PassKind::Generating,
    helpers: 0,
    took_ns: 400_000_000,
};

impl Scene {
    /// Nothing has run yet. Everything is read from the file, and no experts are in RAM.
    pub fn new(model: Model, room_bytes: u64) -> Scene {
        let experts = model.expert_sets().iter();
        let experts =
            experts.map(|set| vec![Expert::default(); usize::try_from(set.experts).unwrap()]);
        let working = [Source::Tensors, Source::Experts, Source::Ram, Source::Disk];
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
            over: false,
            awaits_next: false,
            has_next: false,
            place: (1, 1),
            presence: Some(Presence::Loaded),
            kept: None,
            cache_bytes: Some(123 << 20),
            read_ahead_bytes: Some(128 << 10),
            experts_hidden: None,
            disk_uncertain: false,
            disk_so_far: false,
            other_bytes: 0,
            beside_at_least: false,
            first: 1,
            done: Vec::new(),
            homes: vec![Home::File; model.tensors().count()],
            slice_bytes: model
                .tensors()
                .map(|(no, tensor)| slice_bytes(&model, no, tensor))
                .collect(),
            experts: experts.collect(),
            room_bytes,
            chance: Chance(1),
            common: 4,
            words: 0,
            model,
        }
    }

    /// The passes are counted from this number on.
    pub fn counted_from(mut self, first: u64) -> Scene {
        self.first = first;
        self
    }

    /// An engine that ran before has left as much of the file in RAM as finds room.
    pub fn warm(mut self) -> Scene {
        for expert in self.experts.iter_mut().flatten() {
            expert.parts_in_ram = PARTS;
        }
        self
    }

    /// The engine reads these tensors in another place. It has done so since it loaded the model.
    pub fn at_home(mut self, home: Home, tensors: &[TensorNo]) -> Scene {
        for no in tensors {
            self.homes[usize::try_from(no.0).unwrap()] = home;
        }
        self
    }

    /// Somebody has asked for the text.
    pub fn with_text(mut self) -> Scene {
        self.sources.insert(Source::Text, SourceState::Working);
        self
    }

    /// The words of so many of the last passes are lost.
    pub fn forget_the_words(&mut self, passes: usize) {
        for done in self.done.iter_mut().rev().take(passes) {
            done.pass.text = None;
        }
    }

    /// The next words of the story.
    fn read(&mut self, words: u32) -> String {
        let begins = self.words;
        let words = usize::try_from(words).unwrap();
        self.words += words;
        STORY
            .split_terminator('|')
            .cycle()
            .skip(begins)
            .take(words)
            .collect()
    }

    /// Runs so many passes that are alike.
    pub fn run(mut self, passes: u32, like: Like) -> Scene {
        for _ in 0..passes {
            self.pass(like);
        }
        self
    }

    fn pass(&mut self, like: Like) {
        let no = self.first + u64::try_from(self.done.len()).unwrap();
        self.common = (self.common + self.chance.below(3))
            .saturating_sub(1)
            .clamp(2, 7);
        let mut used = Vec::new();
        for set in 0..self.experts.len() {
            let experts = self.choose(set, like);
            self.touch(set, no, &experts);
            used.push(experts);
        }
        self.drop_the_oldest(no);
        let began = self.engine.now;
        let end = Time(began.0 + like.took_ns);
        self.engine = Engine {
            state: EngineState::Live,
            since: end,
            now: end,
            ..self.engine
        };
        let oldest = self.kept.map_or(no, |(oldest, _)| oldest);
        self.kept = Some((oldest, no));
        let text = Some(self.read(like.tokens));
        self.done.push(Done {
            pass: Pass {
                no: PassNo(no),
                call: CallNo(no),
                model: ModelNo(1),
                kind: like.kind,
                began,
                end: PassEnd::Took { ns: like.took_ns },
                tokens: like.tokens,
                outputs: 1,
                helpers: like.helpers,
                disk_shared_with: Vec::new(),
                text,
            },
            experts: used,
            used: Use::No,
            disk: None,
        });
        let Facts { used, disk, .. } = self.facts(&tt_view::everything(&self.model));
        if let Some(done) = self.done.last_mut() {
            (done.used, done.disk) = (used, disk);
        }
    }

    /// Some experts are used far more often than others, and a third of those that the pass before
    /// used come again. How often a pass asks for a rare one changes with the text.
    fn choose(&mut self, set: usize, like: Like) -> BTreeSet<u32> {
        let all = u64::try_from(self.experts[set].len()).unwrap();
        let wanted = self.model.expert_sets()[set].used_per_token;
        let wanted = usize::try_from(wanted.unwrap_or(2)).unwrap();
        let before = self.done.last().map(|done| done.experts[set].clone());
        let before = before.filter(|_| like.tokens == 1).unwrap_or_default();
        let mut chosen = BTreeSet::new();
        let common = self.common;
        for _ in 0..like.tokens.min(200) {
            let kept = before.iter().filter(|_| self.chance.below(3) == 0);
            let mut of_token: BTreeSet<u32> = kept.take(wanted).copied().collect();
            while of_token.len() < wanted {
                // The place in the order of how often an expert is used. The more numbers there are
                // to take the smallest of, the more often it is one of the common experts.
                let place = (0..common).map(|_| self.chance.below(all)).min().unwrap();
                // Every set has an order of its own.
                let number = (place * 37 + u64::try_from(set).unwrap() * 11) % all;
                of_token.insert(u32::try_from(number).unwrap());
            }
            chosen.extend(of_token);
        }
        chosen
    }

    /// What is missing comes from the disk, and a part of its neighbour with it.
    fn touch(&mut self, set: usize, pass: u64, used: &BTreeSet<u32>) {
        let in_file = self.set_bytes_in_file(set) > 0;
        for expert in &mut self.experts[set] {
            expert.parts_read = 0;
        }
        for number in used {
            let place = usize::try_from(*number).unwrap();
            let expert = &mut self.experts[set][place];
            let missing = if in_file {
                PARTS - expert.parts_in_ram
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
            // Now and then the kernel reads far ahead.
            let ahead = if self.chance.below(12) == 0 {
                PARTS
            } else {
                self.chance.below(3)
            };
            if let Some(next) = self.experts[set].get_mut(place + 1) {
                let read = ahead.min(PARTS - next.parts_in_ram);
                next.parts_read += read;
                next.parts_in_ram += read;
                next.last_touch = pass;
            }
        }
    }

    /// Until everything finds room. What this pass has touched stays.
    fn drop_the_oldest(&mut self, pass: u64) {
        let part_bytes: Vec<u64> = (0..self.experts.len())
            .map(|set| self.set_bytes_in_file(set) / PARTS)
            .collect();
        let in_ram = |set: &Vec<Expert>| set.iter().map(|expert| expert.parts_in_ram).sum::<u64>();
        let sets = self.experts.iter().zip(&part_bytes);
        let mut taken: u64 = sets.map(|(set, bytes)| in_ram(set) * bytes).sum();
        let mut oldest: Vec<(u64, u64, usize, usize)> = Vec::new();
        for (set, experts) in self.experts.iter().enumerate() {
            for (place, expert) in experts.iter().enumerate() {
                if expert.parts_in_ram > 0 && expert.last_touch < pass {
                    oldest.push((expert.last_touch, self.chance.below(1 << 30), set, place));
                }
            }
        }
        oldest.sort_unstable();
        for (_, _, set, place) in oldest {
            let expert = &mut self.experts[set][place];
            while taken > self.room_bytes && expert.parts_in_ram > 0 {
                expert.parts_in_ram -= 1;
                taken -= part_bytes[set];
            }
        }
    }

    /// The bytes of one expert that the engine reads in the file.
    fn set_bytes_in_file(&self, set: usize) -> u64 {
        let set = &self.model.expert_sets()[set];
        let tensors = set
            .tensors
            .iter()
            .filter(|no| self.home(**no) == Home::File);
        tensors.map(|no| self.slice_bytes(*no)).sum()
    }

    fn slice_bytes(&self, no: TensorNo) -> u64 {
        self.slice_bytes[usize::try_from(no.0).unwrap()]
    }

    fn home(&self, no: TensorNo) -> Home {
        self.homes[usize::try_from(no.0).unwrap()]
    }

    /// Changes the latest pass.
    pub fn latest(&mut self) -> &mut Pass {
        &mut self.done.last_mut().unwrap().pass
    }

    /// The latest passes share what they read from the disk.
    pub fn share_the_disk(&mut self, passes: usize) {
        let shared = self.done.len() - passes..;
        let shared = &mut self.done[shared];
        let numbers: Vec<PassNo> = shared.iter().map(|done| done.pass.no).collect();
        for done in shared {
            let others = numbers.iter().filter(|no| **no != done.pass.no);
            done.pass.disk_shared_with = others.copied().collect();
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

    pub fn moment(&self) -> Moment<'_> {
        Moment {
            origin: self.origin,
            start: Some(&self.start),
            engine: self.engine,
            sources: &self.sources,
            losses: &self.losses,
            paused: self.paused,
            printed: self.printed,
            notes: self.notes.clone(),
            over: self.over,
            awaits_next: self.awaits_next,
            has_next: self.has_next,
            model: self.presence.map(|presence| self.seen(presence)),
        }
    }

    fn seen(&self, presence: Presence) -> Loaded<'_> {
        let latest = self.done.last();
        let prompt = latest.filter(|done| done.pass.kind == PassKind::Prompt);
        let prompt = prompt.map(|_| self.done.iter().rev());
        let prompt = prompt.map(|done| done.take_while(|done| done.pass.kind == PassKind::Prompt));
        Loaded {
            model: &self.model,
            presence,
            place: Some(self.place.0),
            models: self.place.1,
            pass: latest.map(|done| &done.pass),
            kept: self
                .kept
                .map(|(oldest, latest)| (PassNo(oldest), PassNo(latest))),
            window: self.total(self.window()),
            prompt: prompt.map(|done| self.total(done)),
            cache_bytes: self.cache_bytes,
            read_ahead_bytes: self.read_ahead_bytes,
            matched: latest.map(|_| Matched {
                tensors: 190,
                matched: 190,
            }),
            facts: Box::new(|pieces| self.facts(pieces)),
            uses: Box::new(|pieces| self.uses(pieces)),
            around: self.done.iter().map(|done| &done.pass).collect(),
            used: Box::new(|pass| self.find(pass).map_or(Use::No, |done| done.used.clone())),
            disk: Box::new(|pass| self.disk(pass)),
            afterwards: Box::new(|_| Some(ReadByPass::default())),
        }
    }

    fn disk(&self, pass: PassNo) -> Option<ReadByPass> {
        let latest = self.done.last().map(|done| done.pass.no);
        if Some(pass) != latest {
            return Some(ReadByPass {
                of_tensors: self.find(pass)?.disk?,
                ..ReadByPass::default()
            });
        }
        let of_tensors = self.facts(&everything(&self.model)).disk?;
        Some(ReadByPass {
            of_tensors,
            of_none: OfNoPiece {
                other_bytes: self.other_bytes,
                so_far: of_tensors.so_far,
                ..OfNoPiece::default()
            },
        })
    }

    /// Whether the latest pass can have read more than is told.
    fn is_so_far(&self) -> bool {
        let running = |done: &Done| done.pass.end == PassEnd::Running;
        self.disk_so_far || self.done.last().is_some_and(running)
    }

    fn find(&self, pass: PassNo) -> Option<&Done> {
        self.done.iter().find(|done| done.pass.no == pass)
    }

    fn window(&self) -> impl Iterator<Item = &Done> {
        let passes = self.done.iter().rev();
        let generating = passes.filter(|done| done.pass.kind == PassKind::Generating);
        generating.take(WINDOW)
    }

    fn total<'a>(&self, passes: impl Iterator<Item = &'a Done>) -> Total {
        let passes: Vec<&Done> = passes.collect();
        let (mut used, mut slices) = (0, 0);
        for (set, no) in self.model.expert_sets().iter().zip((0..).map(SetNo)) {
            let of_set = |done: &&Done| done.experts[usize::try_from(no.0).unwrap()].clone();
            let experts: BTreeSet<u32> = passes.iter().flat_map(of_set).collect();
            for expert in experts {
                used += self.model.piece_bytes(Piece::Expert { set: no, expert });
                slices += u64::try_from(set.tensors.len()).unwrap();
            }
        }
        for (_, tensor) in self.model.tensors() {
            used += match tensor.reading {
                Reading::Whole | Reading::ByRowAndWhole { .. } => tensor.range.len_bytes(),
                Reading::ByRow { rows } => tensor.range.len_bytes() / rows,
                Reading::ByExpert { .. } => 0,
            };
        }
        let need_bytes = used + slices * 48 * KIB;
        let hidden = self.experts_hidden.is_some();
        Total {
            passes: u32::try_from(passes.len()).unwrap(),
            used: WorkingSet {
                used: if hidden {
                    Amount::AtLeast(used)
                } else {
                    Amount::Exactly(used)
                },
                need_bytes: Some(need_bytes),
            },
        }
    }

    fn uses(&self, pieces: &[Piece]) -> Uses {
        let mut uses = Uses::default();
        for done in self.window() {
            if pieces.iter().any(|piece| self.uses_piece(done, *piece)) {
                uses.used += 1;
            } else if self.experts_hidden.is_some() {
                uses.unknown += 1;
            }
        }
        uses
    }

    fn uses_piece(&self, done: &Done, piece: Piece) -> bool {
        match piece {
            Piece::Expert { set, expert } => {
                let experts = &done.experts[usize::try_from(set.0).unwrap()];
                self.experts_hidden.is_none() && experts.contains(&expert)
            }
            _ => true,
        }
    }

    fn facts(&self, pieces: &[Piece]) -> Facts {
        let mut sum = Sum::default();
        for piece in pieces {
            self.add(&mut sum, *piece);
        }
        let works = |source| self.sources.get(&source) == Some(&SourceState::Working);
        let broken_off = |done: &Done| done.pass.end == PassEnd::BrokenOff;
        let unknown = sum.unknown.map(|_| {
            let hidden = self.experts_hidden.clone();
            hidden.unwrap_or(Reason::RowsAreText)
        });
        let used = match (sum.used_bytes, unknown, self.done.last()) {
            (_, _, None) => Use::No,
            (_, _, Some(done)) if broken_off(done) => Use::Unknown(Reason::NotEnded),
            (0, None, _) => Use::No,
            (0, Some(why), _) => Use::Unknown(why),
            (bytes, None, _) if !sum.at_least => Use::Yes(Amount::Exactly(bytes)),
            (bytes, ..) => Use::Yes(Amount::AtLeast(bytes)),
        };
        Facts {
            size_bytes: pieces
                .iter()
                .map(|piece| self.model.piece_bytes(*piece))
                .sum(),
            homes: if works(Source::Ram) {
                sum.homes
            } else {
                without_ram(sum.homes)
            },
            beside_copy: if self.beside_at_least {
                Amount::AtLeast(sum.beside_copy_bytes)
            } else {
                Amount::Exactly(sum.beside_copy_bytes)
            },
            used,
            disk: (works(Source::Disk) && !self.done.is_empty()).then_some(FromDisk {
                uncertain: self.disk_uncertain,
                used: match self.done.last() {
                    Some(done)
                        if sum.disk.read_bytes > 0
                            && (self.experts_hidden.is_some() || broken_off(done)) =>
                    {
                        Amount::AtLeast(0)
                    }
                    _ => Amount::Exactly(sum.used_from_disk_bytes),
                },
                so_far: self.is_so_far(),
                ..sum.disk
            }),
            last_use: sum.last_use.map(PassNo),
        }
    }

    fn add(&self, sum: &mut Sum, piece: Piece) {
        match piece {
            Piece::Expert { set, expert } => {
                for no in &self.model.expert_set(set).unwrap().tensors {
                    self.add_slice(sum, *no, expert);
                }
                if self.experts_hidden.is_some() {
                    sum.unknown = Some(());
                }
            }
            Piece::Tensor(no) => {
                let tensor = self.model.tensor(no).unwrap();
                match tensor.reading {
                    Reading::ByExpert { experts } => self.add_stack(sum, no, tensor, experts),
                    Reading::ByRow { rows } => self.add_table(sum, no, tensor, rows),
                    _ => self.add_whole(sum, no, tensor.range.len_bytes()),
                }
            }
            Piece::Rows { tensor: no, .. } => {
                let tensor = self.model.tensor(no).unwrap();
                let bytes = self.model.piece_bytes(piece);
                match tensor.reading {
                    Reading::ByRow { .. } => {
                        sum.unknown = Some(());
                        sum.homes.file.unknown_bytes += bytes;
                    }
                    _ => self.add_whole(sum, no, bytes),
                }
            }
            Piece::Bytes {
                tensor: no,
                start,
                end,
            } => {
                let tensor = self.model.tensor(no).unwrap();
                match tensor.reading {
                    Reading::ByExpert { .. } => self.add_bytes(sum, no, (start, end)),
                    Reading::ByRow { .. } => sum.homes.file.unknown_bytes += end - start,
                    _ => self.add_whole(sum, no, end - start),
                }
            }
            Piece::Slice { .. } => unreachable!("nothing asks for these"),
        }
    }

    /// Bytes of one expert. Its first parts are those that are in RAM.
    fn add_bytes(&self, sum: &mut Sum, no: TensorNo, (start, end): (u64, u64)) {
        if self.home(no) != Home::File {
            return sum.elsewhere(self.home(no), end - start);
        }
        let bytes = self.slice_bytes(no);
        let (number, first) = (start / bytes, start / bytes * bytes);
        assert!(end <= first + bytes, "these are bytes of two experts");
        let set = self.model.tensor(no).unwrap().expert_set.unwrap();
        let experts = &self.experts[usize::try_from(set.0).unwrap()];
        let expert = &experts[usize::try_from(number).unwrap()];
        let in_ram = (first + bytes / PARTS * expert.parts_in_ram).clamp(start, end) - start;
        sum.homes.file.in_ram_bytes += in_ram;
        sum.homes.file.not_in_ram_bytes += end - start - in_ram;
    }

    fn add_stack(&self, sum: &mut Sum, no: TensorNo, tensor: &Tensor, experts: u32) {
        for expert in 0..experts {
            self.add_slice(sum, no, expert);
        }
        if self.experts_hidden.is_some() && !self.done.is_empty() {
            // All experts have the same size, so the bytes are known without the numbers.
            let set = self.model.expert_set(tensor.expert_set.unwrap()).unwrap();
            let used = u64::from(set.used_per_token.unwrap_or(1));
            sum.used_bytes += tensor.range.len_bytes() / u64::from(experts) * used;
            sum.at_least |= self.done.last().is_some_and(|done| done.pass.tokens > 1);
        }
    }

    fn add_slice(&self, sum: &mut Sum, no: TensorNo, number: u32) {
        let set = self.model.tensor(no).unwrap().expert_set.unwrap();
        let expert =
            &self.experts[usize::try_from(set.0).unwrap()][usize::try_from(number).unwrap()];
        let bytes = self.slice_bytes(no);
        let latest = self.done.last().map(|done| done.pass.no.0);
        let hidden = self.experts_hidden.is_some();
        let used = !hidden && latest.is_some() && expert.last_use == latest;
        if self.home(no) == Home::File {
            let in_ram_bytes = bytes / PARTS * expert.parts_in_ram;
            sum.homes.file.in_ram_bytes += in_ram_bytes;
            sum.homes.file.not_in_ram_bytes += bytes - in_ram_bytes;
            let read_bytes = bytes / PARTS * expert.parts_read;
            sum.disk.read_bytes += read_bytes;
            sum.used_from_disk_bytes += if used { read_bytes } else { 0 };
        } else {
            sum.elsewhere(self.home(no), bytes);
        }
        sum.used_bytes += if used { bytes } else { 0 };
        if !hidden {
            sum.last_use = sum.last_use.max(expert.last_use);
        }
    }

    /// Every pass looks up a row for each of its tokens. A third of the rows are in RAM.
    fn add_table(&self, sum: &mut Sum, no: TensorNo, tensor: &Tensor, rows: u64) {
        let bytes = tensor.range.len_bytes();
        let latest = self.done.last();
        sum.last_use = sum.last_use.max(latest.map(|done| done.pass.no.0));
        let tokens = latest.map_or(0, |done| done.pass.tokens);
        sum.used_bytes += bytes / rows * u64::from(tokens);
        if self.home(no) == Home::File {
            sum.homes.file.in_ram_bytes += bytes / 3;
            sum.homes.file.not_in_ram_bytes += bytes - bytes / 3;
        } else {
            sum.elsewhere(self.home(no), bytes);
        }
    }

    fn add_whole(&self, sum: &mut Sum, no: TensorNo, bytes: u64) {
        if self.home(no) == Home::File {
            sum.homes.file.in_ram_bytes += bytes;
        } else {
            sum.elsewhere(self.home(no), bytes);
        }
        if let Some(done) = self.done.last() {
            sum.used_bytes += bytes;
            sum.last_use = sum.last_use.max(Some(done.pass.no.0));
        }
    }
}

fn slice_bytes(model: &Model, no: TensorNo, tensor: &Tensor) -> u64 {
    match tensor.reading {
        Reading::ByExpert { .. } => model.piece_bytes(Piece::Slice {
            tensor: no,
            expert: 0,
        }),
        _ => 0,
    }
}

/// The same places, when nobody knows what is in RAM.
fn without_ram(homes: Homes) -> Homes {
    let unknown = |at: AtHome| AtHome {
        unknown_bytes: at.bytes(),
        ..AtHome::default()
    };
    Homes {
        file: unknown(homes.file),
        converted: unknown(homes.converted),
        copied: unknown(homes.copied),
        gpu: homes.gpu,
        unknown: homes.unknown,
        unnamed_bytes: homes.unnamed_bytes,
        only_placed_bytes: homes.only_placed_bytes,
    }
}

/// Several pieces added up.
#[derive(Default)]
struct Sum {
    homes: Homes,
    beside_copy_bytes: u64,
    used_bytes: u64,
    at_least: bool,
    unknown: Option<()>,
    disk: FromDisk,
    used_from_disk_bytes: u64,
    last_use: Option<u64>,
}

impl Sum {
    /// What was read from the file to make a copy stays in RAM beside it.
    fn elsewhere(&mut self, home: Home, bytes: u64) {
        let at: &mut AtHome = match home {
            Home::File => &mut self.homes.file,
            Home::Converted => &mut self.homes.converted,
            Home::Copied => &mut self.homes.copied,
            Home::Gpu => &mut self.homes.gpu,
            Home::Unknown => &mut self.homes.unknown,
        };
        match home {
            Home::Unknown => at.unknown_bytes += bytes,
            _ => at.in_ram_bytes += bytes,
        }
        if matches!(home, Home::Converted | Home::Copied) {
            self.beside_copy_bytes += bytes;
        }
    }
}

fn start() -> Start {
    Start {
        version: "0.1.0".to_owned(),
        date: Some("2027-03-14T15:09:26Z".to_owned()),
        made_up: false,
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
        engine: Some(About {
            name: "llama.cpp".to_owned(),
            version: "b13710".to_owned(),
            options: vec![("--no-repack".to_owned(), None)],
        }),
        sources: Vec::new(),
    }
}
