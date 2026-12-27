//! The lines above the map of a running model: which pass is shown, what it read from the disk, and
//! what the last passes used together.

use ratatui::style::Style;
use ratatui::text::{Line, Span};
use tt_model::{Reading, Tensor};
use tt_session::{Amount, AtHome, Facts, Machine, Pass, PassEnd, PassKind, Use, WorkingSet};

use crate::Colours;
use crate::moment::{Loaded, Moment, ReadByPass, Total};
use crate::palette::{Light, Place, of_sign, of_word};
use crate::paper::{FAINT, PLAIN, Paper, Part, STRONG, columns, cut, in_window};
use crate::sources::memory;
use crate::state;
use crate::words::{self, bytes, duration, list, percent, plain, rate, several};

/// The column of the first value in a line, behind the name of the line.
const VALUES: u16 = 13;
/// Blank columns between what one pass read from the disk and the bars for the last passes.
const BEFORE_BARS: u16 = 3;
/// When fewer bars than these find room, the words beside them get shorter.
const LEAST_BARS: u16 = 16;
/// From nothing to the largest amount that is shown.
const BARS: [char; 9] = [' ', '▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

/// The first line of every view: what is observed, and what it does.
pub(crate) fn title(paper: &mut Paper, moment: &Moment, width: u16) {
    let target = moment.start.and_then(|start| start.target.as_ref());
    let program = target.map(|target| format!("{} {}", plain(&target.program), target.pid));
    let program = program.map(|program| cut(&program, 40)).unwrap_or_default();
    let model = moment.model.as_ref().map(|loaded| loaded.model);
    let name = model.map(state::name).unwrap_or_default();
    let size = model.map(|model| bytes(model.size_bytes()));
    let parts = [
        Part::next([Line::styled("tensortop", FAINT), Line::default()]),
        Part::next([Line::from(program), Line::default()]),
        Part::next([60, 36, 24].map(|width| Line::styled(cut(&name, width), STRONG))),
        Part::next([Line::from(size.unwrap_or_default())]),
        Part::at_end([Line::styled(state::word(moment), STRONG)]),
    ];
    paper.parts(0, width, &parts, &[2, 0, 1, 2]);
}

/// What the lines below the title are about.
pub(crate) struct Head<'a> {
    pub loaded: &'a Loaded<'a>,
    /// Stands above the others when the engine reads the whole model from the GPU's memory.
    pub machine: Option<&'a Machine>,
    /// About all tensors together.
    pub whole: &'a Facts,
    pub colours: Colours,
    pub width: u16,
}

impl Head<'_> {
    /// How many lines there are. It is the same for all pictures of a model, so that the map stays
    /// in its place.
    pub(crate) fn rows(&self) -> u16 {
        if self.on_gpu() { 2 } else { 3 }
    }

    /// The GPU has everything that a pass reads from end to end or by expert. An engine leaves the
    /// token table where the processor can read it. Then hardly anything comes from the disk, and
    /// how the memory is shared out matters more.
    // ENGINE(llama.cpp b13710): src/llama-model.cpp llama_model_base::load_tensors
    fn on_gpu(&self) -> bool {
        let read = |tensor: &Tensor| match tensor.reading {
            Reading::ByRow { .. } => 0,
            _ if tensor.skipped => 0,
            _ => tensor.range.len_bytes(),
        };
        let all: u64 = self.loaded.model.tensors().map(|(_, t)| read(t)).sum();
        let gpu = self.whole.homes.gpu.bytes();
        gpu > 0 && gpu >= all && self.machine.is_some()
    }

    pub(crate) fn draw(&self, paper: &mut Paper, row: u16) {
        match self.machine {
            Some(machine) if self.on_gpu() => {
                self.memory(paper, row, machine);
                self.pass(paper, row + 1);
            }
            _ => {
                self.pass(paper, row);
                self.disk(paper, row + 1);
                self.last_passes(paper, row + 2);
            }
        }
    }

    /// `memory      128 GiB installed, 64 GiB of it only for the GPU`
    fn memory(&self, paper: &mut Paper, row: u16, machine: &Machine) {
        paper.text(1, row, "memory", FAINT);
        paper.text(VALUES, row, &memory(machine), PLAIN);
    }

    /// `pass 122    0.40 s   2.5 tokens/s   used 0.69 GiB 18 %    in RAM 2.10 GiB 54 %`
    fn pass(&self, paper: &mut Paper, row: u16) {
        let in_ram = Part::at_end(self.in_ram());
        let Some(pass) = self.loaded.pass else {
            let none = Part::at(VALUES, [Line::from("none seen yet")]);
            let name = Part::at(1, [Line::styled("pass", FAINT)]);
            return paper.parts(row, self.width, &[name, none, in_ram], &[2]);
        };
        let parts = [
            Part::at(1, [named("pass", &pass.no.0.to_string())]),
            Part::at(VALUES, [Line::from(time(pass)), Line::default()]),
            Part::at(22, work(pass).into_iter().map(Line::from)),
            Part::at(37, self.used(&self.whole.used)),
            in_ram,
        ];
        let [time, work, used, in_ram] = [1, 2, 3, 4];
        let shorten = [work, in_ram, work, work, used, used, in_ram, time];
        paper.parts(row, self.width, &parts, &shorten);
    }

    /// `from disk   100 MiB, 90 MiB of it used   ▁▂▂▃▃▇▄▆▂▃▂▄▂▂▄▇█▄▅▂▂▂▆▇▅▃▆▃▄▂▂▅▆█▄▄▃`
    fn disk(&self, paper: &mut Paper, row: u16) {
        let Some(pass) = self.loaded.pass else {
            return;
        };
        let end = self.width.saturating_sub(1);
        let left = |text: &str, gap: u16| end.checked_sub(VALUES + columns(text) + gap);
        let room = |text: &str| left(text, BEFORE_BARS).unwrap_or(0);
        // After the first passes there are not even so many bars.
        let passes = self.loaded.up_to_this().take(usize::from(LEAST_BARS));
        let least = in_window(passes.count());
        let forms = from_disk(pass, (self.loaded.disk)(pass.no));
        let [full, short, shortest] = &forms;
        let text = if room(full) >= least {
            full
        } else if left(short, 0).is_some() {
            // Fewer bars say less than fewer words would.
            short
        } else {
            shortest
        };
        let read: Vec<Option<u64>> = self
            .loaded
            .up_to_this()
            .rev()
            .take(usize::from(room(text)))
            .map(|pass| Some((self.loaded.disk)(pass.no)?.of_model_bytes()))
            .collect();
        let words = cut(text, end.saturating_sub(VALUES));
        let mut parts = vec![
            Part::at(1, [Line::styled("from disk", self.word(Place::Disk))]),
            Part::at(VALUES, [Line::from(words)]),
        ];
        let beside = self.whole.beside_copy;
        if read.iter().all(Option::is_none) {
            // Nobody knows, or there is no room for a single bar.
        } else if beside.bytes() > 0 && read.iter().all(|read| *read == Some(0)) {
            parts.push(Part::at_end(self.unused(beside)));
        } else {
            let bars: String = bars(&read).chars().rev().collect();
            let style = Style::new().fg(of_sign(Place::Disk, Light::Bright, self.colours));
            parts.push(Part::at_end([Line::styled(bars, style)]));
        }
        paper.parts(row, self.width, &parts, &[2, 2]);
    }

    /// What lies in RAM for nothing, in full, in short, and not at all.
    fn unused(&self, beside: Amount) -> [Line<'static>; 3] {
        let named = |name, place| Span::styled(name, of_word(place, self.colours, PLAIN));
        let [mut full, mut short] = at_least(beside).map(|least| {
            let mut line = Line::from(format!("{least}{} of ", bytes(beside.bytes())));
            line.push_span(named("the file", Place::File));
            line
        });
        full.push_span(" lie unused in RAM beside ");
        full.push_span(named("the copy", Place::Copy));
        short.push_span(" unused in RAM");
        [full, short, Line::default()]
    }

    /// `last 64 passes   used 3.16 GiB 81 %  need 3.19 GiB 81 %      K/V cache 128 MiB`
    fn last_passes(&self, paper: &mut Paper, row: u16) {
        let cache = self.loaded.cache_bytes.map(bytes);
        let mut parts = Vec::new();
        if let Some((name, total)) = self.run() {
            parts = vec![
                Part::at(1, [Line::styled(name, FAINT)]),
                Part::at(18, self.used(&Use::Yes(total.used.used))),
                Part::at(38, need(&total.used, self.whole.size_bytes)),
            ];
        } else if self.loaded.pass.is_some() {
            return;
        }
        if let Some(cache) = cache {
            parts.push(Part::at_end([
                named("K/V cache", &cache),
                named("K/V", &cache),
                Line::default(),
            ]));
        }
        let [used, need, cache] = [1, 2, 3];
        paper.parts(row, self.width, &parts, &[cache, need, cache, used]);
    }

    /// The passes that are added up, with the name of the line.
    fn run(&self) -> Option<(String, Total)> {
        let several = |total: Total| several(total.passes.into(), "pass", "passes");
        match self.loaded.prompt {
            Some(prompt) if prompt.passes > 1 => {
                Some((format!("this prompt, {}", several(prompt)), prompt))
            }
            Some(prompt) => Some(("this prompt".to_owned(), prompt)),
            None => match self.loaded.window {
                Total { passes: 0, .. } => None,
                window @ Total { passes: 1, .. } => Some(("last pass".to_owned(), window)),
                window => Some((format!("last {}", several(window)), window)),
            },
        }
    }

    /// How much of what the engine reads is in RAM, or in the memory of the GPU.
    fn in_ram(&self) -> Vec<Line<'static>> {
        let homes = &self.whole.homes;
        let sum =
            |at: fn(&AtHome) -> u64| -> u64 { homes.all().iter().map(|(_, home)| at(home)).sum() };
        let whole = sum(AtHome::bytes);
        let gpu = homes.gpu.bytes();
        let ram = sum(|at| at.in_ram_bytes).saturating_sub(homes.gpu.in_ram_bytes);
        let unknown = sum(|at| at.unknown_bytes);
        if unknown == whole {
            return vec![named("in RAM:", "not known")];
        }
        let copies = homes.converted.in_ram_bytes + homes.copied.in_ram_bytes;
        let most = if copies > homes.file.in_ram_bytes {
            Place::Copy
        } else {
            Place::File
        };
        let [full, short] = if unknown > 0 { AT_LEAST } else { ["", ""] };
        let in_ram =
            |least, amount: String| self.placed("in RAM", most, format!("{least}{amount}"));
        let gpu_memory = |name, amount| self.placed(name, Place::Gpu, amount);
        let both = |mut ram: Line<'static>, gpu: Line<'static>| {
            ram.push_span("  ");
            ram.extend(gpu);
            ram
        };
        let percent = |bytes| percent(bytes, whole);
        let part = |bytes| words::part(bytes, whole);
        match (ram, gpu) {
            (_, 0) => vec![in_ram(full, part(ram)), in_ram(short, percent(ram))],
            (0, _) => vec![
                gpu_memory("on the GPU", part(gpu)),
                gpu_memory("GPU", percent(gpu)),
            ],
            _ => vec![
                both(in_ram(full, part(ram)), gpu_memory("on the GPU", part(gpu))),
                both(in_ram(short, percent(ram)), gpu_memory("GPU", percent(gpu))),
                // One of the two says nothing wrong without the other.
                if ram >= gpu {
                    in_ram(short, percent(ram))
                } else {
                    gpu_memory("GPU", percent(gpu))
                },
            ],
        }
    }

    /// The style of a word that names a place, at the start of a value.
    fn word(&self, place: Place) -> Style {
        of_word(place, self.colours, FAINT)
    }

    /// The name of a place in its colour, and an amount.
    fn placed(&self, name: &'static str, place: Place, value: String) -> Line<'static> {
        Line::from(vec![
            Span::styled(name, self.word(place)),
            Span::raw(format!(" {value}")),
        ])
    }

    fn used(&self, used: &Use) -> Vec<Line<'static>> {
        let whole = self.whole.size_bytes;
        let ([full, short], bytes) = match used {
            Use::No => return vec![named("used", "0")],
            Use::Unknown(_) => return vec![named("used:", "not known")],
            Use::Yes(amount) => (at_least(*amount), amount.bytes()),
        };
        let forms = [
            format!("{full}{}", words::part(bytes, whole)),
            format!("{short}{}", words::like(bytes, whole)),
            format!("{short}{}", percent(bytes, whole)),
        ];
        forms.map(|form| named("used", &form)).into()
    }
}

/// Before an amount that can be larger, in full and in short.
const AT_LEAST: [&str; 2] = ["at least ", "≥ "];

/// What has to stand before this amount.
fn at_least(amount: Amount) -> [&'static str; 2] {
    match amount {
        Amount::Exactly(_) => ["", ""],
        Amount::AtLeast(_) => AT_LEAST,
    }
}

/// A word and its value. The word stands back, so that the eye finds the value.
fn named(name: &str, value: &str) -> Line<'static> {
    Line::from(vec![
        Span::styled(format!("{name} "), FAINT),
        Span::styled(value.to_owned(), PLAIN),
    ])
}

fn time(pass: &Pass) -> String {
    match pass.end {
        PassEnd::Took { ns } => duration(ns),
        PassEnd::Running => "still runs".to_owned(),
        PassEnd::BrokenOff => "end not seen".to_owned(),
    }
}

/// What the pass worked on. Tokens in a second are given only when every token is one of the
/// answer: with a helper model some are only proposed, and thrown away again.
fn work(pass: &Pass) -> Vec<String> {
    let tokens = several(pass.tokens.into(), "token", "tokens");
    let rate = |thing: &str| match pass.end {
        PassEnd::Took { ns } => rate(1, ns).map(|rate| format!("{rate} {thing}")),
        PassEnd::Running | PassEnd::BrokenOff => None,
    };
    if pass.kind == PassKind::Prompt {
        return vec![
            format!("reading the prompt, {tokens}"),
            format!("{tokens} of a prompt"),
        ];
    }
    if pass.tokens == 1 && pass.helpers == 0 {
        return vec![rate("tokens/s").unwrap_or(tokens)];
    }
    let speed = rate("passes/s, ").unwrap_or_default();
    if pass.helpers == 0 || pass.tokens < 2 {
        return vec![format!("{speed}{tokens} each"), format!("{speed}{tokens}")];
    }
    let helpers = several(pass.helpers.into(), "helper pass", "helper passes");
    vec![
        format!("{speed}{tokens} each, some only proposed in {helpers}"),
        format!("{speed}{tokens} each, some only proposed"),
        format!("{tokens}, some only proposed"),
    ]
}

/// `100 MiB, 90 MiB of it used`, `210 MiB in passes 121 and 122, all of it used`, `0, and 12 MiB not
/// of the model`: in full and in short, and without the part that was used, for a line in which
/// nothing else fits.
fn from_disk(pass: &Pass, read: Option<ReadByPass>) -> [String; 3] {
    let Some(read) = read else {
        let text = match pass.end {
            PassEnd::Running => "not known yet",
            PassEnd::Took { .. } | PassEnd::BrokenOff => "not known",
        };
        return [text; 3].map(str::to_owned);
    };
    let (disk, of_model) = (read.of_tensors, read.of_model_bytes());
    let so_far = if disk.so_far { " so far" } else { "" };
    let text = format!("{}{so_far}{}", bytes(of_model), shared(pass));
    let of_it = |least: &str, used| format!(", {least}{} of it used", bytes(used));
    let used = match disk.used {
        // Some pages came more than once, and nobody knows whether they are among the used ones.
        Amount::Exactly(used @ 1..) if read.of_none.again_bytes > 0 && used < disk.read_bytes => {
            Amount::AtLeast(used)
        }
        used => used,
    };
    let [full, short] = match used {
        _ if of_model == 0 || disk.so_far => ["", ""].map(str::to_owned),
        Amount::Exactly(0) => [", none of it used", ", none used"].map(str::to_owned),
        Amount::Exactly(used) if used >= disk.read_bytes => {
            [", all of it used", ", all used"].map(str::to_owned)
        }
        Amount::Exactly(used) => [of_it("", used), format!(", {} used", bytes(used))],
        Amount::AtLeast(0) => [
            ", how much of it was used is not known",
            ", used: not known",
        ]
        .map(str::to_owned),
        Amount::AtLeast(used) => AT_LEAST.map(|least| of_it(least, used)),
    };
    // Every program reads a little of its own files now and then, and that explains nothing.
    let other = read.of_none.other_bytes;
    let [and_other, other] = if other > 0 && other >= of_model / 10 {
        let other = format!("{} not of the model", bytes(other));
        [format!(", and {other}"), format!(", {other}")]
    } else {
        [String::new(), String::new()]
    };
    [
        format!("{text}{full}{and_other}"),
        format!("{text}{short}{other}"),
        format!("{text}{other}"),
    ]
}

/// Names all passes that share these numbers.
fn shared(pass: &Pass) -> String {
    let mut passes: Vec<u64> = pass.disk_shared_with.iter().map(|pass| pass.0).collect();
    passes.push(pass.no.0);
    passes.sort_unstable();
    passes.dedup();
    let in_a_row = passes.windows(2).all(|two| two[1] - two[0] == 1);
    match passes.as_slice() {
        [_] => String::new(),
        [first, _, .., last] if in_a_row => format!(" in passes {first} to {last}"),
        [first, _, _, .., last] => {
            format!(" in {} of the passes {first} to {last}", passes.len())
        }
        _ => {
            let numbers: Vec<String> = passes.iter().map(u64::to_string).collect();
            format!(" in passes {}", list(&numbers))
        }
    }
}

fn need(used: &WorkingSet, whole: u64) -> Vec<Line<'static>> {
    let [full, short] = at_least(used.used);
    match used.need_bytes {
        None => vec![named("need:", "not known"), Line::default()],
        Some(need) => vec![
            named("need", &format!("{full}{}", words::part(need, whole))),
            named("need", &format!("{short}{}", words::like(need, whole))),
        ],
    }
}

/// One character for each amount, in proportion to the largest. What is not known is a `?`.
fn bars(amounts: &[Option<u64>]) -> String {
    let largest = amounts.iter().flatten().max().copied().unwrap_or(0);
    let bar = |amount: &Option<u64>| match amount {
        None => '?',
        Some(amount) => {
            let step = (u128::from(*amount) * 8).div_ceil(u128::from(largest.max(1)));
            let step = usize::try_from(step).unwrap_or(usize::MAX);
            BARS.get(step).copied().unwrap_or('█')
        }
    };
    amounts.iter().map(bar).collect()
}

#[cfg(test)]
mod tests {
    use tt_session::{CallNo, FromDisk, ModelNo, OfNoPiece, PassNo, Time};

    use super::*;

    #[test]
    fn bars_are_in_proportion_and_the_smallest_amount_is_not_nothing() {
        let read = [Some(0), Some(1), Some(400), Some(800), None];
        assert_eq!(bars(&read), " ▁▄█?");
        assert_eq!(bars(&[Some(0), Some(0)]), "  ");
        assert_eq!(bars(&[Some(u64::MAX)]), "█");
    }

    /// "None of it used" says that the kernel reads in vain. Nobody may say that of a pass whose
    /// experts were not seen.
    #[test]
    fn only_what_is_known_of_a_pass_is_said_of_the_bytes_that_it_read() {
        let pass = |end| Pass {
            no: PassNo(3),
            call: CallNo(3),
            model: ModelNo(1),
            kind: PassKind::Generating,
            began: Time(0),
            end,
            tokens: 1,
            outputs: 1,
            helpers: 0,
            disk_shared_with: Vec::new(),
            text: None,
        };
        let ended = pass(PassEnd::Took { ns: 1 });
        const MIB: u64 = 1 << 20;
        let of_tensors = |read, used| ReadByPass {
            of_tensors: FromDisk {
                read_bytes: read * MIB,
                used,
                ..FromDisk::default()
            },
            ..ReadByPass::default()
        };
        let said = |pass: &Pass, read, used| from_disk(pass, Some(of_tensors(read, used)));
        let nothing = Amount::Exactly(0);
        assert_eq!(said(&ended, 0, nothing), ["0"; 3]);
        let none = ["9 MiB, none of it used", "9 MiB, none used", "9 MiB"];
        assert_eq!(said(&ended, 9, nothing), none);
        let all = Amount::Exactly(9 * MIB);
        let all_used = ["9 MiB, all of it used", "9 MiB, all used", "9 MiB"];
        assert_eq!(said(&ended, 9, all), all_used);
        let some = Amount::Exactly(8 * MIB);
        let some_used = ["9 MiB, 8 MiB of it used", "9 MiB, 8 MiB used", "9 MiB"];
        assert_eq!(said(&ended, 9, some), some_used);
        assert_eq!(
            said(&ended, 9, Amount::AtLeast(8 * MIB)),
            [
                "9 MiB, at least 8 MiB of it used",
                "9 MiB, ≥ 8 MiB of it used",
                "9 MiB"
            ]
        );
        assert_eq!(
            said(&ended, 9, Amount::AtLeast(0)),
            [
                "9 MiB, how much of it was used is not known",
                "9 MiB, used: not known",
                "9 MiB"
            ]
        );
        let mut so_far = of_tensors(9, nothing);
        so_far.of_tensors.so_far = true;
        // It has ended, and what it read last is not told yet.
        assert_eq!(from_disk(&ended, Some(so_far)), ["9 MiB so far"; 3]);
        let running = pass(PassEnd::Running);
        assert_eq!(from_disk(&running, Some(so_far)), ["9 MiB so far"; 3]);
        assert_eq!(from_disk(&running, None), ["not known yet"; 3]);
        assert_eq!(from_disk(&ended, None), ["not known"; 3]);

        // What came twice took the time of two, and was used if it was used once.
        let with = |again, other, read: ReadByPass| ReadByPass {
            of_none: OfNoPiece {
                again_bytes: again * MIB,
                other_bytes: other * MIB,
                so_far: false,
            },
            ..read
        };
        let said = |read| from_disk(&ended, Some(read));
        let twice = |used| said(with(3, 0, of_tensors(9, used)))[0].clone();
        assert_eq!(twice(all), "12 MiB, all of it used");
        assert_eq!(twice(nothing), "12 MiB, none of it used");
        // Which pages those were nobody knows.
        assert_eq!(twice(some), "12 MiB, at least 8 MiB of it used");
        let from_swap = said(with(0, 7, of_tensors(0, nothing)));
        assert_eq!(from_swap[0], "0, and 7 MiB not of the model");
        assert_eq!(
            said(with(0, 7, of_tensors(9, some))),
            [
                "9 MiB, 8 MiB of it used, and 7 MiB not of the model",
                "9 MiB, 8 MiB used, 7 MiB not of the model",
                "9 MiB, 7 MiB not of the model",
            ]
        );
        let hardly_any = said(with(0, 7, of_tensors(900, nothing)));
        assert_eq!(hardly_any[0], "900 MiB, none of it used");

        let names = |with: &[u64]| {
            let pass = Pass {
                disk_shared_with: with.iter().copied().map(PassNo).collect(),
                ..ended.clone()
            };
            shared(&pass)
        };
        assert_eq!(names(&[]), "");
        assert_eq!(names(&[4]), " in passes 3 and 4");
        assert_eq!(names(&[2, 5]), " in passes 2, 3 and 5");
        assert_eq!(names(&[2, 4, 5]), " in passes 2 to 5");
        assert_eq!(names(&[2, 5, 9]), " in 4 of the passes 2 to 9");
    }
}
