//! The lines above the map of a running model: the shown pass, its disk reads, and what the last
//! passes used in total.

use ratatui::style::Style;
use ratatui::text::{Line, Span};
use tt_model::{ReadPattern, Tensor};
use tt_session::{
    Accessed, Amount, BytesRead, Machine, Pass, PassEnd, PassKind, Residency, Stats, Usage,
    WorkingSet,
};

use crate::ColorSupport;
use crate::canvas::{BOLD, Canvas, DIM, PLAIN, Segment, display_width, to_column, truncate};
use crate::format::{self, bytes, duration, enumerate, escape, percent, plural, rate};
use crate::frame_data::{DiskReads, FrameData, RangeUsage, ShownModel, all_tensors};
use crate::map_text::accessed_amount;
use crate::palette::{Brightness, DataLocation, symbol_color, text_style};
use crate::sources::memory_text;
use crate::state;

/// Column of the first value in each line, after the label.
const VALUE_COLUMN: u16 = 13;
/// Empty columns between the text about the shown pass and the bars for the last passes.
const BARS_GAP: u16 = 3;
/// If there's room for fewer bars than this, the text next to them is shortened.
const MIN_BARS: u16 = 16;
/// From zero to the largest amount shown.
const BARS: [char; 9] = [' ', '▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

/// Draws the title line of every page: the traced process, the model and the state of the engine.
pub(crate) fn draw_title(canvas: &mut Canvas, frame: &FrameData, width: u16) {
    let target = frame.start.and_then(|start| start.target.as_ref());
    let program = target.map(|target| format!("{} {}", escape(&target.program), target.pid));
    let program = program
        .map(|program| truncate(&program, 40))
        .unwrap_or_default();
    let model = frame.model.as_ref().map(|shown| shown.model);
    let name = model.map(state::model_name).unwrap_or_default();
    let size = model.map(|model| bytes(model.size_bytes()));
    let parts = [
        Segment::next([Line::styled("tensortop", DIM), Line::default()]),
        Segment::next([Line::from(program), Line::default()]),
        Segment::next([60, 36, 24].map(|width| Line::styled(truncate(&name, width), BOLD))),
        Segment::next([Line::from(size.unwrap_or_default())]),
        Segment::at_end([Line::styled(state::label(frame), BOLD)]),
    ];
    canvas.segments(0, width, &parts, &[2, 0, 1, 2]);
}

/// The lines below the title.
pub(crate) struct Header<'a> {
    pub shown: &'a ShownModel<'a>,
    /// If the engine reads the whole model from GPU memory, a line about the memory of this machine
    /// replaces the lines about the disk and the last passes.
    pub machine: Option<&'a Machine>,
    /// The passes of this model aren't traced.
    pub passes_unavailable: bool,
    /// Facts about all tensors, taken together.
    pub total: &'a Stats,
    pub colors: ColorSupport,
    pub width: u16,
}

impl Header<'_> {
    /// Number of lines. It only depends on the engine and on where the tensors are, so the map
    /// doesn't move from pass to pass.
    pub(crate) fn rows(&self) -> u16 {
        if self.is_on_gpu() || self.passes_unavailable {
            2
        } else {
            3
        }
    }

    /// Whether the GPU holds everything except the embedding table, which llama.cpp always keeps in
    /// CPU memory. Hardly anything is read from disk in this case, so the memory of the machine is
    /// more interesting.
    // ENGINE(llama.cpp b13710): src/llama-model.cpp llama_model_base::load_tensors
    fn is_on_gpu(&self) -> bool {
        let read = |tensor: &Tensor| match tensor.read_pattern {
            ReadPattern::ByRow { .. } => 0,
            _ if tensor.skipped => 0,
            _ => tensor.range.len_bytes(),
        };
        let all: u64 = self.shown.model.tensors().map(|(_, t)| read(t)).sum();
        let gpu = self.total.locations.gpu.bytes();
        gpu > 0 && gpu >= all && self.machine.is_some()
    }

    pub(crate) fn draw(&self, canvas: &mut Canvas, row: u16) {
        match self.machine {
            Some(machine) if self.is_on_gpu() => {
                self.draw_memory(canvas, row, machine);
                self.draw_pass(canvas, row + 1);
            }
            _ => {
                self.draw_pass(canvas, row);
                self.draw_disk(canvas, row + 1);
                if !self.passes_unavailable {
                    self.draw_last_passes(canvas, row + 2);
                }
            }
        }
    }

    /// `memory      128 GiB installed, 64 GiB of it only for the GPU`
    fn draw_memory(&self, canvas: &mut Canvas, row: u16, machine: &Machine) {
        canvas.text(1, row, "memory", DIM);
        canvas.text(VALUE_COLUMN, row, &memory_text(machine), PLAIN);
    }

    /// `pass 122    0.40 s   2.5 tokens/s   used 0.69 GiB 18 %    in RAM 2.10 GiB 54 %`
    fn draw_pass(&self, canvas: &mut Canvas, row: u16) {
        let in_ram = Segment::at_end(self.in_ram());
        if let Some(accessed) = &self.shown.accessed {
            let accessed = accessed(&all_tensors(self.shown.model));
            let text = accessed_text(&accessed, self.total.size_bytes);
            let name = Segment::at(1, [Line::styled("accessed", DIM)]);
            let text = Segment::at(VALUE_COLUMN, text.map(Line::from));
            return canvas.segments(row, self.width, &[name, text, in_ram], &[2, 1, 1]);
        }
        let Some(pass) = self.shown.pass else {
            let (name, no_value) = match self.passes_unavailable {
                true => ("passes", "not traced"),
                false => ("pass", "none yet"),
            };
            let no_value = Segment::at(VALUE_COLUMN, [Line::from(no_value)]);
            let name = Segment::at(1, [Line::styled(name, DIM)]);
            return canvas.segments(row, self.width, &[name, no_value, in_ram], &[2]);
        };
        let parts = [
            Segment::at(1, [labeled("pass", &pass.number.0.to_string())]),
            Segment::at(VALUE_COLUMN, [Line::from(pass_time(pass)), Line::default()]),
            Segment::at(22, workload(pass).into_iter().map(Line::from)),
            Segment::at(37, self.usage_text(&self.total.used)),
            in_ram,
        ];
        let [time, duration, used, in_ram] = [1, 2, 3, 4];
        let shorten = [
            duration, in_ram, duration, duration, used, used, in_ram, time,
        ];
        canvas.segments(row, self.width, &parts, &shorten);
    }

    /// `from disk   100 MiB, 90 MiB of it used   ▁▂▂▃▃▇▄▆▂▃▂▄▂▂▄▇█▄▅▂▂▂▆▇▅▃▆▃▄▂▂▅▆█▄▄▃`
    ///
    /// There is one bar per pass. Without a pass, there is one bar per second, and the text contains
    /// the rate.
    fn draw_disk(&self, canvas: &mut Canvas, row: u16) {
        let end = self.width.saturating_sub(1);
        // One amount per bar, latest first.
        let (variants, read): (_, Vec<Option<u64>>) = match self.shown.pass {
            Some(pass) => {
                let read = |pass: &Pass| Some((self.shown.disk)(pass.number)?.model_bytes());
                let passes = self.shown.up_to_shown().rev().take(usize::from(end));
                let text = disk_text(pass, (self.shown.disk)(pass.number));
                (text, passes.map(read).collect())
            }
            None => {
                let reads = &self.shown.reads_by_second;
                let bars = reads.iter().map(|read| Some(read.model));
                (disk_rate_text(reads), bars.collect())
            }
        };
        let left = |text: &str, gap: u16| end.checked_sub(VALUE_COLUMN + display_width(text) + gap);
        let room = |text: &str| left(text, BARS_GAP).unwrap_or(0);
        // There may be fewer bars than that.
        let least = to_column(read.len()).min(MIN_BARS);
        let [full, short, shortest] = &variants;
        let text = if room(full) >= least {
            full
        } else if left(short, 0).is_some() {
            // Shorten the text rather than drop bars.
            short
        } else {
            shortest
        };
        let read = &read[..read.len().min(usize::from(room(text)))];
        let text = truncate(text, end.saturating_sub(VALUE_COLUMN));
        let mut parts = vec![
            Segment::at(
                1,
                [Line::styled(
                    "from disk",
                    self.location_style(DataLocation::Disk),
                )],
            ),
            Segment::at(VALUE_COLUMN, [Line::from(text)]),
        ];
        let unused_cache = self.total.unused_cache;
        if read.iter().all(Option::is_none) {
            // All disk reads are unknown, or there's no room for a single bar.
        } else if unused_cache.bytes() > 0 && read.iter().all(|read| *read == Some(0)) {
            parts.push(Segment::at_end(self.unused_cache(unused_cache)));
        } else {
            let bars: String = bars(read).chars().rev().collect();
            let style = Style::new().fg(symbol_color(
                DataLocation::Disk,
                Brightness::Bright,
                self.colors,
            ));
            parts.push(Segment::at_end([Line::styled(bars, style)]));
        }
        canvas.segments(row, self.width, &parts, &[2, 2]);
    }

    /// The part of the file that is in the page cache although the engine reads a copy instead.
    /// Returns a long form, a short one and an empty one.
    fn unused_cache(&self, unused_cache: Amount) -> [Line<'static>; 3] {
        let named = |name, location| Span::styled(name, text_style(location, self.colors, PLAIN));
        let [mut full, mut short] = lower_bound_prefix(unused_cache).map(|least| {
            let mut line = Line::from(format!("{least}{} of ", bytes(unused_cache.bytes())));
            line.push_span(named("the file", DataLocation::File));
            line
        });
        full.push_span(" is cached, but only ");
        full.push_span(named("the copy", DataLocation::Copy));
        full.push_span(" is used");
        short.push_span(" cached but unused");
        [full, short, Line::default()]
    }

    /// `last 64 passes   used 3.16 GiB 81 %  need 3.19 GiB 81 %      KV cache 128 MiB`
    fn draw_last_passes(&self, canvas: &mut Canvas, row: u16) {
        let cache = self.shown.cache_bytes.map(bytes);
        let mut parts = Vec::new();
        if let Some((name, total)) = self.last_range() {
            parts = vec![
                Segment::at(1, [Line::styled(name, DIM)]),
                Segment::at(18, self.usage_text(&Usage::Yes(total.used.used))),
                Segment::at(38, needed_ram(&total.used, self.total.size_bytes)),
            ];
        } else if self.shown.pass.is_some() {
            return;
        }
        if let Some(cache) = cache {
            parts.push(Segment::at_end([
                labeled("KV cache", &cache),
                labeled("KV", &cache),
                Line::default(),
            ]));
        }
        let [used, need, cache] = [1, 2, 3];
        canvas.segments(row, self.width, &parts, &[cache, need, cache, used]);
    }

    /// Returns the label of the last line and the passes that it adds up.
    fn last_range(&self) -> Option<(String, RangeUsage)> {
        // These can be passes of several prompts, if all but the last one were aborted.
        let prompt = self.shown.prompt.map(|total| (total, "prompt "));
        let (total, kind) = prompt.unwrap_or((self.shown.window, ""));
        match total.passes {
            0 => None,
            1 => Some((format!("last {kind}pass"), total)),
            passes => Some((format!("last {passes} {kind}passes"), total)),
        }
    }

    /// How much of the data that the engine reads is in RAM or in GPU memory.
    fn in_ram(&self) -> Vec<Line<'static>> {
        let locations = &self.total.locations;
        let sum = |at: fn(&Residency) -> u64| -> u64 {
            locations
                .all()
                .iter()
                .map(|(_, residency)| at(residency))
                .sum()
        };
        let total = sum(Residency::bytes);
        let gpu = locations.gpu.bytes();
        let ram = sum(|at| at.in_ram_bytes).saturating_sub(locations.gpu.in_ram_bytes);
        let unknown = sum(|at| at.unknown_bytes);
        if unknown == total {
            return vec![labeled("in RAM:", "unknown")];
        }
        let copies = locations.repacked.in_ram_bytes + locations.copied.in_ram_bytes;
        let largest = if copies > locations.file.in_ram_bytes {
            DataLocation::Copy
        } else {
            DataLocation::File
        };
        let [full, short] = if unknown > 0 { AT_LEAST } else { ["", ""] };
        let in_ram = |least, amount: String| {
            self.location_amount("in RAM", largest, format!("{least}{amount}"))
        };
        let gpu_memory = |name, amount| self.location_amount(name, DataLocation::Gpu, amount);
        let both = |mut ram: Line<'static>, gpu: Line<'static>| {
            ram.push_span("  ");
            ram.extend(gpu);
            ram
        };
        let percent = |bytes| percent(bytes, total);
        let part = |bytes| format::bytes_and_percent(bytes, total);
        match (ram, gpu) {
            (_, 0) => vec![in_ram(full, part(ram)), in_ram(short, percent(ram))],
            (0, _) => vec![
                gpu_memory("on the GPU", part(gpu)),
                gpu_memory("GPU", percent(gpu)),
            ],
            _ => vec![
                both(in_ram(full, part(ram)), gpu_memory("on the GPU", part(gpu))),
                both(in_ram(short, percent(ram)), gpu_memory("GPU", percent(gpu))),
                // If only one of them fits, show the larger one.
                if ram >= gpu {
                    in_ram(short, percent(ram))
                } else {
                    gpu_memory("GPU", percent(gpu))
                },
            ],
        }
    }

    /// Style of a label that names a location.
    fn location_style(&self, location: DataLocation) -> Style {
        text_style(location, self.colors, DIM)
    }

    /// A location in its color, followed by an amount.
    fn location_amount(
        &self,
        name: &'static str,
        location: DataLocation,
        value: String,
    ) -> Line<'static> {
        Line::from(vec![
            Span::styled(name, self.location_style(location)),
            Span::raw(format!(" {value}")),
        ])
    }

    fn usage_text(&self, used: &Usage) -> Vec<Line<'static>> {
        let total = self.total.size_bytes;
        let ([full, short], bytes) = match used {
            Usage::No => return vec![labeled("used", "0")],
            Usage::Unknown(_) => return vec![labeled("used:", "unknown")],
            Usage::Yes(amount) => (lower_bound_prefix(*amount), amount.bytes()),
        };
        let variants = [
            format!("{full}{}", format::bytes_and_percent(bytes, total)),
            format!("{short}{}", format::bytes_in_unit_of(bytes, total)),
            format!("{short}{}", percent(bytes, total)),
        ];
        variants.map(|form| labeled("used", &form)).into()
    }
}

/// Prefix of a lower bound, long and short.
const AT_LEAST: [&str; 2] = ["at least ", "≥ "];

/// Returns the prefix for this amount. It's empty if the amount is exact.
fn lower_bound_prefix(amount: Amount) -> [&'static str; 2] {
    match amount {
        Amount::Exactly(_) => ["", ""],
        Amount::AtLeast(_) => AT_LEAST,
    }
}

/// A label and its value. The label is dimmed to make the value stand out.
fn labeled(name: &str, value: &str) -> Line<'static> {
    Line::from(vec![
        Span::styled(format!("{name} "), DIM),
        Span::styled(value.to_owned(), PLAIN),
    ])
}

/// `1.73 GiB 44 % in the last 0.25 s`, and two shorter forms.
fn accessed_text(accessed: &Accessed, total_bytes: u64) -> [String; 3] {
    let time = duration(accessed.end.0.saturating_sub(accessed.start.0));
    // Embedding tables are never checked, and there can't be an access to what isn't mapped.
    let of_file = Accessed {
        table_bytes: 0,
        not_mapped_bytes: 0,
        ..*accessed
    };
    let Some(amount) = accessed_amount(&of_file, total_bytes) else {
        return ["unknown"; 3].map(str::to_owned);
    };
    let [full, short] = lower_bound_prefix(amount);
    let text = format::bytes_and_percent(amount.bytes(), total_bytes);
    [
        format!("{full}{text} in the last {time}"),
        format!("{short}{text}"),
        format!("{short}{}", percent(amount.bytes(), total_bytes)),
    ]
}

fn pass_time(pass: &Pass) -> String {
    match pass.end {
        PassEnd::Completed { ns: Some(ns) } => duration(ns),
        PassEnd::Completed { ns: None } => "time unknown".to_owned(),
        PassEnd::Running => "running".to_owned(),
        PassEnd::Missing => "end missing".to_owned(),
    }
}

/// What the pass worked on, longest form first. Tokens per second are only shown if every token is
/// part of the answer. With a draft model, some of the tokens are only proposals and may be
/// rejected.
fn workload(pass: &Pass) -> Vec<String> {
    let tokens = plural(pass.tokens.into(), "token", "tokens");
    let rate_text = |unit: &str| match pass.end {
        PassEnd::Completed { ns } => rate(1, ns?).map(|rate| format!("{rate} {unit}")),
        PassEnd::Running | PassEnd::Missing => None,
    };
    match pass.kind {
        PassKind::Generating => {}
        PassKind::Prompt => {
            return vec![plural(pass.tokens.into(), "prompt token", "prompt tokens")];
        }
        PassKind::Image => return vec!["image".to_owned()],
        PassKind::Audio => return vec!["audio".to_owned()],
        PassKind::AudioOutput => return vec!["audio output".to_owned()],
    }
    if pass.tokens == 1 && pass.draft_passes == 0 {
        return vec![rate_text("tokens/s").unwrap_or(tokens)];
    }
    let speed = rate_text("passes/s, ").unwrap_or_default();
    if pass.draft_passes == 0 || pass.tokens < 2 {
        return vec![format!("{speed}{tokens} each"), format!("{speed}{tokens}")];
    }
    let draft_text = plural(pass.draft_passes.into(), "draft pass", "draft passes");
    vec![
        format!("{speed}{tokens} each, incl. drafts from {draft_text}"),
        format!("{speed}{tokens} each, incl. drafts"),
        format!("{tokens}, incl. drafts"),
    ]
}

/// What the pass read from disk, such as `100 MiB, 90 MiB of it used`,
/// `210 MiB in passes 121 and 122, all of it used` or `0, and 12 MiB of other data`. Returns a
/// long form, a short one, and one without the used part for lines that have no room for more.
fn disk_text(pass: &Pass, read: Option<DiskReads>) -> [String; 3] {
    let Some(read) = read else {
        let text = match pass.end {
            PassEnd::Running => "not available yet",
            PassEnd::Completed { .. } | PassEnd::Missing => "unknown",
        };
        return [text; 3].map(str::to_owned);
    };
    let (disk, model_bytes) = (read.model, read.model_bytes());
    let suffix = if disk.is_partial { " so far" } else { "" };
    let text = format!("{}{suffix}{}", bytes(model_bytes), shared_passes(pass));
    let used_text = |least: &str, used| format!(", {least}{} of it used", bytes(used));
    let used = match disk.used {
        // Some pages were read more than once, and it's unknown whether those are the used ones.
        Amount::Exactly(used @ 1..) if read.other.reread_bytes > 0 && used < disk.read_bytes => {
            Amount::AtLeast(used)
        }
        used => used,
    };
    let [full, short] = match used {
        _ if model_bytes == 0 || disk.is_partial => ["", ""].map(str::to_owned),
        Amount::Exactly(0) => [", none of it used", ", none used"].map(str::to_owned),
        Amount::Exactly(used) if used >= disk.read_bytes => {
            [", all of it used", ", all used"].map(str::to_owned)
        }
        Amount::Exactly(used) => [used_text("", used), format!(", {} used", bytes(used))],
        Amount::AtLeast(0) => {
            [", unknown how much of it was used", ", used: unknown"].map(str::to_owned)
        }
        Amount::AtLeast(used) => AT_LEAST.map(|least| used_text(least, used)),
    };
    let other = read.other.other_bytes;
    let [with_other, other] = if is_notable(other, model_bytes) {
        let other = bytes(other);
        [
            format!(", and {other} of other data"),
            format!(", {other} other data"),
        ]
    } else {
        [String::new(), String::new()]
    };
    [
        format!("{text}{full}{with_other}"),
        format!("{text}{short}{other}"),
        format!("{text}{other}"),
    ]
}

/// Whether to mention how much the engine read from other files or from swap. Every process reads
/// a bit of its own files now and then.
fn is_notable(other_bytes: u64, model_bytes: u64) -> bool {
    other_bytes > 0 && other_bytes >= model_bytes / 10
}

/// What was read from disk without a pass, such as `35 MiB/s, 1.2 GiB in the last 60 s`. `reads`
/// has one entry per second, latest first. Returns the same forms as [`disk_text`].
fn disk_rate_text(reads: &[BytesRead]) -> [String; 3] {
    let sum = |bytes: fn(&BytesRead) -> u64| -> u64 {
        reads.iter().map(bytes).fold(0, u64::saturating_add)
    };
    let (model, other) = (sum(|read| read.model), sum(|read| read.other));
    let with_other = match is_notable(other, model) {
        true => format!(", and {} of other data", bytes(other)),
        false => String::new(),
    };
    let per_second = |read_bytes| match read_bytes {
        0 => "0 B/s".to_owned(),
        _ => format!("{}/s", bytes(read_bytes)),
    };
    match reads {
        [] => ["unknown"; 3].map(str::to_owned),
        // The first second isn't over yet, so there is no rate.
        [_] => {
            let text = format!("{} so far", bytes(model));
            let full = format!("{text}{with_other}");
            [full.clone(), full, text]
        }
        [latest, ..] => {
            let rate = per_second(latest.model);
            let total = format!("{} in the last {} s{with_other}", bytes(model), reads.len());
            let full = match model {
                0 => total,
                _ => format!("{rate}, {total}"),
            };
            let short = match is_notable(latest.other, latest.model) {
                true => format!("{rate}, {} of other data", per_second(latest.other)),
                false => rate.clone(),
            };
            [full, short, rate]
        }
    }
}

/// Names all passes that share these disk reads. Empty if there is only one.
fn shared_passes(pass: &Pass) -> String {
    let mut passes: Vec<u64> = pass.disk_shared_with.iter().map(|pass| pass.0).collect();
    passes.push(pass.number.0);
    passes.sort_unstable();
    passes.dedup();
    let are_consecutive = passes.windows(2).all(|two| two[1] - two[0] == 1);
    match passes.as_slice() {
        [_] => String::new(),
        [first, _, .., last] if are_consecutive => format!(" in passes {first} to {last}"),
        [first, _, _, .., last] => {
            format!(" in {} of the passes {first} to {last}", passes.len())
        }
        _ => {
            let numbers: Vec<String> = passes.iter().map(u64::to_string).collect();
            format!(" in passes {}", enumerate(&numbers))
        }
    }
}

fn needed_ram(used: &WorkingSet, total: u64) -> Vec<Line<'static>> {
    let [full, short] = lower_bound_prefix(used.used_without_gpu);
    match used.need_bytes {
        None => vec![labeled("need:", "unknown"), Line::default()],
        Some(need) => vec![
            labeled(
                "need",
                &format!("{full}{}", format::bytes_and_percent(need, total)),
            ),
            labeled(
                "need",
                &format!("{short}{}", format::bytes_in_unit_of(need, total)),
            ),
        ],
    }
}

/// Draws one character per amount, scaled to the largest one. An unknown amount is drawn as `?`.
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
    use tt_session::{CallId, DiskActivity, ModelId, PassNumber, Time, UnattributedReads};

    use super::*;

    #[test]
    fn bars_are_proportional_and_nonzero_amounts_are_visible() {
        let read = [Some(0), Some(1), Some(400), Some(800), None];
        assert_eq!(bars(&read), " ▁▄█?");
        assert_eq!(bars(&[Some(0), Some(0)]), "  ");
        assert_eq!(bars(&[Some(u64::MAX)]), "█");
    }

    /// In nearly every model, a few small tensors share their pages. That must not turn every amount
    /// into a lower bound.
    #[test]
    fn accessed_amount_is_a_lower_bound_if_the_unknown_part_matters() {
        const MIB: u64 = 1 << 20;
        let text = |accessed_bytes: u64, unknown_bytes: u64| {
            let accessed = Accessed {
                start: Time(1_000_000_000),
                end: Time(1_250_900_000),
                accessed_bytes,
                shared_bytes: unknown_bytes / 2,
                changed_bytes: unknown_bytes.div_ceil(2),
                // Neither of these is mentioned.
                table_bytes: 55 * MIB,
                not_mapped_bytes: 70 * MIB,
                ..Accessed::default()
            };
            accessed_text(&accessed, 1000 * MIB)
        };
        assert_eq!(
            text(440 * MIB, 90 << 10),
            ["440 MiB 44 % in the last 0.25 s", "440 MiB 44 %", "44 %"]
        );
        assert_eq!(
            text(440 * MIB, 30 * MIB),
            [
                "at least 440 MiB 44 % in the last 0.25 s",
                "≥ 440 MiB 44 %",
                "≥ 44 %"
            ]
        );
        assert_eq!(text(0, 0), ["0 in the last 0.25 s", "0", "0 %"]);
        assert_eq!(text(0, 30 * MIB), ["unknown"; 3]);
    }

    #[test]
    fn disk_rate_is_shown_with_the_total() {
        const MIB: u64 = 1 << 20;
        let reads = |reads: &[(u64, u64)]| {
            let reads = reads.iter().map(|(model, other)| BytesRead {
                model: model * MIB,
                other: other * MIB,
            });
            disk_rate_text(&reads.collect::<Vec<_>>())
        };
        assert_eq!(reads(&[]), ["unknown"; 3]);
        assert_eq!(reads(&[(9, 0)]), ["9 MiB so far"; 3]);
        assert_eq!(
            reads(&[(9, 0), (12, 0), (0, 0)]),
            ["9 MiB/s, 21 MiB in the last 3 s", "9 MiB/s", "9 MiB/s"]
        );
        assert_eq!(
            reads(&[(0, 0), (12, 1)]),
            ["0 B/s, 12 MiB in the last 2 s", "0 B/s", "0 B/s"]
        );
        assert_eq!(
            reads(&[(0, 0), (0, 0)]),
            ["0 in the last 2 s", "0 B/s", "0 B/s"]
        );
        assert_eq!(
            reads(&[(9, 5), (12, 3)]),
            [
                "9 MiB/s, 21 MiB in the last 2 s, and 8 MiB of other data",
                "9 MiB/s, 5 MiB/s of other data",
                "9 MiB/s"
            ]
        );
        assert_eq!(
            reads(&[(0, 5)]),
            [
                "0 so far, and 5 MiB of other data",
                "0 so far, and 5 MiB of other data",
                "0 so far"
            ]
        );
    }

    /// "None of it used" means that the reads were useless. It must not be shown for a pass whose
    /// experts are unknown.
    #[test]
    fn disk_text_only_claims_what_is_known() {
        let pass = |end| Pass {
            number: PassNumber(3),
            call: CallId(3),
            model: ModelId(1),
            kind: PassKind::Generating,
            began: Time(0),
            end,
            tokens: 1,
            outputs: 1,
            draft_passes: 0,
            disk_shared_with: Vec::new(),
            text: None,
        };
        let ended = pass(PassEnd::Completed { ns: Some(1) });
        const MIB: u64 = 1 << 20;
        let disk_reads = |read, used| DiskReads {
            model: DiskActivity {
                read_bytes: read * MIB,
                used,
                ..DiskActivity::default()
            },
            ..DiskReads::default()
        };
        let disk_texts = |pass: &Pass, read, used| disk_text(pass, Some(disk_reads(read, used)));
        let nothing = Amount::Exactly(0);
        assert_eq!(disk_texts(&ended, 0, nothing), ["0"; 3]);
        let no_value = ["9 MiB, none of it used", "9 MiB, none used", "9 MiB"];
        assert_eq!(disk_texts(&ended, 9, nothing), no_value);
        let all = Amount::Exactly(9 * MIB);
        let all_used = ["9 MiB, all of it used", "9 MiB, all used", "9 MiB"];
        assert_eq!(disk_texts(&ended, 9, all), all_used);
        let some = Amount::Exactly(8 * MIB);
        let some_used = ["9 MiB, 8 MiB of it used", "9 MiB, 8 MiB used", "9 MiB"];
        assert_eq!(disk_texts(&ended, 9, some), some_used);
        assert_eq!(
            disk_texts(&ended, 9, Amount::AtLeast(8 * MIB)),
            [
                "9 MiB, at least 8 MiB of it used",
                "9 MiB, ≥ 8 MiB of it used",
                "9 MiB"
            ]
        );
        assert_eq!(
            disk_texts(&ended, 9, Amount::AtLeast(0)),
            [
                "9 MiB, unknown how much of it was used",
                "9 MiB, used: unknown",
                "9 MiB"
            ]
        );
        let mut partial = disk_reads(9, nothing);
        partial.model.is_partial = true;
        // The pass has ended, but its last interval hasn't been reported yet.
        assert_eq!(disk_text(&ended, Some(partial)), ["9 MiB so far"; 3]);
        let running = pass(PassEnd::Running);
        assert_eq!(disk_text(&running, Some(partial)), ["9 MiB so far"; 3]);
        assert_eq!(disk_text(&running, None), ["not available yet"; 3]);
        assert_eq!(disk_text(&ended, None), ["unknown"; 3]);

        // Pages that were read again add to the total.
        let with = |reread_pages, other, read: DiskReads| DiskReads {
            other: UnattributedReads {
                reread_bytes: reread_pages * MIB,
                other_bytes: other * MIB,
                is_partial: false,
            },
            ..read
        };
        let disk_texts = |read| disk_text(&ended, Some(read));
        let twice = |used| disk_texts(with(3, 0, disk_reads(9, used)))[0].clone();
        assert_eq!(twice(all), "12 MiB, all of it used");
        assert_eq!(twice(nothing), "12 MiB, none of it used");
        // It's unknown which pages were read again.
        assert_eq!(twice(some), "12 MiB, at least 8 MiB of it used");
        let from_swap = disk_texts(with(0, 7, disk_reads(0, nothing)));
        assert_eq!(from_swap[0], "0, and 7 MiB of other data");
        assert_eq!(
            disk_texts(with(0, 7, disk_reads(9, some))),
            [
                "9 MiB, 8 MiB of it used, and 7 MiB of other data",
                "9 MiB, 8 MiB used, 7 MiB other data",
                "9 MiB, 7 MiB other data",
            ]
        );
        let small_share = disk_texts(with(0, 7, disk_reads(900, nothing)));
        assert_eq!(small_share[0], "900 MiB, none of it used");

        let names = |with: &[u64]| {
            let pass = Pass {
                disk_shared_with: with.iter().copied().map(PassNumber).collect(),
                ..ended.clone()
            };
            shared_passes(&pass)
        };
        assert_eq!(names(&[]), "");
        assert_eq!(names(&[4]), " in passes 3 and 4");
        assert_eq!(names(&[2, 5]), " in passes 2, 3 and 5");
        assert_eq!(names(&[2, 4, 5]), " in passes 2 to 5");
        assert_eq!(names(&[2, 5, 9]), " in 4 of the passes 2 to 9");
    }
}
