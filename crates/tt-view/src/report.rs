//! The output of `tensortop report`: how much of its model an engine used, and how much it would
//! read from disk with less RAM.

use std::cmp::Reverse;
use std::panic::resume_unwind;
use std::thread;

use tt_model::{Piece, ReadPattern, Tensor, TensorKind};
use tt_session::{
    Amount, BytesByLocation, DiskActivity, ModelId, ModelView, Pass, PassEnd, PassKind, PassRange,
    PredictedReads, Reason, Residency, RunUsage, Session, Source, Start, Stats, WindowSize,
};

use crate::canvas::wrap;
use crate::format::{
    bytes, bytes_in_unit_of, count, duration, enumerate, number_in_unit_of, percent, plural, rate,
    unit_name_of,
};
use crate::frame_data::all_tensors;
use crate::layout::slices_name;
use crate::map_text::in_ram;
use crate::sources::{engine_facts, locations, recorded_text};
use crate::state::{model_name, read_ahead_text, reason_text, unavailable_reason};

const WIDTH: u16 = 80;
/// Column where the text after a label starts.
const TEXT_COLUMN: u16 = 13;

/// The folio sizes for which the needed RAM is calculated. ext4 and xfs use folios of up to 2 MiB,
/// depending on the disk's read-ahead. With the default read-ahead, a model that llama.cpp maps is
/// cached in folios of up to 256 KiB. With single pages, the needed RAM would hardly differ from
/// the used size, because experts and tensors are much larger than a page.
const FOLIO_SIZES: [u64; 2] = [256 << 10, 2 << 20];

/// Groups of tensors in the table of disk reads, in the order in which a pass uses them.
const GROUPS: [&str; 8] = [
    "embedding table",
    "attention",
    "feed-forward",
    "adapters",
    "shared experts",
    "experts",
    "output",
    "other",
];

/// Predictions that are based on fewer passes are not shown. They would mostly depend on which
/// tokens these passes happen to contain.
const MIN_PASSES: u32 = 16;

/// Describes each model that has computed a pass. Empty if there is none.
pub fn reports(session: &Session) -> Vec<String> {
    let models = session.known_models().into_iter();
    models
        .filter_map(|model| report(session, session.start()?, model))
        .collect()
}

fn report(session: &Session, start: &Start, id: ModelId) -> Option<String> {
    let last = session.passes(id).next_back()?;
    let model = session.at_pass(id, last.number)?;
    let kind = match model.window(PassKind::Generating, 1).passes() {
        0 => PassKind::Prompt,
        _ => PassKind::Generating,
    };
    let all = all_tensors(model.model());
    let usage = model.window(kind, u32::MAX).run_usage();
    let report = Report {
        session,
        id,
        start,
        model,
        kind,
        stats: model.stats(&all),
        size_without_gpu: usage.size_bytes(None),
        all,
    };
    if report.is_encoder() {
        // The rest is about the RAM that the experts and the page cache need. An encoder is dense, and
        // the engine has copied it.
        return Some(format!("{}\n", report.context().trim_end()));
    }
    let lengths = window_lengths(usage.passes());
    let [small, large] = FOLIO_SIZES.map(Some);
    let sizes = in_parallel([None, small, large], |folio| {
        usage.working_sets(&lengths, folio)
    });
    let one_pass = sizes[0].first();
    let text = [
        report.context(),
        report.reads_by_group(),
        report.working_set(&usage, &sizes),
        report.predicted_reads(&usage, one_pass),
    ];
    Some(format!("{}\n", text.concat().trim_end()))
}

/// Calculates something for several folio sizes at the same time. For a long recording of a very
/// large model, each of these calculations takes seconds.
fn in_parallel<T: Send, const N: usize>(
    folio_sizes: [Option<u64>; N],
    calculate: impl Fn(Option<u64>) -> T + Sync,
) -> [T; N] {
    let calculate = &calculate;
    thread::scope(|scope| {
        let threads = folio_sizes.map(|size| scope.spawn(move || calculate(size)));
        threads.map(|thread| thread.join().unwrap_or_else(|panic| resume_unwind(panic)))
    })
}

struct Report<'a> {
    session: &'a Session,
    id: ModelId,
    start: &'a Start,
    /// The model after the last pass.
    model: ModelView<'a>,
    /// The passes that the averages and working sets are about: those that generate text, or all if
    /// there are none, for example because the engine only computes embeddings.
    kind: PassKind,
    /// Totals of all tensors.
    stats: Stats,
    /// Size of the tensors that aren't only on the GPU. All numbers about RAM refer to them.
    size_without_gpu: u64,
    all: Vec<Piece>,
}

impl<'a> Report<'a> {
    fn passes(&self) -> PassRange<'a> {
        self.model.window(self.kind, u32::MAX)
    }

    /// Whether the model is an encoder for images or audio. llama.cpp never maps its file. It copies
    /// the tensors to anonymous memory or to the GPU.
    // ENGINE(llama.cpp b13710): tools/mtmd/mtmd-model.cpp load_tensors
    fn is_encoder(&self) -> bool {
        self.model.model().is_encoder()
    }

    /// Size of the tensors that are only on the GPU.
    fn gpu_bytes(&self) -> u64 {
        self.stats.size_bytes.saturating_sub(self.size_without_gpu)
    }

    /// Where the numbers come from, and what was measured.
    fn context(&self) -> String {
        let name = model_name(self.model.model());
        let mut text = paragraph(&format!("{name}   {}", bytes(self.stats.size_bytes)));
        if self.start.is_synthetic {
            text += &labeled("synthetic", "Demo data, not a measurement.");
        }
        for (name, fact) in engine_facts(self.start) {
            text += &labeled(name, &fact);
        }
        text += &labeled("recorded", &recorded_text(self.start));

        let passes: Vec<&Pass> = self.session.passes(self.id).collect();
        let first = passes.first().map_or(1, |pass| pass.number.0);
        if first > 1 {
            let left_out = plural(first - 1, "pass is", "passes are");
            let message = format!("The recording is very long. The first {left_out} not included.");
            text += &labeled("left out", &message);
        }
        let left_out = self.session.passes_left_out(self.id);
        if left_out > 0 {
            let one = "pass of another llama.cpp context is";
            let several = "passes of another llama.cpp context are";
            let message = format!(
                "{} not included. llama-bench, for example, creates a new one for each test.",
                plural(left_out, one, several)
            );
            text += &labeled("left out", &message);
        }
        for (label, kind) in [
            ("prompts", PassKind::Prompt),
            ("generated", PassKind::Generating),
            ("images", PassKind::Image),
            ("audio", PassKind::Audio),
            ("audio out", PassKind::AudioOutput),
        ] {
            let passes = passes.iter().copied();
            let passes: Vec<&Pass> = passes.filter(|pass| pass.kind == kind).collect();
            let value = match kind {
                _ if passes.is_empty() => continue,
                PassKind::Prompt => self.prompts(&passes),
                PassKind::Generating => generation_text(&passes),
                PassKind::Image | PassKind::Audio | PassKind::AudioOutput => encoder_text(&passes),
            };
            text += &labeled(label, &value);
        }
        if !self.is_encoder() {
            text += &labeled("from disk", &self.disk_reads());
        }
        if let Some(locations) = locations(&self.stats) {
            text += &labeled("location", &locations);
        }
        text += &labeled("in RAM", &self.in_ram());
        if let Some(cache_bytes) = self.model.cache_bytes() {
            let message = format!("{}, not included in the numbers below.", bytes(cache_bytes));
            text += &labeled("KV cache", &message);
        }
        let losses = self.session.losses().values();
        let lost = losses.fold(0, |sum: u64, count| sum.saturating_add(*count));
        if lost > 0 {
            text += &labeled("lost", &format!("{}.", plural(lost, "event", "events")));
        }
        text + "\n"
    }

    fn prompts(&self, prompts: &[&Pass]) -> String {
        // A long prompt is processed in several passes, and only the last one returns an output.
        let last_passes = prompts.iter().filter(|pass| pass.outputs > 0);
        let used = last_passes.filter_map(|pass| {
            let prompt = self.session.at_pass(self.id, pass.number)?.prompt();
            Some(prompt.working_set(&self.all).used_without_gpu)
        });
        let of_which = match self.gpu_bytes() {
            0 => "",
            _ => " of the part that isn't on the GPU",
        };
        // "At least 0" says nothing. The engine can read almost everything from the GPU.
        let used = used.filter(|used| used.bytes() > 0);
        let used = used.max_by_key(|used| used.bytes()).map(|used| {
            let bound = match used {
                Amount::Exactly(_) => "up to",
                Amount::AtLeast(_) => "at least",
            };
            format!(
                " A prompt used {bound} {}{of_which}.",
                part_of(used.bytes(), self.size_without_gpu)
            )
        });
        let (tokens, passes) = (tokens_text(prompts), passes_text(prompts));
        format!("{tokens} in {passes}.{}", used.unwrap_or_default())
    }

    /// What a pass read from disk on average, and what the prompts read if they aren't included.
    fn disk_reads(&self) -> String {
        let run = self.passes().with_known_reads();
        let Some((disk, read_bytes)) = self.total_reads(&run) else {
            return self.unknown(Source::Disk);
        };
        let prompts = match self.kind {
            PassKind::Generating => self.prompt_reads(),
            _ => None,
        };
        let reads = if read_bytes > 0 {
            // A few pages can be less than one byte per pass.
            let (passes, unit) = match read_bytes / u64::from(run.passes()) {
                0 => (1, "in total"),
                _ => (u64::from(run.passes()), "per pass"),
            };
            let (used, bound) = match disk.used {
                Amount::Exactly(used) => (used, ""),
                Amount::AtLeast(used) => (used, "at least "),
            };
            format!(
                "{}{} {unit}, {bound}{} of it used.",
                if disk.uncertain { "At most " } else { "" },
                bytes(read_bytes / passes),
                bytes(used / passes)
            )
        } else if prompts.is_some() {
            "Nothing for generated tokens.".to_owned()
        } else {
            "Nothing.".to_owned()
        };
        let read_ahead = self.model.read_ahead_bytes().map(read_ahead_text);
        let sentences = [Some(reads), prompts, read_ahead].into_iter().flatten();
        sentences.collect::<Vec<_>>().join(" ")
    }

    /// Describes what all prompts together read from disk. `None` if they read nothing.
    fn prompt_reads(&self) -> Option<String> {
        let prompts = self.model.window(PassKind::Prompt, u32::MAX);
        let passes = prompts.passes();
        let known = prompts.with_known_reads();
        let is_complete = known.passes() == passes;
        let (is_uncertain, read_bytes) = self
            .total_reads(&known)
            .map_or((false, 0), |(disk, read_bytes)| {
                (disk.uncertain, read_bytes)
            });
        let bound = match (is_complete, is_uncertain) {
            (true, _) if read_bytes == 0 => return None,
            (true, false) => "",
            (true, true) => "at most ",
            (false, false) if read_bytes > 0 => "at least ",
            (false, _) => return Some("It's unknown how much the prompts read.".to_owned()),
        };
        Some(format!(
            "The prompts read {bound}{} in total.",
            bytes(read_bytes)
        ))
    }

    /// What these passes read from disk, and the total with everything that was read again. `None`
    /// if that's unknown or if there are none.
    fn total_reads(&self, run: &PassRange) -> Option<(DiskActivity, u64)> {
        let disk = run.disk(&self.all).filter(|_| run.passes() > 0)?;
        let reread_bytes = run.unattributed_reads()?.reread_bytes;
        Some((disk, disk.read_bytes.saturating_add(reread_bytes)))
    }

    /// How much of each group of tensors the passes used outside the GPU, and how much they read from
    /// disk. Empty if they read nothing or if that is unknown.
    fn reads_by_group(&self) -> String {
        let run = self.passes().with_known_reads();
        let passes = u64::from(run.passes());
        if passes == 0 {
            return String::new();
        }
        let average = |total: Amount| match total {
            Amount::Exactly(total) => bytes(total / passes),
            Amount::AtLeast(total) => format!("≥ {}", bytes(total / passes)),
        };
        let mut lines = Vec::new();
        for group in GROUPS {
            let tensors = self.model.model().tensors();
            let tensors = tensors.filter(|(_, tensor)| group_of(tensor) == group);
            let tensors: Vec<Piece> = tensors.map(|(id, _)| Piece::Tensor(id)).collect();
            let disk = run.disk(&tensors).filter(|disk| disk.read_bytes > 0);
            let Some(disk) = disk else {
                continue;
            };
            let bound = if disk.uncertain { "≤ " } else { "" };
            let read = format!("{bound}{}", bytes(disk.read_bytes / passes));
            let used = average(run.total_usage_without_gpu(&tensors));
            let used_of_it = average(disk.used);
            lines.push(line(&format!(
                "  {group:<17}{used:>17}{read:>17}{used_of_it:>13}"
            )));
        }
        let reread_bytes = run.unattributed_reads().map_or(0, |read| read.reread_bytes);
        if lines.is_empty() && reread_bytes == 0 {
            return String::new();
        }
        if reread_bytes > 0 {
            let read = bytes(reread_bytes / passes);
            lines.push(line(&format!("  {:<17}{:>17}{read:>17}", "read again", "")));
        }
        let mut text = heading("Disk reads by kind of tensor");
        let averaged = match self.kind {
            PassKind::Generating => "the passes that generated text",
            _ => "all passes",
        };
        let without_gpu = match self.gpu_bytes() {
            0 => "",
            _ => " The first column doesn't include tensors on the GPU.",
        };
        text += &paragraph(&format!(
            "Averages of {averaged}. They read nothing of the kinds that are not listed. Data \
             that was read but not used comes from the kernel's read-ahead.{without_gpu}"
        ));
        text += &line(&format!(
            "  {:17}{:>17}{:>17}{:>13}",
            "", "used by a pass", "read from disk", "of it used"
        ));
        text += &lines.concat();
        text += "\n";
        if reread_bytes > 0 {
            text += &paragraph(
                "\"read again\" is data that was evicted and read again within the same pass. It's \
                 unknown which tensors it belongs to.",
            );
        }
        text
    }

    /// How much of the data that the engine reads is in RAM after the last pass, and the most common
    /// folio sizes.
    fn in_ram(&self) -> String {
        let locations = self.stats.locations;
        let without_gpu = BytesByLocation {
            gpu: Residency::default(),
            ..locations
        };
        let (in_ram_bytes, bound) = match in_ram(&without_gpu) {
            Some(Amount::Exactly(bytes)) => (bytes, ""),
            Some(Amount::AtLeast(bytes)) => (bytes, "At least "),
            None => return self.unknown(Source::Ram),
        };
        let total_bytes = without_gpu.all().iter().map(|(_, at)| at.bytes()).sum();
        let mut folios = self.model.folio_sizes();
        let cached_bytes: u64 = folios.iter().map(|(_, cached)| cached).sum();
        folios.sort_by_key(|(_, cached)| Reverse(*cached));
        let folios = folios.iter().take(3).map(|(size, cached)| {
            let percent = percent(*cached, cached_bytes);
            format!("{} ({percent})", bytes(*size))
        });
        let folios: Vec<String> = folios.collect();
        // The file can be in the page cache although the engine only uses copies.
        let uses_file = locations.file.bytes() + locations.unknown.bytes() > 0;
        let folios = match folios.as_slice() {
            sizes @ [_, ..] if uses_file => {
                format!(" Most common folio sizes: {}.", enumerate(sizes))
            }
            _ => String::new(),
        };
        let in_ram = part_of(in_ram_bytes, total_bytes);
        format!("{bound}{in_ram} after the last pass.{folios}")
    }

    /// The value of a line whose source has no data.
    fn unknown(&self, source: Source) -> String {
        match unavailable_reason(self.session, source) {
            Some(reason) => format!("Unknown: {reason}."),
            None => "Unknown.".to_owned(),
        }
    }

    /// `sizes` contains the working sets in used bytes, and then for each of [`FOLIO_SIZES`].
    fn working_set(&self, usage: &RunUsage, sizes: &[Vec<WindowSize>; 3]) -> String {
        let mut text = heading("Working set");
        let slices = slices_name(self.model.model());
        let is_cut_off = |reason: &&Reason| **reason == Reason::NotEnded;
        let (cut_off, incomplete): (Vec<&Reason>, Vec<&Reason>) =
            usage.left_out().iter().copied().partition(is_cut_off);
        if usage.passes() == 0 {
            let reason = match incomplete.as_slice() {
                [] => "the end of the pass was not recorded".to_owned(),
                reasons => unknown_experts_text(reasons, slices),
            };
            return text + &paragraph(&format!("Unknown, because {reason}."));
        }
        text += &paragraph(
            "How much of the model several consecutive passes use, and how much RAM the page cache \
             needs to hold it. The kernel caches files in folios, and large ones also contain \
             data that isn't used.",
        );
        if !cut_off.is_empty() {
            text += &paragraph(&plural(
                length(&cut_off),
                "pass is not included, because its end was not recorded.",
                "passes are not included, because their end was not recorded.",
            ));
        }
        if !incomplete.is_empty() {
            let passes = plural(length(&incomplete), "pass is", "passes are");
            let reason = unknown_experts_text(&incomplete, slices);
            text += &paragraph(&format!("{passes} not included, because {reason}."));
        }

        let gpu_bytes = self.gpu_bytes();
        if gpu_bytes > 0 && usage.is_only_rows() {
            let rows = sizes[0].first().map_or(0, |one_pass| one_pass.max_bytes);
            return text + &paragraph(&only_rows_text(rows));
        }
        let [used, needed @ ..] = sizes;
        let total_bytes = self.size_without_gpu;
        if gpu_bytes > 0 {
            text += &paragraph(&format!(
                "Tensors that are only on the GPU ({}) are not included. The percentages refer to \
                 the other {}.",
                bytes(gpu_bytes),
                bytes(total_bytes)
            ));
        }
        if self.model.uses_expert_cache() {
            text += &paragraph(
                "llama.cpp keeps copies of some experts in its expert cache on the GPU. The numbers \
                 include all used experts, as if the engine read each of them from RAM.",
            );
        }
        let unit = unit_name_of(total_bytes);
        let used_title = format!("used, {unit}");
        let needed_title = format!("RAM needed, {unit}, with folios of");
        let folio_sizes = FOLIO_SIZES.map(|folio| format!("{:<18}", bytes(folio)));
        let columns = "   median      max".repeat(FOLIO_SIZES.len());
        text += &line(&format!("{:12}{used_title:<23}{needed_title}", ""));
        text += &line(&format!("{:35}{}", "", folio_sizes.concat()));
        text += &line(&format!("  passes   median              max{columns}"));
        let number = |bytes| number_in_unit_of(bytes, total_bytes);
        for (row, window) in used.iter().enumerate() {
            let mut cells = format!(
                "{:>8}{:>9}{:>8}{:>9}",
                count(window.passes.into()),
                number(window.median_bytes),
                percent(window.median_bytes, total_bytes),
                number(window.max_bytes)
            );
            for window in needed.iter().filter_map(|sizes| sizes.get(row)) {
                let (median, max) = (number(window.median_bytes), number(window.max_bytes));
                cells += &format!("{median:>9}{max:>9}");
            }
            text += &line(&cells);
        }
        text += "\n";

        let locations = self.stats.locations;
        let options = [
            (locations.repacked, "--no-repack"),
            (locations.copied, "--load-mode mmap"),
        ];
        let options = options.into_iter().filter(|(at, _)| at.bytes() > 0);
        let options: Vec<String> = options.map(|(_, option)| option.to_owned()).collect();
        if !options.is_empty() {
            let which = match gpu_bytes {
                0 => "all tensors",
                _ => "all tensors that aren't on the GPU",
            };
            text += &paragraph(&format!(
                "The needed RAM and the disk reads below don't apply to this run, but to one in \
                 which the engine reads {which} from the mapped file, for example llama.cpp with \
                 {}.",
                enumerate(&options)
            ));
        }
        if locations.unknown.bytes() > 0 {
            text += &paragraph(&format!(
                "The location of {} is unknown. The numbers include them as if the engine read \
                 them from the file.",
                bytes(locations.unknown.bytes())
            ));
        }
        text
    }

    /// `one_pass` is the working set of a single pass. `None` if there are no passes.
    fn predicted_reads(&self, usage: &RunUsage, one_pass: Option<&WindowSize>) -> String {
        let Some(one_pass) = one_pass else {
            return String::new();
        };
        if self.gpu_bytes() > 0 && usage.is_only_rows() {
            return String::new();
        }
        let mut text = heading("Disk reads with less RAM");
        // Even without experts, passes can differ: the encoder of a draft model and the prediction
        // head of a model aren't a part of every pass.
        if !usage.has_experts() && usage.all_passes_use_the_same() {
            let experts = match self.model.model().expert_sets() {
                [] => "The model has no experts",
                _ => "The experts are on the GPU",
            };
            return text
                + &paragraph(&format!(
                    "{experts}, and every pass used the same {}. If the page cache can't hold all \
                     of it and evicts the least recently used data first, every pass has to read \
                     all of it again.",
                    bytes(one_pass.max_bytes)
                ));
        }
        if usage.passes() <= MIN_PASSES {
            let passes = match self.kind {
                PassKind::Generating => "passes that generate text",
                _ => "passes",
            };
            return text
                + &paragraph(&format!(
                    "Unknown. This needs a recording with more than {MIN_PASSES} {passes}."
                ));
        }
        text += &paragraph(
            "What a pass would read from disk on average if the page cache could only hold this \
             much of the model. The calculation assumes that the kernel evicts the least recently \
             used folios first, which is not exactly what it does. Its read-ahead comes on top.",
        );
        let [small, large] = FOLIO_SIZES;
        let largest_cache = usage.size_bytes(Some(large));
        let caches = cache_sizes(one_pass.median_bytes, largest_cache);
        let folio_sizes = [self.start.page.bytes(), small, large];
        let columns = in_parallel(folio_sizes.map(Some), |folio| {
            per_pass(
                &usage.predicted_reads(&caches, folio),
                usage.size_bytes(folio),
            )
        });
        let names = folio_sizes.map(|folio| format!("{:>12}", bytes(folio)));
        text += &line(&format!("{:15}read per pass with folios of", ""));
        text += &line(&format!("  page cache{}", names.concat()));
        for (row, cache_bytes) in caches.iter().enumerate() {
            let cells = columns.iter().filter_map(|cells| cells.get(row));
            let cells = cells.map(|cell| cell.map_or("?".to_owned(), bytes));
            let cells: String = cells.map(|cell| format!("{cell:>12}")).collect();
            let cache = bytes_in_unit_of(*cache_bytes, largest_cache);
            text += &line(&format!("{cache:>12}{cells}"));
        }
        let mut cells = columns.iter().flatten();
        if cells.any(Option::is_none) {
            text += "\n";
            text += &paragraph("? means that the recording is too short to tell.");
        }
        text
    }
}

/// Returns the group of a tensor in the table of disk reads. Small tensors share one.
fn group_of(tensor: &Tensor) -> &'static str {
    match tensor.kind {
        // An embedding table that is also the output matrix. Every pass reads all of it.
        TensorKind::Table if matches!(tensor.read_pattern, ReadPattern::ByRowAndWhole { .. }) => {
            "output"
        }
        TensorKind::Table => "embedding table",
        TensorKind::Attention(_) => "attention",
        TensorKind::FeedForward => "feed-forward",
        TensorKind::SharedExperts => "shared experts",
        TensorKind::Experts => "experts",
        TensorKind::Adapters => "adapters",
        TensorKind::Output => "output",
        TensorKind::Router | TensorKind::Norm | TensorKind::Other => "other",
    }
}

/// `0.69 GiB (18 %)`
fn part_of(bytes: u64, total: u64) -> String {
    let percent = percent(bytes, total);
    format!("{} ({percent})", bytes_in_unit_of(bytes, total))
}

/// Why it's unknown which experts some passes used, worded as the end of a sentence. `slices` is what
/// the experts are called.
fn unknown_experts_text(reasons: &[&Reason], slices: &str) -> String {
    let mut texts = Vec::new();
    for reason in reasons {
        let text = match reason {
            // The number of events is different for each pass, and the total is shown separately.
            Reason::Lost { .. } => "events were lost".to_owned(),
            reason => reason_text(reason),
        };
        if !texts.contains(&text) {
            texts.push(text);
        }
    }
    let reasons = enumerate(&texts);
    format!("the recording doesn't contain all of the used {slices}: {reasons}")
}

/// Describes the working set if everything except the embedding table is on the GPU. `max_bytes` is
/// the size of the rows that a pass looked up.
fn only_rows_text(max_bytes: u64) -> String {
    let rows = match max_bytes {
        0 => "nothing from RAM".to_owned(),
        _ => format!(
            "nothing from RAM except rows of the embedding table, at most {} each",
            bytes(max_bytes)
        ),
    };
    format!("The passes read {rows}. All other tensors that they used are on the GPU.")
}

/// The average number of bytes that a pass reads, for each cache size. `None` if the recording is
/// too short to tell. `model_bytes` is the cache size that the whole model needs.
fn per_pass(reads: &[PredictedReads], model_bytes: u64) -> Vec<Option<u64>> {
    let mut results = Vec::new();
    for read in reads {
        let average = read.read_bytes.checked_div(read.passes.into());
        results.push(match results.last() {
            // The whole model fits. A smaller cache could also hold everything that these passes
            // used, but later passes could use other parts of the model.
            _ if read.cache_bytes >= model_bytes => Some(0),
            // A larger cache never reads more than a smaller one.
            Some(Some(0)) => Some(0),
            _ => average.filter(|_| read.passes >= MIN_PASSES),
        });
    }
    results
}

/// `199 tokens in 199 passes, 3.4 tokens/s.` or
/// `44 tokens (incl. drafts from 35 draft passes) in 9 passes, 2.1 passes/s.`
///
/// As in the header, tokens per second are only shown if every token is part of an answer. If a
/// pass has several tokens, some of them can be drafts that were rejected.
fn generation_text(passes: &[&Pass]) -> String {
    let with_drafts = passes.iter().filter(|pass| pass.tokens > 1);
    let drafts = match with_drafts.map(|pass| u64::from(pass.draft_passes)).sum() {
        0 => String::new(),
        count => {
            let draft_text = plural(count, "draft pass", "draft passes");
            format!(" (incl. drafts from {draft_text})")
        }
    };
    let (timed_passes, total_ns) = total_time(passes);
    let has_one_token = |pass: &&Pass| pass.tokens == 1 && pass.draft_passes == 0;
    let unit = match passes.iter().all(has_one_token) {
        true => "tokens/s",
        false => "passes/s",
    };
    let speed = rate(timed_passes, total_ns).map(|rate| format!(", {rate} {unit}"));
    // A draft model also processes the tokens of the main model, but generates only one of its own
    // after them.
    let tokens = passes.iter().map(|pass| u64::from(pass.outputs)).sum();
    let (tokens, passes) = (plural(tokens, "token", "tokens"), passes_text(passes));
    format!("{tokens}{drafts} in {passes}{}.", speed.unwrap_or_default())
}

/// `3 passes, 0.13 s on average.` This isn't the number of images: one can be split into several
/// parts, and a pass can encode several at once.
fn encoder_text(passes: &[&Pass]) -> String {
    let (timed_passes, total_ns) = total_time(passes);
    let average = total_ns.checked_div(timed_passes).map(duration);
    let average = average.map(|average| format!(", {average} on average"));
    format!("{}{}.", passes_text(passes), average.unwrap_or_default())
}

/// Returns the number of passes whose duration is known, and their total duration.
fn total_time(passes: &[&Pass]) -> (u64, u64) {
    let times = passes.iter().filter_map(|pass| match pass.end {
        PassEnd::Completed { ns } => ns,
        PassEnd::Running | PassEnd::Missing => None,
    });
    times.fold((0, 0), |(passes, total_ns), ns| {
        (passes + 1, total_ns.saturating_add(ns))
    })
}

/// `57 tokens`
fn tokens_text(passes: &[&Pass]) -> String {
    let tokens = passes.iter().map(|pass| u64::from(pass.tokens)).sum();
    plural(tokens, "token", "tokens")
}

fn passes_text(passes: &[&Pass]) -> String {
    plural(length(passes), "pass", "passes")
}

fn length<T>(list: &[T]) -> u64 {
    u64::try_from(list.len()).unwrap_or(u64::MAX)
}

/// Powers of two, and the length of the whole run.
fn window_lengths(passes: u32) -> Vec<u32> {
    let powers = (0..u32::BITS).map(|exponent| 1 << exponent);
    let shorter = powers.take_while(|length| *length < passes);
    shorter.chain([passes]).collect()
}

/// Returns evenly spaced cache sizes, from the median working set of a pass up to the size that the
/// whole model needs. A smaller cache doesn't help most passes at all, because each one evicts what
/// the next one needs first.
fn cache_sizes(one_pass: u64, model_bytes: u64) -> Vec<u64> {
    const MAX_ROWS: u64 = 10;
    let mut step = 1;
    while model_bytes / step >= MAX_ROWS {
        step *= 2;
    }
    let last = model_bytes.div_ceil(step);
    let first = (one_pass / step + 1).min(last);
    (first..=last).map(|number| number * step).collect()
}

fn heading(title: &str) -> String {
    format!(" {title}\n\n")
}

fn line(text: &str) -> String {
    format!("{}\n", text.trim_end())
}

/// Wraps a text and adds an empty line.
fn paragraph(text: &str) -> String {
    let lines = wrap_text(text, WIDTH - 2).into_iter();
    lines.map(|line| format!(" {line}\n")).collect::<String>() + "\n"
}

fn labeled(label: &str, text: &str) -> String {
    let labels = [label].into_iter().chain(std::iter::repeat(""));
    let lines = labels.zip(wrap_text(text, WIDTH - TEXT_COLUMN - 1));
    let width = usize::from(TEXT_COLUMN) - 1;
    let lines = lines.map(|(label, line)| format!(" {label:width$}{line}\n"));
    lines.collect()
}

/// Wraps a text without separating a number from its unit and from the percentage after it.
fn wrap_text(text: &str, width: u16) -> Vec<String> {
    const NO_BREAK_SPACE: char = '\u{a0}';
    let mut joined = String::new();
    for character in text.replace(" (", "\u{a0}(").chars() {
        let is_after_number = joined.ends_with(|last: char| last.is_ascii_digit());
        joined.push(match character {
            ' ' if is_after_number => NO_BREAK_SPACE,
            character => character,
        });
    }
    let lines = wrap(&joined, width).into_iter();
    lines
        .map(|line| line.replace(NO_BREAK_SPACE, " "))
        .collect()
}

#[cfg(test)]
mod tests {
    use tt_session::{CallId, PassNumber, Time};

    use super::*;

    #[test]
    fn predictions_need_enough_passes() {
        let read = |cache_bytes, passes, read_bytes| PredictedReads {
            cache_bytes,
            passes,
            read_bytes,
        };
        let reads = [
            read(10, 100, 5000),
            read(20, 16, 160),
            read(30, 15, 150),
            read(40, 0, 0),
            read(50, 0, 0),
        ];
        let expected = [Some(50), Some(10), None, None, Some(0)];
        assert_eq!(per_pass(&reads, 50), expected);
        // The third cache is never full, but it can't read more than the second one.
        let reads = [read(10, 20, 200), read(20, 18, 0), read(30, 0, 0)];
        assert_eq!(per_pass(&reads, 50), [Some(10), Some(0), Some(0)]);
    }

    /// The report can't tell which drafts were accepted.
    #[test]
    fn drafts_do_not_count_as_generated_tokens_per_second() {
        let pass = |tokens, draft_passes| Pass {
            number: PassNumber(1),
            call: CallId(1),
            model: ModelId(1),
            kind: PassKind::Generating,
            began: Time(0),
            end: PassEnd::Completed {
                ns: Some(500_000_000),
            },
            tokens,
            outputs: tokens,
            draft_passes,
            disk_shared_with: Vec::new(),
            text: None,
        };
        let text = |passes: &[Pass]| generation_text(&passes.iter().collect::<Vec<&Pass>>());
        let unknown_time = Pass {
            end: PassEnd::Completed { ns: None },
            ..pass(1, 0)
        };
        assert_eq!(
            text(&[pass(1, 0), pass(1, 0), unknown_time.clone()]),
            "3 tokens in 3 passes, 2.0 tokens/s."
        );
        assert_eq!(text(&[unknown_time]), "1 token in 1 pass.");
        // The last pass has no drafts, because the answer is almost complete.
        assert_eq!(
            text(&[pass(5, 5), pass(5, 5), pass(1, 1)]),
            "11 tokens (incl. drafts from 10 draft passes) in 3 passes, 2.0 passes/s."
        );
        // Either several requests, or drafts without a second context.
        assert_eq!(
            text(&[pass(4, 0), pass(3, 0)]),
            "7 tokens in 2 passes, 2.0 passes/s."
        );
        // The draft model hasn't proposed anything.
        assert_eq!(text(&[pass(1, 1)]), "1 token in 1 pass, 2.0 passes/s.");
    }

    #[test]
    fn cache_sizes_reach_from_one_pass_to_the_whole_model() {
        const GIB: u64 = 1 << 30;
        let half = GIB / 2;
        let olmoe = cache_sizes(740_884_480, 4_213_490_016);
        assert_eq!(olmoe, (2..=8).map(|n| n * half).collect::<Vec<u64>>());
        // If every pass uses the whole model, only one row is left.
        assert_eq!(cache_sizes(4 * GIB, 4 * GIB), [4 * GIB]);
        assert_eq!(cache_sizes(4 * GIB - 1, 4 * GIB), [4 * GIB]);
        for file_bytes in [1, 9, 10, 4095, 590 * GIB + 1, u64::MAX / 4] {
            let sizes = cache_sizes(0, file_bytes);
            assert!((1..=11).contains(&sizes.len()), "{sizes:?}");
            assert!(*sizes.last().unwrap() >= file_bytes, "{sizes:?}");
        }
    }

    #[test]
    fn window_lengths_double_up_to_the_whole_run() {
        assert_eq!(window_lengths(1), [1]);
        assert_eq!(window_lengths(4), [1, 2, 4]);
        assert_eq!(window_lengths(63), [1, 2, 4, 8, 16, 32, 63]);
        assert_eq!(window_lengths(u32::MAX).last(), Some(&u32::MAX));
    }

    #[test]
    fn numbers_stay_with_their_unit() {
        let text = "One pass reads 128 KiB (12 %) of 1 MiB.";
        let expected = ["One pass reads", "128 KiB (12 %) of", "1 MiB."];
        assert_eq!(wrap_text(text, 18), expected);
    }
}
