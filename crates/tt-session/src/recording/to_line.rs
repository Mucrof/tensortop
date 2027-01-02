//! Formats an observation as one line of a recording.

use std::fmt::{Display, Write};

use tt_model::TensorTable;

use super::VERSION;
use crate::{
    Access, AccessedWindow, ComputeGraph, DiskInterval, EngineInfo, ExpertMask, FoundLocations,
    Location, Machine, Observation, PageRun, PassBegan, PassEnded, PieceList, ProcessCounters,
    RamSnapshot, Reason, Source, SourceState, Start, TableBytes, Target, UncheckedReason,
    UsedExperts,
};

/// Returns the line for an observation, without a line break.
pub fn to_line(observation: &Observation) -> String {
    let mut line = Object::default();
    match observation {
        Observation::Start(start) => write_start(&mut line, start),
        Observation::ModelFound {
            model,
            at,
            table,
            read_ahead_bytes,
        } => {
            line.number("model", model.0);
            line.number("at", at.0);
            if let Some(bytes) = read_ahead_bytes {
                line.number("read_ahead", bytes);
            }
            write_table(&mut line, table);
        }
        Observation::ModelLoading { model, at } => {
            line.number("model_loading", model.0);
            line.number("at", at.0);
        }
        Observation::ModelLoaded { model, at } => {
            line.number("model_loaded", model.0);
            line.number("at", at.0);
        }
        Observation::ModelUnloaded { model, at } => {
            line.number("model_gone", model.0);
            line.number("at", at.0);
        }
        Observation::Graph(graph) => write_graph(&mut line, graph),
        Observation::LocationsFound(found) => write_found_locations(&mut line, found),
        Observation::Ram(ram) => write_ram_snapshot(&mut line, ram),
        Observation::PassBegan(pass) => write_begin(&mut line, pass),
        Observation::PassEnded(pass) => write_end(&mut line, pass),
        Observation::Disk(interval) => write_interval(&mut line, interval),
        Observation::Accessed(window) => write_accessed_window(&mut line, window),
        Observation::Counters(counters) => write_counters(&mut line, counters),
        Observation::Lost { source, count, at } => {
            line.word("lost", source_word(*source));
            line.number("count", count);
            line.number("at", at.0);
        }
        Observation::SourceChanged { source, state, at } => {
            line.word("source", source_word(*source));
            write_state(&mut line, "state", state);
            line.number("at", at.0);
        }
        Observation::TargetExited { at } => line.number("ended", at.0),
    }
    line.end()
}

fn write_start(line: &mut Object, start: &Start) {
    line.number("tensortop", VERSION);
    line.string("version", &start.version);
    if let Some(date) = &start.date {
        line.string("date", date);
    }
    if start.is_synthetic {
        line.word_value("made_up", "true");
    }
    line.number("page", start.page.bytes());
    if let Some(machine) = &start.machine {
        line.object("machine", |object| write_machine(object, machine));
    }
    if let Some(target) = &start.target {
        line.object("target", |object| write_target(object, target));
    }
    if let Some(engine) = &start.engine {
        line.object("engine", |object| write_engine(object, engine));
    }
    line.object("sources", |object| {
        for (source, state) in &start.sources {
            write_state(object, source_word(*source), state);
        }
    });
}

fn write_machine(object: &mut Object, machine: &Machine) {
    object.string("kernel", &machine.kernel);
    object.string("processor", &machine.processor);
    object.number("memory", machine.memory_bytes);
    object.number("gpu", machine.gpu_bytes);
}

fn write_target(object: &mut Object, target: &Target) {
    object.string("program", &target.program);
    object.number("pid", target.pid);
}

fn write_engine(object: &mut Object, engine: &EngineInfo) {
    object.string("name", &engine.name);
    object.string("version", &engine.version);
    object.list("options", &engine.options, |text, (name, value)| {
        text.push('[');
        push_string(text, name);
        if let Some(value) = value {
            text.push(',');
            push_string(text, value);
        }
        text.push(']');
    });
}

fn write_table(line: &mut Object, table: &TensorTable) {
    line.string("name", &table.name);
    line.string("architecture", &table.architecture);
    line.numbers("experts_used", &table.experts_used);
    line.numbers("value_experts_used", &table.value_experts_used);
    line.list("files", &table.files, |text, file| {
        text.push('[');
        push_string(text, &file.name);
        push(text, format_args!(",{}", file.size_bytes));
        if file.model_start > 0 {
            push(text, format_args!(",{}", file.model_start));
        }
        text.push(']');
    });
    line.list("tensors", &table.entries, |text, entry| {
        text.push('[');
        push_string(text, &entry.name);
        push(text, format_args!(",{},", entry.ty.0));
        push_list(text, &entry.shape, |text, length| push(text, length));
        let (file, offset, size) = (entry.file.0, entry.offset_bytes, entry.size_bytes);
        push(text, format_args!(",{file},{offset},{size}]"));
    });
}

fn write_graph(line: &mut Object, graph: &ComputeGraph) {
    line.number("list", graph.graph.0);
    line.number("model", graph.model.0);
    line.number("scheduler", graph.context.0);
    line.list("reads", &graph.reads, |text, read| {
        let (access, name) = (access_word(read.access), location_word(read.location));
        push(
            text,
            format_args!("[{},\"{access}\",\"{name}\"]", read.tensor.0),
        );
    });
    line.list("experts", &graph.selections, |text, product| {
        let (tensor, used) = (product.tensor.0, product.used_per_token);
        push(text, format_args!("[{tensor},{used}]"));
    });
    line.number("matched", graph.matched);
    if let Some(bytes) = graph.cache_bytes {
        line.number("cache", bytes);
    }
    if graph.uses_expert_cache {
        line.word_value("expert_cache", "true");
    }
    if graph.ends_on_gpu {
        line.word_value("ends_on_gpu", "true");
    }
    if !graph.computes_logits {
        line.word_value("logits", "false");
    }
}

fn write_found_locations(line: &mut Object, found: &FoundLocations) {
    line.number("placed", found.model.0);
    line.number("at", found.at.0);
    line.list("tensors", &found.tensors, |text, (tensor, location)| {
        let name = location_word(*location);
        push(text, format_args!("[{},\"{name}\"]", tensor.0));
    });
}

fn write_ram_snapshot(line: &mut Object, ram: &RamSnapshot) {
    line.number("ram", ram.model.0);
    line.number("at", ram.at.0);
    write_runs(line, "pages", &ram.pages);
    line.list("copies", &ram.copies, |text, copy| {
        let (tensor, start, end) = (copy.tensor.0, copy.start, copy.end);
        push(text, format_args!("[{tensor},{start},{end}]"));
    });
    write_table_bytes(line, "tables", &ram.tables);
}

fn write_table_bytes(line: &mut Object, key: &str, tables: &[TableBytes]) {
    line.list(key, tables, |text, table| {
        push(text, format_args!("[{},{}]", table.tensor.0, table.bytes));
    });
}

fn write_begin(line: &mut Object, pass: &PassBegan) {
    line.number("begin", pass.call.0);
    line.number("at", pass.at.0);
    line.number("list", pass.graph.0);
    line.number("tokens", pass.tokens);
    line.number("outputs", pass.outputs);
}

fn write_end(line: &mut Object, pass: &PassEnded) {
    line.number("pass", pass.call.0);
    if let Some(ns) = pass.duration_ns {
        line.number("ns", ns);
    }
    line.list("experts", &pass.experts, write_experts);
    if pass.experts.iter().any(|experts| experts.cached.is_some()) {
        line.list("cached", &pass.experts, |text, experts| {
            match &experts.cached {
                None => text.push_str("null"),
                Some(cached) => push_expert_mask(text, cached),
            }
        });
    }
    line.list("rows", &pass.rows, |text, table| {
        push(text, format_args!("[{},{}]", table.tensor.0, table.rows));
    });
    if let Some(text) = &pass.text {
        line.string("text", text);
    }
}

/// Writes a hexadecimal number in which bit N stands for expert N. The cache can contain most
/// experts of a model, and lists of their numbers would be several times as long.
fn push_expert_mask(text: &mut String, experts: &ExpertMask) {
    let (highest, others) = experts.words().split_last().unwrap_or((&0, &[]));
    push(text, format_args!("\"{highest:x}"));
    for word in others.iter().rev() {
        push(text, format_args!("{word:016x}"));
    }
    text.push('"');
}

fn write_experts(text: &mut String, experts: &UsedExperts) {
    match &experts.incomplete {
        None => push_list(text, &experts.experts, |text, expert| push(text, expert)),
        Some(reason) => {
            let mut object = Object::default();
            object.numbers("seen", &experts.experts);
            write_reason(&mut object, reason);
            text.push_str(&object.end());
        }
    }
}

fn write_interval(line: &mut Object, interval: &DiskInterval) {
    line.list("disk", &interval.calls, |text, call| push(text, call.0));
    line.number("at", interval.end.0);
    line.number("model", interval.model.0);
    write_runs(line, "read", &interval.read);
    write_runs(line, "gone", &interval.evicted);
    line.list("tables", &interval.tables, |text, table| {
        let (tensor, read, evicted) = (table.tensor.0, table.read_bytes, table.evicted_bytes);
        push(text, format_args!("[{tensor},{read},{evicted}]"));
    });
    if !interval.direct.is_empty() {
        write_runs(line, "direct", &interval.direct);
    }
    if !interval.direct_tables.is_empty() {
        write_table_bytes(line, "direct_tables", &interval.direct_tables);
    }
    if interval.reread_bytes > 0 {
        line.number("again", interval.reread_bytes);
    }
    if interval.other_bytes > 0 {
        line.number("other", interval.other_bytes);
    }
    if interval.uncertain {
        line.word_value("uncertain", "true");
    }
}

fn write_accessed_window(line: &mut Object, window: &AccessedWindow) {
    line.number("accessed", window.model.0);
    line.number("from", window.start.0);
    line.number("at", window.end.0);
    push_tensors(line.key("tensors"), &window.accessed);
    push_experts(line.key("experts"), &window.accessed);
    line.list("unchecked", &window.unchecked, |text, (reason, pieces)| {
        push(text, format_args!("[\"{}\",", unchecked_word(*reason)));
        push_tensors(text, pieces);
        text.push(',');
        push_experts(text, pieces);
        text.push(']');
    });
}

fn push_tensors(text: &mut String, pieces: &PieceList) {
    push_list(text, &pieces.tensors, |text, tensor| push(text, tensor.0));
}

fn push_experts(text: &mut String, pieces: &PieceList) {
    push_list(text, &pieces.experts, |text, (tensor, experts)| {
        push(text, format_args!("[{},", tensor.0));
        push_list(text, experts, |text, expert| push(text, expert));
        text.push(']');
    });
}

fn write_counters(line: &mut Object, counters: &ProcessCounters) {
    line.number("alive", counters.at.0);
    line.number("cpu", counters.cpu_ns);
    line.number("read", counters.read_bytes);
    line.number("swap", counters.swap_bytes);
}

fn write_runs(line: &mut Object, key: &str, runs: &[PageRun]) {
    line.list(key, runs, |text, run| {
        let pages = run.pages.end.saturating_sub(run.pages.start);
        let (file, start, order) = (run.file.0, run.pages.start, run.folio_order);
        push(text, format_args!("[{file},{start},{pages},{order}]"));
    });
}

fn write_state(object: &mut Object, key: &str, state: &SourceState) {
    match state {
        SourceState::Working => object.word(key, "working"),
        SourceState::Off => object.word(key, "off"),
        SourceState::Unavailable(reason) => {
            object.object(key, |object| write_reason(object, reason))
        }
    }
}

fn write_reason(object: &mut Object, reason: &Reason) {
    let word = match reason {
        Reason::NeedsRoot => "needs_root",
        Reason::KernelLacks(_) => "kernel_lacks",
        Reason::KernelRejected(_) => "kernel_refused",
        Reason::EngineLacks(_) => "engine_lacks",
        Reason::UnknownLayout(_) => "unknown_layout",
        Reason::UnsupportedEngine(_) => "unsupported_engine",
        Reason::OtherFile(_) => "other_file",
        Reason::NoFile => "no_file",
        Reason::BadFile(_) => "bad_file",
        Reason::ComputedOnGpu => "on_gpu",
        Reason::LongPass { .. } => "long_pass",
        Reason::Lost { .. } => "lost",
        Reason::NotEnded => "not_ended",
        Reason::RowsRevealText => "rows_are_text",
        Reason::Disabled => "not_asked",
    };
    object.word("why", word);
    match reason {
        Reason::KernelLacks(detail)
        | Reason::KernelRejected(detail)
        | Reason::EngineLacks(detail)
        | Reason::UnknownLayout(detail)
        | Reason::UnsupportedEngine(detail)
        | Reason::OtherFile(detail)
        | Reason::BadFile(detail) => object.string("what", detail),
        Reason::LongPass { traced } => object.number("followed", traced),
        Reason::Lost { events: records } => object.number("records", records),
        Reason::NeedsRoot
        | Reason::NoFile
        | Reason::ComputedOnGpu
        | Reason::NotEnded
        | Reason::RowsRevealText
        | Reason::Disabled => {}
    }
}

pub(super) fn source_word(source: Source) -> &'static str {
    match source {
        Source::Tensors => "tensors",
        Source::Experts => "experts",
        Source::Encoders => "encoders",
        Source::Ram => "ram",
        Source::Disk => "disk",
        Source::Accessed => "accessed",
        Source::Text => "text",
    }
}

pub(super) fn unchecked_word(reason: UncheckedReason) -> &'static str {
    match reason {
        UncheckedReason::RowsRevealText => "rows_are_text",
        UncheckedReason::RemovedEntry => "removed",
        UncheckedReason::SharedEntry => "shared",
        UncheckedReason::Changed => "changed",
        UncheckedReason::NotMapped => "not_mapped",
    }
}

fn access_word(access: Access) -> &'static str {
    match access {
        Access::Whole => "whole",
        Access::Rows => "rows",
        Access::Experts => "experts",
    }
}

fn location_word(location: Location) -> &'static str {
    match location {
        Location::File => "file",
        Location::Repacked => "converted",
        Location::Copied => "copied",
        Location::Gpu => "gpu",
        Location::Unknown => "unknown",
    }
}

/// Builds a JSON object. The keys are written in the order in which they are added.
#[derive(Default)]
struct Object {
    text: String,
}

impl Object {
    fn key(&mut self, key: &str) -> &mut String {
        self.text.push(if self.text.is_empty() { '{' } else { ',' });
        push_string(&mut self.text, key);
        self.text.push(':');
        &mut self.text
    }

    fn number(&mut self, key: &str, number: impl Display) {
        push(self.key(key), number);
    }

    fn numbers(&mut self, key: &str, numbers: &[u32]) {
        self.list(key, numbers, |text, number| push(text, number));
    }

    fn string(&mut self, key: &str, string: &str) {
        push_string(self.key(key), string);
    }

    /// Adds a string that is one of a few fixed words.
    fn word(&mut self, key: &str, word: &str) {
        self.string(key, word);
    }

    /// Adds a JSON literal, such as `true`.
    fn word_value(&mut self, key: &str, word: &str) {
        self.key(key).push_str(word);
    }

    fn list<T>(&mut self, key: &str, entries: &[T], entry: impl Fn(&mut String, &T)) {
        push_list(self.key(key), entries, entry);
    }

    fn object(&mut self, key: &str, fill: impl FnOnce(&mut Object)) {
        let mut inner = Object::default();
        fill(&mut inner);
        self.key(key).push_str(&inner.end());
    }

    fn end(mut self) -> String {
        if self.text.is_empty() {
            self.text.push('{');
        }
        self.text.push('}');
        self.text
    }
}

fn push(text: &mut String, value: impl Display) {
    // Writing into a string can't fail.
    let _ = write!(text, "{value}");
}

fn push_list<T>(text: &mut String, entries: &[T], entry: impl Fn(&mut String, &T)) {
    text.push('[');
    for (index, one) in entries.iter().enumerate() {
        if index > 0 {
            text.push(',');
        }
        entry(text, one);
    }
    text.push(']');
}

/// Appends a quoted string. Control characters are escaped, because names come from untrusted files
/// and people may view a recording in a terminal.
fn push_string(text: &mut String, string: &str) {
    text.push('"');
    for character in string.chars() {
        match character {
            '"' => text.push_str("\\\""),
            '\\' => text.push_str("\\\\"),
            '\n' => text.push_str("\\n"),
            '\r' => text.push_str("\\r"),
            '\t' => text.push_str("\\t"),
            other if other.is_control() => push(text, format_args!("\\u{:04x}", u32::from(other))),
            other => text.push(other),
        }
    }
    text.push('"');
}
