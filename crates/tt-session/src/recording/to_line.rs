//! Writes an observation as one line of a recording.

use std::fmt::{Display, Write};

use tt_model::Table;

use super::VERSION;
use crate::{
    About, Alive, ChosenExperts, DiskPeriod, Home, How, InRam, Machine, Observation, PageRun,
    PassBegan, PassEnded, Placed, Reason, Source, SourceState, Start, Target, WorkList,
};

/// The line for an observation, without a line break.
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
        Observation::ModelGone { model, at } => {
            line.number("model_gone", model.0);
            line.number("at", at.0);
        }
        Observation::List(list) => write_list(&mut line, list),
        Observation::Placed(placed) => write_placed(&mut line, placed),
        Observation::InRam(ram) => write_ram(&mut line, ram),
        Observation::PassBegan(pass) => write_begin(&mut line, pass),
        Observation::PassEnded(pass) => write_end(&mut line, pass),
        Observation::Disk(period) => write_period(&mut line, period),
        Observation::Alive(alive) => write_alive(&mut line, alive),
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
        Observation::TargetGone { at } => line.number("ended", at.0),
    }
    line.end()
}

fn write_start(line: &mut Object, start: &Start) {
    line.number("tensortop", VERSION);
    line.string("version", &start.version);
    if let Some(date) = &start.date {
        line.string("date", date);
    }
    if start.made_up {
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

fn write_engine(object: &mut Object, engine: &About) {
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

fn write_table(line: &mut Object, table: &Table) {
    line.string("name", &table.name);
    line.string("architecture", &table.architecture);
    line.numbers("experts_used", &table.experts_used);
    line.numbers("value_experts_used", &table.value_experts_used);
    line.list("files", &table.files, |text, file| {
        text.push('[');
        push_string(text, &file.name);
        push(text, format_args!(",{}]", file.size_bytes));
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

fn write_list(line: &mut Object, list: &WorkList) {
    line.number("list", list.list.0);
    line.number("model", list.model.0);
    line.number("scheduler", list.scheduler.0);
    line.list("reads", &list.reads, |text, read| {
        let (how, home) = (how_word(read.how), home_word(read.home));
        push(
            text,
            format_args!("[{},\"{how}\",\"{home}\"]", read.tensor.0),
        );
    });
    line.list("experts", &list.experts, |text, product| {
        let (tensor, used) = (product.tensor.0, product.used_per_token);
        push(text, format_args!("[{tensor},{used}]"));
    });
    line.number("matched", list.matched);
    if let Some(bytes) = list.cache_bytes {
        line.number("cache", bytes);
    }
}

fn write_placed(line: &mut Object, placed: &Placed) {
    line.number("placed", placed.model.0);
    line.number("at", placed.at.0);
    line.list("tensors", &placed.tensors, |text, (tensor, home)| {
        let home = home_word(*home);
        push(text, format_args!("[{},\"{home}\"]", tensor.0));
    });
}

fn write_ram(line: &mut Object, ram: &InRam) {
    line.number("ram", ram.model.0);
    line.number("at", ram.at.0);
    write_runs(line, "pages", &ram.pages);
    line.list("copies", &ram.copies, |text, copy| {
        let (tensor, start, end) = (copy.tensor.0, copy.start, copy.end);
        push(text, format_args!("[{tensor},{start},{end}]"));
    });
    line.list("tables", &ram.tables, |text, table| {
        push(text, format_args!("[{},{}]", table.tensor.0, table.bytes));
    });
}

fn write_begin(line: &mut Object, pass: &PassBegan) {
    line.number("begin", pass.call.0);
    line.number("at", pass.at.0);
    line.number("list", pass.list.0);
    line.number("tokens", pass.tokens);
    line.number("outputs", pass.outputs);
}

fn write_end(line: &mut Object, pass: &PassEnded) {
    line.number("pass", pass.call.0);
    line.number("ns", pass.took_ns);
    line.list("experts", &pass.experts, write_experts);
    line.list("rows", &pass.rows, |text, table| {
        push(text, format_args!("[{},{}]", table.tensor.0, table.rows));
    });
    if let Some(words) = &pass.text {
        line.string("text", words);
    }
}

fn write_experts(text: &mut String, experts: &ChosenExperts) {
    match &experts.missing {
        None => push_list(text, &experts.seen, |text, expert| push(text, expert)),
        Some(reason) => {
            let mut object = Object::default();
            object.numbers("seen", &experts.seen);
            write_reason(&mut object, reason);
            text.push_str(&object.end());
        }
    }
}

fn write_period(line: &mut Object, period: &DiskPeriod) {
    line.list("disk", &period.calls, |text, call| push(text, call.0));
    line.number("at", period.at.0);
    line.number("model", period.model.0);
    write_runs(line, "read", &period.read);
    write_runs(line, "gone", &period.gone);
    line.list("tables", &period.tables, |text, table| {
        let (tensor, read, gone) = (table.tensor.0, table.read_bytes, table.gone_bytes);
        push(text, format_args!("[{tensor},{read},{gone}]"));
    });
    if period.again_bytes > 0 {
        line.number("again", period.again_bytes);
    }
    if period.other_bytes > 0 {
        line.number("other", period.other_bytes);
    }
    if period.uncertain {
        line.word_value("uncertain", "true");
    }
}

fn write_alive(line: &mut Object, alive: &Alive) {
    line.number("alive", alive.at.0);
    line.number("cpu", alive.cpu_ns);
    line.number("read", alive.read_bytes);
    line.number("swap", alive.swap_bytes);
}

fn write_runs(line: &mut Object, key: &str, runs: &[PageRun]) {
    line.list(key, runs, |text, run| {
        let pages = run.pages.end.saturating_sub(run.pages.start);
        let (file, start, unit) = (run.file.0, run.pages.start, run.unit);
        push(text, format_args!("[{file},{start},{pages},{unit}]"));
    });
}

fn write_state(object: &mut Object, key: &str, state: &SourceState) {
    match state {
        SourceState::Working => object.word(key, "working"),
        SourceState::Off => object.word(key, "off"),
        SourceState::Missing(reason) => object.object(key, |object| write_reason(object, reason)),
    }
}

fn write_reason(object: &mut Object, reason: &Reason) {
    let word = match reason {
        Reason::NeedsRoot => "needs_root",
        Reason::KernelLacks(_) => "kernel_lacks",
        Reason::KernelRefused(_) => "kernel_refused",
        Reason::EngineLacks(_) => "engine_lacks",
        Reason::UnknownLayout(_) => "unknown_layout",
        Reason::OtherFile(_) => "other_file",
        Reason::NoFile => "no_file",
        Reason::BadFile(_) => "bad_file",
        Reason::ComputedOnGpu => "on_gpu",
        Reason::LongPass { .. } => "long_pass",
        Reason::Lost { .. } => "lost",
        Reason::NotEnded => "not_ended",
        Reason::RowsAreText => "rows_are_text",
        Reason::NotAsked => "not_asked",
    };
    object.word("why", word);
    match reason {
        Reason::KernelLacks(what)
        | Reason::KernelRefused(what)
        | Reason::EngineLacks(what)
        | Reason::UnknownLayout(what)
        | Reason::OtherFile(what)
        | Reason::BadFile(what) => object.string("what", what),
        Reason::LongPass { followed } => object.number("followed", followed),
        Reason::Lost { records } => object.number("records", records),
        Reason::NeedsRoot
        | Reason::NoFile
        | Reason::ComputedOnGpu
        | Reason::NotEnded
        | Reason::RowsAreText
        | Reason::NotAsked => {}
    }
}

pub(super) fn source_word(source: Source) -> &'static str {
    match source {
        Source::Tensors => "tensors",
        Source::Experts => "experts",
        Source::Ram => "ram",
        Source::Disk => "disk",
        Source::Touched => "touched",
        Source::Text => "text",
    }
}

fn how_word(how: How) -> &'static str {
    match how {
        How::Whole => "whole",
        How::Rows => "rows",
        How::Experts => "experts",
    }
}

fn home_word(home: Home) -> &'static str {
    match home {
        Home::File => "file",
        Home::Converted => "converted",
        Home::Copied => "copied",
        Home::Gpu => "gpu",
        Home::Unknown => "unknown",
    }
}

/// A JSON object that grows key by key, in the order in which the keys are written.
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

    /// One of a few words, none of which needs a code for a character.
    fn word(&mut self, key: &str, word: &str) {
        self.string(key, word);
    }

    /// A value that JSON itself has a word for.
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
    // Writing into a string cannot fail.
    let _ = write!(text, "{value}");
}

fn push_list<T>(text: &mut String, entries: &[T], entry: impl Fn(&mut String, &T)) {
    text.push('[');
    for (place, one) in entries.iter().enumerate() {
        if place > 0 {
            text.push(',');
        }
        entry(text, one);
    }
    text.push(']');
}

/// A string in quotes. What a terminal could obey is written as a code, because people look at
/// recordings with ordinary tools, and a name comes from a file that somebody else wrote.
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
