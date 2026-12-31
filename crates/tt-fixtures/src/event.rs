//! Events of a synthetic recording, and the JSON line for each of them.

use crate::{ExpectedSourceState, UnknownReason};

/// One line of a recording.
#[derive(Clone, Debug)]
pub(crate) enum Event {
    /// The engine has a model that wasn't reported before.
    Model(Model),
    /// The engine starts to load the model.
    ModelLoading {
        model: u32,
        at: u64,
    },
    ModelLoaded {
        model: u32,
        at: u64,
    },
    ModelUnloaded {
        model: u32,
        at: u64,
    },
    Graph(Graph),
    LocationsFound(FoundLocations),
    Begin(Begin),
    End(End),
    Ram(RamSnapshot),
    Disk(DiskInterval),
    Accessed(AccessedWindow),
    Counters {
        at: u64,
        cpu_ns: u64,
        read_bytes: u64,
        swap_bytes: u64,
    },
    Lost {
        source: &'static str,
        count: u64,
        at: u64,
    },
    Source {
        source: &'static str,
        state: ExpectedSourceState,
        at: u64,
    },
    TargetExited {
        at: u64,
    },
    /// A line of a type that the reader doesn't know.
    Unknown(&'static str),
}

#[derive(Clone, Debug)]
pub(crate) struct Model {
    pub number: u32,
    pub found_ns: u64,
    pub name: &'static str,
    pub architecture: &'static str,
    pub experts_used: Vec<u32>,
    pub value_experts_used: Vec<u32>,
    pub read_ahead_bytes: Option<u64>,
    /// File names and sizes.
    pub files: Vec<(&'static str, u64)>,
    pub tensors: Vec<Tensor>,
    /// The main scheduler of the model. Another one that reads the same file computes draft passes,
    /// as an MTP head does.
    pub scheduler: u32,
    /// Changes of the main scheduler: from this call on, the passes of this scheduler count.
    pub scheduler_changes: Vec<(u64, u32)>,
    /// Set for a draft model, which proposes tokens for another model.
    pub is_draft: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct Tensor {
    pub name: String,
    pub type_number: u32,
    pub shape: Vec<u64>,
    pub file: u32,
    /// Relative to the start of the file.
    pub offset_bytes: u64,
    pub size_bytes: u64,
    /// Number of experts. None if this isn't a stacked expert tensor.
    pub experts: Option<u32>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Access {
    Whole,
    Rows,
    Experts,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Location {
    File,
    Repacked,
    Copied,
    Gpu,
    Unknown,
}

#[derive(Clone, Debug)]
pub(crate) struct Graph {
    pub number: u32,
    pub model: u32,
    pub scheduler: u32,
    pub reads: Vec<Read>,
    pub selections: Vec<ExpertSelection>,
    pub cache_bytes: Option<u64>,
}

/// Tensor locations that were found by scanning the engine's memory.
#[derive(Clone, Debug)]
pub(crate) struct FoundLocations {
    pub model: u32,
    pub at: u64,
    pub tensors: Vec<(usize, Location)>,
}

/// How and from where a pass reads a tensor, which is given by its index in the model.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Read {
    pub tensor: usize,
    pub access: Access,
    pub location: Location,
}

/// Experts that are selected together: the same expert numbers apply to all of these tensors.
#[derive(Clone, Debug)]
pub(crate) struct ExpertSelection {
    pub tensors: Vec<usize>,
    /// Number of experts that a token uses. 0 if unknown.
    pub used_per_token: u32,
}

#[derive(Clone, Debug)]
pub(crate) struct Begin {
    pub call: u64,
    pub at: u64,
    pub graph: u32,
    pub tokens: u32,
    pub outputs: u32,
}

/// The end of a pass.
#[derive(Clone, Debug)]
pub(crate) struct End {
    pub call: u64,
    pub ns: u64,
    /// One entry per expert set of the graph.
    pub experts: Vec<UsedExperts>,
    /// Embedding tables, and the number of rows that were looked up in each.
    pub rows: Vec<(usize, u64)>,
    pub text: Option<&'static str>,
}

/// The experts of one set that a pass used.
#[derive(Clone, Debug)]
pub(crate) struct UsedExperts {
    pub experts: Vec<u32>,
    /// Why other experts may have been used as well. None if `experts` is complete.
    pub incomplete: Option<UnknownReason>,
}

#[derive(Clone, Debug)]
pub(crate) struct RamSnapshot {
    pub model: u32,
    pub at: u64,
    pub pages: Vec<PageRun>,
    /// Tensors, and the byte range of their copy that is in RAM. The end is exclusive.
    pub copies: Vec<(usize, u64, u64)>,
    /// Tensors whose pages aren't listed, and how many bytes of those pages are in RAM.
    pub tables: Vec<(usize, u64)>,
}

/// What was read from disk or evicted during one interval.
#[derive(Clone, Debug)]
pub(crate) struct DiskInterval {
    pub calls: Vec<u64>,
    /// End of the interval.
    pub at: u64,
    pub model: u32,
    pub read: Vec<PageRun>,
    pub evicted: Vec<PageRun>,
    /// Tensors whose pages aren't listed, and how many bytes of those pages were read and evicted.
    pub tables: Vec<(usize, u64, u64)>,
    /// Pages that were read with direct I/O, which doesn't load them into the page cache.
    pub direct: Vec<PageRun>,
    /// Tensors whose pages aren't listed, and how many bytes of those pages were read this way.
    pub direct_tables: Vec<(usize, u64)>,
    /// Bytes of the model that were read in addition to these, because they were read twice.
    pub reread_bytes: u64,
    /// What the engine itself read from elsewhere, such as another file.
    pub other_bytes: u64,
    pub uncertain: bool,
}

/// What the CPU accessed in a time window.
#[derive(Clone, Debug)]
pub(crate) struct AccessedWindow {
    pub model: u32,
    pub from: u64,
    pub at: u64,
    pub accessed: PieceList,
    /// What couldn't be checked, and why. The reasons are the words of the recording format.
    pub unchecked: Vec<(&'static str, PieceList)>,
}

#[derive(Clone, Default, Debug)]
pub(crate) struct PieceList {
    pub tensors: Vec<usize>,
    /// Expert numbers, together with a tensor of their set.
    pub experts: Vec<(usize, Vec<u32>)>,
}

/// Consecutive pages that are cached in folios of the same size.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct PageRun {
    pub file: u32,
    pub first: u64,
    pub pages: u64,
    /// Folio order: a folio has `2^unit` pages.
    pub folio_order: u32,
}

impl Tensor {
    pub(crate) fn row_bytes(&self) -> u64 {
        self.size_bytes / self.shape[1..].iter().product::<u64>()
    }

    /// Size of one expert in a stacked tensor.
    pub(crate) fn slice_bytes(&self) -> u64 {
        self.size_bytes / u64::from(self.experts.unwrap_or(1))
    }
}

impl Event {
    /// Returns the line for the recording, without a line break.
    pub(crate) fn line(&self) -> String {
        match self {
            Event::Model(model) => model.line(),
            Event::ModelLoading { model, at } => {
                format!(r#"{{"model_loading":{model},"at":{at}}}"#)
            }
            Event::ModelLoaded { model, at } => {
                format!(r#"{{"model_loaded":{model},"at":{at}}}"#)
            }
            Event::ModelUnloaded { model, at } => format!(r#"{{"model_gone":{model},"at":{at}}}"#),
            Event::Graph(graph) => graph.line(),
            Event::LocationsFound(found) => format!(
                r#"{{"placed":{},"at":{},"tensors":{}}}"#,
                found.model,
                found.at,
                array(&found.tensors, |(tensor, location)| {
                    format!(r#"[{tensor},"{}"]"#, location.word())
                }),
            ),
            Event::Begin(begin) => format!(
                r#"{{"begin":{},"at":{},"list":{},"tokens":{},"outputs":{}}}"#,
                begin.call, begin.at, begin.graph, begin.tokens, begin.outputs,
            ),
            Event::End(end) => end.line(),
            Event::Ram(ram) => ram.line(),
            Event::Disk(disk) => disk.line(),
            Event::Accessed(window) => window.line(),
            Event::Counters {
                at,
                cpu_ns,
                read_bytes,
                swap_bytes,
            } => format!(
                r#"{{"alive":{at},"cpu":{cpu_ns},"read":{read_bytes},"swap":{swap_bytes}}}"#
            ),
            Event::Lost { source, count, at } => {
                format!(r#"{{"lost":"{source}","count":{count},"at":{at}}}"#)
            }
            Event::Source { source, state, at } => {
                format!(
                    r#"{{"source":"{source}","state":{},"at":{at}}}"#,
                    state_text(state)
                )
            }
            Event::TargetExited { at } => format!(r#"{{"ended":{at}}}"#),
            Event::Unknown(line) => (*line).to_owned(),
        }
    }
}

impl Location {
    fn word(self) -> &'static str {
        match self {
            Location::File => "file",
            Location::Repacked => "converted",
            Location::Copied => "copied",
            Location::Gpu => "gpu",
            Location::Unknown => "unknown",
        }
    }
}

impl Model {
    fn line(&self) -> String {
        let tensors = array(&self.tensors, |tensor| {
            format!(
                "[{},{},{},{},{},{}]",
                quoted(&tensor.name),
                tensor.type_number,
                array(&tensor.shape, u64::to_string),
                tensor.file,
                tensor.offset_bytes,
                tensor.size_bytes,
            )
        });
        let read_ahead = self.read_ahead_bytes;
        let read_ahead = read_ahead.map(|bytes| format!(r#""read_ahead":{bytes},"#));
        format!(
            r#"{{"model":{},"at":{},{}"name":{},"architecture":{},"experts_used":{},"value_experts_used":{},"files":{},"tensors":{tensors}}}"#,
            self.number,
            self.found_ns,
            read_ahead.unwrap_or_default(),
            quoted(self.name),
            quoted(self.architecture),
            array(&self.experts_used, u32::to_string),
            array(&self.value_experts_used, u32::to_string),
            array(&self.files, |(name, size)| format!(
                "[{},{size}]",
                quoted(name)
            )),
        )
    }
}

impl Graph {
    fn line(&self) -> String {
        let reads = array(&self.reads, |read| {
            let access = match read.access {
                Access::Whole => "whole",
                Access::Rows => "rows",
                Access::Experts => "experts",
            };
            format!(r#"[{},"{access}","{}"]"#, read.tensor, read.location.word())
        });
        // Any tensor of a set can stand for it. We write the last one, so that a reader that only
        // accepts the first one fails the tests.
        let sets = array(&self.selections, |set| {
            let tensor = set.tensors.last().copied().unwrap_or_default();
            format!("[{tensor},{}]", set.used_per_token)
        });
        let mut matched: Vec<usize> = self.reads.iter().map(|read| read.tensor).collect();
        matched.sort_unstable();
        matched.dedup();
        let cache = self
            .cache_bytes
            .map(|bytes| format!(r#","cache":{bytes}"#))
            .unwrap_or_default();
        format!(
            r#"{{"list":{},"model":{},"scheduler":{},"reads":{reads},"experts":{sets},"matched":{}{cache}}}"#,
            self.number,
            self.model,
            self.scheduler,
            matched.len(),
        )
    }
}

impl End {
    fn line(&self) -> String {
        let experts = array(&self.experts, |experts| {
            let numbers = array(&experts.experts, u32::to_string);
            match &experts.incomplete {
                None => numbers,
                Some(cause) => format!(r#"{{"seen":{numbers},{}}}"#, reason(cause)),
            }
        });
        let text = self
            .text
            .map(|text| format!(r#","text":{}"#, quoted(text)))
            .unwrap_or_default();
        format!(
            r#"{{"pass":{},"ns":{},"experts":{experts},"rows":{}{text}}}"#,
            self.call,
            self.ns,
            array(&self.rows, |(tensor, rows)| format!("[{tensor},{rows}]")),
        )
    }
}

impl RamSnapshot {
    fn line(&self) -> String {
        format!(
            r#"{{"ram":{},"at":{},"pages":{},"copies":{},"tables":{}}}"#,
            self.model,
            self.at,
            array(&self.pages, PageRun::text),
            array(&self.copies, |(tensor, start, end)| format!(
                "[{tensor},{start},{end}]"
            )),
            array(&self.tables, |(tensor, bytes)| format!(
                "[{tensor},{bytes}]"
            )),
        )
    }
}

impl DiskInterval {
    fn line(&self) -> String {
        let number = |key: &str, bytes: u64| match bytes {
            0 => String::new(),
            _ => format!(r#","{key}":{bytes}"#),
        };
        let list = |key: &str, list: String| match list.as_str() {
            "[]" => String::new(),
            _ => format!(r#","{key}":{list}"#),
        };
        format!(
            r#"{{"disk":{},"at":{},"model":{},"read":{},"gone":{},"tables":{}{}{}{}{}{}}}"#,
            array(&self.calls, u64::to_string),
            self.at,
            self.model,
            array(&self.read, PageRun::text),
            array(&self.evicted, PageRun::text),
            array(&self.tables, |(tensor, read, evicted)| format!(
                "[{tensor},{read},{evicted}]"
            )),
            list("direct", array(&self.direct, PageRun::text)),
            list(
                "direct_tables",
                array(&self.direct_tables, |(tensor, bytes)| format!(
                    "[{tensor},{bytes}]"
                ))
            ),
            number("again", self.reread_bytes),
            number("other", self.other_bytes),
            if self.uncertain {
                r#","uncertain":true"#
            } else {
                ""
            },
        )
    }
}

impl AccessedWindow {
    /// A window in which nothing was accessed.
    pub(crate) fn of(model: u32) -> AccessedWindow {
        AccessedWindow {
            model,
            from: 0,
            at: 0,
            accessed: PieceList::default(),
            unchecked: Vec::new(),
        }
    }

    fn line(&self) -> String {
        let experts = |pieces: &PieceList| {
            array(&pieces.experts, |(tensor, experts)| {
                format!("[{tensor},{}]", array(experts, u32::to_string))
            })
        };
        format!(
            r#"{{"accessed":{},"from":{},"at":{},"tensors":{},"experts":{},"unchecked":{}}}"#,
            self.model,
            self.from,
            self.at,
            array(&self.accessed.tensors, usize::to_string),
            experts(&self.accessed),
            array(&self.unchecked, |(reason, pieces)| format!(
                r#"["{reason}",{},{}]"#,
                array(&pieces.tensors, usize::to_string),
                experts(pieces),
            )),
        )
    }
}

impl PageRun {
    fn text(&self) -> String {
        format!(
            "[{},{},{},{}]",
            self.file, self.first, self.pages, self.folio_order
        )
    }
}

pub(crate) fn state_text(state: &ExpectedSourceState) -> String {
    match state {
        ExpectedSourceState::Working => r#""working""#.to_owned(),
        ExpectedSourceState::Off => r#""off""#.to_owned(),
        ExpectedSourceState::Unavailable(cause) => format!("{{{}}}", reason(cause)),
    }
}

/// JSON keys that describe why something is unknown.
fn reason(reason: &UnknownReason) -> String {
    let detail =
        |reason: &str, detail: &str| format!(r#""why":"{reason}","what":{}"#, quoted(detail));
    match reason {
        UnknownReason::NeedsRoot => r#""why":"needs_root""#.to_owned(),
        UnknownReason::KernelLacks(interface) => detail("kernel_lacks", interface),
        UnknownReason::KernelRejected(program) => detail("kernel_refused", program),
        UnknownReason::EngineLacks(function) => detail("engine_lacks", function),
        UnknownReason::UnknownLayout(check) => detail("unknown_layout", check),
        UnknownReason::UnsupportedEngine(why) => detail("unsupported_engine", why),
        UnknownReason::OtherFile(name) => detail("other_file", name),
        UnknownReason::NoFile => r#""why":"no_file""#.to_owned(),
        UnknownReason::BadFile(reason) => detail("bad_file", reason),
        UnknownReason::OnGpu => r#""why":"on_gpu""#.to_owned(),
        UnknownReason::LongPass { traced } => {
            format!(r#""why":"long_pass","followed":{traced}"#)
        }
        UnknownReason::Lost { events: records } => format!(r#""why":"lost","records":{records}"#),
        UnknownReason::NotEnded => r#""why":"not_ended""#.to_owned(),
        UnknownReason::RowsRevealText => r#""why":"rows_are_text""#.to_owned(),
        UnknownReason::Disabled => r#""why":"not_asked""#.to_owned(),
    }
}

fn array<T>(items: &[T], text: impl Fn(&T) -> String) -> String {
    format!("[{}]", items.iter().map(text).collect::<Vec<_>>().join(","))
}

/// Encodes a string as JSON.
fn quoted(text: &str) -> String {
    let mut quoted = String::from('"');
    for character in text.chars() {
        match character {
            '"' | '\\' => quoted.extend(['\\', character]),
            '\0'..='\x1f' => quoted.push_str(&format!("\\u{:04x}", u32::from(character))),
            _ => quoted.push(character),
        }
    }
    quoted.push('"');
    quoted
}
