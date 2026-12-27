//! Events of a synthetic recording, and the JSON line for each of them.

use crate::{MadeState, Why};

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
    ModelGone {
        model: u32,
        at: u64,
    },
    List(List),
    Placed(Placed),
    Begin(Begin),
    End(End),
    Ram(Ram),
    Disk(Disk),
    Alive {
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
        state: MadeState,
        at: u64,
    },
    TargetGone {
        at: u64,
    },
    /// A line of a type that the reader doesn't know.
    Strange(&'static str),
}

#[derive(Clone, Debug)]
pub(crate) struct Model {
    pub number: u32,
    pub at: u64,
    pub name: &'static str,
    pub architecture: &'static str,
    pub experts_used: Vec<u32>,
    pub value_experts_used: Vec<u32>,
    pub read_ahead_bytes: Option<u64>,
    /// File names and sizes.
    pub files: Vec<(&'static str, u64)>,
    pub tensors: Vec<Tensor>,
    /// The main scheduler of the model. Another one that reads the same file belongs to a helper,
    /// such as an MTP head.
    pub scheduler: u32,
    /// Changes of the main scheduler: from this call on, the passes of this scheduler count.
    pub later: Vec<(u64, u32)>,
    /// Set for a draft model, which proposes tokens for another model.
    pub helps: bool,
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
pub(crate) enum How {
    Whole,
    Rows,
    Experts,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Home {
    File,
    Converted,
    Copied,
    Gpu,
    Unknown,
}

#[derive(Clone, Debug)]
pub(crate) struct List {
    pub number: u32,
    pub model: u32,
    pub scheduler: u32,
    pub reads: Vec<Read>,
    pub sets: Vec<Set>,
    pub cache_bytes: Option<u64>,
}

/// Tensor locations that were found by scanning the engine's memory.
#[derive(Clone, Debug)]
pub(crate) struct Placed {
    pub model: u32,
    pub at: u64,
    pub tensors: Vec<(usize, Home)>,
}

/// How and from where a pass reads a tensor, which is given by its index in the model.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Read {
    pub tensor: usize,
    pub how: How,
    pub home: Home,
}

/// Experts that are selected together: the same expert numbers apply to all of these tensors.
#[derive(Clone, Debug)]
pub(crate) struct Set {
    pub tensors: Vec<usize>,
    /// Number of experts that a token uses. 0 if unknown.
    pub used_per_token: u32,
}

#[derive(Clone, Debug)]
pub(crate) struct Begin {
    pub call: u64,
    pub at: u64,
    pub list: u32,
    pub tokens: u32,
    pub outputs: u32,
}

/// The end of a pass.
#[derive(Clone, Debug)]
pub(crate) struct End {
    pub call: u64,
    pub ns: u64,
    /// One entry per expert set of the graph.
    pub experts: Vec<Chosen>,
    /// Embedding tables, and the number of rows that were looked up in each.
    pub rows: Vec<(usize, u64)>,
    pub text: Option<&'static str>,
}

/// The experts of one set that a pass used.
#[derive(Clone, Debug)]
pub(crate) struct Chosen {
    pub seen: Vec<u32>,
    /// Why other experts may have been used as well. None if `seen` is complete.
    pub missing: Option<Why>,
}

#[derive(Clone, Debug)]
pub(crate) struct Ram {
    pub model: u32,
    pub at: u64,
    pub pages: Vec<Run>,
    /// Tensors, and the byte range of their copy that is in RAM. The end is exclusive.
    pub copies: Vec<(usize, u64, u64)>,
    /// Tensors whose pages aren't listed, and how many bytes of those pages are in RAM.
    pub tables: Vec<(usize, u64)>,
}

/// Pages that were read from disk or evicted during one interval.
#[derive(Clone, Debug)]
pub(crate) struct Disk {
    pub calls: Vec<u64>,
    /// End of the interval.
    pub at: u64,
    pub model: u32,
    pub read: Vec<Run>,
    pub gone: Vec<Run>,
    /// Tensors whose pages aren't listed, and how many bytes of those pages were read and evicted.
    pub tables: Vec<(usize, u64, u64)>,
    /// Bytes of the model that were read in addition to these, because they were evicted and read
    /// again.
    pub again_bytes: u64,
    /// What the engine itself read from elsewhere, such as another file.
    pub other_bytes: u64,
    pub uncertain: bool,
}

/// Consecutive pages that are cached in folios of the same size.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Run {
    pub file: u32,
    pub first: u64,
    pub pages: u64,
    /// Folio order: a folio has `2^unit` pages.
    pub unit: u32,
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
            Event::ModelGone { model, at } => format!(r#"{{"model_gone":{model},"at":{at}}}"#),
            Event::List(list) => list.line(),
            Event::Placed(placed) => format!(
                r#"{{"placed":{},"at":{},"tensors":{}}}"#,
                placed.model,
                placed.at,
                list(&placed.tensors, |(tensor, home)| {
                    format!(r#"[{tensor},"{}"]"#, home.word())
                }),
            ),
            Event::Begin(begin) => format!(
                r#"{{"begin":{},"at":{},"list":{},"tokens":{},"outputs":{}}}"#,
                begin.call, begin.at, begin.list, begin.tokens, begin.outputs,
            ),
            Event::End(end) => end.line(),
            Event::Ram(ram) => ram.line(),
            Event::Disk(disk) => disk.line(),
            Event::Alive {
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
            Event::TargetGone { at } => format!(r#"{{"ended":{at}}}"#),
            Event::Strange(line) => (*line).to_owned(),
        }
    }
}

impl Home {
    fn word(self) -> &'static str {
        match self {
            Home::File => "file",
            Home::Converted => "converted",
            Home::Copied => "copied",
            Home::Gpu => "gpu",
            Home::Unknown => "unknown",
        }
    }
}

impl Model {
    fn line(&self) -> String {
        let tensors = list(&self.tensors, |tensor| {
            format!(
                "[{},{},{},{},{},{}]",
                quoted(&tensor.name),
                tensor.type_number,
                list(&tensor.shape, u64::to_string),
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
            self.at,
            read_ahead.unwrap_or_default(),
            quoted(self.name),
            quoted(self.architecture),
            list(&self.experts_used, u32::to_string),
            list(&self.value_experts_used, u32::to_string),
            list(&self.files, |(name, size)| format!(
                "[{},{size}]",
                quoted(name)
            )),
        )
    }
}

impl List {
    fn line(&self) -> String {
        let reads = list(&self.reads, |read| {
            let how = match read.how {
                How::Whole => "whole",
                How::Rows => "rows",
                How::Experts => "experts",
            };
            format!(r#"[{},"{how}","{}"]"#, read.tensor, read.home.word())
        });
        // Any tensor of a set can stand for it. We write the last one, so that a reader that only
        // accepts the first one fails the tests.
        let sets = list(&self.sets, |set| {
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
        let experts = list(&self.experts, |chosen| {
            let numbers = list(&chosen.seen, u32::to_string);
            match &chosen.missing {
                None => numbers,
                Some(why) => format!(r#"{{"seen":{numbers},{}}}"#, reason(why)),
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
            list(&self.rows, |(tensor, rows)| format!("[{tensor},{rows}]")),
        )
    }
}

impl Ram {
    fn line(&self) -> String {
        format!(
            r#"{{"ram":{},"at":{},"pages":{},"copies":{},"tables":{}}}"#,
            self.model,
            self.at,
            list(&self.pages, Run::text),
            list(&self.copies, |(tensor, start, end)| format!(
                "[{tensor},{start},{end}]"
            )),
            list(&self.tables, |(tensor, bytes)| format!(
                "[{tensor},{bytes}]"
            )),
        )
    }
}

impl Disk {
    fn line(&self) -> String {
        let number = |key: &str, bytes: u64| match bytes {
            0 => String::new(),
            _ => format!(r#","{key}":{bytes}"#),
        };
        format!(
            r#"{{"disk":{},"at":{},"model":{},"read":{},"gone":{},"tables":{}{}{}{}}}"#,
            list(&self.calls, u64::to_string),
            self.at,
            self.model,
            list(&self.read, Run::text),
            list(&self.gone, Run::text),
            list(&self.tables, |(tensor, read, gone)| format!(
                "[{tensor},{read},{gone}]"
            )),
            number("again", self.again_bytes),
            number("other", self.other_bytes),
            if self.uncertain {
                r#","uncertain":true"#
            } else {
                ""
            },
        )
    }
}

impl Run {
    fn text(&self) -> String {
        format!(
            "[{},{},{},{}]",
            self.file, self.first, self.pages, self.unit
        )
    }
}

pub(crate) fn state_text(state: &MadeState) -> String {
    match state {
        MadeState::Working => r#""working""#.to_owned(),
        MadeState::Off => r#""off""#.to_owned(),
        MadeState::Missing(why) => format!("{{{}}}", reason(why)),
    }
}

/// JSON keys that describe why something is unknown.
fn reason(why: &Why) -> String {
    let what = |why: &str, what: &str| format!(r#""why":"{why}","what":{}"#, quoted(what));
    match why {
        Why::NeedsRoot => r#""why":"needs_root""#.to_owned(),
        Why::KernelLacks(interface) => what("kernel_lacks", interface),
        Why::KernelRefused(program) => what("kernel_refused", program),
        Why::EngineLacks(function) => what("engine_lacks", function),
        Why::UnknownLayout(check) => what("unknown_layout", check),
        Why::OtherFile(name) => what("other_file", name),
        Why::NoFile => r#""why":"no_file""#.to_owned(),
        Why::BadFile(why) => what("bad_file", why),
        Why::OnGpu => r#""why":"on_gpu""#.to_owned(),
        Why::LongPass { followed } => format!(r#""why":"long_pass","followed":{followed}"#),
        Why::Lost { records } => format!(r#""why":"lost","records":{records}"#),
        Why::NotEnded => r#""why":"not_ended""#.to_owned(),
        Why::RowsAreText => r#""why":"rows_are_text""#.to_owned(),
        Why::NotAsked => r#""why":"not_asked""#.to_owned(),
    }
}

fn list<T>(items: &[T], text: impl Fn(&T) -> String) -> String {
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
