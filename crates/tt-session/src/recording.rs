//! Observations as text, so that a session can be kept, sent and played again.
//!
//! # The form
//!
//! A recording is one JSON object on every line, in the order in which the session took them in.
//! The whole is compressed with zstd, or not at all. The first key of a line says what kind of line
//! it is. A reader skips kinds of line and keys that it does not know. A new meaning of an old key
//! raises the version, and so does a new word where one of a few is expected. So a recording can be
//! read for years, and with ordinary tools.
//!
//! Every key that is described here stands in every line of its kind, also with an empty list,
//! unless the text says that it can be missing. Only the first key has a fixed place. All numbers
//! are whole and none is negative.
//!
//! Sizes are in bytes. `at` is in nanoseconds since the recording began. A **tensor** is named by
//! its place in the list of its `model` line, the first being 0. A **run of pages** is `[file,
//! first page, number of pages, unit]`: files and pages count from 0, and the kernel keeps these
//! pages in units of 2 to the power of `unit` pages. A unit starts at a multiple of its size.
//!
//! ## The first line
//!
//! ```json
//! {"tensortop":1,"version":"0.1.0","date":"1970-01-01T00:00:00Z","made_up":true,"page":4096,
//!  "machine":{"kernel":"7.0.0","processor":"a name","memory":137438953472,"gpu":0},
//!  "target":{"program":"llama-server","pid":4711},
//!  "engine":{"name":"llama.cpp","version":"b13710","options":[["--threads","7"],["--api-key"]]},
//!  "sources":{"tensors":"working","experts":{"why":"on_gpu"},"ram":"working","disk":"working","touched":"off",
//!  "text":"working"}}
//! ```
//!
//! (On one line, like all others.) `tensortop` is the version of this form. `date`, `machine`,
//! `target` and `engine` can be missing. `made_up` stands only where nobody measured anything. An
//! option without a value stands alone in its list: the value was left out because it could be
//! private.
//!
//! A recording can go on with another engine. Some programs start one for every model and end it when
//! nobody has asked for some time. The part of each engine begins with such a line. Behind it all
//! numbers and times begin anew, and nothing holds any more that was said before.
//!
//! A **state of a source** is `"working"`, `"off"`, or a reason why it is missing. A source that is
//! not listed is off. A **reason** is an object with the key `why`:
//!
//! | `why` | other keys | Meaning |
//! |---|---|---|
//! | `needs_root` | | |
//! | `kernel_lacks` | `what` | the kernel has no such interface |
//! | `kernel_refused` | `what` | the kernel has this and refused it |
//! | `engine_lacks` | `what` | the engine has no such function |
//! | `unknown_layout` | `what` | the engine's structures failed this check |
//! | `other_file` | `what` | the engine reads the model from this file, which is not listed with it |
//! | `no_file` | | the engine computes a model that is in none of the files that were found |
//! | `bad_file` | `what` | the file of the model cannot be read, for this reason |
//! | `on_gpu` | | the GPU computes it |
//! | `long_pass` | `followed` | only the first so many tokens of a pass are followed |
//! | `lost` | `records` | so many records found no room |
//! | `not_ended` | | the pass still ran, or nobody saw its end |
//! | `rows_are_text` | | which rows were read is the text itself |
//! | `not_asked` | | the user has left it out |
//!
//! ## Models and work lists
//!
//! ```json
//! {"model":1,"at":0,"read_ahead":131072,"name":"Tiny","architecture":"llama","experts_used":[2],
//!  "value_experts_used":[],"files":[["tiny.gguf",73728]],
//!  "tensors":[["token_embd.weight",0,[64,128],0,4096,32768],["blk.0.ffn_gate_inp.weight",0,[64,4],0,36864,1024],
//!  ["blk.0.ffn_up_exps.weight",0,[64,32,4],0,37888,32768],["output_norm.weight",0,[64],0,70656,256]]}
//! {"list":7,"model":1,"scheduler":1,
//!  "reads":[[0,"rows","file"],[1,"whole","file"],[2,"experts","file"],[3,"whole","file"],[0,"whole","converted"]],
//!  "experts":[[2,2]],"matched":4,"cache":1048576}
//! {"model_gone":1,"at":20000000000}
//! {"model_loading":1,"at":48000000000}
//! {"model_loaded":1,"at":49500000000}
//! {"placed":1,"at":49600000000,"tensors":[[0,"file"],[0,"converted"],[1,"file"],[2,"file"],[3,"file"]]}
//! ```
//!
//! A `model` line stands before everything else that names the model, and says that the engine has
//! it. A tensor is `[name, number of its type, shape, file, offset in that file, size]`. The shape is
//! written as the file has it, the length of a row first. The tensors stand in the order of their
//! place in the files. `experts_used` says how many experts of a layer one token uses: one number
//! for all layers, one for each, or none when the file does not say it. `read_ahead` can be missing.
//! It says how many bytes the kernel reads at once where a page of these files is missing, as their
//! disk is set.
//!
//! The model is loaded then, unless a `model_loading` line follows. That one says that the engine
//! reads the model in, and `model_loaded` that this is done. A `begin` line says the same about the
//! model of its pass, so `model_loaded` can come late or be missing. `model_gone` says that the
//! engine has given back the memory of the model. A server does that when nobody has asked for some
//! time. When it loads the model again, that keeps its number, its lists and its passes. This holds
//! for the 16 models that went away last. Any other gets a new number and a `model` line.
//!
//! A `list` line stands before the first pass that uses this work list. `reads` has one entry
//! `[tensor, how, home]` for each tensor and each way in which a pass reads it, so a tensor can
//! stand there twice. How: `whole`, `rows` or `experts`. Home: `file`, `converted`, `copied`, `gpu`
//! or `unknown`. A tensor that is not listed is not read. `experts` has one entry for each set of
//! experts that a pass chooses from, in the order in which they are computed: one tensor of the
//! set, and how many of its experts one token uses, or 0 when nobody knows it. `matched` says
//! how many of the different tensors in `reads` have a record of the same name, type and size in the
//! file. One that is read in two ways counts once. `cache` is the size of the engine's memory of the
//! text, and can be missing.
//!
//! No number stands for two models or for two different lists. A list that comes again keeps its
//! number and needs no new line, also when the model was loaded again meanwhile. After each
//! `model_gone` and `model_loading`, nobody knows where the engine reads the model. The next lists
//! say it, new ones or those of the passes that begin.
//!
//! `placed` names a model that is loaded, and says where the engine keeps some of its tensors: one
//! entry `[tensor, home]` for each place. Somebody has seen that in the memory of an engine that has
//! computed nothing since. So nobody knows how these tensors are read, or whether they ever are. When a
//! list names one of them after the model was loaded, only the list counts, whichever line came first.
//! A later `placed` line replaces what an earlier one said of the same tensors.
//!
//! ## Passes
//!
//! ```json
//! {"begin":1842,"at":51234567890,"list":7,"tokens":1,"outputs":1}
//! {"pass":1842,"ns":398200000,"experts":[[1,3]],"rows":[[0,1]],"text":" and"}
//! {"begin":1843,"at":51640000000,"list":7,"tokens":2,"outputs":2}
//! {"pass":1843,"ns":401000000,"experts":[{"seen":[1],"why":"lost","records":1}],"rows":[[0,2]]}
//! ```
//!
//! The number counts all compute calls of the engine, for all schedulers together, so the numbers
//! of one scheduler grow. A pass has a `begin` line when it begins and a `pass` line when it ends,
//! so one that still runs is there too, and so is one whose end nobody saw. What a pass used is
//! known from its `pass` line. Without one, nobody knows how much of its list a pass has read.
//!
//! `experts` has one entry for each entry of the list's `experts`: the numbers of the experts that
//! were used, in ascending order. An empty list means that none was. When some are not known, those
//! that were `seen` stand beside the reason. `rows` has one entry `[tensor, number of rows]` for
//! each table that the list reads by row, and says how many rows were looked up. `text` holds the
//! words that went into the pass. It is somebody's text, so its source is off unless somebody asks
//! for it. Without this key the words are not known, also while the source works.
//!
//! ## Memory and disk
//!
//! ```json
//! {"ram":1,"at":0,"pages":[[0,0,1,2],[0,9,3,2]],"copies":[[0,0,32768]],"tables":[[0,16384]]}
//! {"disk":[1842],"at":51634000000,"model":1,"read":[[0,12,4,2]],"gone":[[0,9,3,2]],"tables":[[0,0,4096]],
//!  "again":8192,"other":12288}
//! {"disk":[],"at":51640000000,"model":1,"read":[[0,16,2,1]],"gone":[],"tables":[],"uncertain":true}
//! ```
//!
//! `ram` names a model and says everything of it that is in RAM at this moment: pages of its files,
//! bytes `[tensor, start, end]` of copies in ordinary memory, counted from the start of the tensor,
//! and bytes of tables. What is not listed is not in RAM. Until the first `ram` line of a model,
//! nobody knows what is, and a `disk` line does not change that. Copies are found through the work
//! lists and the `placed` lines. So when a `ram` line does not list a copy, it is not in RAM if such a
//! line had named it before. Otherwise nobody knows it until the next `ram` line. After a `model_gone`
//! or `model_loading` line nobody knows anything about copies, and the lines from before it do not
//! count here. Before a recorder looks, it ends the period. So all periods that led to this state have
//! their `disk` lines before the `ram` line.
//!
//! Which rows of a table were read is the text itself, and so is which of its bytes are in RAM. A
//! **table** is a tensor that a `list` line before reads by row, or whose name says that engines do,
//! like `token_embd.weight`. As long as no `list` line has named a tensor, nobody knows how it is read.
//! So it could be a table, unless it is a stack of experts. Of a copy of one that is or could be a table
//! only the number of bytes in RAM is told, as if they lay at its start. So about some of its rows
//! nobody knows it, unless all of the copy is in RAM or nothing of it.
//!
//! `disk` tells what the page cache did during a period that ended at `at`. The period belongs to
//! all passes that are named, or lies between two passes when none is. `read` are pages that were
//! added, `gone` pages whose removal was the last thing that happened to them; a page can be in
//! both. After the period, a page that is in `read` and not in `gone` is in RAM, and one that is in
//! `gone` is not. `"uncertain":true` says that some of it may have been read for something else: for
//! another program, or for a pass that has no line here, because its records were lost or its list
//! fits no model.
//!
//! Two numbers can stand behind the lists. `again` is what was read of the model on top of them: pages
//! that came, were dropped, and came again within the period. The lists name such a page once, so
//! nobody knows which ones these are. What a pass read of the model is the sum of the pages in
//! `read`, the bytes read of `tables`, and `again`. `other` is what the engine itself read meanwhile
//! that was not from the files of a model: from swap, or from another file. It is no part of that
//! sum. When a period has lines for several models, each of them says it. A number that is missing
//! is 0.
//!
//! Every period of a pass has a line, also one in which nothing happened: without a line, nobody
//! knows what the pass read. A long pass has several. The start of a pass ends the period before
//! it, so the line of that period usually stands behind the `begin` line of the next pass. The
//! periods of one model follow each other, so their `at` never goes back. One period names at most
//! 1,000 passes.
//!
//! For the same reason pages that lie wholly in a table never stand in one of these lines, and neither
//! do those of a tensor that could be one. `tables` counts the bytes in the pages that are left out.
//! (The first and the last page of a table often hold bytes of a neighbour as well. Such
//! a page stands in the lists, and does not count here.) In a `ram` line an entry is `[tensor, bytes
//! in RAM]`, and in a `disk` line `[tensor, bytes read, bytes gone]`: what was in RAM before, plus the
//! bytes read, less the bytes gone, is in RAM afterwards. So a page that was dropped and read again
//! within a period counts in both numbers.
//!
//! For which tensors the pages are only counted is decided by each `ram` line, from the `list` lines
//! before it, and holds until the next `ram` line. A `list` line in between changes nothing. So a
//! `disk` line that lists pages of a tensor which the last `ram` line only counted is wrong. How much
//! of such a tensor is in RAM follows from its first and its last page and the sum of the others.
//! About a part of it nobody knows it, unless all of the others are in RAM or none of them.
//!
//! ## The rest
//!
//! ```json
//! {"alive":51634767890,"cpu":2710000000,"read":104857600,"swap":0}
//! {"lost":"disk","count":3,"at":51700000000}
//! {"source":"experts","state":{"why":"engine_lacks","what":"ggml_compute_forward_get_rows"},"at":51800000000}
//! {"ended":99500000000}
//! ```
//!
//! `alive` comes once a second with the counters of the target since its start: nanoseconds of
//! processor time, bytes that it had read from any disk, bytes that are swapped out. `lost` says
//! how many observations of a source are missing. `source` says that the state of a source changed.
//! `ended` says that the target is gone.

mod from_line;
mod json;
mod reader;
mod to_line;
mod writer;

pub use from_line::from_line;
pub use reader::{ReadError, Reader};
pub use to_line::to_line;
pub use writer::Writer;

/// The version of the form that this crate writes, and the only one that it reads.
pub const VERSION: u64 = 1;

/// Why a line could not be read: a sentence that goes on after "line 12: ".
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct LineError(String);

impl std::fmt::Display for LineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for LineError {}
