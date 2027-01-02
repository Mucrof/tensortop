//! Recordings: observations as text, so that a session can be stored, shared and replayed.
//!
//! # Format
//!
//! A recording contains one JSON object per line, in the order in which the session received the
//! observations. The file is compressed with zstd or not compressed at all. The first key of a line
//! determines its kind. Readers skip unknown kinds of lines and unknown keys. The format version is
//! increased when the meaning of a key changes, and when a key that only allows certain values gets
//! a new one. This keeps recordings readable for years, even with standard tools such as `zstd` and
//! `jq`.
//!
//! All keys described here are present in every line of their kind, even if a list is empty, unless
//! they are marked as optional. Only the first key has a fixed position. All numbers are
//! non-negative integers.
//!
//! Sizes are in bytes. `at` is the time in nanoseconds since the start of the recording. A
//! **tensor** is identified by its index in the list of its `model` line, starting at 0. A **page
//! run** is `[file, first page, number of pages, unit]`. Files and pages are numbered from 0.
//! `unit` is the folio order: these pages are cached in folios of `2^unit` pages, and a folio
//! starts at a multiple of its size.
//!
//! ## Start line
//!
//! ```json
//! {"tensortop":4,"version":"0.1.0","date":"1970-01-01T00:00:00Z","made_up":true,"page":4096,
//!  "machine":{"kernel":"7.0.0","processor":"a name","memory":137438953472,"gpu":0},
//!  "target":{"program":"llama-server","pid":4711},
//!  "engine":{"name":"llama.cpp","version":"b13710","options":[["--threads","7"],["--api-key"]]},
//!  "sources":{"tensors":"working","experts":{"why":"on_gpu"},"encoders":"working",
//!  "ram":"working","disk":"working","accessed":"working","text":"working"}}
//! ```
//!
//! (Long lines are wrapped in this description. In a file, each of them is a single line.)
//! `tensortop` is the format version. Up to version 3, a recording doesn't have the source
//! `encoders`, so the passes of encoders for images and audio are missing. In version 2, every `pass`
//! line has the key `ns`, and the time is too short if the engine used a GPU. Version 1 also doesn't
//! have the reason `unsupported_engine`, its source `accessed` is named `touched` and always off, and
//! `other` in a `disk` line includes direct I/O. `date`, `machine`, `target` and `engine` are
//! optional. `made_up` is only present if the data is synthetic and not a measurement. An option is
//! listed without a value if it has none, or if the value was left out because it could be private.
//!
//! A recording can contain several engines, because some programs start a separate engine for each
//! model and stop it after some time without requests. The part of each engine begins with a start
//! line, which resets everything: numbers and times start from the beginning, and earlier lines no
//! longer apply.
//!
//! The **state of a source** is `"working"`, `"off"`, or the reason why it's unavailable. Sources
//! that aren't listed are off. A **reason** is an object with the key `why`. The key `what` names
//! the feature, function, check or file, or contains the error message.
//!
//! | `why` | other keys | Meaning |
//! |---|---|---|
//! | `needs_root` | | requires root |
//! | `kernel_lacks` | `what` | the kernel doesn't have this feature |
//! | `kernel_refused` | `what` | the kernel has this feature but refused access to it |
//! | `engine_lacks` | `what` | the engine doesn't have this function |
//! | `unknown_layout` | `what` | the layout of the engine's structs failed this check |
//! | `unsupported_engine` | `what` | the passes of this engine can't be traced, for this reason |
//! | `other_file` | `what` | the engine loaded the model from this file, which isn't listed |
//! | `no_file` | | the engine runs a model that isn't in any of the files that were found |
//! | `bad_file` | `what` | the model file can't be read, or its tensors differ from those in the engine |
//! | `on_gpu` | | computed on the GPU |
//! | `long_pass` | `followed` | only the first `followed` tokens of a pass are traced |
//! | `lost` | `records` | this many events were dropped because the buffer was full |
//! | `not_ended` | | the pass was still running, or its end was missed |
//! | `rows_are_text` | | the row numbers would reveal the text |
//! | `not_asked` | | disabled by the user |
//!
//! ## Models and compute graphs
//!
//! ```json
//! {"model":1,"at":0,"read_ahead":131072,"name":"Tiny","architecture":"llama","experts_used":[2],
//!  "value_experts_used":[],"files":[["tiny.gguf",73728]],
//!  "tensors":[["token_embd.weight",0,[64,128],0,4096,32768],["blk.0.ffn_gate_inp.weight",0,[64,4],0,36864,1024],
//!  ["blk.0.ffn_up_exps.weight",0,[64,32,4],0,37888,32768],["output_norm.weight",0,[64],0,70656,256]]}
//! {"list":7,"model":1,"scheduler":1,
//!  "reads":[[0,"rows","file"],[1,"whole","file"],[2,"experts","file"],[3,"whole","file"],[0,"whole","converted"]],
//!  "experts":[[2,2]],"matched":4,"cache":1048576}
//! {"list":8,"model":1,"scheduler":2,"reads":[[0,"rows","file"],[2,"experts","copied"]],"experts":[[2,2]],
//!  "matched":2,"expert_cache":true,"ends_on_gpu":true,"logits":false}
//! {"model_gone":1,"at":20000000000}
//! {"model_loading":1,"at":48000000000}
//! {"model_loaded":1,"at":49500000000}
//! {"placed":1,"at":49600000000,"tensors":[[0,"file"],[0,"converted"],[1,"file"],[2,"file"],[3,"file"]]}
//! ```
//!
//! A `model` line comes before all other lines that refer to the model, and means that the engine
//! has it. A file is `[name, size]`. If the model is inside a llamafile, this is `[name, end, start]`
//! instead: where the model ends in the llamafile, and where it begins. Offsets and page numbers
//! always count from the start of the file on disk.
//! A tensor is `[name, ggml type number, shape, file, offset in that file, size]`. The
//! shape has the same order as in the file, with the length of a row first. The tensors are sorted
//! by their position in the files. `experts_used` is the number of experts of a layer that one
//! token uses: a single number for all layers, one number per layer, or an empty list if the file
//! doesn't specify it. `value_experts_used` is the same for models with experts in the attention
//! values. `read_ahead` is optional. It's the number of bytes that the kernel reads at once if a
//! page of these files is missing, which is a setting of the disk.
//!
//! The model counts as loaded unless a `model_loading` line follows. `model_loading` means that the
//! engine has started to load the model, and `model_loaded` that it's done. A `begin` line implies
//! that the model of the pass is loaded, so `model_loaded` can come late or be missing. It can also
//! come without a `model_loading` line, if it only turned out later that the engine was still
//! loading the model.
//! `model_gone` means that the engine has unloaded the model, which a server does after some time
//! without requests. If it loads the model again, the model keeps its number, its graphs and its
//! passes. This only applies to the last 16 models that were unloaded. Any other model gets a new
//! number and a new `model` line.
//!
//! A `list` line contains a compute graph and comes before the first pass that uses it. `scheduler`
//! identifies the llama.cpp context that computes it. `reads` has one entry `[tensor, how, home]`
//! for each tensor and each way in which a pass reads it, so a tensor can be listed twice. `how` is
//! `whole`, `rows` or `experts`. `home` is the location: `file`, `converted` (repacked), `copied`,
//! `gpu` or `unknown`. Tensors that aren't listed aren't read. `experts` has one entry for each
//! expert set that a pass chooses from, in the order in which they are computed. The entry contains
//! one tensor of the set and the number of experts that one token uses, or 0 if that's unknown.
//! `matched` is the number of distinct tensors in `reads` that the file contains with the same
//! name, type and size. A tensor that is read in two ways counts once. `cache` is the size of the
//! KV cache and is optional. `"expert_cache":true` means that the engine computes with copies of
//! the experts in its expert cache, for example on a GPU. `home` is then the location from which it
//! fills this cache. `"ends_on_gpu":true` means that a GPU computes the last operation, or another
//! device that isn't the CPU. A pass can then take long without using the CPU. `"logits":false`
//! means that the graph computes something else than logits, such as an embedding. Its passes then
//! don't generate text, even if they have a single token.
//!
//! A number never refers to two different models or graphs. A graph that is used again keeps its
//! number and doesn't need another line, even if the model was reloaded in between. After each
//! `model_gone` and `model_loading` line, the tensor locations are unknown until the next graphs
//! show them. These can be new graphs or those of the passes that begin.
//!
//! A `placed` line contains tensor locations of a loaded model, with one entry `[tensor, home]` per
//! location. They were found by searching the memory of an engine that hasn't run a pass since the
//! load, so it's unknown how these tensors are read, or whether they are read at all. Once a graph
//! has named one of them after the load, only the location in the graph counts, no matter which
//! line came first. A later `placed` line replaces the entries of an earlier one for the same
//! tensors.
//!
//! ## Passes
//!
//! ```json
//! {"begin":1842,"at":51234567890,"list":7,"tokens":1,"outputs":1}
//! {"pass":1842,"ns":398200000,"experts":[[1,3]],"rows":[[0,1]],"text":" and"}
//! {"begin":1843,"at":51640000000,"list":7,"tokens":2,"outputs":2}
//! {"pass":1843,"ns":401000000,"experts":[{"seen":[1],"why":"lost","records":1}],"rows":[[0,2]]}
//! {"begin":1844,"at":52050000000,"list":8,"tokens":1,"outputs":1}
//! {"pass":1844,"ns":42000000,"experts":[[1,3]],"cached":["3"],"rows":[[0,1]]}
//! ```
//!
//! Passes are numbered by compute call. All contexts of the engine share one counter, so the
//! numbers of a single context are ascending but can have gaps. A pass has a `begin` line when it
//! starts and a `pass` line when it ends, so the recording also contains passes that are still
//! running or whose end was missed. The `pass` line contains what the pass used. Without it, it's
//! unknown how much of its graph was computed.
//!
//! `tokens` is the number of input tokens, and `outputs` how many of them request logits. A model
//! with the architecture `clip` encodes images and audio, or generates audio. Most of its passes have
//! no tokens. In any other model, a compute call without tokens only prepares the next pass, for
//! example with the encoder of a draft model, and is a part of that pass. Its graph has a different
//! `scheduler` number than the passes, even if the engine computes both in the same context.
//!
//! `ns` is the time that the pass took. The key is missing if that's unknown: a GPU can still be
//! computing when the engine starts the next pass, for example during a long prompt, and the first
//! pass can end before the recorder is able to detect that.
//!
//! `experts` has one entry for each entry in `experts` of the graph: the numbers of the experts
//! that were used, in ascending order. An empty list means that none was used. If some are unknown,
//! the entry is the reason instead, together with the experts that were `seen`.
//!
//! `cached` is optional and also has one entry for each of these expert sets: a hexadecimal number
//! in which bit N is set if expert N was in the engine's expert cache when the engine looked up the
//! experts of this pass, or `null` if it doesn't use the cache for this set. If the pass used an
//! expert whose bit isn't set, the engine uploaded that expert from main memory or computed it on the
//! CPU. The cache doesn't contain biases. If the key is missing and the graph has
//! `"expert_cache":true`, it's unknown which experts were in the cache.
//!
//! `rows` has one entry `[tensor, number of rows]` for each embedding table that the graph reads by
//! row, with the number of rows that were looked up. `text` is the text of the tokens in the pass.
//! Its source is off by default, because the text can be private. If the key is missing, the text
//! is unknown, which can happen even if the source works.
//!
//! ## Memory and disk
//!
//! ```json
//! {"ram":1,"at":0,"pages":[[0,0,1,2],[0,9,3,2]],"copies":[[0,0,32768]],"tables":[[0,16384]]}
//! {"disk":[1842],"at":51634000000,"model":1,"read":[[0,12,4,2]],"gone":[[0,9,3,2]],"tables":[[0,0,4096]],
//!  "again":8192,"other":12288}
//! {"disk":[],"at":51640000000,"model":1,"read":[[0,16,2,1]],"gone":[],"tables":[],"uncertain":true}
//! {"disk":[],"at":51650000000,"model":1,"read":[],"gone":[],"tables":[],"direct":[[0,9,3,0]],
//!  "direct_tables":[[0,8192]]}
//! ```
//!
//! A `ram` line is a snapshot of everything of a model that is in RAM: pages of its files, byte
//! ranges `[tensor, start, end]` of copies in anonymous memory, relative to the start of the
//! tensor, and sizes for embedding tables. Whatever isn't listed is not in RAM. Before the first
//! `ram` line of a model, it's unknown what is in RAM, and a `disk` line doesn't change that.
//! Copies are only known from `list` and `placed` lines. If a copy isn't listed, it's only known to
//! be missing from RAM if such a line has named it before. Otherwise that's unknown until the next
//! `ram` line. After a `model_gone` or `model_loading` line, nothing is known about copies, and
//! earlier lines that named them no longer count. A recorder ends the current interval before it
//! takes a snapshot, so the `disk` lines of all intervals that led to this state come before the
//! `ram` line.
//!
//! The rows that a pass reads from an embedding table would reveal the text, and so would the parts
//! of the table that are in RAM. In the following, a **table** is a tensor that an earlier `list`
//! line reads by row, or whose name implies it, such as `token_embd.weight`. As long as no `list`
//! line has named a tensor, it's unknown how it's read, so it could be a table unless it's a
//! stacked expert tensor. For a copy of a tensor that is or could be a table, only the number of
//! bytes in RAM is recorded, as a range that starts at 0. How much of a part of such a copy is in
//! RAM is therefore unknown, unless all or none of the copy is.
//!
//! A `disk` line contains the page cache activity during an interval that ended at `at`. The
//! interval belongs to all passes that are listed, or to the time between two passes if there are
//! none. `read` contains the pages that were added to the page cache, and `gone` the pages whose
//! last event was an eviction. A page can be in both. After the interval, a page is in RAM if it's
//! in `read` but not in `gone`, and not in RAM if it's in `gone`. `"uncertain":true` means that
//! some of the data may have been read for something else: by another process, or by a pass that
//! isn't in the recording because its events were lost or its graph doesn't match any model. It's
//! also set if the files are on ZFS, because a page can then come from ZFS's own cache instead of
//! the disk.
//!
//! `direct` and `direct_tables` are missing if they are empty. `direct` contains the pages that were
//! read with direct I/O. It bypasses the page cache, so it doesn't change what is in RAM, and `unit`
//! is 0. A page that is in `read` isn't listed here again.
//!
//! Two numbers can follow the lists. They are 0 if missing. `again` is the size of the pages that
//! were read more than once within the interval, counting every read after the first. The lists
//! contain such a page only once, so it's unknown which pages these were. What a pass read of the
//! model is the sum of the pages in `read` and `direct`, the bytes read in `tables` and
//! `direct_tables`, and `again`. `other` is the number of bytes that the engine itself read from
//! other places during the interval, such as swap or another file. It isn't part of that sum. If an
//! interval has lines for several models, `other` is repeated in each of them. If one of the models
//! is on ZFS, `other` is unknown and missing, because the kernel counts reads from ZFS twice.
//!
//! Every interval of a pass has a line, even if nothing happened. Without one, it's unknown what
//! the pass read. A long pass has several intervals. The start of a pass ends the previous
//! interval, so the line of that interval usually comes after the `begin` line of the next pass.
//! The intervals of a model are in chronological order, so `at` never decreases. An interval has at
//! most 1,000 passes.
//!
//! Pages that are entirely inside a tensor that is or could be a table are never listed in these
//! lines, because they would reveal the text as well. `tables` contains their total size instead.
//! The first and the last page of a table often contain bytes of a neighboring tensor. Such a page
//! is listed and doesn't count here. In a `ram` line, an entry is `[tensor, bytes in RAM]`. In a
//! `disk` line, it's `[tensor, bytes read, bytes evicted]`: the bytes in RAM before the interval,
//! plus the bytes read, minus the bytes evicted, are the bytes in RAM after it. A page that was
//! evicted and read again within an interval counts in both numbers. In `direct_tables`, an entry is
//! `[tensor, bytes read with direct I/O]`.
//!
//! Each `ram` line determines for which tensors only the total size is recorded, based on the
//! `list` lines before it. This holds until the next `ram` line, even if there is another `list`
//! line in between. A `disk` line is invalid if it lists pages of a tensor for which the last `ram`
//! line only recorded the total. How much of such a tensor is in RAM follows from its first and
//! last page and the total of the others. For a part of it that's unknown, unless all or none of
//! the others are in RAM.
//!
//! ## Accessed tensors and experts
//!
//! ```json
//! {"accessed":1,"from":51700000000,"at":51950000000,"tensors":[1],"experts":[[2,[0,3]]],
//!  "unchecked":[["rows_are_text",[0],[]],["shared",[3],[]],["changed",[],[[2,[1]]]]]}
//! ```
//!
//! An `accessed` line shows what the CPU accessed between `from` and `at`, according to the
//! accessed bits in the engine's page tables. It's only written for a loaded model, and only if the
//! user has enabled this source. A window has nothing to do with passes: it can contain several of
//! them or a part of one. If it began before the last `model_loaded` line of the model, it doesn't
//! show what the engine uses, because llama.cpp reads a tensor to repack it.
//!
//! Each tensor and each expert is checked with a single page of the file. `tensors` and `experts`
//! list those that were accessed. An entry `[tensor, expert numbers]` contains one tensor of the
//! expert set and stands for all of them, because an expert is only checked in one tensor of its
//! set. `unchecked` lists those for which it's unknown whether they were accessed, with one entry
//! `[reason, tensors, experts]` per reason:
//!
//! | reason | Meaning |
//! |---|---|
//! | `rows_are_text` | an embedding table, whose accessed pages would reveal the text |
//! | `removed` | the kernel unmapped the page between `from` and `at`, for example to evict or move it. No access was seen, but one just before that may be missing |
//! | `shared` | the page table entry was accessed, but it also covers other tensors or experts |
//! | `changed` | the accessed bit is set, but maybe not by an access between `from` and `at`: the page was mapped or moved in that time, or the bit was set before |
//! | `not_mapped` | the engine hasn't mapped this part of the file, so it may use a copy |
//!
//! No access was seen to anything that isn't listed. It may have been used nevertheless: the engine
//! can read a copy, and the CPU doesn't set the accessed bit while it still has the page table
//! entry in its TLB.
//!
//! ## Other lines
//!
//! ```json
//! {"alive":51634767890,"cpu":2710000000,"read":104857600,"swap":0}
//! {"lost":"disk","count":3,"at":51700000000}
//! {"source":"experts","state":{"why":"engine_lacks","what":"ggml_compute_forward_get_rows"},"at":51800000000}
//! {"ended":99500000000}
//! ```
//!
//! `alive` contains the counters of the process since it started: CPU time in nanoseconds, bytes
//! read from any disk, and bytes that are swapped out. There is one line per second. `lost` is the
//! number of observations of a source that are missing. `source` reports a new state of a source.
//! `ended` means that the process has exited.

mod from_line;
mod json;
mod reader;
mod to_line;
mod writer;

pub use from_line::from_line;
pub use reader::{ReadError, Reader};
pub use to_line::to_line;
pub use writer::Writer;

/// Version of the format that this crate writes. It can also read all earlier ones.
pub const VERSION: u64 = 4;

/// Error for a line that can't be read. The message is lowercase and has no full stop, because
/// callers print it after "line 12: ".
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct LineError(String);

impl std::fmt::Display for LineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for LineError {}
