//! Copies compute graphs out of the engine's memory and determines which weights a pass reads, and
//! how.
//!
//! The engine keeps computing in the meantime. The `ggml_tensor` structs of a graph are allocated
//! one after the other, so we can copy them with a single read. Most structs outside of that block
//! belong to the model or the KV cache. They are the same in every graph, so each of them is only
//! evaluated once. For later graphs, it's enough to check that they haven't changed.
//!
//! With a GPU, some operations need data from the memory of another device. The scheduler copies
//! it, and the operation refers to the copy, whose name is `BACKEND#NAME OF THE ORIGINAL#NUMBER`.
//! The structs of the copies are overwritten for every new graph, so they are read again each time.
//! ENGINE(llama.cpp b13710): ggml/src/ggml-backend.cpp ggml_backend_sched_split_graph
//!
//! llama.cpp can also multiply matrices from its expert cache, see [`expert_cache`].

use std::{
    collections::{BTreeMap, HashMap},
    hash::{BuildHasherDefault, Hasher},
    io,
};

use tt_model::is_token_table;
use tt_session::Access;

use crate::{
    buffer::{Buffer, BufferData, Memory},
    expert_cache,
    ggml::{Layout, TYPE_I32, USAGE_WEIGHTS, Variant},
    memory::{Address, MemoryRange, Process},
    raw_struct::{RawStruct, RawTensor, Weight, to_u32},
};

/// The inputs of a graph are allocated right before its nodes. Leafs at most this far before a node
/// are taken for inputs and copied together with the nodes.
const INPUTS_BYTES: u64 = 64 << 10;
/// Structs that are closer together than this are read in one piece, including the gap between
/// them. The gap is always mapped, because it is smaller than a page.
const MAX_GAP_BYTES: usize = 1024;
/// Size limits for a graph, because any process can pretend to be an engine. Real graphs have a few
/// thousand nodes.
const MAX_STRUCTS: usize = 1 << 17;
const MAX_BYTES: usize = 64 << 20;
/// Maximum number of operations that use experts or look up adapters. The layers of current models
/// have up to six of them, and every LoRA adapter can add two for each matrix. This is enough for a
/// hundred layers with three matrices and 13 adapters.
/// ENGINE(llama.cpp b13710): src/llama-graph.cpp build_moe_ffn, build_lora_mm_id
const MAX_EXPERT_OPERATIONS: usize = 1 << 13;
/// Maximum number of experts in all layers of a graph together, because some data is stored per
/// expert for each pass. This is enough for 512 layers that use two sets of 1024 experts each, and
/// llama.cpp supports neither more layers nor larger sets.
/// ENGINE(llama.cpp b13710): src/llama-hparams.h LLAMA_MAX_LAYERS, LLAMA_MAX_EXPERTS
const MAX_EXPERTS: u64 = 1 << 20;
/// Maximum number of structs to remember outside of the graphs, for the model and the KV cache.
/// This is twice the maximum number of tensors in a model file.
const MAX_KNOWN_STRUCTS: usize = 1 << 17;
/// Maximum number of steps from a view to the tensor that owns the memory. In a real graph, one
/// step is enough.
/// ENGINE(llama.cpp b13710): ggml/src/ggml.c ggml_new_tensor_impl
const MAX_VIEW_DEPTH: usize = 8;
/// Maximum number of experts in a group. To divide by this number, the engine multiplies by its
/// reciprocal. For larger numbers, rounding errors can change the result.
const MAX_GROUP_SIZE: u16 = 40;

/// Number of a weight, in the order in which the weights were first seen.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct WeightId(pub usize);

/// The stacked expert tensors of a graph that are used with the same choice of experts, usually
/// those of one layer. The LoRA adapters of Granite Switch are chosen in the same way.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Selection {
    /// Addresses of the tensors from which the engine reads the numbers of the chosen experts. This
    /// is `ids` in `ggml_mul_mat_id`, the input of a lookup in the expert cache, or the table with
    /// the adapter of each token. There can be more than one, because the scheduler copies the
    /// numbers for operations on another device. Empty if a GPU looks up the experts in the cache.
    pub ids: Vec<Address>,
    /// Whether each of these experts belongs to a group of other experts. A token uses it once for
    /// every expert of the group that the router has chosen, so it can use fewer different experts
    /// than `used_per_token`.
    pub is_grouped: bool,
    /// The tensor with the numbers that the router has chosen, and the size of a group, if the
    /// numbers in `ids` are the quotients of the two.
    pub undivided_ids: Option<(Address, u32)>,
    /// The first weight that is used with this choice.
    pub weight: WeightId,
    /// Number of experts that each token uses.
    pub used_per_token: u32,
    /// Total number of experts.
    pub experts: u32,
    /// Number of tokens that experts are chosen for.
    pub tokens: u32,
    /// The first tensor that `MUL_MAT_ID` reads with this choice: the address of the first expert,
    /// and the size of each in bytes.
    pub matrices: Option<(Address, u64)>,
    /// Whether a GPU multiplies at least some of these experts, or another device that isn't the CPU.
    /// For adapters, also whether it computes the only operation that reveals the choice.
    pub uses_gpu: bool,
    /// Whether a probe can see which experts were chosen. That is the case if the CPU multiplies some
    /// of them, or if the engine has to upload them from main memory.
    pub is_traceable: bool,
    pub cache: CacheUse,
}

/// How an operation uses the engine's expert cache.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub enum CacheUse {
    #[default]
    None,
    /// Some of its experts can be in the cache. Which ones is unknown, because a GPU looks them up, or
    /// because the graph doesn't look them up at all. In the second case, the CPU computes the experts
    /// that the pass uses, or the engine uploads them and copies those in the cache from there.
    Unknown,
    /// The engine looks up the experts before it computes them. `slot_map` is the tensor in the graph that
    /// gets a copy of the slot map, and `slots` is the number of experts in a matrix of the cache. With
    /// `--moe-cache-cpu-share`, this includes the zero slots at its end.
    Lookup { slot_map: Address, slots: u32 },
}

impl Selection {
    /// If this tensor contains the numbers of the chosen experts, returns their divisor: the size of
    /// a group for undivided numbers, otherwise 1.
    pub fn divisor(&self, ids: Address) -> Option<u32> {
        let undivided = self.undivided_ids.filter(|(tensor, _)| *tensor == ids);
        let size = undivided.map(|(_, size)| size);
        size.or_else(|| self.ids.contains(&ids).then_some(1))
    }

    /// Returns the expert that contains this address in the tensor of `matrices`.
    pub fn expert_at(&self, at: Address) -> Option<u32> {
        let (start, bytes) = self.matrices?;
        let expert = at.0.checked_sub(start.0)?.checked_div(bytes)?;
        let expert = u32::try_from(expert).ok()?;
        (expert < self.experts).then_some(expert)
    }
}

/// The information about a pass that we extract from its compute graph.
#[derive(Clone, PartialEq, Eq, Default, Debug)]
pub struct Graph {
    /// The weights that are read, in graph order. A weight that is read in two ways has two
    /// entries.
    pub reads: Vec<(WeightId, Access)>,
    pub selections: Vec<Selection>,
    /// Number of rows that `GET_ROWS` reads from each embedding table.
    pub rows: Vec<(WeightId, u64)>,
    /// The tensor with the input token IDs. `None` if the graph gets embeddings instead, for example
    /// those of an image.
    pub token_ids: Option<Address>,
    /// Number of input tokens or their embeddings. `None` if the graph has neither, as in an encoder.
    pub tokens: Option<u32>,
    /// Whether the engine needs logits. If not, it computes something else, such as an embedding.
    pub computes_logits: bool,
    /// Number of tokens that request logits. `None` if it's unknown, or if the engine computes
    /// something else.
    pub outputs: Option<u32>,
    /// Whether a GPU computes the last operation, or another device that isn't the CPU. The compute
    /// call can then return before that device has finished. If the last operation is computed by
    /// the CPU, the call has waited for the GPU, because it needs the results in main memory.
    /// ENGINE(llama.cpp b13710): ggml/src/ggml-backend.cpp ggml_backend_sched_compute_splits
    pub ends_on_gpu: bool,
    /// Size of the buffers with the KV cache and the recurrent state. `None` if the graph uses
    /// neither, or if it's unknown.
    pub cache_bytes: Option<u64>,
    /// Whether some experts come from the engine's expert cache.
    pub uses_expert_cache: bool,
    /// Whether an operation reads experts from a tensor that is neither a weight nor a known copy of
    /// one. It could contain the experts of any layer.
    pub has_unknown_experts: bool,
    /// Whether the engine skips the operation that reveals the adapters of Granite Switch, because
    /// no token requests logits.
    pub skips_adapter_lookup: bool,
}

/// What was learned while reading a graph.
#[derive(Clone, PartialEq, Eq, Default, Debug)]
pub struct WeightChanges {
    /// Weights whose structs are gone, one for each buffer that was freed. If there are any,
    /// everything that was known before is invalid, and the numbers start from 0 again.
    pub removed: Vec<WeightId>,
    /// Weights that no graph contained before, in the order of their numbers.
    pub added: Vec<Weight>,
}

/// Cheap hasher for struct addresses. One multiplication spreads them well enough.
#[derive(Default)]
struct AddressHasher(u64);

impl Hasher for AddressHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.write_u64(self.0 ^ u64::from(*byte));
        }
    }

    fn write_u64(&mut self, address: u64) {
        let mixed = address.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.0 = mixed ^ mixed >> 32;
    }
}

/// A struct outside of the graphs, as it was when a graph referred to it for the first time.
struct KnownStruct {
    /// The weight that it describes or is a view of. `None` if it isn't a weight, for example part of
    /// the KV cache. Its buffer is then in `other_buffers`.
    weight: Option<WeightId>,
    bytes: Vec<u8>,
}

/// Copies of the structs of a weight and its buffer, to notice when the engine frees them. The
/// allocator can leave the freed struct of a weight unchanged for a long time. But when the next
/// model gets a buffer at the same address, that buffer has a different size or start.
/// ENGINE(llama.cpp b13710): ggml/src/ggml-backend-impl.h struct ggml_backend_buffer
struct Sample {
    weight: WeightId,
    address: Address,
    bytes: Vec<u8>,
    /// `None` if the buffer can't be read.
    buffer: Option<Buffer>,
}

/// What the engine computes a graph for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Goal {
    Logits,
    /// Embeddings, a ranking, or the input of a decoder.
    Embeddings,
    /// No token requests an output, as in all passes of a long prompt except for the last one. They
    /// only fill the KV cache.
    OnlyCache,
}

/// A tensor that the scheduler has copied for an operation.
struct CopiedTensor {
    /// `None` if the original isn't a weight.
    weight: Option<WeightId>,
    /// The original if it's the result of an operation, or another tensor with the same content.
    result: Option<Address>,
    sizes: [u64; 4],
    /// See [`RawTensor::view_bytes`].
    view_bytes: u64,
}

/// The numbers of the chosen experts, as an operation uses them.
struct ExpertIds {
    /// The result of the router. Operations with the same one use the same experts.
    chosen: Address,
    /// The tensor from which the engine reads all of these numbers, or `None` if only a GPU reads
    /// them.
    read_from: Option<Address>,
}

/// A node of a graph and its address in the engine.
type Node<'a> = (Address, RawTensor<'a>);
/// The scheduler's copies in one graph, by the address of their struct.
type Copies = HashMap<Address, CopiedTensor, BuildHasherDefault<AddressHasher>>;
/// Buffers by the address of their struct.
type Buffers = HashMap<Address, (Buffer, BufferData)>;

/// What is known about the structs outside of the graphs.
#[derive(Default)]
struct KnownStructs {
    structs: HashMap<Address, KnownStruct, BuildHasherDefault<AddressHasher>>,
    /// The expert tensors that were used through the expert cache, by their name and the size of an
    /// expert. The structs in the graph don't identify them, because several layers can share a
    /// matrix.
    cached: HashMap<(String, u64), WeightId>,
    /// Indexed by `WeightId`.
    by_id: Vec<Weight>,
    /// One weight per buffer, by the address of the buffer's struct. As long as these structs don't
    /// change, the same models are loaded.
    samples: BTreeMap<Address, Sample>,
    /// The buffers of all structs that aren't weights: graph inputs and the KV cache. If one of them
    /// changes, the engine has freed it, for example together with a context, and now has another
    /// buffer at this address.
    other_buffers: HashMap<Address, Buffer>,
}

impl KnownStructs {
    /// Whether an earlier graph has looked up experts of this tensor in the expert cache.
    fn was_cached(&self, weight: WeightId) -> bool {
        let weight = &self.by_id[weight.0];
        let bytes = weight.size_bytes.checked_div(u64::from(weight.experts));
        bytes.is_some_and(|bytes| self.cached.contains_key(&(weight.name.clone(), bytes)))
    }

    /// Forgets everything that isn't a weight. It is looked up again if a graph refers to it.
    fn forget_others(&mut self) {
        self.structs.retain(|_, known| known.weight.is_some());
        self.other_buffers.clear();
    }
}

/// Reads the compute graphs of an engine and remembers the structs that they refer to.
pub struct GraphReader {
    process: Process,
    layout: Layout,
    /// Buffer for the structs of a graph. It is reused, so that copying a graph doesn't have to
    /// wait for page faults.
    buffer: Vec<u8>,
    /// Buffer for the current content of the known structs, reused for the same reason.
    known_buffer: Vec<u8>,
    known_structs: KnownStructs,
}

/// Copy of the memory that contains the structs of a graph.
struct StructBlock<'a> {
    /// In ascending order of the address in the engine.
    pieces: Vec<(Address, &'a [u8])>,
    struct_bytes: usize,
    variant: &'static Variant,
}

impl<'a> StructBlock<'a> {
    /// `bytes` contains the content of these memory ranges, one after the other.
    fn new(ranges: &[MemoryRange], mut bytes: &'a [u8], layout: &Layout) -> StructBlock<'a> {
        let cut = |(start, length): &MemoryRange| {
            let (piece, rest) = bytes.split_at(*length);
            bytes = rest;
            (*start, piece)
        };
        StructBlock {
            pieces: ranges.iter().map(cut).collect(),
            struct_bytes: layout.tensor_bytes,
            variant: layout.variant,
        }
    }

    fn bytes_at(&self, at: Address) -> Option<&'a [u8]> {
        let next = self.pieces.partition_point(|(start, _)| *start <= at);
        let (start, bytes) = self.pieces.get(next.checked_sub(1)?)?;
        let from = usize::try_from(at.0 - start.0).ok()?;
        bytes.get(from..from.checked_add(self.struct_bytes)?)
    }

    fn struct_at(&self, at: Address) -> Option<RawTensor<'a>> {
        let bytes = self.bytes_at(at)?;
        Some(RawTensor::new(bytes, self.variant))
    }

    /// Returns the operation that looks up the slots of the chosen experts in the expert cache, if
    /// `ids` contains slot numbers. It's then a view of the operation's result.
    /// ENGINE(llama.cpp b13710): src/llama-moe-cache.cpp llama_moe_cache::build_lookup
    fn slot_lookup(&self, ids: Address) -> Option<RawTensor<'a>> {
        self.struct_at(self.struct_at(ids)?.view_of())
    }
}

impl GraphReader {
    pub fn new(process: Process, layout: Layout) -> GraphReader {
        // Fill the buffer with a non-zero value, so that its memory is allocated now. A graph with
        // 48 layers takes 1.3 MB.
        GraphReader {
            process,
            layout,
            buffer: vec![1; 8 << 20],
            known_buffer: Vec::new(),
            known_structs: KnownStructs::default(),
        }
    }

    /// Forgets all graphs. This is faster than a new reader, which allocates a large buffer.
    #[cfg(fuzzing)]
    pub fn reset(&mut self, layout: Layout) {
        self.layout = layout;
        self.known_structs = KnownStructs::default();
    }

    /// Reads the compute graph at this address. `whole` returns whether the engine has left the
    /// graph alone until now. It is called after everything was copied that the engine overwrites
    /// with the next graph. The rest isn't time-critical, because the structs of the model don't
    /// change.
    ///
    /// Returns an error if the graph can't be read or is inconsistent, which happens if the engine
    /// is already writing the next one. The returned [`WeightChanges`] is valid even then.
    pub fn read(
        &mut self,
        at: Address,
        whole: impl Fn() -> bool,
    ) -> (Result<Graph, String>, WeightChanges) {
        let mut changes = WeightChanges::default();
        (self.read_at(at, whole, &mut changes), changes)
    }

    fn read_at(
        &mut self,
        at: Address,
        whole: impl Fn() -> bool,
        changes: &mut WeightChanges,
    ) -> Result<Graph, String> {
        let (nodes, leaves) = self.read_header(at)?;
        let ranges = graph_ranges(&nodes, &leaves, self.layout.tensor_bytes);
        let size = ranges.iter().map(|(_, bytes)| bytes).sum();
        if size > MAX_BYTES {
            return Err("the graph's tensors take too much memory".to_owned());
        }
        if self.buffer.len() < size {
            self.buffer.resize(size, 0);
        }
        let mut room = std::mem::take(&mut self.buffer);
        let read = self.process.read_pieces(&ranges, &mut room[..size]);
        let read = read.map_err(|error| format!("cannot read the graph's tensors: {error}"));
        let graph = read.and_then(|()| {
            let block = StructBlock::new(&ranges, &room[..size], &self.layout);
            self.read_block(&block, &nodes, &leaves, &whole, changes)
        });
        self.buffer = room;
        graph
    }

    fn read_block(
        &mut self,
        block: &StructBlock<'_>,
        nodes: &[Address],
        leaves: &[Address],
        whole: &impl Fn() -> bool,
        changes: &mut WeightChanges,
    ) -> Result<Graph, String> {
        let record = |at: &Address| {
            let record = block
                .struct_at(*at)
                .ok_or("an operation is outside of the copied memory")?;
            // A node without a data address hasn't been allocated yet.
            let is_plausible = record.operation() < self.layout.operations.count;
            if is_plausible && !record.data().is_none() {
                Ok((*at, record))
            } else {
                Err("an operation is not allocated yet")
            }
        };
        let nodes: Vec<Node<'_>> = nodes.iter().map(record).collect::<Result<_, _>>()?;
        // The result of an operation is in the memory of the device that computes it. We only need
        // to know this for the operations with experts or adapters and for the last one. Reading the
        // buffers of all nodes would take too long, because the engine may be about to overwrite the
        // graph.
        let operations = self.layout.operations;
        let uses_experts = |(_, node): &&Node<'_>| {
            operations.uses_experts(node.operation()) || self.looks_up_numbers(node)
        };
        if nodes.iter().filter(uses_experts).count() > MAX_EXPERT_OPERATIONS {
            return Err("too many operations with experts".to_owned());
        }
        // The scheduler assigns every operation to a device except for views, even if the result is
        // empty.
        // ENGINE(llama.cpp b13710): ggml/src/ggml-backend.cpp ggml_backend_sched_split_graph
        let is_computed = |(_, node): &&Node<'_>| !operations.views.contains(&node.operation());
        let last = nodes.iter().rfind(is_computed);
        let results = nodes.iter().filter(uses_experts).chain(last);
        let results = self.read_buffers(results.map(|(_, node)| node.buffer()))?;
        check_whole(whole)?;
        // The engine can free the context right after the pass, so read this before the rest.
        let cache_bytes = self.cache_bytes(block, &nodes);
        let ends_on_gpu = last.is_some_and(|(_, node)| is_on_gpu(node, &results));
        changes.removed = self.remove_unloaded();
        self.forget_replaced(&nodes, leaves, changes)?;
        let copies = Copies::default();
        let (mut graph, unknown) = self.reads(block, &nodes, &results, &copies, changes);
        if !unknown.is_empty() {
            let copies = self.read_unknown(block, unknown, whole, changes)?;
            let copies = self.find_originals(block, &nodes, leaves, copies, whole, changes)?;
            graph = self.reads(block, &nodes, &results, &copies, changes).0;
        }
        let experts = graph.selections.iter().map(|s| u64::from(s.experts));
        if experts.sum::<u64>() > MAX_EXPERTS {
            return Err("too many experts".to_owned());
        }
        graph.ends_on_gpu = ends_on_gpu;
        graph.cache_bytes = cache_bytes;
        // ENGINE(llama.cpp b13710): src/llama-graph.cpp build_inp_embd, build_inp_out_ids
        let input = |name: &[u8]| {
            let mut own = leaves
                .iter()
                .filter_map(|leaf| Some((*leaf, block.struct_at(*leaf)?)));
            let (at, record) = own.find(|(_, record)| record.name() == name)?;
            Some((at, to_u32(record.sizes()[0])))
        };
        // This input has no name in the graphs of prediction heads. `reads` recognizes it by its use.
        // ENGINE(llama.cpp b13710): src/models/qwen35moe.cpp llama_model_qwen35moe::graph_mtp
        if let Some((ids, tokens)) = input(b"inp_tokens") {
            (graph.token_ids, graph.tokens) = (Some(ids), Some(tokens));
        }
        if graph.tokens.is_none()
            && let Some(name) = self.layout.variant.embeddings
        {
            // Some models scale this input. Then only the result has the name.
            let leaves = leaves.iter().filter_map(|leaf| block.struct_at(*leaf));
            let mut tensors = nodes.iter().map(|(_, node)| *node).chain(leaves);
            let embeddings = tensors.find(|tensor| tensor.name() == name);
            graph.tokens = embeddings.map(|tensor| to_u32(tensor.sizes()[1]));
        }
        let goal = self.goal(&nodes, &graph);
        graph.computes_logits = goal == Goal::Logits;
        graph.outputs = match goal {
            Goal::Logits => {
                let outputs = input(self.layout.variant.output_ids).map(|(_, outputs)| outputs);
                outputs.or_else(|| self.output_rows(block, &nodes, graph.tokens?))
            }
            Goal::Embeddings => None,
            Goal::OnlyCache => Some(0),
        };
        Ok(graph)
    }

    /// Returns the total size of the buffers that contain the KV cache and the recurrent state. The
    /// graph accesses them through views, which have the same buffer. `None` if there are no such
    /// views, or if the size is unknown.
    fn cache_bytes(&self, block: &StructBlock<'_>, nodes: &[Node<'_>]) -> Option<u64> {
        let is_view = |(_, node): &&Node<'_>| {
            let owner = node.view_of();
            is_cache(node) && !owner.is_none() && !self.is_result(block, owner)
        };
        let mut largest_views: BTreeMap<Address, RawTensor<'_>> = BTreeMap::new();
        for (_, view) in nodes.iter().filter(is_view) {
            let largest = largest_views.entry(view.buffer()).or_insert(*view);
            if view.size_bytes() > largest.size_bytes() {
                *largest = *view;
            }
        }
        let size = |(at, view): (Address, RawTensor<'_>)| {
            let buffer = Buffer::read(self.process, &self.layout, at).ok()?;
            let data = buffer.data(self.process, &self.layout).ok()?;
            // If the view doesn't fit into the buffer, the engine has already freed the context and
            // uses the memory of the buffer's struct for something else.
            let is_known = buffer.size_bytes >= view.size_bytes() && !data.is_split(view.data());
            is_known.then_some(buffer.size_bytes)
        };
        let sizes: Vec<u64> = largest_views.into_iter().map(size).collect::<Option<_>>()?;
        (!sizes.is_empty()).then(|| sizes.into_iter().fold(0, u64::saturating_add))
    }

    /// Returns what the engine computes this graph for. For embeddings and rankings, and in the
    /// encoder of a model such as T5, it requests an output for every token, as if it had generated
    /// them. Some versions then still compute the logits.
    /// ENGINE(llama.cpp b8681, b13710): src/llama-graph.cpp build_pooling, src/models/t5.cpp,
    /// src/llama-context.cpp llama_context::encode, llama_context::decode
    fn goal(&self, nodes: &[Node<'_>], graph: &Graph) -> Goal {
        let position = |name: &[u8]| nodes.iter().rposition(|(_, node)| node.name() == name);
        let embeddings = position(b"result_embd_pooled");
        if let Some(logits) = position(b"result_output") {
            let has_both = self.layout.variant.embeds_generated_text;
            return match embeddings {
                Some(at) if !has_both || at > logits => Goal::Embeddings,
                _ => Goal::Logits,
            };
        }
        // Some embedding models compute their result with the output matrix.
        // ENGINE(llama.cpp b13710): src/models/gemma-embedding2.cpp, src/models/wavtokenizer-dec.cpp
        if embeddings.is_some() || position(b"result_embd").is_some() {
            return Goal::Embeddings;
        }
        // The graph of PLaMo 3 doesn't name its logits. With tied embeddings, the output matrix is
        // the embedding table.
        // ENGINE(llama.cpp b8681, b13710): src/models/plamo3.cpp
        let is_output = |(weight, access): &(WeightId, Access)| {
            let name = &*self.known_structs.by_id[weight.0].name;
            *access == Access::Whole && matches!(name, "output.weight" | "token_embd.weight")
        };
        if graph.reads.iter().any(is_output) {
            return Goal::Logits;
        }
        // If no token requests logits, most graphs still contain `result_output` with an empty
        // result. PLaMo 3 doesn't name it, and the graph of DeepSeek V4.1 ends with the last layer.
        // ModernBERT doesn't name its embeddings either, but it has no cache.
        // ENGINE(llama.cpp b13710): src/models/deepseek41.cpp, src/models/modern-bert.cpp
        let has_cache = nodes.iter().any(|(_, node)| is_cache(node));
        match position(b"result_norm") {
            None if has_cache => Goal::OnlyCache,
            _ => Goal::Embeddings,
        }
    }

    /// Returns the number of tokens that request logits if the input with their positions has no
    /// name, as in llama.cpp before b11093. In the last layer, the engine continues only with these
    /// tokens. So we look for the last operation that takes rows, chosen by an input, from a
    /// computed matrix with one row per token.
    /// ENGINE(llama.cpp b8681): src/llama-graph.cpp build_inp_out_ids
    fn output_rows(&self, block: &StructBlock<'_>, nodes: &[Node<'_>], tokens: u32) -> Option<u32> {
        let takes_outputs = |(_, node): &&Node<'_>| {
            let (all, ids) = (node.source(0), node.source(1));
            let Some(matrix) = block.struct_at(all) else {
                return false;
            };
            let has_all_tokens = match matrix.sizes() {
                [columns, rows, 1, 1] => columns > 1 && to_u32(rows) == tokens,
                _ => false,
            };
            // The states of a recurrent model are a view of the memory that contains them.
            let owner = Some(matrix.view_of()).filter(|v| !v.is_none());
            node.operation() == self.layout.operations.get_rows
                && has_all_tokens
                && self.is_result(block, owner.unwrap_or(all))
                && !self.is_result(block, ids)
        };
        let (_, node) = nodes.iter().rfind(takes_outputs)?;
        Some(to_u32(node.sizes()[1]))
    }

    /// Returns whether an operation of the graph computes this tensor.
    fn is_result(&self, block: &StructBlock<'_>, at: Address) -> bool {
        let tensor = block.struct_at(at);
        tensor.is_some_and(|tensor| tensor.operation() != self.layout.operations.none)
    }

    /// Reads the addresses of a graph's nodes and leafs.
    fn read_header(&self, at: Address) -> Result<(Vec<Address>, Vec<Address>), String> {
        let offsets = self.layout.variant;
        // `leafs` is the last of the fields that we need.
        let mut head = vec![0; offsets.leafs + 8];
        self.process
            .read_pieces(&[(at, head.len())], &mut head)
            .map_err(|error| format!("cannot read the graph: {error}"))?;
        let head = RawStruct(&head);
        let number = |at: usize| usize::try_from(head.u32(at)).unwrap_or(usize::MAX);
        let (room, n_nodes) = (number(offsets.graph_size), number(offsets.n_nodes));
        let n_leafs = number(offsets.n_leafs);
        // llama.cpp clears the graph before it builds a new one at the same address. A complete
        // graph always has nodes and leafs.
        let empty = n_nodes == 0 || n_leafs == 0;
        let max = room.min(MAX_STRUCTS);
        if empty || n_nodes > max || n_leafs > max {
            return Err(format!(
                "invalid graph with {n_nodes} nodes and {n_leafs} leafs"
            ));
        }
        let read = |at: Address, count: usize| {
            let mut bytes = vec![0; 8 * count];
            self.process
                .read_pieces(&[(at, 8 * count)], &mut bytes)
                .map_err(|error| format!("cannot read the graph's nodes: {error}"))?;
            let address = |b: &[u8; 8]| Address(u64::from_le_bytes(*b));
            Ok::<Vec<Address>, String>(bytes.as_chunks().0.iter().map(address).collect())
        };
        Ok((
            read(head.address(offsets.nodes), n_nodes)?,
            read(head.address(offsets.leafs), n_leafs)?,
        ))
    }

    /// Returns what these nodes read, and the addresses of structs outside of the graph that are
    /// still unknown. `results` contains the buffers of all operations that use experts or look up
    /// adapters.
    fn reads(
        &mut self,
        block: &StructBlock<'_>,
        nodes: &[Node<'_>],
        results: &Buffers,
        copies: &Copies,
        changes: &mut WeightChanges,
    ) -> (Graph, Vec<Address>) {
        let operations = self.layout.operations;
        let (mut graph, mut unknown) = (Graph::default(), Vec::new());
        // The result of the router for each selection of the graph.
        let mut chosen: Vec<Address> = Vec::new();
        // The number of rows that are read from each weight.
        let mut all_rows: BTreeMap<WeightId, u64> = BTreeMap::new();
        // The kinds of access found so far for each weight, one bit per kind.
        let mut named = vec![0_u8; self.known_structs.by_id.len()];
        let marked = nodes.iter().any(|(_, node)| node.is_computed());
        for (_, node) in nodes {
            let operation = node.operation();
            // ggml skips nodes without the compute flag, and nodes with an empty result, as in the
            // last layer if no token requests logits.
            // ENGINE(llama.cpp b13710): ggml/src/ggml-cpu/ggml-cpu.c ggml_graph_compute_thread,
            // ggml_compute_forward
            let is_disabled = marked && !node.is_computed();
            if is_disabled || node.sizes().contains(&0) || operations.views.contains(&operation) {
                continue;
            }
            for (i, source) in node.sources().enumerate().filter(|(_, s)| !s.is_none()) {
                let source_struct = block.struct_at(source);
                let is_cached = (i, operation) == (0, operations.mul_mat_id)
                    && source_struct.is_some_and(|matrix| expert_cache::is_cached(matrix.name()));
                // If the source is a view in the graph, its `view_src` is the tensor that owns the
                // memory.
                let base = source_struct
                    .map(|r| r.view_of())
                    .filter(|v| !v.is_none())
                    .unwrap_or(source);
                let copy = copies.get(&base);
                let weight = if is_cached {
                    self.cached_weight(block, node, copies, changes)
                } else if copy.is_none() && !self.may_be_weight(block, base) {
                    None
                } else {
                    let known = copy.map(|copy| copy.weight);
                    let known =
                        known.or_else(|| Some(self.known_structs.structs.get(&base)?.weight));
                    known.unwrap_or_else(|| {
                        unknown.push(base);
                        None
                    })
                };
                let is_moe_up_gate = Some(operation) == operations.moe_up_gate;
                let access = match i {
                    0 if operation == operations.get_rows => Access::Rows,
                    0 if operation == operations.mul_mat_id => Access::Experts,
                    1 if Some(operation) == operations.add_id => Access::Experts,
                    // The matrices, and the biases if there are any.
                    0 | 1 | 4 | 5 if is_moe_up_gate => Access::Experts,
                    _ => Access::Whole,
                };
                let Some(weight) = weight else {
                    graph.has_unknown_experts |= access == Access::Experts;
                    continue;
                };
                // Some graphs only read a few rows of a matrix, through a view. Gemma 3n reads the row
                // of the padding token for images.
                // ENGINE(llama.cpp b13710): src/models/gemma3n.cpp build_inp_per_layer
                // ENGINE(ik_llama.cpp 34eb4f67): src/graphs/build_gemma4.cpp
                let view_bytes = source_struct.map(|operand| operand.view_bytes());
                let viewed_rows = view_bytes
                    .or_else(|| Some(copy?.view_bytes))
                    .filter(|_| access == Access::Whole)
                    .and_then(|bytes| self.known_structs.by_id[weight.0].viewed_rows(bytes));
                let access = viewed_rows.map_or(access, |_| Access::Rows);
                let bit = match access {
                    Access::Whole => 1,
                    Access::Rows => 2,
                    Access::Experts => 4,
                };
                named.resize(self.known_structs.by_id.len(), 0);
                if named[weight.0] & bit == 0 {
                    named[weight.0] |= bit;
                    graph.reads.push((weight, access));
                }
                let other = |i: usize| {
                    let copy = copies.get(&node.source(i)).map(|copy| copy.sizes);
                    copy.or_else(|| Some(block.struct_at(node.source(i))?.sizes()))
                };
                match access {
                    Access::Whole => {}
                    Access::Rows => {
                        let all = |sizes: [u64; 4]| sizes.into_iter().fold(1, u64::saturating_mul);
                        let rows = viewed_rows.unwrap_or_else(|| other(1).map_or(0, all));
                        let sum = all_rows.entry(weight).or_default();
                        *sum = sum.saturating_add(rows);
                        let (table, ids) = (&self.known_structs.by_id[weight.0], node.source(1));
                        if graph.token_ids.is_none()
                            && viewed_rows.is_none()
                            && is_token_table(&table.name)
                            && !self.is_result(block, ids)
                        {
                            (graph.token_ids, graph.tokens) = (Some(ids), Some(to_u32(rows)));
                        }
                    }
                    Access::Experts => {
                        let ids_source = if is_moe_up_gate { 3 } else { 2 };
                        let ids = node.source(ids_source);
                        let ids = self.expert_ids(block, copies, ids, is_cached);
                        let stack = &self.known_structs.by_id[weight.0];
                        let bytes = stack.size_bytes.checked_div(u64::from(stack.experts));
                        // For passes with more than 32 tokens, the engine uploads the experts. It
                        // copies those that are in the cache from there.
                        // ENGINE(llama.cpp b13710): src/llama-moe-cache.cpp copy_experts
                        let cache = if is_cached {
                            self.cache_use(block, node)
                        } else if copy.is_some() && self.known_structs.was_cached(weight) {
                            CacheUse::Unknown
                        } else {
                            CacheUse::None
                        };
                        graph.uses_expert_cache |= cache != CacheUse::None;
                        let is_in_place = operation == operations.mul_mat_id && copy.is_none();
                        let matrices = stack.address().filter(|_| is_in_place).zip(bytes);
                        // The biases of the experts can be on another device than the matrices, and
                        // no probe reports their use.
                        let is_product = Some(operation) != operations.add_id;
                        let is_on_gpu = is_on_gpu(node, results);
                        let is_uploaded = copy.is_some() || is_cached && ids.read_from.is_some();
                        let uses_gpu = is_product && is_on_gpu;
                        let is_traceable = is_product && (!is_on_gpu || is_uploaded);
                        // With LLAMA_MOE_RANDOM_ROUTING, all layers have the same random experts.
                        // ENGINE(llama.cpp b13710): src/llama-graph.cpp build_inp_moe_ids
                        let layer_of =
                            |weight: WeightId| layer_of(&self.known_structs.by_id[weight.0].name);
                        let is_known = |(known, selection): (&Address, &Selection)| {
                            *known == ids.chosen && layer_of(selection.weight) == layer_of(weight)
                        };
                        if let Some(known) =
                            chosen.iter().zip(&graph.selections).rposition(is_known)
                        {
                            let known = &mut graph.selections[known];
                            known.matrices = known.matrices.or(matrices);
                            known.uses_gpu |= uses_gpu;
                            known.is_traceable |= is_traceable;
                            // With `--moe-cache-cpu-share`, the CPU computes some of the experts from
                            // the original tensors.
                            if known.cache == CacheUse::None {
                                known.cache = cache;
                            }
                            let new = ids.read_from.filter(|new| !known.ids.contains(new));
                            known.ids.extend(new);
                            continue;
                        }
                        let [used, tokens, ..] = other(ids_source).unwrap_or_default().map(to_u32);
                        chosen.push(ids.chosen);
                        let undivided_ids = self.undivided_ids(block, ids.chosen);
                        // ENGINE(llama.cpp b13710): src/llama-arch.cpp LLM_TENSOR_FFN_GATE_CHEXPS
                        let is_grouped = undivided_ids.is_some() || stack.name.contains("_chexps.");
                        graph.selections.push(Selection {
                            ids: ids.read_from.into_iter().collect(),
                            is_grouped,
                            undivided_ids,
                            weight,
                            used_per_token: used,
                            experts: stack.experts,
                            tokens,
                            matrices,
                            uses_gpu,
                            is_traceable,
                            cache,
                        });
                    }
                }
            }
        }
        graph.rows = all_rows.into_iter().collect();
        // The engine doesn't look up a layer if it computes more than 32 tokens, or so many that their
        // experts could need more slots than the cache has for this group of layers. The last layer often
        // computes fewer tokens than the others, so it can be the only one with a lookup. The cache can
        // still contain experts of the others.
        // ENGINE(llama.cpp b13710): src/llama-moe-cache.cpp llama_moe_cache::impl::get_slot_map
        let has_lookup = |s: &&Selection| matches!(s.cache, CacheUse::Lookup { .. });
        let looked_up = graph.selections.iter().filter(has_lookup);
        if let Some(tokens) = looked_up.map(|selection| selection.tokens).max() {
            for selection in &mut graph.selections {
                let can_be_cached =
                    selection.tokens > tokens || self.known_structs.was_cached(selection.weight);
                if selection.cache == CacheUse::None && selection.is_traceable && can_be_cached {
                    selection.cache = CacheUse::Unknown;
                }
            }
        }
        // All layers of Granite Switch use the same choice, and the probe reports it in the last
        // one.
        for (_, node) in nodes {
            if !self.looks_up_numbers(node) {
                continue;
            }
            // The loop above skips this operation if its result is empty.
            let table = node.source(0);
            if !copies.contains_key(&table) && self.is_unknown(block, table) {
                unknown.push(table);
            }
            let Some(adapters) = self.looked_up_adapters(block, copies, node) else {
                continue;
            };
            let selections = chosen.iter().zip(&mut graph.selections);
            for (_, selection) in selections.filter(|(chosen, _)| **chosen == adapters) {
                selection.ids.push(table);
                selection.uses_gpu |= is_on_gpu(node, results);
                graph.skips_adapter_lookup = node.sizes().contains(&0);
            }
        }
        (graph, unknown)
    }

    /// Returns whether this operation reads one integer per row, as the lookup of the LoRA adapters
    /// does. The result has the same type and the same number of values per row as the table.
    fn looks_up_numbers(&self, node: &RawTensor<'_>) -> bool {
        let is_lookup = node.operation() == self.layout.operations.get_rows;
        is_lookup && node.ty() == TYPE_I32 && node.sizes()[0] == 1
    }

    /// If this operation looks up the LoRA adapters of the tokens that request logits, returns the
    /// tensor with the adapters of all tokens. The probe recognizes the operation by the same
    /// properties and reports its whole table.
    /// ENGINE(llama.cpp b13710): src/models/granite-switch.cpp
    fn looked_up_adapters(
        &self,
        block: &StructBlock<'_>,
        copies: &Copies,
        node: &RawTensor<'_>,
    ) -> Option<Address> {
        if !self.looks_up_numbers(node) {
            return None;
        }
        let (table, rows) = (node.source(0), node.source(1));
        let original = copies.get(&table).and_then(|copy| copy.result);
        let adapters = self.same_values(block, original.unwrap_or(table));
        (self.is_result(block, adapters) && !self.is_result(block, rows)).then_some(adapters)
    }

    /// Returns the tensor that this one is a copy of with another shape, or the same tensor if there
    /// is none.
    fn same_values(&self, block: &StructBlock<'_>, mut at: Address) -> Address {
        // The engine uses at most two of these operations after each other.
        for _ in 0..2 {
            let tensor = block.struct_at(at);
            let has_same_values =
                |t: &RawTensor<'_>| self.layout.operations.same_values.contains(&t.operation());
            at = tensor.filter(has_same_values).map_or(at, |t| t.source(0));
        }
        at
    }

    /// If these expert IDs are the result of a division, returns the tensor with the IDs before it,
    /// and the divisor. The engine divides the IDs for the second experts of GroveMoE: it converts
    /// them to floats, multiplies them by the reciprocal of the group size and truncates the
    /// result. The probe only reports the IDs before the division, because the engine uses them to
    /// look up the weights of the experts.
    /// ENGINE(llama.cpp b13710): src/llama-graph.cpp build_moe_ffn `n_group_experts`, ggml/src/ggml.c
    /// ggml_cast, ggml_scale
    fn undivided_ids(&self, block: &StructBlock<'_>, ids: Address) -> Option<(Address, u32)> {
        let operations = &self.layout.operations;
        let result_of = |operation, at| {
            let tensor = block.struct_at(at)?;
            (tensor.operation() == operation).then_some(tensor)
        };
        let product = result_of(operations.copy, ids)?.source(0);
        let product = result_of(operations.scale, product)?;
        let floats = result_of(operations.copy, product.source(0))?;
        let is_divisor = |n: &u16| product.scale_and_bias() == [1.0 / f32::from(*n), 0.0];
        let divisor = (1..=MAX_GROUP_SIZE).find(is_divisor)?;
        Some((floats.source(0), u32::from(divisor)))
    }

    /// Returns the expert tensor that this multiplication reads from the expert cache. `None` if it
    /// is unknown, for example because `copies` doesn't contain the table with the slots yet.
    fn cached_weight(
        &mut self,
        block: &StructBlock<'_>,
        node: &RawTensor<'_>,
        copies: &Copies,
        changes: &mut WeightChanges,
    ) -> Option<WeightId> {
        let matrix = block.struct_at(node.source(0))?;
        let lookup = block.slot_lookup(node.source(2))?;
        let name = expert_cache::original_name(matrix.name(), lookup.name())?;
        let expert_bytes = matrix.size_bytes().checked_div(matrix.sizes()[2])?;
        let key = (name, expert_bytes);
        if let Some(known) = self.known_structs.cached.get(&key) {
            return Some(*known);
        }
        // The matrix only has as many experts as the cache has slots. But the table with the slot of
        // each expert shows how many experts there are.
        // ENGINE(llama.cpp b13710): src/llama-moe-cache.cpp `slot_map`, init_dev
        let experts = if lookup.operation() == self.layout.operations.get_rows {
            copies.get(&lookup.source(0))?.sizes[1]
        } else {
            // A GPU that looks up the slots itself has one table for all layers.
            let table = self.read_structs(&[lookup.source(1)]).ok()?;
            RawTensor::new(&table, self.layout.variant).sizes()[0]
        };
        let number = WeightId(self.known_structs.by_id.len());
        if number.0 >= MAX_KNOWN_STRUCTS {
            return None;
        }
        let weight = Weight {
            name: key.0.clone(),
            size_bytes: expert_bytes.saturating_mul(experts),
            experts: to_u32(experts),
            data: Address::NONE,
            ..matrix.weight(Some(Memory::ExpertCache))
        };
        self.known_structs.by_id.push(weight.clone());
        self.known_structs.cached.insert(key, number);
        changes.added.push(weight);
        Some(number)
    }

    /// Returns how this multiplication uses the expert cache that contains its matrix.
    fn cache_use(&self, block: &StructBlock<'_>, node: &RawTensor<'_>) -> CacheUse {
        let matrix = block.struct_at(node.source(0));
        let lookup = block.slot_lookup(node.source(2));
        match matrix.zip(lookup) {
            Some((matrix, lookup)) if lookup.operation() == self.layout.operations.get_rows => {
                CacheUse::Lookup {
                    slot_map: lookup.source(0),
                    slots: to_u32(expert_cache::slots(matrix.name(), matrix.sizes()[2])),
                }
            }
            _ => CacheUse::Unknown,
        }
    }

    /// Finds out where the numbers of the chosen experts come from. `ids` is the operand of the
    /// operation. If its matrix is in the expert cache, `is_cached` is set.
    fn expert_ids(
        &self,
        block: &StructBlock<'_>,
        copies: &Copies,
        ids: Address,
        is_cached: bool,
    ) -> ExpertIds {
        let operations = &self.layout.operations;
        let (input, read_from) = match block.slot_lookup(ids) {
            // In the last layer of Granite Switch, the feed-forward matrices only use the adapters of
            // the tokens that request logits. We count those of all tokens, because the probe
            // doesn't report which ones these are.
            Some(lookup) if self.looked_up_adapters(block, copies, &lookup).is_some() => {
                (lookup.source(0), None)
            }
            // The engine downloads the input of this lookup to upload the missing experts. With
            // `--moe-cache-cpu-share`, the CPU computes some of them instead. It looks up their
            // numbers in the same way, but they aren't all that were chosen.
            Some(lookup) if lookup.operation() == operations.get_rows => {
                let input = lookup.source(1);
                (input, is_cached.then_some(input))
            }
            // A GPU looks up the slots.
            Some(lookup) if is_cached => (lookup.source(0), None),
            _ => (ids, Some(ids)),
        };
        let original = copies.get(&input).and_then(|copy| copy.result);
        // For a lookup, the numbers were converted to a contiguous tensor with one dimension.
        let chosen = self.same_values(block, original.unwrap_or(input));
        ExpertIds { chosen, read_from }
    }

    /// Returns whether the struct at this address can be a weight. The model's structs can be right
    /// before those of the graph, and then some of them are taken for graph inputs.
    fn may_be_weight(&self, block: &StructBlock<'_>, at: Address) -> bool {
        block.struct_at(at).is_none_or(|tensor| {
            let buffer = tensor.buffer();
            let is_other = self.known_structs.other_buffers.contains_key(&buffer);
            let is_input = buffer.is_none() || is_other;
            tensor.operation() == self.layout.operations.none && !is_input
        })
    }

    /// Returns whether this struct has to be read to find out whether it's a weight.
    fn is_unknown(&self, block: &StructBlock<'_>, at: Address) -> bool {
        !self.known_structs.structs.contains_key(&at) && self.may_be_weight(block, at)
    }

    /// Finds the originals of the scheduler's copies. The operations no longer refer to them, but
    /// they are still leafs or nodes of the graph.
    /// ENGINE(llama.cpp b13710): ggml/src/ggml.c ggml_visit_parents_graph
    fn find_originals(
        &mut self,
        block: &StructBlock<'_>,
        nodes: &[Node<'_>],
        leaves: &[Address],
        copies: HashMap<Address, Vec<u8>>,
        whole: &impl Fn() -> bool,
        changes: &mut WeightChanges,
    ) -> Result<Copies, String> {
        if copies.is_empty() {
            return Ok(Copies::default());
        }
        let is_unknown = |at: &Address| self.is_unknown(block, *at);
        let unknown: Vec<Address> = leaves.iter().copied().filter(is_unknown).collect();
        if !unknown.is_empty() {
            self.read_unknown(block, unknown, whole, changes)?;
        }
        let mut by_name: HashMap<&[u8], WeightId> = HashMap::new();
        for leaf in leaves {
            let known = self.known_structs.structs.get(leaf);
            let Some(id) = known.and_then(|known| known.weight) else {
                continue;
            };
            let weight = &self.known_structs.by_id[id.0];
            // The engine can have an embedding table twice, for the CPU and as the output matrix in
            // GPU memory. Only the first one has to be copied for the GPU.
            if weight.memory == Some(Memory::Cpu) {
                by_name.insert(weight.name.as_bytes(), id);
            } else {
                by_name.entry(weight.name.as_bytes()).or_insert(id);
            }
        }
        let name_of = |bytes| {
            let name = RawTensor::new(bytes, self.layout.variant).original_name();
            name.filter(|name| !name.is_empty())
        };
        let mut results: HashMap<&[u8], Vec<Address>> = HashMap::new();
        results.extend(
            copies
                .values()
                .filter_map(|b| Some((name_of(b)?, Vec::new()))),
        );
        for (at, node) in nodes {
            if let Some(found) = results.get_mut(node.name()) {
                found.push(*at);
            }
        }
        // The scheduler also copies views, such as "token_types.weight (view)".
        let viewed_weight = |node: &Address| {
            let owner = block.struct_at(*node)?.view_of();
            self.known_structs.structs.get(&owner)?.weight
        };
        let copies = copies.iter().map(|(at, bytes)| {
            let name = name_of(bytes);
            let found = name.map_or(&[][..], |name| &results[name]);
            let weight = name.and_then(|name| by_name.get(name)).copied();
            // A name that occurs twice doesn't show which of the two was copied. That only matters if
            // their content is different.
            let mut contents = found.iter().map(|at| self.same_values(block, *at));
            let first = contents.next();
            let tensor = RawTensor::new(bytes, self.layout.variant);
            let copy = CopiedTensor {
                weight: weight.or_else(|| found.iter().find_map(viewed_weight)),
                result: first.filter(|first| contents.all(|other| other == *first)),
                sizes: tensor.sizes(),
                view_bytes: tensor.view_bytes(),
            };
            (*at, copy)
        });
        Ok(copies.collect())
    }

    /// Reads the unknown structs that a graph refers to, and finds out which of them are weights.
    /// Returns the structs of copies that the scheduler has made, by their address.
    fn read_unknown(
        &mut self,
        block: &StructBlock<'_>,
        mut unknown: Vec<Address>,
        whole: &impl Fn() -> bool,
        changes: &mut WeightChanges,
    ) -> Result<HashMap<Address, Vec<u8>>, String> {
        let (bytes, variant) = (self.layout.tensor_bytes, self.layout.variant);
        let mut found: HashMap<Address, Vec<u8>> = HashMap::new();
        unknown.sort_unstable();
        unknown.dedup();
        let requested = unknown.clone();
        let mut known = self.known_structs.structs.len() + self.known_structs.other_buffers.len();
        if known + unknown.len() > MAX_KNOWN_STRUCTS {
            self.known_structs.forget_others();
            known = self.known_structs.structs.len();
        }
        // Also read the tensors that these structs are views of.
        for _ in 0..MAX_VIEW_DEPTH {
            unknown.retain(|a| !a.is_none() && !found.contains_key(a));
            unknown.sort_unstable();
            unknown.dedup();
            if unknown.is_empty() {
                break;
            }
            if known + found.len() + unknown.len() > MAX_KNOWN_STRUCTS {
                return Err("too many tensors".to_owned());
            }
            let read = self
                .read_structs(&unknown)
                .map_err(|error| format!("cannot read the weights: {error}"))?;
            let records = unknown
                .iter()
                .copied()
                .zip(read.chunks_exact(bytes).map(<[u8]>::to_vec));
            found.extend(records);
            let view_of = |bytes: &Vec<u8>| RawTensor::new(bytes, variant).view_of();
            unknown = found.values().map(view_of).collect();
        }
        let tensors = found.values().map(|bytes| RawTensor::new(bytes, variant));
        let buffers = self.read_buffers(tensors.clone().map(|tensor| tensor.buffer()))?;
        // The structs of the model are never overwritten. But if the scheduler has begun the next
        // graph, a copy may have been replaced by another one, or by a view of a weight.
        let is_from_scheduler =
            |tensor: RawTensor<'_>| tensor.original_name().is_some() || !tensor.view_of().is_none();
        if tensors.clone().any(is_from_scheduler) {
            check_whole(whole)?;
        }

        let mut copies = HashMap::new();
        for at in requested {
            let mut base = at;
            // Limited like the loop above, because the views of an invalid graph can form a cycle.
            for _ in 0..MAX_VIEW_DEPTH {
                let tensor = found.get(&base).map(|r| RawTensor::new(r, variant));
                let view_of = tensor.map(|tensor| tensor.view_of());
                let Some(next) = view_of.filter(|v| !v.is_none()) else {
                    break;
                };
                base = next;
            }
            let known = self.known_structs.structs.get(&base);
            let weight = known.map(|known| known.weight).unwrap_or_else(|| {
                let bytes = found.get(&base)?;
                self.add_weight(base, bytes, &buffers, changes)
            });
            let tensor = found.get(&base).map(|bytes| RawTensor::new(bytes, variant));
            if weight.is_none() && tensor.is_some_and(|tensor| tensor.original_name().is_some()) {
                // The next graph has another copy at this address.
                copies.extend(found.get(&base).map(|bytes| (at, bytes.clone())));
                continue;
            }
            if weight.is_none() {
                let buffer = tensor.map(|tensor| tensor.buffer());
                let Some((address, (buffer, _))) = buffer.and_then(|at| buffers.get_key_value(&at))
                else {
                    // Without its buffer, we wouldn't notice when the struct is freed.
                    continue;
                };
                let others = &mut self.known_structs.other_buffers;
                others.insert(*address, buffer.clone());
                if block.struct_at(at).is_some() {
                    // The next graph can have another struct at this address, so only remember the
                    // buffer.
                    continue;
                }
            }
            for at in [base, at] {
                if let Some(bytes) = found.get(&at) {
                    let bytes = bytes.clone();
                    let known = KnownStruct { weight, bytes };
                    self.known_structs.structs.insert(at, known);
                }
            }
        }
        Ok(copies)
    }

    /// Assigns a number to the tensor if it is a weight.
    fn add_weight(
        &mut self,
        at: Address,
        bytes: &[u8],
        buffers: &Buffers,
        changes: &mut WeightChanges,
    ) -> Option<WeightId> {
        let variant = self.layout.variant;
        let record = RawTensor::new(bytes, variant);
        let (buffer, known) = (record.buffer(), buffers.get(&record.buffer()));
        let name = record.name();
        // The buffers of the expert cache have the same usage flag as those of the model.
        if expert_cache::is_cached(name) {
            return None;
        }
        // The buffers of LoRA adapters don't have the usage flag, so their weights are recognized
        // by name.
        // ENGINE(llama.cpp b13710): src/llama-adapter.cpp llama_adapter_lora_init_impl
        let adapter = name.ends_with(b".lora_a") || name.ends_with(b".lora_b");
        let marked = known.is_some_and(|(buffer, _)| buffer.usage == USAGE_WEIGHTS) || adapter;
        if record.operation() != self.layout.operations.none || !marked {
            return None;
        }
        let number = WeightId(self.known_structs.by_id.len());
        let weight = record.weight(known.and_then(|(_, data)| data.memory_of(record.data())));
        self.known_structs.by_id.push(weight.clone());
        let samples = &mut self.known_structs.samples;
        samples.entry(buffer).or_insert_with(|| Sample {
            weight: number,
            address: at,
            bytes: bytes.to_vec(),
            buffer: known.map(|(buffer, _)| buffer.clone()),
        });
        changes.added.push(weight);
        Some(number)
    }

    /// Checks whether a model or a context was freed since the last graph. The engine may have loaded
    /// another model at the same addresses, so what is known about these addresses is discarded then.
    /// Returns the sampled weights whose structs or buffers have changed.
    fn remove_unloaded(&mut self) -> Vec<WeightId> {
        let read_buffer = |at| Buffer::read(self.process, &self.layout, at).ok();
        let samples = &self.known_structs.samples;
        let piece = |sample: &Sample| (sample.address, sample.bytes.len());
        let pieces: Vec<MemoryRange> = samples.values().map(piece).collect();
        let mut now = vec![0; pieces.iter().map(|p| p.1).sum()];
        let whole = self.process.read_pieces(&pieces, &mut now);
        let bytes = self.layout.tensor_bytes;
        if whole.is_err() {
            // At least one of the structs is no longer mapped. Read them one by one, because the
            // others may be unchanged.
            for (piece, now) in pieces.iter().zip(now.chunks_exact_mut(bytes)) {
                if self.process.read_pieces(&[*piece], now).is_err() {
                    now.fill(0);
                }
            }
        }
        let samples = samples.iter().zip(now.chunks_exact(bytes));
        let is_changed = |((buffer, sample), now): &((&Address, &Sample), &[u8])| {
            sample.bytes != *now || sample.buffer != read_buffer(**buffer)
        };
        let removed = samples
            .filter(is_changed)
            .map(|((_, sample), _)| sample.weight);
        let removed: Vec<WeightId> = removed.collect();
        let mut others = self.known_structs.other_buffers.iter();
        if !removed.is_empty() {
            self.known_structs = KnownStructs::default();
        } else if others.any(|(at, buffer)| read_buffer(*at).as_ref() != Some(buffer)) {
            self.known_structs.forget_others();
        }
        removed
    }

    /// Checks whether the structs that the graph refers to are still those that were read at these
    /// addresses. If a weight has changed, its model was unloaded, and everything is looked up again.
    /// `remove_unloaded` can miss this, because the allocator doesn't always change freed memory.
    ///
    /// All these structs are leafs of the graph, because they don't have an operation. So if a node is
    /// at the address of a weight, the weight is gone as well.
    /// ENGINE(llama.cpp b8681, b13710): ggml/src/ggml.c ggml_visit_parents_graph
    /// ENGINE(ik_llama.cpp 34eb4f67): ggml/src/ggml.c ggml_visit_parents
    fn forget_replaced(
        &mut self,
        nodes: &[Node<'_>],
        leaves: &[Address],
        changes: &mut WeightChanges,
    ) -> Result<(), String> {
        let structs = &self.known_structs.structs;
        let known = |at: &Address| Some((*at, structs.get(at)?));
        let known: Vec<(Address, &KnownStruct)> = leaves.iter().filter_map(known).collect();
        let addresses: Vec<Address> = known.iter().map(|(at, _)| *at).collect();
        let ranges = struct_ranges(&addresses, self.layout.tensor_bytes);
        self.known_buffer
            .resize(ranges.iter().map(|(_, bytes)| bytes).sum(), 0);
        let read = self.process.read_pieces(&ranges, &mut self.known_buffer);
        read.map_err(|error| format!("cannot read the weights: {error}"))?;
        let now = StructBlock::new(&ranges, &self.known_buffer, &self.layout);
        let is_replaced = |(at, known): &&(Address, &KnownStruct)| {
            now.bytes_at(*at).is_none_or(|now| known.bytes != now)
        };
        let replaced = known.iter().filter(is_replaced).map(|(_, known)| *known);
        // A view of a weight is a part of the graph, so another operation can be at its address in the
        // next graph.
        let is_weight = |known: &&KnownStruct| {
            let tensor = RawTensor::new(&known.bytes, self.layout.variant);
            known.weight.is_some() && tensor.view_of().is_none()
        };
        let overwritten = nodes.iter().filter_map(|(at, _)| structs.get(at));
        let replaced = replaced.chain(overwritten.filter(is_weight));
        let replaced: Vec<Option<WeightId>> = replaced.map(|known| known.weight).collect();
        let removed: Vec<WeightId> = replaced.iter().copied().flatten().collect();
        if !removed.is_empty() {
            self.known_structs = KnownStructs::default();
            changes.removed = removed;
        } else if !replaced.is_empty() {
            self.known_structs.forget_others();
        }
        Ok(())
    }

    /// Reads the structs at these addresses and returns them one after the other.
    fn read_structs(&self, addresses: &[Address]) -> io::Result<Vec<u8>> {
        let ranges = struct_ranges(addresses, self.layout.tensor_bytes);
        let mut buffer = vec![0; ranges.iter().map(|(_, bytes)| bytes).sum()];
        self.process.read_pieces(&ranges, &mut buffer)?;
        let block = StructBlock::new(&ranges, &buffer, &self.layout);
        let mut records = Vec::with_capacity(self.layout.tensor_bytes * addresses.len());
        for at in addresses {
            let record = block.bytes_at(*at).ok_or(io::ErrorKind::InvalidData)?;
            records.extend_from_slice(record);
        }
        Ok(records)
    }

    /// Reads the buffers at these addresses. The same one can occur more than once.
    fn read_buffers(&self, addresses: impl Iterator<Item = Address>) -> Result<Buffers, String> {
        let mut addresses: Vec<Address> = addresses.filter(|at| !at.is_none()).collect();
        addresses.sort_unstable();
        addresses.dedup();
        let one = |at: Address| {
            let buffer = Buffer::read(self.process, &self.layout, at)?;
            let data = buffer.data(self.process, &self.layout)?;
            Ok((at, (buffer, data)))
        };
        let buffers: io::Result<Buffers> = addresses.into_iter().map(one).collect();
        buffers.map_err(|error| format!("cannot read the buffers: {error}"))
    }
}

/// Returns the memory ranges that contain the nodes of a graph and its inputs. Usually that's a
/// single one, but the views of the matrices in the expert cache are in another part of the memory.
/// ENGINE(llama.cpp b13710): src/llama-moe-cache.cpp init_ctx
fn graph_ranges(nodes: &[Address], leaves: &[Address], struct_bytes: usize) -> Vec<MemoryRange> {
    let mut ranges = struct_ranges(nodes, struct_bytes);
    // Leafs inside of a range are copied anyway.
    let is_input = |leaf: &&Address| {
        let next = ranges.get(ranges.partition_point(|(start, _)| start <= *leaf));
        next.is_some_and(|(start, _)| start.0 - leaf.0 < INPUTS_BYTES)
    };
    let inputs: Vec<Address> = leaves.iter().filter(is_input).copied().collect();
    ranges.extend(struct_ranges(&inputs, struct_bytes));
    join_ranges(&mut ranges);
    ranges
}

/// Returns the memory ranges that contain the structs at these addresses, in ascending order.
///
/// The engine may be about to overwrite the structs, so this doesn't sort the addresses. Most of
/// them are close to the one before, because the engine allocates the nodes of a graph almost in
/// the order in which it computes them. That leaves only a few ranges to sort.
fn struct_ranges(addresses: &[Address], struct_bytes: usize) -> Vec<MemoryRange> {
    let mut ranges: Vec<MemoryRange> = Vec::new();
    for at in addresses {
        let new = (*at, struct_bytes);
        if let Some(last) = ranges.last_mut()
            && let Some(joined) = join(*last, new)
        {
            *last = joined;
        } else {
            ranges.push(new);
        }
    }
    join_ranges(&mut ranges);
    ranges
}

/// Sorts the ranges and joins those that are close together.
fn join_ranges(ranges: &mut Vec<MemoryRange>) {
    ranges.sort_unstable();
    ranges.dedup_by(|next, previous| {
        let joined = join(*previous, *next);
        *previous = joined.unwrap_or(*previous);
        joined.is_some()
    });
}

/// Returns the range that contains both ranges, or `None` if the gap between them is too large.
fn join(one: MemoryRange, other: MemoryRange) -> Option<MemoryRange> {
    let ((start, bytes), (next, next_bytes)) = (one.min(other), one.max(other));
    let distance = usize::try_from(next.0 - start.0).ok()?;
    let is_near = distance <= bytes + MAX_GAP_BYTES;
    is_near.then(|| (start, bytes.max(distance + next_bytes)))
}

/// Returns the beginning of a tensor's name up to the number of the layer, such as `blk.3`.
fn layer_of(name: &str) -> &str {
    let end = name.match_indices('.').nth(1).map_or(0, |(at, _)| at);
    &name[..end]
}

/// Returns whether a GPU computes this operation, or another device that isn't the CPU. The result
/// is always in the memory of the device that computes it. `buffers` contains the node's buffer.
fn is_on_gpu(node: &RawTensor<'_>, buffers: &Buffers) -> bool {
    let buffer = buffers.get(&node.buffer());
    buffer.is_some_and(|(_, data)| data.memory_of(node.data()) != Some(Memory::Cpu))
}

/// Returns whether this is the KV cache or the recurrent state of a layer, or a view of them.
/// ENGINE(llama.cpp b13710): src/llama-kv-cache.cpp "cache_%sk_l%d",
/// src/llama-memory-recurrent.cpp "cache_r_l%d"
fn is_cache(node: &RawTensor<'_>) -> bool {
    node.name().starts_with(b"cache_")
}

fn check_whole(whole: &impl Fn() -> bool) -> Result<(), String> {
    match whole() {
        true => Ok(()),
        false => Err("the engine has started a new graph".to_owned()),
    }
}

#[cfg(test)]
mod tests {
    use std::{cell::Cell, time::Duration};

    use super::*;
    use crate::{
        buffer::tests::{CONTEXT, SIZE, USAGE, VULKAN, layout},
        files::tests::cpu_time,
        ggml::{IK_LLAMA_CPP, LLAMA_CPP, Operations, tensor},
    };

    const NONE: u32 = 0;
    const LOOK_UP: u32 = 1;
    const EXPERTS: u32 = 2;
    const ADD_EXPERTS: u32 = 3;
    const VIEW: u32 = 4;
    const MULTIPLY: u32 = 5;
    const UP_AND_GATE: u32 = 6;
    const RESHAPE: u32 = 7;
    const CONTINUOUS: u32 = 8;
    const CUSTOM: u32 = 9;
    const COPY: u32 = 10;
    const SCALE: u32 = 11;
    /// `GGML_TENSOR_FLAG_COMPUTE` in llama.cpp, but `GGML_TENSOR_FLAG_CROSS_SPLIT` in ik_llama.cpp.
    const FLAG: u32 = 16;
    /// The data of all tensors.
    const DATA: Address = Address(0x1000);

    fn as_u64(bytes: usize) -> u64 {
        u64::try_from(bytes).unwrap()
    }

    fn graph_reader() -> GraphReader {
        graph_reader_for(&LLAMA_CPP)
    }

    fn graph_reader_for(variant: &'static Variant) -> GraphReader {
        let operations = Operations {
            count: 12,
            none: NONE,
            get_rows: LOOK_UP,
            mul_mat_id: EXPERTS,
            add_id: Some(ADD_EXPERTS),
            moe_up_gate: Some(UP_AND_GATE),
            views: [VIEW, RESHAPE, VIEW, VIEW],
            same_values: [RESHAPE, CONTINUOUS],
            copy: COPY,
            scale: SCALE,
        };
        let layout = Layout {
            variant,
            tensor_bytes: *variant.tensor_bytes.start(),
            operations,
            ..layout()
        };
        GraphReader::new(Process::current(), layout)
    }

    /// Fields of a `ggml_tensor` for a test.
    #[derive(Clone, Default)]
    struct NewTensor<'a> {
        name: &'a str,
        ty: u32,
        operation: u32,
        parameters: [f32; 2],
        is_disabled: bool,
        sizes: [u64; 4],
        buffer: Address,
        view_of: Address,
        sources: &'a [Address],
    }

    /// Memory of the test process that plays the role of the engine's memory.
    struct TestMemory {
        bytes: Vec<u8>,
        used: usize,
        variant: &'static Variant,
    }

    impl TestMemory {
        fn new() -> TestMemory {
            TestMemory::with_variant(&LLAMA_CPP)
        }

        fn with_variant(variant: &'static Variant) -> TestMemory {
            TestMemory {
                bytes: vec![0; 256 << 10],
                used: 0,
                variant,
            }
        }

        fn address(&self, at: usize) -> Address {
            Address(as_u64(self.bytes.as_ptr().addr() + at))
        }

        fn index(&self, address: Address) -> usize {
            usize::try_from(address.0).unwrap() - self.bytes.as_ptr().addr()
        }

        fn write(&mut self, at: usize, bytes: &[u8]) {
            self.bytes[at..at + bytes.len()].copy_from_slice(bytes);
        }

        fn append(&mut self, bytes: &[u8]) -> Address {
            let at = self.used;
            self.write(at, bytes);
            self.used += bytes.len().next_multiple_of(16);
            self.address(at)
        }

        /// Adds a buffer in CPU memory.
        fn add_buffer(&mut self, size: u64, usage: u32) -> Address {
            let mut bytes = [0; USAGE + 8];
            bytes[CONTEXT..][..8].copy_from_slice(&DATA.0.to_le_bytes());
            bytes[SIZE..][..8].copy_from_slice(&size.to_le_bytes());
            bytes[USAGE..][..4].copy_from_slice(&usage.to_le_bytes());
            self.append(&bytes)
        }

        /// Adds a buffer in the memory of a GPU.
        fn add_gpu_buffer(&mut self, size: u64, usage: u32) -> Address {
            let get_base = self.append(&VULKAN);
            let buffer = self.add_buffer(size, usage);
            let function = self.index(buffer) + LLAMA_CPP.buffer_functions[1];
            self.write(function, &get_base.0.to_le_bytes());
            buffer
        }

        fn add_tensor(&mut self, new: &NewTensor<'_>) -> Address {
            let variant = self.variant;
            let mut bytes = vec![0; *variant.tensor_bytes.start()];
            let mut set =
                |at: usize, value: &[u8]| bytes[at..at + value.len()].copy_from_slice(value);
            set(tensor::TYPE, &new.ty.to_le_bytes());
            set(tensor::OPERATION, &new.operation.to_le_bytes());
            for (i, parameter) in new.parameters.iter().enumerate() {
                set(tensor::PARAMETERS + 4 * i, &parameter.to_le_bytes());
            }
            if !new.is_disabled {
                set(tensor::FLAGS, &FLAG.to_le_bytes());
            }
            let mut distance = 4_u64;
            for (i, size) in new.sizes.iter().enumerate() {
                set(tensor::SIZES + 8 * i, &size.to_le_bytes());
                set(tensor::STRIDES + 8 * i, &distance.to_le_bytes());
                distance *= size;
            }
            set(tensor::BUFFER, &new.buffer.0.to_le_bytes());
            set(variant.view_of, &new.view_of.0.to_le_bytes());
            set(variant.data, &DATA.0.to_le_bytes());
            set(variant.name_at, new.name.as_bytes());
            for (i, source) in new.sources.iter().enumerate() {
                set(variant.sources + 8 * i, &source.0.to_le_bytes());
            }
            self.append(&bytes)
        }

        fn add_graph(&mut self, nodes: &[Address], leaves: &[Address]) -> Address {
            let bytes = |addresses: &[Address]| {
                addresses
                    .iter()
                    .flat_map(|a| a.0.to_le_bytes())
                    .collect::<Vec<u8>>()
            };
            let (n_nodes, n_leafs) = (to_u32(as_u64(nodes.len())), to_u32(as_u64(leaves.len())));
            let (nodes, leaves) = (self.append(&bytes(nodes)), self.append(&bytes(leaves)));
            let variant = self.variant;
            let mut head = vec![0; variant.leafs + 8];
            let mut set =
                |at: usize, value: &[u8]| head[at..at + value.len()].copy_from_slice(value);
            set(variant.graph_size, &n_nodes.max(64).to_le_bytes());
            set(variant.n_nodes, &n_nodes.to_le_bytes());
            set(variant.n_leafs, &n_leafs.to_le_bytes());
            set(variant.nodes, &nodes.0.to_le_bytes());
            set(variant.leafs, &leaves.0.to_le_bytes());
            self.append(&head)
        }
    }

    /// Adds an operation with this name, such as `result_output` for the logits.
    fn add_result(memory: &mut TestMemory, name: &'static str) -> Address {
        memory.add_tensor(&NewTensor {
            name,
            operation: MULTIPLY,
            sizes: [1; 4],
            ..NewTensor::default()
        })
    }

    /// A weight, directly followed by a graph with a single node that multiplies it with the
    /// tokens.
    struct SmallGraph {
        memory: TestMemory,
        /// The buffer of the weight.
        buffer: Address,
        weight: Address,
        node: Address,
        graph: Address,
    }

    fn small_graph() -> SmallGraph {
        let mut memory = TestMemory::new();
        let buffer = memory.add_buffer(1 << 20, USAGE_WEIGHTS);
        small_graph_in(memory, buffer, "a.weight")
    }

    fn small_graph_in(mut memory: TestMemory, buffer: Address, name: &str) -> SmallGraph {
        let weight = memory.add_tensor(&NewTensor {
            name,
            sizes: [8, 4, 1, 1],
            buffer,
            ..NewTensor::default()
        });
        let (sizes, inputs) = ([3, 1, 1, 1], memory.add_buffer(4096, 0));
        let tokens = memory.add_tensor(&NewTensor {
            name: "inp_tokens",
            sizes,
            buffer: inputs,
            ..NewTensor::default()
        });
        let sources = &[weight, tokens];
        let node = memory.add_tensor(&NewTensor {
            operation: MULTIPLY,
            sizes,
            sources,
            ..NewTensor::default()
        });
        let graph = memory.add_graph(&[node], &[weight, tokens]);
        SmallGraph {
            memory,
            buffer,
            weight,
            node,
            graph,
        }
    }

    #[test]
    fn weights_are_listed_once_per_kind_of_access() {
        let mut memory = TestMemory::new();
        let (model, cache) = (
            memory.add_buffer(1 << 20, USAGE_WEIGHTS),
            memory.add_buffer(4096, 0),
        );
        let weight = |memory: &mut TestMemory, name, sizes| {
            memory.add_tensor(&NewTensor {
                name,
                sizes,
                buffer: model,
                ..NewTensor::default()
            })
        };
        let table = weight(&mut memory, "table", [8, 100, 1, 1]);
        let gate = weight(&mut memory, "gate_exps", [8, 4, 16, 1]);
        let up = weight(&mut memory, "up_exps", [8, 4, 16, 1]);
        let bias = weight(&mut memory, "bias_exps", [8, 16, 1, 1]);
        let unused = weight(&mut memory, "unused", [8, 8, 1, 1]);
        let same_table = memory.add_tensor(&NewTensor {
            operation: VIEW,
            view_of: table,
            sizes: [8, 100, 1, 1],
            ..NewTensor::default()
        });
        let kept = memory.add_tensor(&NewTensor {
            name: "cache_k_l0",
            buffer: cache,
            ..NewTensor::default()
        });
        // The graph isn't next to the structs that it refers to.
        memory.used += 8192;
        let shown = memory.add_tensor(&NewTensor {
            name: "cache_k_l0 (view)",
            operation: VIEW,
            view_of: kept,
            buffer: cache,
            ..NewTensor::default()
        });
        let one = [1, 1, 1, 1];
        let input = |memory: &mut TestMemory, name, sizes| {
            memory.add_tensor(&NewTensor {
                name,
                sizes,
                ..NewTensor::default()
            })
        };
        let tokens = input(&mut memory, "inp_tokens", [5, 1, 1, 1]);
        let outputs = input(&mut memory, "out_ids", [2, 1, 1, 1]);
        let ids = input(&mut memory, "numbers", [3, 5, 1, 1]);
        let mut node = |operation, sizes, is_disabled, sources: &[Address]| {
            memory.add_tensor(&NewTensor {
                operation,
                sizes,
                is_disabled,
                sources,
                ..NewTensor::default()
            })
        };
        let nodes = [
            node(LOOK_UP, one, false, &[table, tokens]),
            shown,
            node(MULTIPLY, one, false, &[shown, tokens]),
            node(EXPERTS, one, false, &[gate, tokens, ids]),
            node(ADD_EXPERTS, one, false, &[tokens, bias, ids]),
            node(EXPERTS, one, false, &[up, tokens, ids]),
            // The embedding table again, as a matrix and through a view.
            node(MULTIPLY, one, false, &[same_table, tokens]),
            node(MULTIPLY, one, false, &[same_table, tokens]),
            // The engine doesn't compute these three.
            node(MULTIPLY, one, true, &[unused, tokens]),
            node(MULTIPLY, [8, 0, 1, 1], false, &[unused, tokens]),
            node(VIEW, one, false, &[unused]),
            add_result(&mut memory, "result_output"),
        ];
        let graph = memory.add_graph(&nodes, &[table, tokens, outputs, ids]);
        let mut graphs = graph_reader();
        let (read, changes) = graphs.read(graph, || true);

        let id_of =
            |name: &str| WeightId(changes.added.iter().position(|w| w.name == name).unwrap());
        assert_eq!(changes.added.len(), 4);
        assert!(changes.removed.is_empty());
        let expected = Graph {
            reads: vec![
                (id_of("table"), Access::Rows),
                (id_of("gate_exps"), Access::Experts),
                (id_of("bias_exps"), Access::Experts),
                (id_of("up_exps"), Access::Experts),
                (id_of("table"), Access::Whole),
            ],
            selections: vec![Selection {
                ids: vec![ids],
                is_grouped: false,
                undivided_ids: None,
                weight: id_of("gate_exps"),
                used_per_token: 3,
                experts: 16,
                tokens: 5,
                matrices: Some((DATA, 4 * 8 * 4)),
                uses_gpu: false,
                is_traceable: true,
                cache: CacheUse::None,
            }],
            rows: vec![(id_of("table"), 5)],
            token_ids: Some(tokens),
            tokens: Some(5),
            computes_logits: true,
            outputs: Some(2),
            ends_on_gpu: false,
            cache_bytes: Some(4096),
            uses_expert_cache: false,
            has_unknown_experts: false,
            skips_adapter_lookup: false,
        };
        assert_eq!(read.as_ref(), Ok(&expected));
        assert_eq!(
            changes.added[id_of("gate_exps").0].size_bytes,
            4 * 8 * 4 * 16
        );
        // Nothing is new when the same graph is read again.
        assert_eq!(
            graphs.read(graph, || true),
            (Ok(expected), WeightChanges::default())
        );
    }

    /// A benchmark creates a new context for each measurement, and `llama-server` has a second one
    /// for a draft model.
    #[test]
    fn cache_size_only_includes_the_context_of_the_graph() {
        let mut memory = TestMemory::new();
        // The first context has a cache on two devices, and the last one has none.
        let contexts = [&[4096, 8192][..], &[16384], &[]].map(|sizes| {
            let caches = sizes.iter().map(|bytes| {
                let new = NewTensor {
                    name: "cache_k_l0",
                    buffer: memory.add_buffer(*bytes, 0),
                    ..NewTensor::default()
                };
                (memory.add_tensor(&new), new)
            });
            let caches: Vec<(Address, NewTensor<'_>)> = caches.collect();
            memory.used += 80 << 10;
            let tokens = memory.add_tensor(&NewTensor::default());
            let views = caches.into_iter().map(|(cache, new)| {
                memory.add_tensor(&NewTensor {
                    name: "cache_k_l0 (view)",
                    operation: VIEW,
                    view_of: cache,
                    ..new
                })
            });
            let mut nodes: Vec<Address> = views.collect();
            nodes.push(memory.add_tensor(&NewTensor {
                operation: MULTIPLY,
                sizes: [1; 4],
                sources: &nodes,
                ..NewTensor::default()
            }));
            memory.add_graph(&nodes, &[tokens])
        });
        let mut graphs = graph_reader();
        let sizes = contexts.map(|graph| graphs.read(graph, || true).0.unwrap().cache_bytes);
        assert_eq!(sizes, [Some(12288), Some(16384), None]);
    }

    /// Adds a graph with a KV cache in this buffer. Returns the view of the cache, and the graph.
    fn add_graph_with_cache(memory: &mut TestMemory, buffer: Address) -> (Address, Address) {
        let new = NewTensor {
            name: "cache_k_l0",
            sizes: [8, 4, 1, 1],
            buffer,
            ..NewTensor::default()
        };
        let cache = memory.add_tensor(&new);
        memory.used += 80 << 10;
        let view = memory.add_tensor(&NewTensor {
            operation: VIEW,
            view_of: cache,
            ..new
        });
        let node = memory.add_tensor(&NewTensor {
            operation: MULTIPLY,
            sizes: [1; 4],
            sources: &[view],
            ..NewTensor::default()
        });
        (view, memory.add_graph(&[view, node], &[cache]))
    }

    /// The engine has freed the context right after a short pass, and the memory of the buffer's
    /// struct contains something else now.
    #[test]
    fn cache_size_is_unknown_if_the_context_is_already_freed() {
        let mut memory = TestMemory::new();
        let buffer = memory.add_buffer(4096, 0);
        let (_, graph) = add_graph_with_cache(&mut memory, buffer);
        let size = || graph_reader().read(graph, || true).0.unwrap().cache_bytes;
        assert_eq!(size(), Some(4096));
        memory.write(memory.index(buffer) + SIZE, &0_u64.to_le_bytes());
        assert_eq!(size(), None);
    }

    /// The buffer contains the size of the largest part.
    #[test]
    fn cache_size_is_unknown_if_the_cache_is_split_between_gpus() {
        let mut memory = TestMemory::new();
        let buffer = memory.add_gpu_buffer(4096, 0);
        let (view, graph) = add_graph_with_cache(&mut memory, buffer);
        let size = || graph_reader().read(graph, || true).0.unwrap().cache_bytes;
        assert_eq!(size(), Some(4096));
        let data = memory.index(view) + LLAMA_CPP.data;
        memory.write(data, &0x2000_0000_0000_0000_u64.to_le_bytes());
        assert_eq!(size(), None);
    }

    /// As in the graph of a prediction head.
    #[test]
    fn unnamed_token_ids_are_recognized_by_the_embedding_table() {
        let mut memory = TestMemory::new();
        let buffer = memory.add_buffer(1 << 20, USAGE_WEIGHTS);
        let tables = ["position_embd.weight", "token_embd.weight"].map(|name| {
            memory.add_tensor(&NewTensor {
                name,
                sizes: [8, 100, 1, 1],
                buffer,
                ..NewTensor::default()
            })
        });
        memory.used += 80 << 10;
        let mut add = |name, operation, sources: &[Address]| {
            memory.add_tensor(&NewTensor {
                name,
                operation,
                sizes: [5, 1, 1, 1],
                sources,
                ..NewTensor::default()
            })
        };
        let [positions, tokens] = ["leaf_1", "leaf_2"].map(|name| add(name, NONE, &[]));
        let candidates = add("node_0", MULTIPLY, &[positions]);
        let lookups = [
            add("node_1", LOOK_UP, &[tables[0], positions]),
            // The graph calculates these tokens itself.
            add("node_2", LOOK_UP, &[tables[1], candidates]),
            add("node_3", LOOK_UP, &[tables[1], tokens]),
        ];
        let leaves = [tables[0], positions, tables[1], tokens];
        let found = [&lookups[..2], &lookups].map(|lookups| {
            let nodes = [&[candidates], lookups].concat();
            let graph = memory.add_graph(&nodes, &leaves);
            let graph = graph_reader().read(graph, || true).0.unwrap();
            (graph.token_ids, graph.tokens)
        });
        assert_eq!(found, [(None, None), (Some(tokens), Some(5))]);
    }

    /// With Vulkan, the data of a tensor is given as an offset, which isn't an address.
    #[test]
    fn experts_in_gpu_memory_have_no_address() {
        let mut memory = TestMemory::new();
        let buffer = memory.add_gpu_buffer(1 << 20, USAGE_WEIGHTS);
        let tensors = [
            ("gate_exps", [8, 4, 16, 1], buffer),
            ("inp_tokens", [5, 1, 1, 1], Address::NONE),
            ("ids", [3, 5, 1, 1], Address::NONE),
        ];
        let sources = tensors.map(|(name, sizes, buffer)| {
            memory.add_tensor(&NewTensor {
                name,
                sizes,
                buffer,
                ..NewTensor::default()
            })
        });
        let node = memory.add_tensor(&NewTensor {
            operation: EXPERTS,
            sizes: [1; 4],
            sources: &sources,
            ..NewTensor::default()
        });
        let graph = memory.add_graph(&[node], &sources[1..]);
        let (graph, changes) = graph_reader().read(graph, || true);
        let memory: Vec<_> = changes.added.iter().map(|weight| weight.memory).collect();
        assert_eq!(memory, [Some(Memory::GpuOffset)]);
        let selections = graph.unwrap().selections;
        let matrices: Vec<_> = selections.iter().map(|known| known.matrices).collect();
        assert_eq!(matrices, [None]);
    }

    /// The engine keeps the experts in main memory (`--cpu-moe`), and the GPU computes them.
    #[test]
    fn copy_of_the_scheduler_counts_as_the_original() {
        const USAGE_COMPUTE: u32 = 2;
        let mut memory = TestMemory::new();
        let model = memory.add_buffer(1 << 20, USAGE_WEIGHTS);
        let gpu = memory.add_gpu_buffer(4096, USAGE_COMPUTE);
        let new = |name, sizes, buffer| NewTensor {
            name,
            sizes,
            buffer,
            ..NewTensor::default()
        };
        let sizes = [8, 4, 16, 1];
        let originals =
            ["up_exps", "down_exps"].map(|name| memory.add_tensor(&new(name, sizes, model)));
        // The structs of the scheduler are neither next to those of the model nor to the graph.
        memory.used += 80 << 10;
        let copy = memory.add_tensor(&new("Vulkan0#up_exps#s1", sizes, gpu));
        let ids = memory.add_tensor(&new("Vulkan0#ids#0", [3, 5, 1, 1], gpu));
        memory.used += 80 << 10;
        let tokens = memory.add_tensor(&new("inp_tokens", [5, 1, 1, 1], gpu));
        let node = memory.add_tensor(&NewTensor {
            operation: EXPERTS,
            sources: &[copy, tokens, ids],
            ..new("result", [1; 4], gpu)
        });
        let graph = memory.add_graph(&[node], &[originals[0], originals[1], tokens]);
        let mut graphs = graph_reader();
        let (first, changes) = graphs.read(graph, || true);
        let names: Vec<&str> = changes.added.iter().map(|weight| &*weight.name).collect();
        assert_eq!(names, ["up_exps", "down_exps"]);
        let first = first.unwrap();
        assert_eq!(first.reads, [(WeightId(0), Access::Experts)]);
        let selection = Selection {
            ids: vec![ids],
            is_grouped: false,
            undivided_ids: None,
            weight: WeightId(0),
            used_per_token: 3,
            experts: 16,
            tokens: 5,
            matrices: None,
            uses_gpu: true,
            is_traceable: true,
            cache: CacheUse::None,
        };
        assert_eq!(first.selections, [selection]);

        // The engine overwrites the copy while it is being read. A view of a weight can be at the
        // same address.
        let copy = memory.index(copy);
        let set_name = |memory: &mut TestMemory, name: &[u8]| {
            memory.write(copy + LLAMA_CPP.name_at, name);
        };
        set_name(&mut memory, b"up_exps (view)\0");
        memory.write(copy + LLAMA_CPP.view_of, &originals[0].0.to_le_bytes());
        let calls = Cell::new(0);
        let whole = || calls.replace(calls.get() + 1) == 0;
        assert!(graphs.read(graph, whole).0.is_err());
        // The next graph has a copy of another weight there.
        set_name(&mut memory, b"Vulkan0#down_exps#s1\0");
        memory.write(copy + LLAMA_CPP.view_of, &[0; 8]);
        let (second, changes) = graphs.read(graph, || true);
        assert_eq!(second.unwrap().reads, [(WeightId(1), Access::Experts)]);
        assert!(changes.added.is_empty() && changes.removed.is_empty());
    }

    /// An option for benchmarks replaces the router's choice with the same random experts in every
    /// layer.
    #[test]
    fn layers_with_shared_expert_ids_have_separate_selections() {
        let mut memory = TestMemory::new();
        let model = memory.add_buffer(1 << 20, USAGE_WEIGHTS);
        let new = |name, sizes| NewTensor {
            name,
            sizes,
            ..NewTensor::default()
        };
        let experts = ["blk.0.ffn_up_exps.weight", "blk.1.ffn_up_exps.weight"].map(|name| {
            memory.add_tensor(&NewTensor {
                buffer: model,
                ..new(name, MATRICES)
            })
        });
        memory.used += 80 << 10;
        let shared = memory.add_tensor(&new("inp_moe_ids", IDS));
        let mut nodes = Vec::new();
        let ids = experts.map(|experts| {
            let ids = memory.add_tensor(&NewTensor {
                operation: CONTINUOUS,
                sources: &[shared],
                ..new("", IDS)
            });
            let product = memory.add_tensor(&NewTensor {
                operation: EXPERTS,
                sources: &[experts, shared, ids],
                ..new("", [1; 4])
            });
            nodes.extend([ids, product]);
            ids
        });
        let graph = memory.add_graph(&nodes, &[experts[0], experts[1], shared]);
        let graph = graph_reader().read(graph, || true).0.unwrap();
        let selections = graph.selections.iter().map(|s| (s.weight, &s.ids[..]));
        let expected = [(WeightId(0), &ids[..1]), (WeightId(1), &ids[1..])];
        assert_eq!(selections.collect::<Vec<_>>(), expected);
    }

    /// BERT adds a row of a table to the embeddings. The table is in main memory, and the GPU
    /// computes the sum.
    #[test]
    fn copied_view_counts_as_its_weight() {
        let mut memory = TestMemory::new();
        let model = memory.add_buffer(1 << 20, USAGE_WEIGHTS);
        let gpu = memory.add_gpu_buffer(4096, 0);
        let new = |name, sizes, buffer| NewTensor {
            name,
            sizes,
            buffer,
            ..NewTensor::default()
        };
        let table = memory.add_tensor(&new("token_types.weight", [8, 2, 1, 1], model));
        memory.used += 80 << 10;
        let copy = new("Vulkan0#token_types.weight (view)#s1", [8, 1, 1, 1], gpu);
        let copy = memory.add_tensor(&copy);
        memory.used += 80 << 10;
        let tokens = memory.add_tensor(&new("inp_tokens", [5, 1, 1, 1], gpu));
        let row = memory.add_tensor(&NewTensor {
            operation: VIEW,
            view_of: table,
            sources: &[table],
            ..new("token_types.weight (view)", [8, 1, 1, 1], model)
        });
        let sum = memory.add_tensor(&NewTensor {
            operation: MULTIPLY,
            sources: &[tokens, copy],
            ..new("inp_embd", [8, 5, 1, 1], gpu)
        });
        // Some models use two rows, whose views have the same name.
        for nodes in [&[row, sum][..], &[row, row, sum]] {
            let graph = memory.add_graph(nodes, &[tokens, table]);
            let (graph, changes) = graph_reader().read(graph, || true);
            assert_eq!(changes.added[0].name, "token_types.weight");
            let graph = graph.unwrap();
            assert_eq!(graph.reads, [(WeightId(0), Access::Rows)]);
            assert_eq!(graph.rows, [(WeightId(0), 1)]);
        }
    }

    /// Some graphs read a row without looking it up, for example the one of the padding token.
    #[test]
    fn rows_are_counted_if_they_are_read_through_a_view() {
        let reads = |sizes, strides: [u64; 4]| {
            let mut memory = TestMemory::new();
            let model = memory.add_buffer(1 << 20, USAGE_WEIGHTS);
            let table = memory.add_tensor(&NewTensor {
                name: "per_layer_token_embd.weight",
                sizes: [8, 100, 1, 1],
                buffer: model,
                ..NewTensor::default()
            });
            memory.used += 80 << 10;
            let view = memory.add_tensor(&NewTensor {
                operation: VIEW,
                sizes,
                view_of: table,
                sources: &[table],
                ..NewTensor::default()
            });
            for (i, stride) in strides.iter().enumerate() {
                let at = memory.index(view) + tensor::STRIDES + 8 * i;
                memory.write(at, &stride.to_le_bytes());
            }
            let sum = memory.add_tensor(&NewTensor {
                operation: MULTIPLY,
                sizes,
                sources: &[view],
                ..NewTensor::default()
            });
            let graph = memory.add_graph(&[view, sum], &[table]);
            let graph = graph_reader().read(graph, || true).0.unwrap();
            assert_eq!(graph.token_ids, None);
            (graph.reads, graph.rows)
        };
        let rows = |count| {
            let id = WeightId(0);
            (vec![(id, Access::Rows)], vec![(id, count)])
        };
        let whole = (vec![(WeightId(0), Access::Whole)], Vec::new());
        assert_eq!(reads([8, 1, 1, 1], [4, 32, 32, 32]), rows(1));
        assert_eq!(reads([8, 3, 1, 1], [4, 32, 96, 96]), rows(3));
        // The first half of every row, and the whole table with its dimensions in reverse order
        assert_eq!(reads([4, 100, 1, 1], [4, 32, 3200, 3200]), whole);
        assert_eq!(reads([1, 1, 100, 8], [3200, 3200, 32, 4]), whole);
    }

    /// Builds graphs with the expert cache (`--moe-cache-mib`). Layer 3 has 16 experts, and the cache
    /// has room for six of them. Five tokens use three experts each.
    struct CacheGraph {
        memory: TestMemory,
        /// Buffers in GPU memory, for the cache and for the results of the operations.
        cache: Address,
        gpu: Address,
        cpu: Address,
        /// The matrix with the original experts in main memory.
        original: Address,
        /// The part of the cache that belongs to the layer.
        cached: Address,
        tokens: Address,
        /// The result of the router, and the same numbers as a vector.
        chosen: Address,
        vector: Address,
        /// The scheduler's copies of the slot numbers for the GPU and of `vector` for the CPU.
        slot_map: Address,
        copied_vector: Address,
        nodes: Vec<Address>,
    }

    const MATRICES: [u64; 4] = [8, 4, 16, 1];
    const IDS: [u64; 4] = [3, 5, 1, 1];
    const VECTOR: [u64; 4] = [15, 1, 1, 1];
    const LOOKED_UP: [u64; 4] = [1, 15, 1, 1];

    impl CacheGraph {
        fn new() -> CacheGraph {
            let mut memory = TestMemory::new();
            let model = memory.add_buffer(1 << 20, USAGE_WEIGHTS);
            let cache = memory.add_gpu_buffer(1 << 20, USAGE_WEIGHTS);
            let gpu = memory.add_gpu_buffer(4096, 0);
            let cpu = memory.add_buffer(4096, 0);
            let new = |name, sizes, buffer| NewTensor {
                name,
                sizes,
                buffer,
                ..NewTensor::default()
            };
            let original = memory.add_tensor(&new("blk.3.up_exps.weight", MATRICES, model));
            let all_layers = new("moe_cache.0.blk.2.up_exps.weight", [8, 4, 7, 1], cache);
            let all_layers = memory.add_tensor(&all_layers);
            let cached = memory.add_tensor(&NewTensor {
                operation: VIEW,
                view_of: all_layers,
                sources: &[all_layers],
                ..new("moe_cache.blk.3.up_exps.weight", [8, 4, 6, 1], cache)
            });
            memory.used += 80 << 10;
            let slot_map = new("Vulkan0#moe_cache.slot_map-3#s1", [1, 16, 1, 1], gpu);
            let slot_map = memory.add_tensor(&slot_map);
            let copied_vector = new("CPU#ffn_moe_topk-3 (reshaped)#0", VECTOR, cpu);
            let copied_vector = memory.add_tensor(&copied_vector);
            memory.used += 80 << 10;
            let tokens = memory.add_tensor(&new("inp_tokens", [5, 1, 1, 1], gpu));
            let mut graph = CacheGraph {
                memory,
                cache,
                gpu,
                cpu,
                original,
                cached,
                tokens,
                chosen: Address::NONE,
                vector: Address::NONE,
                slot_map,
                copied_vector,
                nodes: vec![cached],
            };
            graph.chosen = graph.add("ffn_moe_topk-3", MULTIPLY, IDS, &[tokens]);
            graph
        }

        fn add(
            &mut self,
            name: &str,
            operation: u32,
            sizes: [u64; 4],
            sources: &[Address],
        ) -> Address {
            let is_view = [VIEW, RESHAPE].contains(&operation);
            let node = self.memory.add_tensor(&NewTensor {
                name,
                operation,
                sizes,
                buffer: self.gpu,
                view_of: if is_view { sources[0] } else { Address::NONE },
                sources,
                ..NewTensor::default()
            });
            self.nodes.push(node);
            node
        }

        /// Adds a multiplication with experts whose result is in this buffer.
        fn add_product(&mut self, buffer: Address, sources: &[Address]) {
            let product = self.memory.add_tensor(&NewTensor {
                operation: EXPERTS,
                sizes: [1; 4],
                buffer,
                sources,
                ..NewTensor::default()
            });
            self.nodes.push(product);
        }

        /// Adds the lookup of the slots by the engine, and returns the slots.
        fn add_lookup(&mut self) -> Address {
            let name = "ffn_moe_topk-3 (reshaped)";
            self.vector = self.add(name, RESHAPE, VECTOR, &[self.chosen]);
            let sources = [self.slot_map, self.vector];
            let slots = self.add("ffn_moe_slots-3", LOOK_UP, LOOKED_UP, &sources);
            self.add("", RESHAPE, IDS, &[slots])
        }

        /// What is expected for the cache if the graph contains this lookup.
        fn lookup(&self) -> CacheUse {
            CacheUse::Lookup {
                slot_map: self.slot_map,
                slots: 6,
            }
        }

        fn read(&mut self) -> (Graph, Vec<Weight>) {
            let graph = self.memory.add_graph(&self.nodes, &[self.tokens]);
            let mut graphs = graph_reader();
            let (first, changes) = graphs.read(graph, || true);
            // Nothing is new when the same graph is read again.
            let (second, nothing) = graphs.read(graph, || true);
            assert_eq!(first, second);
            assert!(nothing.added.is_empty() && nothing.removed.is_empty());
            (first.unwrap(), changes.added)
        }
    }

    /// What is expected for the experts of layer 3 if a GPU computes them. The engine downloads `ids`
    /// to upload the experts that aren't in the cache.
    fn cached_selection(ids: Vec<Address>, cache: CacheUse) -> Selection {
        Selection {
            is_traceable: !ids.is_empty(),
            ids,
            is_grouped: false,
            undivided_ids: None,
            weight: WeightId(0),
            used_per_token: 3,
            experts: 16,
            tokens: 5,
            matrices: None,
            uses_gpu: true,
            cache,
        }
    }

    #[test]
    fn matrix_in_the_expert_cache_counts_as_the_original() {
        let mut new = CacheGraph::new();
        let slots = new.add_lookup();
        new.add("", EXPERTS, [1; 4], &[new.cached, new.tokens, slots]);
        let (graph, added) = new.read();
        let weight = Weight {
            name: "blk.3.up_exps.weight".to_owned(),
            ty: 0,
            size_bytes: 8 * 4 * 4 * 16,
            data: Address::NONE,
            memory: Some(Memory::ExpertCache),
            is_repacked: false,
            rows: 4,
            experts: 16,
            buffer: new.cache,
        };
        assert_eq!(added, [weight]);
        assert_eq!(graph.reads, [(WeightId(0), Access::Experts)]);
        let expected = cached_selection(vec![new.vector], new.lookup());
        assert_eq!(graph.selections, [expected]);
        assert!(graph.uses_expert_cache && !graph.has_unknown_experts);
    }

    #[test]
    fn uploaded_experts_can_come_from_the_expert_cache() {
        let mut new = CacheGraph::new();
        let slots = new.add_lookup();
        new.add("", EXPERTS, [1; 4], &[new.cached, new.tokens, slots]);
        let short = new.memory.add_graph(&new.nodes, &[new.tokens]);
        let copy = new.memory.add_tensor(&NewTensor {
            name: "Vulkan0#blk.3.up_exps.weight#0",
            sizes: MATRICES,
            buffer: new.gpu,
            ..NewTensor::default()
        });
        let product = new.add("", EXPERTS, [1; 4], &[copy, new.tokens, new.chosen]);
        let leaves = [new.tokens, new.original];
        let long = new.memory.add_graph(&[new.chosen, product], &leaves);
        let mut graphs = graph_reader();
        let mut use_of_cache = |graph| {
            let graph = graphs.read(graph, || true).0.unwrap();
            let cache = graph.selections[0].cache;
            assert_eq!(graph.uses_expert_cache, cache != CacheUse::None);
            cache
        };
        // An engine without a cache uploads experts in the same way.
        assert_eq!(
            [long, short, long].map(&mut use_of_cache),
            [CacheUse::None, new.lookup(), CacheUse::Unknown]
        );
    }

    #[test]
    fn layer_with_more_tokens_than_a_lookup_can_have_experts_in_the_cache() {
        for (tokens, is_uploaded, expected) in [
            (9, false, CacheUse::Unknown),
            (9, true, CacheUse::Unknown),
            // The cache doesn't contain this layer, or the engine would look it up as well.
            (5, false, CacheUse::None),
            (5, true, CacheUse::None),
        ] {
            let mut new = CacheGraph::new();
            let model = new.memory.add_buffer(1 << 20, USAGE_WEIGHTS);
            let mut add_matrices = |name, buffer| {
                new.memory.add_tensor(&NewTensor {
                    name,
                    sizes: MATRICES,
                    buffer,
                    ..NewTensor::default()
                })
            };
            let original = add_matrices("blk.2.up_exps.weight", model);
            let copy = add_matrices("Vulkan0#blk.2.up_exps.weight#0", new.gpu);
            let (matrices, buffer) = match is_uploaded {
                true => (copy, new.gpu),
                false => (original, new.cpu),
            };
            let chosen = new.add("ffn_moe_topk-2", MULTIPLY, [3, tokens, 1, 1], &[new.tokens]);
            new.add_product(buffer, &[matrices, new.tokens, chosen]);
            let slots = new.add_lookup();
            new.add("", EXPERTS, [1; 4], &[new.cached, new.tokens, slots]);
            let graph = new.memory.add_graph(&new.nodes, &[new.tokens, original]);
            let graph = graph_reader().read(graph, || true).0.unwrap();
            let caches: Vec<CacheUse> = graph.selections.iter().map(|s| s.cache).collect();
            let what = format!("{tokens} tokens, uploaded: {is_uploaded}");
            assert_eq!(caches, [expected, new.lookup()], "{what}");
        }
    }

    /// The layers with the same types share a cache, and another one can have more slots.
    #[test]
    fn layer_that_was_looked_up_earlier_can_have_experts_in_the_cache() {
        let mut new = CacheGraph::new();
        let slots = new.add_lookup();
        let lookup_of_layer_3 = new.add("", EXPERTS, [1; 4], &[new.cached, new.tokens, slots]);
        let first = new.memory.add_graph(&new.nodes, &[new.tokens]);
        new.nodes.retain(|node| *node != lookup_of_layer_3);
        new.add_product(new.cpu, &[new.original, new.tokens, new.chosen]);
        let other_layer = new.memory.add_tensor(&NewTensor {
            name: "moe_cache.blk.2.up_exps.weight",
            sizes: [8, 4, 6, 1],
            buffer: new.cache,
            ..NewTensor::default()
        });
        new.add("", EXPERTS, [1; 4], &[other_layer, new.tokens, slots]);
        let second = new
            .memory
            .add_graph(&new.nodes, &[new.tokens, new.original, other_layer]);
        let mut graphs = graph_reader();
        for (graph, expected) in [
            (second, vec![CacheUse::None, new.lookup()]),
            (first, vec![new.lookup()]),
            (second, vec![CacheUse::Unknown, new.lookup()]),
        ] {
            let graph = graphs.read(graph, || true).0.unwrap();
            let caches: Vec<CacheUse> = graph.selections.iter().map(|s| s.cache).collect();
            assert_eq!(caches, expected);
        }
    }

    /// Another version of the engine could give the matrices of the cache other names.
    #[test]
    fn matrix_that_is_not_a_known_copy_makes_the_experts_unknown() {
        let mut new = CacheGraph::new();
        let renamed = NewTensor {
            name: "experts_in_gpu_memory.3",
            sizes: [8, 4, 6, 1],
            buffer: new.gpu,
            ..NewTensor::default()
        };
        let renamed = new.memory.add_tensor(&renamed);
        let slots = new.add_lookup();
        new.add("", EXPERTS, [1; 4], &[renamed, new.tokens, slots]);
        let (graph, added) = new.read();
        assert!(graph.has_unknown_experts);
        assert!(graph.reads.is_empty() && graph.selections.is_empty() && added.is_empty());
    }

    /// In passes with a few tokens, CUDA looks up the slots without the engine. The experts that were
    /// missing are multiplied separately.
    #[test]
    fn experts_looked_up_by_a_gpu_have_no_ids_in_main_memory() {
        let mut new = CacheGraph::new();
        let table = new.memory.add_tensor(&NewTensor {
            name: "moe_cache.0.map",
            sizes: [16, 24, 1, 1],
            buffer: new.cache,
            ..NewTensor::default()
        });
        // The numbers of the experts aren't contiguous.
        let ids = new.add("", CONTINUOUS, IDS, &[new.chosen]);
        let slots = new.add("ffn_moe_slots-3", CUSTOM, [15, 4, 1, 1], &[ids, table]);
        for _ in 0..2 {
            let part = new.add("", VIEW, IDS, &[slots]);
            new.add("", EXPERTS, [1; 4], &[new.cached, new.tokens, part]);
        }
        let (graph, added) = new.read();
        let added: Vec<_> = added.iter().map(|w| (&*w.name, w.experts)).collect();
        assert_eq!(added, [("blk.3.up_exps.weight", 16)]);
        let expected = cached_selection(Vec::new(), CacheUse::Unknown);
        assert_eq!(graph.selections, [expected]);
    }

    /// With CUDA, some layers keep their cache in the compute buffer. They share a matrix, whose name
    /// contains the first of these layers.
    #[test]
    fn layer_of_a_shared_matrix_comes_from_the_lookup() {
        let mut new = CacheGraph::new();
        let shared = NewTensor {
            name: "moe_cache.1.blk.1.up_exps.weight",
            sizes: [8, 4, 7, 1],
            buffer: new.gpu,
            ..NewTensor::default()
        };
        let shared = new.memory.add_tensor(&shared);
        let slots = new.add_lookup();
        new.add("", EXPERTS, [1; 4], &[shared, new.tokens, slots]);
        let (graph, added) = new.read();
        let names: Vec<_> = added.iter().map(|weight| &*weight.name).collect();
        assert_eq!(names, ["blk.3.up_exps.weight"]);
        // The last of the seven experts of this matrix is only padding.
        assert_eq!(graph.selections[0].cache, new.lookup());
    }

    /// With `--moe-cache-cpu-share`, the CPU computes some of the experts that aren't in the cache.
    #[test]
    fn cached_and_original_matrices_have_the_same_selection() {
        let mut new = CacheGraph::new();
        let table = new.memory.add_tensor(&NewTensor {
            name: "moe_cache.cpu_map-3",
            sizes: [1, 16, 1, 1],
            ..NewTensor::default()
        });
        let slots = new.add_lookup();
        let sources = [table, new.copied_vector];
        let on_cpu = new.add("", LOOK_UP, LOOKED_UP, &sources);
        let on_cpu = new.add("", RESHAPE, IDS, &[on_cpu]);
        new.add("", EXPERTS, [1; 4], &[new.cached, new.tokens, slots]);
        new.add_product(new.cpu, &[new.original, new.tokens, on_cpu]);
        let (graph, added) = new.read();
        let memory: Vec<_> = added.iter().map(|w| (&*w.name, w.memory)).collect();
        let name = "blk.3.up_exps.weight";
        let expected = [Some(Memory::Cpu), Some(Memory::ExpertCache)].map(|memory| (name, memory));
        assert_eq!(memory, expected);
        let expected = Selection {
            weight: WeightId(1),
            matrices: Some((DATA, 8 * 4 * 4)),
            ..cached_selection(vec![new.vector], new.lookup())
        };
        assert_eq!(graph.selections, [expected]);
    }

    /// A part of the graph of Granite Switch: two layers whose matrices have several LoRA adapters,
    /// and this many tokens that request logits. The last layer can be on a GPU. Returns the graph,
    /// and the tensors from which the two layers and the lookup read the adapters.
    fn graph_with_adapters(
        memory: &mut TestMemory,
        outputs: u64,
        on_gpu: bool,
    ) -> (Address, [Address; 3]) {
        const NUMBERS: [u64; 4] = [1, 5, 1, 1];
        let model = memory.add_buffer(1 << 20, USAGE_WEIGHTS);
        let gpu = memory.add_gpu_buffer(1 << 20, 0);
        let device = if on_gpu { gpu } else { Address::NONE };
        let new = |name, sizes| NewTensor {
            name,
            sizes,
            ty: TYPE_I32,
            ..NewTensor::default()
        };
        let weights = [
            "blk.0.ffn_up.lora_a",
            "blk.1.attn_q.lora_a",
            "blk.1.ffn_up.lora_a",
        ];
        let weights = weights.map(|name| {
            memory.add_tensor(&NewTensor {
                buffer: model,
                ..new(name, [8, 4, 3, 1])
            })
        });
        memory.used += 60 << 10;
        // The scheduler copies the numbers once for each operation that reads them.
        let copies = [(); 2].map(|()| {
            memory.add_tensor(&NewTensor {
                buffer: gpu,
                ..new("Vulkan0#adapter_ids (reshaped)#0", NUMBERS)
            })
        });
        memory.used += 60 << 10;
        let rows = memory.add_tensor(&new("out_ids", [outputs, 1, 1, 1]));
        let mut nodes = Vec::new();
        let mut add = |operation, sources: &[Address], tensor: NewTensor<'_>| {
            let is_view = operation == RESHAPE;
            let node = memory.add_tensor(&NewTensor {
                operation,
                view_of: if is_view { sources[0] } else { Address::NONE },
                sources,
                ..tensor
            });
            nodes.push(node);
            node
        };
        let in_last_layer = |sizes| NewTensor {
            buffer: device,
            ..new("", sizes)
        };
        let adapters = add(MULTIPLY, &[rows], new("adapter_ids", [5, 1, 1, 1]));
        let mut numbers = [(); 3].map(|()| {
            let reshaped = new("adapter_ids (reshaped)", NUMBERS);
            add(RESHAPE, &[adapters], reshaped)
        });
        if on_gpu {
            [numbers[1], numbers[2]] = copies;
        }
        let [first, second, table] = numbers;
        add(EXPERTS, &[weights[0], rows, first], new("", [1; 4]));
        add(EXPERTS, &[weights[1], rows, second], in_last_layer([1; 4]));
        let results = [1, outputs, 1, 1];
        let found = add(LOOK_UP, &[table, rows], in_last_layer(results));
        let found = add(RESHAPE, &[found], in_last_layer(results));
        add(EXPERTS, &[weights[2], rows, found], in_last_layer(results));
        let leaves = [&weights[..], &[rows]].concat();
        (memory.add_graph(&nodes, &leaves), numbers)
    }

    #[test]
    fn adapters_of_all_layers_are_reported_by_the_last_one() {
        // All tokens of a prompt, its last token, and a part of a long prompt.
        let cpu = [(5, false), (1, false), (0, false)];
        for (outputs, on_gpu) in cpu.into_iter().chain([(1, true), (0, true)]) {
            let mut memory = TestMemory::new();
            let (graph, tensors) = graph_with_adapters(&mut memory, outputs, on_gpu);
            let [first, second, table] = tensors;
            let graph = graph_reader().read(graph, || true).0.unwrap();
            let selections = graph.selections.iter().map(|s| (s.weight, &*s.ids));
            let expected = [
                (WeightId(0), &[first, table][..]),
                (WeightId(1), &[second, table]),
            ];
            assert_eq!(selections.collect::<Vec<_>>(), expected);
            let shape = |s: &Selection| (s.used_per_token, s.tokens, s.experts);
            assert!(graph.selections.iter().all(|s| shape(s) == (1, 5, 3)));
            assert_eq!(graph.skips_adapter_lookup, outputs == 0);
            // The CPU computes the first layer, but it can't see the choice.
            assert!(graph.selections.iter().all(|s| s.uses_gpu == on_gpu));
        }
    }

    /// The scheduler can choose another device for the biases of the experts than for the matrices.
    /// It then copies the expert IDs, so that a layer has them twice.
    #[test]
    fn biases_on_another_device_belong_to_the_same_selection() {
        let mut memory = TestMemory::new();
        let model = memory.add_buffer(1 << 20, USAGE_WEIGHTS);
        let (cpu, gpu) = (memory.add_buffer(4096, 0), memory.add_gpu_buffer(4096, 0));
        let new = |name, sizes, buffer| NewTensor {
            name,
            sizes,
            buffer,
            ..NewTensor::default()
        };
        let matrix = memory.add_tensor(&new("up_exps", MATRICES, model));
        let biases = memory.add_tensor(&new("up_exps_b", [8, 16, 1, 1], model));
        memory.used += 80 << 10;
        let copied_ids = memory.add_tensor(&new("CPU#ffn_moe_topk-3#0", IDS, cpu));
        let copied_biases = memory.add_tensor(&new("Vulkan0#up_exps_b#s2", [8, 16, 1, 1], gpu));
        memory.used += 80 << 10;
        let tokens = memory.add_tensor(&new("inp_tokens", [5, 1, 1, 1], gpu));
        let ids = memory.add_tensor(&NewTensor {
            operation: MULTIPLY,
            sources: &[tokens],
            ..new("ffn_moe_topk-3", IDS, gpu)
        });
        let product = memory.add_tensor(&NewTensor {
            operation: EXPERTS,
            sources: &[matrix, tokens, copied_ids],
            ..new("", [1; 4], cpu)
        });
        let sum = memory.add_tensor(&NewTensor {
            operation: ADD_EXPERTS,
            sources: &[product, copied_biases, ids],
            ..new("", [1; 4], gpu)
        });
        let leaves = [matrix, biases, tokens];
        let graph = memory.add_graph(&[ids, product, sum], &leaves);
        let (graph, changes) = graph_reader().read(graph, || true);
        let graph = graph.unwrap();
        let names: Vec<_> = changes.added.iter().map(|weight| &*weight.name).collect();
        assert_eq!(names, ["up_exps", "up_exps_b"]);
        assert_eq!(graph.reads.len(), 2);
        let expected = Selection {
            matrices: Some((DATA, 8 * 4 * 4)),
            uses_gpu: false,
            ..cached_selection(vec![copied_ids, ids], CacheUse::None)
        };
        assert_eq!(graph.selections, [expected]);
        assert!(!graph.has_unknown_experts);
    }

    /// Returns the selection of a second set of experts like that of GroveMoE, the tensor with the
    /// numbers that the router has chosen, and the one with the numbers that the CPU reads.
    fn grouped_selection(
        name: &str,
        scale: u32,
        parameters: [f32; 2],
        router_on_gpu: bool,
    ) -> (Selection, Address, Address) {
        let mut memory = TestMemory::new();
        let model = memory.add_buffer(1 << 20, USAGE_WEIGHTS);
        let (cpu, gpu) = (memory.add_buffer(4096, 0), memory.add_gpu_buffer(4096, 0));
        let router = if router_on_gpu { gpu } else { cpu };
        let new = |name, sizes, buffer| NewTensor {
            name,
            sizes,
            buffer,
            ..NewTensor::default()
        };
        let matrix = memory.add_tensor(&new(name, MATRICES, model));
        memory.used += 80 << 10;
        let copied_ids = memory.add_tensor(&new("CPU# (copy)#0", IDS, cpu));
        memory.used += 80 << 10;
        let tokens = memory.add_tensor(&new("inp_tokens", [5, 1, 1, 1], cpu));
        let mut nodes = Vec::new();
        let mut add = |name, operation, parameters, source| {
            nodes.push(memory.add_tensor(&NewTensor {
                operation,
                parameters,
                sources: &[source],
                ..new(name, IDS, router)
            }));
            nodes[nodes.len() - 1]
        };
        let chosen = add("ffn_moe_topk-3", MULTIPLY, [0.0; 2], tokens);
        let floats = add("ffn_moe_topk-3 (copy)", COPY, [0.0; 2], chosen);
        let product = add("node_2", scale, parameters, floats);
        let divided = add(" (copy)", COPY, [0.0; 2], product);
        // The divided numbers of all layers have the same name.
        add(" (copy)", COPY, [0.0; 2], tokens);
        let ids = if router_on_gpu { copied_ids } else { divided };
        nodes.push(memory.add_tensor(&NewTensor {
            operation: EXPERTS,
            sources: &[matrix, tokens, ids],
            ..new("", [1; 4], cpu)
        }));
        let graph = memory.add_graph(&nodes, &[matrix, tokens]);
        let mut graph = graph_reader().read(graph, || true).0.unwrap();
        assert_eq!(graph.selections.len(), 1);
        (graph.selections.remove(0), chosen, ids)
    }

    #[test]
    fn divided_expert_ids_are_found_before_the_division() {
        const GROUPED: &str = "blk.3.ffn_up_chexps.weight";
        let (selection, chosen, ids) = grouped_selection(GROUPED, SCALE, [0.5, 0.0], false);
        let expected = Selection {
            is_grouped: true,
            undivided_ids: Some((chosen, 2)),
            matrices: Some((DATA, 8 * 4 * 4)),
            uses_gpu: false,
            ..cached_selection(vec![ids], CacheUse::None)
        };
        assert_eq!(selection, expected);
        assert_eq!(selection.divisor(chosen), Some(2));
        assert_eq!(selection.divisor(ids), Some(1));
        assert_eq!(selection.divisor(Address::NONE), None);
        let found = |name, scale, factor: f32, bias| {
            let (selection, ..) = grouped_selection(name, scale, [factor, bias], false);
            let size = selection.undivided_ids.map(|(_, size)| size);
            (selection.is_grouped, size)
        };
        let largest = 1.0 / f32::from(MAX_GROUP_SIZE);
        assert_eq!(found(GROUPED, SCALE, largest, 0.0), (true, Some(40)));
        assert_eq!(found(GROUPED, SCALE, 1.0 / 41.0, 0.0), (true, None));
        assert_eq!(found(GROUPED, SCALE, 0.4, 0.0), (true, None));
        assert_eq!(found(GROUPED, SCALE, 0.5, 1.0), (true, None));
        assert_eq!(found(GROUPED, MULTIPLY, 0.5, 0.0), (true, None));
        assert_eq!(found("other", SCALE, 0.5, 0.0), (true, Some(2)));
        assert_eq!(found("other", MULTIPLY, 0.5, 0.0), (false, None));
    }

    /// The CPU then reads a copy of the quotients.
    #[test]
    fn grouped_experts_are_recognized_if_a_gpu_divides_the_ids() {
        let name = "blk.3.ffn_up_chexps.weight";
        let (selection, _, copied_ids) = grouped_selection(name, SCALE, [0.5, 0.0], true);
        assert_eq!(selection.ids, [copied_ids]);
        assert!(selection.is_grouped && selection.undivided_ids.is_none());
    }

    /// The engine calculates with floats, and we calculate with integers.
    #[test]
    fn expert_ids_are_divided_without_rounding_errors() {
        // ENGINE(llama.cpp b13710): src/llama-hparams.h LLAMA_MAX_EXPERTS
        const MAX_EXPERTS: u16 = 1024;
        let is_exact = |size: u16| {
            let factor = 1.0 / f32::from(size);
            (0..MAX_EXPERTS).all(|id| (f32::from(id) * factor) as u16 == id / size)
        };
        assert!((1..=MAX_GROUP_SIZE).all(is_exact));
        assert!(!is_exact(MAX_GROUP_SIZE + 1));
    }

    #[test]
    fn distant_nodes_are_read_separately() {
        const BYTES: usize = 0x100;
        let at = |addresses: &[u64]| addresses.iter().copied().map(Address).collect::<Vec<_>>();
        let nodes = at(&[0x50_0000, 0x10_0000, 0x10_0100, 0x10_0600, 0x10_0b01]);
        let leaves = at(&[
            // Not further away from the next node than the inputs of a graph can be.
            0x10_0000 - INPUTS_BYTES + 1,
            0x10_0000 - 0x100,
            // These belong to the model.
            0x10_0000 - INPUTS_BYTES,
            0x50_0100,
        ]);
        let ranges = [
            (0x0f_0001, BYTES),
            (0x0f_ff00, 0x800),
            (0x10_0b01, BYTES),
            (0x50_0000, BYTES),
        ];
        let ranges = ranges.map(|(start, bytes)| (Address(start), bytes));
        assert_eq!(graph_ranges(&nodes, &leaves, BYTES), ranges);
    }

    /// The engine computes some nodes in another order than it has allocated them.
    #[test]
    fn order_of_the_nodes_does_not_change_the_ranges() {
        let offsets = [0, 0x100, 0x300, 0x500, 0xa00, 0xf00, 0x40_0000, 0x40_0100];
        let nodes = offsets.map(|offset| Address(0x10_0000 + offset));
        let ranges = [(Address(0x10_0000), 0x1000), (Address(0x50_0000), 0x200)];
        // Each of these steps visits all eight nodes once. The last one goes backwards.
        for step in [1, 3, 5, 7] {
            let order: Vec<Address> = (0..8).map(|i| nodes[i * step % 8]).collect();
            assert_eq!(graph_ranges(&order, &[], 0x100), ranges, "step {step}");
        }
    }

    #[test]
    fn pass_ends_on_the_device_of_its_last_operation() {
        let mut memory = TestMemory::new();
        let (cpu, gpu) = (memory.add_buffer(4096, 0), memory.add_gpu_buffer(4096, 0));
        let input = memory.add_tensor(&NewTensor::default());
        let mut ends_on_gpu = |operations: &[(u32, u64, Address)]| {
            let nodes: Vec<Address> = operations
                .iter()
                .map(|(operation, rows, buffer)| {
                    memory.add_tensor(&NewTensor {
                        operation: *operation,
                        sizes: [8, *rows, 1, 1],
                        buffer: *buffer,
                        ..NewTensor::default()
                    })
                })
                .collect();
            let graph = memory.add_graph(&nodes, &[input]);
            let (graph, _) = graph_reader().read(graph, || true);
            graph.unwrap().ends_on_gpu
        };
        let (on_cpu, on_gpu) = ((MULTIPLY, 1, cpu), (MULTIPLY, 1, gpu));
        assert!(!ends_on_gpu(&[on_cpu]));
        assert!(ends_on_gpu(&[on_cpu, on_gpu]));
        assert!(!ends_on_gpu(&[on_gpu, on_cpu]));
        // The scheduler ignores views, but not the operations after the last layer of a pass
        // without outputs.
        assert!(ends_on_gpu(&[on_gpu, (VIEW, 1, cpu)]));
        assert!(!ends_on_gpu(&[on_gpu, (MULTIPLY, 0, cpu)]));
    }

    #[test]
    fn outputs_are_counted_if_their_input_has_no_name() {
        let mut memory = TestMemory::new();
        let gpu = memory.add_gpu_buffer(4096, 0);
        let new = |name, operation, [columns, rows]: [u64; 2]| NewTensor {
            name,
            operation,
            sizes: [columns, rows, 1, 1],
            ..NewTensor::default()
        };
        let copy = memory.add_tensor(&NewTensor {
            buffer: gpu,
            ..new("Vulkan0#leaf_1#0", NONE, [2, 1])
        });
        memory.used += 80 << 10;
        let tokens = memory.add_tensor(&new("inp_tokens", NONE, [5, 1]));
        let ids = memory.add_tensor(&new("leaf_1", NONE, [2, 1]));
        let states = memory.add_tensor(&new("cache_r_l0", NONE, [40, 1]));
        let logits = add_result(&mut memory, "result_output");
        let mut node = |operation, sizes, view_of, sources: &[Address]| {
            memory.add_tensor(&NewTensor {
                view_of,
                sources,
                ..new("", operation, sizes)
            })
        };
        let all = node(MULTIPLY, [8, 5], Address::NONE, &[tokens]);
        let reshaped = node(VIEW, [8, 5], all, &[all]);
        let states = node(VIEW, [8, 5], states, &[states]);
        let probabilities = node(VIEW, [1, 5], all, &[all]);
        let selected = node(MULTIPLY, [3, 1], Address::NONE, &[all]);
        let groups = node(MULTIPLY, [8, 6], Address::NONE, &[all]);
        let product = node(MULTIPLY, [8, 3], Address::NONE, &[all, ids]);
        let parents = [reshaped, states, probabilities, selected, groups];
        let mut look_up = |rows, table, ids| {
            let columns = if table == probabilities { 1 } else { 8 };
            node(LOOK_UP, [columns, rows], Address::NONE, &[table, ids])
        };
        let earlier = look_up(4, all, ids);
        let others = [
            look_up(1, states, ids),
            look_up(3, probabilities, ids),
            look_up(3, all, selected),
            look_up(3, groups, ids),
            product,
            logits,
        ];
        let cases = [
            (look_up(2, all, ids), Some(2)),
            (look_up(2, reshaped, ids), Some(2)),
            (look_up(2, all, copy), Some(2)),
            // No token of this pass requests logits.
            (look_up(0, all, ids), Some(0)),
        ];
        let cases = cases.map(|(node, expected)| (vec![all, earlier, node], expected));
        for (i, (first, expected)) in cases.into_iter().chain([(vec![all], None)]).enumerate() {
            let nodes = [&first[..1], &parents, &first[1..], &others].concat();
            let graph = memory.add_graph(&nodes, &[tokens, ids]);
            let (graph, _) = graph_reader().read(graph, || true);
            assert_eq!(graph.unwrap().outputs, expected, "case {i}");
        }
    }

    #[test]
    fn outputs_are_unknown_if_the_engine_needs_no_logits() {
        let outputs_of = |variant, results: &[&'static str]| {
            let mut memory = TestMemory::with_variant(variant);
            let inputs = ["inp_tokens", "out_ids", "inp_out_ids"].map(|name| {
                memory.add_tensor(&NewTensor {
                    name,
                    sizes: [5, 1, 1, 1],
                    ..NewTensor::default()
                })
            });
            let nodes = results.iter().map(|name| add_result(&mut memory, name));
            let nodes: Vec<Address> = nodes.collect();
            let graph = memory.add_graph(&nodes, &inputs);
            let mut graphs = graph_reader_for(variant);
            let graph = graphs.read(graph, || true).0.unwrap();
            assert_eq!(graph.computes_logits, graph.outputs.is_some());
            graph.outputs
        };
        let (logits, embeddings) = ("result_output", "result_embd_pooled");
        for variant in [&LLAMA_CPP, &IK_LLAMA_CPP[0]] {
            let outputs = |results: &[_]| outputs_of(variant, results);
            // The engine can select the next token in the same graph.
            assert_eq!(outputs(&["result_norm", logits, ""]), Some(5));
            assert_eq!(outputs(&["result_norm", embeddings]), None);
            assert_eq!(outputs(&["result_norm", logits, embeddings]), None);
            // An encoder
            assert_eq!(outputs(&["result_norm"]), None);
        }
        // The embeddings of all tokens, or text of a model with a prediction head in ik_llama.cpp
        assert_eq!(outputs_of(&LLAMA_CPP, &[embeddings, logits]), None);
        assert_eq!(outputs_of(&IK_LLAMA_CPP[0], &[embeddings, logits]), Some(5));
    }

    /// The embeddings of an image: directly as an input, or scaled as in Granite.
    #[test]
    fn tokens_without_ids_are_counted_by_their_embeddings() {
        for (variant, expected) in [(&IK_LLAMA_CPP[0], Some(5)), (&LLAMA_CPP, None)] {
            for names in [["inp_embd", "norm"], ["leaf_2", "inp_embd"]] {
                let mut memory = TestMemory::with_variant(variant);
                let [input, result] = names.map(|name| NewTensor {
                    name,
                    sizes: [8, 5, 1, 1],
                    ..NewTensor::default()
                });
                let input = memory.add_tensor(&input);
                let result = memory.add_tensor(&NewTensor {
                    operation: MULTIPLY,
                    sources: &[input],
                    ..result
                });
                let graph = memory.add_graph(&[result], &[input]);
                let graph = graph_reader_for(variant).read(graph, || true).0.unwrap();
                assert_eq!((graph.tokens, graph.token_ids), (expected, None));
            }
        }
    }

    /// Without a name, logits are recognized by the matrix that they are computed with.
    #[test]
    fn outputs_are_counted_if_the_logits_have_no_name() {
        let outputs_of = |matrix, last, names: [&str; 2], outputs| {
            let mut memory = TestMemory::new();
            let model = memory.add_buffer(1 << 20, USAGE_WEIGHTS);
            let matrix = memory.add_tensor(&NewTensor {
                name: matrix,
                sizes: [8, 40, 1, 1],
                buffer: model,
                ..NewTensor::default()
            });
            memory.used += 100 << 10;
            let inputs = [("inp_tokens", 5), ("out_ids", outputs)].map(|(name, count)| {
                memory.add_tensor(&NewTensor {
                    name,
                    sizes: [count, 1, 1, 1],
                    ..NewTensor::default()
                })
            });
            let nodes = [
                (names[0], LOOK_UP, [8, 5, 1, 1], [matrix, inputs[0]]),
                (names[1], last, [40, outputs, 1, 1], [matrix, inputs[1]]),
            ];
            let nodes = nodes.map(|(name, operation, sizes, sources)| {
                memory.add_tensor(&NewTensor {
                    name,
                    operation,
                    sizes,
                    sources: &sources,
                    ..NewTensor::default()
                })
            });
            let graph = memory.add_graph(&nodes, &inputs);
            let graph = graph_reader().read(graph, || true).0.unwrap();
            (graph.computes_logits, graph.outputs)
        };
        let (output, table) = ("output.weight", "token_embd.weight");
        let cache = ["cache_k_l0 (view)", ""];
        assert_eq!(outputs_of(output, MULTIPLY, cache, 2), (true, Some(2)));
        assert_eq!(outputs_of(table, MULTIPLY, cache, 2), (true, Some(2)));
        // No token requests logits. ggml skips the operation, or the engine leaves it out.
        assert_eq!(outputs_of(output, MULTIPLY, cache, 0), (false, Some(0)));
        assert_eq!(outputs_of(table, LOOK_UP, cache, 2), (false, Some(0)));
        // Embedding models without a name, or with a projection, and a ranking model
        let unnamed = outputs_of(table, LOOK_UP, ["", ""], 2);
        assert_eq!(unnamed, (false, None));
        let embedding = outputs_of(output, MULTIPLY, ["", "result_embd"], 2);
        assert_eq!(embedding, (false, None));
        let names = ["", "result_embd_pooled"];
        let ranking = outputs_of("cls.output.weight", MULTIPLY, names, 2);
        assert_eq!(ranking, (false, None));
    }

    /// ik_llama.cpp has larger structs, multiplies two matrices of an expert in one operation, and
    /// uses the bit of the compute flag for something else.
    #[test]
    fn graph_of_ik_llama_cpp_is_read() {
        let mut memory = TestMemory::with_variant(&IK_LLAMA_CPP[0]);
        let model = memory.add_buffer(1 << 20, USAGE_WEIGHTS);
        let weights = [
            ("up_exps", [8, 4, 16, 1]),
            ("gate_exps", [8, 4, 16, 1]),
            ("up_bias", [4, 16, 1, 1]),
            ("down_exps", [4, 8, 16, 1]),
            ("norm", [8, 1, 1, 1]),
        ];
        let [up, gate, bias, down, norm] = weights.map(|(name, sizes)| {
            memory.add_tensor(&NewTensor {
                name,
                sizes,
                buffer: model,
                ..NewTensor::default()
            })
        });
        memory.used += 100 << 10;
        let [tokens, ids] =
            [("inp_tokens", [5, 1, 1, 1]), ("ids", [3, 5, 1, 1])].map(|(name, sizes)| {
                memory.add_tensor(&NewTensor {
                    name,
                    sizes,
                    ..NewTensor::default()
                })
            });
        let outputs = memory.add_tensor(&NewTensor {
            name: "inp_out_ids",
            sizes: [2, 1, 1, 1],
            ..NewTensor::default()
        });
        let both = [up, gate, tokens, ids, bias];
        let nodes = [
            (UP_AND_GATE, false, &both[..]),
            (EXPERTS, true, &[down, tokens, ids]),
            (MULTIPLY, true, &[norm, tokens]),
        ];
        let nodes = nodes.map(|(operation, is_disabled, sources)| {
            memory.add_tensor(&NewTensor {
                operation,
                sizes: [1; 4],
                is_disabled,
                sources,
                ..NewTensor::default()
            })
        });
        let logits = add_result(&mut memory, "result_output");
        let nodes = [&nodes[..], &[logits]].concat();
        let graph = memory.add_graph(&nodes, &[tokens, ids, outputs]);
        let (graph, changes) = graph_reader_for(&IK_LLAMA_CPP[0]).read(graph, || true);
        let (graph, name) = (graph.unwrap(), |id: &WeightId| &*changes.added[id.0].name);
        assert_eq!((graph.tokens, graph.outputs), (Some(5), Some(2)));
        let reads: Vec<_> = graph
            .reads
            .iter()
            .map(|(id, how)| (name(id), *how))
            .collect();
        let expected = [
            ("up_exps", Access::Experts),
            ("gate_exps", Access::Experts),
            ("up_bias", Access::Experts),
            ("down_exps", Access::Experts),
            ("norm", Access::Whole),
        ];
        assert_eq!(reads, expected);
        let [selection] = &graph.selections[..] else {
            panic!("{:?}", graph.selections);
        };
        assert_eq!(selection.ids, [ids]);
        assert_eq!(name(&selection.weight), "up_exps");
        assert_eq!(
            (
                selection.used_per_token,
                selection.experts,
                selection.tokens
            ),
            (3, 16, 5)
        );
        // Only the use of the second tensor can be observed.
        let bytes = 4 * 4 * 8;
        let experts = [0, bytes - 1, bytes, 16 * bytes - 1, 16 * bytes];
        let experts = experts.map(|offset| selection.expert_at(Address(0x1000 + offset)));
        assert_eq!(experts, [Some(0), Some(0), Some(1), Some(15), None]);
        assert_eq!(selection.expert_at(Address(0xfff)), None);
    }

    #[test]
    fn incomplete_graph_is_rejected() {
        type Spoil = fn(&mut SmallGraph);
        let refused: [(&str, Spoil); 6] = [
            ("cleared by the engine", |s| {
                s.write_header(LLAMA_CPP.n_nodes, 0)
            }),
            ("no leafs", |s| s.write_header(LLAMA_CPP.n_leafs, 0)),
            ("more nodes than capacity", |s| {
                s.write_header(LLAMA_CPP.n_nodes, 65)
            }),
            ("unknown operation", |s| s.write_node(tensor::OPERATION, 12)),
            ("no data address", |s| s.write_node(LLAMA_CPP.data, 0)),
            ("unmapped source address", |s| {
                s.write_node(LLAMA_CPP.sources, 0x10)
            }),
        ];
        for (what, corrupt) in refused {
            let mut small = small_graph();
            assert!(graph_reader().read(small.graph, || true).0.is_ok());
            corrupt(&mut small);
            assert!(
                graph_reader().read(small.graph, || true).0.is_err(),
                "{what}"
            );
        }
        // The graph looks valid, but the engine started a new one while it was being copied.
        let (graph, changes) = graph_reader().read(small_graph().graph, || false);
        assert!(graph.is_err() && changes == WeightChanges::default());
    }

    /// Any process can pretend to be an engine, and its memory is read by a thread with real-time
    /// priority. Invalid data must not cause an endless loop or an overflow.
    #[test]
    fn graph_with_cycles_and_overflowing_sizes_is_handled() {
        let mut memory = TestMemory::new();
        let model = memory.add_buffer(1 << 20, USAGE_WEIGHTS);
        let huge = memory.add_buffer(u64::MAX, 0);
        let new = |name, buffer, view_of| NewTensor {
            name,
            sizes: [8, 4, 1, 1],
            buffer,
            view_of,
            ..NewTensor::default()
        };
        // Two tensors that are views of each other.
        let one = memory.add_tensor(&new("one", model, Address::NONE));
        let two = memory.add_tensor(&new("two", model, one));
        let at = memory.index(one) + LLAMA_CPP.view_of;
        memory.write(at, &two.0.to_le_bytes());
        // KV cache buffers whose total size overflows.
        let caches = [
            ("cache_k_l0", huge),
            ("cache_k_l1", memory.add_buffer(4096, 0)),
        ];
        let caches = caches.map(|(name, buffer)| {
            let cache = memory.add_tensor(&new(name, buffer, Address::NONE));
            (name, buffer, cache)
        });
        // The graph is far away from these structs, like in a real engine.
        memory.used += 100 << 10;
        // The number of rows overflows as well.
        let rows = memory.add_tensor(&NewTensor::default());
        let at = memory.index(rows) + tensor::SIZES;
        memory.write(at, &[(1_u64 << 40).to_le_bytes(); 4].concat());
        let table = memory.add_tensor(&new("table", model, Address::NONE));
        let [first, second] = caches.map(|(name, buffer, cache)| {
            memory.add_tensor(&NewTensor {
                operation: VIEW,
                ..new(name, buffer, cache)
            })
        });
        let looks_up = [table, rows];
        let multiplies = [one, two, first, second];
        let node = |operation, sources| NewTensor {
            operation,
            sizes: [1; 4],
            sources,
            ..NewTensor::default()
        };
        let look_up = memory.add_tensor(&node(LOOK_UP, &looks_up));
        let multiply = memory.add_tensor(&node(MULTIPLY, &multiplies));
        let nodes = [first, second, look_up, multiply, look_up];
        let address = memory.add_graph(&nodes, &[rows]);
        let graph = graph_reader().read(address, || true).0.unwrap();
        assert_eq!(graph.rows[0].1, u64::MAX);
        assert_eq!(graph.cache_bytes, Some(u64::MAX));
    }

    /// Every struct that a graph refers to is read and remembered, so their number is limited.
    #[test]
    fn graph_with_too_many_unknown_structs_is_rejected() {
        let mut memory = TestMemory {
            bytes: vec![0; 8 << 20],
            used: 1 << 20,
            variant: &LLAMA_CPP,
        };
        let one = |i: usize| memory.address(i);
        let addresses: Vec<Address> = (0..=MAX_KNOWN_STRUCTS).map(one).collect();
        let new = |sources| NewTensor {
            operation: MULTIPLY,
            sizes: [1; 4],
            sources,
            ..NewTensor::default()
        };
        let all = addresses.chunks(LLAMA_CPP.max_sources).map(new);
        let nodes: Vec<Address> = all.map(|new| memory.add_tensor(&new)).collect();
        let input = &nodes[..1];
        let (all, few) = (
            memory.add_graph(&nodes, input),
            memory.add_graph(input, input),
        );
        assert!(graph_reader().read(few, || true).0.is_ok());
        assert!(graph_reader().read(all, || true).0.is_err());
        // These two graphs also exceed the limit together. But their structs aren't weights, so
        // those of the first graph are forgotten.
        let parts = nodes.split_at(nodes.len() / 3);
        let mut graphs = graph_reader();
        for nodes in [parts.1, parts.0] {
            let graph = memory.add_graph(nodes, input);
            assert!(graphs.read(graph, || true).0.is_ok());
        }
    }

    /// Some data is stored per expert for each pass, and every operation with experts is compared
    /// with the others.
    #[test]
    fn graph_with_too_many_experts_is_rejected() {
        let read = |operations: usize, experts| {
            let mut memory = TestMemory {
                bytes: vec![0; 8 << 20],
                ..TestMemory::new()
            };
            let model = memory.add_buffer(1 << 20, USAGE_WEIGHTS);
            let new = |name, sizes| NewTensor {
                name,
                sizes,
                ..NewTensor::default()
            };
            let matrices = memory.add_tensor(&NewTensor {
                buffer: model,
                ..new("blk.0.ffn_up_exps.weight", [1, 1, experts, 1])
            });
            memory.used += 80 << 10;
            let ids = memory.add_tensor(&new("ffn_moe_topk-0", IDS));
            let product = NewTensor {
                operation: EXPERTS,
                sources: &[matrices, ids, ids],
                ..new("", [1; 4])
            };
            let nodes = (0..operations).map(|_| memory.add_tensor(&product));
            let nodes: Vec<Address> = nodes.collect();
            let graph = memory.add_graph(&nodes, &[matrices, ids]);
            let graph = graph_reader().read(graph, || true).0?;
            Ok::<_, String>(graph.selections.len())
        };
        assert_eq!(read(8192, 1 << 20), Ok(1));
        assert!(read(8193, 1).is_err());
        assert!(read(1, (1 << 20) + 1).is_err());
    }

    /// The thread that reads the graphs has real-time priority, so it must not be busy for long.
    #[test]
    fn graph_with_many_weights_is_read_in_a_short_time() {
        const WEIGHTS: usize = 30_000;
        let mut memory = TestMemory {
            bytes: vec![0; 800 * WEIGHTS],
            ..TestMemory::new()
        };
        let weights = (0..WEIGHTS).map(|_| {
            let buffer = memory.add_buffer(1 << 20, USAGE_WEIGHTS);
            memory.add_tensor(&NewTensor {
                name: "a",
                sizes: [1; 4],
                buffer,
                ..NewTensor::default()
            })
        });
        let weights: Vec<Address> = weights.collect();
        let nodes = weights.iter().map(|weight| {
            memory.add_tensor(&NewTensor {
                operation: LOOK_UP,
                sizes: [1; 4],
                sources: &[*weight, weights[0]],
                ..NewTensor::default()
            })
        });
        let nodes: Vec<Address> = nodes.collect();
        let graph = memory.add_graph(&nodes, &weights);
        let before = cpu_time();
        let graph = graph_reader().read(graph, || true).0.unwrap();
        let duration = cpu_time() - before;
        assert_eq!(graph.rows.len(), WEIGHTS);
        assert!(duration < Duration::from_secs(3), "{duration:?}");
    }

    impl SmallGraph {
        fn write_header(&mut self, at: usize, value: u32) {
            let head = self.memory.index(self.graph);
            self.memory.write(head + at, &value.to_le_bytes());
        }

        fn write_node(&mut self, at: usize, value: u32) {
            let node = self.memory.index(self.node);
            self.memory.write(
                node + at,
                &u64::from(value).to_le_bytes()[..if at == tensor::OPERATION { 4 } else { 8 }],
            );
        }
    }

    /// The next model can be loaded at the same addresses, so only the content of the structs shows
    /// the change.
    #[test]
    fn replaced_model_is_detected_at_the_same_address() {
        let mut small = small_graph();
        let mut graphs = graph_reader();
        let (graph, first) = graphs.read(small.graph, || true);
        assert_eq!(first.added[0].name, "a.weight");
        assert_eq!(graph.unwrap().reads, [(WeightId(0), Access::Whole)]);
        let name = small.memory.index(small.weight) + LLAMA_CPP.name_at;
        small.memory.write(name, b"b");
        let second = graphs.read(small.graph, || true).1;
        assert_eq!(second.removed, [WeightId(0)]);
        assert_eq!(second.added[0].name, "b.weight");
    }

    /// The allocator can leave the tensors of an unloaded model unchanged, but reuse the memory of
    /// its buffer's struct for the next model.
    #[test]
    fn replaced_model_is_detected_by_its_buffer() {
        let small = small_graph();
        let mut graphs = graph_reader();
        assert_eq!(graphs.read(small.graph, || true).1.added.len(), 1);
        let (mut memory, buffer) = (small.memory, small.buffer);
        memory.write(memory.index(buffer) + SIZE, &4096_u64.to_le_bytes());
        let next = small_graph_in(memory, buffer, "b.weight");
        for removed in [vec![WeightId(0)], vec![]] {
            let (graph, changes) = graphs.read(next.graph, || true);
            assert_eq!(graph.unwrap().reads, [(WeightId(0), Access::Whole)]);
            assert_eq!(changes.added.len(), removed.len());
            assert!(changes.added.iter().all(|weight| weight.name == "b.weight"));
            assert_eq!(changes.removed, removed);
        }
    }

    /// The engine frees a context and loads a second model, which gets the memory of the KV cache's
    /// structs. The first model stays loaded.
    #[test]
    fn weight_at_the_address_of_a_freed_kv_cache_is_found() {
        let mut memory = TestMemory::new();
        let new = |name, buffer| NewTensor {
            name,
            sizes: [8, 4, 1, 1],
            buffer,
            ..NewTensor::default()
        };
        let buffer = memory.add_buffer(1 << 20, USAGE_WEIGHTS);
        let weight = memory.add_tensor(&new("a.weight", buffer));
        let cache_buffer = memory.add_buffer(4096, 0);
        let start = memory.used;
        let cache = memory.add_tensor(&new("cache_k_l0", cache_buffer));
        // Structs that are close to the graph are copied together with it.
        memory.used += usize::try_from(INPUTS_BYTES).unwrap();
        let node = memory.add_tensor(&NewTensor {
            operation: MULTIPLY,
            sizes: [1; 4],
            sources: &[weight, cache],
            ..NewTensor::default()
        });
        let graph = memory.add_graph(&[node], &[weight]);
        let mut graphs = graph_reader();
        let first = graphs.read(graph, || true).0.unwrap();
        assert_eq!(first.reads, [(WeightId(0), Access::Whole)]);

        // glibc's `free` overwrites the first bytes of the memory.
        memory.write(memory.index(cache_buffer), &[0xff; 16]);
        let buffer = memory.add_buffer(1 << 20, USAGE_WEIGHTS);
        memory.used = start;
        assert_eq!(memory.add_tensor(&new("b.weight", buffer)), cache);
        let (second, changes) = graphs.read(graph, || true);
        let both = [(WeightId(0), Access::Whole), (WeightId(1), Access::Whole)];
        assert_eq!(second.unwrap().reads, both);
        assert_eq!(changes.added[0].name, "b.weight");
        assert_eq!((changes.added.len(), changes.removed), (1, Vec::new()));
    }

    /// glibc can merge a freed block with its neighbors without changing anything in it. The freed
    /// buffer then looks as before.
    #[test]
    fn weight_is_found_if_the_freed_buffer_looks_unchanged() {
        let mut memory = TestMemory::new();
        let new = |name, buffer| NewTensor {
            name,
            sizes: [8, 4, 1, 1],
            buffer,
            ..NewTensor::default()
        };
        let buffer = memory.add_buffer(1 << 20, USAGE_WEIGHTS);
        let weight = memory.add_tensor(&new("a.weight", buffer));
        let cache_buffer = memory.add_buffer(4096, 0);
        let start = memory.used;
        let cache = memory.add_tensor(&new("cache_k_l0", cache_buffer));
        memory.used += usize::try_from(INPUTS_BYTES).unwrap();
        let node = memory.add_tensor(&NewTensor {
            operation: MULTIPLY,
            sizes: [1; 4],
            sources: &[weight, cache],
            ..NewTensor::default()
        });
        let graph = memory.add_graph(&[node], &[weight, cache]);
        let mut graphs = graph_reader();
        let first = graphs.read(graph, || true).0.unwrap();
        assert_eq!(first.reads, [(WeightId(0), Access::Whole)]);

        let buffer = memory.add_buffer(1 << 20, USAGE_WEIGHTS);
        memory.used = start;
        assert_eq!(memory.add_tensor(&new("b.weight", buffer)), cache);
        let (second, changes) = graphs.read(graph, || true);
        let both = [(WeightId(0), Access::Whole), (WeightId(1), Access::Whole)];
        assert_eq!(second.unwrap().reads, both);
        assert_eq!((changes.added.len(), changes.removed), (1, Vec::new()));
    }

    /// The new model has a struct at the address of another weight than the one that was sampled.
    #[test]
    fn replaced_weight_is_found_if_its_model_looks_loaded() {
        let mut memory = TestMemory::new();
        let old_buffer = memory.add_buffer(1 << 20, USAGE_WEIGHTS);
        let new = |name, buffer| NewTensor {
            name,
            sizes: [8, 4, 1, 1],
            buffer,
            ..NewTensor::default()
        };
        let sampled = memory.add_tensor(&new("a.weight", old_buffer));
        let start = memory.used;
        let other = memory.add_tensor(&new("b.weight", old_buffer));
        memory.used += usize::try_from(INPUTS_BYTES).unwrap();
        let add_graph = |memory: &mut TestMemory, sources: &[Address]| {
            let node = memory.add_tensor(&NewTensor {
                operation: MULTIPLY,
                sizes: [1; 4],
                sources,
                ..NewTensor::default()
            });
            memory.add_graph(&[node], sources)
        };
        let first = add_graph(&mut memory, &[sampled, other]);
        let second = add_graph(&mut memory, &[other]);
        let mut graphs = graph_reader();
        assert_eq!(graphs.read(first, || true).1.added.len(), 2);

        let buffer = memory.add_buffer(1 << 20, USAGE_WEIGHTS);
        let end = std::mem::replace(&mut memory.used, start);
        assert_eq!(memory.add_tensor(&new("c.weight", buffer)), other);
        memory.used = end;
        let (graph, changes) = graphs.read(second, || true);
        assert_eq!(graph.unwrap().reads, [(WeightId(0), Access::Whole)]);
        assert_eq!(changes.removed, [WeightId(1)]);
        let added: Vec<&str> = changes.added.iter().map(|w| &*w.name).collect();
        assert_eq!(added, ["c.weight"]);
    }

    /// The struct of an operation is at the address of another weight than the one that was sampled. A
    /// tensor that refers to it would count as the old weight.
    #[test]
    fn model_is_gone_if_an_operation_is_at_the_address_of_a_weight() {
        fn product(sources: &[Address]) -> NewTensor<'_> {
            NewTensor {
                operation: MULTIPLY,
                sizes: [1; 4],
                sources,
                ..NewTensor::default()
            }
        }
        let mut memory = TestMemory::new();
        let buffer = memory.add_buffer(1 << 20, USAGE_WEIGHTS);
        let new = |name| NewTensor {
            name,
            sizes: [8, 4, 1, 1],
            buffer,
            ..NewTensor::default()
        };
        let sampled = memory.add_tensor(&new("a.weight"));
        let start = memory.used;
        let other = memory.add_tensor(&new("b.weight"));
        let node = memory.add_tensor(&product(&[sampled, other]));
        let first = memory.add_graph(&[node], &[sampled, other]);
        let mut graphs = graph_reader();
        assert_eq!(graphs.read(first, || true).1.added.len(), 2);

        let end = std::mem::replace(&mut memory.used, start);
        assert_eq!(memory.add_tensor(&product(&[sampled, sampled])), other);
        memory.used = end;
        let second = memory.add_graph(&[other], &[sampled]);
        let (graph, changes) = graphs.read(second, || true);
        assert_eq!(graph.unwrap().reads, [(WeightId(0), Access::Whole)]);
        assert_eq!(changes.removed, [WeightId(1)]);
        let added: Vec<&str> = changes.added.iter().map(|w| &*w.name).collect();
        assert_eq!(added, ["a.weight"]);
    }

    /// The structs of a weight and its buffer are at the addresses of a graph input and its buffer.
    #[test]
    fn weight_at_the_address_of_a_freed_input_is_found() {
        let mut memory = TestMemory::new();
        let buffer = memory.add_buffer(4096, 0);
        let small = small_graph_in(memory, buffer, "a.weight");
        let (graph, mut memory) = (small.graph, small.memory);
        let mut graphs = graph_reader();
        assert_eq!(graphs.read(graph, || true).0.unwrap().reads, []);
        memory.write(memory.index(buffer) + USAGE, &USAGE_WEIGHTS.to_le_bytes());
        let reads = graphs.read(graph, || true).0.unwrap().reads;
        assert_eq!(reads, [(WeightId(0), Access::Whole)]);
    }

    /// The engine unloads one of two models, and the structs of that model may no longer be mapped.
    #[test]
    fn only_the_unloaded_model_is_reported_as_gone() {
        let mut memory = TestMemory::new();
        let buffers = [
            memory.add_buffer(64, USAGE_WEIGHTS),
            memory.add_buffer(64, USAGE_WEIGHTS),
        ];
        let weight = |buffer| NewTensor {
            name: "a.weight",
            sizes: [2, 2, 1, 1],
            buffer,
            ..NewTensor::default()
        };
        let kept = memory.add_tensor(&weight(buffers[0]));
        let mut other = TestMemory::new();
        let freed = other.add_tensor(&weight(buffers[1]));
        let both = [kept, freed];
        let node = memory.add_tensor(&NewTensor {
            operation: MULTIPLY,
            sizes: [2, 1, 1, 1],
            sources: &both,
            ..NewTensor::default()
        });
        let graph = memory.add_graph(&[node], &[node]);
        let mut graphs = graph_reader();
        assert_eq!(graphs.read(graph, || true).1.added.len(), 2);
        let samples = &mut graphs.known_structs.samples;
        samples.get_mut(&buffers[1]).unwrap().address = Address(0x1000);
        let changes = graphs.read(graph, || true).1;
        assert_eq!(
            (changes.removed, changes.added.len()),
            (vec![WeightId(1)], 2)
        );
    }
}
