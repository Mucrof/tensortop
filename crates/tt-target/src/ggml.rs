//! Layout of the ggml structs, and a check of it against ggml's own accessor functions.

use std::ops::RangeInclusive;

use tt_probe::Probe;

use crate::{
    accessor::{
        Accessor, accessed_field, array_offset, multiplied_fields, read_accessor, read_code,
    },
    image::Image,
    memory::{Address, Process},
};

/// Offsets of the fields of `ggml_tensor` that are the same in every [`Variant`].
/// ENGINE(llama.cpp b13710): ggml/include/ggml.h struct ggml_tensor
pub mod tensor {
    pub const TYPE: usize = 0;
    pub const BUFFER: usize = 8;
    /// `ne` and `nb`: number of elements and stride in bytes, for each of the four dimensions.
    pub const SIZES: usize = 16;
    pub const STRIDES: usize = 48;
    pub const OPERATION: usize = 80;
    /// `op_params`, whose content depends on the operation.
    pub const PARAMETERS: usize = 84;
    pub const FLAGS: usize = 148;
}

/// ENGINE(llama.cpp b13710): ggml/include/ggml-backend.h enum ggml_backend_buffer_usage
pub const USAGE_WEIGHTS: u32 = 1;

/// ENGINE(llama.cpp b13710): ggml/include/ggml.h enum ggml_type
pub const TYPE_I32: u32 = 26;

/// Size of the header in front of each `ggml_tensor` in a `ggml_context`.
/// ENGINE(llama.cpp b13710): ggml/src/ggml.c GGML_OBJECT_SIZE
const OBJECT_BYTES: usize = 32;

/// The properties of ggml that differ between llama.cpp and its forks.
#[derive(PartialEq, Eq, Debug)]
pub struct Variant {
    /// `src`, `view_src`, `data` and `name` in `ggml_tensor`.
    pub sources: usize,
    pub max_sources: usize,
    pub view_of: usize,
    pub data: usize,
    pub name_at: usize,
    /// The length of the name varies between builds, so `extra` is located from the end of the
    /// struct.
    pub extra_from_end: usize,
    /// Possible sizes of `ggml_tensor`. The first one belongs to the usual length of the name.
    pub tensor_bytes: RangeInclusive<usize>,
    /// `size`, `n_nodes`, `n_leafs`, `nodes` and `leafs` in `ggml_cgraph`.
    pub graph_size: usize,
    pub n_nodes: usize,
    pub n_leafs: usize,
    pub nodes: usize,
    pub leafs: usize,
    /// The flag of an operation that has to be computed. `None` if ggml computes all operations.
    pub compute_flag: Option<u32>,
    /// Name of the graph input that lists the tokens whose logits are requested.
    pub output_ids: &'static [u8],
    /// Name of the tensor with the embedding of each input token, if the graph has no input for the
    /// token IDs when the engine processes an image. `None` if the graph always has this input. A
    /// tensor with this name can then also belong to the encoder of a draft model.
    pub embeddings: Option<&'static [u8]>,
    /// Whether the graph also contains the node for the embeddings if the engine generates text with a
    /// model that has a prediction head. The logits are then computed after it.
    pub embeds_generated_text: bool,
    /// Whether the parts of a merged tensor still have a struct each, as views of the merged one.
    pub keeps_merged_parts: bool,
    /// The probes that report the experts, and the functions where they are attached.
    pub expert_probes: &'static [(Probe, &'static str)],
    /// The same for functions that not every version of the engine has.
    pub optional_expert_probes: &'static [(Probe, &'static str)],
    /// Offsets of `free_buffer` and `get_base` in `ggml_backend_buffer`. The first one is null if
    /// the memory belongs to something else, for example a file mapping.
    pub buffer_functions: [usize; 2],
    /// Functions that read the field `view_src`, and the part of the instruction before the offset.
    /// The first one that the library exports is used.
    pub view_accessors: &'static [(&'static str, &'static [u8])],
    /// Shown as the version if the library doesn't report one.
    pub name: Option<&'static str>,
}

/// This function asserts that `view_src` isn't null. In all builds that we examined, it begins with
/// `mov view_src(%rdi),%rax` after other checks.
/// ENGINE(llama.cpp b6000, b13710, ik_llama.cpp 34eb4f67): ggml/src/ggml-backend.cpp
const VIEW_INIT: (&str, &[u8]) = ("ggml_backend_view_init", &[0x48, 0x8b, 0x87]);

/// ENGINE(llama.cpp b13710): ggml/include/ggml.h struct ggml_tensor, enum ggml_tensor_flag,
/// ggml/src/ggml-impl.h struct ggml_cgraph, ggml/src/ggml-backend-impl.h struct
/// ggml_backend_buffer_i
/// The offsets were the same in eight builds of different programs. Older versions never set the
/// flag and compute everything.
pub static LLAMA_CPP: Variant = Variant {
    sources: 152,
    max_sources: 10,
    view_of: 232,
    data: 248,
    name_at: 256,
    extra_from_end: 16,
    tensor_bytes: 336..=1024,
    graph_size: 0,
    n_nodes: 4,
    n_leafs: 8,
    nodes: 16,
    leafs: 40,
    compute_flag: Some(16),
    output_ids: b"out_ids",
    // ENGINE(llama.cpp b13710): src/llama-graph.cpp build_inp_embd, src/models/eagle3.cpp
    embeddings: None,
    embeds_generated_text: false,
    // Only Ollama's build merges tensors, while it reads them from the file.
    keeps_merged_parts: false,
    expert_probes: &[
        (Probe::RowLookup, "ggml_compute_forward_get_rows"),
        (Probe::CpuGraph, "ggml_graph_compute"),
        (Probe::Download, "ggml_backend_tensor_get_async"),
        (Probe::Upload, "ggml_backend_tensor_set_async"),
    ],
    optional_expert_probes: &[
        // llama_moe_cache::flush_uploads(ggml_backend *)
        (
            Probe::Upload,
            "_ZN15llama_moe_cache13flush_uploadsEP12ggml_backend",
        ),
        // llama_moe_cache::copy(ggml_backend *, const ggml_tensor *, ggml_tensor *, ggml_cgraph *)
        (
            Probe::SlotMap,
            "_ZN15llama_moe_cache4copyEP12ggml_backendPK11ggml_tensorPS2_P11ggml_cgraph",
        ),
    ],
    buffer_functions: [0, 8],
    view_accessors: &[
        // cmpq $0,0xe8(%rdi): checks whether view_src is null. Exported since b8074.
        ("ggml_is_view", &[0x48, 0x83, 0xbf]),
        VIEW_INIT,
    ],
    name: None,
};

/// ik_llama.cpp, from new to old versions. It has changed these structs several times, and its users
/// build it from different commits. Each commit below is the first one with this layout. Before
/// 869557c8, the engine had no accessor functions for the graph, so the layout can't be checked.
pub static IK_LLAMA_CPP: [Variant; 5] = [
    ik_llama_cpp(16, 16), // e3119813
    ik_llama_cpp(16, 8),  // 6831fa6d
    ik_llama_cpp(16, 0),  // f74a6fb8
    ik_llama_cpp(12, 0),  // c07a0523
    ik_llama_cpp(10, 0),  // 869557c8
];

/// ENGINE(ik_llama.cpp 34eb4f67): ggml/include/ggml.h struct ggml_tensor, struct ggml_cgraph,
/// ggml/src/ggml-backend-impl.h struct ggml_backend_buffer_i, ggml/src/iqk/iqk_mul_mat.h
/// This fork has kept the field `grad`, an operation can have more sources, and newer versions have
/// additional fields at the start of the graph. The value 16 is another flag. A build with
/// GGML_NUMA_SHARD has more fields after `extra` and is rejected because of its size.
const fn ik_llama_cpp(max_sources: usize, graph_size: usize) -> Variant {
    let sources = 160;
    let view_of = sources + 8 * max_sources;
    Variant {
        sources,
        max_sources,
        view_of,
        data: view_of + 16,
        name_at: view_of + 24,
        extra_from_end: 8,
        tensor_bytes: view_of + 96..=view_of + 96,
        graph_size,
        n_nodes: graph_size + 4,
        n_leafs: graph_size + 8,
        nodes: graph_size + 16,
        leafs: graph_size + 32,
        compute_flag: None,
        output_ids: b"inp_out_ids",
        // ENGINE(ik_llama.cpp 34eb4f67): src/llama-build-context.cpp llm_build_inp_embd
        embeddings: Some(b"inp_embd"),
        // ENGINE(ik_llama.cpp 34eb4f67): src/llama-build-context.cpp append_pooling
        embeds_generated_text: true,
        keeps_merged_parts: true,
        // This one reports all experts that the CPU computes, even if a GPU has selected them.
        expert_probes: &[(Probe::ExpertMatrix, "iqk_mul_mat_moe")],
        optional_expert_probes: &[],
        // The struct begins with `get_name`.
        buffer_functions: [8, 16],
        view_accessors: &[VIEW_INIT],
        name: Some("ik_llama.cpp"),
    }
}

/// Returns the type that a tensor had before ik_llama.cpp repacked it, and other types unchanged.
/// That engine repacks tensors in place and changes their type, so the type in its memory can
/// differ from the one in the model file. llama.cpp doesn't use the new numbers.
/// ENGINE(ik_llama.cpp 34eb4f67): ggml/src/iqk/iqk_quantize.cpp get_repack_info
pub fn type_before_repacking(ty: u32) -> u32 {
    match ty {
        202 | 206 | 208 | 210..=214 | 216..=218 | 220..=223 => ty - 200,
        335 | 337..=340 | 344 | 352 => ty - 200,
        // BF16_R16. With AVX-512 BF16, F16 tensors get this type as well. We don't recognize them.
        230 => 30,
        233 => 133,
        159 => 41,
        160 | 161 => ty - 18,
        353 => 39,
        354 => 42,
        398 => 151,
        _ => ty,
    }
}

/// Whether ik_llama.cpp can have loaded a tensor of the first type as the second one. It creates
/// some types only while it loads a model, and the size of the tensor can change as well.
/// ENGINE(ik_llama.cpp 34eb4f67): ggml/include/ggml.h GGML_TYPE_TQK6 to GGML_TYPE_F8_E4M3_B128,
/// src/llama-model-loader.cpp import_nvfp4, import_f8_e4m3
pub fn is_converted(in_file: u32, in_engine: u32) -> bool {
    // The pair is F16 and BF16, see `type_before_repacking`.
    matches!(in_engine, 162..=170) || (in_file, in_engine) == (1, 30)
}

/// Struct layout and operation numbers of an engine.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Layout {
    pub variant: &'static Variant,
    pub tensor_bytes: usize,
    /// Offsets of the usage flag, the size and the backend's own data in `ggml_backend_buffer`.
    pub buffer_usage: usize,
    pub buffer_size: usize,
    pub buffer_context: usize,
    /// Offset of `n_backends` in `ggml_backend_sched`. `None` if unknown, which only matters for
    /// engines with a GPU.
    pub n_backends: Option<usize>,
    /// Offset of the array `backends` in the same struct. `None` if unknown, which only matters for
    /// engines that create several schedulers for a context.
    pub backends: Option<usize>,
    pub operations: Operations,
    /// Version reported by the library.
    pub version: Option<String>,
}

impl Layout {
    /// Distance between two `ggml_tensor` structs that the engine created one after the other in the
    /// same `ggml_context`, if that only contains the structs and not their data.
    pub fn tensor_distance(&self) -> usize {
        OBJECT_BYTES + self.tensor_bytes
    }
}

/// The `ggml_op` numbers that we need. They differ between versions.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Operations {
    pub count: u32,
    /// `GGML_OP_NONE`: the tensor isn't the result of an operation, but a weight, an input or part
    /// of the KV cache.
    pub none: u32,
    pub get_rows: u32,
    pub mul_mat_id: u32,
    /// `ADD_ID` adds a different row for each expert. Older versions don't have it.
    pub add_id: Option<u32>,
    /// ik_llama.cpp multiplies the up and the gate matrices of an expert in one operation.
    /// ENGINE(ik_llama.cpp 34eb4f67): ggml/src/ggml.c ggml_moe_up_gate_ext
    pub moe_up_gate: Option<u32>,
    /// Operations that only create a view and don't read any data.
    pub views: [u32; 4],
    /// Operations whose result contains all values of their source in the same order: `RESHAPE`
    /// and `CONT`.
    pub same_values: [u32; 2],
    /// `CPY`, which also converts a tensor to another type.
    pub copy: u32,
    pub scale: u32,
}

impl Operations {
    /// Whether this operation only reads the parts of a tensor that belong to the chosen experts.
    pub fn uses_experts(&self, operation: u32) -> bool {
        let all = [Some(self.mul_mat_id), self.add_id, self.moe_up_gate];
        all.contains(&Some(operation))
    }
}

/// Finds the variant above whose offsets match the accessor functions in `library`. If there is
/// none, the error describes the first difference to llama.cpp.
pub fn detect_layout(process: Process, library: &Image) -> Result<Layout, String> {
    compare(process, library, &LLAMA_CPP).or_else(|error| {
        // llama.cpp before b4111 has the same structs as the oldest of these versions, except for
        // the buffer functions. Only the fork contains this function.
        let (_, function) = IK_LLAMA_CPP[0].expert_probes[0];
        let is_fork = matches!(library.function(process, function), Ok(Some(_)));
        let mut variants = IK_LLAMA_CPP.iter().filter(|_| is_fork);
        variants
            .find_map(|variant| compare(process, library, variant).ok())
            .ok_or(error)
    })
}

fn compare(process: Process, library: &Image, variant: &'static Variant) -> Result<Layout, String> {
    let function = |name: &str| library.function(process, name).ok()?;
    let accessor = |name: &str| read_accessor(process, function(name)?);
    let code = |name: &str| read_code(process, function(name)?);
    let field = |name: &str| match accessor(name) {
        // No field has a larger offset.
        Some(Accessor::Field(offset)) if offset < 1 << 16 => usize::try_from(offset).ok(),
        _ => None,
    };
    let check = |name: &str, expected: usize, found: Option<usize>| match found {
        Some(found) if found == expected => Ok(()),
        Some(found) => Err(format!("{name} reads offset {found} instead of {expected}")),
        None => Err(format!("{name} is missing or has unexpected code")),
    };
    let accessed = |name: &str, instructions: &[&[u8]], offset_bytes: usize| {
        code(name).and_then(|code| accessed_field(&code, instructions, offset_bytes))
    };
    // A llamafile only contains the functions that it uses. These fields can also be found without
    // their accessors.
    let without_accessor = |name: &str| match name {
        // `n_nodes` is the next field after `size`, which has 4 bytes.
        "ggml_graph_size" => field("ggml_graph_n_nodes")?.checked_sub(4),
        // mov 0x10(%rdi),%rax: reads the address of the array before one of its elements.
        "ggml_graph_nodes" => accessed("ggml_graph_node", &[&[0x48, 0x8b, 0x47]], 1),
        // mov 0xf8(%rbx),%rax: a build with assertions checks the type of the tensor first.
        "ggml_get_data" => field("ggml_get_data_f32")
            .or_else(|| accessed("ggml_get_data_f32", &[&[0x48, 0x8b, 0x83]], 4)),
        // mov %esi,0x68(%rdi): writes the new value.
        "ggml_backend_buffer_get_usage" => {
            accessed("ggml_backend_buffer_set_usage", &[&[0x89, 0x77]], 1)
        }
        _ => None,
    };
    for (name, expected) in [
        ("ggml_graph_size", variant.graph_size),
        ("ggml_graph_n_nodes", variant.n_nodes),
        ("ggml_graph_nodes", variant.nodes),
        ("ggml_get_data", variant.data),
    ] {
        let found = field(name).or_else(|| without_accessor(name));
        check(name, expected, found)?;
    }
    let name_at = match accessor("ggml_get_name") {
        Some(Accessor::FieldAddress(offset)) => usize::try_from(offset).ok(),
        _ => None,
    };
    check("ggml_get_name", variant.name_at, name_at)?;
    // Returns the product of the four numbers in `ne`.
    let sizes = code("ggml_nelements").and_then(|code| multiplied_fields(&code));
    check("ggml_nelements", tensor::SIZES, sizes)?;
    // cmpl $GGML_OP_UNARY,0x50(%rdi): asserts that this is a unary operation.
    let operation = accessed("ggml_get_unary_op", &[&[0x83, 0x7f]], 1);
    check("ggml_get_unary_op", tensor::OPERATION, operation)?;
    // Sets a flag with orl $GGML_TENSOR_FLAG_INPUT,0x94(%rdi), and with orb if it's built with clang.
    let flags = accessed("ggml_set_input", &[&[0x83, 0x8f], &[0x80, 0x8f]], 4);
    check("ggml_set_input", tensor::FLAGS, flags)?;
    let mut view_accessors = variant.view_accessors.iter();
    let exported = view_accessors.find(|(name, _)| function(name).is_some());
    let (view_accessor, instruction) =
        exported.ok_or("no function shows the offset of view_src")?;
    let view_of = accessed(view_accessor, &[instruction], 4);
    check(view_accessor, variant.view_of, view_of)?;

    // This is the size of the struct plus that of the `ggml_object` in front of it. The struct is
    // larger in builds with a longer `GGML_MAX_NAME`.
    let tensor_bytes = match accessor("ggml_tensor_overhead") {
        Some(Accessor::Constant(bytes)) => usize::try_from(bytes)
            .ok()
            .and_then(|b| b.checked_sub(OBJECT_BYTES)),
        _ => None,
    };
    let is_plausible = |b: &usize| variant.tensor_bytes.contains(b) && b.is_multiple_of(8);
    let tensor_bytes = tensor_bytes
        .filter(is_plausible)
        .ok_or("unexpected code in ggml_tensor_overhead")?;

    // The layout of `ggml_backend_buffer` varies between versions, so these offsets are taken from
    // the accessors instead of being compared.
    let buffer = |name: &str| {
        let found = field(name).or_else(|| without_accessor(name));
        found.ok_or_else(|| format!("unexpected code in {name}"))
    };
    let buffer_size = buffer("ggml_backend_buffer_get_size")?;
    // `context` has no accessor. It is the only field between the buffer type and the size.
    // ENGINE(llama.cpp b13710, ik_llama.cpp 34eb4f67): ggml/src/ggml-backend-impl.h struct
    // ggml_backend_buffer
    let buffer_context = buffer("ggml_backend_buffer_get_type")? + 8;
    if buffer_context + 8 != buffer_size {
        return Err("unexpected layout of ggml_backend_buffer".into());
    }
    let table = match accessor("ggml_op_name") {
        Some(Accessor::Table(table)) => table,
        _ => return Err("unexpected code in ggml_op_name".into()),
    };
    let text = |name: &str| match accessor(name) {
        Some(Accessor::Constant(text)) => process.text(Address(text)).ok(),
        _ => None,
    };
    // ggml's build scripts use this value if the source code isn't in a git repository.
    // ENGINE(llama.cpp b13710): ggml/CMakeLists.txt GGML_BUILD_COMMIT
    let commit = text("ggml_commit").filter(|commit| commit != "unknown");
    let version = text("ggml_version").map(|number| match commit {
        Some(commit) => format!("ggml {number}, {commit}"),
        None => format!("ggml {number}"),
    });
    Ok(Layout {
        variant,
        tensor_bytes,
        buffer_usage: buffer("ggml_backend_buffer_get_usage")?,
        buffer_size,
        buffer_context,
        n_backends: field("ggml_backend_sched_get_n_backends"),
        backends: code("ggml_backend_sched_get_backend").and_then(|code| array_offset(&code)),
        operations: operations(process, table)?,
        version: version.or(variant.name.map(str::to_owned)),
    })
}

/// Reads the table of operation names. The index of a name is the number of the operation.
fn operations(process: Process, table: Address) -> Result<Operations, String> {
    let mut names = Vec::new();
    // The table has no length, so stop at the first entry that doesn't look like a name. No version
    // has more than 200 operations.
    for i in 0..1024 {
        let name = process
            .address(table.plus(8 * i))
            .and_then(|at| process.text(at));
        let is_name = |n: &String| {
            !n.is_empty()
                && n.bytes()
                    .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
        };
        match name.ok().filter(is_name) {
            Some(name) => names.push(name),
            None => break,
        }
    }
    let number = |name: &str| {
        let index = names
            .iter()
            .position(|n| n == name)
            .and_then(|n| u32::try_from(n).ok());
        index.ok_or_else(|| format!("operation {name} not found"))
    };
    let reshape = number("RESHAPE")?;
    Ok(Operations {
        count: u32::try_from(names.len()).unwrap_or(0),
        none: number("NONE")?,
        get_rows: number("GET_ROWS")?,
        mul_mat_id: number("MUL_MAT_ID")?,
        add_id: number("ADD_ID").ok(),
        moe_up_gate: number("MOE_FUSED_UP_GATE").ok(),
        views: [
            reshape,
            number("VIEW")?,
            number("PERMUTE")?,
            number("TRANSPOSE")?,
        ],
        same_values: [reshape, number("CONT")?],
        copy: number("CPY")?,
        scale: number("SCALE")?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The expected numbers were calculated by a compiler from the headers of these versions.
    #[test]
    fn layouts_of_ik_llama_cpp_match_its_headers() {
        let offsets = IK_LLAMA_CPP.each_ref().map(|variant| {
            [
                variant.view_of,
                variant.data,
                variant.name_at,
                *variant.tensor_bytes.start(),
                variant.graph_size,
                variant.n_nodes,
                variant.n_leafs,
                variant.nodes,
                variant.leafs,
            ]
        });
        let expected = [
            [288, 304, 312, 384, 16, 20, 24, 32, 48],
            [288, 304, 312, 384, 8, 12, 16, 24, 40],
            [288, 304, 312, 384, 0, 4, 8, 16, 32],
            [256, 272, 280, 352, 0, 4, 8, 16, 32],
            [240, 256, 264, 336, 0, 4, 8, 16, 32],
        ];
        assert_eq!(offsets, expected);
    }
}
