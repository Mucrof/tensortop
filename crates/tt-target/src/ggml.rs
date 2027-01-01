//! Layout of the ggml structs, and a check of it against ggml's own accessor functions.
//!
//! An accessor such as `ggml_graph_n_nodes` only reads one field, so its machine code contains the
//! offset of the field. The decoder knows the few instruction sequences that compilers generate for
//! such functions. If it finds anything else, the engine is rejected, because wrong offsets would
//! silently give wrong results.

use std::ops::RangeInclusive;

use tt_probe::Probe;

use crate::{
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
    /// Reads the field `view_src`: a function, and the part of the instruction before the offset.
    pub view_accessor: (&'static str, &'static [u8]),
    /// Shown as the version if the library doesn't report one.
    pub name: Option<&'static str>,
}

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
    // llama_moe_cache::flush_uploads(ggml_backend *)
    optional_expert_probes: &[(
        Probe::Upload,
        "_ZN15llama_moe_cache13flush_uploadsEP12ggml_backend",
    )],
    buffer_functions: [0, 8],
    // cmpq $0,0xe8(%rdi): checks whether view_src is null.
    view_accessor: ("ggml_is_view", &[0x48, 0x83, 0xbf]),
    name: None,
};

/// ENGINE(ik_llama.cpp 34eb4f67): ggml/include/ggml.h struct ggml_tensor, struct ggml_cgraph,
/// ggml/src/ggml-backend-impl.h struct ggml_backend_buffer_i, ggml/src/iqk/iqk_mul_mat.h
/// This fork has kept the field `grad`, and an operation can have more sources. The value 16 is
/// another flag. A build with GGML_NUMA_SHARD has more fields after `extra` and is rejected because
/// of its size.
pub static IK_LLAMA_CPP: Variant = Variant {
    sources: 160,
    max_sources: 16,
    view_of: 288,
    data: 304,
    name_at: 312,
    extra_from_end: 8,
    tensor_bytes: 384..=384,
    graph_size: 16,
    n_nodes: 20,
    n_leafs: 24,
    nodes: 32,
    leafs: 48,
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
    // mov 0x120(%rdi),%rax: asserts that view_src isn't null. ggml_is_view isn't exported.
    view_accessor: ("ggml_backend_view_init", &[0x48, 0x8b, 0x87]),
    name: Some("ik_llama.cpp"),
};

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

/// What an accessor function returns.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Accessor {
    /// The field at this offset, or its address.
    Field(u32),
    /// The field at the second offset of another struct. The field at the first offset points to it.
    Indirect(u32, u32),
    Constant(u64),
    /// The address of static data, such as a string.
    Fixed(Address),
    /// An entry of the table at this address.
    Table(Address),
}

/// Number of bytes to read of an accessor function. Many are shorter, but reading past their end is
/// fine, because more of the library's code follows.
const ACCESSOR_BYTES: usize = 32;

/// Returns what the function at this address returns, or `None` if it isn't a simple accessor.
pub fn read_accessor(process: Process, address: Address) -> Option<Accessor> {
    decode(&process.read::<ACCESSOR_BYTES>(address).ok()?, address)
}

/// Decodes the machine code of an accessor function that is loaded at `address`. Returns `None` if
/// it contains anything unexpected.
fn decode(code: &[u8], address: Address) -> Option<Accessor> {
    let u32_at = |at: usize| {
        code.get(at..at + 4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    // RIP-relative addresses count from the end of the instruction.
    let operation_index = |at: usize| {
        let distance = i64::from(u32_at(at + 3)?.cast_signed());
        let next_instruction = address.0.checked_add(u64::try_from(at + 7).ok()?)?;
        next_instruction.checked_add_signed(distance).map(Address)
    };
    let follow = |found: Option<Accessor>, offset| match found {
        Some(Accessor::Field(pointer)) => Some(Accessor::Indirect(pointer, offset)),
        _ => None,
    };
    let mut at = 0;
    let mut found = None;
    while at < code.len() {
        at += match &code[at..] {
            // endbr64
            [0xf3, 0x0f, 0x1e, 0xfa, ..] => 4,
            // sub $8,%rsp and add $8,%rsp
            [0x48, 0x83, 0xec | 0xc4, 0x08, ..] => 4,
            // test %rdi,%rdi and the jump to the null pointer assertion
            [0x48, 0x85, 0xff, ..] => 3,
            [0x74, ..] => 2,
            [0x0f, 0x84, ..] => 6,
            // mov %edi,%edi and movslq %edi,%rdi: widens the operation number
            [0x89, 0xff, ..] => 2,
            [0x48, 0x63, 0xff, ..] => 3,
            // ret
            [0xc3, ..] => return found,
            // mov N(%rax),%rax with an 8-bit, a 32-bit and no displacement, after a field was read
            [0x48, 0x8b, 0x40, offset, ..] => {
                found = Some(follow(found, u32::from(*offset))?);
                4
            }
            [0x48, 0x8b, 0x80, ..] => {
                found = Some(follow(found, u32_at(at + 3)?)?);
                7
            }
            [0x48, 0x8b, 0x00, ..] => {
                found = Some(follow(found, 0)?);
                3
            }
            // An accessor returns right after the read, so this is something else.
            _ if found.is_some() => return None,
            // mov N(%rdi),%eax with an 8-bit, a 32-bit and no displacement
            [0x8b, 0x47, offset, ..] => {
                found = Some(Accessor::Field(u32::from(*offset)));
                3
            }
            [0x8b, 0x87, ..] => {
                found = Some(Accessor::Field(u32_at(at + 2)?));
                6
            }
            [0x8b, 0x07, ..] => {
                found = Some(Accessor::Field(0));
                2
            }
            // mov N(%rdi),%rax and lea N(%rdi),%rax
            [0x48, 0x8b | 0x8d, 0x47, offset, ..] => {
                found = Some(Accessor::Field(u32::from(*offset)));
                4
            }
            [0x48, 0x8b | 0x8d, 0x87, ..] => {
                found = Some(Accessor::Field(u32_at(at + 3)?));
                7
            }
            // mov $N,%eax and movabs $N,%rax
            [0xb8, ..] => {
                found = Some(Accessor::Constant(u32_at(at + 1)?.into()));
                5
            }
            [0x48, 0xb8, ..] => {
                let (low, high) = (u32_at(at + 2)?, u32_at(at + 6)?);
                found = Some(Accessor::Constant(u64::from(high) << 32 | u64::from(low)));
                10
            }
            // lea TABLE(%rip),%rax; mov (%rax,%rdi,8),%rax
            [0x48, 0x8d, 0x05, _, _, _, _, 0x48, 0x8b, 0x04, 0xf8, ..] => {
                found = Some(Accessor::Table(operation_index(at)?));
                11
            }
            // lea TEXT(%rip),%rax
            [0x48, 0x8d, 0x05, ..] => {
                found = Some(Accessor::Fixed(operation_index(at)?));
                7
            }
            _ => return None,
        };
    }
    None
}

/// Returns the offset of the array that a function reads an element of, or `None` if the code
/// doesn't contain the usual instruction. The array is in the struct that the first argument points
/// to, and has elements of 8 bytes.
fn array_offset(code: &[u8]) -> Option<usize> {
    let offset = code.windows(5).find_map(|instruction| match instruction {
        // mov N(%rdi,INDEX,8),%rax with any index register
        [0x48, 0x8b, 0x44, operand, offset] if operand & 0xc7 == 0xc7 => Some(*offset),
        _ => None,
    });
    // A higher number would be a negative displacement.
    let offset = offset.filter(|offset| *offset < 0x80 && offset.is_multiple_of(8));
    offset.map(usize::from)
}

/// Finds the variant above whose offsets match the accessor functions in `library`. If there is
/// none, the error describes the first difference to llama.cpp.
pub fn detect_layout(process: Process, library: &Image) -> Result<Layout, String> {
    compare(process, library, &LLAMA_CPP)
        .or_else(|error| compare(process, library, &IK_LLAMA_CPP).map_err(|_| error))
}

fn compare(process: Process, library: &Image, variant: &'static Variant) -> Result<Layout, String> {
    let code = |name: &str| {
        let address = library.function(process, name).ok()??;
        Some((process.read::<ACCESSOR_BYTES>(address).ok()?, address))
    };
    let decode_accessor =
        |name: &str| code(name).and_then(|(code, address)| decode(&code, address));
    let field = |name: &str| match decode_accessor(name) {
        // No field has a larger offset. A negative displacement also ends up here, because it's
        // decoded as a huge number.
        Some(Accessor::Field(index)) if index < 1 << 16 => usize::try_from(index).ok(),
        _ => None,
    };
    let check = |name: &str, expected: usize, found: Option<usize>| match found {
        Some(found) if found == expected => Ok(()),
        Some(found) => Err(format!("{name} reads offset {found} instead of {expected}")),
        None => Err(format!("{name} is missing or has unexpected code")),
    };
    for (name, expected) in [
        ("ggml_graph_size", variant.graph_size),
        ("ggml_graph_n_nodes", variant.n_nodes),
        ("ggml_graph_nodes", variant.nodes),
        ("ggml_get_data", variant.data),
        ("ggml_get_name", variant.name_at),
    ] {
        check(name, expected, field(name))?;
    }
    let (view_accessor, view_instruction) = variant.view_accessor;
    // These functions do more than read a field, so search them for one instruction that contains
    // the offset. Listed are its fixed bytes, the position of the offset in it, and the size of the
    // offset in bytes.
    for (name, instruction, at, bytes, expected) in [
        // mov 0x10(%rdi),%rax: reads ne[0].
        (
            "ggml_nelements",
            &[0x48, 0x8b, 0x47][..],
            3,
            1,
            tensor::SIZES,
        ),
        // cmpl $GGML_OP_UNARY,0x50(%rdi): asserts that this is a unary operation.
        (
            "ggml_get_unary_op",
            &[0x83, 0x7f][..],
            2,
            1,
            tensor::OPERATION,
        ),
        // orl $GGML_TENSOR_FLAG_INPUT,0x94(%rdi): sets a flag.
        ("ggml_set_input", &[0x83, 0x8f][..], 2, 4, tensor::FLAGS),
        (view_accessor, view_instruction, 3, 4, variant.view_of),
    ] {
        let found = code(name).and_then(|(code, _)| {
            let start = code
                .windows(instruction.len())
                .position(|w| w == instruction)?;
            let displacement = code.get(start + at..start + at + bytes)?;
            Some(
                displacement
                    .iter()
                    .rev()
                    .fold(0, |sum, byte| sum << 8 | usize::from(*byte)),
            )
        });
        check(name, expected, found)?;
    }

    // This is the size of the struct plus that of the `ggml_object` in front of it. The struct is
    // larger in builds with a longer `GGML_MAX_NAME`.
    // ENGINE(llama.cpp b13710): ggml/src/ggml.c GGML_OBJECT_SIZE
    const OBJECT: usize = 32;
    let tensor_bytes = match decode_accessor("ggml_tensor_overhead") {
        Some(Accessor::Constant(bytes)) => usize::try_from(bytes)
            .ok()
            .and_then(|b| b.checked_sub(OBJECT)),
        _ => None,
    };
    let is_plausible = |b: &usize| variant.tensor_bytes.contains(b) && b.is_multiple_of(8);
    let tensor_bytes = tensor_bytes
        .filter(is_plausible)
        .ok_or("unexpected code in ggml_tensor_overhead")?;

    // The layout of `ggml_backend_buffer` varies between versions, so these offsets are taken from
    // the accessors instead of being compared.
    let buffer = |name: &str| field(name).ok_or_else(|| format!("unexpected code in {name}"));
    let buffer_size = buffer("ggml_backend_buffer_get_size")?;
    // `context` has no accessor. It is the only field between the buffer type and the size.
    // ENGINE(llama.cpp b13710, ik_llama.cpp 34eb4f67): ggml/src/ggml-backend-impl.h struct
    // ggml_backend_buffer
    let buffer_context = buffer("ggml_backend_buffer_get_type")? + 8;
    if buffer_context + 8 != buffer_size {
        return Err("unexpected layout of ggml_backend_buffer".into());
    }
    let table = match decode_accessor("ggml_op_name") {
        Some(Accessor::Table(table)) => table,
        _ => return Err("unexpected code in ggml_op_name".into()),
    };
    let version = |name: &str| match decode_accessor(name) {
        Some(Accessor::Fixed(text)) => process.text(text).ok(),
        _ => None,
    };
    let commit = version("ggml_commit")
        .map(|c| format!(", {c}"))
        .unwrap_or_default();
    Ok(Layout {
        variant,
        tensor_bytes,
        buffer_usage: buffer("ggml_backend_buffer_get_usage")?,
        buffer_size,
        buffer_context,
        n_backends: field("ggml_backend_sched_get_n_backends"),
        backends: code("ggml_backend_sched_get_backend").and_then(|(code, _)| array_offset(&code)),
        operations: operations(process, table)?,
        version: version("ggml_version")
            .map(|v| format!("ggml {v}{commit}"))
            .or(variant.name.map(str::to_owned)),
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

    #[test]
    fn accessors_are_decoded_and_other_functions_are_rejected() {
        // Machine code from a build of b13710 and from an official release.
        let at = Address(0x1000);
        for (code, expected) in [
            (
                &[0xf3, 0x0f, 0x1e, 0xfa, 0x8b, 0x47, 0x04, 0xc3][..],
                Some(Accessor::Field(4)),
            ),
            (
                &[0x48, 0x8b, 0x87, 0xf8, 0, 0, 0, 0xc3],
                Some(Accessor::Field(248)),
            ),
            (
                &[0x48, 0x8d, 0x87, 0, 1, 0, 0, 0xc3],
                Some(Accessor::Field(256)),
            ),
            (&[0xb8, 0x70, 1, 0, 0, 0xc3], Some(Accessor::Constant(368))),
            (
                &[0x48, 0x8d, 0x05, 0x10, 0, 0, 0, 0xc3],
                Some(Accessor::Fixed(Address(0x1017))),
            ),
            (
                &[
                    0x89, 0xff, 0x48, 0x8d, 0x05, 0xf0, 0xff, 0xff, 0xff, 0x48, 0x8b, 0x04, 0xf8,
                    0xc3,
                ],
                Some(Accessor::Table(Address(0xff9))),
            ),
            // The start of a buffer: CUDA, Vulkan, several GPUs, and a CPU buffer, which rounds the
            // address up.
            (
                &[0x48, 0x8b, 0x47, 0x78, 0x48, 0x8b, 0x40, 0x08, 0xc3],
                Some(Accessor::Indirect(0x78, 8)),
            ),
            (
                &[0xb8, 0, 0x10, 0, 0, 0xc3],
                Some(Accessor::Constant(0x1000)),
            ),
            (
                &[0x48, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0x10, 0xc3],
                Some(Accessor::Constant(0x1000_0000_0000_0000)),
            ),
            (
                &[
                    0x48, 0x8b, 0x47, 0x78, 0x48, 0x8d, 0x50, 0x1f, 0x48, 0x83, 0xe2, 0xe0, 0xa8,
                    0x1f, 0x48, 0x0f, 0x45, 0xc2, 0xc3,
                ],
                None,
            ),
            // Reads a field of a constant address.
            (&[0xb8, 0, 0x10, 0, 0, 0x48, 0x8b, 0x40, 0x08, 0xc3], None),
            // Modifies the value after reading it, so it isn't an accessor.
            (&[0x8b, 0x47, 0x04, 0x83, 0xc0, 0x01, 0xc3], None),
            (&[0x55, 0x48, 0x89, 0xe5, 0xc3], None),
        ] {
            assert_eq!(decode(code, at), expected, "{code:02x?}");
        }
    }

    #[test]
    fn array_offset_is_read_from_the_accessor() {
        // `ggml_backend_sched_get_backend` in Ubuntu's package with llama.cpp b8681 and in
        // ik_llama.cpp 34eb4f67.
        let ubuntu = [
            0xf3, 0x0f, 0x1e, 0xfa, 0x55, 0x48, 0x89, 0xe5, 0x48, 0x85, 0xff, 0x74, 0x34, 0x85,
            0xf6, 0x78, 0x0f, 0x39, 0x77, 0x04, 0x7e, 0x0a, 0x48, 0x63, 0xf6, 0x5d, 0x48, 0x8b,
            0x44, 0xf7, 0x08, 0xc3,
        ];
        let ik_llama = [
            0xf3, 0x0f, 0x1e, 0xfa, 0x85, 0xf6, 0x78, 0x0e, 0x39, 0x77, 0x04, 0x7e, 0x09, 0x48,
            0x63, 0xf6, 0x48, 0x8b, 0x44, 0xf7, 0x08, 0xc3, 0x50, 0x48, 0x8d, 0x0d, 0x42, 0x80,
            0xf6, 0x01, 0x48, 0x8d,
        ];
        assert_eq!(array_offset(&ubuntu), Some(8));
        assert_eq!(array_offset(&ik_llama), Some(8));
        // mov 0x10(%rdi,%rax,8),%rax
        assert_eq!(
            array_offset(&[0x48, 0x8b, 0x44, 0xc7, 0x10, 0xc3]),
            Some(16)
        );
        for other in [
            // mov 0x8(%rsi,%rax,8),%rax reads from the second argument.
            &[0x48, 0x8b, 0x44, 0xc6, 0x08, 0xc3][..],
            // mov 0x8(%rdi,%rsi,4),%rax has elements of 4 bytes.
            &[0x48, 0x8b, 0x44, 0xb7, 0x08, 0xc3],
            // mov -0x8(%rdi,%rsi,8),%rax
            &[0x48, 0x8b, 0x44, 0xf7, 0xf8, 0xc3],
            &[0xc3],
        ] {
            assert_eq!(array_offset(other), None, "{other:02x?}");
        }
    }
}
