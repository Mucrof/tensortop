//! Parses structs that were copied from the engine's memory.

use crate::{
    buffer::Memory,
    ggml::{Variant, tensor, type_before_repacking},
    memory::Address,
};

/// The fields of a weight's `ggml_tensor` struct that we need.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct Weight {
    pub name: String,
    /// The `ggml_type` number. For a repacked tensor, this is the type in the model file.
    pub ty: u32,
    pub size_bytes: u64,
    /// The field of the struct. Depending on `memory`, it isn't an address. See
    /// [`Weight::address`].
    pub data: Address,
    /// `None` if unknown.
    pub memory: Option<Memory>,
    /// The engine has repacked it into a faster layout.
    pub is_repacked: bool,
    /// Size of the second dimension.
    pub rows: u32,
    /// Size of the third dimension, which is the number of experts in a stacked expert tensor.
    pub experts: u32,
    /// Address of the buffer struct. Every model allocates its own buffers.
    /// ENGINE(llama.cpp b13710): src/llama-model.cpp llama_model_base::load_tensors
    pub buffer: Address,
}

impl Weight {
    /// Returns the address of the data. If a GPU uses this address, the engine doesn't necessarily
    /// have memory there. Returns `None` if the address is unknown.
    pub fn address(&self) -> Option<Address> {
        match self.memory? {
            Memory::Cpu | Memory::GpuAddress => Some(self.data),
            Memory::GpuOffset | Memory::ExpertCache => None,
        }
    }

    /// Returns how many rows of this matrix a view contains, given the size of the view. `None` if it
    /// contains all of them, or if this isn't a matrix.
    pub fn viewed_rows(&self, view_bytes: u64) -> Option<u64> {
        let all_rows = u64::from(self.rows);
        let row_bytes = self.size_bytes.checked_div(all_rows)?.max(1);
        let rows = view_bytes.div_ceil(row_bytes);
        (self.experts == 1 && rows < all_rows).then_some(rows)
    }
}

/// Bytes of a struct that was copied from the engine's memory.
#[derive(Clone, Copy)]
pub struct RawStruct<'a>(pub &'a [u8]);

impl RawStruct<'_> {
    pub fn u32(&self, at: usize) -> u32 {
        u32::from_le_bytes([self.0[at], self.0[at + 1], self.0[at + 2], self.0[at + 3]])
    }

    pub fn u64(&self, at: usize) -> u64 {
        u64::from(self.u32(at)) | u64::from(self.u32(at + 4)) << 32
    }

    pub fn address(&self, at: usize) -> Address {
        Address(self.u64(at))
    }
}

/// A `ggml_tensor` struct that was copied from the engine's memory.
#[derive(Clone, Copy)]
pub struct RawTensor<'a> {
    fields: RawStruct<'a>,
    variant: &'static Variant,
}

impl<'a> RawTensor<'a> {
    pub fn new(bytes: &'a [u8], variant: &'static Variant) -> RawTensor<'a> {
        let fields = RawStruct(bytes);
        RawTensor { fields, variant }
    }

    /// The `ggml_type` number, see [`type_before_repacking`].
    pub fn ty(&self) -> u32 {
        type_before_repacking(self.fields.u32(tensor::TYPE))
    }

    pub fn operation(&self) -> u32 {
        self.fields.u32(tensor::OPERATION)
    }

    /// The parameters of a `SCALE` operation: the factor, and what is added to the product.
    /// ENGINE(llama.cpp b13710): ggml/src/ggml.c ggml_scale_impl
    pub fn scale_and_bias(&self) -> [f32; 2] {
        [0, 4].map(|at| f32::from_bits(self.fields.u32(tensor::PARAMETERS + at)))
    }

    /// Whether the flag of operations that have to be computed is set.
    pub fn is_computed(&self) -> bool {
        let flag = self.variant.compute_flag.unwrap_or(0);
        self.fields.u32(tensor::FLAGS) & flag != 0
    }

    pub fn sizes(&self) -> [u64; 4] {
        [0, 1, 2, 3].map(|i| self.fields.u64(tensor::SIZES + 8 * i))
    }

    /// Total size, computed as `nb[3] * ne[3]`. This is correct for contiguous tensors, which all
    /// weights are, and doesn't need a table of block sizes per type.
    pub fn size_bytes(&self) -> u64 {
        self.bytes_along(3)
    }

    /// Size of the memory that a view covers, including gaps between its rows. In a transposed view,
    /// the last dimension doesn't have the largest stride. The first dimension is left out, because
    /// the stride of a quantized type is the size of a block there.
    pub fn view_bytes(&self) -> u64 {
        self.bytes_along(1)
            .max(self.bytes_along(2))
            .max(self.bytes_along(3))
    }

    fn bytes_along(&self, dimension: usize) -> u64 {
        let stride = self.fields.u64(tensor::STRIDES + 8 * dimension);
        stride.saturating_mul(self.sizes()[dimension])
    }

    pub fn sources(self) -> impl Iterator<Item = Address> + use<'a> {
        (0..self.variant.max_sources).map(move |i| self.source(i))
    }

    pub fn source(&self, i: usize) -> Address {
        self.fields.address(self.variant.sources + 8 * i)
    }

    pub fn view_of(&self) -> Address {
        self.fields.address(self.variant.view_of)
    }

    /// The `ggml_backend_buffer` that contains the data.
    pub fn buffer(&self) -> Address {
        self.fields.address(tensor::BUFFER)
    }

    pub fn data(&self) -> Address {
        self.fields.address(self.variant.data)
    }

    /// llama.cpp sets `extra`, and ik_llama.cpp changes the type.
    pub fn is_repacked(&self) -> bool {
        self.fields.u64(self.extra()) != 0 || self.fields.u32(tensor::TYPE) != self.ty()
    }

    pub fn name(&self) -> &'a [u8] {
        let field = &self.fields.0[self.variant.name_at..self.extra()];
        &field[..field.iter().position(|b| *b == 0).unwrap_or(field.len())]
    }

    /// If this is a copy that the scheduler has made for another backend, such as
    /// `Vulkan0#blk.0.ffn_up_exps.weight#s3`, returns the name of the original. The result is empty
    /// if the name was too long and its end is missing.
    /// ENGINE(llama.cpp b13710): ggml/src/ggml-backend.cpp ggml_backend_sched_split_graph
    pub fn original_name(&self) -> Option<&'a [u8]> {
        let name = self.name();
        let is_separator = |byte: &u8| *byte == b'#';
        let (first, last) = (
            name.iter().position(is_separator)?,
            name.iter().rposition(is_separator)?,
        );
        Some(name.get(first + 1..last).unwrap_or_default())
    }

    /// `memory` depends on the buffer that contains the tensor.
    pub fn weight(&self, memory: Option<Memory>) -> Weight {
        Weight {
            name: String::from_utf8_lossy(self.name()).into_owned(),
            ty: self.ty(),
            size_bytes: self.size_bytes(),
            data: self.data(),
            memory,
            is_repacked: self.is_repacked(),
            rows: to_u32(self.sizes()[1]),
            experts: to_u32(self.sizes()[2]),
            buffer: self.buffer(),
        }
    }

    /// Offset of the field `extra`, which follows the name.
    fn extra(&self) -> usize {
        self.fields.0.len() - self.variant.extra_from_end
    }
}

/// Narrows a dimension to 32 bits. Larger values are garbage, so they are clamped.
pub fn to_u32(size: u64) -> u32 {
    u32::try_from(size).unwrap_or(u32::MAX)
}
