//! Parses `ggml_tensor` structs that were copied from the engine's memory.

use crate::{
    ggml::{FLAG_COMPUTE, tensor},
    memory::Address,
};

/// The fields of a weight's `ggml_tensor` struct that we need.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct Weight {
    pub name: String,
    /// The `ggml_type` number.
    pub ty: u32,
    pub size_bytes: u64,
    pub data: Address,
    /// The engine has repacked it into a faster layout.
    pub is_repacked: bool,
    /// Size of the third dimension, which is the number of experts in a stacked expert tensor.
    pub experts: u32,
}

/// Bytes of a struct that was copied from the engine's memory, usually a `ggml_tensor`.
#[derive(Clone, Copy)]
pub struct RawStruct<'a>(pub &'a [u8]);

impl<'a> RawStruct<'a> {
    pub fn u32(&self, at: usize) -> u32 {
        u32::from_le_bytes([self.0[at], self.0[at + 1], self.0[at + 2], self.0[at + 3]])
    }

    pub fn u64(&self, at: usize) -> u64 {
        u64::from(self.u32(at)) | u64::from(self.u32(at + 4)) << 32
    }

    pub fn address(&self, at: usize) -> Address {
        Address(self.u64(at))
    }

    pub fn operation(&self) -> u32 {
        self.u32(tensor::OPERATION)
    }

    pub fn is_computed(&self) -> bool {
        self.u32(tensor::FLAGS) & FLAG_COMPUTE != 0
    }

    pub fn sizes(&self) -> [u64; 4] {
        [0, 1, 2, 3].map(|i| self.u64(tensor::SIZES + 8 * i))
    }

    /// Total size, computed as `nb[3] * ne[3]`. This is correct for contiguous tensors, which all
    /// weights are, and doesn't need a table of block sizes per type.
    pub fn size_bytes(&self) -> u64 {
        self.u64(tensor::STRIDES + 24)
            .saturating_mul(self.sizes()[3])
    }

    pub fn sources(self) -> impl Iterator<Item = Address> + use<'a> {
        (0..tensor::MAX_SOURCES).map(move |i| self.address(tensor::SOURCES + 8 * i))
    }

    pub fn source(&self, i: usize) -> Address {
        self.address(tensor::SOURCES + 8 * i)
    }

    pub fn view_of(&self) -> Address {
        self.address(tensor::VIEW_OF)
    }

    pub fn is_repacked(&self) -> bool {
        self.u64(self.0.len() - tensor::EXTRA_FROM_END) != 0
    }

    pub fn name(&self) -> &'a [u8] {
        let field = &self.0[tensor::NAME..self.0.len() - tensor::EXTRA_FROM_END];
        &field[..field.iter().position(|b| *b == 0).unwrap_or(field.len())]
    }

    pub fn weight(&self) -> Weight {
        Weight {
            name: String::from_utf8_lossy(self.name()).into_owned(),
            ty: self.u32(tensor::TYPE),
            size_bytes: self.size_bytes(),
            data: self.address(tensor::DATA),
            is_repacked: self.is_repacked(),
            experts: to_u32(self.sizes()[2]),
        }
    }
}

/// Narrows a dimension to 32 bits. Larger values are garbage, so they are clamped.
pub fn to_u32(size: u64) -> u32 {
    u32::try_from(size).unwrap_or(u32::MAX)
}
