//! The record that an engine has of a tensor: what it is, and where its numbers are.

use crate::{
    ggml::{SWITCHED_ON, tensor},
    memory::Address,
};

/// A weight as the engine describes it.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct Weight {
    pub name: String,
    /// The number of its type.
    pub ty: u32,
    pub size_bytes: u64,
    pub data: Address,
    /// The engine has rearranged it for faster computing.
    pub converted: bool,
    /// How many experts it holds, when it holds experts.
    pub experts: u32,
}

/// In a copy of the engine's memory.
#[derive(Clone, Copy)]
pub struct Record<'a>(pub &'a [u8]);

impl<'a> Record<'a> {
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

    pub fn switched_on(&self) -> bool {
        self.u32(tensor::FLAGS) & SWITCHED_ON != 0
    }

    pub fn sizes(&self) -> [u64; 4] {
        [0, 1, 2, 3].map(|i| self.u64(tensor::SIZES + 8 * i))
    }

    /// All its bytes when no gaps lie between its rows, which holds for every weight: the last
    /// distance times the last size. This needs no table of the types.
    pub fn size_bytes(&self) -> u64 {
        self.u64(tensor::STRIDES + 24)
            .saturating_mul(self.sizes()[3])
    }

    pub fn sources(self) -> impl Iterator<Item = Address> + use<'a> {
        (0..tensor::MOST_SOURCES).map(move |i| self.address(tensor::SOURCES + 8 * i))
    }

    pub fn source(&self, i: usize) -> Address {
        self.address(tensor::SOURCES + 8 * i)
    }

    pub fn view_of(&self) -> Address {
        self.address(tensor::VIEW_OF)
    }

    pub fn converted(&self) -> bool {
        self.u64(self.0.len() - tensor::EXTRA_FROM_END) != 0
    }

    pub fn name(&self) -> &'a [u8] {
        let field = &self.0[tensor::NAME..self.0.len() - tensor::EXTRA_FROM_END];
        &field[..field.iter().position(|b| *b == 0).unwrap_or(field.len())]
    }

    /// What it says about the weight that it describes.
    pub fn weight(&self) -> Weight {
        Weight {
            name: String::from_utf8_lossy(self.name()).into_owned(),
            ty: self.u32(tensor::TYPE),
            size_bytes: self.size_bytes(),
            data: self.address(tensor::DATA),
            converted: self.converted(),
            experts: small(self.sizes()[2]),
        }
    }
}

/// A size out of a record. What does not fit is no size of anything real.
pub fn small(size: u64) -> u32 {
    u32::try_from(size).unwrap_or(u32::MAX)
}
