//! Determines which kind of memory contains a tensor, and what the tensor's `data` field means.
//!
//! Every ggml backend has its own kind of `ggml_backend_buffer`. The field only contains an address
//! in the engine's memory if the CPU uses the buffer. With CUDA, it contains an address on the GPU,
//! and with Vulkan an offset.
//!
//! The function `get_base` of a buffer returns where its data starts, and the code of this function
//! shows which kind of buffer it is. For the CPU, it returns the field `context`. GPU backends
//! return a constant, or a field of the struct that `context` points to.
//! ENGINE(llama.cpp b13710): ggml/src/ggml-backend.cpp ggml_backend_cpu_buffer_get_base,
//! ggml/src/ggml-cuda/ggml-cuda.cu ggml_backend_cuda_buffer_get_base,
//! ggml/src/ggml-vulkan/ggml-vulkan.cpp ggml_backend_vk_buffer_get_base

use std::{io, ops::Range};

use crate::{
    accessor::{Accessor, read_accessor},
    ggml::Layout,
    memory::{Address, Process},
    raw_struct::RawStruct,
};

/// The kind of memory that contains a tensor, and the meaning of the tensor's `data` field.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Memory {
    /// Memory that the CPU uses. The field contains the address.
    Cpu,
    /// Memory of a GPU. The field contains the address that the GPU uses. For an integrated GPU,
    /// this can be anonymous memory of the engine, which the CPU accesses at the same address.
    GpuAddress,
    /// Memory of a GPU. The field contains an offset in the buffer. It can look like a valid
    /// address if the program isn't position-independent.
    GpuOffset,
    /// The engine's expert cache in GPU memory, which contains only some experts of the tensor. The
    /// field isn't used, and the location of the complete tensor is unknown.
    ExpertCache,
}

/// The fields of a `ggml_backend_buffer` struct that we need.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Buffer {
    /// The functions `free_buffer` and `get_base`.
    pub functions: [Address; 2],
    pub usage: u32,
    pub size_bytes: u64,
    context: Address,
}

impl Buffer {
    pub fn read(process: Process, layout: &Layout, at: Address) -> io::Result<Buffer> {
        let (usage, size) = (layout.buffer_usage, layout.buffer_size);
        let mut bytes = vec![0; usage.max(size) + 8];
        process.read_pieces(&[(at, bytes.len())], &mut bytes)?;
        let fields = RawStruct(&bytes);
        let functions = layout.variant.buffer_functions;
        Ok(Buffer {
            functions: functions.map(|at| fields.address(at)),
            usage: fields.u32(usage),
            size_bytes: fields.u64(size),
            context: fields.address(layout.buffer_context),
        })
    }

    /// Determines where the data of this buffer is.
    pub fn data(&self, process: Process, layout: &Layout) -> io::Result<BufferData> {
        let [_, get_base] = self.functions;
        let (memory, start) = match read_accessor(process, get_base) {
            Some(Accessor::Constant(base)) => (Memory::GpuOffset, Address(base)),
            Some(Accessor::Indirect(pointer, field))
                if usize::try_from(pointer) == Ok(layout.buffer_context) =>
            {
                let base = process.address(self.context.plus(field.into()))?;
                (Memory::GpuAddress, base)
            }
            _ => (Memory::Cpu, self.context),
        };
        let range = start.0..start.0.saturating_add(self.size_bytes);
        Ok(BufferData { memory, range })
    }
}

/// Where the data of a buffer is.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct BufferData {
    /// `Cpu` for every buffer that isn't recognized as one of a GPU.
    memory: Memory,
    /// The values that the `data` fields of the tensors can have.
    range: Range<u64>,
}

impl BufferData {
    /// Returns whether a tensor with this `data` field can be in the buffer.
    /// ENGINE(llama.cpp b13710): ggml/src/ggml-backend.cpp ggml_backend_tensor_alloc
    pub fn contains(&self, data: Address) -> bool {
        self.range.contains(&data.0)
    }

    /// Returns the address range of the data, or `None` if it is in memory of a GPU.
    pub fn cpu_range(&self) -> Option<&Range<u64>> {
        (self.memory == Memory::Cpu).then_some(&self.range)
    }

    /// Returns the kind of memory that contains a tensor of this buffer. Returns `None` if it is
    /// unknown, because the buffer belongs to a backend that we don't know. The tensors of the RPC
    /// backend, for example, are on another machine.
    pub fn memory_of(&self, data: Address) -> Option<Memory> {
        let is_known = self.is_split(data) || self.contains(data);
        is_known.then_some(self.memory)
    }

    /// Returns whether a tensor of this buffer is split between several GPUs. All such tensors have
    /// the same offset, which is outside of the buffer, and the size of the buffer is only that of
    /// the largest part.
    /// ENGINE(llama.cpp b13710): ggml/src/ggml-backend-meta.cpp
    /// ggml_backend_meta_buffer_type_alloc_buffer_n
    pub fn is_split(&self, data: Address) -> bool {
        self.memory == Memory::GpuOffset && !self.contains(data)
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::ggml::{LLAMA_CPP, Operations};

    /// Field offsets in the buffer structs of the tests. The real ones depend on the version.
    pub const CONTEXT: usize = 24;
    pub const SIZE: usize = 32;
    pub const USAGE: usize = 40;

    /// Machine code of `get_base` in the official builds, except that `context` is at the offset
    /// from above.
    pub const VULKAN: [u8; 32] = padded(&[0xb8, 0, 0x10, 0, 0, 0xc3]);
    const CUDA: [u8; 32] = padded(&[0x48, 0x8b, 0x47, 0x18, 0x48, 0x8b, 0x40, 0x08, 0xc3]);
    const CPU: [u8; 32] = padded(&[
        0x48, 0x8b, 0x47, 0x18, 0x48, 0x8d, 0x50, 0x1f, 0x48, 0x83, 0xe2, 0xe0, 0xa8, 0x1f, 0x48,
        0x0f, 0x45, 0xc2, 0xc3,
    ]);

    /// Appends `nop` instructions, like the compiler does between two functions.
    const fn padded(code: &[u8]) -> [u8; 32] {
        let mut bytes = [0x90; 32];
        let mut i = 0;
        while i < code.len() {
            bytes[i] = code[i];
            i += 1;
        }
        bytes
    }

    /// The layout that the tests use.
    pub fn layout() -> Layout {
        let operations = Operations {
            count: 3,
            none: 0,
            get_rows: 1,
            mul_mat_id: 1,
            add_id: None,
            moe_up_gate: None,
            views: [2; 4],
            same_values: [2; 2],
            copy: 2,
            scale: 2,
        };
        Layout {
            variant: &LLAMA_CPP,
            tensor_bytes: *LLAMA_CPP.tensor_bytes.start(),
            buffer_context: CONTEXT,
            n_backends: None,
            backends: None,
            buffer_size: SIZE,
            buffer_usage: USAGE,
            operations,
            version: None,
        }
    }

    fn address<T>(value: &T) -> u64 {
        u64::try_from((&raw const *value).addr()).unwrap()
    }

    #[test]
    fn kind_of_memory_is_determined_by_the_code_of_the_buffer() {
        const SIZE: u64 = 0x100;
        const DEVICE: u64 = 0x7000_0000_0000;
        // The private struct of a GPU backend. CUDA's contains the address in the second field.
        let private = [1, DEVICE];
        let (context, host) = (address(&private), 0x5000_0000);
        // The last column is the result for a tensor outside of the buffer.
        let cases = [
            ("CPU", CPU, host, host, Memory::Cpu, None),
            ("CUDA", CUDA, context, DEVICE, Memory::GpuAddress, None),
            (
                "Vulkan",
                VULKAN,
                context,
                0x1000,
                Memory::GpuOffset,
                Some(Memory::GpuOffset),
            ),
        ];
        for (name, code, context, start, inside, outside) in cases {
            let buffer = [0, address(&code), 0, context, SIZE, 1_u64];
            let at = Address(address(&buffer));
            let buffer = Buffer::read(Process::current(), &layout(), at).unwrap();
            assert_eq!((buffer.usage, buffer.size_bytes), (1, SIZE), "{name}");
            let data = buffer.data(Process::current(), &layout()).unwrap();
            for at in [start, start + SIZE - 1].map(Address) {
                assert!(data.contains(at), "{name}");
                assert_eq!(data.memory_of(at), Some(inside), "{name}");
            }
            for at in [start - 1, start + SIZE].map(Address) {
                assert!(!data.contains(at), "{name}");
                assert_eq!(data.memory_of(at), outside, "{name}");
            }
        }
    }

    /// The engine can free the buffer while we read it.
    #[test]
    fn freed_private_struct_of_a_backend_is_an_error() {
        let buffer = Buffer {
            functions: [Address::NONE, Address(address(&CUDA))],
            usage: 1,
            size_bytes: 0x100,
            context: Address(0x10),
        };
        assert!(buffer.data(Process::current(), &layout()).is_err());
    }
}
