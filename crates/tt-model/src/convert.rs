//! Predicts which tensors llama.cpp repacks when it loads a model.
//!
//! Repacking interleaves the rows of a quantized matrix for faster CPU kernels. The result is a
//! copy in anonymous memory, and the original in the model file is no longer read.

use crate::kind::Name;
use crate::{Model, Reading, Tensor, TensorNo, TensorType};

/// Types that are repacked on a CPU with AVX2. With AVX-512, `Q2_K` is repacked too.
// ENGINE(llama.cpp b13710): ggml/src/ggml-cpu/repack.cpp ggml_repack_get_optimal_repack_type
const TYPES: [TensorType; 4] = [
    TensorType::Q4_0,
    TensorType::Q4_K,
    TensorType::IQ4_NL,
    TensorType::MXFP4,
];
/// Number of rows that are interleaved. Matrices whose row count isn't a multiple of it are not
/// repacked.
const ROWS: u64 = 8;

impl Model {
    /// Returns the tensors that llama.cpp repacks when it loads this model with default options on
    /// an x86-64 CPU with AVX2 but without AVX-512, and without a GPU.
    ///
    /// The repacked copy has the same size as the original. These tensors are not read from the
    /// file again, except for an embedding table that is also the output matrix: its rows are still
    /// looked up in the file.
    pub fn converted_at_load(&self) -> impl Iterator<Item = TensorNo> {
        self.tensors()
            .filter(|(_, tensor)| self.converts(tensor))
            .map(|(no, _)| no)
    }

    fn converts(&self, tensor: &Tensor) -> bool {
        // Multimodal encoders (mmproj files) are loaded by mtmd, which doesn't repack anything.
        // ENGINE(llama.cpp b13710): tools/mtmd/mtmd-model.cpp load_tensors
        let architecture = self.table().architecture.as_str();
        if architecture == "clip" {
            return false;
        }
        // Repacking only supports the weights of MUL_MAT, which have two dimensions, and those of
        // MUL_MAT_ID, which have one matrix per expert. Other weights are never quantized to one of
        // these types.
        // ENGINE(llama.cpp b13710): ggml/src/ggml-cpu/repack.cpp extra_buffer_type::supports_op
        // ENGINE(llama.cpp b13710): src/llama-quant.cpp tensor_allows_quantization
        let dimensions = match tensor.reading {
            Reading::ByRow { .. } => return false,
            // Without an output tensor, most models load the embedding table a second time as the
            // output matrix, and that copy is repacked. BitNet uses the embedding table itself.
            // ENGINE(llama.cpp b13710): src/models/bitnet.cpp llama_model_bitnet::graph
            Reading::ByRowAndWhole { .. } if architecture == "bitnet" => return false,
            Reading::Whole | Reading::ByRowAndWhole { .. } => 2,
            Reading::ByExpert { .. } => 3,
        };
        !tensor.skipped
            && TYPES.contains(&tensor.ty)
            && Name::parse(&tensor.name).suffix == "weight"
            && tensor.shape.len() == dimensions
            && tensor.shape[1].is_multiple_of(ROWS)
    }
}
