//! What an engine copies into ordinary memory when it loads a model, because it computes faster
//! with the numbers in another order.

use crate::kind::Name;
use crate::{Model, Reading, Tensor, TensorNo, TensorType};

/// The types for which the processor has a faster order, and how many rows are mixed with each
/// other in it. A processor with AVX-512 has one for `Q2_K` as well.
// ENGINE(llama.cpp b13710): ggml/src/ggml-cpu/repack.cpp ggml_repack_get_optimal_repack_type
const TYPES: [TensorType; 4] = [
    TensorType::Q4_0,
    TensorType::Q4_K,
    TensorType::IQ4_NL,
    TensorType::MXFP4,
];
const ROWS: u64 = 8;

impl Model {
    /// The tensors that llama.cpp converts when it loads this model with default options on an
    /// x86-64 processor with AVX2, without AVX-512 and without a GPU. It keeps a converted copy of
    /// the same size in ordinary memory and does not read these tensors in the file again. The only
    /// exception is a token table that is the output matrix as well: its rows are still looked up
    /// in the file.
    pub fn converted_at_load(&self) -> impl Iterator<Item = TensorNo> {
        self.tensors()
            .filter(|(_, tensor)| self.converts(tensor))
            .map(|(no, _)| no)
    }

    fn converts(&self, tensor: &Tensor) -> bool {
        // Another part of the engine loads what turns a picture into tokens, and copies it as it is.
        // ENGINE(llama.cpp b13710): tools/mtmd/mtmd-model.cpp load_tensors
        let architecture = self.table().architecture.as_str();
        if architecture == "clip" {
            return false;
        }
        // Only the factors of a product of matrices are converted: a matrix as such, or a stack of
        // them when it holds experts. The other weights are never stored in one of these types.
        // ENGINE(llama.cpp b13710): ggml/src/ggml-cpu/repack.cpp extra_buffer_type::supports_op
        // ENGINE(llama.cpp b13710): src/llama-quant.cpp tensor_allows_quantization
        let dimensions = match tensor.reading {
            Reading::ByRow { .. } => return false,
            // This model multiplies with the token table itself, where the others have a second
            // tensor for it.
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
