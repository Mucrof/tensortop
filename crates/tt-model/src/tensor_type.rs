//! The data types of tensors, and the size of a tensor.

/// Data type of a tensor: the number that ggml uses for it. Unknown numbers are valid, because ggml
/// gets new types a few times a year.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct TensorType(pub u32);

/// Block of a data type: `elements` elements take `bytes` bytes. A row always consists of whole
/// blocks.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Block {
    pub elements: u64,
    pub bytes: u64,
}

/// Number, name, elements per block and bytes per block. The numbers missing below 43 belong to
/// types that ggml has removed.
// ENGINE(llama.cpp b13710): ggml/include/ggml.h enum ggml_type
// ENGINE(llama.cpp b13710): ggml/src/ggml.c type_traits
const TYPES: [(u32, &str, u64, u64); 37] = [
    (0, "F32", 1, 4),
    (1, "F16", 1, 2),
    (2, "Q4_0", 32, 18),
    (3, "Q4_1", 32, 20),
    (6, "Q5_0", 32, 22),
    (7, "Q5_1", 32, 24),
    (8, "Q8_0", 32, 34),
    (9, "Q8_1", 32, 36),
    (10, "Q2_K", 256, 84),
    (11, "Q3_K", 256, 110),
    (12, "Q4_K", 256, 144),
    (13, "Q5_K", 256, 176),
    (14, "Q6_K", 256, 210),
    (15, "Q8_K", 256, 292),
    (16, "IQ2_XXS", 256, 66),
    (17, "IQ2_XS", 256, 74),
    (18, "IQ3_XXS", 256, 98),
    (19, "IQ1_S", 256, 50),
    (20, "IQ4_NL", 32, 18),
    (21, "IQ3_S", 256, 110),
    (22, "IQ2_S", 256, 82),
    (23, "IQ4_XS", 256, 136),
    (24, "I8", 1, 1),
    (25, "I16", 1, 2),
    (26, "I32", 1, 4),
    (27, "I64", 1, 8),
    (28, "F64", 1, 8),
    (29, "IQ1_M", 256, 56),
    (30, "BF16", 1, 2),
    (34, "TQ1_0", 256, 54),
    (35, "TQ2_0", 256, 66),
    (39, "MXFP4", 32, 17),
    (40, "NVFP4", 64, 36),
    (41, "Q1_0", 128, 18),
    (42, "Q2_0", 64, 18),
    (43, "F8_E4M3", 1, 1),
    (143, "PTQ1_0", 128, 28),
];

/// Number and name of the types that only ik_llama.cpp stores in files. Some of them have additional
/// bytes in each row, so the reader takes the size of such a tensor from the position of the next
/// one, as it does for unknown types.
// ENGINE(ik_llama.cpp 34eb4f67): ggml/include/ggml.h enum ggml_type
// ENGINE(ik_llama.cpp 34eb4f67): src/llama-quantize.cpp llama_model_quantize_internal
const IK_TYPES: [(u32, &str); 66] = [
    (133, "Q6_0"),
    (134, "IQ1_BN"),
    (135, "IQ2_BN"),
    (137, "IQ2_K"),
    (138, "IQ3_K"),
    (139, "IQ4_K"),
    (140, "IQ5_K"),
    (141, "IQ6_K"),
    (142, "PQ2_0"),
    (144, "IQ4_KS"),
    (145, "IQ2_KS"),
    (146, "IQ4_KSS"),
    (151, "Q8_KV"),
    (152, "IQ5_KS"),
    (153, "IQ2_KT"),
    (154, "IQ3_KT"),
    (155, "IQ4_KT"),
    (156, "IQ3_KS"),
    (157, "IQ2_KL"),
    (158, "IQ1_KT"),
    (159, "Q1_0_G128_R8"),
    (160, "PQ2_0_R8"),
    (161, "PTQ1_0_R8"),
    (162, "TQK6"),
    (163, "TQK7"),
    (164, "TQ2_T"),
    (165, "TQP5"),
    (166, "TQP6"),
    (167, "TQP7"),
    (168, "NVFP4_KS"),
    (171, "IQ4_NT"),
    (172, "IQ3_NT"),
    (202, "Q4_0_R8"),
    (206, "Q5_0_R4"),
    (208, "Q8_0_R8"),
    (210, "Q2_K_R4"),
    (211, "Q3_K_R4"),
    (212, "Q4_K_R4"),
    (213, "Q5_K_R4"),
    (214, "Q6_K_R4"),
    (216, "IQ2_XXS_R4"),
    (217, "IQ2_XS_R4"),
    (218, "IQ3_XXS_R4"),
    (219, "IQ1_S_R4"),
    (220, "IQ4_NL_R4"),
    (221, "IQ3_S_R4"),
    (222, "IQ2_S_R4"),
    (223, "IQ4_XS_R8"),
    (229, "IQ1_M_R4"),
    (230, "BF16_R16"),
    (233, "Q6_0_R4"),
    (335, "IQ2_BN_R4"),
    (337, "IQ2_K_R4"),
    (338, "IQ3_K_R4"),
    (339, "IQ4_K_R4"),
    (340, "IQ5_K_R4"),
    (344, "IQ4_KS_R4"),
    (345, "IQ4_KS_R16"),
    (346, "IQ3_KS_R16"),
    (347, "IQ5_KS_R16"),
    (352, "IQ5_KS_R4"),
    (353, "MXFP4_R8"),
    (354, "Q2_0_R8"),
    (397, "Q8_K_R16"),
    (398, "Q8_KV_R8"),
    (399, "Q8_K_R8"),
];

/// Numbers of the trellis types in the files of Agention's fork, and in the memory of ik_llama.cpp,
/// which uses the first numbers for other types.
// ENGINE(ik_llama.cpp 34eb4f67): ggml/src/ggml.c gguf_init_from_file
const AGENTION_TYPES: [(u32, u32); 6] = [
    (144, 164),
    (145, 162),
    (146, 163),
    (147, 165),
    (148, 166),
    (149, 167),
];

impl TensorType {
    pub(crate) const Q4_0: TensorType = TensorType(2);
    pub(crate) const Q4_K: TensorType = TensorType(12);
    pub(crate) const IQ4_NL: TensorType = TensorType(20);
    pub(crate) const MXFP4: TensorType = TensorType(39);

    /// Name of the type, such as `Q4_K`. `None` if the type is unknown.
    pub fn name(self) -> Option<&'static str> {
        let name = self.info().map(|(_, name, _, _)| name);
        name.or_else(|| {
            let (_, name) = IK_TYPES.iter().find(|(number, _)| *number == self.0)?;
            Some(name)
        })
    }

    /// Returns the type that has this number in a file with Agention's trellis types.
    pub(crate) fn from_agention(number: u32) -> TensorType {
        let mut table = AGENTION_TYPES.iter();
        let found = table.find(|(in_file, _)| *in_file == number);
        TensorType(found.map_or(number, |(_, in_engine)| *in_engine))
    }

    /// Block size of the type. `None` if the type is unknown or only used by ik_llama.cpp.
    pub fn block(self) -> Option<Block> {
        self.info()
            .map(|(_, _, elements, bytes)| Block { elements, bytes })
    }

    /// Returns the size of a tensor with this shape, whose first dimension is the length of a row.
    /// `None` if the type is unknown, if a row doesn't consist of whole blocks, or if the size
    /// overflows.
    pub fn size_bytes(self, shape: &[u64]) -> Option<u64> {
        let block = self.block()?;
        let row = shape.first().copied().unwrap_or(1);
        if !row.is_multiple_of(block.elements) {
            return None;
        }
        let row_bytes = (row / block.elements).checked_mul(block.bytes)?;
        rows(shape)?.checked_mul(row_bytes)
    }

    fn info(self) -> Option<(u32, &'static str, u64, u64)> {
        TYPES.into_iter().find(|(number, ..)| *number == self.0)
    }
}

/// Returns the number of rows of a tensor with this shape. `None` if the number overflows.
pub(crate) fn rows(shape: &[u64]) -> Option<u64> {
    let others = shape.iter().skip(1);
    others.copied().try_fold(1, u64::checked_mul)
}

impl std::fmt::Display for TensorType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.name() {
            Some(name) => f.pad(name),
            None => f.pad(&format!("type {}", self.0)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_length_must_be_multiple_of_block_size() {
        // A Q4_K block has 256 elements and 144 bytes.
        assert_eq!(TensorType::Q4_K.size_bytes(&[256]), Some(144));
        assert_eq!(TensorType::Q4_K.size_bytes(&[512, 3]), Some(2 * 144 * 3));
        assert_eq!(TensorType::Q4_K.size_bytes(&[100, 256]), None);
    }

    #[test]
    fn size_bytes_handles_missing_and_zero_dimensions() {
        let f32 = TensorType(0);
        assert_eq!(f32.size_bytes(&[]), Some(4));
        assert_eq!(f32.size_bytes(&[5, 0]), Some(0));
        assert_eq!(f32.size_bytes(&[0, 5]), Some(0));
        assert_eq!(f32.size_bytes(&[2, 3, 4, 1]), Some(96));
    }

    /// The patch embedding of a vision encoder is one of the few tensors with four dimensions.
    #[test]
    fn size_bytes_multiplies_all_four_dimensions() {
        assert_eq!(
            TensorType(1).size_bytes(&[14, 14, 3, 1152]),
            Some(1_354_752)
        );
    }

    #[test]
    fn overflowing_size_returns_none() {
        assert_eq!(TensorType(0).size_bytes(&[1 << 62, 1]), None);
        assert_eq!(TensorType(0).size_bytes(&[1, 1 << 40, 1 << 40]), None);
    }

    #[test]
    fn unknown_type_is_displayed_by_number() {
        assert_eq!(TensorType(12).to_string(), "Q4_K");
        assert_eq!(TensorType(44).to_string(), "type 44");
        assert_eq!(TensorType(44).size_bytes(&[256]), None);
        assert_eq!(TensorType(4).name(), None);
        assert_eq!(TensorType(339).to_string(), "IQ4_K_R4");
        assert_eq!(format!("{:>6}|", TensorType(0)), "   F32|");
    }
}
