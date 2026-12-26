//! How the numbers of a tensor are stored, and how much room they take.

/// How the numbers of a tensor are stored, by the number that the file states. A number without a
/// name is valid: new kinds of storage appear a few times a year.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct TensorType(pub u32);

/// The smallest piece that can be stored on its own. The numbers of a row are stored in blocks, so
/// a row is always a whole number of them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Block {
    pub numbers: u64,
    pub bytes: u64,
}

/// Number, name, and how many numbers are stored in how many bytes. The numbers in between belonged
/// to types that no file uses any more.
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

impl TensorType {
    pub(crate) const Q4_0: TensorType = TensorType(2);
    pub(crate) const Q4_K: TensorType = TensorType(12);
    pub(crate) const IQ4_NL: TensorType = TensorType(20);
    pub(crate) const MXFP4: TensorType = TensorType(39);

    /// The name that people write, such as `Q4_K`. None for a number that is not known here.
    pub fn name(self) -> Option<&'static str> {
        self.known().map(|(_, name, _, _)| name)
    }

    /// None for a number that is not known here.
    pub fn block(self) -> Option<Block> {
        self.known()
            .map(|(_, _, numbers, bytes)| Block { numbers, bytes })
    }

    /// The size of a tensor of this shape, the length of a row first. None when the type is not
    /// known, when a row is no whole number of blocks, and when nobody can count that many bytes.
    pub fn size_bytes(self, shape: &[u64]) -> Option<u64> {
        let block = self.block()?;
        let row = shape.first().copied().unwrap_or(1);
        if !row.is_multiple_of(block.numbers) {
            return None;
        }
        let row_bytes = (row / block.numbers).checked_mul(block.bytes)?;
        rows(shape)?.checked_mul(row_bytes)
    }

    fn known(self) -> Option<(u32, &'static str, u64, u64)> {
        TYPES.into_iter().find(|(number, ..)| *number == self.0)
    }
}

/// How many rows a tensor of this shape has. None when nobody can count that many.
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
    fn a_row_is_a_whole_number_of_blocks() {
        // One block of Q4_K holds 256 numbers in 144 bytes.
        assert_eq!(TensorType::Q4_K.size_bytes(&[256]), Some(144));
        assert_eq!(TensorType::Q4_K.size_bytes(&[512, 3]), Some(2 * 144 * 3));
        assert_eq!(TensorType::Q4_K.size_bytes(&[100, 256]), None);
    }

    #[test]
    fn missing_and_empty_dimensions_have_a_size() {
        let f32 = TensorType(0);
        assert_eq!(f32.size_bytes(&[]), Some(4));
        assert_eq!(f32.size_bytes(&[5, 0]), Some(0));
        assert_eq!(f32.size_bytes(&[0, 5]), Some(0));
        assert_eq!(f32.size_bytes(&[2, 3, 4, 1]), Some(96));
    }

    /// Without the fourth one, the tensors that read a picture would seem smaller than they are.
    #[test]
    fn every_dimension_counts() {
        assert_eq!(
            TensorType(1).size_bytes(&[14, 14, 3, 1152]),
            Some(1_354_752)
        );
    }

    #[test]
    fn a_size_that_no_number_can_hold_is_no_size() {
        assert_eq!(TensorType(0).size_bytes(&[1 << 62, 1]), None);
        assert_eq!(TensorType(0).size_bytes(&[1, 1 << 40, 1 << 40]), None);
    }

    #[test]
    fn a_type_without_a_name_is_shown_by_its_number() {
        assert_eq!(TensorType(12).to_string(), "Q4_K");
        assert_eq!(TensorType(44).to_string(), "type 44");
        assert_eq!(TensorType(44).size_bytes(&[256]), None);
        assert_eq!(TensorType(4).name(), None);
        assert_eq!(format!("{:>6}|", TensorType(0)), "   F32|");
    }
}
