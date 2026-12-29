//! The display name of a model.

/// Values of `general.file_type`, which names the quantization of most tensors in a file.
// ENGINE(llama.cpp b13710): include/llama.h enum llama_ftype
const FILE_TYPES: [(u64, &str); 38] = [
    (0, "F32"),
    (1, "F16"),
    (2, "Q4_0"),
    (3, "Q4_1"),
    (7, "Q8_0"),
    (8, "Q5_0"),
    (9, "Q5_1"),
    (10, "Q2_K"),
    (11, "Q3_K_S"),
    (12, "Q3_K_M"),
    (13, "Q3_K_L"),
    (14, "Q4_K_S"),
    (15, "Q4_K_M"),
    (16, "Q5_K_S"),
    (17, "Q5_K_M"),
    (18, "Q6_K"),
    (19, "IQ2_XXS"),
    (20, "IQ2_XS"),
    (21, "Q2_K_S"),
    (22, "IQ3_XS"),
    (23, "IQ3_XXS"),
    (24, "IQ1_S"),
    (25, "IQ4_NL"),
    (26, "IQ3_S"),
    (27, "IQ3_M"),
    (28, "IQ2_S"),
    (29, "IQ2_M"),
    (30, "IQ4_XS"),
    (31, "IQ1_M"),
    (32, "BF16"),
    (36, "TQ1_0"),
    (37, "TQ2_0"),
    (38, "MXFP4"),
    (39, "NVFP4"),
    (40, "Q1_0"),
    (41, "Q2_0"),
    (42, "F8_E4M3"),
    (143, "PTQ1_0"),
];

/// The quantizations that ik_llama.cpp adds, without the variants for repacked tensors.
// ENGINE(ik_llama.cpp 34eb4f67): include/llama.h enum llama_ftype
const IK_FILE_TYPES: [(u64, &str); 20] = [
    (135, "Q6_0"),
    (136, "IQ1_BN"),
    (137, "IQ2_BN"),
    (138, "IQ2_K"),
    (139, "IQ3_K"),
    (140, "IQ4_K"),
    (141, "IQ5_K"),
    (142, "IQ6_K"),
    (145, "IQ4_KS"),
    (146, "IQ3_KL"),
    (147, "IQ2_KS"),
    (148, "IQ4_KSS"),
    (149, "Q8_KV"),
    (150, "IQ5_KS"),
    (151, "IQ2_KT"),
    (152, "IQ3_KT"),
    (153, "IQ4_KT"),
    (154, "IQ3_KS"),
    (155, "IQ2_KL"),
    (156, "IQ1_KT"),
];

/// Appends the quantization to the name of a model, unless the name already contains it.
pub(crate) fn title(name: &str, file_type: Option<u64>) -> String {
    let kind = FILE_TYPES
        .iter()
        .chain(&IK_FILE_TYPES)
        .find(|(number, _)| Some(*number) == file_type)
        .map(|(_, kind)| *kind);
    match kind {
        Some(kind) if !name.to_uppercase().contains(kind) => format!("{name} {kind}"),
        _ => name.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::title;

    #[test]
    fn quantization_is_appended_unless_already_in_name() {
        assert_eq!(title("OLMoE-1B-7B", Some(15)), "OLMoE-1B-7B Q4_K_M");
        assert_eq!(title("Tiny q4_k_m", Some(15)), "Tiny q4_k_m");
        assert_eq!(title("Tiny", Some(145)), "Tiny IQ4_KS");
        assert_eq!(title("Tiny", Some(1000)), "Tiny");
        assert_eq!(title("Tiny", None), "Tiny");
    }
}
