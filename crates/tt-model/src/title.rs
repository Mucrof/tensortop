//! The name of a model, as people say it.

/// The numbers for the kind of quantisation of a whole file. Most of its matrices are stored so,
/// but not all of them.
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

/// The name that the file states, with the kind of its quantisation behind it unless the name has
/// it already.
pub(crate) fn title(name: &str, file_type: Option<u64>) -> String {
    let kind = FILE_TYPES
        .iter()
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
    fn the_kind_of_quantisation_stands_in_the_name_once() {
        assert_eq!(title("OLMoE-1B-7B", Some(15)), "OLMoE-1B-7B Q4_K_M");
        assert_eq!(title("Tiny q4_k_m", Some(15)), "Tiny q4_k_m");
        assert_eq!(title("Tiny", Some(1000)), "Tiny");
        assert_eq!(title("Tiny", None), "Tiny");
    }
}
