//! Parts of a speech model that llama.cpp loads as separate text models.
//!
//! A model that generates speech can consist of several language models. The main one has its own
//! file, and the others are in the mmproj file, for example one for the intonation. Their input are
//! embeddings, so llama.cpp gives each of them a vocabulary of a single token. Their tensors lack the
//! prefix that they have in the file, such as `a.gen.prosody.`. So they have the same names as the
//! tensors of the main model, and often the same sizes.
//!
//! ENGINE(llama.cpp b13710): tools/mtmd/mtmd.cpp mtmd_owned_llama_load

use tt_model::Model;

use crate::{merged::matches_file, raw_struct::Weight};

/// Maximum number of prefixes to try. llama.cpp loads at most two parts of a file like this.
const MAX_PREFIXES: usize = 16;

/// Whether this is the embedding table that llama.cpp creates for such a part. It isn't in the file,
/// and no other model has a single token.
pub fn is_created_table(weight: &Weight) -> bool {
    weight.name == "token_embd.weight" && weight.rows == 1
}

/// Returns the prefix that the names of these tensors have in an mmproj file. Returns `None` if they
/// have none, or if the file doesn't contain all of them with the same type and size.
pub fn find_prefix<'a>(
    weights: impl Iterator<Item = &'a Weight> + Clone,
    mmproj: &Model,
) -> Option<String> {
    if !mmproj.is_encoder() {
        return None;
    }
    let mut others = weights
        .filter(|weight| !is_created_table(weight) && mmproj.find(&weight.name).is_none())
        .peekable();
    let first = *others.peek()?;
    let names = || mmproj.tensors().map(|(_, tensor)| tensor.name.as_str());
    let prefixes = names().filter_map(|name| name.strip_suffix(&*first.name));
    let prefixes = prefixes.filter(|prefix| prefix.ends_with('.'));
    let has_all = |prefix: &&str| {
        others.clone().all(|weight| {
            let tensor = mmproj.find(&format!("{prefix}{}", weight.name));
            tensor.is_some_and(|tensor| matches_file(weight, mmproj, tensor))
        })
    };
    // One part can have the same tensors as the first layers of another one. Then the smaller one is
    // the right one, because the other one would also read the tensors of its last layers.
    let size = |prefix: &&str| names().filter(|name| name.starts_with(*prefix)).count();
    let prefix = prefixes.take(MAX_PREFIXES).filter(has_all).min_by_key(size);
    prefix.map(str::to_owned)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        buffer::Memory,
        memory::Address,
        merged::tests::{F32, model},
    };

    fn weight(name: &str, size_bytes: u64, rows: u32) -> Weight {
        Weight {
            name: name.to_owned(),
            ty: F32,
            size_bytes,
            data: Address(1000),
            memory: Some(Memory::Cpu),
            is_repacked: false,
            rows,
            experts: 1,
            buffer: Address::NONE,
        }
    }

    #[test]
    fn prefix_belongs_to_the_smallest_part_with_all_tensors() {
        let tensors = [
            ("a.gen.acoustic.blk.0.attn_q.weight", 64),
            ("a.gen.acoustic.blk.1.attn_q.weight", 64),
            ("a.gen.acoustic.output_norm.weight", 32),
            ("a.gen.prosody.blk.0.attn_q.weight", 64),
            ("a.gen.prosody.output_norm.weight", 32),
            ("a.gen.voc.noise.weight", 32),
        ];
        let mmproj = model("clip", &tensors);
        let table = weight("token_embd.weight", 32, 1);
        let [query, next_query] = ["blk.0", "blk.1"].map(|layer| {
            let name = format!("{layer}.attn_q.weight");
            weight(&name, 64, 4)
        });
        let norm = weight("output_norm.weight", 32, 1);
        let find = |weights: &[&Weight]| find_prefix(weights.iter().copied(), &mmproj);
        assert_eq!(find(&[&table, &query, &norm]).unwrap(), "a.gen.prosody.");
        let all = [&table, &query, &next_query, &norm];
        assert_eq!(find(&all).unwrap(), "a.gen.acoustic.");
        // Tensors that already have their names from the file don't need a prefix.
        let named = weight("a.gen.prosody.blk.0.attn_q.weight", 64, 4);
        assert_eq!(find(&[&table, &named]), None);
        assert_eq!(find(&[&table, &named, &norm]).unwrap(), "a.gen.prosody.");
        let larger = weight("blk.0.attn_q.weight", 128, 4);
        for other in [larger, weight("blk.2.attn_q.weight", 64, 4)] {
            assert_eq!(find(&[&other, &norm]), None);
        }
        let weights = [&table, &query, &norm].into_iter();
        assert_eq!(find_prefix(weights, &model("qwen3", &tensors)), None);
    }

    #[test]
    fn only_a_table_with_one_row_was_created() {
        let created = [
            weight("token_embd.weight", 64, 1),
            weight("token_embd.weight", 64, 2),
            weight("output_norm.weight", 64, 1),
        ];
        assert_eq!(
            created.each_ref().map(is_created_table),
            [true, false, false]
        );
    }
}
