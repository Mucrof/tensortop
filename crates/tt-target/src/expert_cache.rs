//! Names of the tensors in llama.cpp's expert cache.
//!
//! If the experts are in main memory, the engine can keep a part of them in GPU memory
//! (`--moe-cache-mib`). A matrix in this cache has one slot per cached expert. The compute graph
//! multiplies this matrix instead of the tensor from the model file, and uses slot numbers instead
//! of expert IDs.
//!
//! ENGINE(llama.cpp b13710): src/llama-moe-cache.cpp llama_moe_cache::build_lookup,
//! llama_moe_cache::impl::build_borrow

/// All tensors of the cache have names that begin with this.
const PREFIX: &str = "moe_cache.";

/// Whether this is the name of a tensor in the cache.
pub fn is_cached(name: &[u8]) -> bool {
    name.starts_with(PREFIX.as_bytes())
}

/// Returns the name of the expert tensor that a matrix in the cache contains a part of, or `None`
/// if the matrix isn't in the cache.
///
/// Usually the name of the matrix contains it, as in `moe_cache.blk.3.ffn_up_exps.weight`. But if
/// the cache of a layer is in the compute buffer, several layers use the same matrix. It is named
/// after the number of this group and its first layer, as in
/// `moe_cache.1.blk.24.ffn_up_exps.weight`. The number of the layer is then in `lookup`, the name
/// of the operation that looks up the slots, such as `ffn_moe_slots-30`.
pub fn original_name(matrix: &[u8], lookup: &[u8]) -> Option<String> {
    let name = str::from_utf8(matrix).ok()?.strip_prefix(PREFIX)?;
    let Some(of_first_layer) = name_in_compute_buffer(name) else {
        return Some(name.to_owned());
    };
    let (_, tensor) = of_first_layer.strip_prefix("blk.")?.split_once('.')?;
    let (_, layer) = str::from_utf8(lookup).ok()?.rsplit_once('-')?;
    Some(format!("blk.{}.{tensor}", layer.parse::<u32>().ok()?))
}

/// Returns the number of slots in the cache. `experts` is the size of the third dimension of this
/// matrix. If the matrix is in the compute buffer, its last expert is only padding.
pub fn slots(matrix: &[u8], experts: u64) -> u64 {
    let name = matrix.strip_prefix(PREFIX.as_bytes());
    let name = name.and_then(|name| str::from_utf8(name).ok());
    let is_in_compute_buffer = name.and_then(name_in_compute_buffer).is_some();
    experts.saturating_sub(u64::from(is_in_compute_buffer))
}

/// If a matrix with this name is in the compute buffer, returns the name without the number of the
/// group. `name` doesn't contain the prefix.
fn name_in_compute_buffer(name: &str) -> Option<&str> {
    let (group, tensor) = name.split_once('.')?;
    group.parse::<u32>().is_ok().then_some(tensor)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cached_matrix_has_the_name_of_the_tensor_in_the_file() {
        let name = |matrix: &str| original_name(matrix.as_bytes(), b"ffn_moe_slots-30");
        let up = |layer: u32| Some(format!("blk.{layer}.ffn_up_exps.weight"));
        assert_eq!(name("moe_cache.blk.3.ffn_up_exps.weight"), up(3));
        // The layers 24 to 47 share this matrix.
        assert_eq!(name("moe_cache.1.blk.24.ffn_up_exps.weight"), up(30));
        assert_eq!(name("blk.3.ffn_up_exps.weight"), None);
        let without_layer = original_name(b"moe_cache.1.blk.24.ffn_up_exps.weight", b"node_7");
        assert_eq!(without_layer, None);
    }

    #[test]
    fn last_expert_in_the_compute_buffer_is_not_a_slot() {
        assert_eq!(slots(b"moe_cache.blk.3.ffn_up_exps.weight", 7), 7);
        assert_eq!(slots(b"moe_cache.1.blk.24.ffn_up_exps.weight", 7), 6);
    }
}
