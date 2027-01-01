//! The generated model files.

use std::io;
use std::path::Path;

use crate::GeneratedModel;

mod dense;
mod experts;
mod latent;
mod plan;
mod strange;
mod write;

use dense::{dense, every_metadata_type, stacked_adapters, tied_embeddings};
use experts::{expert_biases, experts, experts_per_layer, many_experts, two_expert_sets};
use latent::{shared_experts, skipped_layer};
use plan::ModelPlan;
use strange::{adapter, hostile_names, ollama_format, unknown_names, unknown_type};

/// Writes all models to `dir`, which must exist.
pub fn models(dir: &Path) -> io::Result<Vec<GeneratedModel>> {
    plans().iter().map(|plan| plan.write(dir)).collect()
}

/// Writes the model with this label to `dir`, which must exist.
pub fn model(dir: &Path, label: &str) -> io::Result<GeneratedModel> {
    let plans = plans();
    let plan = plans.iter().find(|plan| plan.label == label);
    let plan = plan.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::NotFound,
            format!("no model is called {label}"),
        )
    })?;
    plan.write(dir)
}

fn plans() -> Vec<ModelPlan> {
    vec![
        dense("dense", 3, 128),
        // More layers than a small terminal has lines.
        dense("many-layers", 40, 32),
        tied_embeddings(),
        experts(),
        many_experts(),
        shared_experts(),
        skipped_layer(),
        expert_biases("expert-biases"),
        two_expert_sets(),
        experts_per_layer(),
        stacked_adapters(),
        // The first file ends between the embedding table and the output matrix, the second one
        // inside a layer.
        ModelPlan {
            split_after: vec![2, 12],
            ..dense("split", 3, 128)
        },
        // The first file contains only metadata.
        ModelPlan {
            split_after: vec![0, 20],
            ..expert_biases("split-keys-first")
        },
        ModelPlan {
            alignment: 64,
            ..dense("aligned-64", 3, 128)
        },
        // Tensors never share a page, but neighboring experts of a tensor usually do.
        ModelPlan {
            alignment: 4096,
            ..expert_biases("aligned-4096")
        },
        // A Q4_0 row of 64 numbers has 36 bytes, so 65 rows need padding to reach a multiple of the
        // alignment.
        dense("padded", 3, 65),
        // llama.cpp's own writer always stores four dimensions.
        // ENGINE(llama.cpp b13710): ggml/src/gguf.cpp write_tensor_meta
        ModelPlan {
            pad_shapes: true,
            ..expert_biases("four-lengths")
        },
        ModelPlan {
            trailing_bytes: 10_000,
            ..dense("trailing-bytes", 3, 128)
        },
        ModelPlan {
            version: 2,
            ..dense("version-2", 3, 128)
        },
        every_metadata_type(),
        ModelPlan {
            scattered: true,
            is_loadable: false,
            ..dense("scattered", 3, 128)
        },
        ollama_format(),
        unknown_type(),
        unknown_names(),
        hostile_names(),
        adapter(),
    ]
}
