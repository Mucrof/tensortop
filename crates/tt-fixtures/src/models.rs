//! The generated model files.

use std::io;
use std::path::Path;

use crate::Made;

mod dense;
mod experts;
mod latent;
mod plan;
mod strange;
mod write;

use dense::{dense, every_value, tied};
use experts::{expert_biases, experts, experts_per_layer, many_experts, two_expert_sets};
use latent::{shared_experts, skipped_layer};
use plan::Plan;
use strange::{adapter, hostile_names, unknown_names, unknown_type};

/// Writes all models to `dir`, which must exist.
pub fn models(dir: &Path) -> io::Result<Vec<Made>> {
    plans().iter().map(|plan| plan.write(dir)).collect()
}

/// Writes the model with this label to `dir`, which must exist.
pub fn model(dir: &Path, label: &str) -> io::Result<Made> {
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

fn plans() -> Vec<Plan> {
    vec![
        dense("dense", 3, 128),
        // More layers than a small terminal has lines.
        dense("many-layers", 40, 32),
        tied(),
        experts(),
        many_experts(),
        shared_experts(),
        skipped_layer(),
        expert_biases("expert-biases"),
        two_expert_sets(),
        experts_per_layer(),
        // The first file ends between the embedding table and the output matrix, the second one
        // inside a layer.
        Plan {
            split: vec![2, 12],
            ..dense("split", 3, 128)
        },
        // The first file contains only metadata.
        Plan {
            split: vec![0, 20],
            ..expert_biases("split-keys-first")
        },
        Plan {
            alignment: 64,
            ..dense("aligned-64", 3, 128)
        },
        // Tensors never share a page, but neighbouring experts of a tensor usually do.
        Plan {
            alignment: 4096,
            ..expert_biases("aligned-4096")
        },
        // A Q4_0 row of 64 numbers has 36 bytes, so 65 rows need padding to reach a multiple of the
        // alignment.
        dense("padded", 3, 65),
        // llama.cpp's own writer always stores four dimensions.
        // ENGINE(llama.cpp b13710): ggml/src/gguf.cpp write_tensor_meta
        Plan {
            four_lengths: true,
            ..expert_biases("four-lengths")
        },
        Plan {
            trailing_bytes: 10_000,
            ..dense("trailing-bytes", 3, 128)
        },
        Plan {
            version: 2,
            ..dense("version-2", 3, 128)
        },
        every_value(),
        Plan {
            scattered: true,
            engine_loads: false,
            ..dense("scattered", 3, 128)
        },
        unknown_type(),
        unknown_names(),
        hostile_names(),
        adapter(),
    ]
}
