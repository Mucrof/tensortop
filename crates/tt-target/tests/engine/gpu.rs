//! An engine that computes on a GPU, or on a software driver for Vulkan that replaces it.

use std::time::Duration;

use tt_fixtures::Server;
use tt_model::{Model, TensorKind};
use tt_session::{Location, Observation};

use crate::{
    engine,
    idle::{found_locations, locations_in_graphs, trace_until},
    model, trace,
};

/// Only the embedding table and the experts stay in CPU memory with `--cpu-moe`. If the engine
/// doesn't map the file, the GPU driver allocates that memory.
#[test]
#[ignore = "needs root and an engine with Vulkan"]
fn root_gpu_locations_of_all_tensors_are_reported() {
    for (mode, in_cpu_memory) in [("mmap", Location::File), ("none", Location::Copied)] {
        let routed = model(&format!("gpu-{mode}"));
        let options = ["--cpu-moe", "--load-mode", mode];
        let server = Server::start_on_gpu(&routed.file, &options).unwrap();
        let idle = trace_until(&server, Duration::from_secs(10), |observation| {
            matches!(observation, Observation::LocationsFound(_))
        });
        let found = found_locations(&idle);

        let table = idle.iter().find_map(|observation| match observation {
            Observation::ModelFound { table, .. } => Some(table.clone()),
            _ => None,
        });
        let model = Model::new(table.unwrap()).unwrap();
        let tensors = model.tensors().map(|(id, tensor)| match tensor.kind {
            TensorKind::Experts => (id, in_cpu_memory),
            _ if tensor.name == "token_embd.weight" => (id, in_cpu_memory),
            _ => (id, Location::Gpu),
        });
        let expected: Vec<_> = tensors.collect();
        assert_eq!(found, expected, "memory search, {mode}");

        let trace = trace(&server, vec![engine(&server)], || {}).remove(0);
        let named = locations_in_graphs(&trace.all);
        assert_eq!(named, expected, "compute graph, {mode}");
    }
}
