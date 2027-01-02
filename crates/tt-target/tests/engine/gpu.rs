//! An engine that computes on a GPU, or on a software driver for Vulkan that replaces it.

use std::{mem, thread, time::Duration};

use tt_fixtures::Server;
use tt_model::{Model, TensorKind};
use tt_session::{Access, CallId, ExpertMask, Location, Observation, Reason, UsedExperts};

use crate::{
    NO_CHECKPOINTS, compare_with_known_routing, engine, expected_experts,
    idle::{found_locations, locations_in_graphs, trace_until},
    model, model_with_biases, trace,
};

/// Only the embedding table and the experts stay in CPU memory with `--cpu-moe`. If the engine
/// doesn't map the file, the GPU driver allocates that memory.
#[test]
#[ignore = "needs root and an engine with Vulkan"]
fn root_gpu_locations_of_all_tensors_are_reported() {
    for (mode, in_cpu_memory) in [("mmap", Location::File), ("none", Location::Copied)] {
        let routed = model(&format!("gpu-{mode}"));
        let options = ["--cpu-moe", "--load-mode", mode];
        let server = Server::start_on_gpu(&routed.file, &options, &[]).unwrap();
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

        // The GPU also computes the experts of a longer prompt. The graph of such a pass only
        // contains copies of them.
        let trace = trace(&server, vec![engine(&server)], || {
            assert!(server.complete(&[3; 40], 2).unwrap());
        });
        let trace = trace.into_iter().next().unwrap();
        let named = locations_in_graphs(&trace.all);
        assert_eq!(named, expected, "compute graph, {mode}");
        let passes = trace.passes();
        let passes = passes
            .iter()
            .map(|(graph, begin, _)| (begin.tokens, graph.matched));
        let passes: Vec<_> = passes.collect();
        let tensors = routed.tensors;
        assert_eq!(passes, [(40, tensors), (1, tensors)], "{mode}");
    }
}

/// The GPU chooses the experts. The CPU computes them if the pass has less than 32 tokens, or with
/// `--no-op-offload`. Otherwise the engine uploads them, and the GPU computes them.
#[test]
#[ignore = "needs root and an engine with Vulkan"]
fn root_gpu_experts_in_cpu_memory_are_reported() {
    for (options, prompt) in [
        (&["--cpu-moe"][..], 31),
        (&["--cpu-moe"], 300),
        (&["--cpu-moe", "--no-op-offload"], 300),
    ] {
        let routed = model(&format!("gpu-cpu-moe-{prompt}-{}", options.len()));
        let server = Server::start_on_gpu(&routed.file, options, &[]).unwrap();
        // The three different tokens only use some of the experts.
        let prompt: Vec<u32> = [3, 50, 101].into_iter().cycle().take(prompt).collect();
        compare_with_known_routing(&routed, &server, &prompt, 20);
    }
}

/// A common way to save GPU memory is to keep only some of a layer's expert tensors in CPU memory.
/// The CPU and the GPU then multiply with the same experts, but read copies of their numbers.
#[test]
#[ignore = "needs root and an engine with Vulkan"]
fn root_gpu_layer_with_experts_on_both_devices_is_reported() {
    for (in_cpu_memory, prompt) in [
        (&["ffn_up_exps", "ffn_down_exps"][..], 31),
        (&["ffn_gate_exps"], 100),
    ] {
        let test = format!("gpu-split-{prompt}-{}", in_cpu_memory.len());
        let routed = model(&test);
        let places: Vec<String> = in_cpu_memory
            .iter()
            .map(|name| format!("{name}=CPU"))
            .collect();
        let options = ["--override-tensor", &places.join(",")];
        let server = Server::start_on_gpu(&routed.file, &options, &[]).unwrap();
        let prompt: Vec<u32> = [3, 50, 101].into_iter().cycle().take(prompt).collect();
        let trace = compare_with_known_routing(&routed, &server, &prompt, 20);
        let table = trace.all.iter().find_map(|observation| match observation {
            Observation::ModelFound { table, .. } => Some(table.clone()),
            _ => None,
        });
        let model = Model::new(table.unwrap()).unwrap();
        for (graph, ..) in trace.passes() {
            for read in graph
                .reads
                .iter()
                .filter(|read| read.access == Access::Experts)
            {
                let name = &model.tensor(read.tensor).unwrap().name;
                let expected = match in_cpu_memory.iter().any(|part| name.contains(part)) {
                    true => Location::File,
                    false => Location::Gpu,
                };
                assert_eq!(read.location, expected, "{test}: {name}");
            }
        }
    }
}

/// The engine's expert cache has room for a part of the experts. A pass with up to 32 tokens computes
/// with the copies in the cache. In a longer one, only the last layer does, because it only
/// processes the last token.
#[test]
#[ignore = "needs root and an engine with Vulkan"]
fn root_gpu_cached_experts_are_reported() {
    let cache = ["--cpu-moe", "--moe-cache-mib", "1"];
    // The CPU computes some of the experts that aren't in the cache.
    let share = [&cache[..], &["--moe-cache-cpu-share", "0.5"]].concat();
    // ENGINE(llama.cpp b13710): src/llama-moe-cache.cpp LLAMA_MOE_CACHE_DIRECT_IO. The engine then
    // fills the cache with other functions.
    let direct_io = [("LLAMA_MOE_CACHE_DIRECT_IO", "1")];
    for (options, variables, prompt) in [
        (&cache[..], &[][..], 32),
        (&cache, &[], 100),
        (&cache, &direct_io, 100),
        (&share, &[], 32),
    ] {
        let test = format!("{prompt}-{}-{}", options.len(), variables.len());
        let routed = model(&format!("gpu-cache-{test}"));
        let server = Server::start_on_gpu(&routed.file, options, variables).unwrap();
        let prompt: Vec<u32> = [3, 50, 101].into_iter().cycle().take(prompt).collect();
        let trace = compare_with_known_routing(&routed, &server, &prompt, 20);
        for (graph, ..) in trace.passes() {
            assert!(graph.uses_expert_cache, "{test}");
            for read in &graph.reads {
                // The experts have the location of the tensors that the cache is filled from.
                let expected = match read.access {
                    Access::Experts | Access::Rows => Location::File,
                    Access::Whole => Location::Gpu,
                };
                assert_eq!(read.location, expected, "{test}: {:?}", read.tensor);
            }
        }
        // For a prompt with more than 32 tokens, the engine doesn't look up the experts of all layers.
        let is_known = trace.passes().into_iter().map(|(_, _, end)| {
            let mut experts = end.unwrap().experts.iter();
            experts.all(|experts| experts.cached.is_some())
        });
        let is_known: Vec<bool> = is_known.collect();
        let expected: Vec<bool> = (0..20).map(|pass| pass > 0 || prompt.len() <= 32).collect();
        assert_eq!(is_known, expected, "{test}");
    }
}

/// A cache that is empty at first and has room for all experts contains exactly those that earlier
/// passes have used.
#[test]
#[ignore = "needs root and an engine with Vulkan"]
fn root_gpu_experts_of_earlier_passes_are_in_the_cache() {
    let cache = ["--cpu-moe", "--no-warmup", "--moe-cache-mib", "4"];
    // The engine then uses a second slot map for most passes. The CPU only computes experts once the
    // cache is full, so that doesn't change which experts are in it.
    let share = [&cache[..], &["--moe-cache-cpu-share", "0.5"]].concat();
    // ENGINE(llama.cpp b13710): src/llama-moe-cache.cpp llama_moe_cache::impl::warmup
    let empty_at_first = [("LLAMA_MOE_CACHE_WARMUP", "0")];
    for options in [&cache[..], &share] {
        let routed = model(&format!("gpu-cached-{}", options.len()));
        let server = Server::start_on_gpu(&routed.file, options, &empty_at_first).unwrap();
        let prompt: Vec<u32> = [3, 50, 101].into_iter().cycle().take(32).collect();
        let trace = compare_with_known_routing(&routed, &server, &prompt, 20);

        // When the server starts, it computes a pass with two tokens that have the number 0.
        // ENGINE(llama.cpp b13710): common/common.cpp common_context_can_seq_rm
        let at_start = expected_experts(&routed, &[0, 0]).into_iter();
        let mut in_cache: Vec<Vec<u32>> = at_start.map(|used| used.experts).collect();
        let mut before_each_pass = Vec::new();
        // The first request is the one that `trace` sends before the test's own work.
        for prompt in [vec![1, 2, 3], prompt] {
            let mut tokens = prompt;
            for _ in 0..20 {
                before_each_pass.push(in_cache.clone());
                for (layer, used) in in_cache.iter_mut().zip(expected_experts(&routed, &tokens)) {
                    layer.extend(used.experts);
                    layer.sort_unstable();
                    layer.dedup();
                }
                tokens = vec![routed.next(tokens[tokens.len() - 1])];
            }
        }
        let (mut passes, mut misses) = (0, 0);
        for observation in &trace.all {
            let Observation::PassEnded(end) = observation else {
                continue;
            };
            let expected = &before_each_pass[usize::try_from(end.call.0).unwrap() - 1];
            let mask = |experts: &Vec<u32>| Some(experts.iter().copied().collect::<ExpertMask>());
            let masks: Vec<Option<ExpertMask>> = expected.iter().map(mask).collect();
            let cached = end.experts.iter().map(|used| used.cached.clone());
            assert_eq!(cached.collect::<Vec<_>>(), masks, "{:?}", end.call);
            let is_miss = |(used, cached): (&UsedExperts, &Vec<u32>)| {
                let mut experts = used.experts.iter();
                experts.any(|expert| !cached.contains(expert))
            };
            misses += usize::from(end.experts.iter().zip(expected).any(is_miss));
            passes += 1;
        }
        // The first passes can be missing, because tensortop has to read the graph first.
        assert!(
            passes > 30 && misses > 5,
            "{misses} of {passes} passes with misses"
        );
    }
}

/// llama.cpp adds the biases of the experts in a separate operation. The GPU takes over an operation
/// with weights in CPU memory if it has at least 32 rows. That's one row per token for the
/// multiplication, but one per token and used expert for the biases. So with 20 tokens, the CPU
/// multiplies and the GPU adds the biases. With the expert cache, the GPU always multiplies, and the
/// CPU adds the biases if there are less than 16 tokens.
// ENGINE(llama.cpp b13710): ggml/src/ggml-vulkan/ggml-vulkan.cpp ggml_backend_vk_device_offload_op
#[test]
#[ignore = "needs root and an engine with Vulkan"]
fn root_gpu_experts_with_biases_are_reported() {
    let cache = ["--moe-cache-mib", "1"];
    for (options, prompt) in [(&[][..], 20), (&[], 40), (&cache, 10), (&cache, 20)] {
        let test = format!("{prompt}-{}", options.len());
        let routed = model_with_biases(&format!("gpu-biases-{test}"));
        let options = [&["--cpu-moe"], &NO_CHECKPOINTS[..], options].concat();
        let server = Server::start_on_gpu(&routed.file, &options, &[]).unwrap();
        let prompt: Vec<u32> = [3, 50, 101].into_iter().cycle().take(prompt).collect();
        let trace = compare_with_known_routing(&routed, &server, &prompt, 20);
        for (graph, ..) in trace.passes() {
            let experts = graph
                .reads
                .iter()
                .filter(|read| read.access == Access::Experts);
            let locations: Vec<Location> = experts.map(|read| read.location).collect();
            assert_eq!(locations, [Location::File; 6 * 6], "{test}");
        }
    }
}

/// The GPU chooses the experts. It also computes those of the last three layers, so the CPU never
/// sees which ones they are.
#[test]
#[ignore = "needs root and an engine with Vulkan"]
fn root_gpu_experts_in_gpu_memory_are_unknown() {
    let routed = model("gpu-experts");
    let server = Server::start_on_gpu(&routed.file, &["--n-cpu-moe", "3"], &[]).unwrap();
    let prompts = [vec![1, 2, 3], [1, 2, 3].repeat(20)];
    let trace = trace(&server, vec![engine(&server)], || {
        for prompt in &prompts {
            assert!(server.complete(prompt, 5).unwrap());
        }
    });
    let passes = trace[0].passes();
    assert_eq!(passes.len(), 10);
    let unknown = UsedExperts {
        incomplete: Some(Reason::ComputedOnGpu),
        ..UsedExperts::default()
    };
    for (prompt, passes) in prompts.into_iter().zip(passes.chunks(5)) {
        let mut tokens = prompt;
        for (_, _, end) in passes {
            let mut expected = expected_experts(&routed, &tokens);
            expected[3..].fill(unknown.clone());
            assert_eq!(end.unwrap().experts, expected);
            tokens = vec![routed.next(tokens[tokens.len() - 1])];
        }
    }
}

/// The first compute call returns before a probe can be attached to its return address.
#[test]
#[ignore = "needs root and an engine with Vulkan"]
fn root_gpu_first_pass_after_attaching_is_reported() {
    let routed = model("gpu-first-pass");
    let server = Server::start_on_gpu(&routed.file, &[], &[]).unwrap();
    // The first call after the start takes longer, because the driver compiles the shaders.
    assert!(server.complete(&[3; 8], 3).unwrap());
    let mut is_attached = false;
    let observations = thread::scope(|scope| {
        trace_until(&server, Duration::from_secs(20), |observation| {
            // The first observation is reported once all probes are attached.
            if !mem::replace(&mut is_attached, true) {
                scope.spawn(|| assert!(server.complete(&[3; 8], 3).unwrap()));
            }
            matches!(observation, Observation::PassEnded(end) if end.call == CallId(3))
        })
    });
    let ends = observations
        .iter()
        .filter_map(|observation| match observation {
            Observation::PassEnded(end) => Some(end.call),
            Observation::Lost { source, count, .. } => panic!("{count} lost: {source:?}"),
            _ => None,
        });
    assert_eq!(ends.collect::<Vec<_>>(), [1, 2, 3].map(CallId));
}

/// With a GPU, the compute call can return long before the pass is over.
#[test]
#[ignore = "needs root and an engine with Vulkan"]
fn root_gpu_passes_last_until_the_gpu_has_finished() {
    let routed = model("gpu-times");
    // If the CPU computes the last layer, the compute call itself waits for the GPU.
    let output_on_cpu = ["-ub", "300", "--override-tensor", "output.weight=CPU"];
    for (options, unknown) in [(&output_on_cpu[..2], 3), (&output_on_cpu, 0)] {
        let server = Server::start_on_gpu(&routed.file, options, &[]).unwrap();
        let trace = trace(&server, vec![engine(&server)], || {
            assert!(server.complete(&[3; 700], 30).unwrap());
        });
        let passes = trace[0].passes();
        assert_eq!(passes.len(), 3 + 29);
        let times = passes.iter().map(|(_, begin, end)| {
            let start_ns = begin.at.0;
            (start_ns, end.unwrap().duration_ns)
        });
        let times: Vec<(u64, Option<u64>)> = times.collect();
        // The engine doesn't wait for the GPU between the three passes of the prompt.
        let (prompt, generated) = times.split_at(3);
        let without_time = prompt.iter().filter(|(_, time)| time.is_none()).count();
        assert_eq!(without_time, unknown, "{options:?}: {times:?}");
        if let [(_, Some(first)), (_, Some(second)), _] = prompt {
            // Both have 300 tokens. If the first call hadn't waited, the second one would have.
            assert!(*first > second / 4, "{times:?}");
        }
        // Between these passes, the engine only chooses the next token. If it's interrupted between
        // the call and the wait, the time of a pass is unknown.
        for ((start, time), (next, _)) in generated.iter().zip(&generated[1..]) {
            assert!(start + time.unwrap_or(0) <= *next, "{times:?}");
        }
        let covered: u64 = generated.iter().filter_map(|(_, time)| *time).sum();
        let (first, last) = (generated[0].0, generated[generated.len() - 1].0);
        assert!(covered > (last - first) / 2, "{options:?}: {times:?}");
    }
}
