//! An engine with a Granite Switch model, whose matrices have several LoRA adapters.

use std::path::Path;

use tt_fixtures::Server;
use tt_session::{Reason, UsedExperts};

use crate::{DELAY, engine, model_dir, start_with_library, trace};

/// Splits the last prompt below into two passes. Only the second one has to compute logits.
const SMALL_BATCHES: [&str; 2] = ["--ubatch-size", "4"];

/// Starts an engine and lets it process three prompts. In this model, the token 90 activates the
/// first adapter for itself and all later tokens, and 91 the second one. Returns the number of
/// tokens and outputs of each pass, and the adapters that each of the two layers uses.
fn passes_with_adapters(
    name: &str,
    start: impl FnOnce(&Path) -> Server,
) -> Vec<(u32, u32, Vec<UsedExperts>)> {
    let model = tt_fixtures::model(&model_dir(name), "stacked-adapters").unwrap();
    let server = start(&model.files[0]);
    let mut traces = trace(&server, vec![engine(&server)], || {
        assert!(server.complete(&[5, 6, 7], 1).unwrap());
        assert!(server.complete(&[5, 90, 7], 1).unwrap());
        assert!(server.complete(&[5, 6, 7, 91, 8], 2).unwrap());
    });
    let trace = traces.remove(0);
    assert_eq!(trace.lost_passes(), 0);
    let passes = trace.passes().into_iter().map(|(_, begin, end)| {
        let used = end.unwrap().experts.clone();
        (begin.tokens, begin.outputs, used)
    });
    passes.collect()
}

fn unknown(reason: Reason) -> UsedExperts {
    UsedExperts {
        incomplete: Some(reason),
        ..UsedExperts::default()
    }
}

#[test]
#[ignore = "needs root and the engine"]
fn root_adapters_of_each_pass_are_reported() {
    let passes = passes_with_adapters("adapters", |file| {
        start_with_library(file, &SMALL_BATCHES, DELAY)
    });
    // Slot 0 is for tokens without an adapter.
    let known = |slots: &[u32]| UsedExperts {
        experts: slots.to_vec(),
        ..UsedExperts::default()
    };
    let skipped = Reason::EngineLacks("adapter lookup in passes without logits".to_owned());
    let expected = [
        (3, 1, known(&[0])),
        (3, 1, known(&[0, 1])),
        (4, 0, unknown(skipped)),
        (1, 1, known(&[2])),
        (1, 1, known(&[2])),
    ];
    let in_both_layers = expected.map(|(tokens, outputs, used)| (tokens, outputs, vec![used; 2]));
    assert_eq!(passes, in_both_layers);
}

/// The CPU computes the first layer. But the lookup that reveals the adapters of all layers is in
/// the last one.
#[test]
#[ignore = "needs root and an engine with Vulkan"]
fn root_gpu_adapters_are_unknown_if_the_gpu_computes_the_last_layer() {
    // The output matrix and the layer that selects the adapters come first.
    let options = [&SMALL_BATCHES[..], &["--gpu-layers", "3"]].concat();
    let passes = passes_with_adapters("gpu-adapters", |file| {
        Server::start_on_gpu(file, &options, &[]).unwrap()
    });
    let expected = [(3, 1), (3, 1), (4, 0), (1, 1), (1, 1)];
    let on_gpu = vec![unknown(Reason::ComputedOnGpu); 2];
    let in_both_layers = expected.map(|(tokens, outputs)| (tokens, outputs, on_gpu.clone()));
    assert_eq!(passes, in_both_layers);
}
