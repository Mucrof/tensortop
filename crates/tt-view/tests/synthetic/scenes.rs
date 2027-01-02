//! Simulated engines in different states.

use tt_model::TensorId;
use tt_session::{
    BytesRead, EngineState, LoadState, Location, PassEnd, PassKind, Reason, Source, SourceState,
    Target,
};
use tt_view::Origin;

use super::{ONE_TOKEN, PassParams, Scene, models};

const GIB: u64 = 1 << 30;
const MIB: u64 = 1 << 20;

/// All scenes in this file. Unused in the example, which refers to each of them by name.
#[allow(dead_code)]
pub const ALL: [fn() -> Scene; 37] = [
    low_memory,
    text,
    lost_text,
    repacked,
    dense,
    adapters,
    on_the_gpu,
    experts_on_the_cpu,
    expert_cache,
    deepseek,
    prompt,
    draft_model,
    image_encoder,
    encoded_images,
    shared_interval,
    shared_interval_without_end,
    waiting,
    file_only,
    accessed_bits,
    accessed_huge_pages,
    accessed_nothing,
    working,
    idle,
    missing_end,
    no_passes,
    no_model,
    unloaded,
    loading,
    reloading,
    loading_second_model,
    reloaded,
    exited,
    paused,
    truncated_recording,
    detached,
    sources_missing,
    losses,
];

/// A model that is larger than the available RAM. The engine reads all of it from the file.
pub fn low_memory() -> Scene {
    olmoe().run(83, ONE_TOKEN)
}

/// The same with the text source enabled.
pub fn text() -> Scene {
    low_memory().with_text()
}

/// The events of the last passes were lost, and their text with them.
pub fn lost_text() -> Scene {
    let mut scene = text();
    scene.lose_text(3);
    scene
}

fn olmoe() -> Scene {
    Scene::new(models::olmoe(), 1800 * MIB)
        .with_warm_cache()
        .starting_at(40)
}

/// The engine repacked most tensors when it loaded the model.
pub fn repacked() -> Scene {
    let model = models::olmoe();
    let converted: Vec<_> = model.repacked_at_load().collect();
    let mut scene = Scene::new(model, 8 * GIB)
        .with_warm_cache()
        .with_location(Location::Repacked, &converted);
    scene.start.engine.as_mut().unwrap().options.clear();
    scene.run(
        70,
        PassParams {
            duration_ns: 24_000_000,
            ..ONE_TOKEN
        },
    )
}

/// A model without experts.
pub fn dense() -> Scene {
    let model = models::dense();
    let converted: Vec<_> = model.repacked_at_load().collect();
    let mut scene = Scene::new(model, 8 * GIB).with_location(Location::Repacked, &converted);
    scene.start.engine.as_mut().unwrap().options.clear();
    scene.run(
        12,
        PassParams {
            duration_ns: 110_000_000,
            ..ONE_TOKEN
        },
    )
}

/// A model without experts that contains several LoRA adapters. The engine has read all of them, but
/// only uses one.
pub fn adapters() -> Scene {
    let model = models::granite_switch();
    let converted: Vec<_> = model.repacked_at_load().collect();
    let mut scene = Scene::new(model, 8 * GIB)
        .with_warm_cache()
        .with_location(Location::Repacked, &converted);
    scene.start.engine.as_mut().unwrap().options.clear();
    scene.run(
        12,
        PassParams {
            duration_ns: 160_000_000,
            ..ONE_TOKEN
        },
    )
}

/// The whole model runs on the GPU.
pub fn on_the_gpu() -> Scene {
    let model = models::gpt_oss();
    let table = model.find("token_embd.weight").unwrap();
    let all: Vec<_> = model.tensors().map(|(id, _)| id).collect();
    let mut scene = Scene::new(model, 0)
        .with_location(Location::Gpu, &all)
        .with_location(Location::Copied, &[table]);
    strix_halo(&mut scene);
    scene.experts_hidden = Some(Reason::ComputedOnGpu);
    let missing = SourceState::Unavailable(Reason::ComputedOnGpu);
    scene.sources.insert(Source::Experts, missing);
    scene.run(
        88,
        PassParams {
            duration_ns: 18_000_000,
            ..ONE_TOKEN
        },
    )
}

/// Everything runs on the GPU except the experts, which the engine reads from the file.
pub fn experts_on_the_cpu() -> Scene {
    experts_in_the_file().run(150, WITH_GPU)
}

/// The same, but the engine has an expert cache in GPU memory, and the GPU computes the experts too.
pub fn expert_cache() -> Scene {
    experts_in_the_file()
        .with_expert_cache(40)
        .run(150, WITH_GPU)
}

const WITH_GPU: PassParams = PassParams {
    duration_ns: 90_000_000,
    ..ONE_TOKEN
};

fn experts_in_the_file() -> Scene {
    let model = models::gpt_oss();
    let table = model.find("token_embd.weight").unwrap();
    let rest: Vec<_> = model
        .tensors()
        .filter(|(_, tensor)| tensor.expert_set.is_none())
        .map(|(id, _)| id)
        .collect();
    let mut scene = Scene::new(model, 34 * GIB)
        .with_warm_cache()
        .with_location(Location::Gpu, &rest)
        .with_location(Location::Copied, &[table]);
    strix_halo(&mut scene);
    scene
}

fn strix_halo(scene: &mut Scene) {
    let machine = scene.start.machine.as_mut().unwrap();
    machine.memory_bytes = 128 * GIB;
    machine.gpu_bytes = 64 * GIB;
}

/// Four experts share a cell, every token uses the shared expert, and the first layers are dense.
pub fn deepseek() -> Scene {
    Scene::new(models::deepseek(), 150 * GIB)
        .with_warm_cache()
        .run(
            66,
            PassParams {
                duration_ns: 1_900_000_000,
                ..ONE_TOKEN
            },
        )
}

/// The second pass of a prompt. More will follow, because this one doesn't request logits.
pub fn prompt() -> Scene {
    let mut scene = olmoe().run(30, ONE_TOKEN).run(2, PROMPT);
    scene.latest().outputs = 0;
    scene
}

const PROMPT: PassParams = PassParams {
    tokens: 512,
    kind: PassKind::Prompt,
    draft_passes: 0,
    duration_ns: 21_000_000_000,
};

/// A draft model proposes tokens, and this model checks several of them in each pass.
pub fn draft_model() -> Scene {
    olmoe().run(
        80,
        PassParams {
            tokens: 4,
            draft_passes: 3,
            ..ONE_TOKEN
        },
    )
}

/// The encoder for images of a model with vision. The text model is generating text.
pub fn image_encoder() -> Scene {
    let model = models::image_encoder();
    let all: Vec<_> = model.tensors().map(|(id, _)| id).collect();
    let mut scene = Scene::new(model, 0).with_location(Location::Copied, &all);
    scene.position = (2, 2);
    // Only the context of the text model has one.
    scene.cache_bytes = None;
    scene.state(EngineState::Live, 60);
    scene
}

/// The same after two images.
pub fn encoded_images() -> Scene {
    let image = PassParams {
        tokens: 0,
        kind: PassKind::Image,
        duration_ns: 1_300_000_000,
        ..ONE_TOKEN
    };
    image_encoder().run(2, image)
}

/// Two passes ended within the same interval, so their disk reads can't be told apart.
pub fn shared_interval() -> Scene {
    let mut scene = low_memory();
    scene.share_disk_reads(2);
    scene
}

/// The same, but the end of the second pass was missed.
pub fn shared_interval_without_end() -> Scene {
    let mut scene = shared_interval();
    scene.latest().end = PassEnd::Missing;
    scene
}

pub fn waiting() -> Scene {
    let mut scene = olmoe();
    scene.state(EngineState::Waiting, 3);
    scene
}

/// The passes of this engine can't be traced, so only RAM usage and disk reads are known.
pub fn file_only() -> Scene {
    let mut scene = olmoe().read_without_pass(60);
    let reason = Reason::UnsupportedEngine("it has no symbols of ggml, llama.cpp's library".into());
    for source in [Source::Tensors, Source::Experts] {
        let state = SourceState::Unavailable(reason.clone());
        scene.sources.insert(source, state);
    }
    // The version and the options come from llama.cpp's library.
    scene.start.engine = None;
    scene.state(EngineState::Waiting, 70);
    scene
}

/// The passes can't be traced, but the accessed bits are checked. All of the model is in RAM. The
/// engine has copied everything that is stored with 4 bits, which includes all three tensors of the
/// experts in half of the layers.
pub fn accessed_bits() -> Scene {
    let mut scene = file_only().with_warm_cache();
    scene.reads_by_second = vec![BytesRead::default(); 60];
    let copied = scene.model.tensors();
    let copied = copied.filter(|(_, tensor)| tensor.ty.to_string().starts_with("Q4"));
    let copied: Vec<TensorId> = copied.map(|(id, _)| id).collect();
    scene.check_accesses(5, &copied, false)
}

/// The same for a model that is larger than the available RAM. It was loaded with a large
/// read-ahead, so most experts share huge pages.
pub fn accessed_huge_pages() -> Scene {
    let mut scene = file_only().check_accesses(1, &[], true);
    scene.read_ahead_bytes = Some(8 * MIB);
    scene
}

/// tensortop has attached to an idle engine whose passes can't be traced. The engine hasn't accessed
/// anything since then.
pub fn accessed_nothing() -> Scene {
    let scene = file_only().with_warm_cache();
    let all: Vec<TensorId> = scene.model.tensors().map(|(id, _)| id).collect();
    scene.check_accesses(0, &all, false)
}

/// A long prompt is being processed. So far, only the time and the disk reads are known.
pub fn working() -> Scene {
    let mut scene = olmoe().run(1, PROMPT);
    scene.latest().end = PassEnd::Running;
    scene.state(EngineState::Working, 12);
    scene
}

pub fn idle() -> Scene {
    let mut scene = low_memory();
    scene.state(EngineState::Idle, 200);
    scene
}

/// The end of this pass was missed. It must be over, because the next one has begun.
pub fn missing_end() -> Scene {
    let mut scene = low_memory();
    scene.latest().end = PassEnd::Missing;
    scene
}

pub fn no_passes() -> Scene {
    let mut scene = olmoe();
    scene.load_state = None;
    scene.state(EngineState::NoPasses, 9);
    scene
}

pub fn no_model() -> Scene {
    let mut scene = no_passes();
    scene.start.target = Some(Target {
        program: "ollama".into(),
        pid: 911,
    });
    scene.state(EngineState::NoModel, 60);
    scene
}

/// The engine unloaded the model after it had been idle for a while.
pub fn unloaded() -> Scene {
    let mut scene = low_memory();
    scene.load_state = Some(LoadState::Unloaded);
    scene.state(EngineState::NoModel, 600);
    scene
}

pub fn loading() -> Scene {
    let mut scene = waiting();
    scene.load_state = Some(LoadState::Loading);
    scene.state(EngineState::Loading, 2);
    scene
}

pub fn reloading() -> Scene {
    let mut scene = low_memory();
    scene.load_state = Some(LoadState::Loading);
    scene.state(EngineState::Loading, 2);
    scene
}

/// A second model is being loaded. The map shows the one that is already loaded.
pub fn loading_second_model() -> Scene {
    let mut scene = low_memory();
    scene.position = (1, 2);
    scene.state(EngineState::Loading, 2);
    scene
}

/// The model was loaded again, and no pass has begun since.
pub fn reloaded() -> Scene {
    let mut scene = low_memory();
    scene.state(EngineState::Waiting, 1);
    scene
}

pub fn exited() -> Scene {
    let mut scene = olmoe().starting_at(1760).run(83, ONE_TOKEN);
    scene.kept = Some((943, 1842));
    scene.state(EngineState::Ended, 5);
    scene
}

/// The user looks at an earlier pass while the engine keeps running.
pub fn paused() -> Scene {
    let mut scene = low_memory();
    scene.kept = Some((40, 134));
    scene.paused = true;
    scene
}

/// A truncated recording.
pub fn truncated_recording() -> Scene {
    let mut scene = low_memory();
    scene.origin = Origin::Recording;
    scene.notes = vec!["The recording is truncated here.".into()];
    scene.is_finished = true;
    scene
}

/// tensortop has stopped tracing, but the engine is still running.
pub fn detached() -> Scene {
    let mut scene = low_memory();
    scene.notes = vec!["Tracing has stopped: the kernel rejected a ring buffer read: EIO.".into()];
    scene.is_finished = true;
    scene
}

/// The experts can't be traced because the engine is too new, and the page cache can't be read
/// without root.
pub fn sources_missing() -> Scene {
    let mut scene = olmoe();
    let reason = Reason::UnknownLayout("ggml_compute_params".into());
    scene.experts_hidden = Some(reason.clone());
    scene.sources = [
        (Source::Tensors, SourceState::Working),
        (Source::Experts, SourceState::Unavailable(reason)),
        (Source::Ram, SourceState::Unavailable(Reason::NeedsRoot)),
        (Source::Disk, SourceState::Unavailable(Reason::NeedsRoot)),
    ]
    .into();
    scene.run(20, ONE_TOKEN)
}

/// Some observations were lost, and a second model is loaded.
pub fn losses() -> Scene {
    let mut scene = low_memory();
    scene.losses = [(Source::Disk, 12), (Source::Experts, 1)].into();
    scene.disk_uncertain = true;
    scene.position = (1, 2);
    scene
}
