//! Simulated engines in different states.

use tt_session::{
    EngineState, Home, PassEnd, PassKind, Presence, Reason, Source, SourceState, Target,
};
use tt_view::Origin;

use super::{Like, ONE_TOKEN, Scene, models};

const GIB: u64 = 1 << 30;
const MIB: u64 = 1 << 20;

/// All scenes in this file. Unused in the example, which refers to each of them by name.
#[allow(dead_code)]
pub const ALL: [fn() -> Scene; 29] = [
    low_memory,
    text,
    words_lost,
    copies,
    dense,
    on_the_gpu,
    experts_on_the_cpu,
    deepseek,
    prompt,
    helper,
    shared_disk,
    shared_without_an_end,
    waiting,
    working,
    idle,
    end_not_seen,
    no_passes,
    no_model,
    asleep,
    loading,
    loading_again,
    loading_another,
    loaded_again,
    ended,
    paused,
    cut_recording,
    not_followed,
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
pub fn words_lost() -> Scene {
    let mut scene = text();
    scene.lose_text(3);
    scene
}

fn olmoe() -> Scene {
    Scene::new(models::olmoe(), 1800 * MIB)
        .warm()
        .counted_from(40)
}

/// The engine repacked most tensors when it loaded the model.
pub fn copies() -> Scene {
    let model = models::olmoe();
    let converted: Vec<_> = model.converted_at_load().collect();
    let mut scene = Scene::new(model, 8 * GIB)
        .warm()
        .with_location(Home::Converted, &converted);
    scene.start.engine.as_mut().unwrap().options.clear();
    scene.run(
        70,
        Like {
            took_ns: 24_000_000,
            ..ONE_TOKEN
        },
    )
}

/// A model without experts.
pub fn dense() -> Scene {
    let model = models::dense();
    let converted: Vec<_> = model.converted_at_load().collect();
    let mut scene = Scene::new(model, 8 * GIB).with_location(Home::Converted, &converted);
    scene.start.engine.as_mut().unwrap().options.clear();
    scene.run(
        12,
        Like {
            took_ns: 110_000_000,
            ..ONE_TOKEN
        },
    )
}

/// The whole model runs on the GPU.
pub fn on_the_gpu() -> Scene {
    let model = models::gpt_oss();
    let table = model.find("token_embd.weight").unwrap();
    let all: Vec<_> = model.tensors().map(|(no, _)| no).collect();
    let mut scene = Scene::new(model, 0)
        .with_location(Home::Gpu, &all)
        .with_location(Home::Copied, &[table]);
    strix_halo(&mut scene);
    scene.experts_hidden = Some(Reason::ComputedOnGpu);
    let missing = SourceState::Missing(Reason::ComputedOnGpu);
    scene.sources.insert(Source::Experts, missing);
    scene.run(
        88,
        Like {
            took_ns: 18_000_000,
            ..ONE_TOKEN
        },
    )
}

/// Everything runs on the GPU except the experts, which the engine reads from the file.
pub fn experts_on_the_cpu() -> Scene {
    let model = models::gpt_oss();
    let table = model.find("token_embd.weight").unwrap();
    let rest: Vec<_> = model
        .tensors()
        .filter(|(_, tensor)| tensor.expert_set.is_none())
        .map(|(no, _)| no)
        .collect();
    let mut scene = Scene::new(model, 34 * GIB)
        .warm()
        .with_location(Home::Gpu, &rest)
        .with_location(Home::Copied, &[table]);
    strix_halo(&mut scene);
    scene.run(
        150,
        Like {
            took_ns: 90_000_000,
            ..ONE_TOKEN
        },
    )
}

fn strix_halo(scene: &mut Scene) {
    let machine = scene.start.machine.as_mut().unwrap();
    machine.memory_bytes = 128 * GIB;
    machine.gpu_bytes = 64 * GIB;
}

/// Four experts share a cell, every token uses the shared expert, and the first layers are dense.
pub fn deepseek() -> Scene {
    Scene::new(models::deepseek(), 150 * GIB).warm().run(
        66,
        Like {
            took_ns: 1_900_000_000,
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

const PROMPT: Like = Like {
    tokens: 512,
    kind: PassKind::Prompt,
    helpers: 0,
    took_ns: 21_000_000_000,
};

/// A draft model proposes tokens, and this model checks several of them in each pass.
pub fn helper() -> Scene {
    olmoe().run(
        80,
        Like {
            tokens: 4,
            helpers: 3,
            ..ONE_TOKEN
        },
    )
}

/// Two passes ended within the same interval, so their disk reads can't be told apart.
pub fn shared_disk() -> Scene {
    let mut scene = low_memory();
    scene.share_disk_reads(2);
    scene
}

/// The same, but the end of the second pass was missed.
pub fn shared_without_an_end() -> Scene {
    let mut scene = shared_disk();
    scene.latest().end = PassEnd::BrokenOff;
    scene
}

pub fn waiting() -> Scene {
    let mut scene = olmoe();
    scene.state(EngineState::Waiting, 3);
    scene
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
pub fn end_not_seen() -> Scene {
    let mut scene = low_memory();
    scene.latest().end = PassEnd::BrokenOff;
    scene
}

pub fn no_passes() -> Scene {
    let mut scene = olmoe();
    scene.presence = None;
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
pub fn asleep() -> Scene {
    let mut scene = low_memory();
    scene.presence = Some(Presence::Gone);
    scene.state(EngineState::NoModel, 600);
    scene
}

pub fn loading() -> Scene {
    let mut scene = waiting();
    scene.presence = Some(Presence::Loading);
    scene.state(EngineState::Loading, 2);
    scene
}

pub fn loading_again() -> Scene {
    let mut scene = low_memory();
    scene.presence = Some(Presence::Loading);
    scene.state(EngineState::Loading, 2);
    scene
}

/// A second model is being loaded. The map shows the one that is already loaded.
pub fn loading_another() -> Scene {
    let mut scene = low_memory();
    scene.place = (1, 2);
    scene.state(EngineState::Loading, 2);
    scene
}

/// The model was loaded again, and no pass has begun since.
pub fn loaded_again() -> Scene {
    let mut scene = low_memory();
    scene.state(EngineState::Waiting, 1);
    scene
}

pub fn ended() -> Scene {
    let mut scene = olmoe().counted_from(1760).run(83, ONE_TOKEN);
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
pub fn cut_recording() -> Scene {
    let mut scene = low_memory();
    scene.origin = Origin::Recording;
    scene.notes = vec!["The recording is truncated here.".into()];
    scene.over = true;
    scene
}

/// tensortop has stopped tracing, but the engine is still running.
pub fn not_followed() -> Scene {
    let mut scene = low_memory();
    scene.notes = vec!["Tracing has stopped: the kernel rejected a ring buffer read: EIO.".into()];
    scene.over = true;
    scene
}

/// The experts can't be traced because the engine is too new, and the page cache can't be read
/// without root.
pub fn sources_missing() -> Scene {
    let mut scene = olmoe();
    let why = Reason::UnknownLayout("ggml_compute_params".into());
    scene.experts_hidden = Some(why.clone());
    scene.sources = [
        (Source::Tensors, SourceState::Working),
        (Source::Experts, SourceState::Missing(why)),
        (Source::Ram, SourceState::Missing(Reason::NeedsRoot)),
        (Source::Disk, SourceState::Missing(Reason::NeedsRoot)),
    ]
    .into();
    scene.run(20, ONE_TOKEN)
}

/// Some observations were lost, and a second model is loaded.
pub fn losses() -> Scene {
    let mut scene = low_memory();
    scene.losses = [(Source::Disk, 12), (Source::Experts, 1)].into();
    scene.disk_uncertain = true;
    scene.place = (1, 2);
    scene
}
