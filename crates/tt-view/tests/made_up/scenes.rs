//! Models at work, each in a state that shows something else.

use tt_session::{
    EngineState, Home, PassEnd, PassKind, Presence, Reason, Source, SourceState, Target,
};
use tt_view::Origin;

use super::{Like, ONE_TOKEN, Scene, models};

const GIB: u64 = 1 << 30;
const MIB: u64 = 1 << 20;

/// Every scene of this file. The example that draws them names one after the other.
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

/// A model that is larger than the memory. The engine reads all of it from the file.
pub fn low_memory() -> Scene {
    olmoe().run(83, ONE_TOKEN)
}

/// The same, and somebody has asked for the text.
pub fn text() -> Scene {
    low_memory().with_text()
}

/// The records of the last passes are lost, and with them their words.
pub fn words_lost() -> Scene {
    let mut scene = text();
    scene.forget_the_words(3);
    scene
}

fn olmoe() -> Scene {
    Scene::new(models::olmoe(), 1800 * MIB)
        .warm()
        .counted_from(40)
}

/// The engine has made copies of most tensors when it loaded the model.
pub fn copies() -> Scene {
    let model = models::olmoe();
    let converted: Vec<_> = model.converted_at_load().collect();
    let mut scene = Scene::new(model, 8 * GIB)
        .warm()
        .at_home(Home::Converted, &converted);
    scene.start.engine.as_mut().unwrap().options.clear();
    scene.run(
        70,
        Like {
            took_ns: 24_000_000,
            ..ONE_TOKEN
        },
    )
}

/// No layer has experts.
pub fn dense() -> Scene {
    let model = models::dense();
    let converted: Vec<_> = model.converted_at_load().collect();
    let mut scene = Scene::new(model, 8 * GIB).at_home(Home::Converted, &converted);
    scene.start.engine.as_mut().unwrap().options.clear();
    scene.run(
        12,
        Like {
            took_ns: 110_000_000,
            ..ONE_TOKEN
        },
    )
}

/// The GPU computes everything.
pub fn on_the_gpu() -> Scene {
    let model = models::gpt_oss();
    let table = model.find("token_embd.weight").unwrap();
    let all: Vec<_> = model.tensors().map(|(no, _)| no).collect();
    let mut scene = Scene::new(model, 0)
        .at_home(Home::Gpu, &all)
        .at_home(Home::Copied, &[table]);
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

/// The GPU computes everything but the experts, which the engine reads from the file.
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
        .at_home(Home::Gpu, &rest)
        .at_home(Home::Copied, &[table]);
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

/// Four experts share a cell, some are used by every token, and the first layers have none.
pub fn deepseek() -> Scene {
    Scene::new(models::deepseek(), 150 * GIB).warm().run(
        66,
        Like {
            took_ns: 1_900_000_000,
            ..ONE_TOKEN
        },
    )
}

/// The second of three passes that read one prompt.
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

/// A smaller model proposes tokens, and this one checks several of them in each pass.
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

/// Two passes were over before the kernel had told what each had read.
pub fn shared_disk() -> Scene {
    let mut scene = low_memory();
    scene.share_the_disk(2);
    scene
}

/// The same, and nobody saw the end of the second one.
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

/// A long prompt, and nothing to see but the time and the disk.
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

/// The next pass began, and nobody had seen the end of this one.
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

/// Nobody asked for anything, so the engine gave the model back.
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

/// The map shows the model that the engine has already.
pub fn loading_another() -> Scene {
    let mut scene = low_memory();
    scene.place = (1, 2);
    scene.state(EngineState::Loading, 2);
    scene
}

/// No pass has begun since.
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

/// The user looks at a pass that is over, and the engine works on.
pub fn paused() -> Scene {
    let mut scene = low_memory();
    scene.kept = Some((40, 134));
    scene.paused = true;
    scene
}

/// A recording that breaks off.
pub fn cut_recording() -> Scene {
    let mut scene = low_memory();
    scene.origin = Origin::Recording;
    scene.notes = vec!["The recording breaks off here. Its end is missing.".into()];
    scene.over = true;
    scene
}

/// tensortop stopped looking, and the engine still runs.
pub fn not_followed() -> Scene {
    let mut scene = low_memory();
    scene.notes =
        vec!["tensortop no longer follows the engine: a program in the kernel ended.".into()];
    scene.over = true;
    scene
}

/// The engine is a newer one, and the kernel does not say what is in RAM.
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

/// Not everything was observed, and there is a second model.
pub fn losses() -> Scene {
    let mut scene = low_memory();
    scene.losses = [(Source::Disk, 12), (Source::Experts, 1)].into();
    scene.disk_uncertain = true;
    scene.place = (1, 2);
    scene
}
