//! An engine that encodes an image and audio before the text model processes them.

use std::{
    collections::{BTreeMap, BTreeSet},
    thread,
    time::Duration,
};

use tt_fixtures::{Encoders, Media, Routed, Server, encoders};
use tt_model::{Model, TensorId};
use tt_session::{Location, ModelId, Observation, Pass, PassKind, UsedExperts};

use crate::{
    DELAY, build_library, engine, experts_in_layer, model, model_dir, pages::session,
    trace_with_logs, wait_until,
};

/// A request with an input for one of the encoders after the first `before` tokens.
struct Request {
    before: Vec<u32>,
    media: Media,
    after: Vec<u32>,
}

impl Request {
    /// Returns all tokens that the text model processes, if it generates this many.
    fn tokens(&self, routed: &Routed, generated: usize) -> Vec<u32> {
        let mut tokens = [&self.before[..], &self.media.tokens, &self.after].concat();
        // The last generated token isn't processed.
        for _ in 1..generated {
            tokens.push(routed.next(tokens[tokens.len() - 1]));
        }
        tokens
    }
}

/// Lets the engine process a request with an image and one with audio. Compares the passes of both
/// models with what they must have done. `is_named` is whether the command line contains the file of
/// the encoders. Otherwise it has to be found first, because the passes before that are only counted.
fn compare_with_encoders(
    (routed, encoders): &(Routed, Encoders),
    server: &Server,
    at: Location,
    is_named: bool,
) {
    const GENERATED: usize = 5;
    let image = Request {
        before: vec![3, 50],
        media: Media::image(),
        after: vec![101, 7],
    };
    let audio = Request {
        before: vec![12],
        media: Media::audio(),
        after: vec![1, 2, 20],
    };
    let is_encoder_found = |observation: &Observation| match observation {
        Observation::ModelFound { table, .. } => Model::new(table.clone()).unwrap().is_encoder(),
        _ => false,
    };
    let traces = trace_with_logs(server, vec![engine(server)], |logs| {
        if !is_named {
            wait_until(&logs[0], |all| all.iter().any(is_encoder_found));
        }
        for Request {
            before,
            media,
            after,
        } in [&image, &audio]
        {
            let answer = server.complete_with_media(before, media, after, GENERATED);
            assert!(answer.unwrap());
        }
        // The engine's memory is searched a second after the start.
        thread::sleep(Duration::from_secs(3));
    });
    let trace = &traces[0];
    let is_loss = |observation: &&Observation| {
        matches!(
            observation,
            Observation::Lost { .. } | Observation::SourceChanged { .. }
        )
    };
    assert_eq!(trace.work().iter().find(is_loss), None);

    let tables = trace
        .all
        .iter()
        .filter_map(|observation| match observation {
            Observation::ModelFound { model, table, .. } => Some((*model, table.clone())),
            _ => None,
        });
    let tables: BTreeMap<ModelId, Model> = tables
        .map(|(id, table)| (id, Model::new(table).unwrap()))
        .collect();
    let mut models = tables.iter();
    let (encoder, file) = models.find(|(_, model)| model.is_encoder()).unwrap();

    let mut wanted = [&image, &audio].map(|request| request.tokens(routed, GENERATED));
    let tensors = [&encoders.image_tensors, &encoders.audio_tensors];
    let before = [&image, &audio].map(|request| request.before.len());
    let mut encoded = 0;
    for (graph, begin, end) in trace.passes() {
        let end = end.unwrap();
        if graph.model == *encoder {
            let name = |tensor| file.tensor(tensor).unwrap().name.clone();
            let names = graph.reads.iter().map(|read| name(read.tensor));
            let names: BTreeSet<String> = names.collect();
            assert_eq!(&names, tensors[encoded]);
            assert_eq!(graph.matched as usize, names.len());
            assert_eq!((begin.tokens, begin.outputs), (0, 0));
            // During the first call, tensortop attaches the probe that shows its end. On a busy
            // machine, the call can be over before that.
            assert!(
                end.duration_ns.is_some() || encoded == 0,
                "pass {encoded} of the encoder"
            );
            // The input is encoded before the text model processes it.
            let length = [&image, &audio][encoded].tokens(routed, GENERATED).len();
            let processed = length - wanted[encoded].len();
            assert!(processed <= before[encoded], "after {processed} tokens");
            encoded += 1;
            continue;
        }
        let request = usize::from(wanted[0].is_empty());
        let tokens = wanted[request].drain(..begin.tokens as usize);
        let tokens: Vec<u32> = tokens.collect();
        let with_output = &tokens[tokens.len() - begin.outputs as usize..];
        let experts = |layer| match layer + 1 == routed.layers {
            true => experts_in_layer(routed, with_output, layer),
            false => experts_in_layer(routed, &tokens, layer),
        };
        // Without an output, the engine doesn't compute the experts of the last layer.
        let layers = routed.layers - u32::from(with_output.is_empty());
        let experts: Vec<UsedExperts> = (0..layers).map(experts).collect();
        assert_eq!(end.experts, experts, "{tokens:?}");
    }
    assert_eq!(encoded, 2);
    assert_eq!(wanted, [[], []]);

    // No pass reads the last layer of the encoder for images. Only the memory search finds it.
    let mut locations: BTreeMap<TensorId, Location> = BTreeMap::new();
    for observation in &trace.all {
        match observation {
            Observation::Graph(graph) if graph.model == *encoder => {
                locations.extend(graph.reads.iter().map(|read| (read.tensor, read.location)));
            }
            Observation::LocationsFound(found) if found.model == *encoder => {
                locations.extend(found.tensors.iter().copied());
            }
            _ => {}
        }
    }
    let all = file.tensors().map(|(tensor, _)| (tensor, at));
    assert_eq!(locations, all.collect());

    // The session lists the passes of both models, and none of them is a draft pass.
    let session = session(trace);
    let kinds = session.passes(*encoder).map(|pass| pass.kind);
    assert_eq!(
        kinds.collect::<Vec<_>>(),
        [PassKind::Image, PassKind::Audio]
    );
    let (text, _) = tables
        .iter()
        .find(|(_, model)| !model.is_encoder())
        .unwrap();
    let has_drafts = |pass: &Pass| pass.draft_passes > 0;
    assert!(!session.passes(*text).any(has_drafts));
    assert!(!session.passes(*encoder).any(has_drafts));
    assert_eq!(session.models(), [*text, *encoder]);
}

#[test]
#[ignore = "needs root and the engine"]
fn root_passes_of_encoders_are_reported() {
    let files = files("encoders");
    let (routed, encoders) = &files;
    let library = build_library(&routed.file);
    let variables = [("LD_PRELOAD", library.to_str().unwrap()), DELAY];
    let options = ["--mmproj", encoders.file.to_str().unwrap()];
    let server = Server::start(&routed.file, &options, &variables).unwrap();
    compare_with_encoders(&files, &server, Location::Copied, true);
}

#[test]
#[ignore = "needs root and an engine with Vulkan"]
fn root_gpu_passes_of_encoders_are_reported() {
    let files = files("gpu-encoders");
    let (routed, encoders) = &files;
    let library = build_library(&routed.file);
    let variables = [("LD_PRELOAD", library.to_str().unwrap()), DELAY];
    // Which experts a GPU computes is unknown.
    let options = ["--mmproj", encoders.file.to_str().unwrap(), "--cpu-moe"];
    let server = Server::start_on_gpu(&routed.file, &options, &variables).unwrap();
    compare_with_encoders(&files, &server, Location::Gpu, true);
}

/// `llama-server -hf`, for example, chooses the encoder itself. Its path is then only in the
/// engine's memory. The search begins a second after the start, and takes some seconds on a slow
/// machine.
#[test]
#[ignore = "needs root and the engine"]
fn root_encoder_that_is_not_on_the_command_line_is_found() {
    let files = files("unnamed-encoders");
    let (routed, encoders) = &files;
    let library = build_library(&routed.file);
    // ENGINE(llama.cpp b13710): common/arg.cpp LLAMA_ARG_MMPROJ
    let variables = [
        ("LD_PRELOAD", library.to_str().unwrap()),
        DELAY,
        ("LLAMA_ARG_MMPROJ", encoders.file.to_str().unwrap()),
    ];
    let server = Server::start(&routed.file, &[], &variables).unwrap();
    compare_with_encoders(&files, &server, Location::Copied, false);
}

fn files(test: &str) -> (Routed, Encoders) {
    (model(test), encoders(&model_dir(test)).unwrap())
}
